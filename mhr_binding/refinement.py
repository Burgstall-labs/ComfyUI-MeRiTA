from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .skinning import forward_skin
from .correspondence import _lock_coincident_influences, _top_influences


REFINEMENT_PRESETS = {
    "off": {"uv_gutter_px": 0, "hand_constraints": False, "weight_refinement": "off"},
    "safe_auto": {"uv_gutter_px": 8, "hand_constraints": True, "weight_refinement": "conservative"},
    "strong": {"uv_gutter_px": 16, "hand_constraints": True, "weight_refinement": "strong"},
}


def resolve_refinement_settings(
    refinement_preset,
    uv_gutter="preset",
    hand_constraints="preset",
    weight_refinement="preset",
):
    if refinement_preset not in REFINEMENT_PRESETS:
        raise ValueError(f"unknown refinement preset: {refinement_preset}")
    if uv_gutter not in {"preset", "off", "8 px", "16 px"}:
        raise ValueError(f"unknown UV gutter override: {uv_gutter}")
    if hand_constraints not in {"preset", "off", "on"}:
        raise ValueError(f"unknown hand constraint override: {hand_constraints}")
    if weight_refinement not in {"preset", "off", "conservative", "strong"}:
        raise ValueError(f"unknown weight refinement override: {weight_refinement}")

    resolved = dict(REFINEMENT_PRESETS[refinement_preset])
    if uv_gutter != "preset":
        resolved["uv_gutter_px"] = {"off": 0, "8 px": 8, "16 px": 16}[uv_gutter]
    if hand_constraints != "preset":
        resolved["hand_constraints"] = hand_constraints == "on"
    if weight_refinement != "preset":
        resolved["weight_refinement"] = weight_refinement
    return {
        "requested": {
            "refinement_preset": refinement_preset,
            "uv_gutter": uv_gutter,
            "hand_constraints": hand_constraints,
            "weight_refinement": weight_refinement,
        },
        "resolved": resolved,
    }


def _material_texture_uses(value, parent_key=None):
    uses = []
    if isinstance(value, list):
        for item in value:
            uses.extend(_material_texture_uses(item, parent_key))
    elif isinstance(value, dict):
        if "index" in value and parent_key is not None and "texture" in parent_key.lower():
            uses.append({
                "texture_index": value["index"],
                "texcoord": value.get("texCoord", 0),
                "transformed": "KHR_texture_transform" in value.get("extensions", {}),
            })
        for key, item in value.items():
            uses.extend(_material_texture_uses(item, key))
    return uses


def _texture_repeat_reason(texture, samplers):
    sampler_index = texture.texture.get("sampler")
    if sampler_index is None or not 0 <= sampler_index < len(samplers):
        return None
    sampler = samplers[sampler_index]
    if sampler.get("wrapS") in {10497, 33648} or sampler.get("wrapT") in {10497, 33648}:
        return "texture sampler explicitly uses repeating UV wrap"
    return None


def _occupied_texels(uv, faces, width, height):
    mask = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for triangle in uv[faces]:
        points = [
            (float(point[0]) * (width - 1), (1.0 - float(point[1])) * (height - 1))
            for point in triangle
        ]
        draw.polygon(points, fill=1)
    return np.asarray(mask, dtype=bool)


def refine_texture_gutters(mesh, gutter_px):
    report = {
        "requested_gutter_px": int(gutter_px),
        "applied_image_count": 0,
        "affected_pixel_count": 0,
        "images": [],
    }
    if gutter_px <= 0:
        report["status"] = "off"
        mesh.metadata["texture_refinement"] = report
        return report
    if mesh.uv is None:
        report["status"] = "skipped"
        report["reason"] = "mesh has no TEXCOORD_0 data"
        mesh.metadata["texture_refinement"] = report
        return report

    material_uses = {
        index: _material_texture_uses(material)
        for index, material in enumerate(mesh.materials)
    }
    samplers = mesh.metadata.get("samplers", [])
    textures_by_image = {}
    for texture in mesh.textures:
        textures_by_image.setdefault(texture.image_index, []).append(texture)

    for image_index, textures in textures_by_image.items():
        texture_indices = {texture.texture_index for texture in textures}
        image_report = {
            "image_index": int(image_index),
            "texture_indices": sorted(int(index) for index in texture_indices),
            "status": "skipped",
        }
        if any(
            texture.mime_type == "image/ktx2" or "KHR_texture_basisu" in texture.texture.get("extensions", {})
            for texture in textures
        ):
            image_report["reason"] = "Basis/KTX2 texture is not supported"
            report["images"].append(image_report)
            continue

        used_materials = []
        unsafe_reason = None
        for material_index, uses in material_uses.items():
            selected = [use for use in uses if use["texture_index"] in texture_indices]
            if not selected:
                continue
            used_materials.append(material_index)
            if any(use["transformed"] for use in selected):
                unsafe_reason = "KHR_texture_transform is not supported"
                break
            if any(use["texcoord"] != 0 for use in selected):
                unsafe_reason = "texture uses an unsupported UV set"
                break
        if unsafe_reason is None:
            for texture in textures:
                unsafe_reason = _texture_repeat_reason(texture, samplers)
                if unsafe_reason is not None:
                    break
        if unsafe_reason is not None:
            image_report["reason"] = unsafe_reason
            report["images"].append(image_report)
            continue
        if not used_materials:
            image_report["reason"] = "texture is not used by a generated mesh material"
            report["images"].append(image_report)
            continue

        face_mask = np.isin(mesh.face_materials, used_materials)
        faces = mesh.faces[face_mask]
        if not len(faces):
            image_report["reason"] = "texture has no assigned mesh triangles"
            report["images"].append(image_report)
            continue
        selected_uv = mesh.uv[np.unique(faces)]
        if np.any(selected_uv < 0.0) or np.any(selected_uv > 1.0):
            image_report["reason"] = "mesh uses repeating UV coordinates outside [0, 1]"
            report["images"].append(image_report)
            continue

        try:
            with Image.open(BytesIO(textures[0].data)) as decoded:
                pixels = np.asarray(decoded.convert("RGBA")).copy()
        except (OSError, UnidentifiedImageError) as error:
            image_report["reason"] = f"image cannot be decoded: {error}"
            report["images"].append(image_report)
            continue

        height, width = pixels.shape[:2]
        occupied = _occupied_texels(mesh.uv, faces, width, height)
        if not np.any(occupied):
            image_report["reason"] = "UV triangles cover no texture pixels"
            report["images"].append(image_report)
            continue
        distances, nearest = distance_transform_edt(~occupied, return_indices=True)
        fill = (~occupied) & (distances <= gutter_px)
        affected = int(fill.sum())
        if affected:
            pixels[fill] = pixels[nearest[0][fill], nearest[1][fill]]
        encoded = BytesIO()
        Image.fromarray(pixels, "RGBA").save(encoded, format="PNG")
        data = encoded.getvalue()
        for texture in textures:
            texture.data = data
            texture.mime_type = "image/png"
            texture.image["mimeType"] = "image/png"
        image_report.update({
            "status": "applied",
            "width": int(width),
            "height": int(height),
            "occupied_pixel_count": int(occupied.sum()),
            "affected_pixel_count": affected,
            "output_mime_type": "image/png",
        })
        report["applied_image_count"] += 1
        report["affected_pixel_count"] += affected
        report["images"].append(image_report)

    report["status"] = "applied" if report["applied_image_count"] else "skipped"
    if not textures_by_image:
        report["reason"] = "mesh has no textures"
    mesh.metadata["texture_refinement"] = report
    return report


def _dense_weights(joint_indices, weights, joint_count):
    dense = np.zeros((len(weights), joint_count), dtype=np.float64)
    rows = np.repeat(np.arange(len(dense)), weights.shape[1])
    np.add.at(dense, (rows, joint_indices.reshape(-1)), weights.reshape(-1))
    return dense


def apply_hand_constraints(
    correspondence,
    vertices,
    mhr_source,
    hand_vertex_mask,
    coincident_groups,
    max_influences,
):
    metrics = {
        "status": "skipped",
        "candidate_vertex_count": 0,
        "affected_vertex_count": 0,
        "left_hand_vertex_count": 0,
        "right_hand_vertex_count": 0,
    }
    if hand_vertex_mask is None:
        metrics["reason"] = "MHR hand vertex mask is unavailable"
        return correspondence, metrics
    mask = np.asarray(hand_vertex_mask, dtype=bool)
    if mask.shape != (len(mhr_source.posed_vertices),):
        metrics["reason"] = "MHR hand vertex mask does not match the MHR mesh"
        return correspondence, metrics
    hand_indices = np.flatnonzero(mask)
    if not len(hand_indices):
        metrics["reason"] = "MHR hand vertex mask is empty"
        return correspondence, metrics

    center_x = float(np.median(mhr_source.posed_vertices[:, 0]))
    left_indices = hand_indices[mhr_source.posed_vertices[hand_indices, 0] >= center_x]
    right_indices = hand_indices[mhr_source.posed_vertices[hand_indices, 0] < center_x]
    if not len(left_indices) or not len(right_indices):
        metrics["reason"] = "MHR hand mask cannot be separated into left and right regions"
        return correspondence, metrics

    vertices = np.asarray(vertices, dtype=np.float64)
    left_distance, left_nearest = cKDTree(mhr_source.posed_vertices[left_indices]).query(vertices)
    right_distance, right_nearest = cKDTree(mhr_source.posed_vertices[right_indices]).query(vertices)
    left_side = left_distance <= right_distance
    hand_distance = np.where(left_side, left_distance, right_distance)
    nearest = np.where(left_side, left_indices[left_nearest], right_indices[right_nearest])
    distance_limit = max(mhr_source.height * 0.025, 0.02)
    candidates = hand_distance <= np.minimum(distance_limit, correspondence.distances + distance_limit * 0.25)
    metrics["distance_limit_m"] = float(distance_limit)
    metrics["candidate_vertex_count"] = int(candidates.sum())
    metrics["left_hand_vertex_count"] = int(np.sum(candidates & left_side))
    metrics["right_hand_vertex_count"] = int(np.sum(candidates & ~left_side))
    if not np.any(candidates):
        metrics["reason"] = "no generated vertices matched an MHR hand region"
        return correspondence, metrics

    joint_count = len(mhr_source.joint_nodes)
    dense = _dense_weights(correspondence.joint_indices, correspondence.weights, joint_count)
    source_dense = _dense_weights(mhr_source.joint_indices, mhr_source.weights, joint_count)
    constrained = dense.copy()
    constrained[candidates] = source_dense[nearest[candidates]]
    joint_indices, weights = _top_influences(constrained, max_influences)
    joint_indices, weights, seam_metrics = _lock_coincident_influences(
        joint_indices,
        weights,
        coincident_groups,
        joint_count,
    )
    updated_dense = _dense_weights(joint_indices, weights, joint_count)
    changed = np.max(np.abs(updated_dense - dense), axis=1) > 1e-8
    metrics["status"] = "applied"
    metrics["affected_vertex_count"] = int(changed.sum())
    metrics["seam_weight_lock"] = seam_metrics
    return replace(
        correspondence,
        joint_indices=joint_indices,
        weights=weights,
        dominant_joints=joint_indices[:, 0],
        seam_weight_lock=seam_metrics,
        hand_constraints=metrics,
    ), metrics


def _mesh_adjacency(faces, vertex_count):
    edges = np.vstack((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    adjacency = csr_matrix(
        (
            np.ones(len(edges) * 2, dtype=np.float64),
            (np.concatenate((edges[:, 0], edges[:, 1])), np.concatenate((edges[:, 1], edges[:, 0]))),
        ),
        shape=(vertex_count, vertex_count),
    )
    degrees = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    degrees[degrees == 0] = 1.0
    return edges, adjacency, degrees


def refine_unstable_weights(
    correspondence,
    source_vertices,
    rest_vertices,
    target_frames,
    faces,
    mhr_source,
    coincident_groups,
    mode,
    max_influences,
):
    if mode == "off":
        return correspondence, {"status": "off", "affected_vertex_count": 0}
    if mode not in {"conservative", "strong"}:
        raise ValueError(f"unknown weight refinement mode: {mode}")

    source_vertices = np.asarray(source_vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    edges, adjacency, degrees = _mesh_adjacency(faces, len(source_vertices))
    source_lengths = np.linalg.norm(source_vertices[edges[:, 0]] - source_vertices[edges[:, 1]], axis=1)
    edge_denominator = np.maximum(source_lengths, max(mhr_source.height, 1.0) * 1e-8)
    source_cross = np.cross(
        source_vertices[faces[:, 1]] - source_vertices[faces[:, 0]],
        source_vertices[faces[:, 2]] - source_vertices[faces[:, 0]],
    )
    source_area = np.linalg.norm(source_cross, axis=1)
    valid_faces = source_area > max(mhr_source.height, 1.0) ** 2 * 1e-12
    stretch_limit = 2.25 if mode == "conservative" else 1.75
    collapse_limit = 0.2 if mode == "conservative" else 0.35
    unstable = np.zeros(len(source_vertices), dtype=bool)
    stretched_edges = 0
    collapsed_triangles = 0
    flipped_triangles = 0

    for target in target_frames:
        posed = forward_skin(
            rest_vertices,
            correspondence.joint_indices,
            correspondence.weights,
            target.joint_skin_matrices_world,
        )
        lengths = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
        stretched = lengths / edge_denominator > stretch_limit
        stretched_edges += int(stretched.sum())
        unstable[edges[stretched].reshape(-1)] = True

        posed_cross = np.cross(
            posed[faces[:, 1]] - posed[faces[:, 0]],
            posed[faces[:, 2]] - posed[faces[:, 0]],
        )
        area_ratio = np.ones(len(faces), dtype=np.float64)
        area_ratio[valid_faces] = np.linalg.norm(posed_cross[valid_faces], axis=1) / source_area[valid_faces]
        collapsed = valid_faces & (area_ratio < collapse_limit)
        expected_cross = np.zeros_like(source_cross)
        for corner in range(3):
            expected_cross += np.einsum(
                "nij,nj->ni",
                target.joint_skin_matrices_world[correspondence.joint_indices[faces[:, corner], 0], :3, :3],
                source_cross,
            )
        orientation = np.einsum("ij,ij->i", expected_cross, posed_cross)
        flipped = valid_faces & (orientation < 0.0)
        collapsed_triangles += int(collapsed.sum())
        flipped_triangles += int(flipped.sum())
        unstable[faces[collapsed | flipped].reshape(-1)] = True

    detected = unstable.copy()
    neighborhood_rings = 1 if mode == "conservative" else 2
    for _ in range(neighborhood_rings):
        unstable |= np.asarray(adjacency @ unstable.astype(np.uint8)).reshape(-1) > 0

    metrics = {
        "status": "skipped",
        "mode": mode,
        "stretch_limit": stretch_limit,
        "collapse_area_ratio_limit": collapse_limit,
        "stretched_edge_events": stretched_edges,
        "collapsed_triangle_events": collapsed_triangles,
        "flipped_triangle_events": flipped_triangles,
        "detected_vertex_count": int(detected.sum()),
        "neighborhood_vertex_count": int(unstable.sum()),
        "affected_vertex_count": 0,
    }
    if not np.any(unstable):
        metrics["reason"] = "no unstable animated region was detected"
        return correspondence, metrics

    joint_count = len(mhr_source.joint_nodes)
    dense = _dense_weights(correspondence.joint_indices, correspondence.weights, joint_count)
    refined = dense.copy()
    amount = 0.2 if mode == "conservative" else 0.4
    iterations = 1 if mode == "conservative" else 2
    for _ in range(iterations):
        neighbor_average = (adjacency @ refined) / degrees[:, None]
        refined[unstable] = (1.0 - amount) * refined[unstable] + amount * neighbor_average[unstable]

    joint_indices, weights = _top_influences(refined, max_influences)
    joint_indices, weights, seam_metrics = _lock_coincident_influences(
        joint_indices,
        weights,
        coincident_groups,
        joint_count,
    )
    updated_dense = _dense_weights(joint_indices, weights, joint_count)
    changed = np.max(np.abs(updated_dense - dense), axis=1) > 1e-8
    metrics["status"] = "applied"
    metrics["affected_vertex_count"] = int(changed.sum())
    metrics["smoothing_amount"] = amount
    metrics["smoothing_iterations"] = iterations
    metrics["seam_weight_lock"] = seam_metrics
    return replace(
        correspondence,
        joint_indices=joint_indices,
        weights=weights,
        dominant_joints=joint_indices[:, 0],
        seam_weight_lock=seam_metrics,
    ), metrics
