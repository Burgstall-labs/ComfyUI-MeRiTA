# ComfyUI-MeRiTA

**Me**sh, **Ri**g, **T**exturize, **A**nimate. One character sheet and one motion video become a textured, rigged and animated GLB, with ordinary ComfyUI workflows.

| Workflow | In | Out |
|---|---|---|
| `01_MeRiTA_Generate` | character sheet | a reusable character folder |
| `02_MeRiTA_Animate` | character folder + motion video | animated GLB |
| `03_MeRiTA_Full` | character sheet + motion video | both, in one Run |

Create a character once. After that only Animate runs: no new geometry, no new texture, and it needs none of the generation models or node packs.

## Before you use the results

The texture step runs **FLUX.2 Klein base 9B**, which Black Forest Labs publishes under a **non-commercial licence**. Read that licence before using Generate or Full for paid work. The other models have their own terms; see [DEPENDENCIES.md](DEPENDENCIES.md). Products that integrate Hi3D must show "Powered by Hi3D 1.0".

## Install

Tested on Linux with Python 3.12, PyTorch 2.9.1 (CUDA 13.0) and an RTX 5090 (32 GB). See [DEPENDENCIES.md](DEPENDENCIES.md) for the exact versions. Other systems are untested. Generate and Full also need a desktop session (X display) with OpenGL 3.3 on the same machine, because UltraTex renders with it.

1. Update ComfyUI. It must have the *Pixal3D*, *SAM3D Body*, *Remesh Mesh* and *Unwrap Mesh* nodes (tested: 0.44.0). `torch`, `torchvision` and `torchaudio` must come from the same release (tested: 2.9.1, 0.24.1, 2.9.1); a mismatched `torchaudio` stops Generate at the Hi3D step.
2. Unpack this package to `ComfyUI/custom_nodes/ComfyUI-MeRiTA` and install its requirements with ComfyUI's Python:

   ```
   pip install -r custom_nodes/ComfyUI-MeRiTA/requirements.txt
   ```
3. Install the node packs, at these versions:

   ```
   cd custom_nodes
   git clone https://github.com/Burgstall-labs/ComfyUI-SAM3D-BodyMod
   git -C ComfyUI-SAM3D-BodyMod checkout 53574d7
   # only for Generate and Full:
   git clone https://github.com/T8mars/Comfyui-Hi3d-T8
   git -C Comfyui-Hi3d-T8 checkout 7384849
   git clone https://github.com/visualbruno/ComfyUI-UltraTex
   git -C ComfyUI-UltraTex checkout 1f23923
   pip install -r Comfyui-Hi3d-T8/requirements.txt -r ComfyUI-UltraTex/requirements.txt
   ```
4. Optional, for the eyelid fix. MediaPipe is installed without its dependencies because its OpenCV package replaces the one other nodes use:

   ```
   pip install --no-deps mediapipe==1.2.2
   pip install absl-py "flatbuffers~=25.9" matplotlib opencv-python-headless
   ```

   Skip `opencv-python-headless` if `import cv2` already works. Without MediaPipe the animation is still made, and the report says `eyelid_relax: skipped`.
5. Download the models yourself into the folders listed in [DEPENDENCIES.md](DEPENDENCIES.md). No node of this package downloads anything.
6. Restart ComfyUI and open the files in `example_workflows/`.

## Character sheet

One image with four full-body figures side by side: **front, right side, back, left side**. *Right side* means the character's right side, with the nose pointing to the right edge of the image; *left side* has the nose pointing left.

- plain light background, and empty background between the figures
- the same pose in all four: arms about 55° out from the body, fingers apart, lips closed
- each figure at least 800 pixels tall

Arms close to the body still run, but leave folds in the armpits. A sheet without exactly four separate figures is rejected with an explanation.

## Motion video

One person, whole body and feet in view, one uncut shot. The GLB keeps the frame rate and speed of the video and starts with 12 frames of rest pose and 24 frames of transition.

## The character folder

```
output/merita/character_00001/
  character.glb    static textured mesh, about 1 unit tall, Y up, facing +Z
  front.png        front view used to fit the body
  character.json   format version, checksums, recipe and model names
```

Copy the whole folder under `input/merita/` or `output/merita/` of any ComfyUI that has this package, refresh the page and pick it in *Load Character*. Files that were changed or swapped are rejected. Other GLB files are not supported as characters.

## Output

`output/merita/animated_00001_.glb` holds the mesh, 4096 px texture, skeleton and animation, in metres. `animated_00001_.json` beside it reports what the finishing steps did.

## Known limits

- Faces do not animate, and there is no cloth simulation: skirts and loose sleeves follow the legs and arms.
- Fingers follow the video only as well as SAM 3D Body sees them.
- Only a 32 GB graphics card has been tested. There Generate and Full peaked at 27 GB of VRAM and need about 50 GB of system RAM; Animate peaked at 12 GB of VRAM and 17 GB of RAM.
- Feet stay within about 1.5 cm of the floor (measured on a squat and a side-stepping dance). Real jumps are only followed when the camera sees the body rise, and the jump arc is approximate.
- Forearm direction stays 6 to 11 degrees off the character's own forearm, because the rest pose comes from one front view. How far an arm reaches toward the camera is estimated.
- Colours can drift on the sides and back. Dark hair, for example, can come out lighter than in the sheet.
- Repeating a run gives nearly the same motion, not the same bytes: within about 1 mm for almost every point on one installation. Between two installations with different library versions 99 % of points stayed within 3 mm, with single spots up to 22 mm apart.

Times on an RTX 5090 for a 5 second video: Generate about 4 minutes, Animate about 5, Full 9 to 12. Most of Animate is CPU work.

## Tests and workflow files

```
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests
python scripts/build_workflows.py http://127.0.0.1:8188   # rebuilds example_workflows with the ComfyUI frontend
```

Files in `example_workflows/api/` are the same graphs for the ComfyUI API.
