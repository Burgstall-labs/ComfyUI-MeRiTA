# ComfyUI-MeRiTA

**Me**sh, **Ri**g, **T**exturize, **A**nimate. One character sheet and one motion video become a textured, rigged and animated GLB, with ordinary ComfyUI workflows.

<p align="center">
  <a href="https://github.com/Burgstall-labs/ComfyUI-MeRiTA/releases/download/v0.2.0/ComfyUI-MeRiTA-0.2.0-video.mp4"><img src="docs/preview.webp" width="480" alt="MeRiTA 0.2.0: a video of a person beside the 3D character that moves its body and face in the same way, then the characters doing karate kicks"></a><br>
  <b><a href="https://github.com/Burgstall-labs/ComfyUI-MeRiTA/releases/download/v0.2.0/ComfyUI-MeRiTA-0.2.0-video.mp4">▶ Get the whole video (1 minute, 29 MB, sound on!)</a></b><br>
  <sub>Characters, motion videos and music are AI-generated. Powered by Hi3D 1.0.</sub>
</p>

> [!IMPORTANT]
> ## Version 0.2.0 is a MAJOR update: now the face acts too
>
> In the first release the body followed the video, but the face did not move at all. Now **one ordinary video drives both the body and the face**. Any video of a person, any character of yours, one GLB out.
>
> - **A living face:** jaw, lips, tongue, eyelids, brows and gaze follow the actor, and the character gets the teeth, tongue and eyeballs that the generated mesh does not have.
> - **Much better hair:** made from AI-made portraits of your own character. Glasses, caps and beards work too.
> - **A better body:** trousers stay in one piece in a high kick, hands rest on the body where the actor's do, feet stand on the floor, and big hair no longer shrinks the character.
> - **Still free, open source and fully local:** no mocap suit, no markers, no manual rigging, no cloud. It all runs on your own graphics card.
>
> The moving face is the new workflow `04_MeRiTA_Animate_Head`. It is experimental and made for short and medium hair; [long hair is out of scope](#known-limits). Characters made with 0.1.0 work as they are: just run Animate again. The AI models keep their own licences, and [two of them are not for commercial use](#before-you-use-the-results).
>
> **New in 0.2.1:** optional [better skin](#better-skin-optional) with folds and pores, animated heads that open and play in F3D, and a fix for hair that failed on some characters.
>
> **[Download 0.2.1 and read what changed](https://github.com/Burgstall-labs/ComfyUI-MeRiTA/releases/tag/v0.2.1)** · [What 0.2.0 brought](https://github.com/Burgstall-labs/ComfyUI-MeRiTA/releases/tag/v0.2.0) · [Install](#install) · [How the moving face works](#moving-face-and-hair)

| Workflow | In | Out |
|---|---|---|
| `01_MeRiTA_Generate` | character sheet | a reusable character folder |
| `02_MeRiTA_Animate` | character folder + motion video | animated GLB |
| `03_MeRiTA_Full` | character sheet + motion video | both, in one Run |
| `04_MeRiTA_Animate_Head` **(new)** | character folder + its character sheet + motion video | animated GLB with a moving face and hair from AI-made portraits (optional, experimental) |

Create a character once. After that only Animate runs: no new geometry, no new texture, and it needs none of the generation models or node packs.

## What it does

Press Run once and a flat picture of a character gets up and dances. There is no modelling, no weight painting, no manual rigging and no Blender step in between, and it all runs on your own computer.

**A real 3D character, not a video**
- About 700,000 triangles, a 4096 px texture and a 221-joint skeleton with fingers, in one ordinary GLB file you can look at from every side.
- All four views of the sheet guide the geometry, so the back is not a guess.
- The character keeps its own clothes, hair and hands. Its finger joints are fitted inside its own fingers instead of swapping in standard hands.

**Motion from any ordinary video**
- One camera, one person, no suit, no markers.
- The character moves with its own bone lengths, not those of the person in the video.
- Travel across the floor is recovered from the foot contacts, and the lean that a single camera adds is taken out without flattening real bends.

**Clean-up that normally takes an animator**
- Planted feet stay put, crouches stay on the ground, and feet roll over the toes when they leave it.
- If the video never shows the legs, the character stands on them instead of kicking about at random.
- Arms that would sink into a wider body are turned out of it.
- A shirt hem follows the hips instead of flapping along with the thighs, the crotch of the trousers stays on the pelvis in a high kick, and the neck and arms bend without hard seams.
- Protruding eyelid rims are smoothed.
- Every run writes a report of what these steps changed.

**A moving face and better hair (optional, workflow 04)**
- The face of the video moves the face of the character: jaw, lips, tongue, lids, brows and gaze, with teeth, a tongue and eyeballs that the generated mesh does not have.
- The head keeps its shape, ears and neck. Only the front of the face is replaced, and its colours come from portraits made from your own character sheet.
- The head is held as in the video. The body estimator alone can be off by 10 degrees and more in how far a head is bowed, so the face in the video and the face of the character are compared and the difference is taken out. This needs workflow 04.
- The lumpy generated hair becomes a smooth body that carries the hair of the AI-made portraits, with fine strands on top.
- The border between collar and skin is moved onto the crease of the garment, and crumpled or wrongly coloured single triangles of the generated surface are smoothed or recoloured.
- The expressions are morph targets in the same GLB, so other programs can drive them too. The file is checked with the Khronos glTF validator, rendered in Blender and played in F3D and in a browser (model-viewer); game engines are untested. *Build Moving Face* has a switch `wrinkle_colour`, off by default, that darkens the wrinkles as they deepen. It uses the extension `KHR_animation_pointer`, and some programs, F3D for one, then play no animation at all.

**Make once, reuse**
- A finished character is a portable folder with checksums. Give it a new video and you get a new animation, without running any of the generation models again.

### What is new here

The large models come from others, and they are excellent: Pixal3D, Hi3D, UltraTex and SAM 3D Body are all credited [below](#upstream-projects-and-licences). MeRiTA is what makes them work as one chain: 20 nodes that line up the models, each with its own idea of scale and pose, bind the result to a skeleton, and repair what goes wrong when a generated, dressed character has to move like a real person.

It took from July to December 2026 and more than 200 logged test runs. Three findings did the most:

- **Size the character by its picture, not its surface.** Fitting a dressed character to an unclothed body model quietly shrinks it, by up to 9 % in our tests and by a quarter under very big hair, and the shoulders then tear the sleeves. A shrunken character also leans, by up to 5 degrees, so the lean is measured again at the right size and without the hair. Matching the front view instead cut the torn edges on the worst character from 1043 to 348.
- **Torn armpits start in the source image.** With arms held about 55° out, the model no longer fuses them to the body. No amount of weight fixing did the same.
- **The rest pose decides the elbows.** One front view cannot show how far a forearm points at the camera, so the arms are fitted to the character before binding.

We also tried and dropped other routes, among them SkinTokens for the skinning, projecting the source pictures straight onto the mesh, and two-pass texturing. What is left is what held up. It is still version 0.2, so please read the [known limits](#known-limits) too.

## Before you use the results

The texture step runs **FLUX.2 Klein base 9B**, which Black Forest Labs publishes under a **non-commercial licence**. Read that licence before using Generate or Full for paid work. The other models have their own terms; see [Upstream projects and licences](#upstream-projects-and-licences). Commercial products that integrate Hi3D must show "Powered by Hi3D 1.0".

The optional workflow 04 makes its portraits with **Qwen-Image-2.1**, whose licence allows research and evaluation only. Commercial use needs a licence from its makers. Its optional skin step, switched off by default, runs **Ideogram 4.6**, which is for non-commercial use only.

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
5. Optional, for the moving face and hair (workflow 04, Python 3.11 or newer):

   ```
   pip install ai-edge-litert==2.5.0 threadpoolctl opencv-python-headless
   ```

   Skip `opencv-python-headless` if `import cv2` already works. The face detector runs on the graphics card through Vulkan; without a Vulkan driver it uses the CPU and takes about 2 seconds per frame.
6. Download the models yourself into the folders listed in [DEPENDENCIES.md](DEPENDENCIES.md). No node of this package downloads anything.
7. Restart ComfyUI and open the files in `example_workflows/`.

## Character sheet

One image with four full-body figures side by side: **front, right side, back, left side**. *Right side* means the character's right side, with the nose pointing to the right edge of the image; *left side* has the nose pointing left.

- plain light background, and empty background between the figures
- the same pose in all four: arms about 55° out from the body, fingers apart, lips closed
- hair that hangs the same way in all four, for example a ponytail behind the back in each
- each figure at least 800 pixels tall

Arms close to the body still run, but leave folds in the armpits. A sheet without exactly four separate figures is rejected with an explanation.

## Motion video

One person, whole body and feet in view, one uncut shot, with the person in every frame. The GLB keeps the frame rate and speed of the video and starts with half a second of rest pose and one second of transition (12 and 24 frames at 24 fps).

If other people are in the picture, track the right one first: *Run SAM3 Video Track* with a short text such as `man in white` and `max_objects` 1, connected to `track_data` of *Run SAM3D Body Prediction*. For the face, crop the video to that person's head with *Crop Image* before *Follow Face in Video*.

## The character folder

```
output/merita/character_00001/
  character.glb    static textured mesh, about 1 unit tall, Y up, facing +Z
  front.png        front view used to fit the body
  character.json   format version, checksums, recipe and model names
```

Copy the whole folder under `input/merita/` or `output/merita/` of any ComfyUI that has this package, refresh the page and pick it in *Load Character*. Files that were changed or swapped are rejected. Other GLB files are not supported as characters.

## Moving face and hair

`04_MeRiTA_Animate_Head` does everything `02_MeRiTA_Animate` does and then works on the head. It needs the character folder and the character sheet that the character was made from. Use it for characters with short or medium hair; long hair, ponytails and braids are [out of scope](#known-limits).

1. The heads are cut out of the sheet, and Qwen-Image-2.1 turns them into seven larger portraits: front, both sides and back, and the first three once more with the hair tied back. Long hair is measured on the sheet and gets three more pictures that hold all of it. If SAM 3.1 finds glasses, the first three portraits are also made without them.
2. Google's GNM head model is fitted to the portraits and to the animated character.
3. The face in the motion video is measured frame by frame. For better expressions connect a close-up that starts at the same moment to *Follow Face in Video*, and its frame rate to `fps`. A longer close-up is cut, after a shorter one the face goes back to rest. Moments in which the face cannot be seen are bridged, but at least half of the frames must show it. The face should rest in the first five frames. If the video does not start at rest, connect one picture of the same person with a calm face and a closed mouth to `rest` of the same node, for example a frame from elsewhere in the video. When the character is the person in the video, the character's own front picture is the better `rest`: the face then takes the look of every frame as it is, not only the change from one frame of the video.
4. *Build Moving Face* replaces the front of the face, *Portrait Hair* the hair. Leave *Portrait Hair* out if you want to keep the generated hair.
5. Glasses would bend with every smile if they stayed part of the face. *Take Off Glasses* gives the face step the portraits without them, and *Portrait Hair* puts a stiff pair back on, shaped and coloured after the portraits. It keeps clear of the cheeks when they rise in a laugh.

Look at the portraits before you use the result: the character gets the face they show. Every run draws new ones; set the four seeds to *fixed* when you like them.

Image models often draw the face a little wider in a small sheet than in the picture the sheet was made from. If you still have that larger picture of the standing figure, load it with a Load Image node and connect it to `front` of *Crop Heads* in place of the front view of the sheet. On our test character the face was then 3 % narrower and the eyes 2 % closer together, which is nearer to the original picture.

### Better skin (optional)

Portraits come with the light of a photo studio: shine on the forehead, shadow beside the nose. Painted on a face, that light stays when the head turns. The group *OPTIONAL: skin without light* takes it out. **Ideogram 4.6** with two LoRAs makes a base colour picture and a surface normal picture of each portrait, *Take Out Light* paints the face from the first, and *Build Moving Face* turns the second into folds and pores that react to the lights of your scene. The shape and the movement of the face do not change.

The group is saved switched off. It needs **ComfyUI 0.48.0 or newer**, the first version that runs Ideogram 4.6. Install its models ([DEPENDENCIES.md](DEPENDENCIES.md)), select its nodes and press **Ctrl+B**. It makes nine more pictures, which took about 3 minutes on an RTX 5090. Ideogram 4.6 and the LoRAs are for **non-commercial use only**. The folds are drawn by an image model: look for wrinkles that your character should not have, and change the seed or leave the group off if you find some.

## Output

`output/merita/animated_00001_.glb` holds the mesh, 4096 px texture, skeleton and animation, in metres. `animated_00001_.json` beside it reports what the finishing steps did. Workflow 04 also saves `animated_head_00001_.glb`, about 240 to 420 MB because of the hair strands and the expressions.

## Known limits

- Faces only move with workflow 04, and there is no cloth simulation: skirts and loose sleeves follow the legs and arms.
- Workflow 04 was developed on these eleven characters, so expect more small flaws on yours: short, curly and very curly hair, two with hair down to the back, two with a ponytail or braid, full beards, a cap, clear glasses and sunglasses. Other hats and animals are untested. A bald head skips the hair step. Dark sunglasses become one opaque piece, as the portrait shows them. One-sided smiles, raised brows and wide-open eyes come out weaker than in the video. Teeth, tongue and the inside of the mouth are the same set on every character. From close by, the cut-out edge of the hair looks a little ragged, and small marks can stay on the neck, before the ears and on the frame of glasses, and ears that the generator melted into the hair stay misshapen.
- **Long hair is out of scope.** Workflow 04 is made for short and medium hair, wide curls included. Hair below the shoulders, ponytails and braids run through, but only as one stiff piece: they follow the head and the back and do not swing, a shoulder that rises can come through them, and their ends are ragged from close by.
- Hair has to hang the same way in all four views of the character sheet. When a ponytail lies over the shoulder in the front view and behind the back in the others, the step removes most of the stain that this leaves on the shirt, but pale patches can stay beside the hair.
- In a full-body video the face is small. The expressions then come out right in general but without fine detail; use a close-up for more.
- Fingers follow the video only as well as SAM 3D Body sees them.
- Only a 32 GB graphics card has been tested. There Generate and Full peaked at 27 GB of VRAM. They use more than 50 GB of system RAM with ComfyUI's default settings; started with `--cache-none`, Full peaked at 44 GB. Animate peaked at 12 GB of VRAM and 17 GB of RAM.
- Legs that the video does not show are not guessed: the character simply stands. It is meant for close-ups and videos cut at the waist.
- Feet stay within about 1.5 cm of the floor (measured on a squat and a side-stepping dance). Real jumps are only followed when the camera sees the body rise, and the jump arc is approximate.
- The motion uses the character's own bone lengths, and arms that would sink into a wider body are turned outwards. A hand that lay on the actor's body lies on the character's too. Sleeves and the inside of the upper arm can still overlap the body next to the armpit, and cloth there stretches when the arms reach forward.
- The character is sized by its front view. If its outline cannot be told from the background (white clothes on white), the log warns and the size comes from the body surface instead, which makes bulky clothes fit too small.
- Forearm direction stays 6 to 11 degrees off the character's own forearm, because the rest pose comes from one front view. How far an arm reaches toward the camera is estimated.
- Colours can drift on the sides and back. Dark hair, for example, can come out lighter than in the sheet.
- Repeating a run gives nearly the same motion, not the same bytes: within about 1 mm for almost every point on one installation. Between two installations with different library versions 99 % of points stayed within 3 mm, with single spots up to 22 mm apart.

Times on an RTX 5090 for a 5 second video: Generate about 4 minutes, Animate 5 to 11, Full 10 to 14. Most of Animate is CPU work. Workflow 04 took 11 to 27 minutes in all for a 10 second video, from a fresh start of ComfyUI to the finished GLB (three characters). It peaked at 30 GB of VRAM and 22 GB of RAM, up to 37 GB with the file cache; plan for 45 GB.

## Licence

This package is free software under the **GNU AGPL-3.0-or-later** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). If those terms do not suit you, a separate commercial licence is available from Burgstall Labs. Either one covers only this package's own code. The models and projects below keep their own terms, so a commercial licence for MeRiTA does not make FLUX.2 Klein usable commercially.

**For a commercial licence or a custom commercial adaptation, write to [licensing@burgstall-labs.com](mailto:licensing@burgstall-labs.com).** For bugs and questions, please open an issue.

## Upstream projects and licences

This package holds only its own code. It calls the projects below when you have installed them, and it neither includes nor downloads their code or weights. Each licence covers the part named on its row and nothing else, whatever licence this package has. Holders are named as in each project's own licence or notice; "not named" means the licence file leaves the holder blank. Checked on 2026-12-20 to 2026-12-23.

**Powered by Hi3D 1.0**: [hi3d.ai](http://hi3d.ai/)

### Models

| Model | Rights holder | Licence | The licence covers | Used by |
|---|---|---|---|---|
| [FLUX.2 Klein base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | Black Forest Labs Inc. | **FLUX Non-Commercial License** | the texture model and everything derived from it. Running it is limited to non-commercial use | Generate, Full |
| [UltraTex](https://github.com/yiboz2001/UltraTex) LoRA and decoder | Yibo Zhang | MIT for the code; as derivatives of FLUX.2 Klein, the weights also fall under the **FLUX Non-Commercial License** | texture method and weights | Generate, Full |
| FLUX.2 VAE | Black Forest Labs Inc. | Apache-2.0 or FLUX Non-Commercial: sources disagree, see [DEPENDENCIES.md](DEPENDENCIES.md) | image encoder and decoder of the texture step | Generate, Full |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Alibaba Cloud | Apache-2.0 | text encoder of the texture step | Generate, Full |
| [Pixal3D](https://github.com/TencentARC/Pixal3D) | Tencent | MIT | model for the first geometry | Generate, Full |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | Microsoft Corporation | MIT | shape decoder used with Pixal3D | Generate, Full |
| [DINOv3](https://github.com/facebookresearch/dinov3) | Meta | DINOv3 License, with use restrictions | image features for Pixal3D | Generate, Full |
| [NAF](https://github.com/valeoai/NAF) | not named (repository of Valeo.ai) | Apache-2.0 | feature upsampling, in the same file as DINOv3 | Generate, Full |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | ZhengPeng | MIT | background removal | Generate, Full |
| [Hi3D 1.0](https://github.com/hi3d-official/Hi3Dv1.0) | OCEANO HK HOLDING LIMITED | Hi3D Open License 1.0 | weights and own code of the geometry refinement | Generate, Full |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Meta | Apache-2.0 | image encoder inside Hi3D | Generate, Full |
| [CLIP](https://github.com/openai/CLIP) | OpenAI | MIT | image encoder inside Hi3D | Generate, Full |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) | Meta | SAM License, with use restrictions | body shape and pose from images and video | Animate, Full |
| [MHR](https://github.com/facebookresearch/MHR) | not named (repository of Meta) | Apache-2.0 | body model and skeleton, also inside the exported GLB as joints and weights | Animate, Full |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face Landmarker | Google | Apache-2.0 | face points for the optional eyelid fix, library and model | Animate, Full |
| [GNM](https://github.com/google/GNM) head model, GLR and GMR | Google | Apache-2.0 | head shape with mouth, teeth, tongue and eyes, also inside the exported GLB; face landmarks and expressions from pictures | Animate Head |
| [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Hangzhou Tongyi Laboratory Technology Co., Ltd. | **Qwen Research License** | the portraits. Running it is limited to research and evaluation | Animate Head |
| [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Alibaba Cloud | Apache-2.0 | text encoder of the portraits | Animate Head |
| [Ideogram 4.6](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | Ideogram | **Ideogram Non-Commercial Model Agreement** | pictures of the skin without light and of its surface | Animate Head (optional, off by default) |
| [Schematic LoRAs for Ideogram 4.6](https://huggingface.co/MatatabiAI/ideogram-4.6-schematic-lora) | MatatabiAI | **Ideogram Non-Commercial Model Agreement** | the same | Animate Head (optional, off by default) |
| [SAM 3.1](https://huggingface.co/facebook/sam3.1) | Meta | SAM License, with use restrictions | finds hair and ears in the portraits | Animate Head |

### Software

| Project | Rights holder | Licence | The licence covers |
|---|---|---|---|
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | Comfy Org and contributors | GPL-3.0 | the host program and its built-in nodes |
| [Comfyui-Hi3d-T8](https://github.com/T8mars/Comfyui-Hi3d-T8) | Hi3D Workbench contributors | MIT | its own node code, not the Hi3D code it bundles |
| SPARC3D, in the Hi3D code | The SPARC3D Authors | Apache-2.0 | the original parts of the refinement code |
| [TRELLIS](https://github.com/microsoft/TRELLIS), in the Hi3D code | Microsoft Corporation | MIT | sparse transformer |
| [Pointcept](https://github.com/Pointcept/Pointcept), in the Hi3D code | Pointcept | MIT | point structure and decoder |
| [O-CNN](https://github.com/octree-nn/ocnn-pytorch), in the Hi3D code | Peng-Shuai Wang | MIT | point ordering |
| [FlexiCubes](https://github.com/nv-tlabs/FlexiCubes), in the Hi3D code | NVIDIA | Apache-2.0 | surface extraction |
| [ComfyUI-UltraTex](https://github.com/visualbruno/ComfyUI-UltraTex) | Yibo Zhang | MIT | texture nodes |
| [SLA](https://github.com/thu-ml/SLA), in ComfyUI-UltraTex | SLA team | Apache-2.0 | sparse attention |
| [ComfyUI-SAM3D-BodyMod](https://github.com/Burgstall-labs/ComfyUI-SAM3D-BodyMod) | Burgstall Labs; parts by others, see its NOTICE | Apache-2.0 | body shape nodes |
| [PyTorch](https://github.com/pytorch/pytorch) | Facebook, Inc. and contributors | BSD-3-Clause | tensor library |
| [NumPy](https://github.com/numpy/numpy) | NumPy Developers | BSD-3-Clause | Python library |
| [SciPy](https://github.com/scipy/scipy) | Enthought, Inc. and SciPy Developers | BSD-3-Clause | Python library |
| [Pillow](https://github.com/python-pillow/Pillow) | Secret Labs AB, Fredrik Lundh, Jeffrey A. Clark and contributors | MIT-CMU | Python library |
| [trimesh](https://github.com/mikedh/trimesh) | Michael Dawson-Haggerty | MIT | Python library |
| [rtree](https://github.com/Toblerity/rtree) | Sean C. Gillies, Howard Butler and contributors | MIT | Python library |
| [LiteRT](https://github.com/google-ai-edge/LiteRT) (`ai-edge-litert`) | Google | Apache-2.0 | runs the face detector of workflow 04 |
| [OpenCV](https://github.com/opencv/opencv-python) | OpenCV team and contributors | Apache-2.0 | picture processing in workflow 04 |
| [threadpoolctl](https://github.com/joblib/threadpoolctl) | threadpoolctl contributors | BSD-3-Clause | keeps the threads of workflow 04 from waiting for each other |

### Conditions to know

- **FLUX.2 Klein 9B:** only Generate and Full run it; Animate does not. The licence allows the finished results to be used for any purpose, also commercially, except to train a competing model. It requires a content filter or a review of the results before you share them, and an AI disclosure where the law asks for one. Commercial use of the model needs a licence from [Black Forest Labs](https://bfl.ai/licensing).
- **Qwen-Image-2.1:** only workflow 04 runs it. The licence allows research and evaluation; for commercial use ask its makers for a licence. If you use its results to train or improve an AI model that you distribute, the documentation of that model must say "Built with Qwen" or "Improved using Qwen".
- **Ideogram 4.6 and the schematic LoRAs:** only the optional skin group of workflow 04 runs them, and it is saved switched off. The licence is non-commercial.
- **Hi3D:** commercial use is allowed. A commercial product or service that integrates it must show "Powered by Hi3D 1.0" with the link above, and one with over 200,000 monthly users or at least USD 1,000,000 monthly revenue needs a separate licence. A finished 3D file does not carry the display duty.
- **SAM 3D Body, SAM 3.1 and DINOv3:** commercial use is allowed. Military, weapons, nuclear and espionage uses are not, and a research publication must acknowledge them. Passing the weights on requires their licence text.

Exact files, versions, checksums and open licence questions are in [DEPENDENCIES.md](DEPENDENCIES.md).

## Tests and workflow files

```
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests
python scripts/build_workflows.py http://127.0.0.1:8188   # rebuilds example_workflows with the ComfyUI frontend
```

Files in `example_workflows/api/` are the same graphs for the ComfyUI API.
