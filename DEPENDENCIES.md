# Dependencies, models and rights

Checked on 2026-12-18 to 2026-12-20 from the public model cards and repositories. This is a summary, not legal advice. **REVIEW** marks a point nobody has settled yet. *Running* a model and *using its output* are separate questions; read each licence for both.

## Software

| What | Tested version | Licence | Needed by |
|---|---|---|---|
| This package | 0.1.0 | AGPL-3.0-or-later, or a separate commercial licence | all |
| ComfyUI | 0.44.0, commit `fb2b26fd`, frontend 1.58.5 | GPL-3.0 | all |
| Python / PyTorch | 3.12.3 / 2.9.1+cu130 | PSF / BSD-3-Clause | all |
| [ComfyUI-SAM3D-BodyMod](https://github.com/Burgstall-labs/ComfyUI-SAM3D-BodyMod) | 0.2.0, `53574d7` | Apache-2.0 | Animate, Full |
| [Comfyui-Hi3d-T8](https://github.com/T8mars/Comfyui-Hi3d-T8) | `7384849` | MIT for its own code; bundled Hi3D code: Hi3D Open License 1.0 | Generate, Full |
| [ComfyUI-UltraTex](https://github.com/visualbruno/ComfyUI-UltraTex) | `1f23923` (later versions bake differently) | MIT, bundled SLA: Apache-2.0 | Generate, Full |
| trimesh, scipy, numpy, Pillow, rtree | see `requirements.txt` | MIT, BSD, BSD, MIT-CMU, MIT | all |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | 1.2.2 | Apache-2.0 | Animate, Full (optional eyelid fix) |

## Models

Folders are under `ComfyUI/models/`. Nothing is downloaded automatically.

| File | Folder | Download | Licence | Needed by |
|---|---|---|---|---|
| `birefnet.safetensors` | `background_removal` | [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) | MIT | Generate, Full |
| `dino_v3_L_naf_fp32.safetensors` | `clip_vision` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) | The repository says MIT, but the file holds DINOv3 weights: DINOv3 License. **REVIEW** | Generate, Full |
| `pixal3d_multiview_int8_convrot.safetensors` | `diffusion_models` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) | MIT | Generate, Full |
| `trellis_2_shape_vae_bf16.safetensors` | `vae` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) | MIT | Generate, Full |
| `hi3d/`, `dino/`, `clip/` (whole folders) | `Hi3D` | [t8star/Hi3d-Comfy](https://huggingface.co/t8star/Hi3d-Comfy), revision `6ae7235` | Hi3D Open License 1.0; DINOv2 Apache-2.0; CLIP MIT | Generate, Full |
| `flux-2-klein-base-9b-fp8.safetensors` | `diffusion_models` | [black-forest-labs/FLUX.2-klein-base-9b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8) (accept the terms there) | **FLUX Non-Commercial License** | Generate, Full |
| `flux2-vae.safetensors` | `vae` | [Comfy-Org/UltraTex](https://huggingface.co/Comfy-Org/UltraTex) | Apache-2.0 according to the Hi3d-T8 notices; the repository says FLUX Non-Commercial. **REVIEW** | Generate, Full |
| `qwen_3_8b_fp8mixed.safetensors` | `text_encoders` | [Comfy-Org/Flux-2-Klein-9B](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B) | Qwen3-8B is Apache-2.0; the repository says FLUX Non-Commercial. **REVIEW** | Generate, Full |
| `ultratex_flux2.safetensors` (`flux2/lora/dit_lora.safetensors`, renamed) | `loras` | [ModelScope Yibo-Zhang/UltraTex](https://www.modelscope.ai/models/Yibo-Zhang/UltraTex) | UltraTex code is MIT; a LoRA of FLUX.2 Klein falls under the FLUX Non-Commercial License. **REVIEW** | Generate, Full |
| `ultratex_flux2_decoder.pt` (`flux2/decoder.pt`, renamed) | `ultratex` | same | same, **REVIEW** | Generate, Full |
| `sam_3d_body_dinov3_int8_convrot.safetensors` | `detection` | [Comfy-Org/sam-3d-body](https://huggingface.co/Comfy-Org/sam-3d-body) | SAM License; it also bounds some uses. The MHR body model inside is Apache-2.0 | Animate, Full |
| `face_landmarker.task` | `mediapipe` | [Google](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) | Apache-2.0 | Animate, Full (optional) |

### What this means in practice

- **Generate and Full use FLUX.2 Klein base 9B.** Its licence is non-commercial. Results may be used for any purpose except training a competing model, but running the model commercially needs a licence from Black Forest Labs. It also asks for a content filter or a review of results before sharing.
- **Hi3D** allows commercial use. A commercial product or service that integrates it must show "Powered by Hi3D 1.0" with a link to http://hi3d.ai/, and large products need a separate licence (200,000 monthly users or USD 1,000,000 monthly revenue). A finished 3D file alone does not carry the display duty.
- **SAM 3D Body** has its own licence with use restrictions and terms for redistribution.
- **Your inputs** need their own rights: the character sheet, the person in the motion video, and the video itself.

## Checksums (SHA-256) of the tested files

```
9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154  background_removal/birefnet.safetensors
4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f  clip_vision/dino_v3_L_naf_fp32.safetensors
6b1eb3328930d921d3b57508d9c46cceec1c174dcedeebc14f176ab67d49f477  diffusion_models/pixal3d_multiview_int8_convrot.safetensors
a9f5028c24a7a96f4f45beb883aad287d9bccc246227a6803edc898ddda42cf4  diffusion_models/flux-2-klein-base-9b-fp8.safetensors
de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4  vae/trellis_2_shape_vae_bf16.safetensors
d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5  vae/flux2-vae.safetensors
abad16806e0cbabc54e0325d6565847443fe396d5f0be38bb3cd3fe75a1201d6  text_encoders/qwen_3_8b_fp8mixed.safetensors
3b1915177a81bc2ab43f501355bf39113df0128e6cbc6fedf8b8621d5e06a01c  loras/ultratex_flux2.safetensors
981dc4c52481687c6da4e6211617615a2b2bcc33456e1953ee6c5478aa00025b  ultratex/ultratex_flux2_decoder.pt
ba8d4c34a81bc072b3f53db5241074d370b26e3b72ae793630be5344efd28934  detection/sam_3d_body_dinov3_int8_convrot.safetensors
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  mediapipe/face_landmarker.task
8ba88311dccf23463c6e10dd0d3bd5e0c5c35d1608c6f466413b6428b5ad8e56  Hi3D/hi3d/transformer_512/model.safetensors
a2ca5e44dde51cacecd59b42fceeb5f14e75d55e6dd047337752c4e6f281008c  Hi3D/hi3d/transformer_1024/model.safetensors
605d207c77f8db0b33c567a5861252f0090cf3c3604dfda1cfee09e8f0b53f3e  Hi3D/hi3d/vae/model.safetensors
399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23  Hi3D/dino/model.safetensors
a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb  Hi3D/clip/model.safetensors
```
