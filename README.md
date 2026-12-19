# 😺NKD Qwen Tools

All-in-one nodes for **Qwen Image 2.1** in ComfyUI. One node prepares everything the sampler needs, another finishes the image after it, and a third gives you per-reference control in between. Text-to-image, editing with up to 16 reference images, inpainting and detailing all run through the same two nodes.

```mermaid
flowchart LR
    PRE["**NKD Qwen**<br/>**Presampling**"]:::nkd --> RC["**NKD Qwen**<br/>**Reference Control** ×N"]:::nkd
    RC --> SAMP(["your sampler chain"]):::external
    SAMP --> POST["**NKD Qwen**<br/>**Postsampling**"]:::nkd
    PRE -. bundle .-> POST

    classDef nkd fill:#3b3b6b,stroke:#8ab4ff,stroke-width:2px,color:#fff
    classDef external fill:#2d2d2d,stroke:#888,color:#eee
```

<!-- hero video goes here -->

| Node | What it does |
|---|---|
| [😺NKD Qwen Presampling](docs/reference.md#nkd-qwen-presampling) | Prompts, reference images, canvas size, mask and detailing in one node. Picks the mode from what you connect. |
| [😺NKD Qwen Postsampling](docs/reference.md#nkd-qwen-postsampling) | Puts the result back onto your original: realign, color match, seamless edges, auto-detected edit region, transparency. |
| [😺NKD Qwen Reference Control](docs/reference.md#nkd-qwen-reference-control) | Strength of one reference image, with an optional per-step curve and a canvas zone it is confined to. |

Every control is listed in the [reference](docs/reference.md).

## Requirements

ComfyUI 0.38.0 or newer. Seamless Edges, Auto-Detect Edit Region and the Smart outpaint fill need `opencv-python`.

## Models

The example workflows load these three files. Put each one in its folder inside `ComfyUI/models/`.

| File | Folder | Size |
|---|---|---|
| [qwen_image_2.1_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_int8_convrot.safetensors) | `diffusion_models` | 7.3 GB |
| [qwen3vl_8b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors) | `text_encoders` | 9.4 GB |
| [qwen_image_2.1_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors) | `vae` | 0.7 GB |

The [same page](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) has full-precision versions of the first two. In Load CLIP, set the type to `qwen_image`. The models come under the [Qwen research license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE), not this pack's.

## Example workflows

Both are in `example_workflows` and in ComfyUI's template browser, under this pack's name. They use only core nodes and this pack.

- **NKD Qwen Tools - Inpaint with Reference**: repaints a masked area following a second image, with Reference Control setting how much that image counts.
- **NKD Qwen Tools - Edit without Mask**: edits from the prompt alone, then finds what changed and keeps the rest of your original untouched.

## Credits

Ideas for reference strength and for realigning drifted edits came from [capitan01R/ComfyUI-qwen_img_2_1_enhancer](https://github.com/capitan01R/ComfyUI-qwen_img_2_1_enhancer) and [ausboss/ComfyUI-AusBoss](https://github.com/ausboss/ComfyUI-AusBoss) (both MIT). The pipeline itself is ported from 😺NKD Klein Tools.

## License

GPL-3.0. See [LICENSE](LICENSE).
