# Reference

The three nodes are stages of one chain, so their controls live on one page.

```mermaid
flowchart LR
    M(["model / clip / vae"]):::input --> PRE["**NKD Qwen Presampling**"]:::nkd
    IMG(["reference images"]):::input -- ref_0, ref_1… --> PRE
    MASK(["mask"]):::input -. optional .-> PRE
    PRE -- model --> RC["**NKD Qwen Reference Control**"]:::nkd
    RC -- model --> KS(["KSampler"]):::external
    PRE -- positive / negative / latent --> KS
    KS --> DEC(["VAE Decode"]):::external
    DEC -- image --> POST["**NKD Qwen Postsampling**"]:::nkd
    PRE -- bundle --> POST
    POST --> OUT(["final image"]):::output

    classDef nkd fill:#3b3b6b,stroke:#8ab4ff,stroke-width:2px,color:#fff
    classDef input fill:#2d2d2d,stroke:#888,color:#eee
    classDef external fill:#2d2d2d,stroke:#888,color:#eee
    classDef output fill:#2d2d2d,stroke:#888,color:#eee
```

## NKD Qwen Presampling

The mode comes from what you connect. No image means text-to-image. An image on `ref_0` means an edit. An image plus a mask means inpainting, and Use Detailing zooms into the masked area first.

The main image and the canvas always share one size. Qwen places its references over the canvas, so a reference of a different size shifts the edit; keeping them equal is what stops that.

Inputs:
- `model`, `clip`, `vae`: a Qwen Image 2.1 set ([files and folders](../README.md#models)). Other models raise an error.
- `positive`, `negative`: the prompts. Qwen likes long, detailed prompts. The negative only does something with CFG above 1.
- `ref_images`: `ref_0` is the image you edit, `ref_1` onward are extra references. Up to 16. Images with transparency are accepted.
- `mask` (optional): white is regenerated, black is kept.

Size:
- Resize (on, shown only with an image on `ref_0`): sizes the canvas from Aspect Ratio and Megapixels. Off works like ComfyUI's own VAE Encode: your image is never rescaled, only trimmed by a few pixels at the edges to the size the model needs. An inpaint comes back at your image's full size; an edit comes back at the trimmed size.
- Aspect Ratio (As Reference): As Reference, Custom, or a named ratio. With no image, As Reference uses the Custom shape.
- Megapixels (2.0, range 0.1 to 6): canvas size, also in text-to-image. Extra references are scaled to the same budget.
- Custom Width / Custom Height (1440): used with Custom.
- Image Fit (Native): what happens when the canvas shape differs from `ref_0`. Native lets the model recompose, Center Crop cuts, Outpaint fits the whole image and fills around it.
- Outpaint Fill (Gray): Gray, Black, White or Smart.
- Slide (0.5): moves the image off-centre for Outpaint and Center Crop.

References:
- Bypass Reference (off): the model ignores the reference images. Useful for a plain img2img or inpaint.
- Reference Strength (1.0, range 0 to 4): how closely the result follows all references. 1 is the model's own balance, 0 ignores their pixels.
- Pack References (off): joins `ref_1` onward into one image before encoding. Faster with many references, less detail per image. While it's on, Reference Control index 1 means the whole pack.

Mask:
- Mask Expand (20), Mask Blur (10): grow and soften the mask.
- Inpaint Blend (1.0): how the soft edge of the mask is regenerated. 1 rebuilds it gradually from the centre outwards, 0 is a plain partial repaint. Only noticeable with some Mask Blur.
- Use Detailing (off): regenerate a zoomed crop around the mask.
- Detail Padding (50): context around the mask in the crop.

Outputs: `model`, `positive`, `negative`, `latent`, `bundle` (for Postsampling), `mask` (expanded and blurred), `ref_0` (your image after Image Fit).

## NKD Qwen Postsampling

Connect the decoded image and the bundle. What it does depends on the mode Presampling picked: a detailing crop is pasted back at the original resolution, an inpaint is composited over the original, and an edit without a mask passes through (or goes through auto-detect).

- Edge Feather (16): width of the soft ring just outside the masked area where the result fades into your original. It hides the seam without touching the regenerated area.
- Match Original Colors (0.0): pulls the regenerated area's colors toward the original.
- Seamless Edges (off): Poisson blend at the edge of the regenerated area. Needs OpenCV.
- Auto-Detect Edit Region (off): for edits without a mask, finds what changed and keeps the rest of the original untouched. Needs OpenCV.
- Edge Softness (2.0), Region Padding (0.0), Fill Inner Gaps (off), Remove Specks (0.1), Extend To Borders (on): tune the detected region. Shown only with auto-detect on.
- Transparent Background (off): only the regenerated area stays opaque.
- Realign To Source (off): Qwen edits often come back slightly zoomed or shifted. This undoes it so the result lines up with your original. Use it for edits that keep the framing.
- Alpha (Discard): Keep outputs the transparency the model generated, and your original's own transparency outside the regenerated area.

Outputs: `image`, `debug_difference` (where the result differs from the original; green overlay with auto-detect).

## NKD Qwen Reference Control

Goes on the model line between Presampling and the sampler. Each node controls one reference; chain one per reference. Setting the same index twice keeps the last one.

- reference_index (1): 0 is `ref_0`, 1 is `ref_1`, in the order connected.
- schedule (optional): a per-step curve in 0 to 1 that multiplies the strength, for example the FLOAT output of NKD Sigmas Curve.
- Strength (1.0, range 0 to 4): 1 is no change, below 1 dilutes, 0 ignores the reference's pixels, above 1 makes it dominate.
- mask (optional): the canvas zone the reference is confined to. Without it the node only sets strength. It is in canvas coordinates, so it does not follow a detailing crop.
- region_weight (1.0, range 0 to 4): strength inside the zone.
- outside_suppression (1.0): 1 keeps the reference only inside the zone, 0 doesn't restrict it.
- region_hardness (0.0): 0 is a soft edge, 1 a hard one. Raise it if the reference bleeds outside the mask.

---

[← All 😺NKD Qwen Tools nodes](../README.md)
