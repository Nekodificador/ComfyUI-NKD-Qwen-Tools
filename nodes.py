from __future__ import annotations
from typing import Optional
import numpy as np
import torch
from comfy_api.latest import io
from comfy_extras.nodes_differential_diffusion import DifferentialDiffusion
from . import families
from .qwen_types import QwenBundle, NKDQwenBundleType
from .image_ops import (
    _resize,
    _resize_auto,
    _resize_lanczos,
    _resize_mask,
    _mask_grow,
    _crop_by_mask,
    _uncrop,
    _resolve_resolution,
    _scale_to_megapixels,
    _megapixels_to_pixels,
    _fit_image_to_canvas,
    _ASPECT_RATIO_OPTIONS,
    _tensor_to_np,
    _np_to_tensor,
    _composite_with_options,
    _auto_detect_composite,
    _realign,
    _collage,
)

_ASPECT_RATIO_KEYS = list(_ASPECT_RATIO_OPTIONS.keys())
_MAX_REFS = 16


class NKDQwenPresampling(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="NKDQwenPresampling",
            display_name="😺NKD Qwen Presampling",
            category="😺NKD Nodes/Qwen",
            description=(
                "All-in-one starting point for a Qwen Image 2.1 workflow. "
                "Connect your model, prompt and reference images, and this node prepares "
                "everything the sampler needs. Pair it with NKD Qwen Postsampling at the "
                "end of the chain — between the two goes your sampler."
            ),
            inputs=[
                io.Model.Input("model", tooltip="Your Qwen Image 2.1 model."),
                io.Clip.Input("clip", tooltip="The text encoder that goes with the model."),
                io.Vae.Input("vae", tooltip="The VAE that goes with the model."),

                io.String.Input("positive", default="", multiline=True,
                    tooltip="Describe what you want in the image. Qwen likes long, detailed prompts."),
                io.String.Input("negative", default="", multiline=True,
                    tooltip="Describe what you don't want. Only has an effect with CFG above 1."),

                io.Boolean.Input("resize", default=True,
                    tooltip=(
                        "On (default): the node sizes the image for you from Aspect "
                        "Ratio and Megapixels. Off: every image stays at its own size and "
                        "the canvas takes your input image's native size — use this when "
                        "you handle sizing yourself elsewhere."
                    ),
                    display_name="Resize"),

                io.Combo.Input("aspect_ratio", options=_ASPECT_RATIO_KEYS, default="As Reference",
                    tooltip=(
                        "The shape of the final image. 'As Reference' copies the shape of "
                        "your input image. 'Custom' lets you type any size you want."
                    ),
                    display_name="Aspect Ratio"),
                io.Float.Input("megapixels", default=2.0, min=0.1, max=6.0, step=0.1,
                    tooltip=(
                        "How big the final image should be, in megapixels. Qwen Image 2.1 "
                        "works best around 2. Bigger means more detail but slower and more "
                        "VRAM; extra reference images are sized to the same budget."
                    ),
                    display_name="Megapixels"),
                io.Int.Input("custom_width", default=1440, min=64, max=8192, step=32,
                    tooltip="Width in pixels. Only used when Aspect Ratio is set to Custom.",
                    display_name="Custom Width"),
                io.Int.Input("custom_height", default=1440, min=64, max=8192, step=32,
                    tooltip="Height in pixels. Only used when Aspect Ratio is set to Custom.",
                    display_name="Custom Height"),

                io.Combo.Input("image_fit", options=["Native", "Center Crop", "Outpaint"], default="Native",
                    tooltip=(
                        "How to handle your input image when the chosen canvas has a "
                        "different shape. Native: the model rebuilds the canvas around your "
                        "subject without distorting it. Center Crop: cuts the image to fit "
                        "(no distortion, loses the edges). Outpaint: fits the whole image "
                        "inside the canvas and lets the model fill the surrounding space."
                    ),
                    display_name="Image Fit"),
                io.Combo.Input("outpaint_fill", options=["Gray", "Black", "White", "Smart"], default="Gray",
                    tooltip=(
                        "What to put in the empty space around your image when using "
                        "Outpaint. Gray is neutral; Black or White nudge toward dark or "
                        "bright surroundings; Smart fills it with a soft continuation of "
                        "the image."
                    ),
                    display_name="Outpaint Fill"),
                io.Float.Input("slide", default=0.5, min=0.0, max=1.0, step=0.01,
                    tooltip=(
                        "Shifts the image off-centre. With Outpaint it moves the image "
                        "within the empty space; with Center Crop it chooses which part is "
                        "kept. 0.5 stays centred."
                    ),
                    display_name="Slide"),

                io.Boolean.Input("bypass_reference", default=False,
                    tooltip=(
                        "Stop the model from looking at your reference images. Leave it off "
                        "in most cases — turn it on only to run a plain img2img or inpaint."
                    ),
                    display_name="Bypass Reference"),
                io.Float.Input("reference_strength", default=1.0, min=0.0, max=4.0, step=0.05,
                    tooltip=(
                        "How much the model listens to your reference images overall. 1.0 "
                        "is the model's own balance. Higher values stick closer to the "
                        "references (pose, identity, layout); lower values give the prompt "
                        "more freedom to change things. 0 ignores the images' pixels. "
                        "For one reference only, use NKD Qwen Reference Control."
                    ),
                    display_name="Reference Strength"),
                io.Boolean.Input("pack_references", default=False,
                    tooltip=(
                        "Joins all the extra references (ref_1, ref_2…) side by side into a "
                        "single image before encoding. Much faster with many references, "
                        "at the cost of less detail per image. While on, Reference Control "
                        "index 1 controls the whole pack."
                    ),
                    display_name="Pack References"),

                io.Autogrow.Input(
                    "ref_images",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("img", optional=True,
                            tooltip=(
                                "ref_0 is your main image — the one you want to edit or use "
                                "as a starting point. Extra slots (ref_1, ref_2…) give the "
                                "model more images to draw from."
                            )),
                        prefix="ref_",
                        min=1,
                        max=_MAX_REFS,
                    ),
                    tooltip=(
                        "Connect your input image to ref_0. More slots appear automatically "
                        "when you add extra reference images."
                    ),
                ),

                io.Mask.Input("mask", optional=True,
                    tooltip=(
                        "Paint a mask to tell the model which part of the image to "
                        "regenerate. White areas get redone, black areas stay the same."
                    )),
                io.Int.Input("mask_expand", default=20, min=0, max=512,
                    tooltip="Makes the masked area a bit bigger so the new region blends naturally.",
                    display_name="Mask Expand"),
                io.Int.Input("mask_blur", default=10, min=0, max=512,
                    tooltip="Softens the edges of the mask for a smoother transition.",
                    display_name="Mask Blur"),
                io.Float.Input("inpaint_blend", default=1.0, min=0.0, max=1.0, step=0.01,
                    tooltip=(
                        "How the soft edge of the mask (Mask Blur) is regenerated. 1.0 "
                        "rebuilds the edge gradually, from the centre of the mask outwards, "
                        "for the smoothest transition. 0 treats the edge as a plain partial "
                        "repaint. Only noticeable with some Mask Blur."
                    ),
                    display_name="Inpaint Blend"),

                io.Boolean.Input("use_detailing", default=False,
                    tooltip=(
                        "Zooms into the masked area before regenerating it, for more detail "
                        "in small zones (faces, hands, eyes…). Needs an input image and a mask."
                    ),
                    display_name="Use Detailing"),
                io.Int.Input("detail_padding", default=50, min=0, max=512,
                    tooltip="How much extra space around the mask the zoom includes.",
                    display_name="Detail Padding"),
            ],
            outputs=[
                io.Model.Output("model"),
                io.Conditioning.Output("positive", display_name="positive"),
                io.Conditioning.Output("negative", display_name="negative"),
                io.Latent.Output("latent"),
                NKDQwenBundleType.Output("bundle"),
                io.Mask.Output("mask", display_name="mask",
                    tooltip="The mask after expanding and softening."),
                io.Image.Output("ref_0", display_name="ref_0",
                    tooltip="Your input image after the Image Fit preprocessing, at the final canvas size."),
            ],
        )

    @classmethod
    def execute(cls, model, clip, vae, positive: str, negative: str, resize: bool,
                aspect_ratio: str, megapixels: float, custom_width: int, custom_height: int,
                image_fit: str, outpaint_fill: str, slide: float,
                bypass_reference: bool, reference_strength: float, pack_references: bool,
                ref_images: io.Autogrow.Type, mask: Optional[torch.Tensor] = None,
                mask_expand: int = 20, mask_blur: int = 10, inpaint_blend: float = 1.0,
                use_detailing: bool = False, detail_padding: int = 50) -> io.NodeOutput:
        family = families.detect(model)
        grid = family.GRID

        refs = [ref_images[k] for k in sorted(ref_images, key=lambda n: int(n.rsplit("_", 1)[-1])) if ref_images[k] is not None]
        ref_0 = refs[0] if refs else None
        has_image = ref_0 is not None
        has_mask = mask is not None and mask.max().item() > 0.0
        mode = "inpainting" if has_image and has_mask else "img2img" if has_image else "t2i"

        # Canvas size. Resize off works like core's VAE Encode: ref_0 is centre-cropped
        # to the latent grid (never rescaled), its reference is ref_0 rounded to the
        # reference grid, and every other reference keeps its own size.
        native_crop = None
        if has_image and not resize:
            lg = family.LATENT_GRID
            width, height = max(lg, ref_0.shape[2] // lg * lg), max(lg, ref_0.shape[1] // lg * lg)
            native_crop = ((ref_0.shape[2] - width) // 2, (ref_0.shape[1] - height) // 2)
        else:
            width, height = _resolve_resolution(aspect_ratio, megapixels, custom_width, custom_height, grid, ref_image=ref_0)
        target_pixels = _megapixels_to_pixels(megapixels)

        aspect_mismatch = False
        if has_image and native_crop is None:
            src_aspect = ref_0.shape[2] / ref_0.shape[1]
            # 2% tolerance covers grid quantisation drift
            aspect_mismatch = abs(src_aspect - width / height) / src_aspect > 0.02

        image_resized = None
        if native_crop is not None:
            x0, y0 = native_crop
            image_resized = ref_0[:, y0:y0 + height, x0:x0 + width]
        elif has_image:
            if aspect_mismatch and image_fit == "Center Crop":
                image_resized = _fit_image_to_canvas(ref_0, width, height, "crop", slide=slide)
            elif aspect_mismatch and image_fit == "Outpaint":
                image_resized = _fit_image_to_canvas(ref_0, width, height, "letterbox", fill=outpaint_fill.lower(), slide=slide)
            else:
                image_resized = _resize_lanczos(ref_0, width, height)
        native_recompose = has_image and aspect_mismatch and image_fit == "Native"

        # ref_0 output: in Native + mismatch the sampler starts empty and recomposes,
        # so the honest picture is a non-distorted gray letterbox.
        if not has_image:
            ref_0_out = torch.zeros(1, height, width, 3, dtype=torch.float32)
        elif native_recompose:
            ref_0_out = _fit_image_to_canvas(ref_0, width, height, "letterbox", fill="gray", slide=slide)
        else:
            ref_0_out = image_resized

        # Masks at canvas and native resolution. The native one is built from the raw
        # mask, not resampled from the canvas one, so the crop bbox and the composite
        # share the exact same alpha (no sub-pixel emboss ring).
        processed_mask = processed_mask_native = None
        if has_mask:
            m = mask if mask.dim() == 3 else mask.unsqueeze(0)
            if has_image:
                processed_mask_native = _mask_grow(_resize_mask(m, ref_0.shape[2], ref_0.shape[1]), mask_expand, mask_blur)
            if native_crop is not None:
                x0, y0 = native_crop
                processed_mask = processed_mask_native[:, y0:y0 + height, x0:x0 + width]
            else:
                processed_mask = _mask_grow(_resize_mask(m, width, height), mask_expand, mask_blur)

        # Detailing crop, straight from ref_0's native pixel grid.
        crop_img = crop_m = crop_box = orig_size = None
        if use_detailing and has_image and has_mask:
            crop_img, crop_m, crop_box, orig_size = _crop_by_mask(ref_0, processed_mask_native, detail_padding, target_pixels, grid)

        # Main latent. When it exists it doubles as ref_0's reference latent, so the
        # target and the reference share one grid: the model centres references on the
        # target, and a different size there shifts the edit.
        primary_image = crop_img if crop_img is not None else None if (mode == "t2i" or native_recompose) else image_resized
        if primary_image is not None:
            primary_latent = family.vae_encode(vae, primary_image)
            latent = {"samples": primary_latent}
            if mode == "inpainting":
                nm = crop_m if crop_img is not None else processed_mask
                latent["noise_mask"] = _resize_mask(nm, primary_latent.shape[-1], primary_latent.shape[-2])
        else:
            primary_latent = None
            latent = family.empty_latent(width, height)

        ref_imgs, ref_lats = [], []
        if has_image and not bypass_reference:
            if primary_latent is not None and (crop_img is not None or native_crop is None):
                ref_imgs.append(primary_image)
                ref_lats.append(primary_latent)
            else:
                ref_imgs.append(_fit_reference(ref_0, resize, target_pixels, grid))
                ref_lats.append(family.vae_encode(vae, ref_imgs[-1]))
            extra = refs[1:]
            if pack_references and len(extra) > 1:
                extra = [_collage(extra)]
            for r in extra:
                ref_imgs.append(_fit_reference(r, resize, target_pixels, grid))
                ref_lats.append(family.vae_encode(vae, ref_imgs[-1]))
        pos, neg = family.encode(clip, positive, negative, ref_imgs, ref_lats)

        model = model.clone()
        if has_mask and inpaint_blend > 0.0:
            model.set_model_denoise_mask_function(
                lambda *args, **kwargs: DifferentialDiffusion.forward(*args, **kwargs, strength=inpaint_blend))
        if ref_lats and reference_strength != 1.0:
            model = family.add_ref_control(model, family.RefControl(index=None, weight=reference_strength))

        bundle = QwenBundle(
            target_width=width,
            target_height=height,
            mode=mode,
            original_image=ref_0,
            processed_mask=processed_mask,
            processed_mask_native=processed_mask_native,
            has_crop=crop_box is not None,
            crop_background=ref_0 if crop_box is not None else None,
            crop_box=crop_box,
            crop_original_size=orig_size,
            native_crop=native_crop,
        )
        out_mask = processed_mask if processed_mask is not None else torch.zeros(1, height, width, dtype=torch.float32)
        return io.NodeOutput(model, pos, neg, latent, bundle, out_mask, ref_0_out)


def _fit_reference(image: torch.Tensor, resize: bool, target_pixels: int, grid: int) -> torch.Tensor:
    """A reference that is not the canvas keeps its own aspect: scaled to the
    megapixel budget (Resize on) or only snapped to the grid (Resize off)."""
    h, w = image.shape[1], image.shape[2]
    if resize:
        rw, rh = _scale_to_megapixels(w, h, target_pixels, grid)
    else:
        rw, rh = max(grid, round(w / grid) * grid), max(grid, round(h / grid) * grid)
    return _resize_lanczos(image[:1], rw, rh)


# ---------------------------------------------------------------------------
# NKDQwenPostsampling
# ---------------------------------------------------------------------------

class NKDQwenPostsampling(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="NKDQwenPostsampling",
            display_name="😺NKD Qwen Postsampling",
            category="😺NKD Nodes/Qwen",
            description=(
                "The other half of the Qwen workflow. Connect your decoded image here plus "
                "the bundle from NKD Qwen Presampling, and this node delivers the final "
                "image ready to use."
            ),
            inputs=[
                io.Image.Input("image", tooltip="The image coming out of your sampler chain (after VAE Decode)."),
                NKDQwenBundleType.Input("bundle", tooltip="Comes from NKD Qwen Presampling."),
                io.Int.Input("uncrop_feather", default=16, min=0, max=256,
                    tooltip=(
                        "Width in pixels of the soft ring, just outside the masked area, "
                        "where the result fades into your original image. It hides the "
                        "seam without touching the regenerated area itself."
                    ),
                    display_name="Edge Feather"),
                io.Float.Input("match_original_colors", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "Pulls the regenerated area's colors and lighting back toward the "
                        "original image. 0 leaves them as the model produced them; 1 fully "
                        "matches them to the original."
                    ),
                    display_name="Match Original Colors"),
                io.Boolean.Input("seamless_edges", default=False,
                    tooltip=(
                        "Uses Poisson blending to erase any remaining color or lighting seam "
                        "at the edge of the regenerated zone. Heavier than a normal blend "
                        "and can smear textured edges. Needs OpenCV."
                    ),
                    display_name="Seamless Edges"),
                io.Boolean.Input("auto_detect_edit_region", default=False,
                    tooltip=(
                        "When you edit without a mask, detects what actually changed and "
                        "composites only that region back, keeping the rest of the original "
                        "pixel-perfect. Only used with an input image and no mask. Needs OpenCV."
                    ),
                    display_name="Auto-Detect Edit Region"),
                io.Float.Input("edge_softness", default=2.0, min=0.0, max=10.0, step=0.25,
                    tooltip="How softly the detected region fades into the original (% of the image diagonal).",
                    display_name="Edge Softness"),
                io.Float.Input("region_padding", default=0.0, min=-3.0, max=3.0, step=0.1,
                    tooltip="Grows (positive) or shrinks (negative) the detected region (% of the image diagonal).",
                    display_name="Region Padding"),
                io.Boolean.Input("fill_inner_gaps", default=False,
                    tooltip="Fills small holes inside the detected region.",
                    display_name="Fill Inner Gaps"),
                io.Float.Input("remove_specks", default=0.1, min=0.0, max=5.0, step=0.05,
                    tooltip=(
                        "Drops detected patches smaller than this % of the image area. "
                        "Raise it if specks get through, lower it if a small edit is erased. "
                        "0 turns it off."
                    ),
                    display_name="Remove Specks"),
                io.Boolean.Input("extend_to_borders", default=True,
                    tooltip="Extends the detected region into the border the alignment leaves empty, so no thin frame of the original peeks through.",
                    display_name="Extend To Borders"),
                io.Boolean.Input("transparent_background", default=False,
                    tooltip=(
                        "Outputs the image with an alpha channel: only the regenerated area "
                        "stays opaque. Needs a mask (or Auto-Detect Edit Region)."
                    ),
                    display_name="Transparent Background"),
                io.Boolean.Input("realign_to_source", default=False,
                    tooltip=(
                        "Qwen edits often come back slightly zoomed or shifted. This measures "
                        "that drift against your input image and undoes it, so the result "
                        "lines up with the original again. Best for edits that keep the "
                        "framing (retouch, relight, style); skip it for edits that are meant "
                        "to recompose the shot."
                    ),
                    display_name="Realign To Source"),
                io.Combo.Input("alpha", options=["Discard", "Keep"], default="Discard",
                    tooltip=(
                        "Qwen Image 2.1 can generate transparency. Discard (default) outputs "
                        "a plain RGB image. Keep outputs RGBA with the transparency the model "
                        "generated, and keeps your input image's own transparency outside "
                        "the regenerated area."
                    ),
                    display_name="Alpha"),
            ],
            outputs=[
                io.Image.Output("image"),
                io.Image.Output("debug_difference",
                    tooltip="Exaggerates where the result differs from the original. Not needed for normal use."),
            ],
        )

    @classmethod
    def execute(cls, image: torch.Tensor, bundle: QwenBundle, uncrop_feather: int = 10,
                match_original_colors: float = 0.0, seamless_edges: bool = False,
                auto_detect_edit_region: bool = False, edge_softness: float = 2.0,
                region_padding: float = 0.0, fill_inner_gaps: bool = False,
                remove_specks: float = 0.1, extend_to_borders: bool = True,
                transparent_background: bool = False, realign_to_source: bool = False,
                alpha: str = "Discard") -> io.NodeOutput:
        channels = 4 if alpha == "Keep" else 3
        image = _channels(image, channels)
        post_blend_needed = match_original_colors > 0.0 or seamless_edges

        # Detailing crop → paste back onto ref_0 at native resolution.
        if bundle.has_crop and bundle.crop_background is not None:
            background = _channels(bundle.crop_background, channels)
            mask = bundle.processed_mask_native if bundle.processed_mask_native is not None else bundle.processed_mask
            if realign_to_source:
                x1, y1, x2, y2 = bundle.crop_box
                image = _realign(image, _resize_auto(background[:, y1:y2, x1:x2], image.shape[2], image.shape[1]))
            composite = _uncrop(patch=image, background=background, crop_box=bundle.crop_box,
                                original_size=bundle.crop_original_size, mask=_paste_alpha(mask, uncrop_feather), feather=0)
            if post_blend_needed:
                composite = _keep_alpha(_apply_post_blend(background, composite, match_original_colors, seamless_edges), composite)
            debug = _difference_debug(composite, background)
            if transparent_background:
                composite = _with_alpha(composite, mask)
            return io.NodeOutput(composite, debug)

        orig = None
        mask_2d = bundle.processed_mask
        if bundle.original_image is not None:
            image = _resize_auto(image, bundle.target_width, bundle.target_height)
            if bundle.native_crop is None:
                orig = _channels(_resize(bundle.original_image, bundle.target_width, bundle.target_height), channels)
            else:
                # Resize off: the sample is a centre crop of the original. An inpaint goes back
                # into the full original (the strip outside the crop is untouched original);
                # an edit stays at the crop size, as core's own workflow returns it.
                x0, y0 = bundle.native_crop
                h, w = image.shape[1:3]
                full = _channels(bundle.original_image, channels)
                if bundle.mode == "inpainting":
                    sample = image
                    image = full.expand(sample.shape[0], -1, -1, -1).clone()
                    image[:, y0:y0 + h, x0:x0 + w] = sample
                    orig = full
                    mask_2d = bundle.processed_mask_native
                else:
                    orig = full[:, y0:y0 + h, x0:x0 + w]
            if realign_to_source:
                image = _realign(image, orig)

        # Inpainting → composite the sample over the original.
        if bundle.mode == "inpainting" and orig is not None:
            paste = _paste_alpha(mask_2d, uncrop_feather)
            composite = image * paste.unsqueeze(-1) + orig * (1.0 - paste.unsqueeze(-1))
            if post_blend_needed:
                composite = _keep_alpha(_apply_post_blend(orig, composite, match_original_colors, seamless_edges, mask=paste), composite)
            debug = _difference_debug(composite, orig)
            if transparent_background:
                composite = _with_alpha(composite, mask_2d)
            return io.NodeOutput(composite, debug)

        # Edit without a mask + auto-detect → composite only what changed.
        if auto_detect_edit_region and bundle.mode == "img2img" and orig is not None:
            orig = orig.expand(image.shape[0], -1, -1, -1)
            results, sharps = [], []
            for i in range(image.shape[0]):
                result_np, blend_np, sharp_np = _auto_detect_composite(
                    _tensor_to_np(orig, i), _tensor_to_np(image, i),
                    grow_pct=region_padding, feather_pct=edge_softness, fill_holes=fill_inner_gaps,
                    extend_to_borders=extend_to_borders, color_match_strength=match_original_colors,
                    seamless=seamless_edges, speck_pct=remove_specks)
                result = _np_to_tensor(result_np, image.device, image.dtype)
                if channels == 4:
                    blend = torch.from_numpy(blend_np).to(image.device, image.dtype)[None, ..., None]
                    result = torch.cat([result, image[i:i + 1, ..., 3:] * blend + orig[i:i + 1, ..., 3:] * (1.0 - blend)], dim=-1)
                results.append(result)
                sharps.append(torch.from_numpy(sharp_np))
            composite = torch.cat(results)
            sharp = torch.stack(sharps)
            debug = _mask_overlay_debug(orig[..., :3], sharp)
            if transparent_background:
                composite = _with_alpha(composite, sharp)
            return io.NodeOutput(composite, debug)

        # t2i / edit passthrough.
        debug = _difference_debug(image, orig) if orig is not None else torch.zeros_like(image[..., :3])
        return io.NodeOutput(image, debug)


def _paste_alpha(mask: torch.Tensor, feather: int) -> torch.Tensor:
    """Alpha for pasting the result back: 1 wherever the sampler could change
    anything (its soft edge was already resolved during sampling, crossfading it
    again would wash out Mask Blur and Inpaint Blend), then a `feather`-wide
    ring outside it where the VAE roundtrip fades into the untouched original."""
    support = (mask > 0).to(mask.dtype)
    if feather <= 0:
        return support
    return torch.maximum(support, _mask_grow(support, feather, feather))


def _channels(image: torch.Tensor, channels: int) -> torch.Tensor:
    """RGB (3) or RGBA (4); an image without alpha is opaque."""
    if channels == 3 or image.shape[-1] == 4:
        return image[..., :channels]
    return torch.cat([image[..., :3], torch.ones_like(image[..., :1])], dim=-1)


def _keep_alpha(rgb: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Re-attach `like`'s alpha to an RGB result of the colour passes."""
    return torch.cat([rgb, like[..., 3:]], dim=-1) if like.shape[-1] == 4 else rgb


def _with_alpha(image: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """RGBA with `mask` as the alpha (1 = keep), combined with any alpha the image already has."""
    if mask is None:
        return image
    alpha = _resize_mask(mask, image.shape[2], image.shape[1])
    alpha = alpha.to(device=image.device, dtype=image.dtype).clamp(0.0, 1.0)
    if alpha.shape[0] != image.shape[0]:
        alpha = alpha[:1].expand(image.shape[0], -1, -1)
    if image.shape[-1] == 4:
        alpha = alpha * image[..., 3]
    return torch.cat([image[..., :3], alpha.unsqueeze(-1)], dim=-1)


def _difference_debug(composite: torch.Tensor, original: torch.Tensor, gain: float = 4.0) -> torch.Tensor:
    if original.shape[1:3] != composite.shape[1:3]:
        original = _resize(original, composite.shape[2], composite.shape[1])
    return (composite[..., :3] - original[..., :3]).abs().mul(gain).clamp(0.0, 1.0)


def _apply_post_blend(orig: torch.Tensor, composite: torch.Tensor, match_strength: float, seamless: bool,
                      mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Re-blend the composite with color match + optional Poisson, per batch item.
    Without `mask` (detail-crop path) the alpha is derived from where orig and
    composite differ: the uncrop already burnt the patch in, but the seam can
    still show as a color shift."""
    if orig.shape[1:3] != composite.shape[1:3]:
        orig = _resize(orig, composite.shape[2], composite.shape[1])
    out = []
    for i in range(composite.shape[0]):
        orig_np = _tensor_to_np(orig, min(i, orig.shape[0] - 1))
        comp_np = _tensor_to_np(composite, i)
        if mask is not None:
            mask_np = mask[min(i, mask.shape[0] - 1)].detach().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        else:
            mask_np = (np.abs(orig_np - comp_np).max(axis=-1) > 0.01).astype(np.float32)
        if mask_np.sum() < 1:
            out.append(composite[i:i + 1])
            continue
        res = _composite_with_options(orig_np, comp_np, mask_np, np.ones_like(mask_np), match_strength, seamless)
        out.append(_np_to_tensor(res, composite.device, composite.dtype))
    return torch.cat(out)


def _mask_overlay_debug(orig: torch.Tensor, sharp: torch.Tensor) -> torch.Tensor:
    """Tint the detected change region green over the original."""
    m = (sharp > 0.5).to(orig.device).unsqueeze(-1)
    tint = orig * 0.5 + torch.tensor([0.0, 0.5, 0.0], device=orig.device, dtype=orig.dtype)
    return torch.where(m, tint, orig).clamp(0.0, 1.0)
