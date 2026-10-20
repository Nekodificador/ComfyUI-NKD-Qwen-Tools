from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
from comfy_api.latest._io import comfytype, ComfyTypeIO


@dataclass
class QwenBundle:
    target_width: int
    target_height: int
    # "t2i" | "img2img" | "inpainting"
    mode: str
    original_image: Optional[torch.Tensor] = None        # [B, H, W, C] ref_0 as given
    has_crop: bool = False
    crop_background: Optional[torch.Tensor] = None       # [B, H, W, C] ref_0 native
    crop_box: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2) native coords
    crop_original_size: Optional[Tuple[int, int]] = None  # (H, W) before crop
    processed_mask: Optional[torch.Tensor] = None         # [B, H, W] grown + blurred, canvas res
    processed_mask_native: Optional[torch.Tensor] = None  # [B, H, W] grown + blurred, ref_0 native res
    native_crop: Optional[Tuple[int, int]] = None         # Resize off: (x, y) of the canvas inside ref_0


@comfytype(io_type="NKD_QWEN_BUNDLE")
class NKDQwenBundleType(ComfyTypeIO):
    Type = QwenBundle
