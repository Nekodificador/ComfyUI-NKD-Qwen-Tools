"""Model families. Each module exposes the same small contract:

    GRID, LATENT_GRID, DEFAULT_MP
    empty_latent(width, height) -> LATENT
    vae_encode(vae, image) -> latent tensor
    encode(clip, positive, negative, refs, ref_latents) -> (positive, negative)
    RefControl, add_ref_control(model, control) -> MODEL

Adding a model = adding a module here and a branch in detect().
"""
from comfy.model_base import QwenImage21
from . import qwen_image21


def detect(model):
    if isinstance(model.model, QwenImage21):
        return qwen_image21
    raise ValueError(f"NKD Qwen Tools: {type(model.model).__name__} models are not supported. Supported: Qwen Image 2.1.")
