"""Qwen Image 2.1 family: everything in the pack that depends on the model.

Sequence layout the model builds (comfy/ldm/qwen_image21/model.py build_sequence):
text with each reference latent spliced in at its image slot, target last. Text
and reference K/V are cached once per run and never attend to the target.
Reference control biases the target's queries every step, and the queries of
the text and references that follow a reference (they read it causally) with
the flat weight, since that prefix is computed once — all through
`optimized_attention_override`, the one hook that keeps the prefix cache on.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import math

import torch
import torch.nn.functional as F

import comfy.model_management
import node_helpers
from comfy.patcher_extension import WrappersMP

GRID = 32          # vision tokens cover 2x2 latents of a /16 VAE
LATENT_GRID = 16   # the VAE's own multiple
DEFAULT_MP = 2.0   # the model's native resolution

_LOG_FLOOR = math.log(1e-9)          # "removed" stays finite in fp16/bf16
_DILUTE = math.log(1 / 0.03)         # measured: a reference reads as removed from ×0.03 odds down
_MASK_CHUNK_ELEMENTS = 1 << 25       # target-query rows per regional mask chunk ≈ 64 MB fp16
_WRAPPER_KEY = "nkd_qwen_reference_control"


def empty_latent(width: int, height: int) -> dict:
    return {"samples": torch.zeros([1, 64, height // 16, width // 16], device=comfy.model_management.intermediate_device())}


def vae_encode(vae, image: torch.Tensor) -> torch.Tensor:
    # the VAE is RGBA: it pads an opaque alpha to RGB and keeps a real one
    return vae.encode(image)


def encode(clip, positive: str, negative: str, refs: list, ref_latents: list):
    """Encode both prompts with the reference images and attach their latents.
    `refs` must already be sized to GRID; the text encoder and the VAE see the
    same image so every vision slot covers its latent exactly. Both prompts get
    the same images, otherwise the slots and the cached prefix differ."""
    images_vl = []
    for s in refs:
        rgb = s[:1, :, :, :3]
        if s.shape[-1] > 3:
            rgb = rgb * s[:1, :, :, 3:] + (1.0 - s[:1, :, :, 3:])  # the vision tower sees alpha over white
        images_vl.append(rgb)
    keep_vision = len(ref_latents) == 0
    pos = clip.encode_from_tokens_scheduled(clip.tokenize(positive, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))
    neg = clip.encode_from_tokens_scheduled(clip.tokenize(negative, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))
    if ref_latents:
        pos = node_helpers.conditioning_set_values(pos, {"reference_latents": ref_latents}, append=True)
        neg = node_helpers.conditioning_set_values(neg, {"reference_latents": ref_latents}, append=True)
    return pos, neg


# ---------------------------------------------------------------------------
# Reference control
# ---------------------------------------------------------------------------

@dataclass
class RefControl:
    index: Optional[int]                    # 0-based reference, None = every reference
    weight: float = 1.0                     # attention odds multiplier, 1 = native
    schedule: Optional[list] = None         # per-step curve that multiplies weight
    mask: Optional[torch.Tensor] = None     # canvas zone the reference is confined to
    region_weight: float = 1.0
    outside_suppression: float = 1.0
    region_hardness: float = 0.0


def add_ref_control(model, control: RefControl):
    """Clone `model` with `control` added. One control per reference index (the
    last one set wins), all applied by a single wrapper so regional chunking
    never fights a chained override."""
    controls = [c for w in model.get_wrappers(WrappersMP.DIFFUSION_MODEL, _WRAPPER_KEY) for c in w.controls]
    controls = [c for c in controls if c.index != control.index] + [control]
    m = model.clone()
    m.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, _WRAPPER_KEY)
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, _WRAPPER_KEY, _RefControlWrapper(controls))
    return m


def _curve_value(schedule, progress: float) -> float:
    vals = [float(v) for v in schedule] if not isinstance(schedule, (int, float)) else [float(schedule)]
    if len(vals) == 1:
        return vals[0]
    pos = max(0.0, min(1.0, progress)) * (len(vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def _log_odds(amount: float) -> float:
    """Strength (1 = native) -> attention logit bias. Below 1 the odds fall
    exponentially so the visible change spans the slider instead of its last
    tenth; 0 removes the reference."""
    if amount <= 0.0:
        return _LOG_FLOOR
    if amount < 1.0:
        return _DILUTE * (amount - 1.0)
    # ponytail: boost side keeps plain odds, uncalibrated — sweep it before remapping
    return math.log(amount)


def _step_progress(transformer_options) -> float:
    # by step index, not sigma value: flow schedules stay high for most of the run
    sigmas = transformer_options.get("sigmas")
    full = transformer_options.get("sample_sigmas")
    if sigmas is None or full is None:
        return 0.0
    cur = float(sigmas.flatten()[0])
    seq = full.flatten().tolist()
    n_steps = max(1, len(seq) - 1)
    idx = min(range(len(seq)), key=lambda i: abs(seq[i] - cur))
    return min(idx, n_steps) / n_steps


def _region_rows(mask: torch.Tensor, h: int, w: int, hardness: float, device) -> torch.Tensor:
    """Fraction of each target token inside the zone, raster order (one latent
    pixel is one token: the model does not patchify)."""
    m = mask if mask.dim() == 3 else mask.unsqueeze(0)
    rv = F.interpolate(m[:1, None].float().to(device), size=(h, w), mode="area").reshape(-1).clamp(0.0, 1.0)
    if hardness > 0.0:
        rv = torch.lerp(rv, (rv >= 0.5).float(), hardness)
    return rv


def _merge_mask(mask, bias):
    if mask is None:
        return bias
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    if mask.dtype == torch.bool:
        return bias.masked_fill(~mask, float("-inf"))
    return mask + bias.to(mask.dtype)


class _RefControlWrapper:
    def __init__(self, controls):
        self.controls = controls

    def __call__(self, executor, x, timestep, context, ref_latents=None, image_slots=None, transformer_options={}, **kwargs):
        refs = list(ref_latents or [])
        if not refs:
            return executor(x, timestep, context, ref_latents, image_slots, transformer_options, **kwargs)

        text_len = context.shape[1]
        slots = (list(image_slots or []) + [text_len] * len(refs))[:len(refs)]
        lengths = [r.shape[-2] * r.shape[-1] for r in refs]
        spans = [(slots[i] + sum(lengths[:i]), slots[i] + sum(lengths[:i + 1])) for i in range(len(refs))]
        h, w = x.shape[-2:]
        target_len = h * w
        key_len = text_len + sum(lengths) + target_len

        progress = _step_progress(transformer_options)
        col_bias = torch.zeros(key_len, device=x.device)
        regions = []
        prefix = []
        for c in self.controls:
            if c.index is not None and c.index >= len(refs):
                raise ValueError(f"NKD Reference Control: reference {c.index} selected, but the conditioning has {len(refs)} reference(s) (ref_0 … ref_{len(refs) - 1}).")
            log_w = _log_odds(c.weight * (1.0 if c.schedule is None else _curve_value(c.schedule, progress)))
            flat_w = _log_odds(c.weight)
            for a, b in (spans if c.index is None else [spans[c.index]]):
                col_bias[a:b] += log_w
                if flat_w != 0.0:
                    prefix.append((a, b, flat_w))
                if c.mask is not None:
                    in_b = math.log(max(c.region_weight, 1e-9))
                    out_b = math.log(max(1.0 - c.outside_suppression, 1e-9))
                    rows = out_b + (in_b - out_b) * _region_rows(c.mask, h, w, c.region_hardness, x.device)
                    regions.append((a, b, rows))

        if not regions and not prefix and not col_bias.any():
            return executor(x, timestep, context, ref_latents, image_slots, transformer_options, **kwargs)

        model = executor.class_obj
        options = dict(transformer_options)
        options["optimized_attention_override"] = _RefAttention(
            key_len, col_bias, regions, prefix,
            [block.attn.comfy_attention for block in model.transformer_blocks],
            options.get("optimized_attention_override"),
        )
        return executor(x, timestep, context, ref_latents, image_slots, options, **kwargs)


class _RefAttention:
    """Adds the reference bias to the target queries' attention logits, and the
    flat bias to prefix queries (shorter keys) that come after a reference."""
    def __init__(self, key_len, col_bias, regions, prefix, attention_modules, previous):
        self.key_len = key_len
        self.col_bias = col_bias
        self.regions = regions
        self.prefix = prefix
        self.attention_modules = attention_modules
        self.previous = previous

    def __call__(self, function, q, k, v, heads, mask=None, **kwargs):
        # wrap_attn drops preferred_attention before calling overrides: restore the block's own backend
        selected = self.attention_modules[kwargs["transformer_options"]["block_index"]].function
        if selected is not None:
            function = selected

        def run(q_, mask_):
            if self.previous is not None:
                return self.previous(function, q_, k, v, heads, mask=mask_, **kwargs)
            return function(q_, k, v, heads, mask=mask_, **kwargs)

        if k.shape[1] != self.key_len:
            # a block-causal segment: its queries are the last rows before the key end
            start = k.shape[1] - q.shape[1]
            seen = [(a, b, lw) for a, b, lw in self.prefix if b <= start]
            if not seen:
                return run(q, mask)
            bias = torch.zeros(k.shape[1], device=q.device, dtype=q.dtype)
            for a, b, lw in seen:
                bias[a:b] += lw
            return run(q, _merge_mask(mask, bias.view(1, 1, 1, -1).expand(1, 1, q.shape[1], -1)))
        col = self.col_bias.to(q.dtype)
        if not self.regions:
            return run(q, _merge_mask(mask, col.view(1, 1, 1, -1)))

        # regional bias depends on the query row: build it in row chunks to bound memory
        n = q.shape[1]
        chunk = max(1, _MASK_CHUNK_ELEMENTS // self.key_len)
        outs = []
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            bias = col.expand(e - s, -1).clone()
            for a, b, rows in self.regions:
                bias[:, a:b] += rows[s:e, None].to(q.dtype)
            m = mask
            if m is not None and m.ndim >= 2 and m.shape[-2] == n:
                m = m[..., s:e, :]
            outs.append(run(q[:, s:e], _merge_mask(m, bias.view(1, 1, e - s, -1))))
        return torch.cat(outs, dim=1)
