"""Self-check for realign: a synthetic zoom + shift must be undone.
Run with: python tests/test_realign.py"""
import os
import sys

import torch
import torch.nn.functional as F

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PACK)
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))  # ComfyUI root, for comfy.utils
from image_ops import _realign, _collage


def _texture(h, w):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(1, 3, h // 8, w // 8, generator=g)
    return F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1).permute(0, 2, 3, 1)


def _zoom_shift(img, s, tx, ty):
    # gen(q) = src((q - t) / s), q centred in pixels
    _, H, W, _ = img.shape
    py = ((torch.arange(H) + 0.5) - H / 2 - ty) / s / (H / 2)
    px = ((torch.arange(W) + 0.5) - W / 2 - tx) / s / (W / 2)
    grid = torch.stack(torch.meshgrid(py, px, indexing="ij")[::-1], dim=-1)[None]
    return F.grid_sample(img.permute(0, 3, 1, 2), grid, mode="bicubic", padding_mode="border", align_corners=False).permute(0, 2, 3, 1)


def test_undo_zoom_shift():
    src = _texture(768, 1024)
    gen = _zoom_shift(src, 1.04, 7.0, -5.0)
    fixed = _realign(gen, src)
    c = (slice(None), slice(100, -100), slice(100, -100))
    before = (gen - src)[c].abs().mean()
    after = (fixed - src)[c].abs().mean()
    assert after < before * 0.25, (float(before), float(after))
    print(f"realign zoom+shift OK  err {float(before):.4f} -> {float(after):.4f}")


def test_edit_region_ignored():
    # a real edit covering a quarter of the frame must not drag the global fit
    src = _texture(768, 768)
    gen = _zoom_shift(src, 0.97, -4.0, 3.0)
    gen[:, :384, :384] = torch.rand(1, 384, 384, 3, generator=torch.Generator().manual_seed(1))
    fixed = _realign(gen, src)
    c = (slice(None), slice(450, -60), slice(450, -60))
    before = (gen - src)[c].abs().mean()
    after = (fixed - src)[c].abs().mean()
    assert after < before * 0.25, (float(before), float(after))
    print(f"realign with edit OK  err {float(before):.4f} -> {float(after):.4f}")


def test_identity_untouched():
    src = _texture(512, 512)
    assert torch.equal(_realign(src.clone(), src), src)
    print("realign identity untouched OK")


def test_collage():
    out = _collage([torch.rand(1, 300, 200, 3), torch.rand(1, 600, 600, 4)])
    assert out.shape == (1, 300, 500, 4), out.shape
    print("collage OK")


if __name__ == "__main__":
    test_undo_zoom_shift()
    test_edit_region_ignored()
    test_identity_untouched()
    test_collage()
