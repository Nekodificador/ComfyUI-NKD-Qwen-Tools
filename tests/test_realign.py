"""Self-check for realign (a synthetic zoom + shift must be undone) and for the
auto-detect mask helpers.
Run with: python tests/test_realign.py"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PACK)
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))  # ComfyUI root, for comfy.utils
from image_ops import _realign, _collage, _mad_threshold, _mask_fill_holes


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


def _fill_holes_per_island(mask):
    # reference: fill each island on its own, one flood per island
    import cv2
    binary = (mask > 0.5).astype(np.uint8)
    n, labeled = cv2.connectedComponents(binary, connectivity=8)
    out = binary.copy()
    for idx in range(1, n):
        inv = 1 - np.pad((labeled == idx).astype(np.uint8), 1)
        cv2.floodFill(inv, None, (0, 0), 0)
        out |= inv[1:-1, 1:-1]
    return out.astype(np.float32)


def test_fill_holes():
    import time
    import cv2
    rng = np.random.default_rng(0)
    filled = border = 0
    for i in range(600):
        h, w = rng.integers(1, 64, size=2)
        noise = rng.random((h, w)).astype(np.float32)
        if i % 3 == 1:
            noise = cv2.GaussianBlur(noise, (5, 5), 0)
            noise = (noise - noise.min()) / max(float(np.ptp(noise)), 1e-6)
        if i % 3 == 2:  # outlines, many of them cut by the edge of the image
            noise = np.zeros((h, w), np.float32)
            for _ in range(4):
                c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                cv2.circle(noise, c, int(rng.integers(1, 30)), 1.0, 1)
            mask = noise
        else:
            mask = (noise > rng.uniform(0.05, 0.95)).astype(np.float32)
        out = _mask_fill_holes(mask)
        assert out.dtype == np.float32 and np.array_equal(out, _fill_holes_per_island(mask)), (i, h, w)
        filled += out.sum() > mask.sum()
        border += max(mask[0].max(), mask[-1].max(), mask[:, 0].max(), mask[:, -1].max()) > 0
    for v in (0.0, 1.0):
        assert np.array_equal(_mask_fill_holes(np.full((9, 7), v, np.float32)), np.full((9, 7), v, np.float32))
    assert filled > 100 and border > 100, (filled, border)

    dots = np.zeros((1024, 1024), np.float32)
    dots[::20, ::20] = 1.0  # 2704 islands
    t = time.perf_counter()
    _mask_fill_holes(dots)
    t = time.perf_counter() - t
    assert t < 1.0, f"one pass should take milliseconds, took {t:.1f} s"
    print(f"fill holes OK  600 masks ({filled} with holes, {border} on the border), 2704 islands in {t * 1000:.0f} ms")


def test_threshold_repeats():
    diff = np.random.default_rng(0).gamma(2.0, 3.0, (400, 400)).astype(np.float32)
    assert len({_mad_threshold(diff, None) for _ in range(5)}) == 1
    print("auto-detect threshold repeats OK")


if __name__ == "__main__":
    test_undo_zoom_shift()
    test_edit_region_ignored()
    test_identity_untouched()
    test_collage()
    test_fill_holes()
    test_threshold_repeats()
