"""Self-check for the Qwen Image 2.1 reference control. Run from anywhere with
ComfyUI's python:  python tests/test_ref_control.py"""
import os
import sys
import types
import math

import torch

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))   # ComfyUI root
sys.path.insert(0, os.path.dirname(PACK))                    # custom_nodes
import importlib
qi21 = importlib.import_module("ComfyUI-NKD-Qwen-Tools.families.qwen_image21")

HEADS, D = 2, 8


def sdpa(q, k, v, heads, mask=None, **kwargs):
    b = q.shape[0]
    q, k, v = (t.view(b, -1, heads, D).transpose(1, 2) for t in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2).reshape(b, -1, heads * D)


class FakeExecutor:
    """Stands in for the model forward: runs one target-query attention call
    and one prefix call through whatever override the wrapper installed."""
    def __init__(self, n_blocks=2):
        block = types.SimpleNamespace(attn=types.SimpleNamespace(comfy_attention=types.SimpleNamespace(function=None)))
        self.class_obj = types.SimpleNamespace(transformer_blocks=[block] * n_blocks)
        self.calls = []

    def __call__(self, x, timestep, context, ref_latents, image_slots, transformer_options):
        self.options = transformer_options
        override = transformer_options.get("optimized_attention_override")
        opts = {**transformer_options, "block_index": 0}
        return override, opts


def layout():
    torch.manual_seed(0)
    x = torch.zeros(1, 64, 4, 6)                     # target 24 tokens
    context = torch.zeros(1, 10, 16)                 # 10 text tokens
    refs = [torch.zeros(1, 64, 2, 3), torch.zeros(1, 64, 3, 3)]  # 6 and 9 tokens
    slots = [2, 5]
    # ref 0 at keys [2:8], ref 1 at [5+6 : 5+6+9] = [11:20]
    return x, context, refs, slots, 10 + 15 + 24


def test_global_bias_placement():
    x, context, refs, slots, key_len = layout()
    wrapper = qi21._RefControlWrapper([qi21.RefControl(index=None, weight=2.0), qi21.RefControl(index=1, weight=0.5)])
    ex = FakeExecutor()
    override, opts = wrapper(ex, x, None, context, refs, slots, {})
    col = override.col_bias
    assert torch.allclose(col[2:8], torch.tensor(math.log(2.0))), col
    assert torch.allclose(col[11:20], torch.tensor(math.log(2.0) + qi21._log_odds(0.5)))
    assert col[:2].abs().sum() == 0 and col[8:11].abs().sum() == 0 and col[20:].abs().sum() == 0
    print("global + per-ref bias placement OK")


def test_prefix_queries_before_reference_untouched():
    x, context, refs, slots, key_len = layout()
    ex = FakeExecutor()
    override, opts = qi21._RefControlWrapper([qi21.RefControl(index=0, weight=3.0)])(ex, x, None, context, refs, slots, {})
    q = torch.randn(1, 8, HEADS * D)
    k = torch.randn(1, 8, HEADS * D)                 # ref 0's own segment: keys end with it
    out = override(sdpa, q, k, k, HEADS, mask=None, transformer_options=opts)
    assert torch.allclose(out, sdpa(q, k, k, HEADS))
    print("prefix queries before the reference untouched OK")


def test_text_after_reference_biased():
    # text segment [8:11] reads keys [0:11] causally; ref 0 is keys [2:8]
    x, context, refs, slots, key_len = layout()
    sched = [1.0, 0.0]                                 # the curve must not reach the cached prefix
    override, opts = qi21._RefControlWrapper([qi21.RefControl(index=0, weight=0.4, schedule=sched)])(FakeExecutor(), x, None, context, refs, slots, {})
    q = torch.randn(1, 3, HEADS * D)
    k = torch.randn(1, 11, HEADS * D)
    causal = torch.ones(3, 11, dtype=torch.bool).tril(8)
    out = override(sdpa, q, k, k, HEADS, mask=causal, transformer_options=opts)
    dense = torch.zeros(3, 11)
    dense[:, 2:8] = qi21._log_odds(0.4)
    dense = dense.masked_fill(~causal, float("-inf"))
    assert torch.allclose(out, sdpa(q, k, k, HEADS, mask=dense[None, None]), atol=1e-5)
    print("text after the reference biased OK")


def test_strength_mapping():
    assert qi21._log_odds(1.0) == 0.0 and qi21._log_odds(0.0) == qi21._LOG_FLOOR
    assert abs(qi21._log_odds(1e-6) - math.log(0.03)) < 1e-4
    vals = [qi21._log_odds(a / 10) for a in range(1, 21)]
    assert vals == sorted(vals)
    print("strength mapping OK")


def test_region_chunked_matches_dense():
    x, context, refs, slots, key_len = layout()
    mask = torch.zeros(1, 40, 60)
    mask[:, :20, :30] = 1.0
    ctrl = qi21.RefControl(index=1, weight=1.5, mask=mask, region_weight=2.0, outside_suppression=0.8)
    ex = FakeExecutor()
    override, opts = qi21._RefControlWrapper([ctrl])(ex, x, None, context, refs, slots, {})
    q = torch.randn(1, 24, HEADS * D)
    k = torch.randn(1, key_len, HEADS * D)
    v = torch.randn(1, key_len, HEADS * D)

    old = qi21._MASK_CHUNK_ELEMENTS
    qi21._MASK_CHUNK_ELEMENTS = key_len * 5        # force several chunks
    try:
        out = override(sdpa, q, k, v, HEADS, mask=None, transformer_options=opts)
    finally:
        qi21._MASK_CHUNK_ELEMENTS = old

    rows = qi21._region_rows(mask, 4, 6, 0.0, "cpu")
    in_b, out_b = math.log(2.0), math.log(1.0 - 0.8)
    dense = torch.zeros(24, key_len)
    dense[:, 11:20] = math.log(1.5) + (out_b + (in_b - out_b) * rows)[:, None]
    ref = sdpa(q, k, v, HEADS, mask=dense[None, None])
    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()
    assert rows[0] == 1.0 and rows[-1] == 0.0      # top-left inside, bottom-right outside
    print("regional chunked == dense OK")


def test_out_of_range_index_errors():
    x, context, refs, slots, _ = layout()
    try:
        qi21._RefControlWrapper([qi21.RefControl(index=5)])(FakeExecutor(), x, None, context, refs, slots, {})
    except ValueError:
        print("out-of-range index errors OK")
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_global_bias_placement()
    test_prefix_queries_before_reference_untouched()
    test_text_after_reference_biased()
    test_strength_mapping()
    test_region_chunked_matches_dense()
    test_out_of_range_index_errors()
