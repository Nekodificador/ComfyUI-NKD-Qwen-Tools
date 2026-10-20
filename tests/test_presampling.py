"""Smoke test of Presampling → Postsampling across modes with stand-in model,
clip and vae (no weights needed). Run with ComfyUI's python:
python tests/test_presampling.py"""
import os
import sys
import importlib

import torch

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))
sys.path.insert(0, os.path.dirname(PACK))
pkg = os.path.basename(PACK)
families = importlib.import_module(pkg + ".families")
nodes = importlib.import_module(pkg + ".nodes")
qi21 = families.qwen_image21
families.detect = lambda model: qi21


class FakeClip:
    def tokenize(self, text, images=(), keep_vision=False, prevent_empty_text=False):
        self.last_images = list(images)
        return {"n_images": len(images)}

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 7, 16), {}]]


class FakeVae:
    def encode(self, image):
        assert image.shape[1] % 16 == 0 and image.shape[2] % 16 == 0, image.shape
        return torch.zeros(1, 64, image.shape[1] // 16, image.shape[2] // 16)


class FakeModel:
    def __init__(self):
        self.wrappers = {}
        self.denoise_fn = None

    def clone(self):
        m = FakeModel()
        m.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
        m.denoise_fn = self.denoise_fn
        return m

    def set_model_denoise_mask_function(self, fn):
        self.denoise_fn = fn

    def get_wrappers(self, t, key):
        return self.wrappers.get(t, {}).get(key, [])

    def remove_wrappers_with_key(self, t, key):
        self.wrappers.get(t, {}).pop(key, None)

    def add_wrapper_with_key(self, t, key, w):
        self.wrappers.setdefault(t, {}).setdefault(key, []).append(w)


def run(**over):
    kw = dict(model=FakeModel(), clip=FakeClip(), vae=FakeVae(), positive="a cat", negative="",
              resize=True, aspect_ratio="As Reference", megapixels=2.0, custom_width=1440, custom_height=1440,
              image_fit="Native", outpaint_fill="Gray", slide=0.5, bypass_reference=False,
              reference_strength=1.0, pack_references=False, ref_images={}, mask=None)
    kw.update(over)
    return nodes.NKDQwenPresampling.execute(**kw).args


def test_t2i():
    model, pos, neg, latent, bundle, mask, ref0 = run(aspect_ratio="16:9 Horizontal")
    w, h = bundle.target_width, bundle.target_height
    assert w % 32 == 0 and h % 32 == 0 and abs(w * h / 2 ** 20 - 2.0) < 0.1, (w, h)
    assert latent["samples"].shape == (1, 64, h // 16, w // 16)
    assert "reference_latents" not in pos[0][1]
    print("t2i OK", w, h)
    # As Reference with no image: Megapixels sizes the canvas both ways
    for mp in (1.0, 4.0):
        b = run(megapixels=mp)[4]
        assert abs(b.target_width * b.target_height / 2 ** 20 - mp) < 0.1, (mp, b.target_width, b.target_height)


def test_edit_reference_matches_target():
    img = torch.rand(1, 900, 1300, 3)
    clip = FakeClip()
    model, pos, neg, latent, bundle, mask, ref0 = run(clip=clip, ref_images={"ref_0": img, "ref_1": torch.rand(1, 500, 500, 3)}, reference_strength=1.5)
    refs = pos[0][1]["reference_latents"]
    assert refs[0].shape[-2:] == latent["samples"].shape[-2:]       # no centring shift
    assert len(refs) == 2 and len(clip.last_images) == 2
    assert neg[0][1]["reference_latents"] is not None
    assert model.wrappers                                            # global strength installed
    print("edit refs OK", latent["samples"].shape, refs[1].shape)


def test_native_recompose_and_inpaint_detailing():
    img = torch.rand(1, 1000, 1000, 3)
    _, pos, _, latent, bundle, _, _ = run(ref_images={"ref_0": img}, aspect_ratio="16:9 Horizontal")
    assert latent["samples"].abs().sum() == 0                        # empty, model recomposes
    assert pos[0][1]["reference_latents"][0].shape[-1] == pos[0][1]["reference_latents"][0].shape[-2]

    m = torch.zeros(1, 1000, 1000)
    m[:, 400:600, 400:600] = 1.0
    model, pos, _, latent, bundle, _, _ = run(ref_images={"ref_0": img}, mask=m, use_detailing=True, detail_padding=20)
    assert bundle.has_crop and "noise_mask" in latent and model.denoise_fn is not None
    out, dbg = nodes.NKDQwenPostsampling.execute(torch.rand(1, latent["samples"].shape[2] * 16, latent["samples"].shape[3] * 16, 4), bundle).args
    assert out.shape == (1, 1000, 1000, 3), out.shape
    print("native recompose + detailing roundtrip OK")


def test_inpaint_post_batch():
    img = torch.rand(1, 640, 640, 3)
    m = torch.zeros(1, 640, 640)
    m[:, 100:300, 100:300] = 1.0
    _, _, _, latent, bundle, _, _ = run(ref_images={"ref_0": img}, mask=m, megapixels=0.4)
    gen = torch.rand(2, bundle.target_height, bundle.target_width, 3)
    out, _ = nodes.NKDQwenPostsampling.execute(gen, bundle, match_original_colors=0.5).args
    assert out.shape[0] == 2
    # the soft edge belongs to the sampler (differential diffusion): pasted back untouched, not crossfaded again
    out, _ = nodes.NKDQwenPostsampling.execute(gen, bundle).args
    band = (bundle.processed_mask[0] > 0) & (bundle.processed_mask[0] < 1)
    assert band.any() and torch.equal(out[:, band], gen[:, band])
    # blend 0 is a plain soft-mask inpaint (core's differential diffusion treats 0 as full strength)
    model = run(ref_images={"ref_0": img}, mask=m, megapixels=0.4, inpaint_blend=0.0)[0]
    assert model.denoise_fn is None


def test_resize_off_returns_native_size():
    g = torch.Generator().manual_seed(0)
    img = torch.rand(1, 1095, 958, 3, generator=g)  # not a multiple of 16
    m = torch.zeros(1, 1095, 958)
    m[:, 300:600, 300:600] = 1.0
    clip = FakeClip()
    _, _, _, latent, bundle, _, _ = run(clip=clip, ref_images={"ref_0": img}, mask=m, resize=False)
    assert latent["samples"].shape[-2:] == (1088 // 16, 944 // 16)    # centre crop, like core's VAE Encode
    assert clip.last_images[0].shape[1:3] == (1088, 960)              # reference rounded to /32, like core's encode
    gen = torch.rand(1, 1088, 944, 3, generator=g)
    out, _ = nodes.NKDQwenPostsampling.execute(gen, bundle, uncrop_feather=16).args
    assert out.shape == (1, 1095, 958, 3), out.shape                  # inpaint goes back into the full original
    assert torch.equal(out[:, :100, :100], img[:, :100, :100])        # far from the mask: exact original
    x0, y0 = bundle.native_crop
    inside = bundle.processed_mask_native[0] >= 1.0
    assert torch.equal(out[:, inside], torch.nn.functional.pad(gen.movedim(-1, 1), (x0, 958 - 944 - x0, y0, 1095 - 1088 - y0)).movedim(1, -1)[:, inside])
    _, _, _, latent, bundle, _, _ = run(ref_images={"ref_0": img}, resize=False)
    out, _ = nodes.NKDQwenPostsampling.execute(gen, bundle).args
    assert out.shape == (1, 1088, 944, 3)                             # an edit stays at the crop size
    print("resize off -> native size, exact original outside OK")
    print("inpaint post batch OK")


def test_reference_control_chain_and_schedule():
    rc = importlib.import_module(pkg + ".reference").NKDQwenReferenceControl
    from comfy.patcher_extension import WrappersMP
    m = qi21.add_ref_control(FakeModel(), qi21.RefControl(index=None, weight=1.5))
    m = rc.execute(m, reference_index=1, weight=2.0).args[0]
    m = rc.execute(m, reference_index=1, weight=3.0, schedule=[1.0, 0.0]).args[0]
    m = rc.execute(m, reference_index=0, weight=0.5, mask=torch.zeros(1, 8, 8)).args[0]   # empty mask = strength only
    wrappers = m.get_wrappers(WrappersMP.DIFFUSION_MODEL, qi21._WRAPPER_KEY)
    assert len(wrappers) == 1
    ctrl = {c.index: c for c in wrappers[0].controls}
    assert set(ctrl) == {None, 0, 1} and ctrl[1].weight == 3.0 and ctrl[0].mask is None
    sig = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    assert qi21._step_progress({"sigmas": torch.tensor([0.5]), "sample_sigmas": sig}) == 0.5
    assert qi21._curve_value([1.0, 0.0], 0.5) == 0.5
    print("reference control chain + schedule OK")


def test_pack_and_alpha():
    clip = FakeClip()
    refs = {"ref_0": torch.rand(1, 640, 640, 4), "ref_1": torch.rand(1, 300, 200, 3), "ref_2": torch.rand(1, 300, 400, 3)}
    _, pos, _, latent, bundle, _, _ = run(clip=clip, ref_images=refs, pack_references=True, megapixels=0.4)
    assert len(pos[0][1]["reference_latents"]) == 2 and len(clip.last_images) == 2
    assert all(im.shape[-1] == 3 for im in clip.last_images)          # vision tower never sees alpha
    gen = torch.rand(1, bundle.target_height, bundle.target_width, 4)
    out, _ = nodes.NKDQwenPostsampling.execute(gen, bundle, alpha="Keep", realign_to_source=True).args
    assert out.shape[-1] == 4
    out, _ = nodes.NKDQwenPostsampling.execute(gen, bundle).args
    assert out.shape[-1] == 3
    print("pack references + alpha keep/discard OK")


def test_parity_with_core_encode():
    # same images + 1 MP must reach the text encoder and the VAE exactly as core's node sends them
    from comfy_extras.nodes_qwen import TextEncodeQwenImage21

    class RecordingVae(FakeVae):
        def __init__(self):
            self.seen = []

        def encode(self, image):
            self.seen.append(image)
            return super().encode(image)

    g = torch.Generator().manual_seed(0)
    imgs = [torch.rand(1, 2048, 1792, 3, generator=g), torch.rand(1, 1024, 572, 3, generator=g)]
    core_clip, core_vae = FakeClip(), RecordingVae()
    _, _, core_latent = TextEncodeQwenImage21.execute(core_clip, "a", "", core_vae, 1024, {"image_1": imgs[0], "image_2": imgs[1]}).args
    ours_clip, ours_vae = FakeClip(), RecordingVae()
    _, _, _, latent, _, _, _ = run(clip=ours_clip, vae=ours_vae, megapixels=1.0, ref_images={"ref_0": imgs[0], "ref_1": imgs[1]})
    assert latent["samples"].shape == core_latent["samples"].shape
    for a, b in zip(core_clip.last_images, ours_clip.last_images):
        assert a.shape == b.shape and torch.equal(a, b), (a.shape, b.shape)
    for a, b in zip(core_vae.seen, ours_vae.seen):
        assert torch.equal(a, b)
    print("parity with core encode OK", tuple(latent["samples"].shape))


if __name__ == "__main__":
    test_resize_off_returns_native_size()
    test_parity_with_core_encode()
    test_pack_and_alpha()
    test_reference_control_chain_and_schedule()
    test_t2i()
    test_edit_reference_matches_target()
    test_native_recompose_and_inpaint_detailing()
    test_inpaint_post_batch()
