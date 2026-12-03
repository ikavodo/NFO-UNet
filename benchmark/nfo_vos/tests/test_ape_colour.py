"""Plan 2026-12-03-ape-layer-sam Task 3: colour frames; the integral's change gate on luminance, the blend per channel."""
import numpy as np
from benchmark.nfo_vos.adapter.integral_image import integral_image_and_mass


def _frames(rng, n=6, H=40, W=50):
    bg = rng.uniform(60, 200, (H, W)).astype(np.float32)
    imgs = [bg + rng.normal(0, 2, (H, W)).astype(np.float32) for _ in range(n)]
    for k, im in enumerate(imgs):
        im[10:25, 5 + 3 * k:20 + 3 * k] += 80                      # a moving bright object
    Ms = [np.float32([[1, 0, 2 * (n - k)], [0, 1, 0]]) for k in range(n)]
    return imgs, Ms, bg


def test_integral_gray_as_rgb():
    imgs, Ms, bg = _frames(np.random.default_rng(0))
    C, a = integral_image_and_mass(imgs, Ms, bg, z0='adaptive')
    rgb = lambda x: np.repeat(x[..., None], 3, -1)
    C3, a3 = integral_image_and_mass([rgb(x) for x in imgs], Ms, rgb(bg), z0='adaptive')
    assert C3.shape == C.shape + (3,) and a3.shape == a.shape
    assert all(np.allclose(C3[..., c], C, atol=1e-4) for c in range(3)) and np.allclose(a3, a, atol=1e-4)


def test_integral_colour_gate_on_luma():
    """Patch 1: chroma change at constant luminance (ΔR·0.299 + ΔG·0.587 = 0) -> no evidence; patch 2: the same
    magnitude as a luminance change -> evidence. Sensor noise keeps the robust z-score's MAD > 0."""
    H, W = 60, 60
    bg = np.full((H, W, 3), 100, np.float32)
    im = bg + np.random.default_rng(1).normal(0, 1, bg.shape).astype(np.float32)
    im[5:20, 5:20, 0] += 0.587 * 60 / 0.299; im[5:20, 5:20, 1] -= 60          # chroma only
    im[35:50, 35:50] += 60                                                     # luminance
    I = np.float32([[1, 0, 0], [0, 1, 0]])
    _, a = integral_image_and_mass([im] * 3, [I] * 3, bg, z0=3.0)
    noise = a[25:60, 0:30].mean()                       # unchanged background: the soft gate σ(z − 3) on sensor noise
    assert abs(a[5:20, 5:20].mean() - noise) < 0.03 and a[35:50, 35:50].mean() > 0.95


import pytest, torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_sam_feats_colour_equals_gray_replicated():
    from benchmark.nfo_vos.adapter.fusion_adapter import image_predictor
    from benchmark.nfo_vos.adapter.fusion_data import sam_feats
    g = np.random.default_rng(0).integers(0, 255, (2, 120, 160), dtype=np.uint8)
    pred = image_predictor()
    with torch.no_grad():
        a, b = sam_feats(pred, g), sam_feats(pred, np.repeat(g[..., None], 3, -1))
    # same values, different memory layout -> different conv kernels (contiguous copies of both are bit-identical)
    assert all(float((x - y).float().abs().mean() / x.float().abs().mean()) < 2e-3 for x, y in zip(a, b))
