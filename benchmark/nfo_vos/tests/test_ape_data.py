import numpy as np, pandas as pd, pytest
from benchmark.nfo_vos.ape import OUT

pytestmark = pytest.mark.skipif(not (OUT / 'plants.csv').exists(), reason='needs results/ape (pool + plants)')


def test_ape_clip_raw_colour():
    """Plan 2026-12-03 Task 4: colour RGB frames, no given track (build runs the kernel tracker), stride 3, history 6."""
    from benchmark.nfo_vos.ape.data import index, clip_raw, N
    C, P = index(); r = C.iloc[0]; g = P[(r.video, r.ape_id)]; p = g[g['rank'] == 0].iloc[0]
    d = clip_raw(r, p, np.random.default_rng(0))
    assert d['X'].shape == (N, r.H, r.W, 3) and d['X'].dtype == np.uint8 and d['bg'].shape == (r.H, r.W, 3)
    assert 'track' not in d and d['occ']['stride'] == 3 and d['occ']['nh'] == 6 and d['occ']['shift_xy']
    assert not (d['V'] & ~d['S']).any()                                            # visible is part of the ape
    hid = [1 - v.sum() / s.sum() for v, s in zip(d['V'], d['S']) if s.any()]
    assert abs(np.median(hid) - p.h) < 0.15                                         # per-frame alpha ~ the searched median
    assert not np.isnan(d['bxj']).any()


def test_ir_clip_has_equal_channels():
    from benchmark.nfo_vos.ape.data import index, clip_raw
    C, P = index(); ir = set(pd.read_csv(OUT / 'foliage_index.csv').query('ir == 1').video)
    for (v, a), g in P.items():
        g = g[g.src.isin(ir)]
        if len(g):
            r = C[(C.video == v) & (C.ape_id == a)].iloc[0]; d = clip_raw(r, g.iloc[0], np.random.default_rng(0))
            break
    assert (d['X'][..., 0] == d['X'][..., 1]).all() and (d['X'][..., 1] == d['X'][..., 2]).all()
    assert (d['bg'][..., 0] == d['bg'][..., 2]).all()


def test_to_rgb_flips_colour_and_greys_ir():
    from benchmark.nfo_vos.ape.data import to_rgb
    rng = np.random.default_rng(0)
    col = rng.integers(0, 255, (3, 8, 8, 3), dtype=np.uint8)
    out, ir = to_rgb(col)
    assert not ir and (out == col[..., ::-1]).all()
    g = rng.integers(0, 255, (3, 8, 8, 1), dtype=np.uint8); nir = np.clip(np.repeat(g, 3, -1).astype(int) + [1, 0, -1], 0, 255).astype(np.uint8)
    out, ir = to_rgb(nir)
    assert ir and (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()


def test_clear_clip_is_unoccluded():
    from benchmark.nfo_vos.ape.data import index, clip_raw
    C, _ = index(); d = clip_raw(C.iloc[0], None, np.random.default_rng(0))
    assert (d['V'] == d['S']).all()


def test_masked_median_recovers_background_under_a_resting_ape():
    """Empty scene (2026-12-03, user): an ape covering a region in 70% of the frames contaminates the plain median; the
    per-pixel median over frames where the pixel is outside every ape box recovers the background; a pixel covered in
    every frame falls back to the plain median and is reported as unseen."""
    from benchmark.nfo_vos.ape.data import masked_median
    T, H, W = 20, 10, 12
    bg = np.full((H, W, 3), 50, np.uint8); X = np.repeat(bg[None], T, 0).copy(); M = np.zeros((T, H, W), bool)
    X[:14, 2:6, 2:6] = 200; M[:14, 2:6, 2:6] = True               # resting ape, 70% of frames
    X[:, 8:, 10:] = 120; M[:, 8:, 10:] = True                       # never uncovered
    B, unseen = masked_median(X, M)
    assert (B[2:6, 2:6] == 50).all() and (np.median(X, 0)[2:6, 2:6] == 200).all()
    assert unseen[8:, 10:].all() and unseen.sum() == 2 * 2 and (B[8:, 10:] == 120).all()
