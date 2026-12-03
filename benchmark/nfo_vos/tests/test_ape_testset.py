"""Plan 2026-12-03-ape-layer-sam Task 5: the ape test set (eval-subset windows, moving flag, f0 prompts)."""
import numpy as np
import pytest
from benchmark.nfo_vos.ape import SBR_ROOT

pytestmark = pytest.mark.skipif(not SBR_ROOT.exists(), reason='needs PanAf-SBR')


def test_moving_counts():
    from benchmark.nfo_vos.ape.testset import windows
    w = windows()
    assert len(w) == 222
    assert w.groupby('occlusion').moving.sum().to_dict() == {'clear': 25, 'occluded': 46, 'partial': 32}


def test_moving_static_and_walking():
    from benchmark.nfo_vos.ape.testset import moving
    still = np.tile([100., 100., 150., 200.], (121, 1))                          # w = 50
    walk = still + np.arange(121)[:, None] * np.array([1., 0, 1., 0])            # 1 px/frame: 40 px per window = 0.8 w
    assert moving(still) == (False, 0.0)
    ok, d = moving(walk)
    assert ok and abs(d - 39 / 50) < 1e-6


def test_pt0_inside_mask_and_box0_tight():
    from benchmark.nfo_vos.ape.testset import load_window, windows
    for v in windows().video[:5]:
        w = load_window(v)
        x, y = w['pt0']
        assert w['S'][0][y, x]
        ys, xs = np.nonzero(w['S'][0])
        assert tuple(w['box0']) == (xs.min(), ys.min(), xs.max(), ys.max())
        assert w['X'].shape[-1] == 3 and w['X'].shape[:3] == w['S'].shape and w['bg'].shape == w['X'].shape[1:]


def test_ape_id_deterministic():
    from benchmark.nfo_vos.ape.testset import windows
    a, b = windows(cache=False), windows(cache=False)
    assert (a[['video', 'ape_id', 'f0']].values == b[['video', 'ape_id', 'f0']].values).all()
