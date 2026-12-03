"""Plan 2026-12-03-ape-layer-sam Task 2: history stride (apes: 3) and x+y shift; stride 1 = the NFO path unchanged."""
import numpy as np
from benchmark.nfo_vos.adapter.fusion_data import hist_warps, theil_at


def _old_hist_warps(trk, t, nh, xy=False):          # the pre-change function (fusion_data.py @ 9bd56fd), verbatim
    hist = list(range(t - nh, t))
    cs = list(range(max(0, t - 12), t + 1))
    fx = theil_at(cs, [trk[l, 0] for l in cs], [t] + hist)
    fy = theil_at(cs, [trk[l, 1] for l in cs], [t] + hist) if xy else None
    return hist, [np.float32([[1, 0, fx[t] - fx[i]], [0, 1, fy[t] - fy[i] if xy else 0]]) for i in hist]


def test_hist_warps_stride1_identical():
    trk = np.random.default_rng(0).normal(0, 5, (40, 2)).cumsum(0) + 300
    for xy in (False, True):
        h0, M0 = _old_hist_warps(trk, 30, 6, xy)
        h1, M1 = hist_warps(trk, 30, 6, xy)
        assert h0 == h1 == list(range(24, 30)) and all(np.array_equal(a, b) for a, b in zip(M0, M1))


def test_hist_warps_stride3():
    l = np.arange(40.)
    trk = np.c_[100 + 2 * l, 200 - l]                  # (vx, vy) = (2, -1) px/frame
    h, Ms = hist_warps(trk, 30, 6, xy=True, stride=3)
    assert h == [12, 15, 18, 21, 24, 27]
    assert np.allclose(Ms[-1], [[1, 0, 6], [0, 1, -3]], atol=1e-4)
    assert np.allclose(Ms[0], [[1, 0, 36], [0, 1, -18]], atol=1e-4)
