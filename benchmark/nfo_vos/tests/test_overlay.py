"""Overlaid NFO crossings (overlay/compose.py). Needs the native seq1 frames (skips without them)."""
import os

import numpy as np
import pytest

from benchmark.nfo_vos import trials as TR

pytestmark = pytest.mark.skipif(not os.path.isdir(f'{TR.NATIVE}/seq1'), reason='native NFO frames absent')


@pytest.fixture(scope='module')
def C():
    from benchmark.nfo_vos.overlay.compose import cases
    return cases()


def test_case_counts(C):
    k = [c['kind'] for c in C]
    assert (k.count('opposite'), k.count('same'), k.count('standing')) == (32, 24, 8)


def test_nothing_pasted_outside_b(C):
    from benchmark.nfo_vos.overlay.compose import composite, frames
    c = C[0]; A = frames(c['a']['id'])
    o = composite(dict(c, s0=10_000))
    assert np.array_equal(o['X'], A) and np.isnan(o['box_b']).all() and (o['s'] == -1).all()


def test_self_overlay_is_identity(C):
    from benchmark.nfo_vos.overlay.compose import composite, frames
    a = C[0]['a']; A = frames(a['id'])
    o = composite(dict(a=a, b=a, kind='same', r=1, s0=0))
    assert np.abs(o['X'] - A).max() < 1e-3


def test_standing_box_constant(C):
    from benchmark.nfo_vos.overlay.compose import composite
    o = composite(next(c for c in C if c['kind'] == 'standing'))
    B = o['box_b'][~np.isnan(o['box_b'][:, 0])]
    assert len(B) == len(o['X']) and (B == B[0]).all()


def _blocks(vs, T=12, H=80, W=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(100, 3, (T, H, W)).astype(np.float32); G = np.zeros_like(X); boxes = []
    for i, (v, x) in enumerate(vs):
        tex = rng.uniform(150, 250, (40, 20)).astype(np.float32)
        for t in range(T):
            xx = x + v * t; X[t, 20 + 0:60, xx:xx + 20] = tex; G[t, 20:60, xx:xx + 20] = 1
        boxes.append([x + v * (T - 1), 20, x + v * (T - 1) + 20, 60])
    return X, G, boxes


def test_vel_hat_recovers_shift():
    from benchmark.nfo_vos.overlay.screen import vel_hat
    X, G, (b,) = _blocks([(7, 10)])
    assert vel_hat(X, G, b, 11) == 7


def test_vel_hat_two_blocks():
    from benchmark.nfo_vos.overlay.screen import vel_hat
    X, G, (ba, bb) = _blocks([(7, 5), (-7, 175)], T=10)
    assert vel_hat(X, G, ba, 9) == 7 and vel_hat(X, G, bb, 9) == -7


def test_switched():
    from benchmark.nfo_vos.overlay.screen import switched
    T = 12; ba = np.tile([0., 0, 20, 40], (T, 1)); bb = np.tile([100., 0, 120, 40], (T, 1))
    ca, cb = np.array([10., 20]), np.array([110., 20])
    assert switched(np.array([ca] * 6 + [cb] * 6), ba, bb)
    assert not switched(np.array([ca] * 8 + [cb] * 4), ba, bb)
