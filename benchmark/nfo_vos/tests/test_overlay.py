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
