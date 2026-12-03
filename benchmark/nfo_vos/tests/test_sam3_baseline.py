"""SAM 3 NFO baseline (2026-12-03): text prompt 'person' only; the mask per frame is the union of all tracks."""
import numpy as np
from benchmark.nfo_vos.baselines import run_sam3_video as S3


def test_union_masks_merges_tracks_and_handles_none():
    m = np.zeros((2, 4, 5), bool); m[0, 0, 0] = m[1, 3, 4] = True
    u = S3.union_mask({'out_binary_masks': m}, 4, 5)
    assert u.sum() == 2 and u[0, 0] and u[3, 4]
    assert not S3.union_mask({'out_binary_masks': np.zeros((0, 4, 5), bool)}, 4, 5).any()
