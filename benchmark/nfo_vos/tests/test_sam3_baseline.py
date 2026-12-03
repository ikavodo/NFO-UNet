"""SAM 3 NFO baseline (2026-12-03): the instance prompt equals B0's (t0 box + point p*), the text arm unions all tracks."""
import numpy as np
from benchmark.nfo_vos.baselines import run_sam3_video as S3


def test_tracker_prompt_is_b0_box_and_point_normalised():
    pts, lab = S3.tracker_prompt([80, 60, 160, 300], [120, 150], 800, 600)
    assert np.allclose(pts, [[0.1, 0.1], [0.2, 0.5], [0.15, 0.25]]) and lab == [2, 3, 1]   # SAM2 box-as-points labels


def test_union_masks_merges_tracks_and_handles_none():
    m = np.zeros((2, 4, 5), bool); m[0, 0, 0] = m[1, 3, 4] = True
    u = S3.union_mask({'out_binary_masks': m}, 4, 5)
    assert u.sum() == 2 and u[0, 0] and u[3, 4]
    assert not S3.union_mask({'out_binary_masks': np.zeros((0, 4, 5), bool)}, 4, 5).any()
