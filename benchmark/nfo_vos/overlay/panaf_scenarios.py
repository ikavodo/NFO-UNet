"""Which occluded PanAf test videos match an NFO overlay scenario? (2026-12-04; GT boxes only, no method run)
Test set = the ape design's windows (`results/ape/test_windows.csv`, exp/ape `ape/testset.py`): per occluded video the
target ape id (most frames with a non-empty SBR mask), frames f0..f0+120, `moving` (net displacement ≥ 0.5 box widths
in some 40-frame window) and `b_contam` (a target-mask pixel covered in > 50% of the video, so the whole-video median
is not an empty scene).
Per other ape j in the window, frames are *near* when the centre distance < the mean box width of the two (the overlay
switch metric's separation rule, overlay/screen.py). An encounter = a run of near frames. Its kind, from j's and the
target's centre displacement over the run ± 10 frames (in median box widths):
    standing  : j moves < 0.5 widths
    opposite  : both move ≥ 0.5 and their x displacements have opposite signs
    same      : both move, same sign
    target-static : j moves, the target does not
`passes` = the sign of x_target − x_j differs before and after the encounter (they cross in x).
Video scenario = alone (no other ape in the window) / others far (never near) / the encounter kinds present.
Scale = max/min of the 9-frame median target box height in the window.
    python -m benchmark.nfo_vos.overlay.panaf_scenarios   -> results/benchmark/overlay/panaf_scenarios.csv
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

SBR_ROOT = Path(os.environ.get('SBR_ROOT', '../PanAf-SBR/extracted/PanAf-SBR-Masks-24FPS')).resolve()
PAD = 10


def boxes(video):
    """{ape_id: {frame_id: xyxy}} over all detections (amodal GT boxes, mask or not)."""
    tr = {}
    for a in json.load(open(next(SBR_ROOT.glob(f'annotations*/*/{video}.json'))))['annotations']:
        for d in a['detections']:
            tr.setdefault(str(d['ape_id']), {})[a['frame_id']] = np.array(d['bbox'], float)
    return tr


def disp(tr, ks, w):
    """x and total centre displacement (in widths w) between the first and last available frame of ks."""
    ks = [k for k in ks if k in tr]
    if len(ks) < 2:
        return 0.0, 0.0
    c0, c1 = [(tr[k][:2] + tr[k][2:]) / 2 for k in (ks[0], ks[-1])]
    return (c1[0] - c0[0]) / w, float(np.linalg.norm(c1 - c0)) / w


def row(r):
    tr = boxes(r.video); T = tr[str(r.ape_id)]; F = range(r.f0, r.f0 + r.n)
    kt = [k for k in F if k in T]; W = np.median([T[k][2] - T[k][0] for k in kt])
    h = median_filter(np.array([T[k][3] - T[k][1] for k in kt]), 9, mode='nearest')
    out = dict(video=r.video, moving=r.moving, b_contam=r.b_contam, n_other=0, scale=round(float(h.max() / h.min()), 2))
    enc = []
    for j, J in tr.items():
        if j == str(r.ape_id) or not any(k in J for k in F):
            continue
        out['n_other'] += 1
        both = [k for k in F if k in J and k in T]
        near = [k for k in both if np.linalg.norm((T[k][:2] + T[k][2:]) / 2 - (J[k][:2] + J[k][2:]) / 2)
                < ((T[k][2] - T[k][0]) + (J[k][2] - J[k][0])) / 2]
        runs = np.split(np.array(near), np.flatnonzero(np.diff(near) > 1) + 1) if near else []
        for run in runs:
            span = range(run[0] - PAD, run[-1] + PAD + 1)
            (xt, dt), (xj, dj) = disp(T, span, W), disp(J, span, W)
            kind = ('standing' if dj < 0.5 else 'target-static' if dt < 0.5 else 'opposite' if xt * xj < 0 else 'same')
            pre = [k for k in both if k < run[0]]; post = [k for k in both if k > run[-1]]
            side = lambda k: np.sign((T[k][0] + T[k][2]) - (J[k][0] + J[k][2]))
            passes = bool(pre and post and side(pre[-1]) != side(post[0]))
            enc.append(f'{kind}{"+pass" if passes else ""}')
    out['encounters'] = ';'.join(sorted(enc))
    kinds = {e.split('+')[0] for e in enc}
    out['scenario'] = ('alone' if not out['n_other'] else 'others far' if not enc else
                       next(k for k in ('opposite', 'same', 'standing', 'target-static') if k in kinds))
    return out


def main():
    W = pd.read_csv('results/ape/test_windows.csv'); W = W[W.occlusion == 'occluded']
    D = pd.DataFrame([row(r) for r in W.itertuples()])
    D.to_csv('results/benchmark/overlay/panaf_scenarios.csv', index=False)
    D['clean_B'] = ~D.b_contam
    print(pd.crosstab(D.scenario, [D.moving, D.clean_B], margins=True))
    print('pass encounters:', D.encounters.str.count(r'\+pass').sum(), '| scale > 1.5x:', (D.scale > 1.5).sum(), 'of', len(D))


if __name__ == '__main__':
    main()
