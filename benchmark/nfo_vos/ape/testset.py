"""Ape test set (plan 2026-12-03-ape-layer-sam, Task 5): one 121-frame window per eval-subset video (222: PanAf20K
results/panaf/eval_subset.csv, 74 per occlusion level), its moving flag, f0 prompts and SBR ground truth.

Per video: the chosen ape = the ape with the most frames carrying a non-empty SBR mask (ties: smallest ape_id as text);
f0 = its first such frame (SBR frame ids are 1-based; video index = frame_id - 1); window = f0 .. f0 + 120 (shorter at
the video end, n frames).
moving (design Global Constraints): some 40-frame window starting at f0 + 0, 4, .., 80 with >= 36 present frames has a
net displacement ||c_last - c_first|| of the 5-frame median-filtered GT-box centre >= 0.5 median box widths of that window.
b_contam: some pixel lies inside the chosen ape's mask in > 50% of the video's frames (the whole-video median
background B then contains the ape there).
    python -m benchmark.nfo_vos.ape.testset   -> results/ape/test_windows.csv (+ counts per occlusion level)
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as M
from scipy.ndimage import median_filter

from benchmark.nfo_vos.ape import PANAF, SBR_ROOT, OUT
from benchmark.nfo_vos.ape.plant import frames

N_WIN, WIN, STEP, MAX_S0, MIN_PRESENT, MOVE = 121, 40, 4, 80, 36, 0.5
CSV = OUT / 'test_windows.csv'


def _ann(video):
    return next(SBR_ROOT.glob(f'annotations*/*/{video}.json'))


def _tracks(video):
    """{ape_id: {frame_id: (bbox xyxy, rle)}} over detections with a non-empty mask."""
    tr = {}
    for a in json.load(open(_ann(video)))['annotations']:
        for d in a['detections']:
            s = d['segmentation']
            if not s:
                continue
            rle = {'size': s['size'], 'counts': s['counts'].encode() if isinstance(s['counts'], str) else s['counts']}
            if M.area(rle) > 0:
                tr.setdefault(str(d['ape_id']), {})[a['frame_id']] = (np.array(d['bbox'], float), rle)
    return tr


def _choose(tr):
    aid = sorted(tr, key=lambda k: (-len(tr[k]), k))[0]
    return aid, min(tr[aid])


def moving(boxes, w=None):
    """boxes [T, 4] xyxy (NaN = absent), index 0 = f0. Returns (moving, max net displacement in box widths). w: fixed
    box width; None = the median width of each window's present boxes."""
    best = 0.0
    for s0 in range(0, MAX_S0 + 1, STEP):
        B = boxes[s0:s0 + WIN]; B = B[~np.isnan(B[:, 0])]
        if len(B) < MIN_PRESENT:
            continue
        c = median_filter(np.c_[(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], size=(5, 1), mode='nearest')
        best = max(best, float(np.linalg.norm(c[-1] - c[0]) / (w or np.median(B[:, 2] - B[:, 0]))))
    return best >= MOVE, best


def _row(video, occlusion):
    tr = _tracks(video); aid, f0 = _choose(tr); t = tr[aid]
    nf = int(cv2.VideoCapture(str(SBR_ROOT / 'videos' / f'{video}.mp4')).get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(N_WIN, nf - (f0 - 1))
    boxes = np.array([t[f0 + k][0] if f0 + k in t else [np.nan] * 4 for k in range(n)])
    mv, d = moving(boxes)
    cover = sum(M.decode(r).astype(np.uint16) for _, r in t.values())
    return dict(video=video, occlusion=occlusion, ape_id=aid, f0=f0, n=n, moving=mv, net_disp=round(d, 4),
                b_contam=bool(cover.max() > 0.5 * nf))


def windows(cache=True):
    if cache and CSV.exists():
        return pd.read_csv(CSV, dtype={'ape_id': str})
    E = pd.read_csv(PANAF / 'results' / 'panaf' / 'eval_subset.csv')
    W = pd.DataFrame([_row(v, o) for v, o in zip(E.video, E.occlusion)])
    CSV.parent.mkdir(parents=True, exist_ok=True); W.to_csv(CSV, index=False)
    return W


def background_rgb(video):
    """Whole-video colour median (RGB), cached as results/ape/bg_rgb/<video>.png."""
    p = OUT / 'bg_rgb' / f'{video}.png'
    if not p.exists():
        cap, fr = cv2.VideoCapture(str(SBR_ROOT / 'videos' / f'{video}.mp4')), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(f)
        p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), np.median(np.stack(fr), 0).astype(np.uint8))
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def load_window(video):
    r = windows().set_index('video').loc[video]
    f0, n = int(r.f0), int(r.n); t = _tracks(video)[str(r.ape_id)]
    X = frames(SBR_ROOT / 'videos' / f'{video}.mp4', f0 - 1, n=n, gray=False)[..., ::-1].copy()
    S = np.zeros(X.shape[:3], bool); boxes = np.full((n, 4), np.nan)
    for k in range(n):
        if f0 + k in t:
            S[k] = M.decode(t[f0 + k][1]).astype(bool); boxes[k] = t[f0 + k][0]
    ys, xs = np.nonzero(S[0])
    dt = cv2.distanceTransform(S[0].astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return dict(X=X, bg=background_rgb(video), S=S, boxes=boxes, box0=(xs.min(), ys.min(), xs.max(), ys.max()),
                pt0=(int(x), int(y)), ape_id=str(r.ape_id), f0=f0)


if __name__ == '__main__':
    w = windows(cache=False)
    print(w.groupby('occlusion')[['moving', 'b_contam']].sum(), f'\n-> {CSV}')
