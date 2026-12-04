"""Ape clip loader (Stage 1): one planted training clip in the raw-clip format of adapter/fusion_data.clip_raw, so
fusion_data.build and training run unchanged.

Per clip (results/ape/clip_index.csv, keep): the ape's 40 RGB frames X_t (PanAf-SBR video; IR videos: luminance x 3), its SBR masks S_t, and a
plant from results/ape/plants.csv (ape/plant.py: foliage crops chosen to clash with this ape's trajectory). Sampling:
a clip uniformly; with P_CLEAR = 0.1 no plant (the adapter must learn that nothing needs fixing), else an occlusion level
uniformly (15-35 / 35-55 / 55-75% hidden), then one of its <= 8 plants uniformly.
  - X'_t = alpha_t F_t + (1 - alpha_t) X_t over R, with the source's per-frame alpha and pixels (real sway), plant.plant();
  - B = the whole-video colour median of the ape video (cached, results/ape/bg_rgb/); B' = median_t of the planted B (the static
    part of the foliage is in the empty scene, its sway is not);
  - V_t = S_t & (alpha_t < 0.5). Boxes (cx, cy, h) = tight boxes of S_t (design should-fix 9), NaN where S_t is empty;
  - no given track: build() runs the kernel-f16 tracker from the jittered t0 box, as at test time (plan 2026-12-03);
    occ: history nh = 6 at stride 3, x + y Theil-Sen (shift_xy), tau ~ U(2, 6), adaptive gate (as NFO).
    python -m benchmark.nfo_vos.ape.data   -> timing + images/ape/loader_colour.jpg (X'_t, integral image C_t, B', labels)
"""
import json
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from benchmark.nfo_vos.ape import PANAF_ROOT, SBR_ROOT, OUT
from benchmark.nfo_vos.ape.foliage import N
from benchmark.nfo_vos.ape.plant import ape_clip, chroma_ir, frames, plant
from benchmark.nfo_vos.adapter import dataset as D
from benchmark.nfo_vos.adapter.fusion_data import P_MODES, SIGMA_A

P_CLEAR = 0.10


def background(video):
    """Whole-video gray median of the SBR video, cached as results/ape/bg/<video>.png."""
    p = OUT / 'bg' / f'{video}.png'
    if not p.exists():
        cap, fr = cv2.VideoCapture(str(SBR_ROOT / 'videos' / f'{video}.mp4')), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), np.median(np.stack(fr), 0).astype(np.uint8))
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def to_rgb(X):
    """BGR frames (cv2) -> RGB; an IR video (plant.chroma_ir on the middle frame) -> its luminance in all 3 channels, so
    decoder chroma noise never reaches the model. Returns (frames, ir). Used by training clips and the test set alike."""
    ir = bool(chroma_ir(X[len(X) // 2]))
    if ir:
        g = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in X]); return np.repeat(g[..., None], 3, -1), ir
    return np.ascontiguousarray(X[..., ::-1]), ir


def luma3(x):
    return np.repeat(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)[..., None], 3, -1)


def masked_median(X, M, min_n=3):
    """Per-pixel median of frames X [T,H,W,3] over the frames where M [T,H,W] (ape pixels) is False. Pixels free in fewer
    than min_n frames fall back to the plain median and are returned as unseen [H,W] (2026-12-03, user: the empty scene
    must not contain the ape; the whole-video median does wherever the ape rests > 50% of the time)."""
    free = ~M
    Xf = np.where(free[..., None], X.astype(np.float32), np.nan)
    unseen = free.sum(0) < min_n
    B = np.where(unseen[..., None], np.median(X, 0), np.nanmedian(np.where(unseen[None, ..., None], 0, Xf), 0))
    return np.round(B).astype(np.uint8), unseen


def _ape_boxes(video):
    """{frame_id (1-based): [xyxy, ...]} of every ape in the SBR annotation (with or without a mask)."""
    out = {}
    for a in json.load(open(next(SBR_ROOT.glob(f'annotations*/*/{video}.json'))))['annotations']:
        out[a['frame_id']] = [np.array(d['bbox'], float) for d in a['detections']]
    return out


def background_rgb(video, stride=3, margin=0.10):
    """Empty scene B of a video (RGB): masked_median over every stride-th frame, ape pixels = every ape's SBR box dilated
    by margin x (w, h). Cached as results/ape/bg_box/<video>.png (+ <video>_unseen.png: pixels never free of an ape box)."""
    p = OUT / 'bg_box' / f'{video}.png'
    if not p.exists():
        cap, fr, M, k = cv2.VideoCapture(str(SBR_ROOT / 'videos' / f'{video}.mp4')), [], [], 0
        bx = _ape_boxes(video)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if k % stride == 0:
                m = np.zeros(f.shape[:2], bool)
                for b in bx.get(k + 1, []):
                    dw, dh = margin * (b[2] - b[0]), margin * (b[3] - b[1])
                    m[max(int(b[1] - dh), 0):int(np.ceil(b[3] + dh)), max(int(b[0] - dw), 0):int(np.ceil(b[2] + dw))] = True
                fr.append(f); M.append(m)
            k += 1
        B, unseen = masked_median(np.stack(fr), np.stack(M))
        p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), B)
        cv2.imwrite(str(p.with_name(f'{video}_unseen.png')), unseen.astype(np.uint8) * 255)
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def tight_boxes(S):
    out = np.full((len(S), 3), np.nan)
    for t, s in enumerate(S):
        if s.any():
            ys, xs = np.nonzero(s); out[t] = ((xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2, ys.max() - ys.min() + 1)
    return out


def fill(b):
    """NaN rows filled by linear interpolation / nearest at the ends."""
    ok = ~np.isnan(b[:, 0]); t = np.arange(len(b))
    return np.stack([np.interp(t, t[ok], b[ok, j]) for j in range(b.shape[1])], 1)


def clip_raw(row, p, rng):
    """row: a clip_index row; p: a plants.csv row or None (unoccluded)."""
    S, _ = ape_clip(row)
    X, ir = to_rgb(frames(SBR_ROOT / 'videos' / f'{row.video}.mp4', row.start - 1, gray=False))
    bg = background_rgb(row.video); bg = luma3(bg) if ir else bg
    if p is None:
        A = np.zeros(X.shape[:3], np.float32)
    else:
        R = json.loads(row.R); crop = (p.sx1, p.sy1, p.sx2, p.sy2)
        F, _ = to_rgb(frames(PANAF_ROOT / 'videos' / f'{p.src}.mp4', p.src_start, gray=False))
        F = np.stack([luma3(f) for f in F]) if ir else F           # plants.csv matches IR sources to IR apes
        Al = np.load(OUT / 'foliage' / f'{p.src}.npz')['alpha']
        X, A = plant(X, R, F, Al, crop)
        bg = np.median(plant(np.repeat(bg[None], N, 0), R, F, Al, crop)[0], 0).astype(np.uint8)
    boxes = tight_boxes(S); bf = fill(boxes)
    # plan 2026-12-03 Task 4: no given track (build runs the kernel-f16 tracker, train/test parity); history 6 at stride 3
    occ = dict(nh=6, stride=3, tau=float(rng.uniform(2, 6)), z0='adaptive', shift_xy=True,
               level=None if p is None else float(p.bin), h=None if p is None else float(p.h))
    return dict(X=X, bg=bg, V=S & (A < 0.5), S=S, boxes=boxes, bxj=D.jitter(bf, SIGMA_A, rng),
                modes=rng.choice(4, N, p=P_MODES), occ=occ, cid=f'{row.video}:{row.ape_id}:{"clear" if p is None else p.src}')


def index():
    C = pd.read_csv(OUT / 'clip_index.csv'); C = C[C.keep].reset_index(drop=True)
    P = pd.read_csv(OUT / 'plants.csv'); P['ape_id'] = P.ape_id.astype(str); C['ape_id'] = C.ape_id.astype(str)
    return C, {k: g for k, g in P.groupby(['video', 'ape_id'])}


def sample(C, P, rng):
    r = C.iloc[rng.integers(len(C))]; g = P.get((r.video, r.ape_id))
    if g is None or rng.random() < P_CLEAR:
        return r, None
    lv = rng.choice(g.bin.unique()); g = g[g.bin == lv]
    return r, g.iloc[rng.integers(len(g))]


class ApeClips(torch.utils.data.IterableDataset):
    """Endless planted training clips from CPU workers (per-worker seed stream), drop-in for fusion_data.Clips('train')."""

    def __init__(self, seed=0):
        self.seed = seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, wid, 7]); C, P = index()
        while True:
            yield clip_raw(*sample(C, P, rng), rng)


def main():
    """Timing of clip_raw, then one GPU build() per occlusion level of one clip (kernel tracker as in training);
    montage rows: X'_t, the integral image C_t (stride 3, x+y), B', labels (orange hidden, white visible)."""
    import time
    from benchmark.nfo_vos.adapter.fusion_adapter import image_predictor
    from benchmark.nfo_vos.adapter.fusion_data import build, hist_warps
    from benchmark.nfo_vos.adapter.integral_image import integral_image_and_mass
    C, P = index(); rng = np.random.default_rng(0); t0 = time.time()
    for _ in range(3):
        clip_raw(*sample(C, P, rng), rng)
    print(f'clip_raw: {(time.time() - t0) / 3:.2f} s/clip (CPU)', flush=True)
    pred, rows = image_predictor(), []
    for k in range(3):
        r = C.iloc[int(rng.integers(len(C)))]; g = P.get((r.video, r.ape_id))
        p = None if g is None else g[g['rank'] == 0].iloc[min(k, len(g[g['rank'] == 0]) - 1)]
        raw = clip_raw(r, p, rng); f, meta = build(pred, raw, max_targets=4, rng=rng)
        t, oc = 30, raw['occ']; x1, y1, x2, y2 = [int(round(v)) for v in json.loads(r.R)]
        hist, Ms = hist_warps(meta['trk'], t, oc['nh'], True, oc['stride'])
        Cm, _ = integral_image_and_mass([raw['X'][i].astype(np.float32) for i in hist], Ms, raw['bg'].astype(np.float32), oc['tau'], 'adaptive')
        L = np.zeros(raw['S'][t].shape + (3,), np.uint8); L[raw['S'][t]] = (0, 90, 255); L[raw['V'][t]] = (255, 255, 255)
        tiles = [cv2.cvtColor(np.clip(q, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR) for q in (raw['X'][t], Cm, raw['bg'])] + [L]
        row = np.hstack([cv2.resize(q[y1:y2, x1:x2], (220, 180)) for q in tiles])
        hv = 1 - raw['V'][t].sum() / max(raw['S'][t].sum(), 1)
        cv2.putText(row, f'{r.video} {"clear" if p is None else f"level {p.bin}"} hidden {hv:.2f} | X_t, C_t, B, labels', (4, 14), 0, 0.42, (0, 255, 255), 1)
        rows.append(row); print(f'{raw["cid"]}: {len(meta["ts"])} targets, hidden at t={t}: {hv:.2f}', flush=True)
    Path('images/ape').mkdir(parents=True, exist_ok=True); cv2.imwrite('images/ape/loader_colour.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('-> images/ape/loader_colour.jpg')


if __name__ == '__main__':
    main()
