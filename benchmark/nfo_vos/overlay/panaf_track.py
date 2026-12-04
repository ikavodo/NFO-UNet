"""Does the kernel-f16 tracker hold on real occluded PanAf apes, given a convincing empty scene? (2026-12-04, findings 40)
Videos: the occluded, moving test windows of the ape design (`results/ape/test_windows.csv`: target ape id, frames
f0..f0+120; frame_id k = video index k − 1, as exp/ape `ape/testset.load_window`) that have >= 5 ape-free frames
(no GT box of any ape). Empty scene B = per-pixel median of up to 30 evenly spaced ape-free frames of the whole video
(mostly after the window: the user's assumption is that a background frame is available, not that it is causal).
Tracker = `adapter.tracker.kernel_track` unchanged (α = 0) on 1 − cos(F_t, F_B), SAM2.1 b+ stride-16 features of the RGB
frames, bilinearly upsampled to native size; t0 = the target's GT box at f0. Do-nothing control: the t0 centre held.
Error = centre distance / GT box height per frame with a target box. Pre-registered: a video is *tracked* if error
<= 0.5 in >= 80% of its frames. Also bg_resid = median |X_t − B| outside all GT boxes (dilated 10%), grey levels: a
lighting/exposure check on B.
    python -m benchmark.nfo_vos.overlay.panaf_track   -> results/benchmark/overlay/panaf_track.csv, images/benchmark/overlay/panaf_track.jpg
"""
import glob
import json
import os

import cv2
import numpy as np
import pandas as pd
import torch

from benchmark.nfo_vos.adapter.tracker import kernel_track
from benchmark.nfo_vos.overlay.panaf_scenarios import SBR_ROOT

OUT, IMG = 'results/benchmark/overlay', 'images/benchmark/overlay'
NB, MIN_FREE, BATCH = 30, 5, 8
TRACKER = os.environ.get('TRACKER', 'kernel')   # 'blob' = overlay/blob_track (Kalman + Hungarian + merge rule) on the same maps


def read(video, idx):
    cap = cv2.VideoCapture(str(SBR_ROOT / 'videos' / f'{video}.mp4')); want, out, i = set(idx), {}, 0
    while len(out) < len(want):
        ok, x = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        i += 1
    return [out[i] for i in idx if i in out]


def ann(video):
    A = json.load(open(next(SBR_ROOT.glob(f'annotations*/*/{video}.json'))))['annotations']
    return {a['frame_id']: a['detections'] for a in A}


def maps(pred, X, B):
    with torch.inference_mode():
        pred.set_image(B); FB = pred._features['image_embed'][0].float(); m = []
        for i in range(0, len(X), BATCH):
            pred.set_image_batch(X[i:i + BATCH])
            m += [1 - torch.nn.functional.cosine_similarity(a, FB, dim=0) for a in pred._features['image_embed'].float()]
    return torch.stack(m)                                                       # [T, 64, 64] on the GPU


def run(r, pred):
    A = ann(r.video); free = sorted(k for k, d in A.items() if not d)
    if len(free) < MIN_FREE:
        return None
    pick = [free[i] - 1 for i in np.linspace(0, len(free) - 1, min(NB, len(free))).astype(int)]
    B = np.median(np.stack(read(r.video, pick)), 0).astype(np.uint8)
    ks = list(range(r.f0, r.f0 + r.n)); X = read(r.video, [k - 1 for k in ks]); ks = ks[:len(X)]
    H, W = B.shape[:2]
    cache = f'{OUT}/panaf_maps/{r.video}.npz'
    if os.path.exists(cache):
        m16 = torch.as_tensor(np.load(cache)['m'].astype(np.float32)).cuda()
    else:
        m16 = maps(pred, X, B); os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, m=m16.cpu().numpy().astype(np.float16))
    M = torch.nn.functional.interpolate(m16[:, None], size=(H, W), mode='bilinear', align_corners=False)[:, 0]
    tgt = lambda k: next((np.array(d['bbox'], float) for d in A.get(k, []) if str(d['ape_id']) == str(r.ape_id)), None)
    b0 = tgt(ks[0]); c0 = (b0[:2] + b0[2:]) / 2
    if TRACKER == 'blob':
        from benchmark.nfo_vos.overlay.blob_track import blob_track
        C = blob_track(M.cpu().numpy(), b0)
    else:
        C = kernel_track(M, c0, b0[2] - b0[0], b0[3] - b0[1])
    err, err0, resid = [], [], []
    for t, k in enumerate(ks):
        b = tgt(k)
        if b is None:
            continue
        c, h = (b[:2] + b[2:]) / 2, b[3] - b[1]
        err.append(np.linalg.norm(C[t] - c) / h); err0.append(np.linalg.norm(c0 - c) / h)
        if t % 10 == 0:
            bg = np.ones((H, W), bool)
            for d in A.get(k, []):
                x0, y0, x1, y1 = d['bbox']; dx, dy = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
                bg[max(0, int(y0 - dy)):int(y1 + dy), max(0, int(x0 - dx)):int(x1 + dx)] = False
            resid.append(np.median(np.abs(X[t].astype(np.float32) - B)[bg]))
    err, err0 = np.array(err), np.array(err0); tm = len(ks) * 3 // 4
    snap = X[tm].copy(); b = tgt(ks[tm])
    if b is not None:
        cv2.rectangle(snap, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), (0, 255, 0), 2)
    hw, hh = (b0[2] - b0[0]) / 2, (b0[3] - b0[1]) / 2
    cv2.rectangle(snap, (int(C[tm][0] - hw), int(C[tm][1] - hh)), (int(C[tm][0] + hw), int(C[tm][1] + hh)), (255, 0, 0), 2)
    row = dict(video=r.video, n_free=len(free), n=len(err), err_med=np.median(err), ok_frac=(err <= 0.5).mean(),
               tracked=(err <= 0.5).mean() >= 0.8, hold_med=np.median(err0), hold_ok=(err0 <= 0.5).mean(),
               bg_resid=float(np.median(resid)), ir=bool(np.abs(X[0][..., 0].astype(int) - X[0][..., 2]).mean() < 2))
    return row, cv2.resize(snap, (240, int(240 * H / W)))


def main():
    from benchmark.nfo_vos.adapter.fusion_adapter import image_predictor
    pred = image_predictor(); W = pd.read_csv('results/ape/test_windows.csv')
    W = W[(W.occlusion == 'occluded') & W.moving]; rows, tiles = [], []
    for i, r in enumerate(W.itertuples()):
        o = run(r, pred)
        if o:
            rows.append(o[0]); tiles.append(cv2.putText(o[1], f"{r.video} {o[0]['err_med']:.2f}", (3, 14),
                                                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1))
            print(i, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o[0].items()}, flush=True)
    D = pd.DataFrame(rows); D.to_csv(f"{OUT}/panaf_track{'' if TRACKER == 'kernel' else '_' + TRACKER}.csv", index=False)
    print(f"tracked {D.tracked.sum()}/{len(D)} | err median {D.err_med.median():.3f} (hold {D.hold_med.median():.3f}) | "
          f"ok_frac median {D.ok_frac.median():.2f} (hold {D.hold_ok.median():.2f}) | IR {D.ir.sum()}")
    th = max(t.shape[0] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
    cv2.imwrite(f"{IMG}/panaf_track{'' if TRACKER == 'kernel' else '_' + TRACKER}.jpg", cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]),
                                                         cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"-> {IMG}/panaf_track{'' if TRACKER == 'kernel' else '_' + TRACKER}.jpg")


if __name__ == '__main__':
    main()
