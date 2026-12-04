"""Does the empty-scene tracker transfer to real occluded apes? trk vs B0 on 40 PanAf videos (2026-12-04, findings 42).
Videos (`overlay/panaf40.csv`, fixed by GT-only criteria before any arm ran): the occluded test windows of the ape design
(`results/ape/test_windows.csv`: target ape, frames f0..f0+n−1, frame_id k = video index k − 1) where the ape moves and
the video has >= 5 ape-free frames (findings 40). All 40 are reported, tracker misses included.
Both arms read the same JPEG frames (q 95) and get the same t0 prompt: the tight box of the target's SBR mask at f0 + a
point at its distance-transform maximum (ape design spec, B0 row). fp16 autocast for both.
    b0  : SAM2.1 b+ video predictor (baselines/run_sam2_video 'b0' config), prompt at t0, then memory propagation.
    trk : SAM2.1 b+ image predictor per frame, no memory; t0 = the t0 prompt, t >= 1 = the kernel-f16 tracker box
          (fixed t0 size, `adapter/tracker.kernel_track`, α 0) + its centre. Tracker input: 1 − cos(F_t, F_B), F_B = SAM2
          features of the empty scene B = median of <= 30 ape-free frames (overlay/panaf_track, GT picks the frames:
          the "background frame available" assumption).
Scores, frames t >= 1: J vs the SBR mask of the target (empty GT: 1 if the prediction is empty, else 0); box AUC = LaSOT
one-pass AUC of the mask's box vs the amodal GT box on frames with a GT box (eval/box_metrics.ope).
Pre-registered: primary trk − b0 box AUC, paired video bootstrap (2000, seed 0); CI lower bound > 0 -> PanAf joins the
localisation claim. J reported beside it.
    python -m benchmark.nfo_vos.overlay.panaf_arms run      -> results/benchmark/overlay/panaf_arms.csv, masks, contact sheet
    python -m benchmark.nfo_vos.overlay.panaf_arms report   -> the paired table
    SMOKE=1 ... run                                         -> first video, 10 frames (no CSV)
"""
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools import mask as M

from benchmark.nfo_vos.adapter.tracker import kernel_track
from benchmark.nfo_vos.eval.box_metrics import mask_box, ope
from benchmark.nfo_vos.overlay.panaf_track import NB, ann, read

OUT, IMG = 'results/benchmark/overlay', 'images/benchmark/overlay'
SMOKE = os.environ.get('SMOKE') == '1'
AC = lambda: torch.autocast('cuda', dtype=torch.float16)


def target(A, k, aid, H, W):
    """(amodal xyxy | None, visible mask [H, W] bool) of ape aid at frame k."""
    d = next((d for d in A.get(k, []) if str(d['ape_id']) == str(aid)), None)
    if d is None:
        return None, np.zeros((H, W), bool)
    s = d.get('segmentation')
    if not s:
        return np.array(d['bbox'], float), np.zeros((H, W), bool)
    rle = {'size': s['size'], 'counts': s['counts'].encode() if isinstance(s['counts'], str) else s['counts']}
    return np.array(d['bbox'], float), M.decode(rle).astype(bool)


def prompt(m):
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); y, x = np.unravel_index(dt.argmax(), dt.shape)
    return mask_box(m).astype(np.float32), np.array([x, y], np.float32)


def run_b0(vp, d, box, pt, T, H, W):
    with torch.inference_mode(), AC():
        st = vp.init_state(d, offload_video_to_cpu=True, offload_state_to_cpu=True)
        vp.add_new_points_or_box(st, frame_idx=0, obj_id=0, points=pt[None], labels=np.array([1], np.int32), box=box)
        out = np.zeros((T, H, W), bool)
        for fi, _, logits in vp.propagate_in_video(st):
            out[fi] = (logits[0, 0] > 0).cpu().numpy()
    return out


def run_trk(ip, X, B, box, pt):
    H, W = B.shape[:2]
    with torch.inference_mode(), AC():
        ip.set_image(B); FB = ip._features['image_embed'][0].float(); m = []
        for x in X:
            ip.set_image(x); m.append(1 - torch.nn.functional.cosine_similarity(ip._features['image_embed'][0].float(), FB, dim=0))
        Mp = torch.nn.functional.interpolate(torch.stack(m)[:, None], size=(H, W), mode='bilinear', align_corners=False)[:, 0]
        w0, h0 = box[2] - box[0], box[3] - box[1]
        kc = kernel_track(Mp.float(), ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), w0, h0)
        out = np.zeros((len(X), H, W), bool)
        for t, x in enumerate(X):
            b, p = (box, pt) if t == 0 else (np.array([kc[t, 0] - w0 / 2, kc[t, 1] - h0 / 2, kc[t, 0] + w0 / 2, kc[t, 1] + h0 / 2],
                                                      np.float32), kc[t].astype(np.float32))
            ip.set_image(x)
            ms, _, _ = ip.predict(point_coords=p[None], point_labels=np.array([1]), box=b, multimask_output=False)
            out[t] = ms[0] > 0
    return out, kc


def score(P, A, ks, aid, H, W):
    J, pb, gb = [], [], []
    for t, k in enumerate(ks[1:], 1):
        g, V = target(A, k, aid, H, W)
        J.append((float(not P[t].any())) if not V.any() else (P[t] & V).sum() / (P[t] | V).sum())
        if g is not None:
            pb.append(mask_box(P[t])); gb.append(g)
    return float(np.mean(J)), ope(pb, gb)['auc']


def contour(img, m, col):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(img, cs, -1, col, 2)


def run():
    from benchmark.nfo_vos.adapter.fusion_adapter import image_predictor
    from benchmark.nfo_vos.baselines.run_sam2_video import build_predictor
    ip, vp = image_predictor(), build_predictor('b0'); V = pd.read_csv('benchmark/nfo_vos/overlay/panaf40.csv')
    rows, tiles = [], []
    for r in V.itertuples():
        A = ann(r.video); free = sorted(k for k, d in A.items() if not d)
        pick = [free[i] - 1 for i in np.linspace(0, len(free) - 1, min(NB, len(free))).astype(int)]
        n = 10 if SMOKE else r.n; ks = list(range(r.f0, r.f0 + n))
        d = tempfile.mkdtemp(prefix='panaf_')
        try:
            for i, x in enumerate(read(r.video, [k - 1 for k in ks])):       # same JPEGs for both arms
                cv2.imwrite(f'{d}/{i}.jpg', cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            T = len(os.listdir(d)); ks = ks[:T]
            X = [cv2.cvtColor(cv2.imread(f'{d}/{i}.jpg'), cv2.COLOR_BGR2RGB) for i in range(T)]
            B = np.median(np.stack(read(r.video, pick)), 0).astype(np.uint8); H, W = B.shape[:2]
            box, pt = prompt(target(A, ks[0], r.ape_id, H, W)[1])
            t1 = time.perf_counter(); Pb = run_b0(vp, d, box, pt, T, H, W); tb = (time.perf_counter() - t1) / T
            t1 = time.perf_counter(); Pt, kc = run_trk(ip, X, B, box, pt); tt = (time.perf_counter() - t1) / T
        finally:
            shutil.rmtree(d)
        for arm, P, dt in (('b0', Pb, tb), ('trk', Pt, tt)):
            J, auc = score(P, A, ks, r.ape_id, H, W)
            rows.append(dict(video=r.video, arm=arm, J=J, box_auc=auc, n=T, sec_per_frame=dt))
            print(r.video, arm, f'J {J:.3f} box AUC {auc:.3f} {dt * 1e3:.0f} ms/frame', flush=True)
            if not SMOKE:
                os.makedirs(f'{OUT}/panaf_arms/{arm}', exist_ok=True)
                np.savez_compressed(f'{OUT}/panaf_arms/{arm}/{r.video}.npz', m=np.packbits(P, axis=-1), shape=P.shape, frames=ks)
        if not SMOKE:
            np.save(f'{OUT}/panaf_arms/trk/{r.video}_track.npy', kc)
        tm = T * 3 // 4; img = X[tm].copy()
        img = contour(contour(contour(img, target(A, ks[tm], r.ape_id, H, W)[1], (0, 255, 0)), Pb[tm], (255, 0, 0)), Pt[tm], (0, 128, 255))
        tiles.append(cv2.putText(cv2.resize(img, (240, int(240 * H / W))), r.video, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1))
        if SMOKE:
            break
    if SMOKE:
        return
    pd.DataFrame(rows).to_csv(f'{OUT}/panaf_arms.csv', index=False)
    th = max(t.shape[0] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
    os.makedirs(IMG, exist_ok=True)
    cv2.imwrite(f'{IMG}/panaf_arms.jpg', cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]),
                                                        cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f'-> {OUT}/panaf_arms.csv, {IMG}/panaf_arms.jpg (green GT, red b0, blue trk)')
    report()


def report():
    D = pd.read_csv(f'{OUT}/panaf_arms.csv').pivot(index='video', columns='arm', values=['J', 'box_auc'])
    rng = np.random.default_rng(0)
    for m in ('box_auc', 'J'):
        d = (D[m]['trk'] - D[m]['b0']).to_numpy(); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"{m}: b0 {D[m]['b0'].mean():.3f}  trk {D[m]['trk'].mean():.3f}  trk − b0 {d.mean():+.3f} "
              f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]  trk better in {(d > 0).sum()}/{len(d)}")


if __name__ == '__main__':
    {'run': run, 'report': report}[sys.argv[1]]()
