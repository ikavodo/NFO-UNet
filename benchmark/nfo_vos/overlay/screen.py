"""Cheap test on overlaid seq1 crossings (design docs/archive/superpowers/specs/2026-12-04-nfo-overlay-design.md).
(a) The current kernel-f16 tracker (t0 GT box of A, empty scene E_A) on the composite X: identity switch = the tracker
    centre is nearer B's centre than A's and > 0.5 A-box widths from A's centre for >= SWITCH consecutive frames.
    Control: the same tracker on A alone (centre error).
(b) Velocity by stack consistency, GT boxes as the candidate masks m. With aligned samples X_{t−k}(x − v k), k = 1..6,
    weights u = w_k G_{t−k}(x − v k), w_k ∝ exp(−k / 3.5), G = the change gate against E_A:
        V(m, v) = Σ u (X − C_v)² / Σ u,  C_v(x) = Σ_k u X / Σ_k u        (G-weighted variance of the aligned stack)
    v̂(m) = argmin over v ∈ {−20..20} px/frame (x only), among v whose mass Σ u >= 0.25 of the best v's mass (otherwise a
    v that shifts every sample onto ungated background wins by default). Samples shifted out of the image are excluded.
    Discrimination: |v̂_A − v_A| < |v̂_A − v_B| with v from the GT boxes (median of the last 6 centre steps).
    Validity (2026-12-04, measured): on single crossings (no B) v̂ is 0 on most frames, median |v̂ − v_A| 4.5 px/frame,
    within 2 px on 9% of frames: static gated pixels (the adaptive gate fires on ~10% of the image) align perfectly at
    v = 0, the articulated, fragmented person does not. Weighting by a frame-difference gate made it worse (24 px).
    So (b) is off by default (OVERLAY_VEL=1 to run it); its first-run 'chance' discrimination is an instrument artefact.
    python -m benchmark.nfo_vos.overlay.screen      -> results/benchmark/overlay/screen.csv, images/benchmark/overlay/switch_*.jpg
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd

from benchmark.nfo_vos.overlay.compose import IMG, cases, composite, empty_scene, frames, gate, _draw   # noqa: F401 (gate: vel_hat)

K, TAU, VMAX, SWITCH, MASS_MIN, T_STEP = 6, 3.5, 20, 5, 0.25, 3
OUT = 'results/benchmark/overlay'
VEL = os.environ.get('OVERLAY_VEL') == '1'


def switched(c, box_a, box_b, n=SWITCH):
    """c [T,2] tracker centres. True if, for >= n consecutive frames on which A's and B's boxes are separated (centre
    distance > the mean of the two box widths, so 'nearer B' is unambiguous), c is nearer B's centre than A's. (First
    version counted overlap frames too: 81% 'switches' at 0.16 box-height median error, i.e. offsets, not switches.)"""
    ca, cb = (box_a[:, :2] + box_a[:, 2:]) / 2, (box_b[:, :2] + box_b[:, 2:]) / 2
    da, db = np.linalg.norm(c - ca, axis=1), np.linalg.norm(c - cb, axis=1)
    sep = np.linalg.norm(ca - cb, axis=1) > ((box_a[:, 2] - box_a[:, 0]) + (box_b[:, 2] - box_b[:, 0])) / 2
    bad = np.nan_to_num(sep & (db < da), nan=0).astype(bool)
    run = 0
    for b in bad:
        run = run + 1 if b else 0
        if run >= n:
            return True
    return False


def vel_hat(X, G, box, t, vmax=VMAX, k=K, tau=TAU):
    """argmin_v V(box, v) at frame t (see module docstring); None if t < k."""
    if t < k:
        return None
    H, W = X.shape[1:]
    x0, y0, x1, y1 = (int(round(v)) for v in box); x0, x1, y0, y1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
    w = np.exp(-np.arange(1, k + 1) / tau); w /= w.sum()
    best, out = [], []
    for v in range(-vmax, vmax + 1):
        S, U = [], []
        for j in range(1, k + 1):
            xs = np.arange(x0, x1) - v * j; ok = (xs >= 0) & (xs < W)
            s = np.zeros((y1 - y0, x1 - x0), np.float32); u = np.zeros_like(s)
            s[:, ok] = X[t - j, y0:y1][:, xs[ok]]; u[:, ok] = w[j - 1] * G[t - j, y0:y1][:, xs[ok]]
            S.append(s); U.append(u)
        S, U = np.stack(S), np.stack(U); m = U.sum()
        C = (U * S).sum(0) / np.maximum(U.sum(0), 1e-9)
        out.append((v, (U * (S - C) ** 2).sum() / max(m, 1e-9), m))
    mmax = max(o[2] for o in out)
    return min((o for o in out if o[2] >= MASS_MIN * mmax), key=lambda o: o[1])[0]


def _vel(box, t, n=6):
    cx = (box[:, 0] + box[:, 2]) / 2; d = np.diff(cx[max(0, t - n):t + 1])
    return float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan


def maps16(pred, frames, bg):
    """tracker.feat_maps before its bilinear upsampling: [T, h, w] 1 − cos(F_t, F_B), float16 (cache)."""
    import torch
    from benchmark.nfo_vos.adapter.tracker import BATCH
    rgb = lambda x: np.stack([np.clip(x, 0, 255).astype(np.uint8)] * 3, -1)
    with torch.inference_mode():
        pred.set_image(rgb(bg)); B16 = pred._features['image_embed'][0].float(); m = []
        for i in range(0, len(frames), BATCH):
            pred.set_image_batch([rgb(x) for x in frames[i:i + BATCH]])
            m += [(1 - torch.nn.functional.cosine_similarity(a, B16, dim=0)).cpu().numpy() for a in pred._features['image_embed'].float()]
    return np.stack(m).astype(np.float16)


def up(m, size=(600, 800)):
    import torch
    return torch.nn.functional.interpolate(torch.as_tensor(m.astype(np.float32))[:, None], size=size, mode='bilinear',
                                           align_corners=False)[:, 0]


def cached_maps(name, X, bg, pred):
    p = f'{OUT}/maps/{name}.npz'
    if not os.path.exists(p):
        os.makedirs(f'{OUT}/maps', exist_ok=True); np.savez_compressed(p, m=maps16(pred, X, bg))
    return up(np.load(p)['m'])


def track(maps, box0, alpha):
    from benchmark.nfo_vos.adapter.tracker import kernel_track
    g = box0
    return kernel_track(maps, ((g[0] + g[2]) / 2, (g[1] + g[3]) / 2), g[2] - g[0], g[3] - g[1], alpha=alpha)


def post_meeting(trk, ba, bb):
    """After A's middle frame, on frames where the boxes are apart: fraction with the tracker nearer B; median centre error
    before / after the middle frame (A-box heights)."""
    ca, cb = (ba[:, :2] + ba[:, 2:]) / 2, (bb[:, :2] + bb[:, 2:]) / 2; T = len(trk); post = np.arange(T) > T // 2
    sep = np.linalg.norm(ca - cb, axis=1) > ((ba[:, 2] - ba[:, 0]) + (bb[:, 2] - bb[:, 0])) / 2
    e = np.linalg.norm(trk - ca, axis=1) / np.nanmedian(ba[:, 3] - ba[:, 1])
    onb = (np.linalg.norm(trk - cb, axis=1) < np.linalg.norm(trk - ca, axis=1))[post & sep]
    return dict(onB=onb.mean() if len(onb) else np.nan, err_pre=np.nanmedian(e[~post]), err_post=np.nanmedian(e[post]))


def run_case(c, pred, alphas):
    o = composite(c); name = f"{c['kind']}_{c['a']['id']}_{c['b']['id']}"
    M = cached_maps(name, o['X'], empty_scene(c['a']), pred); rows = []
    for al in alphas:
        trk = track(M, o['box_a'][0], al)
        rows.append(dict(id=c['a']['id'], b=c['b']['id'], kind=c['kind'], alpha=al, switched=switched(trk, o['box_a'], o['box_b']),
                         **post_meeting(trk, o['box_a'], o['box_b'])))
        np.savez(f'{OUT}/tracks/{name}_a{al}.npz', trk=trk, box_a=o['box_a'], box_b=o['box_b'])
    return rows, o, trk


def control(a, pred, alphas):
    """The tracker on A alone: median centre error in A-box heights, per alpha."""
    from benchmark.nfo_vos.overlay.compose import boxes
    ba = boxes(a); M = cached_maps(f"alone_{a['id']}", frames(a['id']), empty_scene(a), pred)
    h = np.nanmedian(ba[:, 3] - ba[:, 1])
    return {al: float(np.nanmedian(np.linalg.norm(track(M, ba[0], al) - (ba[:, :2] + ba[:, 2:]) / 2, axis=1)) / h) for al in alphas}


def switch_montage(c, o, trk, out, n=8):
    ts = np.linspace(0, len(o['X']) - 1, n).astype(int); tiles = []
    for t in ts:
        im = _draw(o['X'][t], o, t, True); cv2.circle(im, tuple(int(v) for v in trk[t]), 9, (255, 0, 255), -1); tiles.append(im)
    img = cv2.resize(np.hstack(tiles), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    cv2.putText(img, f"{c['kind']} A {c['a']['id']} B {c['b']['id']}: A green, B red, tracker magenta", (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(alphas=(0.0, 0.25, 0.5)):
    from benchmark.nfo_vos.adapter.fusion_adapter import image_predictor
    pred = image_predictor(); os.makedirs(f'{OUT}/tracks', exist_ok=True); os.makedirs(IMG, exist_ok=True)
    C = cases(); rows = []
    ctrl = {a['id']: control(a, pred, alphas) for a in {c['a']['id']: c['a'] for c in C}.values()}
    print('control (A alone), median centre error / box height:', ctrl, flush=True)
    for i, c in enumerate(C):
        r, o, trk = run_case(c, pred, alphas); rows += r
        if r[-1]['switched']:
            switch_montage(c, o, trk, f"{IMG}/switch_a{alphas[-1]}_{c['kind']}_{c['a']['id']}_{c['b']['id']}.jpg")
        print(i, r, flush=True)
    D = pd.DataFrame(rows); D['err_ctrl'] = [ctrl[i][a] for i, a in zip(D.id, D.alpha)]
    D.to_csv(f'{OUT}/screen_alpha.csv', index=False)
    E = D[D.id != 'seq1_s1_t317']                       # tracker lost there even alone (findings 34)
    print(E.groupby(['alpha', 'kind']).agg(n=('id', 'size'), on_B=('onB', lambda x: (x > 0.5).mean()), err_pre=('err_pre', 'median'),
                                           err_post=('err_post', 'median'), err_ctrl=('err_ctrl', 'median')).round(3))


def main_blob():
    """Multi-target Kalman + Hungarian tracker (overlay/blob_track.py) on the cached change maps of main(); CPU only."""
    from benchmark.nfo_vos.overlay.blob_track import blob_track
    from benchmark.nfo_vos.overlay.compose import boxes
    C = cases(); rows, ctrl = [], {}
    for a in {c['a']['id']: c['a'] for c in C}.values():
        ba = boxes(a); m = up(np.load(f"{OUT}/maps/alone_{a['id']}.npz")['m']).numpy()
        ctrl[a['id']] = float(np.nanmedian(np.linalg.norm(blob_track(m, ba[0]) - (ba[:, :2] + ba[:, 2:]) / 2, axis=1))
                              / np.nanmedian(ba[:, 3] - ba[:, 1]))
    print('control (A alone):', {k: round(v, 3) for k, v in ctrl.items()}, flush=True)
    for i, c in enumerate(C):
        o = composite(c); name = f"{c['kind']}_{c['a']['id']}_{c['b']['id']}"
        trk = blob_track(up(np.load(f'{OUT}/maps/{name}.npz')['m']).numpy(), o['box_a'][0])
        np.savez(f'{OUT}/tracks/{name}_blob.npz', trk=trk, box_a=o['box_a'], box_b=o['box_b'])
        rows.append(dict(id=c['a']['id'], b=c['b']['id'], kind=c['kind'], switched=switched(trk, o['box_a'], o['box_b']),
                         **post_meeting(trk, o['box_a'], o['box_b'])))
        if rows[-1]['onB'] > 0.5:
            switch_montage(c, o, trk, f"{IMG}/switch_blob_{name}.jpg")
        print(i, rows[-1], flush=True)
    D = pd.DataFrame(rows); D['err_ctrl'] = D.id.map(ctrl); D.to_csv(f'{OUT}/screen_blob.csv', index=False)
    E = D[D.id != 'seq1_s1_t317']
    print(E.groupby('kind').agg(n=('id', 'size'), on_B=('onB', lambda x: (x > 0.5).mean()), err_pre=('err_pre', 'median'),
                                err_post=('err_post', 'median'), err_ctrl=('err_ctrl', 'median')).round(3))


if __name__ == '__main__':
    main_blob() if sys.argv[1:] == ['blob'] else main()
