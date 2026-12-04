"""Cheap test on overlaid seq1 crossings (design docs/superpowers/specs/2026-12-04-nfo-overlay-design.md).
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

from benchmark.nfo_vos.overlay.compose import IMG, cases, composite, empty_scene, frames, gate, _draw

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


def run_case(c, pred):
    from benchmark.nfo_vos.adapter.tracker import feat_maps, kernel_track
    o = composite(c); X, ba, bb = o['X'], o['box_a'], o['box_b']
    Ea = empty_scene(c['a']); g0 = ba[0]
    c0, w0, h0 = ((g0[0] + g0[2]) / 2, (g0[1] + g0[3]) / 2), g0[2] - g0[0], g0[3] - g0[1]
    trk = kernel_track(feat_maps(pred, X, Ea), c0, w0, h0)
    ca = (ba[:, :2] + ba[:, 2:]) / 2; hA = np.nanmedian(ba[:, 3] - ba[:, 1])
    err = np.nanmedian(np.linalg.norm(trk - ca, axis=1)) / hA
    os.makedirs(f'{OUT}/tracks', exist_ok=True)
    np.savez(f"{OUT}/tracks/{c['kind']}_{c['a']['id']}_{c['b']['id']}.npz", trk=trk, box_a=ba, box_b=bb)
    disc, disc_ov = [], []
    G = np.stack([gate(x, Ea) for x in X]) if VEL else None
    for t in (range(K, len(X), T_STEP) if VEL else ()):
        if np.isnan(ba[t, 0]) or np.isnan(bb[t, 0]):
            continue
        va, vb = _vel(ba, t), _vel(bb, t) if c['r'] else 0.0
        if not (np.isfinite(va) and np.isfinite(vb)) or abs(va - vb) < 1:
            continue
        vh = vel_hat(X, G, ba[t], t)
        ok = abs(vh - va) < abs(vh - vb); disc.append(ok)
        if min(ba[t, 2], bb[t, 2]) > max(ba[t, 0], bb[t, 0]):      # boxes overlap in x
            disc_ov.append(ok)
    return dict(trk=trk, row=dict(id=c['a']['id'], b=c['b']['id'], kind=c['kind'], gait_a=c['a']['gait'],
                                  gait_b=c['b']['gait'], switched=switched(trk, ba, bb), err=err,
                                  disc=np.mean(disc) if disc else np.nan, n_disc=len(disc),
                                  disc_ov=np.mean(disc_ov) if disc_ov else np.nan, n_ov=len(disc_ov)), o=o)


def control(a, pred):
    """The tracker on A alone: median centre error in A-box heights."""
    from benchmark.nfo_vos.adapter.tracker import feat_maps, kernel_track
    from benchmark.nfo_vos.overlay.compose import boxes
    X, ba, Ea = frames(a['id']), boxes(a), empty_scene(a); g0 = ba[0]
    trk = kernel_track(feat_maps(pred, X, Ea), ((g0[0] + g0[2]) / 2, (g0[1] + g0[3]) / 2), g0[2] - g0[0], g0[3] - g0[1])
    return np.nanmedian(np.linalg.norm(trk - (ba[:, :2] + ba[:, 2:]) / 2, axis=1)) / np.nanmedian(ba[:, 3] - ba[:, 1])


def switch_montage(c, r, out, n=8):
    o, trk = r['o'], r['trk']; ts = np.linspace(0, len(o['X']) - 1, n).astype(int)
    tiles = []
    for t in ts:
        im = _draw(o['X'][t], o, t, True); cv2.circle(im, tuple(int(v) for v in trk[t]), 9, (255, 0, 255), -1); tiles.append(im)
    img = cv2.resize(np.hstack(tiles), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    cv2.putText(img, f"{c['kind']} A {c['a']['id']} B {c['b']['id']}: A green, B red, tracker magenta", (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    from benchmark.nfo_vos.adapter.fusion_adapter import image_predictor
    pred = image_predictor(); os.makedirs(OUT, exist_ok=True); os.makedirs(IMG, exist_ok=True)
    C = cases(); rows = []
    ctrl = {a['id']: control(a, pred) for a in {c['a']['id']: c['a'] for c in C}.values()}
    print('control (tracker on A alone), median centre error / box height:', {k: round(v, 2) for k, v in ctrl.items()}, flush=True)
    for i, c in enumerate(C):
        r = run_case(c, pred); rows.append(r['row'])
        if r['row']['switched']:
            switch_montage(c, r, f"{IMG}/switch_{c['kind']}_{c['a']['id']}_{c['b']['id']}.jpg")
        print(i, r['row'], flush=True)
    D = pd.DataFrame(rows); D['err_ctrl'] = D.id.map(ctrl); D.to_csv(f'{OUT}/screen.csv', index=False)
    print(D.groupby(['kind', D.gait_a + '/' + D.gait_b]).agg(n=('id', 'size'), switch=('switched', 'mean'), err=('err', 'median'),
                                err_ctrl=('err_ctrl', 'median'), disc=('disc', 'mean'), disc_ov=('disc_ov', 'mean')).round(3))


if __name__ == '__main__':
    main()
