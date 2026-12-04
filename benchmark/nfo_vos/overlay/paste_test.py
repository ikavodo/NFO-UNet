"""Which GT-free paste weight Π best recovers the visible person of the distractor B? (2026-12-04; seq1 only)
Candidates (all inside B's GT box dilated 10%): soft = the change gate G (σ(z − max(3, q90 z)) vs the crossing's empty
scene); median5 / gauss / close5 = G after a 5×5 median, a Gaussian (σ 2) or a 5×5 grey closing.
References: the seq1 hand labels (20 frames) and the SAM2 pseudo-masks (every 5th frame of the 8 crossings).
Per frame, relative to the reference area R: coverage = |R ∩ Π>0.9| / |R|, ghost = |R ∩ 0.1<Π<0.9| / |R|,
leak = |Π>0.5 outside R dilated 5 px| / |R|.
    python -m benchmark.nfo_vos.overlay.paste_test   -> table, images/benchmark/overlay/paste_test.jpg
"""
import cv2
import numpy as np
import pandas as pd

from benchmark.nfo_vos import trials as TR
from benchmark.nfo_vos.adapter.tracker import gt_box
from benchmark.nfo_vos.overlay.compose import IMG, _trials, box_mask, empty_scene, gate

K5 = np.ones((5, 5), np.uint8)
CAND = dict(soft=lambda G: G, median5=lambda G: cv2.medianBlur((G * 255).astype(np.uint8), 5) / 255.,
            gauss=lambda G: cv2.GaussianBlur(G, (0, 0), 2), close5=lambda G: cv2.morphologyEx(G, cv2.MORPH_CLOSE, K5))


def score(P, R):
    a = max(R.sum(), 1); out = ~cv2.dilate(R.astype(np.uint8), K5).astype(bool)
    return dict(coverage=(R & (P > 0.9)).sum() / a, ghost=(R & (P > 0.1) & (P < 0.9)).sum() / a,
                leak=(out & (P > 0.5)).sum() / a)


def frames_with_refs():
    T = _trials('seq1'); hand = set(TR.hand_frames('seq1'))
    for t in T:
        for k in t['frames']:
            if k in hand:
                yield t, k, 'hand', TR.hand_label('seq1', k)[0]
            if (k - t['frames'][0]) % 5 == 0 and (M := TR.gt_mask_native(k, 'seq1')) is not None and M.any():
                yield t, k, 'pseudo', M


def main():
    rows, E, shown = [], {}, None
    for t, k, ref, R in frames_with_refs():
        b = gt_box('seq1', k)
        if b is None:
            continue
        E.setdefault(t['id'], empty_scene(t)); X = TR.native(k, 'seq1').astype(np.float32)
        G = gate(X, E[t['id']]).astype(np.float32); box = box_mask(b, X.shape)
        Ps = {n: f(G) * box for n, f in CAND.items()}
        rows += [dict(ref=ref, cand=n, **score(P, R)) for n, P in Ps.items()]
        if ref == 'hand' and shown is None:
            shown = (X, R, Ps, b)
    D = pd.DataFrame(rows)
    print(D.groupby(['ref', 'cand']).agg(n=('coverage', 'size'), coverage=('coverage', 'mean'), ghost=('ghost', 'mean'),
                                         leak=('leak', 'mean')).round(3))
    X, R, Ps, b = shown; x0, y0, x1, y1 = (int(v) for v in b); x0, y0 = max(0, x0 - 30), max(0, y0 - 30)
    crop = lambda im: cv2.resize(np.ascontiguousarray(im[y0:y1 + 30, x0:x1 + 30]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    tiles = [crop(X.astype(np.uint8)), crop((R * 255).astype(np.uint8))] + [crop((P * 255).astype(np.uint8)) for P in Ps.values()]
    names = ['frame', 'hand label'] + list(Ps)
    tiles = [cv2.putText(cv2.cvtColor(t, cv2.COLOR_GRAY2BGR), n, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
             for t, n in zip(tiles, names)]
    cv2.imwrite(f'{IMG}/paste_test.jpg', np.hstack(tiles)); print(f'-> {IMG}/paste_test.jpg')


if __name__ == '__main__':
    main()
