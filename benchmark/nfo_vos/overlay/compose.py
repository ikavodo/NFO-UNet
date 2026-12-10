"""Overlaid NFO crossings (design docs/archive/superpowers/specs/2026-12-04-nfo-overlay-design.md): a distractor crossing B of the
same sequence, played at rate r, composited onto a target crossing A.

    X_t = A_t + Π_t · (b_{s(t)} − E_B + E_A − A_t),   s(t) = s0 + round(r·t)        (B in front of A)

Π_t: paste='median5' (default, GT-free; overlay/paste_test.py, findings 34): 5×5 median of G_B, inside B's box dilated 10%.
paste='silhouette' (needs segmentation GT):
M_B ∪ (G_B > 0.5 ∩ box), M_B = B's SAM2 pseudo-mask (trials.gt_mask_native, all crossings of seq1-4), 3×3 Gaussian
feather: B's body occludes A solidly. paste='soft': G_B · 1[B's GT box dilated 10%] (partial alpha → ghosting where B's
clothing resembles the background). G_B = σ(z − max(3, q90 z)), z = robust z-score of |b_s − E_B| (the gate of
adapter/integral_image.py). E_A, E_B = warm-up medians (as tracker.kernel16_track). E_A − E_B moves B's change onto A's
lighting. Only B's changed pixels are pasted, so B's fragments arrive already behind the real foliage.
Kinds: opposite (B in the other direction, r = 1), same (same direction, the crossings' own paces, r = 1), standing (r = 0:
one frame of B held). s0 puts B's box centre at A's centre at A's middle frame.
    python -m benchmark.nfo_vos.overlay.compose      -> images/benchmark/overlay/compose_<kind>.jpg
"""
import json
from functools import lru_cache

import cv2
import numpy as np

from benchmark.nfo_vos import trials as TR
from benchmark.nfo_vos.adapter.tracker import gt_box
from utils.stats_utils import robust_z

TRIALS = 'results/benchmark/fullpass/trials.json'
DILATE = 0.10
IMG = 'images/benchmark/overlay'


@lru_cache(maxsize=None)
def _trials(seq):
    return tuple(t for t in json.load(open(TRIALS)) if t['admissible'] and t['seq'] == seq)


@lru_cache(maxsize=8)
def frames(tid):
    t = next(t for s in ('seq1', 'seq2', 'seq3', 'seq4') for t in _trials(s) if t['id'] == tid)
    return np.stack([TR.native(k, t['seq']).astype(np.float32) for k in t['frames']])


def empty_scene(trial):
    w0, w1 = trial['warmup']
    return np.median(np.stack([TR.native(i, trial['seq']) for i in range(w0, w1 + 1)]), 0).astype(np.float32)


def boxes(trial):
    """[T, 4] native xyxy GT boxes, NaN where the person has no box."""
    return np.array([b if (b := gt_box(trial['seq'], k)) is not None else [np.nan] * 4 for k in trial['frames']])


def _cx(B):
    return (B[:, 0] + B[:, 2]) / 2


def _meet(a, b):
    """(m, j): A's middle frame m (nearest with a box) and B's frame j whose box centre-x is nearest A's at m."""
    ca, cb = _cx(boxes(a)), _cx(boxes(b))
    ok = np.flatnonzero(~np.isnan(ca)); m = int(ok[np.argmin(np.abs(ok - len(ca) // 2))])
    return m, int(np.nanargmin(np.abs(cb - ca[m])))


def cases(seq='seq1'):
    T = _trials(seq); out = []
    for a in T:
        for b in T:
            if a['id'] == b['id']:
                continue
            m, j = _meet(a, b)
            out.append(dict(a=a, b=b, kind='same' if a['dir'] == b['dir'] else 'opposite', r=1, s0=j - m))
        b = next(b for b in T if b['dir'] != a['dir'])
        out.append(dict(a=a, b=b, kind='standing', r=0, s0=_meet(a, b)[1]))
    return out


def gate(img, bg):
    z = robust_z(img, bg)
    return 1 / (1 + np.exp(-(z - max(3.0, float(np.percentile(z, 90))))))


def box_mask(box, shape, margin=DILATE):
    x0, y0, x1, y1 = box; dx, dy = margin * (x1 - x0), margin * (y1 - y0)
    M = np.zeros(shape, np.float32)
    M[max(0, int(y0 - dy)):min(shape[0], int(np.ceil(y1 + dy))), max(0, int(x0 - dx)):min(shape[1], int(np.ceil(x1 + dx)))] = 1
    return M


def paste_weight(b, s, Bs, Eb, box, shape, paste='median5'):
    G, Mb = gate(Bs, Eb), box_mask(box, shape)
    if paste == 'soft':
        return G * Mb
    if paste == 'median5':          # GT-free default candidate (overlay/paste_test.py, findings 34)
        return cv2.medianBlur((G * 255).astype(np.uint8), 5) / 255. * Mb
    M = TR.gt_mask_native(b['frames'][s], b['seq'])
    H = np.maximum(M.astype(np.float32) if M is not None else 0, ((G > 0.5) * Mb).astype(np.float32))
    return cv2.GaussianBlur(H, (3, 3), 0)


def composite(case, A=None, Bf=None, paste='median5'):
    """A, Bf: optional preloaded frame stacks of a and b (tests). Returns X [T,H,W] float32, box_a, box_b [T,4] (NaN where B
    is absent), s [T] (−1 where absent)."""
    a, b = case['a'], case['b']
    A = frames(a['id']) if A is None else A
    Bf = frames(b['id']) if Bf is None else Bf
    Ea, Eb, ba, bb = empty_scene(a), empty_scene(b), boxes(a), boxes(b)
    X, box_b, S = A.copy(), np.full((len(A), 4), np.nan), np.full(len(A), -1)
    for t in range(len(A)):
        s = case['s0'] + int(round(case['r'] * t))
        if not 0 <= s < len(Bf) or np.isnan(bb[s, 0]):
            continue
        P = paste_weight(b, s, Bf[s], Eb, bb[s], A.shape[1:], paste)
        X[t] = np.clip(A[t] + P * (Bf[s] - Eb + Ea - A[t]), 0, 255)
        box_b[t], S[t] = bb[s], s
    return dict(X=X, box_a=ba, box_b=box_b, s=S)


def montage(case, out, n=6, half=200):   # 2·half = 400 = the half-size frame width, so the rows align
    """n frames around the meeting (A's middle frame). Top: full composites at 1/2 size (A box green, B box red). Below, at
    native resolution: crops of A alone and of the composite, ±half px around A's box centre at the meeting frame."""
    o = composite(case); A = frames(case['a']['id']); m = _meet(case['a'], case['b'])[0]
    ts = np.clip(np.linspace(m - 15, m + 15, n).astype(int), 0, len(A) - 1)
    full = np.hstack([_draw(o['X'][t], o, t, True) for t in ts])
    full = cv2.resize(full, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    ba = o['box_a'][m]; cx, cy = int((ba[0] + ba[2]) / 2), int((ba[1] + ba[3]) / 2)
    y0, x0 = int(np.clip(cy - half, 0, A.shape[1] - 2 * half)), int(np.clip(cx - half, 0, A.shape[2] - 2 * half))
    crop = lambda F: np.hstack([_draw(F[t], o, t, False)[y0:y0 + 2 * half, x0:x0 + 2 * half] for t in ts])
    img = np.vstack([full, crop(A), crop(o['X'])])
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, f"{case['kind']}: A {case['a']['id']} ({case['a']['gait']}) + B {case['b']['id']} ({case['b']['gait']}). "
                     f"Rows: composite (A green, B red); crop of A alone; crop of composite", (5, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _draw(f, o, t, draw):
    im = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for B, col in ((o['box_a'], (0, 200, 0)), (o['box_b'], (0, 0, 255))) if draw else ():
        if not np.isnan(B[t, 0]):
            cv2.rectangle(im, tuple(int(v) for v in B[t, :2]), tuple(int(v) for v in B[t, 2:]), col, 2)
    cv2.putText(im, f't={t}', (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return im


if __name__ == '__main__':
    import os
    os.makedirs(IMG, exist_ok=True)
    C = cases()
    print({k: sum(c['kind'] == k for c in C) for k in ('opposite', 'same', 'standing')})
    for kind in ('opposite', 'same', 'standing'):
        c = next(c for c in C if c['kind'] == kind and c['a']['gait'] == 'walk')
        montage(c, f'{IMG}/compose_{kind}.jpg'); print(f'-> {IMG}/compose_{kind}.jpg', flush=True)
