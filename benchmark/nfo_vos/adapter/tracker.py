"""Kernel-f16 person tracker, used by training (fusion_data.build), the NFO hand-frame inputs (fusion_nfo.items) and
inference (inference.fast_masks).

A fixed-size person kernel (w0 × h0 of the t0 box) is searched in a window around a Theil–Sen constant-velocity
prediction (x and y, last ≤ 8 estimates); score = mean of the foreground map inside the kernel (integral image), i.e. a
matched filter for a box-shaped person (mean-shift-style fixed-kernel tracking, Comaniciu et al., CVPR 2000). Map:
1 − cos(F_t, F_B) of SAM2.1 b+ stride-16 features of frame t and the empty scene B. Chosen over the MOG2 blob tracker
on 2026-10-16 (61 NFO windows; comparison script at tag archive/pre-cleanup-2026-10-21, layers/track_check.py).
"""
import os

import numpy as np
import torch

from benchmark.nfo_vos import trials as TR
from gen_data.nfo_pseudo_masks.gen_nfo_pseudo_masks import gt_to_native

BATCH = int(os.environ.get('TC_BATCH', 1))


def gt_box(seq, k):
    bb = TR.bbs(seq).get(k)
    if not bb or bb[0].x < 0:
        return None
    return np.array(gt_to_native(bb[0], 800, 600), float)


def _theil_sen_next(P):
    """Theil–Sen prediction of the next point from P [n, 2] at times 0..n−1 (= scipy.stats.theilslopes per coordinate:
    slope = median pairwise slope, intercept = median(y) − slope · median(t)), evaluated at t = n."""
    n = len(P); x = np.arange(n, dtype=float)
    i, j = np.triu_indices(n, 1)
    s = np.median((P[j] - P[i]) / (x[j] - x[i])[:, None], 0)
    return s * n + (np.median(P, 0) - s * np.median(x))            # same rounding order as scipy (int() of the result)


def kernel_track(maps, c0, w0, h0, alpha=0.0):
    """maps: [T, H, W] numpy array or torch tensor (searched on its device; the GPU path is 0.5 vs 4.6 ms/frame, identical
    tracks, findings §10.x 25); c0 = t0 centre. Returns [T, 2] centres (numpy). Per frame: integral image (float64), all
    candidate kernel positions on a stride-2 grid around the prediction scored at once, first maximum in row-major order.
    alpha > 0 (2026-12-04, overlay distractors, findings 34-35): motion prior as SAMURAI's mask selection
    (samurai sam2/modeling/sam2_base.py:484, weighted = kf_score_weight · IoU_kf + (1 − kf_score_weight) · score; b+ config
    kf_score_weight 0.25): score = (1 − alpha) · s / max s + alpha · IoU(candidate box, box at the Theil–Sen prediction).
    The prior starts once the Theil–Sen prediction exists (>= 3 centres); before that the predicted box is the last one and
    the prior would pin the kernel in place. alpha = 0 is the unchanged tracker."""
    maps = torch.as_tensor(maps)
    T, H, W = maps.shape
    I = torch.zeros(T, H + 1, W + 1, device=maps.device, dtype=torch.float64)
    I[:, 1:, 1:] = maps.double().cumsum(1).cumsum(2)                    # = cv2.integral per frame
    out = [np.array(c0, float)]
    hw, hh = int(round(w0 / 2)), int(round(h0 / 2))
    for t in range(1, T):
        P = np.array(out[-8:])
        pred, v = (_theil_sen_next(P), None) if len(P) >= 3 else (P[-1], np.zeros(2))
        v = np.abs(pred - P[-1]) if v is None else v
        rx, ry = int(max(0.5 * w0, 3 * v[0] + 20)), int(max(0.25 * h0, 3 * v[1] + 10))
        cy = torch.arange(int(pred[1]) - ry, int(pred[1]) + ry + 1, 2, device=maps.device)
        xs = torch.arange(int(pred[0]) - rx, int(pred[0]) + rx + 1, 2, device=maps.device)
        y0, y1 = (cy - hh).clamp(0, H)[:, None], (cy + hh).clamp(0, H)[:, None]
        x0, x1 = (xs - hw).clamp(0, W), (xs + hw).clamp(0, W)
        It = I[t]
        s = (It[y1, x1] - It[y0, x1] - It[y1, x0] + It[y0, x0]) / ((x1 - x0) * (y1 - y0)).clamp(min=1)
        s[(y1 <= y0)[:, 0]] = -float('inf')                               # kernel rows fully outside the frame
        if alpha and len(P) >= 3:                                          # prior only once a velocity exists
            ix = (w0 - (xs - pred[0]).abs()).clamp(min=0)[None, :]; iy = (h0 - (cy - pred[1]).abs()).clamp(min=0)[:, None]
            inter = ix * iy; iou = inter / (2 * w0 * h0 - inter)
            s = (1 - alpha) * s / s.max().clamp(min=1e-12) + alpha * iou
        k = int(torch.argmax(s))
        out.append(np.array([float(xs[k % len(xs)]), float(cy[k // len(xs)])]))
    return np.array(out)


def feat_maps(pred, frames, bg):
    """[T, H, W] foreground maps 1 − cos(F_t, F_B) on SAM2.1 b+ image_embed (stride 16), bilinear to native."""
    up = lambda c: torch.nn.functional.interpolate(c[None, None], size=frames.shape[1:3], mode='bilinear', align_corners=False)[0, 0]
    rgb = lambda x: np.clip(x, 0, 255).astype(np.uint8) if x.ndim == 3 else np.stack([np.clip(x, 0, 255).astype(np.uint8)] * 3, -1)   # RGB or gray
    with torch.inference_mode():
        pred.set_image(rgb(bg))
        B16 = pred._features['image_embed'][0].float()
        m16 = []
        for i in range(0, len(frames), BATCH):                 # BATCH 1: shares the GPU with a training run
            pred.set_image_batch([rgb(x) for x in frames[i:i + BATCH]])
            for a in pred._features['image_embed'].float():
                m16.append(up(1 - torch.nn.functional.cosine_similarity(a, B16, dim=0)).cpu().numpy())
    return np.stack(m16)


def kernel16_track(t, pred):
    """Kernel-f16 track of one NFO window from its t0 GT box: ([T, 2] native centres, (w, h) of the t0 box)."""
    seq, fr = t['seq'], t['frames']
    g = gt_box(seq, fr[0])
    w0_, w1_ = t['warmup']
    bg = np.median(np.stack([TR.native(i, seq) for i in range(w0_, w1_ + 1)]), 0).astype(np.float32)
    m16 = feat_maps(pred, np.stack([TR.native(k, seq).astype(np.float32) for k in fr]), bg)
    c = kernel_track(m16, ((g[0] + g[2]) / 2, (g[1] + g[3]) / 2), g[2] - g[0], g[3] - g[1])
    return c, (g[2] - g[0], g[3] - g[1])
