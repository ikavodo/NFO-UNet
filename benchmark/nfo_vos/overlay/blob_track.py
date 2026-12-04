"""Multi-target tracking on the feature change map (2026-12-04, overlay distractors, findings 37).
Detections = person-sized peaks of the kernel score map: the change map m = 1 − cos(F_t, F_B) (SAM2 stride-16 features vs
the empty scene, as tracker.feat_maps), box-filtered with the t0 box size (the kernel tracker's score), non-maximum
suppressed over one box, kept if their robust z-score > Z. Tracks = constant-velocity Kalman filters, assigned to
detections by Hungarian matching on distance to the prediction (gated at one box width). The target is the track started
from the t0 GT box; tracks whose predictions are within one box width of each other coast (merge rule); it is never dropped (it coasts on its prediction when unmatched); other tracks die after MAX_AGE misses.
Every other person-like change gets its own track, so a distractor cannot take the target's identity unless their
predictions coincide.
_Track: ported from nfo-streamer @d47609a tracking/core/blob_tracker.py (_Track: P 50, Q 2, R 9 px², unchanged),
originally master_thesis motion_via_blob_tracking.py.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from utils.stats_utils import robust_z

Z, K, MAX_AGE = 3.0, 5, 10


class _Track:
    P_VAR, Q_VAR, R_VAR = 50.0, 2.0, 9.0
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

    def __init__(self, x, y):
        self.state, self.P, self.misses = np.array([x, y, 0.0, 0.0]), np.eye(4) * self.P_VAR, 0

    def predict(self):
        self.state = self.F @ self.state; self.P = self.F @ self.P @ self.F.T + np.eye(4) * self.Q_VAR
        return self.state[:2]

    def update(self, x, y):
        S = self.H @ self.P @ self.H.T + np.eye(2) * self.R_VAR; Kg = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + Kg @ (np.array([x, y]) - self.H @ self.state); self.P = (np.eye(4) - Kg @ self.H) @ self.P
        self.misses = 0


def peaks(m, w0, h0, k=K, z=Z):
    """[H, W] change map -> up to k (x, y) centres of person-sized maxima of the box-filtered map with robust z > z."""
    s = cv2.boxFilter(np.asarray(m, np.float32), -1, (int(w0), int(h0)), borderType=cv2.BORDER_CONSTANT)
    zs = robust_z(s, 0.0)
    nms = (s == cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_RECT, (int(w0), int(h0))))) & (zs > z)
    ys, xs = np.nonzero(nms); o = np.argsort(-s[ys, xs])[:k]
    return np.stack([xs[o], ys[o]], 1).astype(float) if len(o) else np.zeros((0, 2))


def blob_track(maps, box0):
    """maps [T, H, W] (native resolution), box0 = t0 GT box xyxy. Returns [T, 2] target centres."""
    x0, y0, x1, y1 = box0; w0, h0 = x1 - x0, y1 - y0
    target = _Track((x0 + x1) / 2, (y0 + y1) / 2); tracks, out = [target], [target.state[:2].copy()]
    for t in range(1, len(maps)):
        P = np.array([tr.predict() for tr in tracks]); D = peaks(maps[t], w0, h0)
        # merge rule (findings 37): tracks whose predictions lie within one box width of another track's coast (no update,
        # no ageing), and the detections near them are consumed, so a merged blob corrupts no track's velocity
        dist = np.linalg.norm(P[:, None] - P[None], axis=2); np.fill_diagonal(dist, np.inf)
        merged = set(np.flatnonzero((dist < w0).any(1)))
        free_t = [i for i in range(len(tracks)) if i not in merged]
        near = np.array([any(np.linalg.norm(D[j] - P[i]) <= w0 for i in merged) for j in range(len(D))], bool)
        free_d = [j for j in range(len(D)) if not near[j]]
        matched_t, matched_d = set(), set()
        if free_t and free_d:
            C = np.linalg.norm(P[free_t][:, None] - D[free_d][None], axis=2)
            for r, c in zip(*linear_sum_assignment(C)):
                if C[r, c] <= w0:
                    tracks[free_t[r]].update(*D[free_d[c]]); matched_t.add(free_t[r]); matched_d.add(free_d[c])
        for i in free_t:
            if i not in matched_t:
                tracks[i].misses += 1
        tracks = [tr for tr in tracks if tr is target or tr.misses <= MAX_AGE]
        tracks += [_Track(*D[j]) for j in free_d if j not in matched_d]
        out.append(target.state[:2].copy())
    return np.array(out)
