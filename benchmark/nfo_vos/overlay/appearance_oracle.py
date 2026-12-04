"""Oracle test (2026-12-04, findings 38): can SAM2 features tell the target from a distractor after they meet?
DAM4SAM transfer (Videnovic, Lukežič, Kristan, arXiv 2411.17576: anchor frames stored in reliable periods, the distractor
labelled background). Here, with GT boxes (no tracker): prototypes p_A, p_B = mean SAM2.1 b+ stride-16 feature (image_embed,
L2-normalised per cell) over the change-gated cells (1 − cos(F, F_E) robust z > 3; all box cells if none) of A's and B's
boxes in the last frame before the meeting where the boxes are apart. After the meeting (boxes apart again), frame correct
if c(f_A) > c(f_B), c(f) = cos(f, p_A) − cos(f, p_B). Bar: >= 80% correct frames (median over cases); < 65% = stop.
    python -m benchmark.nfo_vos.overlay.appearance_oracle   -> results/benchmark/overlay/appearance_oracle.csv
"""
import numpy as np
import pandas as pd
import torch

from benchmark.nfo_vos.overlay.compose import cases, composite, empty_scene
from utils.stats_utils import robust_z

OUT = 'results/benchmark/overlay'


def feats(pred, x):
    with torch.inference_mode():
        pred.set_image(np.stack([np.clip(x, 0, 255).astype(np.uint8)] * 3, -1))
        return torch.nn.functional.normalize(pred._features['image_embed'][0].float(), dim=0)   # [256, 64, 64]


RESID = __import__('os').environ.get('RESID') == '1'   # pool F − F_E (change vector) instead of F (findings 38)


def pooled(F, FE, box, H=600, W=800):
    g = F.shape[1]; x0, y0, x1, y1 = box
    xs = slice(int(x0 * g / W), max(int(x0 * g / W) + 1, int(np.ceil(x1 * g / W))))
    ys = slice(int(y0 * g / H), max(int(y0 * g / H) + 1, int(np.ceil(y1 * g / H))))
    f, ch = (F - FE if RESID else F)[:, ys, xs], (1 - (F * FE).sum(0))[ys, xs].cpu().numpy()
    z = robust_z(ch, 0.0); m = torch.as_tensor(z > 3) if (z > 3).any() else torch.ones(ch.shape, dtype=torch.bool)
    return torch.nn.functional.normalize(f[:, m.to(f.device)].mean(1), dim=0)


def run_case(c, pred):
    o = composite(c); ba, bb = o['box_a'], o['box_b']
    ca, cb = (ba[:, :2] + ba[:, 2:]) / 2, (bb[:, :2] + bb[:, 2:]) / 2
    ok = ~np.isnan(ca[:, 0]) & ~np.isnan(cb[:, 0])
    sep = ok & (np.linalg.norm(ca - cb, axis=1) > ((ba[:, 2] - ba[:, 0]) + (bb[:, 2] - bb[:, 0])) / 2)
    over = np.flatnonzero(ok & ~sep)
    if not len(over):
        return None
    pre = np.flatnonzero(sep[:over[0]]); post = np.flatnonzero(sep & (np.arange(len(sep)) > over[-1]))
    if not len(pre) or not len(post):
        return None
    FE = feats(pred, empty_scene(c['a'])); t0 = pre[-1]; F = feats(pred, o['X'][t0])
    pA, pB = pooled(F, FE, ba[t0]), pooled(F, FE, bb[t0])
    cont = lambda f: float(f @ pA - f @ pB)
    right = []
    for t in post:
        F = feats(pred, o['X'][t]); right.append(cont(pooled(F, FE, ba[t])) > cont(pooled(F, FE, bb[t])))
    return dict(id=c['a']['id'], b=c['b']['id'], kind=c['kind'], anchor=int(t0), n_post=len(post), correct=float(np.mean(right)),
                proto_cos=float(pA @ pB))


def main():
    from benchmark.nfo_vos.adapter.fusion_adapter import image_predictor
    pred = image_predictor(); rows = []
    for i, c in enumerate(cases()):
        if c['kind'] == 'same':
            continue
        r = run_case(c, pred)
        if r:
            rows.append(r); print(i, r, flush=True)
    D = pd.DataFrame(rows); D.to_csv(f"{OUT}/appearance_oracle{'_resid' if RESID else ''}.csv", index=False)
    E = D[D.id != 'seq1_s1_t317']
    print(E.groupby('kind').agg(n=('id', 'size'), correct_median=('correct', 'median'), correct_mean=('correct', 'mean'),
                                cases_over_half=('correct', lambda x: (x > 0.5).mean()), proto_cos=('proto_cos', 'median')).round(3))


if __name__ == '__main__':
    main()
