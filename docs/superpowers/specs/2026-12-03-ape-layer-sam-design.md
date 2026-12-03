# Layer-SAM on apes (planted foliage) + amodal head on the frozen adapter: design

*2026-12-03, revised after the expert review. Decisions by the user in conversation unless marked "my call".
Goal: the Dec 21 paper needs two settings where Layer-SAM beats SAM2.1 video. Setting 1 (NFO, people) is done; this is
setting 2.*

## Intent

A second application of Layer-SAM with a different kind of object motion: non-rigid, walking and climbing apes in
camera-trap video. Trained on planted real foliage over **clearly visible, moving** apes; tested on **real occluded** PanAf
videos. Claim to test: Layer-SAM beats SAM2.1 video on moving occluded apes. A non-inferiority result is reported if
superiority fails.

Parallel NFO thread: an amodal head g trained on the **frozen** current adapter, for detection, without changing the
visible masks.

Non-goals (binding): amodal feedback into the tracker or the integral image (dropped by the user); non-rigid alignment beyond
translation + scale; PanAf-FGBG training data (option A) before option C has a result.

## Threads, ranked (keep current)

1. **G1**: tracker check and metric check (step 0), no training.
2. **G2–G3**: ape training (data option C) and evaluation.
3. **g on frozen pf** (NFO), parallel.
4. Later: option A (FGBG apes, SAM3 masks).

## Repository and branches

`exp/layer-sam-feat` contains all of `exp/ape-stage1`. A dry-run merge into `main` has no conflicts (`git merge-tree`).
Merge with `--no-ff`, run the pytest suite, branch `exp/ape` from `main`, repoint CLAUDE.md from `exp/ape-stage1` to
`exp/ape`. All ape work on `exp/ape`. The user pushes.

## Data (option C)

- **Train**: `results/ape/clip_index.csv` (keep): 119 clips, 119 PanAf500 videos (76 clear, 43 partial), one most-moving
  40-frame window each, outside the eval subset, not camera-leaked (`ape/leakage.py`). Plants: `results/ape/plants.csv`.
  Loader `ape/data.py` (`ApeClips`): **colour** frames (user: train on colour since the baselines run on colour; was gray),
  B = whole-video median, V = S ∧ (α < 0.5). Plants composited in colour; IR (night) clips stay 3 equal channels and
  get IR foliage sources (the clash search already matches the IR flag). Integral image: change gate on luminance, blend
  in colour (my call).
  Training clips stay as selected (path length ≥ 0.5 box widths); my call: slow clips give little Ω but do no harm.
- **Test**: PanAf20K `results/panaf/eval_subset.csv` (74 occluded / 74 partial / 74 clear). Window per video: the ape id with
  the most frames with a non-empty SBR mask, first such frame f0, frames f0..f0+120. GT: PanAf-SBR masks (visible part) and
  PanAf500 boxes (amodal).
- **Moving subset (primary stratum, pre-registered)**: some 40-frame window inside the test window has **net displacement**
  of the median-filtered (5 frames) GT-box centre ≥ 0.5 median box widths. Measured: **46 of 74 occluded** (25 clear,
  32 partial). All 74 occluded reported as secondary.
- **Covariate, reported not filtered**: ape in the empty scene B (some pixel covered by the SBR mask in > 50% of frames).
- **Planted eval set (for M4 only)**: the 25 moving clear eval videos, planted with the same clash search (`ape/plant.py`);
  camera-disjoint from training.

## History stride (fixed before training)

At 24 fps apes move a median **0.022** box widths per frame (measured, net displacement, training clips); NFO people move
**0.075** (measured, GT boxes, 32 crossings). With 6 consecutive history frames the ape barely moves, so the integral image
would carry little. **History frames t−3k, k = 1..6, stride 3** (0.067 box widths per step, closest to NFO), in training and
test alike. The masked stack of M3/M4 uses the same stride (frames t−12, t−9, …, t).

## Track (train/test parity)

- The test-time track is the kernel-f16 tracker (`adapter/tracker.py`) seeded at f0. Training uses **the same tracker run on
  the planted training clips** (as on NFO), replacing GT centres + jitter.
- G1 tracker check on the planted training clips and the 46 moving occluded videos: centre error in box heights. If the
  tracker loses the ape (error > 0.5 h) on > 20% of frames, the primary track becomes per-frame boxes of off-the-shelf
  MegaDetector v5a (not the fold-tuned v6 that scores M3, to avoid circularity), and B0/T1 get the same detector
  re-prompting (`PanAf20K/panaf/md_seeded_sam2.py`). Decided before training.

## Arms

| arm | when | input | prompt at f0 |
|---|---|---|---|
| B0: SAM2.1 b+ video | always | colour | tight box of the SBR mask + point at its distance-transform maximum |
| T1: SAMURAI | always | colour | same |
| Layer-SAM | always | colour | same, then the track |
| Layer-SAM-noC | always (inference only) | colour | same |
| Layer-SAM-GTtrack | only if G3 fails or the tracker check is borderline | colour | GT centres |
| pfam-ape | after a seed-0 pass, or later (user) | colour | same |

The point at the distance-transform maximum stops a centre point landing on foliage. The PanAf `sam2_gap` cache
(first-frame mask prompt) is not reused.

## Training

The NFO recipe with only the data changed: loss v3.4, AdamW 3e-4, cosine over 1000 steps, 32 targets per clip, **checkpoint
fixed at step 200** (no occluded non-eval videos to select on). From scratch on ape clips only. Seed 0, then seeds 1–2 on a
pass. `ApeClips` behind an env switch; NFO `build()` bit-identical with the switch off (`parity_snapshot`).

## Metrics

| # | question | data | GT / score |
|---|---|---|---|
| M1 | visible parts segmented? | real | SBR masks; J per frame (DAVIS convention on frames with empty GT: 1 if the prediction is empty, else 0), mean per video |
| M2 | ape localised? | real | amodal GT box; LaSOT one-pass box AUC of the mask's box (`eval/box_metrics`) |
| M3 | does a detector recognise the ape from the masks? | real | fold-wise fine-tuned MegaDetector v6 (`PanAf20K/tools/ft_md.py`, each video scored by the fold that never saw it); confidence of the best detection with IoU ≥ 0.1 vs the amodal box (recognition, not localisation: M2 covers that) |
| M4 | how close is the masked stack to the unoccluded ape? | planted eval | (i) fidelity: mean abs. error **inside S** between the arm's stack and the reference stack (the same frames before planting, X⁰, masked with S, same alignment); (ii) leak: share of the GT box outside S covered by the stack's mask support. No intensity error outside S: the aligned stack is blurred there by design |

**Masked stack**: 5 frames at stride 3 ending at the target frame, each masked, warped onto the target by GT-box
translation + scale (one `cv2.warpAffine`), averaged where masked, mean fill elsewhere (`eval/recognition.masked_stack`
generalised). Alignment comes from GT and is identical for all arms.

**Statistics**: per-video means, paired video bootstrap (2000), 95% CI; 3-seed means once seeds exist.

## G1, step 0 (no training)

(a) **Planted training clips** (nothing trained on them yet), target frames ≥ 12 frames into each clip. Stacks, all in the
same format:

| stack | role |
|---|---|
| reference: S-masked X⁰ | ceiling (M4 = 0) |
| whole GT box (no segmentation) | floor |
| V | oracle |
| V eroded | recall loss |
| V ∪ (dilate(V) ∩ S) | precision loss: paints foliage over the ape (the dominant false positive on NFO: hidden person cells) |

Erosion and dilation radii matched to the same J loss against V (≈ 0.1; my call).

(b) **Real moving occluded videos (46)**: M3 only, oracle = SBR-mask stack, floor = whole-GT-box stack.

Readouts and actions:
1. **Headroom**: M3(oracle) − M3(floor) on (b). If < 0.05 (NFO arm differences ≈ 0.03), M3 is dropped for apes.
2. **Validity**: on (a), M3 and M4 fidelity must order eroded vs dilated-into-foliage the same way (both corruptions live
   inside S, where M4 is defined). If not, M3 is not a headline metric for apes
   (reported in the appendix with the conflict).

## Pre-registered rules (seed 0, then 3-seed means)

- **Primary**: Layer-SAM − B0, M1 on the 46 moving occluded videos: CI lower bound > 0 → seeds 1–2, full table.
- **Secondary, if the primary fails**: non-inferiority, CI lower bound > −0.02.
- **Guard**: clear videos, M1 point estimate Layer-SAM − B0 ≥ −0.01.
- Reported regardless: M2, M3 (if kept), M4, T1, −noC reliance.

## Thread 3: g on the frozen adapter (NFO)

- Freeze `pf` (`token_seed0/fusion_it200.pt`), train only `AmHead` g (two conv layers on the trunk features `_x4`, `_x16`)
  on the NFO synthetic clips, target the full amodal mask S with weight 1 (my call: detection GT is the full amodal box).
  1000 steps, AdamW 3e-4, seed 0. Save g. pf's visible masks are unchanged by construction.
- **Bar** (do-nothing control = the tracker box `trkbox`): box AUC of g's mask (threshold 0.5) − `trkbox`, seq1, CI > 0.
  Reported with it: g − pf's visible-mask box, and g − g-noC (the amodal extent comes from history). Pass → seeds 1–2 on
  held-out seq2–4. The 8-crossing seq1 bootstrap under-covers; it is a screen only.

## Risks

- SBR masks are SAM3-FT output; J against them favours SAM-like smooth masks (B0, T1), while training V is cut exactly by
  alpha. SBR masks were made by SAM3 prompted with the GT box on every frame; this favours per-frame box-prompted
  SAM-type outputs, which includes Layer-SAM's own form (SAM2 image predictor + per-frame box). The SAM2 + tracker
  ablation (`trk`, later) separates this from the adapter. Hand labels on ~25 moving occluded frames: flagged, user
  decides later.
- 119 training scenes; plants multiply clips, not scenes.
- Camera leakage across day/IR clips is under-detected; MD folds split by video, not camera. Both inflate absolute M3
  equally for all arms.

## Left to the builder

File names inside `benchmark/nfo_vos/ape/`, the env-switch name, caching, sbatch structure, how the history stride is passed
to `integral_image` / `hist_warps`.
