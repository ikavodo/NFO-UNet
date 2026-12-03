# Layer-SAM on apes + g on frozen pf: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and evaluate Layer-SAM on planted-foliage ape clips against SAM2.1 video on real occluded PanAf videos
(metrics M1–M4, pre-registered rules), and, in parallel, train an amodal head g on the frozen NFO adapter for detection.

**Architecture:** Reuse the NFO training path unchanged (`fusion_data.build` → `Fusion` → frozen SAM2 decoder) with three
generalisations, each bit-identical for NFO when off: history stride, colour frames, x+y shift. Test-time ape inference
runs the *training* path (`build(..., all_targets=True)`) on a raw dict built from a test window, so train/test parity is by
construction. New ape code lives in `benchmark/nfo_vos/ape/`; metrics in `ape/metrics.py`.

**Tech Stack:** Python 3.12, torch, SAM2.1 b+ (frozen), OpenCV, numpy, pycocotools (SBR masks), ultralytics (fold-wise
fine-tuned MegaDetector v6), SLURM.

**Spec:** `docs/superpowers/specs/2026-12-03-ape-layer-sam-design.md` (read it first; this plan does not repeat its
reasons).

## Global Constraints

- Branch `exp/ape`. Laptop env `../samurai/.venv/bin/python`, `PYTHONPATH=.`; cluster `$PYTHON` =
  `/home/wiss/akid/miniconda3/envs/comp_vis/bin/python3`; sbatch: `--gres=gpu:1 --exclude=node1,node2,node6,node7,node22`.
- NFO paths stay bit-identical with every new switch off: `parity_snapshot save before.pkl` (before Task 2) and
  `save after.pkl` / `diff` after Tasks 2, 3 must print IDENTICAL; `pytest benchmark/nfo_vos/tests -q` passes (56 now).
- History stride **3**, history length **6** (frames t−3k, k = 1..6), recency weights by step index k (not frame age), in
  training and test. Theil–Sen track fit over [t−12·3, t], x and y.
- Colour for apes; integral change gate on luminance, blend in colour. NFO stays gray.
- Test window: per eval video the ape id with most non-empty SBR-mask frames, f0 = its first such frame, frames f0..f0+120.
- f0 prompt for every arm: tight box of the SBR mask at f0 + point at the mask's distance-transform maximum.
- Moving: some 40-frame window (stride 4) in the test window with net displacement of the 5-frame median-filtered GT-box
  centre ≥ 0.5 median box widths, ≥ 36 frames present. Expected counts: occluded 46, partial 32, clear 25.
- Checkpoint fixed at step 200 (STOP=200 of a 1000-step cosine). Seed 0 first.
- Statistics: per-video means, paired video bootstrap (2000 resamples, rng seed 0), 95% percentile CI.
- Every script that touches images saves a small montage (dpi ≈ 80) under `images/ape/`; numbers under `results/ape/`.
- Log each result to `docs/vos_benchmark/nfo_vos_pilot_findings.md` §10.x (next item number) the same turn.

## Review Focus

1. A test window whose ape leaves the frame or is fully hidden for frames: M1 must score those frames with the DAVIS rule
   (empty GT: 1 if prediction empty, else 0), not skip them → test in Task 7.
2. Night IR videos (3 equal channels) mixed with colour: colour code paths must not treat them differently from gray-as-RGB
   → test in Task 3 (gray-as-3-channel input gives the same integral as gray).
3. Boxes partly outside the frame (negative coords seen in PanAf500): box AUC and warps must clip, not crash → test in Task 7.
4. Videos with several apes: only the chosen ape id is GT; other apes are background for M1 but not for the detector (M3
   matches against the chosen ape's box only) → test in Task 5 (ape id selection deterministic).
5. Frames before the history exists (j < 18): Layer-SAM falls back to tracker prompts; the f0 DT point is used only at f0
   → test in Task 9.

---

## Thread 3 (parallel, NFO): g on the frozen adapter

### Task 1: Train g on frozen pf; g and g-noC arms; seq1 screen

**Files:**
- Modify: `benchmark/nfo_vos/adapter/fusion_adapter.py` (env `FREEZE_NET`, `AM_FULL`; save of `am` on the pixel path)
- Modify: `benchmark/nfo_vos/eval/dump_arms.py` (arms `adapter-pf-g`, `adapter-pf-g-noC`)
- Modify: `benchmark/nfo_vos/adapter/inference.py` (`masks_from_arrays(..., am=None)` returns g's mask instead of the
  decoder's when `am` is given)
- Create: `benchmark/nfo_vos/adapter/g_frozen.sbatch`, `benchmark/nfo_vos/eval/g_screen_score.sbatch`
- Test: `benchmark/nfo_vos/tests/test_g_frozen.py`

**Interfaces:**
- Produces: checkpoint `results/benchmark/rr/layers_fusion_adapter/g_frozen_seed0/fusion_it1000.pt` =
  `{'fusion': pf state_dict (unchanged), 'am': AmHead state_dict}`; arms `adapter-pf-g[-noC]` in `ARM_CKPT`.

- [ ] **Step 1: Write the failing test** `test_frozen_net_only_am_learns` (skip without CUDA): with `FREEZE_NET=1 AMODAL=1
  AM_FULL=1`, one `train_step` on one synthetic clip leaves every `net` parameter bit-identical to the loaded pf checkpoint
  and changes at least one `am` parameter; `am_loss` with `AM_FULL=1` uses weights `torch.ones_like(S)` and target `S`.
- [ ] **Step 2: Run it, expect FAIL** (`FREEZE_NET` unknown). `$PY -m pytest benchmark/nfo_vos/tests/test_g_frozen.py -v`
- [ ] **Step 3: Implement.** `FREEZE_NET=<ckpt path>`: load into `net`, `net.requires_grad_(False)`, `net.eval()`, optimizer
  over `am` only; `AM_FULL=1`: `am_loss` weight = 1 everywhere, target S, no Ω skip. Save `{'fusion', 'am'}` when `am` is not
  None on the pixel path too (NFO pixel checkpoints without `am` unchanged).
- [ ] **Step 4: Run the test, expect PASS; run the full suite (56 + new pass).**
- [ ] **Step 5: Inference arm.** `masks_from_arrays(..., am=None)`: when `am` is given, after the Fusion forward at frames
  with history, return `sigmoid(am(o)) > 0.5` upsampled to native size instead of the decoder mask (frames without history:
  tracker box filled, as `trkbox`). `dump_arms`: `adapter-pf-g` → load `{'fusion','am'}`, `-noC` as usual.
  Test `test_g_arm_shapes` (CUDA): mask shape `[T, 600, 800]` bool on one seq1 window.
- [ ] **Step 6: sbatch.** `g_frozen.sbatch`: `FREEZE_NET=$A/token_seed0/fusion_it200.pt AMODAL=1 AM_FULL=1
  RUN_DIR=$A/g_frozen_seed0 fusion_adapter 1000 0`. `g_screen_score.sbatch`: dump `adapter-pf-g,adapter-pf-g-noC` on
  fullpass clips 0–7 (tag `@g`), then `box_metrics score adapter-pf-g@g adapter-pf-g-noC@g adapter-pf trkbox`.
- [ ] **Step 7: Commit**; user runs on the cluster. Readout (when back): bar = box AUC g − `trkbox` on seq1, paired crossing
  bootstrap, CI > 0; report g − adapter-pf (visible box) and g − g-noC. Log to findings.

---

## Thread 1 (G1): generalisations, test set, tracker check, step 0

### Task 2: History stride and x+y shift in training and test paths

**Files:**
- Modify: `benchmark/nfo_vos/adapter/fusion_data.py:135-145` (`hist_warps`), `:151-161` (`hidden_recoverable`), `build`
  (first target, `occ['stride']`)
- Modify: `benchmark/nfo_vos/adapter/integral_image.py:11` (`integral_image_and_mass(..., ages=None)`)
- Test: `benchmark/nfo_vos/tests/test_ape_stride.py`

**Interfaces:**
- Produces: `hist_warps(trk, t, nh, xy=False, stride=1) -> (list[int], list[np.ndarray 2x3])` with history
  `[t - stride*k for k in nh..1]` and fit window `[max(0, t - 12*stride), t]`;
  `integral_image_and_mass(imgs, Ms, bg, tau=None, z0=3.0, ages=None)`, `ages` = step indices (default `len..1`, i.e. today);
  `build` reads `occ.get('stride', 1)`, first target `max(6, nh) * stride`.

- [ ] **Step 1: Failing tests.** `test_hist_warps_stride1_identical`: random track, `hist_warps(trk, 30, 6)` equals the
  pre-change output (frames 24..29, same matrices). `test_hist_warps_stride3`: `hist_warps(trk, 30, 6, xy=True, stride=3)`
  returns frames `[12, 15, 18, 21, 24, 27]`; for a constant-velocity track (vx, vy) = (2, −1) px/frame the shift of frame
  27 is `[[1,0,6],[0,1,-3]]` (within 1e-4).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** the signatures above; recency weights in `integral_image_and_mass` by `ages` (step index), so
  stride does not change the NFO-calibrated τ.
- [ ] **Step 4: Run tests PASS; `parity_snapshot diff` IDENTICAL; full suite passes.**
- [ ] **Step 5: Commit.**

### Task 3: Colour frames through build, integral image and tracker

**Files:**
- Modify: `benchmark/nfo_vos/adapter/fusion_data.py` (`_enc`, `build`: `X` may be `[T,H,W,3]` uint8)
- Modify: `benchmark/nfo_vos/adapter/integral_image.py` (gate on luminance, blend each channel)
- Modify: `benchmark/nfo_vos/adapter/tracker.py` (`feat_maps` accepts colour frames)
- Test: `benchmark/nfo_vos/tests/test_ape_colour.py`

**Interfaces:**
- Produces: all three accept `[..., 3]` colour; gray `[...]` inputs unchanged. Luminance = `cv2.cvtColor(.., COLOR_RGB2GRAY)`.

- [ ] **Step 1: Failing tests.** `test_integral_gray_as_rgb`: `integral_image_and_mass` on gray frames replicated to 3
  channels returns C with 3 equal channels, each equal (atol 1e-4) to the gray result, and the same mass.
  `test_integral_colour_gate_on_luma`: a colour change of constant luminance produces zero mass.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Tests PASS; `parity_snapshot diff` IDENTICAL; suite passes.**
- [ ] **Step 5: Commit.**

### Task 4: Ape training clips in colour with the kernel tracker and stride 3

**Files:**
- Modify: `benchmark/nfo_vos/ape/data.py` (`clip_raw`: colour frames, no `track` key, `occ` = `nh=6, stride=3,
  shift_xy=True`, τ and z0 drawn as on NFO), `benchmark/nfo_vos/ape/plant.py` (`frames(..., gray=False)` path and colour
  `plant`)
- Modify: `benchmark/nfo_vos/adapter/fusion_adapter.py` (env `APE=1`: `ApeClips(seed)` instead of `Clips('train', seed)`;
  NFO val/selection sets skipped; validation = 9 planted val clips from `ApeClips(seed=10_000)`, sanity only)
- Test: `benchmark/nfo_vos/tests/test_ape_data.py`

**Interfaces:**
- Consumes: Task 2 (`occ['stride']`), Task 3 (colour).
- Produces: `clip_raw(row, p, rng) -> dict(X [40,H,W,3] uint8, bg [H,W,3], V, S [40,H,W] bool, boxes, bxj, modes, occ, cid)`
  without `track`; `build` then runs `kernel_track` (as on NFO).

- [ ] **Step 1: Failing test** `test_ape_clip_raw_colour`: one row of `clip_index.csv` with one plant: `X.shape[-1] == 3`,
  `'track' not in raw`, `raw['occ']['stride'] == 3`, `V <= S` everywhere, IR source clips have 3 equal channels.
- [ ] **Step 2: Run, expect FAIL. Step 3: Implement. Step 4: PASS.**
- [ ] **Step 5: Smoke** (laptop GPU): `APE=1 STOP=1 $PY -m benchmark.nfo_vos.adapter.fusion_adapter 1000 0 1 32 2 0` runs one
  step and one validation; save `images/ape/loader_colour.jpg` (X′, C, V for 3 clips). User judges the image.
- [ ] **Step 6: Commit.**

### Task 5: Test set: windows, moving flag, prompts, GT

**Files:**
- Create: `benchmark/nfo_vos/ape/testset.py`
- Test: `benchmark/nfo_vos/tests/test_ape_testset.py`

**Interfaces:**
- Produces:
  - `windows() -> pd.DataFrame` (one row per eval video: `video, occlusion, ape_id, f0, n, moving, net_disp, b_contam`),
    written to `results/ape/test_windows.csv`;
  - `load_window(video) -> dict(X [121,H,W,3] uint8 RGB, bg [H,W,3] whole-video median, S [121,H,W] bool (SBR, chosen ape),
    boxes [121,4] amodal xyxy or NaN, box0 tight SBR box at f0, pt0 (x, y) DT maximum at f0)`;
  - `moving(boxes, w) -> (bool, float)`: the Global Constraints criterion.

- [ ] **Step 1: Failing tests.** `test_moving_counts`: `windows()` gives moving counts occluded 46, partial 32, clear 25 of
  74 each. `test_pt0_inside_mask`: for 5 videos `S[0][pt0[1], pt0[0]]` is True. `test_ape_id_deterministic`: two calls give
  identical `ape_id, f0`.
- [ ] **Step 2: Run, expect FAIL. Step 3: Implement** (SBR JSON parsing as in `ape/clips.py:windows`; `b_contam` = some pixel
  covered by the chosen ape's mask in > 50% of the video's frames). **Step 4: PASS. Step 5: Commit.**

### Task 6: Tracker check (G1a)

**Files:**
- Create: `benchmark/nfo_vos/ape/track_check.py`, `benchmark/nfo_vos/ape/track_check.sbatch`

**Interfaces:**
- Consumes: Task 4 (`clip_raw`), Task 5 (`load_window`), `tracker.feat_maps`, `tracker.kernel_track`.
- Produces: `results/ape/track_check.csv` (`set, video, frac_lost, med_err_h`), printed decision, `images/ape/track_check.jpg`.

- [ ] **Step 1: Implement** `track_errors(frames, bg, box0, gt_boxes) -> np.ndarray` (centre error per frame in GT box
  heights). Run on (a) all 119 planted training clips (one plant each, rng seed 0) and (b) the 46 moving occluded windows.
- [ ] **Step 2: Unit test** `test_track_errors_zero_on_gt` (pure numpy part: identical tracks give 0).
- [ ] **Step 3: Run on the cluster; readout.** Lost = error > 0.5 h. Pooled lost fraction > 20% on (a) or (b) → the spec's
  fallback (off-the-shelf MegaDetector v5a boxes for all arms) is triggered and gets its own task before Task 9; otherwise
  the kernel tracker stands. Log to findings.
- [ ] **Step 4: Commit.**

### Task 7: Metrics module

**Files:**
- Create: `benchmark/nfo_vos/ape/metrics.py`
- Test: `benchmark/nfo_vos/tests/test_ape_metrics.py`

**Interfaces:**
- Produces:
  - `sim_warps(boxes, frames, t) -> list[np.ndarray 2x3]`: scale ρ = h_t/h_i about the box centre, then centre shift.
  - `masked_stack_affine(imgs, masks, Ms, fill='mean') -> uint8` (as `eval/recognition.masked_stack`, affine warps, colour).
  - `j_davis(pred, gt) -> float` (empty GT: 1.0 if pred empty else 0.0).
  - `box_auc(masks, gt_boxes) -> float` (via `eval/box_metrics.mask_box` and `ope`; boxes clipped to the frame).
  - `Detector(fold_weights: dict[int, str], folds_csv)`, `.conf(img, video, gt_box, iou=0.1) -> float` (fold model of
    `video`; best detection conf with IoU ≥ 0.1, else 0).
  - `m4(stack, ref_stack, S, gt_box) -> (fidelity, leak)`: mean abs error inside S; share of the GT box outside S covered by
    the stack's mask support.
  - `paired_boot(a: dict, b: dict, B=2000) -> (mean, lo, hi, n)`.

- [ ] **Step 1: Failing tests.** `test_sim_warps_identity` (equal boxes → identity); `test_sim_warps_scale` (box twice as
  tall at i → ρ = 0.5 maps its centre to frame t's centre); `test_j_davis_empty` (both empty → 1, GT empty + pred → 0);
  `test_box_auc_clips_negative` (a box with negative coords does not raise); `test_m4_perfect` (stack == ref → fidelity 0;
  mask inside S → leak 0); `test_masked_stack_affine_matches_translation` (pure translations reproduce
  `recognition.masked_stack` exactly on gray-as-RGB).
- [ ] **Step 2: Run, expect FAIL. Step 3: Implement. Step 4: PASS. Step 5: Commit.**

### Task 8: Step 0 (G1b): metric headroom and validity

**Files:**
- Create: `benchmark/nfo_vos/ape/step0.py`, `benchmark/nfo_vos/ape/step0.sbatch`

**Interfaces:**
- Consumes: Tasks 4, 5, 7. Detector fold weights on the cluster: `../PanAf20K/md_out/ft/fold<K>/run/weights/best.pt`,
  folds `../PanAf20K/results/panaf/ft_folds.csv`.
- Produces: `results/ape/step0_planted.csv`, `results/ape/step0_real.csv`, printed readouts, `images/ape/step0.jpg`.

- [ ] **Step 1: Implement.**
  (a) Planted training clips (one plant each, rng seed 0), target frames t ∈ {12, 24, 36}; stacks of frames t−12, t−9, …, t
  with `sim_warps`: reference (X⁰ masked with S), floor (whole GT box), oracle (V), eroded V, V ∪ (dilate(V) ∩ S); erosion /
  dilation radius = the smallest integer r at which the per-clip mean J vs V drops ≥ 0.1, chosen separately, then fixed.
  Scores: M3 (`Detector.conf`), M4 (`m4`).
  (b) 46 moving occluded windows, target frames every 12 frames from f0+12: oracle (SBR masks) vs floor; M3 only.
- [ ] **Step 2: Test** `test_step0_stack_formats` on one synthetic clip: all five stacks share shape and dtype.
- [ ] **Step 3: Run on the cluster. Readouts:** headroom = M3(oracle) − M3(floor) on (b), paired video bootstrap; < 0.05 →
  M3 dropped for apes. Validity on (a): sign of M3(eroded) − M3(dilated) vs sign of fidelity(dilated) − fidelity(eroded)
  (lower error is better); disagreement → M3 not a headline metric. Log both to findings.
- [ ] **Step 4: Commit.**

---

## Thread 2 (G2–G3): training, inference, evaluation

### Task 9: Ape inference for Layer-SAM through the training path

**Files:**
- Create: `benchmark/nfo_vos/ape/infer.py`, `benchmark/nfo_vos/ape/infer.sbatch` (array over eval videos)
- Test: `benchmark/nfo_vos/tests/test_ape_infer.py`

**Interfaces:**
- Consumes: Task 5 `load_window`, Task 2–3 `build`, `fusion_adapter.decode`, `Fusion`.
- Produces: `layer_sam_masks(pred, net, w, noC=False, gt_track=False) -> np.ndarray[121,H,W] bool` (`gt_track`: raw['track']
  = GT box centres, the conditional GTtrack arm `layersam-s<seed>-gttrack`); masks saved as
  `results/ape/masks/<arm>/<video>.npz` (`masks`, `frames`); arms `layersam-s<seed>`, `layersam-s<seed>-noC`.

- [ ] **Step 1: Implement.** Build a raw dict from the window (`X`, `bg`, `S`, `V := S`, `boxes`, `bxj` = `box0` as
  (cx, cy, h) without jitter, `modes` all 0, `occ` = nh 6, stride 3, τ 3.5, z0 'adaptive', shift_xy True), call
  `build(pred, raw, all_targets=True)`, then the same forward + `decode` as `fusion_adapter.evaluate`. Frames j < 18: tracker
  box + point (`decode(point=True)`), with `pt0` replacing the point at j = 0 only. `noC`: C := bg, a := 0 (as on NFO).
- [ ] **Step 2: Test** `test_layer_sam_masks_smoke` (CUDA): one occluded window, shape `[121, H, W]`, frame 0 mask contains
  `pt0`.
- [ ] **Step 3: Commit.**

### Task 10: Baselines B0 and T1 on the test windows

**Files:**
- Create: `benchmark/nfo_vos/ape/baselines.py`, `benchmark/nfo_vos/ape/baselines.sbatch`

**Interfaces:**
- Consumes: Task 5; `baselines/run_sam2_video.build_predictor('b0' | 't1')`.
- Produces: `results/ape/masks/{b0,t1}/<video>.npz`.

- [ ] **Step 1: Implement** `run_video(predictor, w) -> np.ndarray[121,H,W] bool`: frames in memory (colour), prompt at
  frame 0 with `box0` + `pt0` via `add_new_points_or_box`, forward propagation only (as `run_sam2_video.run_trial`).
- [ ] **Step 2: Smoke on one window (laptop); commit.**

### Task 11: Planted eval set for M4

**Files:**
- Modify: `benchmark/nfo_vos/ape/plant.py` (`search` on given windows; output `results/ape/plants_eval.csv`)
- Create: `benchmark/nfo_vos/ape/eval_planted.py` (writes planted copies of the 25 moving clear windows: X′, X⁰, S, V)

- [ ] **Step 1: Implement**; same clash search and bins as training, one plant per window per bin (rng seed 0); foliage
  sources from the train pool only.
- [ ] **Step 2: Test** `test_eval_planted_disjoint`: no eval-planted source video is an eval video or a training clip video.
- [ ] **Step 3: Commit.** (Inference of all arms on these windows uses Tasks 9–10 unchanged, input X′.)

### Task 12: Train seed 0, run all arms, evaluate, pre-registered readout

**Files:**
- Create: `benchmark/nfo_vos/ape/train.sbatch` (`APE=1 STOP=200 RUN_DIR=$A/ape_seed$S fusion_adapter 1000 $S`),
  `benchmark/nfo_vos/ape/run_all.sh` (train → infer arrays (Layer-SAM, -noC) + baselines → evaluate, with dependencies),
  `benchmark/nfo_vos/ape/evaluate.py`

**Interfaces:**
- Consumes: Tasks 5, 7, 9, 10, 11.
- Produces: `results/ape/table.csv` (arm × stratum × metric), `results/ape/per_video.csv`, printed primary readout,
  `images/ape/montage_<arm>.jpg` (6 moving occluded videos, 4 frames each).

- [ ] **Step 1: Implement `evaluate.py`**: per arm and video M1 (`j_davis` mean over frames), M2 (`box_auc`), M3 (if kept by
  Task 8; stacks every 12 frames), M4 on the planted eval set; strata moving occluded (primary), all occluded, partial,
  clear.
- [ ] **Step 2: Test** `test_evaluate_on_two_fake_arms`: two identical arms → all paired deltas 0, CI [0, 0].
- [ ] **Step 3: Run on the cluster** (`bash benchmark/nfo_vos/ape/run_all.sh 0`).
- [ ] **Step 4: Readout (pre-registered):** primary Layer-SAM − B0, M1, moving occluded, CI lower bound > 0 → seeds 1–2
  (`run_all.sh 1`, `run_all.sh 2`) and the 3-seed table; else non-inferiority CI lower bound > −0.02, then GTtrack and
  −noC diagnosis (spec). Guard: clear videos point estimate ≥ −0.01. Log to findings.
- [ ] **Step 5: Commit.**

---

## Order and parallelism

Task 1 (cluster job) first, then Tasks 2 → 3 → 4, Task 5 (independent of 2–4), Tasks 6 and 7, Task 8 (needs 4, 5, 7), then
Tasks 9–12. Cluster jobs: Task 1 training runs while Tasks 2–7 are built; Tasks 6 and 8 run together once 7 exists.
