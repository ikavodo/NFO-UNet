# Overlaid NFO crossings: compositor + cheap test, implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** composite real NFO seq1 crossings into multi-person clips (3 distractor types) and measure (a) where the
kernel tracker switches identity and (b) whether stack-consistency velocity estimates separate target and distractor.

**Architecture:** `overlay/compose.py` builds cases (pairs, s₀, r) and composites frames; `overlay/screen.py` runs
(a) and (b) over the seq1 cases, prints one table, saves montages. No change to existing modules.

**Tech Stack:** numpy, OpenCV, torch + SAM2.1 b+ image predictor (only for `tracker.feat_maps`), pytest. Laptop env `$PY`.

**Spec:** `docs/archive/superpowers/specs/2026-12-04-nfo-overlay-design.md`

## Global Constraints
- seq1 only (seq2–4 held out). Native 800×600 gray frames `trials.native(k, seq)`.
- Cases from `results/benchmark/fullpass/trials.json`, `admissible` only; fields used: `id, seq, dir, gait, frames, warmup`.
- GT boxes: `adapter.tracker.gt_box(seq, k)` → native xyxy. Empty scene of a trial: median of `native(i)` over
  `warmup[0]..warmup[1]` (as `tracker.kernel16_track`).
- Gate: σ(z − max(3, q90 z)), z = `integral_image.robust_z(img, bg)`; paste only inside B's box dilated 10%.
- Velocity grid v ∈ {−20, …, 20} px/frame (x only), k = 1..6, w_k ∝ exp(−k/3.5).
- Switch: tracker centre nearer B's centre than A's for ≥ 5 consecutive frames.
- Save every montage under `images/benchmark/overlay/` (dpi ≈ 80); log the result to findings §10.x the same turn.

## Review Focus
- B's crossing shorter than A's / s(t) leaves B's frame range → paste nothing on those frames (no index error, no wrap).
- B's box partly outside the image after dilation → clip to image bounds.
- Velocity estimate near the image border: shifted samples outside the image are excluded (not border-replicated).
- r = 0 standing case: B's box is constant over t; the distractor velocity is 0.
- Frames with < 6 history frames: (b) skips them.

---

### Task 1: Compositor

**Files:**
- Create: `benchmark/nfo_vos/overlay/__init__.py` (empty), `benchmark/nfo_vos/overlay/compose.py`
- Test: `benchmark/nfo_vos/tests/test_overlay.py`

**Interfaces:**
- Produces:
  - `empty_scene(trial) -> np.ndarray[float32, H×W]`
  - `cases(seq='seq1') -> list[dict]` with keys `a, b` (trial dicts), `kind` ∈ {'opposite', 'same', 'standing'}, `r`
    (1 or 0), `s0` (int, index into b['frames'])
  - `composite(case) -> dict(X=float32[T,H,W], box_a=[T,4], box_b=[T,4] (NaN where B absent), s=[T] int (−1 absent))`

- [ ] **Step 1: failing tests**
```python
def test_nothing_pasted_outside_b():      # case with s0 beyond B's last frame → X equals A's frames exactly
    out = composite(dict(c, s0=len(c['b']['frames']) + 5))
    assert np.array_equal(out['X'], A_frames) and np.isnan(out['box_b']).all()
def test_self_overlay_is_identity():      # b = a, r = 1, s0 = 0 → X == A within 1e-3
def test_standing_box_constant():         # kind 'standing' → all rows of box_b equal
def test_case_counts():                   # seq1: 32 opposite, 24 same, 8 standing (ordered pairs)
```
- [ ] **Step 2:** `$PY -m pytest benchmark/nfo_vos/tests/test_overlay.py -q` → FAIL (import).
- [ ] **Step 3: implement.** X_t = A_t + Π_t (b_{s(t)} − E_B + E_A − A_t), s(t) = s0 + round(r·t). s0 for moving B: the
  index whose B box centre-x is nearest A's centre-x at A's middle frame, minus A's middle index (may be negative →
  B enters later). Standing: s0 = that nearest index, r = 0. Clip X to [0, 255].
- [ ] **Step 4:** tests PASS. Save `images/benchmark/overlay/compose_<kind>.jpg`: one case per kind, 6 frames around the
  meeting, A box green, B box red.
- [ ] **Step 5:** commit `overlay: compositor (opposite / same / standing), seq1 cases, montages`.

### Task 2: Screen (a) tracker switches and (b) velocity separation

**Files:**
- Create: `benchmark/nfo_vos/overlay/screen.py`
- Test: `benchmark/nfo_vos/tests/test_overlay.py` (append)

**Interfaces:**
- Consumes: `cases`, `composite`, `empty_scene` (Task 1); `tracker.feat_maps(pred, frames, bg)`,
  `tracker.kernel_track(maps, c0, w0, h0) -> [T,2]`; `fusion_adapter.image_predictor()` (or the predictor
  `kernel16_track` uses).
- Produces: `switched(c, box_a, box_b) -> bool`; `vel_hat(X, G, box, t) -> int`; `main()` printing per kind:
  n, switch rate, median centre error (box heights), (b) discrimination rate overall and in overlap frames.

- [ ] **Step 1: failing tests**
```python
def test_vel_hat_recovers_shift():   # synthetic: a 20×40 bright block moving +7 px/frame on noise → vel_hat == 7
def test_vel_hat_two_blocks():       # block A +7, block B −7, boxes disjoint → each box gets its own velocity
def test_switched():                 # centres follow A then B for 5 frames → True; 4 frames → False
```
- [ ] **Step 2:** FAIL. **Step 3:** implement V(m, v) exactly as the spec (G-weighted variance of the aligned
  stack inside m; samples shifted out of the image excluded), argmin over the grid. **Step 4:** PASS.
- [ ] **Step 5:** run `PYTHONPATH=. $PY -m benchmark.nfo_vos.overlay.screen` (all seq1 cases, progress unbuffered); save
  the tracker-vs-GT montage for every switched case into `images/benchmark/overlay/switch_<id>.jpg`.
- [ ] **Step 6:** findings §10.x item 34 (numbers, decision per the spec's rule); commit
  `overlay: screen (tracker switches, velocity separation); findings 34`.
