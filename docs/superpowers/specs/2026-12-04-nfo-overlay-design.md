# Overlaid NFO crossings: a distractor stress test (design, 2026-12-04)

Branch `exp/overlay` (from `exp/ape` f17a8a0 + findings; ape code dormant, untouched).

## Intent
Until Dec 21 the paper uses NFO-derived data only (user, 2026-12-04). Layer-SAM's tracker and integral image assume one
moving anomaly. Real scenes, and the apes later, have several. Composite real NFO crossings onto each other to get
controlled multi-person scenes with full ground truth, find where the current kernel tracker breaks, and test whether the
integral image itself can separate motions (layered motion: Wang & Adelson, IEEE TIP 1994; focus-by-alignment as in
Airborne Optical Sectioning, arXiv 2111.06959). The overlay is a step before apes because it changes one variable
(a second person) while scene, foliage, camera and scale stay fixed.

Goals: (1) a compositor for three distractor types; (2) the cheap test below. Non-goals now: a new tracker, retraining,
seq2–4 overlays (held out until a method is fixed), apes, g (parked). Anti-goal: an overlay that looks pasted (ghosting,
lighting seams, foliage on top of nothing). The user judges the montages.

## Approaches (chosen: A)
- **A. Distractor = a real crossing B of the same sequence, played at rate r** (chosen). One formula covers opposite
  direction (r = 1), same direction at another pace (real walk/run pairs), and a standing person (r = 0: one frame of B held).
  B's fragments are already behind the real foliage, so no depth map is needed.
- B. Paste a clean, unoccluded person frame and mask it with a depth/occluder map: NFO has no depth map; rejected.
- C. Synthetic GPJATK people over NFO: not NFO-derived, appearance gap; rejected.

## Compositor (`benchmark/nfo_vos/overlay/compose.py`)
Target crossing A (frames a_t, warm-up median E_A), distractor crossing B (frames b_s, median E_B), same sequence.
s(t) = s₀ + r·t (rounded; r = 0 holds frame s₀). Where s(t) lies outside B's crossing, nothing is pasted.

  X_t = A_t + Π_t · (b_{s(t)} − E_B + E_A − A_t)          (B in front of A)

Π_t = G_B(t) · 𝟙[box_B(s(t)) dilated 10%], G_B = σ(z − max(3, q90 z)), z = robust z-score of |b_s − E_B| (the gate of
`integral_image.py`). The box restriction stops the adaptive gate from pasting noise far from B. The term E_A − E_B
transfers B's change onto A's lighting.
s₀: moving B: the B and A box centres coincide at A's middle frame. Standing B: the B frame whose centre is closest to A's
centre at A's middle frame. Seq1 only: 32 opposite and 24 same-direction ordered pairs, 8 standing (one per A; B = the first crossing of the other direction).
Output per case: frames X, A's GT boxes (target), B's boxes at s(t) (distractor), a montage in `images/benchmark/overlay/`.

## The test (`benchmark/nfo_vos/overlay/screen.py`, laptop, seq1 only)
(a) Current kernel tracker (`tracker.feat_maps` + `kernel_track`, E_A, t0 GT box of A) on X. Switch: from some frame on,
the tracker centre is nearer B's centre than A's for ≥ 5 consecutive frames. Report the switch rate per distractor type, and
the median centre error in box heights.
(b) Velocity separation with GT boxes as candidate masks m ∈ {box_A, box_B}, x-velocities v ∈ [−20, 20] px/frame step 1:
V(m, v) = Σ_{x∈m} Σ_{k=1..6} w_k G_{t−k}(x − vk) (X_{t−k}(x − vk) − C_v(x))², w_k ∝ exp(−k/3.5), C_v the G-weighted mean of the aligned X; v̂(m) = argmin_v V.
Report: fraction of frames with |v̂_A − v_A| < |v̂_A − v_B| (v from GT boxes), overall and in the frames where the boxes
overlap. Decision rule: (a) shows where the tracker breaks; if (b) does not separate the velocities with GT masks,
the layered idea is dead (predicted masks will not do better).

## Left to the builder
File-level structure, the switch-detection details, the montage layout. Tests: X == A where nothing is pasted; with B = A
and r = 1, X == A up to the lighting term.
