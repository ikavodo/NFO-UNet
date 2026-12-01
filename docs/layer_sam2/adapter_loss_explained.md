# How the Layer-SAM adapter is trained: the loss, explained

*2026-12-01. Code: `benchmark/nfo_vos/adapter/fusion_adapter.py` (`loss_fn`, `am_loss`) and `adapter/fusion_data.py`
(`loss_weights`, `hidden_recoverable`). The worked numbers are computed from these formulas, not taken from training logs.*

---

## 0. The setting in one paragraph

The adapter looks at a video frame and paints a **mask**: a 256 × 256 grid in which every cell gets a number
p between 0 and 1, "how sure am I that this cell shows the person". A **loss** is a single number that says how bad that
mask is. Training nudges the adapter's weights to make the number smaller, 200 times, on a fresh training clip each time.

We train on **synthetic** clips: a real walking person (GPJATK) with computer-generated foliage pasted in front. Because we
pasted the leaves ourselves, we know the correct answer exactly, cell by cell. Real NFO footage has no such answer.

## 1. Four kinds of cells

Every cell of a training frame is one of these:

| kind | what it is | in the code |
|---|---|---|
| **visible person** | the person, not covered by a leaf | V (visible mask) |
| **background** | no person; this includes the gaps between leaves you can see through | outside S |
| **hidden person, near** | person behind a leaf, within 8 px of a visible piece of the person | S ∧ ¬V, close to V |
| **hidden person, far** | person behind a leaf, far from any visible piece | S ∧ ¬V, far from V |

S is the **full-body (amodal) mask**: everything that is person, visible or not. V ⊂ S.

The adapter is asked to paint the **visible** person (V). That is what the hand-labelled frames contain, and what the
recognition metric feeds to the detector.

## 2. How much each cell counts: the weight map W

Not every mistake is equally bad, so each cell gets a weight (`loss_weights`, `fusion_data.py:87-98`):

| kind | weight | why |
|---|---|---|
| visible person | **1** | the thing we want; missing it is a real error |
| background (incl. gaps between leaves) | **1** | painting a leaf gap as "person" is a leak, a real error |
| hidden person, near | **0** | a human labeller drawing the visible person fills small gaps between fragments; whether a cell 3 px behind a twig is "visible" is a matter of convention, so we don't punish either answer |
| hidden person, far | **0.3** | painting a large hidden region as "person" is mildly wrong for a visible-person mask, but it is still the person, not background, so it is punished less than a leak |

Why not one uniform weight: the previous version (v3.3) had the same α and overlap term as today but no such map, and on seq1
its recall still fell from 0.76 to 0.67 by step 200. One global price per error cannot be lenient behind foliage and strict on
background at the same time; the map sets the price per cell (code comment, `fusion_adapter.py:153-154`).

## 3. Term 1: the per-cell error ("focal loss")

**Plain idea.** Go through every cell, ask "how wrong is p here?", and average.

The standard per-cell error is the log loss (binary cross-entropy): for a person cell it is −ln p, for a background cell
−ln(1 − p). The focal loss (Lin et al., ICCV 2017, arXiv 1708.02002) multiplies it by two factors:

```
person cell (y = 1):      ℓ = −α · (1 − p)^γ · ln p              α = 0.67, γ = 2
background cell (y = 0):  ℓ = −(1 − α) · p^γ · ln(1 − p)
focal_W = Σ W · ℓ  /  Σ W                (weighted average over the 65,536 cells of one frame)
```

(`fusion_adapter.py:160`, torchvision's `sigmoid_focal_loss`. At the person's outline y is the fraction of the cell the person
covers, so it can be between 0 and 1.)

**Factor 1, (1 − p)^γ: stop caring about cells that are already right.** A frame is mostly easy background. With plain log
loss, thousands of "already correct" cells each contribute a little and together drown out the few cells that matter.

| cell | p | plain log loss | focal loss |
|---|---|---|---|
| person, confidently right | 0.9 | 0.105 | **0.0007** |
| person, confidently wrong | 0.1 | 2.303 | **1.250** |
| background, confidently right | 0.1 | 0.105 | **0.0003** |
| background, confidently wrong | 0.9 | 2.303 | **0.616** |

A correct cell now costs about 150× less than under log loss; a wrong cell still costs a lot. So training spends its effort
on the mistakes.

**Factor 2, α = 0.67: a missed person cell costs twice an extra background cell** (1.250 vs 0.616 above; 0.67 / 0.33 ≈ 2).
Under foliage the person is a scatter of small fragments. An earlier version (v3.2, α = 0.25: a miss cost only 0.38× a false
alarm) was biased towards clean, incomplete masks (code comment, `fusion_adapter.py:153`).

**Blind spot of this term.** It looks at cells one by one. It does not know that 100 wrong cells on a 300-cell person are a
disaster, while 100 wrong cells on a 3,000-cell person are minor. That is what term 2 is for.

## 4. Term 2: the whole-mask overlap ("Focal Tversky loss")

**Plain idea.** Compare the painted mask to the true mask as two shapes, and score their overlap.

Count, over the whole frame:

```
TP = Σ p · V              person cells painted as person     (hits)
FN = Σ (1 − p) · V        person cells missed                 (misses)
FP = Σ W · p · (1 − V)    non-person cells painted as person  (false alarms; weighted by W)

TI = (TP + 1) / (TP + 0.3 · FP + 0.7 · FN + 1)      overlap score, 1 = perfect, 0 = no overlap
FT = (1 − TI)^0.75                                    the loss
```

(`fusion_adapter.py:158-159`; Tversky index, Focal Tversky loss of Abraham & Khan, ISBI 2019, arXiv 1810.07842. The "+1" only
avoids dividing by zero on an empty frame.)

- With 0.5 / 0.5 instead of 0.3 / 0.7 this is the familiar Dice score. **0.7 on misses vs 0.3 on false alarms** means a
  miss counts more than twice as much as a false alarm, the same leaning as α in term 1, now at the level of the whole shape.
- Because FP carries W, false alarms on "hidden, near" cells are free and on "hidden, far" cells cost 0.3: the same
  rules as in §2.
- Because every count is relative to the person's own size, a small person and a large person are judged on the same scale.

**Worked example**, a person of 1,000 cells:

| painted mask | TP | FN | FP | TI | loss FT |
|---|---|---|---|---|---|
| perfect | 1,000 | 0 | 0 | 1.000 | 0.000 |
| all of the person + 300 extra cells | 1,000 | 0 | 300 | 0.918 | **0.154** |
| 800 of the person + 100 extra | 800 | 200 | 100 | 0.825 | 0.271 |
| 700 of the person, nothing extra | 700 | 300 | 0 | 0.769 | **0.333** |

The loss prefers "a bit too much" (0.154) to "clean but missing 30%" (0.333). That is the intended bias: a fragment of the
person that is missed is lost to everything downstream, while a slight overshoot costs little.

## 5. The main loss: both terms together

```
L_modal = mean over the frames of the clip of  [ 20 · focal_W + FT ]
```

(`fusion_adapter.py:161`; up to 32 frames per training clip.)

- Term 1 gets every cell right locally; term 2 gets the shape right as a whole. Each covers the other's blind spot.
- **The factor 20** is a scale balance. focal_W is an average over 65,536 cells, most of them nearly zero, so it is a small
  number; FT is between 0 and 1. The 20 brings them to a comparable size. It was tuned, not derived.

## 6. The extra term for this run: the amodal side task

**The problem it addresses.** The adapter receives, besides the current frame, an **integral image**: the last 6 frames,
shifted to line up with the person's current position and blended. Where a leaf now covers the person, an earlier frame
may have seen that body part. That is the information the adapter is supposed to use.

But look at the main loss: hidden cells have weight 0 or 0.3, and their correct answer there is "not visible". **Nothing in
L_modal rewards knowing that a person is behind the leaf.** So nothing forces the adapter to read the integral image.

**The side task.** A small extra head (`AmHead`, two conv layers, `fusion_adapter.py:176-185`) reads the adapter's internal
features and paints the **full body** S, including hidden parts. It is graded only where the answer can actually be known:

| kind | target | weight | why |
|---|---|---|---|
| background | 0 | **1** | painting background as person is wrong in any mask |
| hidden now, **seen in one of the last 6 frames** (Ω) | 1 | **1** | the integral image shows this part: the adapter can know it |
| hidden now, never seen in the last 6 frames | 1 | **0** | nothing in the input shows it; demanding it would teach guessing |
| visible person | 1 | **0** | already handled by the main loss |

```
Ω   = hidden now (S ∧ ¬V) and visible in ≥ 1 of the 6 aligned past frames      (hidden_recoverable, fusion_data.py:151)
W_a = 1 on background and on Ω, 0 elsewhere
L_am = 20 · focal_Wa + FT        the same formula as §3–5, with target S and weights W_a   (am_loss, fusion_adapter.py:187)

L_total = L_modal + 1 · L_am     (L_am is skipped when Ω has fewer than 50 cells, e.g. when no history is given)
```

**Why it makes sense.** On an Ω cell the current frame shows a leaf. The only inputs that say "person here" are the integral
image and, more weakly, the shape of the visible parts nearby. So the side task can only be solved well by reading the history.
The head sits on the same internal features that produce the adapter's corrections to SAM2. Training those features to
carry "where the hidden body is" is the intended route by which the integral image ends up shaping the real mask.

**After training the head is thrown away.** It costs nothing at inference. The checkpoint holds only the adapter.

**Analogy.** A student is graded on an essay (the visible mask). We add an ungraded side quiz whose questions can only be
answered by reading one chapter (the history). Studying for the quiz makes them read the chapter. Whether that improves the
essay is not guaranteed, which is why we measure the essay.

## 7. What is not clean (read before trusting the numbers)

1. **The weights don't reach the hit / miss counts of term 2.** In §4 only FP carries the weights; TP and FN count every
   target cell. In the main loss that is harmless: the target is V, whose weight is 1 anyway. **In the side task it is not:**
   FN counts all of S, so term 2 also asks for the never-seen hidden parts and the visible parts, which §6's table says to ignore.
   That part of the side task can be solved by guessing the body shape without any history. It dilutes, but does not cancel,
   the pressure to read the integral image. Kept as is in this run because it is exactly the code that was tested before
   (findings §10.x 24); changing it would be a second change at once.
2. **The main loss and the box metric pull in different directions.** Box AUC compares the mask's bounding box with a
   full-body box, so painting hidden body parts helps it. The main loss mildly punishes that (weight 0.3, §2). The masks
   do it anyway: on synthetic validation clips about 70% of the adapter's false alarms are hidden body parts (findings §10.x item 2). This follows from
   choosing one mask for both metrics; it is not a bug.
3. **The side task changes the real mask only indirectly.** In the one-pass model it changed recognition by +0.023 and box
   AUC by −0.011 (seq1, one seed, findings §10.x 24). Whether it helps this adapter is what the run measures.
4. **Two numbers are conventions, not derivations:** the factor 20 (§5) and the side-task weight 1 (§6).
5. **About 5% of training frames get no history** (the integral image replaced by the empty scene), so the adapter also
   learns to work on the first frames of a clip. On those frames Ω is empty and only the main loss applies.

## 8. Summary

| piece | what it measures | its job |
|---|---|---|
| W | how much each cell counts | leaks fully, labeller-ambiguous cells not at all, hidden parts mildly |
| focal (×20) | per-cell error | ignore easy cells, focus on mistakes, missed person ≈ 2× false alarm |
| Focal Tversky | whole-shape overlap | judge small and large people alike, prefer slight overshoot to misses |
| amodal side task (×1, training only) | full-body mask where history can know it | make the adapter read the integral image |
