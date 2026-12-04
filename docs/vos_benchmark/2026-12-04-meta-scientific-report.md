# Meta-scientific report, 2026-12-04: what the NFO / Layer-SAM evidence supports before the Dec 21 feedback

Scope: the held-out NFO results (findings §4, fullpass protocol), findings §10.x items 23–35, the PanAf SAM2 occlusion gap
(`../PanAf20K`, `panaf/sam2_gap.py`), the ape thread and today's overlay thread. All NFO numbers are held-out seq2–4 (24
whole crossings), 3 seeds where stated, paired crossing bootstrap 95% CIs, unless marked otherwise.

## 1. Hypothesis ledger

| # | Hypothesis | Method | Outcome | Verdict |
|---|---|---|---|---|
| H1 | Layer-SAM (frozen SAM2.1 b+ image predictor + 730k adapter + pixel integral C, two encoder passes) beats SAM2 video (B0) and SAMURAI (T1) on held-out NFO | 3 seeds, fullpass, job 1953256 / 2067468 | box AUC 0.717 / 0.724 / 0.718 vs 0.611 / 0.615 (Δ vs T1 +0.10, CI > 0); hand J 0.770 / 0.771 / 0.763 vs 0.747 / 0.741 (+0.02 to +0.03, CI > 0); recognition conf 0.689–0.698 vs 0.687 (on par, CI ∋ 0) | CONFIRMED for box AUC and J; recognition on par |
| H2 | The integral C contributes (removed at inference) | `-noC` arms | box +0.018 / +0.032 / +0.037, recognition +0.011 / +0.022 / +0.023 | CONFIRMED, but a perturbation of a trained net |
| H3 | C contributes after retraining without it (one-variable control: C := B, a := 0 in training and test) | `NOC_TRAIN=1`, items 31 | box +0.017 / +0.030 / +0.028 (all CI > 0); hand J +0.005 (n.s.) / +0.012 / +0.019; recognition −0.003 (n.s.) / +0.013 / +0.028 | CONFIRMED for box AUC; 2 of 3 seeds for J and recognition |
| H4 | The empty-scene change-map tracker, re-prompting SAM2 every frame, is itself a large gain | arms `trk` (no memory), `b0trk` (memory + tracker prompts) | box AUC trk 0.680, b0trk 0.694 vs T1 0.615; recognition trk 0.617, b0trk 0.646 (below T1 0.687); b0trk − trk hand J +0.060 | CONFIRMED for localisation; tracker prompts alone hurt recognition |
| H5 | A one-pass feature integral replaces the pixel integral at lower cost | items 23, 26, 27 | best one-pass (featbigpft, 1 seed) box 0.710 vs 0.717, recognition reliance n.s.; tied light integral −0.058 box | REFUTED as a replacement (closest: −0.007 box, one seed) |
| H6 | A training-only amodal head makes the reader use C and raises recognition | items 24, 29 (pixel, 3 seeds) | recognition +0.028 [0.020, 0.036], box −0.033 [−0.038, −0.028]; hand P +0.023, R −0.034, J −0.007 n.s. | REFUTED vs its pre-registered bar: a precision/recall operating-point trade, not a better mask |
| H7 | g (amodal head on the frozen adapter) helps | item 32, seq1 8 crossings | g − pf +0.025, carried by one crossing (+0.309); other 7: median −0.011 | INCONCLUSIVE, parked |
| H8 | The student-branch simplifications (no motion model, sequence-median empty scene) cost nothing | item 28, 32 clips | box Δ +0.001 [−0.003, 0.005] | CONFIRMED (harmless) |
| H9 | SAM3 (text 'person' only) is a strong deployment baseline on NFO | item 33 | box 0.551, J 0.693, recognition 0.691; whole frames empty (e.g. 37/46) | REFUTED: below SAMURAI on box |
| H10 | Layer-SAM beats SAM3 given the same t0 box + point | item 33, `sam3box` | box +0.064 / +0.070 / +0.064 (CI > 0), J +0.022 / +0.023 / +0.016 (seed 2 n.s.), **recognition −0.039 / −0.032 / −0.030 (CI < 0)**; SAM3box recognition 0.728 | CONFIRMED for localisation; REFUTED for recognition |
| H11 | Real fragmented occlusion hurts SAM2 on wildlife (headroom exists outside NFO) | PanAf `sam2_gap.py`, 222 videos, GT-mask prompt | J clear / partial / occluded 0.926 / 0.879 / 0.742, occluded − clear −0.184 [−0.222, −0.147]; MegaDetector drop −0.264 | CONFIRMED (measurement, no Layer-SAM run) |
| H12 | The kernel tracker transfers to planted-occlusion ape clips | ape val, 6 clips | lost on 5/6 (median error 0.17–4.22 box heights): second ape, scale change, IR | REFUTED |
| H13 | The kernel tracker keeps identity with one distractor (overlaid NFO crossings) | item 34, seq1, 56 cases | ends on the distractor in 79% (opposite), 86% (standing), 33% (same direction); alone 0.09 box-height error | REFUTED |
| H14 | A SAMURAI-style motion prior fixes H13 | item 35, α 0 / 0.25 / 0.5 | opposite 75 / 64 / 54%, standing 86 / 86 / 57%; α 0.5 breaks single-person tracking (0.87) | REFUTED |
| H15 | Stack-consistency velocity estimates separate two motions | item 34 (b) | fails on a single person (v̂ ≈ 0, median error 4.5 px/frame) | INSTRUMENT INVALID, not a result |

Qualitative-only items: none of the verdicts above rests on a visual impression; the montages were for the user's
judgement of the compositor only.

## 2. Cross-hypothesis synthesis

The controlled contrasts line up along one axis, **use of the static camera's empty scene**:

- SAMURAI / SAM2 video / SAM3 (memory of their own past masks, no empty scene): box AUC 0.611–0.654.
- + the empty-scene change-map tracker re-prompting every frame (H4): 0.680–0.694. This is the largest single step
  (+0.07 over SAMURAI).
- + adapter training with the empty scene but no history (H3 control): ≈ 0.695.
- + the motion-aligned, change-gated integral of past frames (H1, H3): 0.717–0.724. The H3 control holds the empty
  scene B fixed in both arms, so this last +0.017 to +0.030 is the temporal history itself.

Recognition does not follow the same axis: the tracker alone lowers it (0.617), the adapter recovers it (≈ 0.68–0.69), the
integral adds +0.01–0.03 on 2 of 3 seeds, and SAM3 with the same prompt is higher (0.728). Every attempt to push
recognition through the integral (H6, H7) moved the precision/recall operating point instead.

Contrastive claim:

> Promptable video segmenters (SAM2, SAMURAI, SAM 3) carry the target with an appearance memory built from their own
> past masks. Under fragmented foliage occlusion with a static camera, those masks are mostly fragments and foliage, and
> the trackers mislocalise the person (box AUC 0.61–0.65 on held-out NFO). The static camera provides an empty scene that
> they do not use. Referencing each frame to it (a change-map tracker) and integrating the motion-aligned changed pixels
> of recent frames into a frozen SAM2 through a small adapter restores localisation: +0.10 box AUC over SAMURAI and
> +0.065 over SAM 3 with the same prompt, 3 seeds; the temporal integral contributes +0.017 to +0.030 of that beyond a
> retrained no-history control. It does not improve recognition beyond adapter training, and its single-target tracker
> loses identity to a crossing or standing second person in most cases.

## 3. Stress test

- **Strongest alternative explanation:** "the gain is per-frame re-prompting from a background-subtraction tracker, not
  the integral". Partly true and must be stated: the tracker gives ≈ 2/3 of the box gain over SAMURAI (H4). The
  integral's own share is isolated by the retrained no-C control (H3), which keeps tracker, empty scene, adapter and
  training fixed. So the claim survives in its two-part form (empty-scene tracker + temporal integral), not as
  "the integral does it all".
- **Unequal information:** all arms in the table get the same t0 box + point (B0, T1, SAM3box, trk, Layer-SAM); SAM3-text
  gets less and is labelled deployment-realistic. Layer-SAM also gets the empty scene: that is the assumption (static
  camera), and it must be stated as the method's requirement, not hidden.
- **Metric blind spot:** recognition conf rewards mask precision (H6 answer); box AUC is against amodal GT boxes, which
  favours fuller masks. Hand J (18 crossings) is the neutral visible-mask metric; Layer-SAM's J lead over SAM3box is small
  (+0.02, seed 2 n.s.).
- **Kill criterion for the claim:** SAM3 (or SAM2 video) given *our tracker's per-frame prompts* reaching Layer-SAM's box
  AUC would reduce the contribution to "the empty-scene tracker", making the adapter + integral an SAM2-specific patch.
  (For SAM2 this is b0trk: 0.694 vs 0.717–0.724, so the integral survives for SAM2; for SAM3 it is untested.)
- **Right control:** done (retrained no-C, B0, T1, SAM3 equal information). Missing: matched runtime of all methods on one
  GPU (61 ms/frame laptop vs SAM3 168 ms/frame A40/RTX 5000 are not comparable).
- **Novelty:** not checked in this report. The ancestors are known (Airborne Optical Sectioning: arXiv 2111.06959,
  2207.13344; SAM-Adapter; SAMURAI; SatSAM2 for motion priors). Whether "empty-scene-referenced temporal integral into a
  frozen SAM2" is published needs a targeted search before writing; recommended: one `research-companion:idea-critic`
  pass on the claim above (costs one agent; ask first).
- **Scope:** one scene type (NFO, 4 sequences, static camera, one person per crossing), 24 held-out crossings. Nothing
  shown on a second dataset; the PanAf gap (H11) is motivation, not a Layer-SAM result.

## 4. Publishability and the path to Dec 21

**Nugget:** a static camera's empty scene is information that memory-based promptable segmenters ignore; a change-map
tracker plus a motion-aligned temporal integral, injected into a frozen SAM2 by a 0.7M-parameter adapter, fixes their
localisation under fragmented foliage occlusion (+0.10 box AUC over SAMURAI, +0.065 over SAM 3).

**What is already enough for a credible feedback draft (exists):** main table (B0, T1, SAM3-text, SAM3-box, trk, b0trk,
Layer-SAM × 3, retrained no-C × 3, -noC × 3); component decomposition (§2); motivation numbers (NFO baselines, PanAf
−0.184); limitations with numbers (recognition vs SAM3, distractor switches 79–86%, static-camera assumption).

**Missing and cheap (do before Dec 21):**
1. One matched timing job: B0, SAMURAI, SAM3box, Layer-SAM on the same GPU, same clips (ms/frame, peak memory, params).
   The cost argument against SAM 3 (848M parameters) rests on it.
2. Novelty pass on the claim (idea-critic, with the user's OK).
3. The paper's figures from existing masks (one qualitative strip per method, the decomposition bar chart).

**Off-track for Dec 21 (park, do not delete):**
- Ape training and Layer-SAM on PanAf: blocked by the tracker (H12); the PanAf gap stays as motivation only.
- Multi-object tracking (Hungarian over feature-map blobs) for distractors: it is the bridge to apes and the core of the
  method's main limitation, but it is new method development; for Dec 21 the overlay result is a limitation paragraph.
- One-pass feature integral, amodal heads, g: closed or parked by their own bars.
- The streamer repo: separate project.

**Not supported, do not claim:** recognition gains over the strongest baseline; robustness to multiple people;
generalisation beyond NFO; any speed advantage until the matched timing exists.
