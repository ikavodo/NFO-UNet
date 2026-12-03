# The training loss of the Layer-SAM adapter

*Rewritten 2026-12-03. Code: `benchmark/nfo_vos/adapter/fusion_adapter.py` (`loss_fn`, `am_loss`),
`benchmark/nfo_vos/adapter/fusion_data.py` (`loss_weights`, `hidden_recoverable`). Sections 1–4 are the loss of the current
adapter (`pf`). Section 5 is the amodal auxiliary loss, tested on NFO.*

---

## 1. Output and labels

SAM2's mask decoder (frozen) turns the adapted image features into one logit $z_c$ per cell $c$ of a 256 × 256 grid over
the frame. The prediction for cell $c$ is

$$
p_c = \sigma(z_c) \in (0, 1),
$$

the predicted probability that cell $c$ shows the **visible** person.

Training clips are composites: a real filmed person with synthetic foliage pasted in front. Because we make the composite,
every cell has two exact labels (fractional on outlines after resampling to the grid):

- $S_c$: the person occupies cell $c$, covered or not (full-body, or *amodal*, mask);
- $V_c$: the person occupies cell $c$ and no leaf covers it (visible mask). Always $V_c \le S_c$.

The target is $y_c = V_c$. A cell with $S_c = 1$ and $V_c = 0$ is a **hidden person** cell. We write $N_V$ for the size of the
visible person:

$$
N_V = \sum_c V_c .
$$

## 2. Cell weights $W$

Each cell gets a weight $W_c$, computed from $S$ and $V$. It is used only in the loss, never as an input.

| cell | weight | reason |
|---|---|---|
| visible person, or background | 1 | a miss or a leak is an error |
| hidden person within 8 px of a visible fragment | 0 | ambiguous: ignored (void band) |
| hidden person farther away | 0.3 | wrong for a visible mask, but less wrong than background |

**Why a void band.** Whether a cell between two visible fragments, a few pixels behind a twig, is "visible" has no reliable
answer: the hand labels that score the method fill such gaps, and they carry an explicit void class on seq2–4. Segmentation
benchmarks treat label ambiguity the same way: PASCAL VOC marks a band around object borders as void and excludes it from
scoring; panoptic segmentation leaves void pixels unevaluated (Kirillov et al., CVPR 2019, arXiv 1801.00868). The radius,
8 native pixels, is about 2.6 cells of the output grid at 800 px frame width (8 / (800/256)), so the band covers gaps of a
few mask cells. It is a convention, not tuned. The far weight 0.3 is also a convention.

## 3. The loss

Per frame $t$ of a clip of $T$ frames:

$$
\mathcal{L} = \frac{1}{T}\sum_{t=1}^{T}\Big(20\,\mathcal{L}_{\mathrm{cell}}(t) + \mathcal{L}_{\mathrm{region}}(t)\Big)
$$

### Per-cell term: focal loss (Lin et al., ICCV 2017, arXiv 1708.02002)

$$
\ell_c =
\begin{cases}
-\,\alpha\,(1-p_c)^{\gamma}\,\ln p_c & \text{if } y_c = 1\\[4pt]
-\,(1-\alpha)\,p_c^{\gamma}\,\ln(1-p_c) & \text{if } y_c = 0
\end{cases}
\qquad\qquad
\mathcal{L}_{\mathrm{cell}} = \frac{\sum_c W_c\,\ell_c}{\sum_c W_c}
$$

with $\alpha = 0.67$ and $\gamma = 2$. Without $\alpha$ and the power factor this is binary cross-entropy. The power factor
removes the cost of cells that are already right, so the many easy background cells do not dominate. $\alpha$ makes a
missed person cell cost about twice a false person cell, since $\alpha / (1-\alpha) \approx 2$.

### Region term: Focal Tversky (Abraham & Khan, ISBI 2019, arXiv 1810.07842)

Soft counts over the frame:

$$
\mathrm{TP} = \sum_c p_c\,y_c
\qquad
\mathrm{FN} = \sum_c (1-p_c)\,y_c
\qquad
\mathrm{FP} = \sum_c W_c\,p_c\,(1-y_c)
$$

TP is the person mass painted, FN the person mass missed, FP the non-person mass painted (weighted by $W$). Then

$$
\mathrm{TI} = \frac{\mathrm{TP} + 1}{D},
\qquad
D = \mathrm{TP} + a\,\mathrm{FP} + b\,\mathrm{FN} + 1,
\qquad
\mathcal{L}_{\mathrm{region}} = (1 - \mathrm{TI})^{\beta}
$$

with $a = 0.3$, $b = 0.7$, $\beta = 0.75$. TI is a weighted overlap (it is the Dice coefficient when $a = b = 0.5$). The
$+1$ keeps it defined on frames without a person.

### Why two terms: they push each cell with different strengths

Differentiate each term with respect to one cell's prediction (derived).

**Per-cell term.** The push on a cell is set by the frame, not by the person:

$$
\frac{\partial \mathcal{L}_{\mathrm{cell}}}{\partial p_c} \;\propto\; \frac{W_c}{\sum_{c'} W_{c'}}
$$

**Region term.** For a person cell and for a non-person cell:

$$
\frac{\partial\,\mathrm{TI}}{\partial p_c} = \frac{a\,\mathrm{FP} + b\,\mathrm{FN} + b\,(\mathrm{TP}+1)}{D^2}
\qquad\qquad
\frac{\partial\,\mathrm{TI}}{\partial p_c} = -\,\frac{a\,W_c\,(\mathrm{TP}+1)}{D^2}
$$

Near a good mask, FP and FN are close to 0 and $D \approx N_V$, so these become

$$
\frac{\partial\,\mathrm{TI}}{\partial p_c} \approx \frac{b}{N_V}
\qquad\qquad
\frac{\partial\,\mathrm{TI}}{\partial p_c} \approx -\,\frac{a\,W_c}{N_V}
$$

The push on a cell scales with **one over the size of the visible person**. The outer power adds the factor
$\beta\,(1-\mathrm{TI})^{\beta-1}$, which grows as TI approaches 1 (because $\beta < 1$), so a nearly right mask keeps a
usable gradient.

So the per-cell term treats every frame alike, and the region term treats every *person* alike: a person reduced to a few
fragments by foliage receives the same total push as a fully visible one. The other difference: the per-cell term gives each
cell its own target, independent of the rest of the mask, while the region term's push on a cell depends on the whole mask
(through TP, FP, FN).

This compound is standard. SAM's own mask decoder, which we keep frozen, was trained with focal + Dice at a **20 : 1 ratio**
(Kirillov et al., ICCV 2023, arXiv 2304.02643, supplementary); our factor 20 equals that ratio. A benchmark of 20 segmentation
losses found no single loss best everywhere and compound losses the most robust (Ma et al., Medical Image Analysis 2021,
arXiv 2005.13449).

### $\alpha$ and $(a, b)$ express one preference twice

Both say "a miss costs about twice a false alarm": per cell $\alpha/(1-\alpha) = 2.0$, per region $b/a = 2.3$. The reason is
specific to foliage: the visible person is many small fragments, and a symmetric loss lets the model drop them, which no
later stage can undo (the asymmetry was chosen on recall measured on seq1). The two parameters are not independent choices.
The **Unified Focal loss** (Yeung et al., CMIG 2022, arXiv 2102.04525) writes both terms with one shared asymmetry parameter,
which would be the cleaner parameterisation.

### Imperfections

- $W$ enters the region term only through FP. The clean form weights all three counts. It equals the current form wherever
  the visible cells have weight 1, i.e. everywhere except on resampled outline cells (from section 2), so the change is small.
- Not tuned: the factor 20, the 8 px radius, 0.3, $\alpha$, $\gamma$, $a$, $b$, $\beta$. They are defaults from the cited
  papers or the winner of a comparison of three loss versions on seq1.

## 4. One mask for two scores

The detection score (box AUC) compares the box around the mask with a box drawn around the whole person, hidden parts
included. It rewards painting hidden cells, which the weight 0.3 mildly discourages. This is a property of scoring one
visible mask with an amodal box, not of the loss.

## 5. The amodal auxiliary loss

**Motivation.** In $\mathcal{L}$, hidden cells have target 0 and weight 0 or 0.3. No term's optimum depends on *where the
hidden person is*, so nothing rewards extracting that from the integral image (the motion-aligned blend of the 6 previous
frames that the adapter receives as a second input).

**Recoverable hidden cells.** Let $\tilde V^{(k)}$ be the visible mask of frame $t-k$, warped onto frame $t$ with the
tracker's motion estimate, for $k = 1, \dots, 6$. Then

$$
\Omega_c = S_c\,(1 - V_c)\,\max_{k = 1, \dots, 6} \tilde V^{(k)}_c
$$

marks the cells that are hidden now but were visible in a frame the integral image blends: the hidden cells **whose answer
is in the input**. On those cells the current frame shows a leaf, so getting them right requires the integral image. Hidden
cells never seen in the 6 frames are left out (the inputs cannot answer them). Widening $\Omega$ by dilation would add such
cells; that is only defensible up to the warp's alignment error.

**Loss.** A small head $g$ (two conv layers) reads the adapter's intermediate features and predicts $S$. It is trained with
the same loss form as section 3, target $y_c = S_c$, and weights

$$
W^{\mathrm{am}}_c = (1 - S_c) + \Omega_c ,
\qquad\qquad
\mathcal{L}_{\mathrm{total}} = \mathcal{L} + \mathcal{L}^{\mathrm{am}} .
$$

**Why a separate head, not one loss on one output.** On a cell in $\Omega$ the visible target is 0 and the amodal target is
1; one output cannot satisfy both. The two targets need two outputs, as in layered occluder/occludee prediction (BCNet,
arXiv 2103.12340).

**What $g$ predicts, and whether to keep it.** $g$ is graded on background (target 0) and on $\Omega$ (target 1). Its output
is therefore an amodal mask, sharpest on the hidden parts seen recently (the FN count of its region term also asks for the
rest of the full body). That is the quantity the
detection score's amodal box measures. The current code discards $g$ (the pixel checkpoint stores only the adapter), so
using it requires saving it and retraining. Using it means two outputs: the visible mask for segmentation and recognition,
the box of $g$'s mask for detection. Its accuracy has not been measured.

**Result on NFO (findings §10.x 29, held-out seq2–4, 3 seeds, paired crossing bootstrap).** On the human visible-part labels:
precision +0.023 [+0.009, +0.039], recall −0.034 [−0.047, −0.024], J −0.008 [−0.021, +0.008] (18 crossings). The masks are
tighter, J is unchanged within the CI. Recognition +0.028 [+0.020, +0.036], box AUC (amodal box) −0.033 [−0.038, −0.028].
It failed the pre-registered box AUC bar on NFO. It stays a candidate for the ape experiment, where the GT is a visible mask.
