# The training loss of the Layer-SAM adapter

*Rewritten 2026-12-03. Code: `benchmark/nfo_vos/adapter/fusion_adapter.py` (`loss_fn`, `am_loss`),
`benchmark/nfo_vos/adapter/fusion_data.py` (`loss_weights`, `hidden_recoverable`). Sections 1–4 are the loss of the current
adapter (`pf`). Section 5 is a variant that was tested and closed.*

---

## 1. Output and labels

SAM2's mask decoder (frozen) turns the adapted image features into one **logit** $z_c$ per cell $c$ of a $256 \times 256$
grid over the frame. The model's prediction for cell $c$ is

$$p_c = \sigma(z_c) \in (0, 1),$$

the predicted probability that cell $c$ shows the **visible** person. The loss compares $p$ with labels, one frame at a time.

Training clips are composites: a real filmed person with synthetic foliage pasted in front. Because the composite is made by
us, every cell has two exact labels, resampled to the grid (fractional on outlines):

- $S_c \in [0,1]$: the person occupies cell $c$, covered or not (full-body or *amodal* mask);
- $V_c \in [0,1]$: the person occupies cell $c$ and no leaf covers it (visible mask), $V \le S$.

The target is $y_c = V_c$. Cells with $S_c = 1, V_c = 0$ are **hidden person**.

## 2. Cell weights $W$

Each cell gets a weight $W_c$, computed from $S$ and $V$ (training labels only, never an input to the model):

| cell | $W_c$ | reason |
|---|---|---|
| visible person, background | 1 | a miss or a leak is an error |
| hidden person within 8 px of a visible fragment | 0 | ambiguous: ignored (void band) |
| hidden person farther away | 0.3 | wrong for a visible mask, but less wrong than background |

**Why a void band.** Whether a cell between two visible fragments, a few pixels behind a twig, is "visible" has no reliable
answer: the hand labels that score the method fill such gaps, and they carry an explicit void class on seq2–4. Segmentation
benchmarks treat label ambiguity the same way: PASCAL VOC marks a band around object borders as void and excludes it from
scoring; panoptic segmentation leaves void pixels unevaluated (Kirillov et al., CVPR 2019, arXiv 1801.00868). The radius,
8 native pixels, is about 2.6 cells of the output grid at 800 px frame width (derived: $8 / (800/256)$), so the band covers
gaps of a few mask cells. It is a convention, not tuned. The far weight 0.3 is also a convention.

## 3. The loss

Per frame $t$ of a clip of $T$ frames:

$$
\mathcal{L} = \frac{1}{T}\sum_{t=1}^{T}\Big(20\,\mathcal{L}_{\text{cell}}(t) + \mathcal{L}_{\text{region}}(t)\Big)
$$

**Per-cell term (focal loss; Lin et al., ICCV 2017, arXiv 1708.02002).**

$$
\ell_c = \begin{cases} -\,\alpha\,(1-p_c)^{\gamma}\ln p_c & y_c = 1\\ -\,(1-\alpha)\,p_c^{\gamma}\ln(1-p_c) & y_c = 0\end{cases}
\qquad
\mathcal{L}_{\text{cell}} = \frac{\sum_c W_c\,\ell_c}{\sum_c W_c}
$$

with $\alpha = 0.67$, $\gamma = 2$. Without the factors $\alpha$ and $(1-p_c)^\gamma$ this is binary cross-entropy. The factor
$(1-p_c)^\gamma$ (or $p_c^\gamma$) removes the cost of cells that are already right, so the many easy background cells do
not dominate; $\alpha$ makes a missed person cell cost $\alpha/(1-\alpha) \approx 2$ times a false person cell.

**Region term (Focal Tversky; Abraham & Khan, ISBI 2019, arXiv 1810.07842).** With soft counts over the frame

$$
\text{TP} = \sum_c p_c\,y_c, \qquad \text{FN} = \sum_c (1-p_c)\,y_c, \qquad \text{FP} = \sum_c W_c\,p_c\,(1-y_c),
$$

(TP: person mass painted; FN: person mass missed; FP: non-person mass painted, weighted by $W$ of section 2)

$$
\text{TI} = \frac{\text{TP} + 1}{\text{TP} + a\,\text{FP} + b\,\text{FN} + 1}, \qquad
\mathcal{L}_{\text{region}} = (1 - \text{TI})^{\beta}
$$

with $a = 0.3$, $b = 0.7$, $\beta = 0.75$. TI is a weighted overlap (Dice when $a = b = 0.5$); $+1$ keeps it defined on frames
without a person.

### Why two terms: they push each cell with different strengths

Differentiate each term with respect to one cell's prediction (derived).

- **Per-cell term:** $\partial\mathcal{L}_{\text{cell}}/\partial p_c \propto W_c / \sum_{c'} W_{c'}$. The push on a cell is
  set by the frame size and does not depend on how large the person is.
- **Region term:** for a person cell,
  $\partial\,\text{TI}/\partial p_c = \big(a\,\text{FP} + b\,\text{FN} + b(\text{TP}+1)\big)/D^2$ with $D$ the denominator of TI;
  for a non-person cell, $\partial\,\text{TI}/\partial p_c = -\,a\,W_c\,(\text{TP}+1)/D^2$. Near a good mask
  ($\text{FP}, \text{FN} \approx 0$, $D \approx |V|$) these are $b/|V|$ and $-a\,W_c/|V|$: the push on a cell scales with
  **one over the size of the visible person** $|V|$. The outer power adds the factor $\beta(1-\text{TI})^{\beta-1}$, which grows
  as TI approaches 1 for $\beta < 1$, so a nearly right mask keeps a usable gradient.

So the per-cell term treats every frame alike, and the region term treats every *person* alike: a person reduced to a few
fragments by foliage receives the same total push as a fully visible one. The other difference: the per-cell term gives each
cell its own target, independent of the rest of the mask, while the region term's push on a cell depends on the whole mask
(through TP, FP, FN), e.g. a false cell costs more when the person is small.

This compound is standard. SAM's own mask decoder, which we keep frozen, was trained with focal + Dice at a **20 : 1 ratio**
(Kirillov et al., ICCV 2023, arXiv 2304.02643, supplementary); our factor 20 equals that ratio. A benchmark of 20 segmentation
losses found no single loss best everywhere and compound losses the most robust (Ma et al., Medical Image Analysis 2021,
arXiv 2005.13449).

### $\alpha$ and $(a, b)$ express one preference twice

Both say "a miss costs about twice a false alarm": $\alpha/(1-\alpha) = 2.0$ per cell, $b/a = 2.3$ per region. The reason is
specific to foliage: the visible person is many small fragments, and a symmetric loss lets the model drop them, which no
later stage can undo (the asymmetry was chosen on recall measured on seq1). The two parameters are not independent choices;
the **Unified Focal loss** (Yeung et al., CMIG 2022, arXiv 2102.04525) writes both terms with one shared asymmetry parameter,
which would be the cleaner parameterisation.

### Imperfections

- $W$ enters the region term only through FP. The clean form weights all three counts. It equals the current form wherever
  $W_c = 1$ on visible cells, i.e. everywhere except on resampled outline cells (derived from section 2), so the change is
  small for this loss.
- Not tuned: the factor 20, the 8 px radius, 0.3, $\alpha$, $\gamma$, $a$, $b$, $\beta$. Defaults from the cited papers or
  from a comparison of three loss versions on seq1.

## 4. One loss for two scores

The detection score (box AUC) compares the box around the mask with a box drawn around the whole person, hidden parts
included; it rewards painting hidden cells, which $W = 0.3$ mildly discourages. This is a property of scoring one visible
mask with an amodal box, not of the loss.

## 5. Tested and closed: an amodal auxiliary loss

**Motivation.** In $\mathcal{L}$, hidden cells have target 0 and weight 0 or 0.3. No term's optimum depends on *where the
hidden person is*, so nothing rewards extracting that from the integral image (the motion-aligned blend of the 6 previous
frames that the adapter receives as a second input).

**Loss.** A small head $g$ (two conv layers) reads the adapter's intermediate features and predicts $S$. It is trained with
the same loss form, target $y_c = S_c$ and weights

$$
W^{\text{am}}_c = (1 - S_c) + \Omega_c, \qquad
\Omega_c = S_c\,(1-V_c)\,\Big[\textstyle\bigvee_{k=1}^{6} \tilde V^{(t-k)}_c\Big],
$$

where $\tilde V^{(t-k)}$ is the visible mask of frame $t-k$ warped onto frame $t$ with the tracker's motion estimate. $\Omega$
marks the hidden cells **whose answer is in the input**: hidden now, visible in a frame the integral image blends. On those
cells the current frame shows a leaf, so lowering the loss requires the integral image. Never-seen hidden cells get weight 0
(the inputs cannot answer them); widening $\Omega$ by dilation would add such cells, which is only defensible up to the
warp's alignment error. Total loss $\mathcal{L} + \mathcal{L}^{\text{am}}$; $g$ is discarded after training.

**Why it is a separate head, not one loss on one output.** On a cell in $\Omega$ the visible target is 0 and the amodal
target is 1; one output cannot satisfy both, so the two targets need two outputs (as in layered occluder/occludee
prediction, BCNet, arXiv 2103.12340).

**Result (findings §10.x 29, held-out seq2–4, 3 seeds).** The adapter relied on the integral image more (box AUC lost without
it: 0.070 vs 0.029) and its masks became tighter: hand-label precision +0.023, recall −0.033. Recognition confidence +0.028,
box AUC −0.033. It failed the pre-registered bar on box AUC and is closed.
