# How the Layer-SAM adapter is trained: the loss, explained

*2026-12-01. Code: `benchmark/nfo_vos/adapter/fusion_adapter.py` (`loss_fn`, `am_loss`) and
`benchmark/nfo_vos/adapter/fusion_data.py` (`loss_weights`, `hidden_recoverable`). Worked numbers are computed from the
formulas below, not taken from training logs. Every term is defined before it is used.*

*Status 2026-12-03: sections 1–6 are the loss of the current adapter (`pf`). Section 7 (the side task) was tested and
closed: on the held-out videos it made masks tighter (hand precision +0.023, recall −0.033), recognition +0.028 but box AUC
−0.033, failing the pre-registered bar (findings §10.x 29).*

---

## 1. The setup

- **SAM2** is an existing model (Meta, 2024). Given an image and a rough hint of where an object is, for example a box drawn
  around it, it paints the object's outline. We use it as is and never change it.
- **The adapter** is a small network that we add to SAM2. It has 730,000 adjustable numbers, its *weights*. It looks at the
  current frame plus one extra input (section 7) and adjusts SAM2's internal description of the frame, so that SAM2 paints a
  person behind foliage better. Only the adapter is trained.
- **The mask** is what comes out: a grid of $256 \times 256 = 65{,}536$ *cells* covering the frame. We number the cells
  $c = 1, \dots, 65{,}536$. Each cell gets a number $p_c$ between 0 and 1: how sure the model is that cell $c$ shows the person.
- **A loss** is a single number that says how bad a mask is (0 = perfect). Training repeatedly changes the adapter's weights a
  little in the direction that lowers the loss. Here: 200 such steps, each on a new training clip of up to 32 frames.
- **Training clips are synthetic.** They show real filmed people walking (from a public dataset of walking people, GPJATK)
  with computer-drawn foliage pasted in front. Because we paste the leaves ourselves, we know for every cell whether the
  person is there and whether a leaf covers it. The real foliage videos we test on have no such cell-by-cell answer.

## 2. Two correct answers per frame, four kinds of cells

For every training frame we know two masks. Each assigns every cell the value 1 or 0:

- **$S$, the full-body mask**: $S_c = 1$ if the person is at cell $c$, whether or not a leaf covers it.
  (Vision papers call this the *amodal* mask.)
- **$V$, the visible mask**: $V_c = 1$ if the person is at cell $c$ **and** no leaf covers it. Every cell with $V_c = 1$ also
  has $S_c = 1$.

A cell with $S_c = 1$ and $V_c = 0$ is a **hidden** person cell: the person is there, but behind a leaf.
Together this gives four kinds of cells:

| kind of cell | $S_c$ | $V_c$ | what it is |
|---|---|---|---|
| visible person | 1 | 1 | the person, not covered |
| background | 0 | 0 | no person; includes the gaps between leaves you can see through |
| hidden person, near | 1 | 0 | person behind a leaf, within 8 pixels of a visible piece of the person |
| hidden person, far | 1 | 0 | person behind a leaf, farther than 8 pixels from any visible piece |

(On the person's outline a cell is only partly covered; there $S_c$ and $V_c$ are the covered fraction, between 0 and 1.)

**The adapter's job is to paint $V$, the visible person.** Both uses of the mask want that:

- people who hand-labelled test frames outlined what they could see;
- the recognition test averages the masked pixels of 5 consecutive frames and asks an off-the-shelf person detector whether
  it sees a person. Leaves inside the mask add clutter to that picture.

## 3. How much each cell counts: the weight map $W$

Not every mistake is equally bad. Each cell gets a **weight $W_c$** between 0 and 1, and a mistake on cell $c$ is multiplied
by $W_c$ (`loss_weights`, `fusion_data.py:87-98`):

| kind of cell | $W_c$ | why |
|---|---|---|
| visible person | **1** | the thing we want; missing it is a real error |
| background | **1** | painting background, including a gap between leaves, as person is a leak: a real error |
| hidden person, near | **0** | a person labelling by hand fills small gaps between fragments of the person; whether a cell 3 pixels behind a twig counts as "visible" is a convention, so neither answer is punished |
| hidden person, far | **0.3** | painting a large hidden region as person is wrong for a visible-person mask, but it is still the person, not background, so it costs less than a leak |

**Why not weight every cell 1?** An earlier version did that. On real footage, the share of the person's visible cells it
found fell from 0.76 to 0.67 during training: it learned to drop fragments of the person rather than risk painting next to
them. One price per mistake cannot be lenient behind foliage and strict on background at the same time; $W$ sets the price
per cell (code comment, `fusion_adapter.py:153-154`).

## 4. Term 1: the error of each cell separately (focal loss)

**Idea.** Go through every cell, ask how wrong $p_c$ is there, and average.

**The correct answer** of cell $c$ for the main loss is $y_c = V_c$: 1 for visible person, 0 otherwise.

**The usual per-cell error** is the *log loss*: $-\ln p_c$ for a cell with $y_c = 1$ and $-\ln(1 - p_c)$ for a cell with
$y_c = 0$. It is 0 when the answer is exactly right and grows without limit as the answer becomes confidently wrong.

**The focal loss** (Lin et al., ICCV 2017, arXiv 1708.02002) multiplies the log loss by two extra factors, set by two
constants $\alpha = 0.67$ and $\gamma = 2$. The cost $\ell_c$ of one cell is

$$
\ell_c =
\begin{cases}
-\,\alpha\,(1 - p_c)^{\gamma}\,\ln p_c & \text{if } y_c = 1 \quad\text{(person cell)}\\[4pt]
-\,(1 - \alpha)\,p_c^{\gamma}\,\ln(1 - p_c) & \text{if } y_c = 0 \quad\text{(non-person cell)}
\end{cases}
$$

(for a partly covered cell, torchvision mixes the two cases according to $y_c$). Term 1 is the $W$-weighted average over all
cells:

$$
\mathcal{L}_{\text{focal}} = \frac{\sum_c W_c\,\ell_c}{\sum_c W_c}
$$

(`fusion_adapter.py:160`, using torchvision's `sigmoid_focal_loss`.)

**What $(1 - p_c)^{\gamma}$ does: stop paying for cells that are already right.** Most of a frame is easy background. Under
log loss, thousands of nearly-correct cells each add a little, and together they drown out the few cells that matter. The
factor shrinks a cell's cost when its answer is already good:

| cell | $p_c$ | log loss | focal loss $\ell_c$ |
|---|---|---|---|
| person, confidently right | 0.9 | 0.105 | **0.0007** |
| person, confidently wrong | 0.1 | 2.303 | **1.250** |
| background, confidently right | 0.1 | 0.105 | **0.0003** |
| background, confidently wrong | 0.9 | 2.303 | **0.616** |

A correct cell now costs about 150× less than under log loss; a wrong cell still costs a lot. Training effort goes to the
mistakes.

**What $\alpha = 0.67$ does: a missed person cell costs about twice a wrongly painted background cell**
($1.250$ vs $0.616$ in the table; $\alpha / (1 - \alpha) = 0.67 / 0.33 \approx 2$). Behind foliage the person is a scatter of
small fragments, and a model that is not pushed towards finding them drops them. An earlier version used $\alpha = 0.25$,
which made a miss cost only about a third of a false alarm, and it painted clean but incomplete masks (code comment,
`fusion_adapter.py:153`).

**What this term cannot see.** It judges cells one at a time. It cannot tell that 100 wrong cells on a person of 300 cells
is a disaster while 100 wrong cells on a person of 3,000 cells is minor. Term 2 covers that.

## 5. Term 2: the overlap of the whole shape (Focal Tversky loss)

**Idea.** Compare the painted mask and the visible mask $V$ as two shapes and score how well they overlap.

Three counts over the whole frame (a cell painted with $p_c = 0.6$ counts as 0.6 of a cell):

$$
\text{TP} = \sum_c p_c\,y_c \qquad\qquad
\text{FN} = \sum_c (1 - p_c)\,y_c \qquad\qquad
\text{FP} = \sum_c W_c\,p_c\,(1 - y_c)
$$

- $\text{TP}$, *hits*: person cells painted as person;
- $\text{FN}$, *misses*: person cells not painted;
- $\text{FP}$, *false alarms*: non-person cells painted as person, each multiplied by its weight $W_c$ from section 3.

From them, an overlap score $\text{TI}$ (the *Tversky index*) and the loss:

$$
\text{TI} = \frac{\text{TP} + 1}{\text{TP} + 0.3\,\text{FP} + 0.7\,\text{FN} + 1}
\qquad\qquad
\mathcal{L}_{\text{FT}} = \left(1 - \text{TI}\right)^{0.75}
$$

$\text{TI} = 1$ means perfect overlap, $\text{TI}$ near 0 means none. (`fusion_adapter.py:158-159`; Abraham & Khan, ISBI 2019,
arXiv 1810.07842. The $+1$ only avoids dividing by zero on a frame with no person.)

How to read it:

- **Misses are weighted 0.7, false alarms 0.3.** A miss counts more than twice as much as a false alarm: the same leaning as
  $\alpha$ in term 1, now applied to the whole shape.
- **False alarms carry $W_c$**, so painting a "hidden, near" cell costs nothing and a "hidden, far" cell costs 0.3: the same
  rules as in section 3.
- **Every count is compared with the person's own size**, so a small and a large person are judged on the same scale.
- **The power 0.75** lifts small values more than large ones ($0.1^{0.75} = 0.18$, $0.5^{0.75} = 0.59$). A mask that is
  already nearly right still has a noticeable loss, so training keeps improving it.

**Worked example**, a visible person of 1,000 cells, false alarms all on background ($W_c = 1$):

| painted mask | TP | FN | FP | TI | $\mathcal{L}_{\text{FT}}$ |
|---|---|---|---|---|---|
| exactly the person | 1,000 | 0 | 0 | 1.000 | 0.000 |
| all of the person + 300 extra cells | 1,000 | 0 | 300 | 0.918 | **0.154** |
| 800 of the person + 100 extra cells | 800 | 200 | 100 | 0.825 | 0.271 |
| 700 of the person, nothing extra | 700 | 300 | 0 | 0.769 | **0.333** |

The loss prefers "a bit too much" (0.154) to "clean but missing 30%" (0.333). That is intended: a missed fragment of the
person is lost for good, while a small overshoot costs little.

## 6. The main loss: both terms together

For a training clip with $T$ frames ($T \le 32$), each term computed per frame $t$:

$$
\mathcal{L}_{\text{visible}} = \frac{1}{T} \sum_{t=1}^{T} \Big( 20\,\mathcal{L}_{\text{focal}}(t) + \mathcal{L}_{\text{FT}}(t) \Big)
$$

(`fusion_adapter.py:161`; called `loss_fn` in the code.)

- Term 1 makes each cell right; term 2 makes the shape right as a whole. Each covers what the other cannot see.
- **The factor 20 only balances sizes.** $\mathcal{L}_{\text{focal}}$ averages 65,536 cells, most of them near 0, so it is
  a small number; $\mathcal{L}_{\text{FT}}$ lies between 0 and 1. Multiplying by 20 makes the two comparable. The value was
  chosen by trial, not derived.

## 7. The extra term in this run: a side task that needs the past frames

**The extra input: the integral image.** Besides the current frame, the adapter receives one more picture, built like this:

1. Take the 6 previous frames.
2. Shift each one sideways so the person lines up with where they are now. The shift is the person's walking speed times
   how many frames ago that frame was. The speed comes from a simple tracker that follows the person through the video.
3. In each shifted frame, keep only the cells that differ from the **empty scene**, a picture of the same place with nobody
   in it. Those cells are where something, probably the person, was.
4. Blend the kept cells, giving more recent frames more weight.

Where a leaf covers part of the person now, an earlier frame may have seen that part. The integral image is how the adapter
can know about it.

**The gap in the main loss.** In $\mathcal{L}_{\text{visible}}$, hidden cells have weight 0 or 0.3, and their correct
answer is "not visible". Nothing in $\mathcal{L}_{\text{visible}}$ rewards knowing that a person is behind the leaf. So
nothing forces the adapter to use the integral image.

**The side task.** A tiny extra network, the **side head** (two layers, `AmHead`, `fusion_adapter.py:176-185`), is attached
to the adapter's intermediate results: the same results the adapter turns into its adjustments for SAM2. The side head paints
the **full body** $S$, hidden parts included. It is graded only on cells where the correct answer can actually be known from
the inputs. To say which hidden cells those are, define the **recoverable hidden cells**:

$$
\Omega_c = 1 \quad\text{if}\quad S_c = 1,\;\; V_c = 0,\;\; \text{and cell } c \text{ is visible person in at least one of the 6 shifted previous frames}
$$

and $\Omega_c = 0$ otherwise (`hidden_recoverable`, `fusion_data.py:151`). The side task's weights are

$$
W^{\text{side}}_c = (1 - S_c) + \Omega_c
$$

which works out to:

| kind of cell | correct answer $S_c$ | $W^{\text{side}}_c$ | why |
|---|---|---|---|
| background | 0 | **1** | painting background as person is wrong in any mask |
| hidden, recoverable ($\Omega_c = 1$) | 1 | **1** | the integral image shows this part, so the adapter can know it |
| hidden, never seen in the 6 previous frames | 1 | **0** | nothing in the inputs shows it; demanding it would teach guessing |
| visible person | 1 | **0** | already handled by the main loss |

The side loss is the same formula as sections 4 to 6, with correct answer $y_c = S_c$ (instead of $V_c$) and weights
$W^{\text{side}}_c$ (instead of $W_c$):

$$
\mathcal{L}_{\text{side}} = \frac{1}{T} \sum_{t=1}^{T} \Big( 20\,\mathcal{L}^{\text{side}}_{\text{focal}}(t) + \mathcal{L}^{\text{side}}_{\text{FT}}(t) \Big)
\qquad\qquad
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{visible}} + 1 \cdot \mathcal{L}_{\text{side}}
$$

(`am_loss`, `fusion_adapter.py:187-193`.) $\mathcal{L}_{\text{side}}$ is dropped for a clip whose frames together have fewer
than 50 recoverable cells.

**Why this makes sense.** On a recoverable cell the current frame shows a leaf. The only inputs that say "person here" are
the integral image and, more weakly, the shape of the visible body parts nearby. So the side task is solved well only by
reading the past frames. Since the side head reads the same intermediate results that produce the adjustments to SAM2,
training them to carry "where the hidden body is" is the intended route by which the integral image shapes the real mask.

**After training the side head is thrown away.** It costs nothing when the adapter is used. The saved adapter does not
contain it.

**Analogy.** A student is graded on an essay (the visible mask). We add a side quiz whose questions can only be answered by
reading one particular chapter (the past frames). Preparing for the quiz makes the student read the chapter. Whether the
essay improves is not guaranteed, which is why the essay is what we measure.

## 8. What is not clean

1. **The weights reach only the false-alarm count of term 2.** In section 5, FP carries the weights, but TP and FN count every
   person cell. In $\mathcal{L}_{\text{visible}}$ this is harmless: the person cells there are $V$, whose weight is 1 anyway.
   **In $\mathcal{L}_{\text{side}}$ it is not:** FN counts every cell of $S$, so term 2 also asks for the never-seen hidden
   cells and the visible cells, which the $W^{\text{side}}$ table says to ignore. That part can be satisfied by guessing the
   body shape, without the past frames. It weakens the pressure to use the integral image, but does not remove it. It is
   kept in this run because exactly this code was tested before (findings §10.x 24); fixing it at the same time would change
   two things at once.
2. **The main loss and the detection score pull in different directions.** The detection score (*box AUC*) draws the
   tightest rectangle around the painted mask and compares it with a hand-drawn rectangle around the whole person, hidden
   parts included. Painting hidden parts therefore helps it, while $\mathcal{L}_{\text{visible}}$ mildly punishes it
   ($W_c = 0.3$). The masks do it anyway: on synthetic validation clips about 70% of the adapter's false alarms are hidden
   person cells (findings §10.x item 2). This comes from using one mask for both the detection and the recognition test; it
   is not a bug.
3. **The side task changes the real mask only indirectly.** In an earlier variant of the adapter, which builds its history
   from SAM2's internal descriptions of past frames instead of from pixels, it changed the recognition score by $+0.023$ and
   the detection score by $-0.011$ (the 8 walks in the first of the four real foliage videos, one training run; findings
   §10.x 24). Whether it helps this adapter is what the current run measures.
4. **Two numbers are conventions, not derivations:** the factor 20 (section 6) and the weight 1 on
   $\mathcal{L}_{\text{side}}$ (section 7).
5. **About 5% of training frames get no history.** On those frames the integral image is replaced by the empty scene, so
   the adapter also learns to work on the first frames of a video, before any history exists. There $\Omega_c = 0$
   everywhere, so the side task grades only background cells (plus the full-body hit and miss counts of point 1).

## 9. Summary

| piece | what it measures | its job |
|---|---|---|
| $W_c$ (section 3) | how much each cell counts | leaks fully, cells near visible fragments not at all, far hidden cells mildly |
| $20\,\mathcal{L}_{\text{focal}}$ (section 4) | error of each cell | ignore cells already right; a missed person cell costs about 2× a false alarm |
| $\mathcal{L}_{\text{FT}}$ (section 5) | overlap of the whole shape | judge small and large people alike; prefer slight overshoot to misses |
| $\mathcal{L}_{\text{side}}$ (section 7, training only) | full body, where past frames show it | make the adapter use the integral image |
