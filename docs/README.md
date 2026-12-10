# docs/ index (reorganised 2026-12-10)

Two audiences. **Collaborators** read the human-readable pages. **New sessions** read the logs and the live specs.
Everything superseded is in `archive/` (same sub-paths as before, kept for its reasoning and numbers). Local-only material
(papers by others, personal reviews, bibliographies) is in `local/`, which git ignores.

## For a collaborator (start here)
- `report/index.html`: **status report, 10 Dec 2026.** Setting, method diagram, the five constructive results as charts,
  a supported / not-supported ledger, the Dec 21 plan, open questions. Published as the claude.ai artifact
  "Layer-SAM: status for a collaborator". Edit the repo copy, then republish.
- `layer_sam2/adapter_loss_explained.md`: the adapter's training loss, explained.
- `layer_sam2/feature_layer_sam.html`: the one-pass (feature-integral) variant, explained.
- `talk/vos_vs_detection.md`: why video segmentation rather than detection for through-foliage sensing.
- `poster/poster_latex/`: poster (Oct) and talk (Nov 10) sources; figures are written by
  `benchmark/nfo_vos/tools/{poster,talk}_figures.py`.
- `briefing/index.html`: the October briefing (superseded by `report/`; kept because it is published to the organisation).

## For a new session
- `vos_benchmark/2026-12-04-meta-scientific-report.md`: hypothesis ledger H1–H15, the claim, stress test, path to Dec 21.
- `vos_benchmark/nfo_vos_pilot_findings.md`: every number. §4 main table; §10.x items 1–41 in date order.
- `vos_benchmark/nfo_failure_log.md`: one line per dead end.
- Method design: `layer_sam2/plan_fusion_prompt_adapter.md` (the pixel adapter; cited by the code),
  `layer_sam2/synthetic_nfo_design.md` (training data), `layer_sam2/related_work_minimal_adapter.md`.
- Evaluation: `vos_benchmark/plan_downstream_benchmark.md` (box AUC + recognition; cited by `eval/`),
  `vos_benchmark/hand_annotation_plan.md` and `annotator_cvat_setup.md` (how the hand labels were made).
- One-pass variant: `superpowers/specs/2026-11-19-layer-sam-feature-integral-design.md`.
- Apes (paused): `superpowers/specs/2026-12-03-ape-layer-sam-design.md`, `superpowers/plans/2026-12-03-ape-layer-sam.md`,
  `layer_sam2/2026-11-13-ape-stage1-data-design.md` (the planted-foliage generator).
- `reading_list.bib`: annotated reading list.
