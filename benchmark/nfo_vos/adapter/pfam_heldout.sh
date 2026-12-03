#!/bin/bash
# Findings §10.x 29, stage 2 (the seq1 screen passed): pfam seeds 0–2 (+ -noC, shared encoder pass) on the held-out seq2–4
# (fullpass clips 8–31), then one scoring job with B0, T1 and the pixel adapter seeds (existing cluster dumps).
#   bash benchmark/nfo_vos/adapter/pfam_heldout.sh        (repo root, cluster login node)
set -e
A=results/benchmark/rr/layers_fusion_adapter
for s in 0 1 2; do [ -f $A/token_am_seed$s/fusion_it200.pt ] || { echo "MISSING $A/token_am_seed$s/fusion_it200.pt"; exit 1; }; done
export NFO_RUN=fullpass MASK_TAG=@am
DJ=""
for sfx in "" -s1 -s2; do
  j=$(ARM=adapter-pfam$sfx,adapter-pfam$sfx-noC sbatch --parsable --export=ALL --array=8-31 --time=01:00:00 \
      --job-name=nfo_dump_pfam$sfx benchmark/nfo_vos/eval/dump_arms.sbatch); echo "dump adapter-pfam$sfx: $j"; DJ="$DJ:$j"
done
SJ=$(sbatch --parsable --dependency=afterok$DJ benchmark/nfo_vos/eval/pfam_heldout_score.sbatch); echo "score $SJ (after$DJ)"
