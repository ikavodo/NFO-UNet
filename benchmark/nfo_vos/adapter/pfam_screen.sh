#!/bin/bash
# Findings §10.x 29: pixel adapter + training-only amodal aux head. Trains seeds 0–2 (cheap; held-out only if the screen passes),
# dumps the seq1 screen (fullpass clips 0–7) for seed 0 and the existing pixel adapter, each with -noC, then one scoring job.
#   bash benchmark/nfo_vos/adapter/pfam_screen.sh        (repo root, cluster login node)
# Pre-registered pass (one seed): recognition conf pfam − pf > 0 with CI > 0 AND box AUC pfam − pf ≥ −0.01 → held-out seq2–4, 3 seeds.
set -e
export NFO_RUN=fullpass MASK_TAG=@am
TJ=$(sbatch --parsable --array=0-2 benchmark/nfo_vos/adapter/pfam_train.sbatch); echo "train array $TJ"
DJ=$(ARM=adapter-pfam,adapter-pfam-noC,adapter-pf,adapter-pf-noC sbatch --parsable --export=ALL --dependency=afterok:${TJ}_0 \
     --array=0-7 --time=01:00:00 --job-name=nfo_dump_pfam benchmark/nfo_vos/eval/dump_arms.sbatch); echo "dump seq1 $DJ"
SJ=$(sbatch --parsable --dependency=afterok:$DJ benchmark/nfo_vos/eval/pfam_score.sbatch); echo "score $SJ"
