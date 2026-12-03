#!/bin/bash
# Plan 2026-12-03-ape-layer-sam Task 1: train g on frozen pf -> dump g and g-noC on seq1 fullpass crossings 0-7 (tag @g) -> box AUC.
#   bash benchmark/nfo_vos/adapter/g_screen.sh        (repo root, cluster login node)
# Bar (pre-registered): box AUC g − trkbox on seq1 > 0 with crossing-bootstrap CI > 0; reported: g − adapter-pf, g − g-noC.
set -e
export NFO_RUN=fullpass MASK_TAG=@g
TJ=$(sbatch --parsable benchmark/nfo_vos/adapter/g_frozen.sbatch); echo "train $TJ"
DJ=$(ARM=adapter-pf-g,adapter-pf-g-noC sbatch --parsable --export=ALL --dependency=afterok:$TJ --array=0-7 --time=01:00:00 \
     --job-name=nfo_dump_g benchmark/nfo_vos/eval/dump_arms.sbatch); echo "dump $DJ"
SJ=$(sbatch --parsable --dependency=afterok:$DJ benchmark/nfo_vos/eval/g_screen_score.sbatch); echo "score $SJ"
