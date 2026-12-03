#!/bin/bash
# Retrained no-integral control (2026-12-03): the pf recipe (1000-step cosine, checkpoint step 200, seeds 0/1/2) with
# NOC_TRAIN=1 (C := B, a := 0 for every target) -> dump adapter-nc<k>-noC on the 32 fullpass clips -> add to the fullpass
# table (box AUC, recognition N = 5, hand J; pairs adapter-pf/s1/s2 vs adapter-nc0/1/2-noC and vs trk).
#   bash benchmark/nfo_vos/adapter/noc_retrain.sh        (repo root, cluster login node; needs fullpass_score already run)
set -e
A=results/benchmark/rr/layers_fusion_adapter
DEPS=""
for K in 0 1 2; do
  TJ=$(NOC_TRAIN=1 STOP=200 STEPS=1000 SEED=$K RUN_DIR=$A/noCtr_seed$K sbatch --parsable --export=ALL --time=01:30:00 \
       --job-name=nfo_noc$K benchmark/nfo_vos/adapter/fusion_adapter.sbatch)
  DJ=$(NFO_RUN=fullpass ARM=adapter-nc$K-noC sbatch --parsable --export=ALL --dependency=afterok:$TJ --array=0-31 \
       --time=01:00:00 --job-name=nfo_dump_nc$K benchmark/nfo_vos/eval/dump_arms.sbatch)
  echo "seed $K: train $TJ, dump $DJ"; DEPS="$DEPS:$DJ"
done
SJ=$(ARM="adapter-nc0-noC adapter-nc1-noC adapter-nc2-noC" sbatch --parsable --export=ALL --dependency=afterok$DEPS \
     benchmark/nfo_vos/eval/fullpass_add_arm.sbatch); echo "score $SJ (log: /storage/slurm/akid/logs/nfo_fullpass_add-$SJ.out)"
