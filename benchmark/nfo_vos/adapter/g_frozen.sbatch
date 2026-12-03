#!/bin/bash
# Plan 2026-12-03-ape-layer-sam Task 1: amodal head g (AmHead) trained on the FROZEN pixel adapter pf (token_seed0, step 200),
# target = full amodal S, weight 1 (AM_FULL=1); pf's visible masks are unchanged by construction. 1000 steps, seed 0, STOP=1000
# (returns before any test-set evaluation). Writes layers_fusion_adapter/g_frozen_seed0/fusion_it{100..1000}.pt
# ({'fusion': pf, 'am': g}) and results/benchmark/rr/g_frozen/train_cl.log. Submitted by adapter/g_screen.sh.
#SBATCH --job-name=nfo_g_frozen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --exclude=node1,node2,node6,node7,node22
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/storage/slurm/akid/logs/nfo_g_frozen-%j.out
#SBATCH --error=/storage/slurm/akid/logs/nfo_g_frozen-%j.out
set -o pipefail
PYTHON=${PYTHON:-/home/wiss/akid/miniconda3/envs/comp_vis/bin/python3}
export NFO_SAM2_CKPT=${NFO_SAM2_CKPT:-/storage/user/akid/checkpoints/sam2.1_hiera_base_plus.pt}
export AMP=$("$PYTHON" -c "import torch; print('fp16' if torch.cuda.get_device_capability() < (8, 0) else 'bf16')")
export OMP_NUM_THREADS=2 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A=results/benchmark/rr/layers_fusion_adapter; D=results/benchmark/rr/g_frozen; mkdir -p $D
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) AMP=$AMP commit $(git rev-parse --short HEAD) $(date)"
FREEZE_NET=$A/token_seed0/fusion_it200.pt AMODAL=1 AM_FULL=1 RUN_DIR=$A/g_frozen_seed0 STOP=1000 \
  srun "$PYTHON" -u -m benchmark.nfo_vos.adapter.fusion_adapter 1000 0 2>&1 \
  | grep --line-buffered -E "^(VAL|SEL|GAP|AMGAP|it [0-9]+ (loss|modal)|params)|Error|Traceback" | tee $D/train_cl.log
[ -f $A/g_frozen_seed0/fusion_it1000.pt ] || { echo "no it1000 checkpoint"; exit 1; }
date
