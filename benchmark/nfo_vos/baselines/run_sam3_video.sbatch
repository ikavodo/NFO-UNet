#!/bin/bash
# SAM 3 baselines on the 32 fullpass NFO clips (run_sam3_video.py): task 0..31 -> sam3 (B0's box + point prompt),
# 32..63 -> sam3txt ('person' text prompt). Env and HF cache as ../PanAf20K/scripts/sam3_infer.sbatch.
#   SMOKE=1 sbatch --array=0,32 benchmark/nfo_vos/baselines/run_sam3_video.sbatch   # 10 frames of clip 0, both arms, nothing saved
#   sbatch benchmark/nfo_vos/baselines/run_sam3_video.sbatch                        # -> results/benchmark/fullpass/masks/sam3{,txt}-c2/
# Then score with the existing fullpass run (same env as its other arms):
#   ARM="sam3-c2 sam3txt-c2" sbatch --export=ALL benchmark/nfo_vos/eval/fullpass_add_arm.sbatch
#SBATCH --job-name=nfo_sam3
#SBATCH --array=0-63
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a40:1    # SAM 3 runs bf16 autocast: Ampere+
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/storage/slurm/akid/logs/nfo_sam3-%A_%a.out
set -e
ENV=${ENV:-/storage/user/akid/envs/sam3}
export HF_HOME=${HF_HOME:-/storage/user/akid/hf} PYTHONPATH=. NFO_RUN=fullpass OMP_NUM_THREADS=4
I=${SLURM_ARRAY_TASK_ID:?run as an array job}
if [ "$I" -lt 32 ]; then M=sam3; else M=sam3txt; I=$((I - 32)); fi
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
"$ENV/bin/python" -u -m benchmark.nfo_vos.baselines.run_sam3_video --method $M --trial-index $I ${SMOKE:+--max-frames 10} --force
date
