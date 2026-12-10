#!/bin/bash
# SAM 3 baseline on the 32 fullpass NFO clips (run_sam3_video.py, 'person' text prompt only): one task per clip. Env and HF cache as ../PanAf20K/scripts/sam3_infer.sbatch.
#   SMOKE=1 sbatch --array=0 benchmark/nfo_vos/baselines/run_sam3_video.sbatch   # 10 frames of clip 0, nothing saved
#   SMOKE=1 SAM3_TEXT=tree sbatch --export=ALL --array=0 benchmark/nfo_vos/baselines/run_sam3_video.sbatch   # positive control:
#        foliage must be found if the pipeline works (person found nothing on the smoke clip, 2026-12-03)
#   sbatch benchmark/nfo_vos/baselines/run_sam3_video.sbatch                        # -> results/benchmark/fullpass/masks/sam3-c2/
# Then score with the existing fullpass run (same env as its other arms):
#   SAM3_MODE=box sbatch --export=ALL benchmark/nfo_vos/baselines/run_sam3_video.sbatch      # -> masks/sam3box-c2/ (equal information: B0 box + point)
#   SAM3_MODE=box SAM3_TRK=1 sbatch --export=ALL benchmark/nfo_vos/baselines/run_sam3_video.sbatch   # -> masks/sam3boxtrk-c2/ (+ tracker box + point every frame, as b0trk)
#   ARM=sam3-c2 sbatch --export=ALL benchmark/nfo_vos/eval/fullpass_add_arm.sbatch
#SBATCH --job-name=nfo_sam3
#SBATCH --array=0-31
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
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
"$ENV/bin/python" -u -m benchmark.nfo_vos.baselines.run_sam3_video --trial-index $I ${SMOKE:+--max-frames 10} --force
date
