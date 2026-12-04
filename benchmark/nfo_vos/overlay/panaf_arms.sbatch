#!/bin/bash
# trk vs B0 on the 40 occluded moving PanAf videos (overlay/panaf_arms.py docstring; findings 42). One job, both arms in one
# process (one environment). Needs on the cluster: the PanAf-SBR root with annotations_360frames_full_fixed/ and videos/
# (PanAf20K: md_out/sbr600, made by scripts/sbr600_prep.sh), and the base_plus checkpoint at NFO_SAM2_CKPT.
#   SBR_ROOT=/path/to/sbr600 sbatch --export=ALL benchmark/nfo_vos/overlay/panaf_arms.sbatch
#SBATCH --job-name=panaf_arms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1
#SBATCH --exclude=node1,node2,node6,node7,node22
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/storage/slurm/akid/logs/nfo/panaf_arms-%j.out
#SBATCH --error=/storage/slurm/akid/logs/nfo/panaf_arms-%j.out

PYTHON=${PYTHON:-/home/wiss/akid/miniconda3/envs/comp_vis/bin/python3}
export NFO_SAM2_CKPT=${NFO_SAM2_CKPT:-/storage/user/akid/checkpoints/sam2.1_hiera_base_plus.pt}
export SBR_ROOT=${SBR_ROOT:?set SBR_ROOT to the PanAf-SBR root (annotations_360frames_full_fixed/, videos/)}
export OMP_NUM_THREADS=2 PYTHONPATH=.
[ -d "$SBR_ROOT/annotations_360frames_full_fixed" ] && [ -d "$SBR_ROOT/videos" ] || { echo "bad SBR_ROOT $SBR_ROOT"; exit 1; }
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git rev-parse --short HEAD
SMOKE=1 srun "$PYTHON" -u -m benchmark.nfo_vos.overlay.panaf_arms run && srun "$PYTHON" -u -m benchmark.nfo_vos.overlay.panaf_arms run
