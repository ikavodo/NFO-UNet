#!/bin/bash
# Plan 2026-12-03 Task 1 seq1 screen: box AUC of g's amodal mask (adapter-pf-g@g) and its -noC, vs the tracker box (trkbox,
# the do-nothing control: the bar) and pf's visible mask (adapter-pf), seq1 fullpass crossings 0-7, one cluster run.
# Writes fullpass/downstream/box_gt.csv (backup box_gt_before_g.bak.csv). Submitted by adapter/g_screen.sh.
#SBATCH --job-name=nfo_g_score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/storage/slurm/akid/logs/nfo_g_score-%j.out
#SBATCH --error=/storage/slurm/akid/logs/nfo_g_score-%j.out
PYTHON=${PYTHON:-/home/wiss/akid/miniconda3/envs/comp_vis/bin/python3}
export OMP_NUM_THREADS=8 PYTHONPATH=. NFO_RUN=fullpass
M=results/benchmark/fullpass/masks; B=results/benchmark/fullpass/downstream
L="adapter-pf-g@g adapter-pf-g-noC@g adapter-pf trkbox"
for a in $L; do n=$(ls $M/$a 2>/dev/null | grep -c "^seq1_"); echo "masks/$a: $n seq1 crossings"; [ "$n" -ge 8 ] || { echo "MISSING $a"; exit 1; }; done
cp $B/box_gt.csv $B/box_gt_before_g.bak.csv 2>/dev/null
"$PYTHON" -m benchmark.nfo_vos.eval.box_metrics score $L 2>&1 | tail -12
