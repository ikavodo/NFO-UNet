#!/bin/bash
# Findings §10.x 29 seq1 screen: box AUC + recognition (N = 5) of adapter-pfam vs adapter-pf, each with its -noC control, all
# dumped in this cluster run (tag @am: one environment, dirs hold only these 8 seq1 crossings). Submitted by adapter/pfam_screen.sh.
# Recognition stride 2: the scorer the screen was pre-registered under (§10.x 29), not the stride-N default since §10.x 30.
# Writes fullpass/downstream/box_gt.csv (backup box_gt_before_pfam.bak.csv) and recog_N5_uniform_meanfill_seq1_pfam_cl.csv.
#SBATCH --job-name=nfo_pfam_score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --exclude=node1,node2,node6,node7,node22
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/storage/slurm/akid/logs/nfo_pfam_score-%j.out
#SBATCH --error=/storage/slurm/akid/logs/nfo_pfam_score-%j.out
PYTHON=${PYTHON:-/home/wiss/akid/miniconda3/envs/comp_vis/bin/python3}
export OMP_NUM_THREADS=8 PYTHONPATH=. NFO_RUN=fullpass
M=results/benchmark/fullpass/masks; B=results/benchmark/fullpass/downstream
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; date
L="adapter-pfam@am adapter-pfam-noC@am adapter-pf@am adapter-pf-noC@am"
for a in $L; do n=$(ls $M/$a 2>/dev/null | grep -c "^seq1_"); echo "masks/$a: $n seq1 crossings"; [ "$n" -ge 8 ] || { echo "MISSING $a"; exit 1; }; done
cp $B/box_gt.csv $B/box_gt_before_pfam.bak.csv 2>/dev/null
echo "== box $(date +%T)"; "$PYTHON" -m benchmark.nfo_vos.eval.box_metrics score $L 2>&1 | tail -12
echo "== recognition $(date +%T)"; NFO_RECOG_STRIDE=2 NFO_RECOG_TAG=_seq1_pfam_cl NFO_RECOG_MONTAGE=0 "$PYTHON" -m benchmark.nfo_vos.eval.recognition 5 uniform $L 2>&1 | tail -12
echo "== done $(date +%T)"
