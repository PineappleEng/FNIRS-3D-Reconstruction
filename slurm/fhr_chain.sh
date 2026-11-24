#!/bin/bash
# Optional: split one scan into GPU and CPU jobs chained with dependencies, so
# CPU-bound stages (sfm, mesh) do not hold a GPU. Uses the stage checkpoints:
# each job runs "--until <stage>" and the next one resumes.
#
#   SCAN_ID=S001 IMAGES=/data/S001/images slurm/fhr_chain.sh
#
# Adjust partition names to your cluster.
set -euo pipefail
: "${SCAN_ID:?}" "${IMAGES:?}"
GPU_PART="${GPU_PART:-gpu}"
CPU_PART="${CPU_PART:-cpu}"
DIR="$(cd "$(dirname "$0")" && pwd)"
COMMON=(--export=ALL,SCAN_ID="$SCAN_ID",IMAGES="$IMAGES" --parsable)

j1=$(sbatch "${COMMON[@]}" -p "$GPU_PART" --gres=gpu:1 --cpus-per-task=8  --mem=32G --time=02:00:00 \
     -J "fhr-feat-$SCAN_ID"  "$DIR/fhr_single.sbatch" --until matching)
j2=$(sbatch "${COMMON[@]}" -p "$CPU_PART" --gres=none   --cpus-per-task=16 --mem=32G --time=02:00:00 \
     -J "fhr-sfm-$SCAN_ID"   --dependency=afterok:$j1 "$DIR/fhr_single.sbatch" --until undistort --set gpu.require=false)
j3=$(sbatch "${COMMON[@]}" -p "$GPU_PART" --gres=gpu:1 --cpus-per-task=8  --mem=48G --time=03:00:00 \
     -J "fhr-dense-$SCAN_ID" --dependency=afterok:$j2 "$DIR/fhr_single.sbatch" --until dense)
j4=$(sbatch "${COMMON[@]}" -p "$CPU_PART" --gres=none   --cpus-per-task=16 --mem=64G --time=02:00:00 \
     -J "fhr-mesh-$SCAN_ID"  --dependency=afterok:$j3 "$DIR/fhr_single.sbatch" --set gpu.require=false)
echo "submitted: features=$j1 sfm=$j2 dense=$j3 mesh+export=$j4"
