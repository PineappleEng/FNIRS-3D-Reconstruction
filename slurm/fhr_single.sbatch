#!/bin/bash
# Multi-stage job: all pipeline stages for ONE scan on ONE GPU.
#
#   sbatch --export=ALL,SCAN_ID=S001,IMAGES=/data/scans/S001/images slurm/fhr_single.sbatch
#
# Resource notes (20-200 images, 12-24 MP):
#   features/matching/dense are GPU-bound (one 16-24 GB GPU suffices; dense
#   dominates: ~10-60 min); sfm/mesh are CPU-bound (Ceres + Poisson: 8-16 cores,
#   Poisson depth 11 needs ~16-32 GB RAM). Total wall time typically 0.5-3 h.
#   Checkpoints make the job restartable: resubmitting resumes after the last
#   completed stage, so keep WORK_ROOT on persistent (not node-local) storage.
#
#SBATCH --job-name=fhr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/fhr_%j.out
#SBATCH --error=logs/fhr_%j.err
#SBATCH --signal=B:TERM@300
#SBATCH --requeue

set -euo pipefail

: "${SCAN_ID:?set SCAN_ID (pseudonymous id, never a patient name)}"
: "${IMAGES:?set IMAGES (input image folder)}"
SIF="${SIF:-$HOME/containers/fhr_0.1.0.sif}"
CONFIG="${CONFIG:-/opt/fhr/share/fhr/configs/default.yaml}"   # path inside the container, or bind your own
WORK_ROOT="${WORK_ROOT:-/scratch/$USER/fhr}"
OUT_ROOT="${OUT_ROOT:-/projects/fnirs/results}"
EXTRA_ARGS=("${@}")   # e.g. --set dense.max_image_size=2000

WS="$WORK_ROOT/$SCAN_ID"
OUT="$OUT_ROOT/$SCAN_ID"
mkdir -p "$WS" "$OUT" logs
chmod 700 "$WS" "$OUT"
umask 077

# Slurm sets CUDA_VISIBLE_DEVICES to the allocated GPU; inside the job the GPU
# is device 0, which is what gpu.device_index=-1 ("all visible") resolves to.
echo "job=$SLURM_JOB_ID node=$(hostname -s) gpus=${CUDA_VISIBLE_DEVICES:-none} scan=$SCAN_ID"

CONFIG_BIND=()
if [[ -f "$CONFIG" ]]; then  # host-side config file
  CONFIG_BIND=(--bind "$CONFIG:/cfg/config.yaml:ro"); CONFIG=/cfg/config.yaml
fi

# Forward TERM (Slurm time limit / preemption) to the pipeline: the current
# stage is recorded as failed/running and is re-run on resubmission.
apptainer run --nv --containall --cleanenv \
  --env OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" \
  --bind "$IMAGES:/in:ro,$WS:/ws,$OUT:/out" "${CONFIG_BIND[@]}" \
  "$SIF" --config "$CONFIG" --scan-id "$SCAN_ID" \
  --images /in --workspace /ws --output /out \
  "${EXTRA_ARGS[@]}" &
PID=$!
trap 'echo "caught TERM, stopping"; kill -TERM $PID; wait $PID' TERM
set +e
wait $PID
RC=$?
set -e
case $RC in
  0) echo "OK: $SCAN_ID" ;;
  2) echo "QA FAILED: $SCAN_ID (outputs written; see $OUT/qa_report.txt)" ;;
  *) echo "ERROR ($RC): $SCAN_ID (see $WS/logs/pipeline.log and $WS/manifest.json)" ;;
esac
exit $RC
