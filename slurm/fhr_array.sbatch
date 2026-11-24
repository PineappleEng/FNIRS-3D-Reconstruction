#!/bin/bash
# Job array: one scan per array task, one GPU per task.
#
#   sbatch --array=1-$(grep -vc '^#' slurm/scans.tsv)%8 slurm/fhr_array.sbatch slurm/scans.tsv
#
# The "%8" throttles concurrent tasks (GPU fair share). scans.tsv format
# (tab-separated, '#' comments ignored):
#   <scan_id>  <images_dir>  [extra fhr_reconstruct args...]
#
#SBATCH --job-name=fhr-array
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/fhr_%A_%a.out
#SBATCH --error=logs/fhr_%A_%a.err
#SBATCH --signal=B:TERM@300
#SBATCH --requeue

set -euo pipefail
LIST="${1:?usage: sbatch --array=1-N fhr_array.sbatch scans.tsv}"
: "${SLURM_ARRAY_TASK_ID:?must be submitted as an array job}"

LINE=$(grep -v '^#' "$LIST" | grep -v '^[[:space:]]*$' | sed -n "${SLURM_ARRAY_TASK_ID}p")
[[ -n "$LINE" ]] || { echo "no entry $SLURM_ARRAY_TASK_ID in $LIST"; exit 64; }
IFS=$'\t' read -r SCAN_ID IMAGES EXTRA <<< "$LINE"
[[ "$SCAN_ID" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { echo "invalid scan id on line $SLURM_ARRAY_TASK_ID"; exit 64; }

export SCAN_ID IMAGES
# shellcheck disable=SC2086
exec bash "$(dirname "$0")/fhr_single.sbatch" ${EXTRA:-}
