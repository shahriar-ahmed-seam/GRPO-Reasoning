#!/usr/bin/env bash
set -euo pipefail

# Launch 1 or 2 VeriSQL ablation runs on a Kaggle 2xT4 VM (16 GB per GPU).
# Usage:
#   bash kaggle/launch_dual_t4.sh configs/run_1_sft.yaml configs/run_2_dpo.yaml
#   bash kaggle/launch_dual_t4.sh configs/run_4_drgrpo_shaped.yaml

CFG_GPU0="${1:?Pass at least one config YAML for GPU 0}"
CFG_GPU1="${2:-}"
EXTRA_ARGS="${VERISQL_EXTRA_ARGS:-}"

mkdir -p outputs/logs

if [[ -z "${CFG_GPU1}" ]]; then
  echo "[Dual-T4 Launcher] Single-worker mode on GPU 0: ${CFG_GPU0}"
  CUDA_VISIBLE_DEVICES=0 verisql train --config "${CFG_GPU0}" --auto-resume ${EXTRA_ARGS}
  exit 0
fi

RUN0_NAME="$(basename "${CFG_GPU0}" .yaml)"
RUN1_NAME="$(basename "${CFG_GPU1}" .yaml)"

echo "[Dual-T4 Launcher] Packing 2 independent workers onto 2xT4:"
echo "  GPU 0 -> ${CFG_GPU0} (log: outputs/logs/${RUN0_NAME}.log)"
echo "  GPU 1 -> ${CFG_GPU1} (log: outputs/logs/${RUN1_NAME}.log)"

CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  verisql train --config "${CFG_GPU0}" --auto-resume ${EXTRA_ARGS} \
  > "outputs/logs/${RUN0_NAME}.log" 2>&1 &
PID0=$!

# Stagger startup by 45s to avoid simultaneous HF Hub download & Triton compile contention
sleep 45

CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  verisql train --config "${CFG_GPU1}" --auto-resume ${EXTRA_ARGS} \
  > "outputs/logs/${RUN1_NAME}.log" 2>&1 &
PID1=$!

echo "[Dual-T4 Launcher] PIDs: GPU0=${PID0}, GPU1=${PID1}. Waiting for both workers..."
STATUS0=0
STATUS1=0
wait "${PID0}" || STATUS0=$?
wait "${PID1}" || STATUS1=$?

echo "[Dual-T4 Launcher] Finished: ${RUN0_NAME}=${STATUS0}, ${RUN1_NAME}=${STATUS1}"
if [[ "${STATUS0}" -ne 0 || "${STATUS1}" -ne 0 ]]; then
  echo "--- Tail of ${RUN0_NAME}.log ---"
  tail -n 40 "outputs/logs/${RUN0_NAME}.log" || true
  echo "--- Tail of ${RUN1_NAME}.log ---"
  tail -n 40 "outputs/logs/${RUN1_NAME}.log" || true
  exit 1
fi
