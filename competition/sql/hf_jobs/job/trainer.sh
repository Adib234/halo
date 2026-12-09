#!/usr/bin/env bash
# In-job entry of the GRPO trainer (hopper image), run from the snapshot unpacked over /workspace by launch_trainer.sh.
# Args: <dataset path> <run name> [--key=value overrides...]
set -euo pipefail
source "$CODE_DIR/competition/sql/hf_jobs/job/network.sh"
dataset=$1 run_name=$2
shift 2
cd "$CODE_DIR"
# The weight-sync rendezvous address the server dials back to: this job's own alias in the group.
export VLLM_GROUP_HOST="${HF_NETWORK_GROUP_PREFIX-}$TRAINER_ALIAS"
export NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_SOCKET_IFNAME=^lo,docker,veth NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[trainer] $(date -u +%FT%TZ) self=$VLLM_GROUP_HOST ($(getent ahostsv4 "$VLLM_GROUP_HOST" | awk '{print $1}' | sort -u | xargs))" \
  "server=$SERVER_HOST ($(getent ahostsv4 "$SERVER_HOST" | awk '{print $1}' | sort -u | xargs)) local=$(hostname -I)"
render_config "$dataset" "${DATABASE_ROOT:-/data/synsql}"
# GPU memory in the job log, for the peak a step reaches.
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l "${GPU_LOG_SECONDS:-15}" \
  | sed -u 's/^/[gpu] /' &
wait_for_server "${SERVER_WAIT_SECONDS:-2400}"
echo "[trainer] $(date -u +%FT%TZ) launching"
exec torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py "$RUN_CONFIG" \
  --output_dir="/outputs/$run_name" "$@"
