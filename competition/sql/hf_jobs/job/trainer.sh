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
if [[ -n "${LOCAL_DATABASES:-}" ]]; then
  # Copy each database the dataset names, from the read-only mounts listed in LOCAL_DATABASES, onto local disk under
  # one root: the recipe takes a single database_root, and a mounted file reads over the network on first access,
  # which can push a reference query past query_timeout.
  python - "$dataset" /tmp/dbs $LOCAL_DATABASES <<'PY'
import json
import shutil
import sys
from pathlib import Path

dataset, out, *roots = sys.argv[1:]
with open(dataset) as handle:
    db_ids = sorted({json.loads(line)["db_id"] for line in handle if line.strip()})
for db_id in db_ids:
    sources = [Path(root) / db_id / f"{db_id}.sqlite" for root in roots]
    source = next((path for path in sources if path.is_file()), None)
    if source is None:
        raise SystemExit(f"no database for db_id {db_id!r} under {roots}")
    (Path(out) / db_id).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, Path(out) / db_id / f"{db_id}.sqlite")
print(f"[trainer] copied {len(db_ids)} databases to {out}", flush=True)
PY
  DATABASE_ROOT=/tmp/dbs
fi
render_config "$dataset" "${DATABASE_ROOT:-/data/synsql}"
# GPU memory in the job log, for the peak a step reaches.
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l "${GPU_LOG_SECONDS:-15}" \
  | sed -u 's/^/[gpu] /' &
wait_for_server "${SERVER_WAIT_SECONDS:-2400}"
echo "[trainer] $(date -u +%FT%TZ) launching"
exec torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py "$RUN_CONFIG" \
  --output_dir="/outputs/$run_name" "$@"
