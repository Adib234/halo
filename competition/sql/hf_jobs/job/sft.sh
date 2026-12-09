#!/usr/bin/env bash
# In-job entry of Halo SFT (hopper image), run from the snapshot unpacked over /workspace by launch_sft.sh.
# Args: <dataset path> <run name> [--key=value overrides...]
set -euo pipefail
dataset=$1 run_name=$2
shift 2
cd "$CODE_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DIST_SHARED_FILESYSTEM=0
# Render a copy of the SFT YAML with the requested dataset path.
python - "$SFT_RECIPE" /tmp/sft-run.yaml "$dataset" <<'PY'
import sys, yaml
recipe, out, ds = sys.argv[1:]
cfg = yaml.safe_load(open(recipe))
cfg["dataset"] = [ds]
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
PY
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l "${GPU_LOG_SECONDS:-30}" \
  | sed -u 's/^/[gpu] /' &
echo "[sft] $(date -u +%FT%TZ) launching dataset=$dataset run=$run_name"
torchrun --nproc_per_node=1 scripts/training/sft.py /tmp/sft-run.yaml \
  --output_dir="/outputs/$run_name" "$@"
echo "[sft] $(date -u +%FT%TZ) training exited 0; flushing bucket mount"
sync
sleep "${BUCKET_FLUSH_SECONDS:-300}"
echo "[sft] $(date -u +%FT%TZ) done"
