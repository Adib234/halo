#!/usr/bin/env bash
# In-job entry for Stage-2 Halo Offline GRPO (hopper image).
# If SFT_ADAPTER_SUBPATH is set, folds that Stage-1 LoRA adapter into the base model on local SSD (/tmp/sft-merged)
# before running scripts/training/grpo/offline.py, then merges the final Stage-2 adapter too if MERGE_FINAL=1.
set -euo pipefail
dataset=$1 run_name=$2
shift 2
cd "$CODE_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DIST_SHARED_FILESYSTEM=0

base_model=""
if [[ -n "${SFT_ADAPTER_SUBPATH:-}" ]]; then
  echo "[ogrpo] $(date -u +%FT%TZ) merging Stage-1 adapter /outputs/$SFT_ADAPTER_SUBPATH -> /tmp/sft-merged"
  python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "/outputs/$SFT_ADAPTER_SUBPATH" \
    --output_dir /tmp/sft-merged \
    --dtype bfloat16
  base_model=/tmp/sft-merged
fi

python - "$OGRPO_RECIPE" /tmp/ogrpo-run.yaml "$dataset" "$base_model" <<'PY'
import sys, yaml
recipe, out, ds, base = sys.argv[1:]
cfg = yaml.safe_load(open(recipe))
cfg["dataset"] = [ds]
if base:
    cfg["model_name_or_path"] = base
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
PY

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l "${GPU_LOG_SECONDS:-30}" \
  | sed -u 's/^/[gpu] /' &
echo "[ogrpo] $(date -u +%FT%TZ) launching dataset=$dataset run=$run_name base=${base_model:-recipe-default}"
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py /tmp/ogrpo-run.yaml \
  --output_dir="/outputs/$run_name" "$@"
echo "[ogrpo] $(date -u +%FT%TZ) training exited 0; flushing bucket mount"
sync
sleep "${BUCKET_FLUSH_SECONDS:-120}"
echo "[ogrpo] $(date -u +%FT%TZ) done"
