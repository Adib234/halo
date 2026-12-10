#!/usr/bin/env bash
# Launch Stage-2 Halo Offline GRPO on HF Jobs (1x H200). Optionally merges a Stage-1 SFT LoRA adapter from
# /outputs/$SFT_ADAPTER_SUBPATH into google/gemma-4-E4B-it on local disk first, runs scripts/training/grpo/offline.py,
# and flushes the bucket mount cleanly before exit.
#
# Usage: CODE_COMMIT=<hash> DATASET=/data/offline_grpo/e4b_sql_offline_grpo.jsonl RUN_NAME=e4b-ogrpo-r1 \
#   SFT_ADAPTER_SUBPATH=e4b-sft-r1/checkpoint-124 bash competition/sql/hf_jobs/launch_offline_grpo.sh [--key=value...]
source "$(dirname "$0")/common.sh"
require_commit
run_name=${RUN_NAME:-ogrpo-$(date -u +%Y%m%d-%H%M%S)}
recipe=${OGRPO_RECIPE:-examples/grpo/offline/gemma4/offline-grpo-gemma4-e4b-sql-lora.yaml}
submit_job /workspace offline_grpo.sh \
  --name halo-sql-ogrpo --flavor "${FLAVOR:-h200}" --timeout "${TIMEOUT:-120m}" \
  -e HF_HOME=/tmp/hf -e OGRPO_RECIPE="$recipe" -e SFT_ADAPTER_SUBPATH="${SFT_ADAPTER_SUBPATH:-}" \
  -v "hf://datasets/$DATA_REPO:/data:ro" -v "hf://buckets/$RUNS_BUCKET:/outputs" \
  -- "$TRAIN_IMAGE" "${DATASET:-/data/offline_grpo/e4b_sql_offline_grpo.jsonl}" "$run_name" "$@"
