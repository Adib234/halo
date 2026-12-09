#!/usr/bin/env bash
# Launch a single-GPU Halo SFT job (one H200) on HF Jobs. Unpacks the code snapshot over /workspace, replaces the
# dataset field in $SFT_RECIPE with $DATASET, and runs scripts/training/sft.py with output_dir /outputs/$RUN_NAME.
#
# Usage: CODE_COMMIT=<hash> DATASET=/data/sft/sql_sft_train.jsonl RUN_NAME=sft-r1 \
#   bash competition/sql/hf_jobs/launch_sft.sh [--key=value overrides...]
#   SFT_RECIPE (default examples/sft/gemma4/gemma4-26b-a4b-sql-lora-ep1.yaml), TIMEOUT (default 2h), FLAVOR (default h200).
# Mounts: snapshot repo /code, data repo /data (read-only), bucket /outputs (read-write).

source "$(dirname "$0")/common.sh"
require_commit
run_name=${RUN_NAME:-sft-$(date -u +%Y%m%d-%H%M%S)}
sft_recipe=${SFT_RECIPE:-examples/sft/gemma4/gemma4-26b-a4b-sql-lora-ep1.yaml}
submit_job /workspace sft.sh \
  --name halo-sql-sft --flavor "${FLAVOR:-h200}" --timeout "${TIMEOUT:-2h}" \
  -e HF_HOME=/tmp/hf -e SFT_RECIPE="$sft_recipe" \
  -v "hf://datasets/$DATA_REPO:/data:ro" -v "hf://buckets/$RUNS_BUCKET:/outputs" \
  -- "$TRAIN_IMAGE" "${DATASET:-/data/sft/sql_sft_train.jsonl}" "$run_name" "$@"
