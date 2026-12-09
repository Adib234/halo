#!/usr/bin/env bash
# Start the environmental GRPO trainer (one H200) in network group $NETWORK_GROUP under alias $TRAINER_ALIAS,
# against the server launch_server.sh started. Unpacks the snapshot over /workspace, renders $RECIPE with the
# server URL, DATASET and database_root /data/synsql, waits for the server's /health, then runs
# scripts/training/grpo/environmental.py with output_dir /outputs/$RUN_NAME. Prints the job id.
#
# Usage: CODE_COMMIT=<hash> bash competition/sql/hf_jobs/launch_trainer.sh [--key=value overrides...]
#   DATASET (default /data/sql-dataset-v3/train_candidates.jsonl), RUN_NAME (default sql-<UTC time>),
#   DATABASE_ROOT (default /data/synsql; /data/bird_train for BIRD-train rows), or LOCAL_DATABASES="/data/synsql
#   /data/bird_train" to copy the dataset's databases from those mounts to local disk under one root, TIMEOUT (default 45m),
#   FLAVOR (default h200).
#   e.g. smoke: ... launch_trainer.sh --max_steps=2 --gradient_accumulation_steps=16 --save_strategy=no --report_to=none
# Mounts: snapshot repo /code, data repo /data (read-only), bucket /outputs (read-write).

source "$(dirname "$0")/common.sh"
require_commit
run_name=${RUN_NAME:-sql-$(date -u +%Y%m%d-%H%M%S)}
submit_job /workspace trainer.sh \
  --name halo-sql-trainer --flavor "${FLAVOR:-h200}" --timeout "${TIMEOUT:-45m}" \
  --network-group "$NETWORK_GROUP" --network-alias "$TRAINER_ALIAS" \
  -e HF_HOME=/tmp/hf -e DATABASE_ROOT="${DATABASE_ROOT:-/data/synsql}" -e LOCAL_DATABASES="${LOCAL_DATABASES:-}" \
  -v "hf://datasets/$DATA_REPO:/data:ro" -v "hf://buckets/$RUNS_BUCKET:/outputs" \
  -- "$TRAIN_IMAGE" "${DATASET:-/data/sql-dataset-v3/train_candidates.jsonl}" "$run_name" "$@"
