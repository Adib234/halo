#!/usr/bin/env bash
# Start an eval client (hopper image) in network group $NETWORK_GROUP that runs
# scripts/environments/inference/eval_env.py against the server under the SQL recipe's contract (thinking off).
# Results and trajectories go to /outputs/$RUN_NAME/ in the bucket. Prints the job id.
#
# Usage: CODE_COMMIT=<hash> bash competition/sql/hf_jobs/launch_eval.sh [extra eval_env.py flags...]
#   DATASET (default /data/sql-dataset-v3/synsql_test.jsonl), RUN_NAME (default eval-<UTC time>),
#   EVAL_PASSES (default "10:1:32"): space-separated <num_examples>:<num_samples>:<max_workers> passes,
#   each timed, e.g. "10:1:32 8:8:64" adds a 64-episode throughput pass.
#   TIMEOUT (default 45m), FLAVOR (default a100-large: no CPU flavor is placed
#   beside an H200 in a network group; the client uses no GPU). For BIRD rows pass --env_kwargs '{"database_root":"/data/bird"}'.

source "$(dirname "$0")/common.sh"
require_commit
run_name=${RUN_NAME:-eval-$(date -u +%Y%m%d-%H%M%S)}
submit_job /workspace eval.sh \
  --name halo-sql-eval --flavor "${FLAVOR:-a100-large}" --timeout "${TIMEOUT:-45m}" \
  --network-group "$NETWORK_GROUP" --network-alias "${EVAL_ALIAS:-eval}" \
  -e HF_HOME=/tmp/hf -e EVAL_PASSES="${EVAL_PASSES:-10:1:32}" \
  -v "hf://datasets/$DATA_REPO:/data:ro" -v "hf://buckets/$RUNS_BUCKET:/outputs" \
  -- "$TRAIN_IMAGE" "${DATASET:-/data/sql-dataset-v3/synsql_test.jsonl}" "$run_name" "$@"
