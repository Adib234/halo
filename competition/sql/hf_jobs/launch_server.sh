#!/usr/bin/env bash
# Start the vLLM rollout server (one H200) in network group $NETWORK_GROUP under alias $SERVER_ALIAS,
# serving $MODEL with the SQL recipe's flags and the snapshot's chat template. Prints the job id.
#
# Usage: CODE_COMMIT=<hash> bash competition/sql/hf_jobs/launch_server.sh [extra vllm serve flags...]
#   TIMEOUT (default 60m), FLAVOR (default h200), NETWORK_GROUP, SERVER_ALIAS, MODEL: see common.sh.
# Trainer and eval jobs in the same group reach it at http://${HF_NETWORK_GROUP_PREFIX}$SERVER_ALIAS:8000.
# One server can serve several clients in turn (eval, screen, then a trainer); a trainer joins its weight-sync group.

source "$(dirname "$0")/common.sh"
require_commit
submit_job /tmp/halo server.sh \
  --name halo-sql-vllm --flavor "${FLAVOR:-h200}" --timeout "${TIMEOUT:-60m}" \
  --network-group "$NETWORK_GROUP" --network-alias "$SERVER_ALIAS" \
  -e HF_HOME=/tmp/hf \
  -- "$SERVER_IMAGE" "$@"
