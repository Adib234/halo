#!/usr/bin/env bash
# In-job entry of the vLLM rollout server (vLLM image), run from the unpacked snapshot by launch_server.sh.
# Serves $MODEL with the flags the SQL recipe's header names, the chat template coming from the snapshot.
set -euo pipefail
echo "[server] $(date -u +%FT%TZ) starting vllm serve $MODEL on :$SERVER_PORT"
export VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0
export NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_SOCKET_IFNAME=^lo,docker,veth NCCL_DEBUG=WARN
exec vllm serve "$MODEL" \
  --port "$SERVER_PORT" \
  --dtype auto \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}" \
  --weight-transfer-config '{"backend":"nccl"}' \
  --moe-backend triton \
  --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --chat-template "$CODE_DIR/jinja-templates/gemma4/gemma4-reasoning-effort.jinja" \
  "$@"
