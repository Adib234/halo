# Sourced by the trainer and eval entries: the server URL in the network group, a wait for its /health, and the
# rendered training config.

[[ -n "${HF_NETWORK_GROUP_HOSTNAME:-}" ]] || { echo "not in a network group" >&2; exit 1; }
# The prefix can be empty: the group's DNS search domain then resolves the bare alias.
SERVER_HOST="${HF_NETWORK_GROUP_PREFIX-}$SERVER_ALIAS"
SERVER_URL="http://$SERVER_HOST:$SERVER_PORT"
RUN_CONFIG=/tmp/run-config.yaml

wait_for_server() {  # <timeout seconds>
  local deadline=$(( $(date +%s) + $1 ))
  until curl -sf "$SERVER_URL/health" >/dev/null; do
    if (( $(date +%s) > deadline )); then
      echo "[wait] $SERVER_URL not healthy after $1 s" >&2
      exit 1
    fi
    sleep 10
  done
  echo "[wait] $(date -u +%FT%TZ) $SERVER_URL is healthy"
}

render_config() {  # <dataset> <database_root>
  python "$CODE_DIR/competition/sql/hf_jobs/job/render_config.py" \
    "$CODE_DIR/$RECIPE" "$RUN_CONFIG" "$SERVER_URL" "$GROUP_PORT" "$1" "$2"
}
