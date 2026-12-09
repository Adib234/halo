#!/usr/bin/env bash
# In-job entry of the eval client (hopper image, CPU flavor), run from the snapshot by launch_eval.sh.
# Runs eval_env.py against the server under the SQL recipe's contract, once per pass in EVAL_PASSES
# ("<num_examples>:<num_samples>:<max_workers>", space-separated), and prints each pass's wall time.
# Args: <dataset path> <run name> [extra eval_env.py flags...]
set -euo pipefail
source "$CODE_DIR/competition/sql/hf_jobs/job/network.sh"
dataset=$1 run_name=$2
shift 2
cd "$CODE_DIR"
render_config "$dataset" /data/synsql
wait_for_server "${SERVER_WAIT_SECONDS:-2400}"
out="/outputs/$run_name"
mkdir -p "$out"
for pass in ${EVAL_PASSES:-10:1:32}; do
  IFS=: read -r examples samples workers <<< "$pass"
  name="n${examples}-k${samples}-w${workers}"
  start=$(date +%s)
  python scripts/environments/inference/eval_env.py \
    --training_config "$RUN_CONFIG" \
    --dataset "$dataset" --context_fields db_id \
    --base_url "$SERVER_URL/v1" --model "$MODEL" \
    --num_examples "$examples" --num_samples "$samples" --max_workers "$workers" \
    --output_path "$out/$name.json" --save_trajectories "$out/$name.trajectories.jsonl" \
    "$@"
  echo "[eval] pass $name: $(( $(date +%s) - start )) s wall for $(( examples * samples )) episodes"
done
