#!/usr/bin/env bash
# Screen SQL training candidates against a served model: 4 samples each, then 4 more for the ones solved 0 of 4, then
# select_sql_training_rows.py keeps a candidate solved 1-3 of 4, or at least 1 of 8 after the second chance.
#
#   bash competition/sql/screen.sh --base_url http://localhost:8000/v1 --model <served-name> \
#       --candidates train_candidates.jsonl --out /tmp/screen [--database_root DIR] [--limit N]
#
# MAX_WORKERS (default 32) sets the concurrent episodes. Samples under the training recipe's rollout contract (thinking off, temperature 1.0). Writes screen.json, unsolved.jsonl,
# screen2.json, train.jsonl and train.report.json to --out.
set -euo pipefail

TRAINING_CONFIG="examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-sql-lora-ep1.yaml"
SAMPLES=4

BASE_URL="" MODEL="" CANDIDATES="" OUT="" DATABASE_ROOT="" LIMIT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base_url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --candidates) CANDIDATES="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --database_root) DATABASE_ROOT="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    *) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done
[[ -n "$BASE_URL" && -n "$MODEL" && -n "$CANDIDATES" && -n "$OUT" ]] || { echo "need --base_url --model --candidates --out" >&2; exit 2; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
CANDIDATES="$(cd "$(dirname "$CANDIDATES")" && pwd)/$(basename "$CANDIDATES")"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ENV_KWARGS=()
[[ -n "$DATABASE_ROOT" ]] && ENV_KWARGS=(--env_kwargs "{\"database_root\": \"$DATABASE_ROOT\"}")

screen() {  # screen <candidates file> <results file> <num_examples>
  python scripts/environments/inference/eval_env.py \
    --env_type sql --training_config "$TRAINING_CONFIG" \
    --dataset "$1" --prompt_field prompt --answer_field answer --context_fields db_id --id_field source_id \
    "${ENV_KWARGS[@]}" --base_url "$BASE_URL" --model "$MODEL" \
    --num_samples "$SAMPLES" --num_examples "$3" --output_path "$2" --max_workers "${MAX_WORKERS:-32}"
}
select_rows() { python scripts/environments/preparation/select_sql_training_rows.py --candidates "$CANDIDATES" --screen_results "$OUT/screen.json" "$@"; }

screen "$CANDIDATES" "$OUT/screen.json" "$LIMIT"
select_rows --write_unsolved "$OUT/unsolved.jsonl"
SECOND=()
if [[ -s "$OUT/unsolved.jsonl" ]]; then
  screen "$OUT/unsolved.jsonl" "$OUT/screen2.json" 0
  SECOND=(--second_screen_results "$OUT/screen2.json")
fi
select_rows "${SECOND[@]}" --output "$OUT/train.jsonl"
