#!/usr/bin/env bash
# Score ONE served model (OpenAI-compatible endpoint) on ONE text-to-SQL split for ONE seed.
#
#   bash competition/eval_sql.sh --base_url http://localhost:8000/v1 --model <served-name> \
#       --split bird --seed 0 --out /tmp/sql-eval [--max_turns N] [--limit N] [--data_root DIR [--questions FILE]]
#
# Runs in the public Halo image and installs nothing: questions and databases come from a Hugging Face dataset repo
# through huggingface_hub (HF_TOKEN is read when set), then scripts/environments/inference/eval_env.py grades
# the `sql` environment under the training recipe's rollout contract (thinking off). Results go to --out, which must
# lie outside the repository.
set -euo pipefail

HF_DATA_REPO="${HF_DATA_REPO:-adib233/halo-sql-data}"   # dataset repo holding the layout below; private until the final push
TRAINING_CONFIG="examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-sql-lora-ep1.yaml"
QUERY_TIMEOUT=60
TEMPERATURE=1.0
TOP_P=0.95

# split -> "questions file in the repo|database directory in the repo". Edit here when the repo layout changes.
declare -A SPLITS=(
  [bird]="sql-dataset-v3/bird_test.jsonl|bird"
  [synsql]="sql-dataset-v3/synsql_test.jsonl|synsql"
  [messy]="sql-dataset-v3/messy_test.jsonl|messy"
  [val_synsql]="sql-dataset-v3/synsql_validation.jsonl|synsql"
  [val_bird]="sql-dataset-v3/bird_validation.jsonl|bird_train"
)

usage() {
  sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//' >&2
  echo "splits: ${!SPLITS[*]}" >&2
  exit 2
}

BASE_URL="" MODEL="" SPLIT="" SEED="" OUT="" MAX_TURNS="" LIMIT=0 DATA_ROOT="" QUESTIONS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base_url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --max_turns) MAX_TURNS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --data_root) DATA_ROOT="$2"; shift 2 ;;
    --questions) QUESTIONS="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done
[[ -n "$BASE_URL" && -n "$MODEL" && -n "$SPLIT" && -n "$SEED" && -n "$OUT" ]] || usage
[[ -n "${SPLITS[$SPLIT]:-}" ]] || { echo "unknown split '$SPLIT'; choose from: ${!SPLITS[*]}" >&2; exit 2; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
case "$OUT/" in "$REPO_ROOT"/*) echo "--out must be outside the repository ($REPO_ROOT)" >&2; exit 2 ;; esac

QUESTIONS_IN_REPO="${SPLITS[$SPLIT]%%|*}"
DB_DIR="${SPLITS[$SPLIT]##*|}"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n "$DATA_ROOT" ]]; then
  # A directory laid out like the dataset repo; --questions names a questions file that is not at the repo's path.
  DATABASE_ROOT="$DATA_ROOT/$DB_DIR"
  QUESTIONS_FILE="${QUESTIONS:-$DATA_ROOT/$QUESTIONS_IN_REPO}"
else
  DATA_DIR="$OUT/data/$SPLIT"
  mkdir -p "$DATA_DIR"
  python - "$HF_DATA_REPO" "$QUESTIONS_IN_REPO" "$DB_DIR" "$DATA_DIR" <<'PY'
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_download

repo, questions, db_dir, data_dir = sys.argv[1:5]
path = hf_hub_download(repo, questions, repo_type="dataset", local_dir=data_dir)
with open(path) as handle:
    db_ids = {json.loads(line)["db_id"] for line in handle if line.strip()}
prefixes = tuple(f"{db_dir}/{db_id}/" for db_id in db_ids)
files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefixes)]
missing = sorted(db_ids - {f.split("/")[1] for f in files})
if missing:
    raise SystemExit(f"{repo} has no {db_dir}/ database for {len(missing)} db_ids, e.g. {missing[:3]}")
with ThreadPoolExecutor(16) as pool:
    list(pool.map(lambda f: hf_hub_download(repo, f, repo_type="dataset", local_dir=data_dir), files))
print(f"downloaded {len(files)} files for {len(db_ids)} databases from {repo}")
PY
  DATABASE_ROOT="$DATA_DIR/$DB_DIR"
  QUESTIONS_FILE="$DATA_DIR/$QUESTIONS_IN_REPO"
fi
[[ -f "$QUESTIONS_FILE" ]] || { echo "no questions file at $QUESTIONS_FILE" >&2; exit 1; }
[[ -d "$DATABASE_ROOT" ]] || { echo "no database directory at $DATABASE_ROOT" >&2; exit 1; }

RESULTS="$OUT/results_${SPLIT}_seed${SEED}.json"
ARGS=(
  --env_type sql
  --training_config "$TRAINING_CONFIG"
  --dataset "$QUESTIONS_FILE" --prompt_field prompt --answer_field answer
  --context_fields db_id --id_field source_id
  --env_kwargs "{\"database_root\": \"$DATABASE_ROOT\", \"query_timeout\": $QUERY_TIMEOUT}"
  --base_url "$BASE_URL" --model "$MODEL"
  --temperature "$TEMPERATURE" --top_p "$TOP_P" --seed "$SEED"
  --num_examples "$LIMIT" --num_samples 1 --max_workers "${MAX_WORKERS:-32}"
  --output_path "$RESULTS"
  --save_trajectories "$OUT/trajectories_${SPLIT}_seed${SEED}.jsonl"
)
[[ -n "$MAX_TURNS" ]] && ARGS+=(--max_turns "$MAX_TURNS")
python scripts/environments/inference/eval_env.py "${ARGS[@]}" 2>&1 | tee "$OUT/eval_${SPLIT}_seed${SEED}.log"

python - "$RESULTS" "$OUT/summary_${SPLIT}_seed${SEED}.json" "$SPLIT" "$SEED" "$MODEL" <<'PY'
import json
import sys

results_path, summary_path, split, seed, model = sys.argv[1:6]
rows = json.load(open(results_path))
first = [row["samples"][0] for row in rows]
solved = sum(bool(sample.get("success")) for sample in first)
errors = sum("generation_error" in sample for sample in first)
summary = {
    "split": split,
    "seed": int(seed),
    "model": model,
    "n": len(rows),
    "solved": solved,
    "accuracy": solved / len(rows),  # a generation error counts as unsolved
    "generation_errors": errors,
    "invalid": sum("error" in sample for sample in first),
}
json.dump(summary, open(summary_path, "w"), indent=2)
print(f"\nACCURACY {split} seed={seed}: {summary['accuracy']:.4f} ({solved}/{len(rows)}, generation_errors={errors})")
print(f"summary: {summary_path}")
PY
