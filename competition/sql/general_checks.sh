#!/usr/bin/env bash
# General-skill regression checks for a served model, thinking off, greedy: IFEval, GSM8K and a fixed 500-question
# MMLU-Pro sample (lm-evaluation-harness), and Halo's native_math environment on GSM8K. For our own containers: it
# installs lm_eval into a virtualenv under --out when the python on PATH has none. Not part of the judges' path.
#
#   bash competition/sql/general_checks.sh --base_url http://localhost:8000/v1 --model <served-name> --out DIR \
#       [--limit N] [--stage all|lm_eval|native_math]
#
# The API key is read from OPENAI_API_KEY. EXTRA_BODY (JSON) is laid over every request body, for an endpoint's own
# options. Writes DIR/general_checks.json with the four scores.
set -euo pipefail

BASE_URL="" MODEL="" OUT="" LIMIT=0 STAGE=all
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base_url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done
[[ -n "$BASE_URL" && -n "$MODEL" && -n "$OUT" ]] || { echo "need --base_url --model --out" >&2; exit 2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$STAGE" == all || "$STAGE" == lm_eval ]]; then
  LM_EVAL_PYTHON="${LM_EVAL_PYTHON:-python}"
  if ! "$LM_EVAL_PYTHON" -c "import lm_eval" 2>/dev/null; then
    LM_EVAL_PYTHON="$OUT/lmeval-venv/bin/python"
    if [[ ! -x "$LM_EVAL_PYTHON" ]]; then
      uv venv -q --python "$(command -v python)" "$OUT/lmeval-venv"
      uv pip install -q --python "$LM_EVAL_PYTHON" "lm_eval[api,ifeval]"
    fi
  fi
  "$LM_EVAL_PYTHON" "$HERE/lm_eval_checks.py" --base_url "$BASE_URL" --model "$MODEL" \
    --output "$OUT/lm_eval.json" --limit "$LIMIT"
fi

if [[ "$STAGE" == all || "$STAGE" == native_math ]]; then
  python - "$OUT/gsm8k_test.jsonl" <<'PY'
import json
import sys

from datasets import load_dataset

with open(sys.argv[1], "w") as handle:
    for row in load_dataset("openai/gsm8k", "main", split="test"):
        answer = row["answer"].split("####")[-1].strip().replace(",", "")
        handle.write(json.dumps({"prompt": row["question"], "answer": answer}) + "\n")
PY
  cd "$REPO_ROOT"
  python scripts/environments/inference/eval_env.py \
    --env_type native_math --training_config "$HERE/native_math_nothink.yaml" \
    --dataset "$OUT/gsm8k_test.jsonl" --prompt_field prompt --answer_field answer \
    --base_url "$BASE_URL" --model "$MODEL" --temperature 0 --top_p 1.0 --num_samples 1 --num_examples "$LIMIT" \
    --output_path "$OUT/native_math_gsm8k.json" 2>&1 | tee "$OUT/native_math_gsm8k.log"
fi

python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
scores = {}
if (out / "lm_eval.json").exists():
    scores.update(json.loads((out / "lm_eval.json").read_text())["scores"])
if (out / "native_math_gsm8k.json").exists():
    rows = json.loads((out / "native_math_gsm8k.json").read_text())
    scores["native_math_gsm8k"] = sum(bool(row["samples"][0].get("success")) for row in rows) / len(rows)
(out / "general_checks.json").write_text(json.dumps(scores, indent=2) + "\n")
print("GENERAL CHECKS", json.dumps(scores, indent=2))
PY
