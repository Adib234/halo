#!/usr/bin/env bash
# Copy a merged checkpoint from the HF runs bucket (/outputs/<subpath>) into a private HF model repo on HF's own
# network (fast, no local 50 GB round-trip). Creates the repo as private if it does not exist.
#
# Usage: bash competition/sql/hf_jobs/promote_checkpoint.sh <bucket_subpath> <target_model_repo> [revision_msg]
#   e.g.: bash competition/sql/hf_jobs/promote_checkpoint.sh sft-r1/checkpoint-114 adib233/gemma4-sql-sft-ep1
set -euo pipefail
source "$(dirname "$0")/common.sh"
subpath=${1:?need bucket subpath, e.g. sft-r1/checkpoint-114}
target=${2:?need target HF model repo, e.g. adib233/gemma4-sql-sft-ep1}
msg=${3:-"Promote merged checkpoint from $RUNS_BUCKET/$subpath"}

hf repos create "$target" --repo-type model --private --exist-ok >/dev/null
cmd='set -euo pipefail
src="/outputs/$1" target="$2" msg="$3"
test -d "$src" || { echo "missing $src" >&2; ls -la /outputs >&2; exit 1; }
echo "[promote] uploading $src -> $target"
ls -lh "$src" | head -25
python - "$src" "$target" "$msg" <<PY
import sys
from huggingface_hub import HfApi
src, target, msg = sys.argv[1:]
api = HfApi()
api.upload_folder(folder_path=src, repo_id=target, repo_type="model", commit_message=msg, ignore_patterns=["optimizer*", "rng_state*", "scheduler*", "trainer_state*", "prefetch_*", "resume_adapter*"])
print("[promote] DONE", target)
PY'

HF_TOKEN="$(<"${HF_HOME:-$HOME/.cache/huggingface}/token")" hf jobs run --detach -q \
  --secrets HF_TOKEN \
  --label "$JOB_LABEL" \
  --name halo-sql-promote --flavor cpu-performance --timeout 30m \
  -v "hf://buckets/$RUNS_BUCKET:/outputs:ro" \
  "$TRAIN_IMAGE" -- bash -c "$cmd" _ "$subpath" "$target" "$msg"
