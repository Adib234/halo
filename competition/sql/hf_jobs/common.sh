# Settings and helpers shared by the HF Jobs scripts in this directory; each launcher sources it.
# Every value can be overridden from the environment.

HF_USER=${HF_USER:-adib233}
CODE_REPO=${CODE_REPO:-$HF_USER/halo-sql-code}    # private model repo: snapshots/<commit>.tar.gz
DATA_REPO=${DATA_REPO:-$HF_USER/halo-sql-data}    # private dataset repo, mounted read-only at /data
RUNS_BUCKET=${RUNS_BUCKET:-$HF_USER/halo-runs}    # private bucket, mounted read-write at /outputs
NETWORK_GROUP=${NETWORK_GROUP:-halo-sql}
SERVER_ALIAS=${SERVER_ALIAS:-vllm}
TRAINER_ALIAS=${TRAINER_ALIAS:-trainer}
SERVER_PORT=${SERVER_PORT:-8000}
GROUP_PORT=${GROUP_PORT:-51216}
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}
SERVER_IMAGE=${SERVER_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1}
TRAIN_IMAGE=${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.1}
RECIPE=${RECIPE:-examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-sql-lora-ep1.yaml}
JOB_LABEL=${JOB_LABEL:-project=halo-sql}

set -euo pipefail

require_commit() {
  [[ -n "${CODE_COMMIT:-}" ]] || { echo "Set CODE_COMMIT to a commit uploaded with snapshot_code.sh" >&2; exit 2; }
  if [[ ! "$CODE_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    CODE_COMMIT=$(git rev-parse --verify "$CODE_COMMIT^{commit}")
  fi
}

# Submits a detached job that unpacks the snapshot into $code_dir and runs job/<entry> from it with the given args.
# Usage: submit_job <code_dir> <entry> <hf jobs run flags...> -- <image> [entry args...]
# DRY_RUN=1 prints the resolved job instead of submitting it.
submit_job() {
  local code_dir=$1 entry=$2
  shift 2
  local flags=()
  while [[ $1 != -- ]]; do flags+=("$1"); shift; done
  shift
  local image=$1 mode=(--detach -q)
  shift
  [[ -z "${DRY_RUN:-}" ]] || mode=(--dry-run)
  local boot='set -e; echo "[boot] $(date -u +%FT%TZ) unpacking $CODE_COMMIT"; mkdir -p "$CODE_DIR"
tar -xzf "/code/snapshots/$CODE_COMMIT.tar.gz" -C "$CODE_DIR"
exec bash "$CODE_DIR/competition/sql/hf_jobs/job/$0" "$@"'
  HF_TOKEN="$(<"${HF_HOME:-$HOME/.cache/huggingface}/token")" hf jobs run "${mode[@]}" \
    --secrets HF_TOKEN \
    --label "$JOB_LABEL" \
    -e CODE_COMMIT="$CODE_COMMIT" -e CODE_DIR="$code_dir" \
    -e MODEL="$MODEL" -e SERVER_ALIAS="$SERVER_ALIAS" -e TRAINER_ALIAS="$TRAINER_ALIAS" \
    -e SERVER_PORT="$SERVER_PORT" -e GROUP_PORT="$GROUP_PORT" -e RECIPE="$RECIPE" \
    -v "hf://$CODE_REPO:/code" \
    "${flags[@]}" \
    "$image" -- bash -c "$boot" "$entry" "$@"
}
