#!/usr/bin/env bash
# Cancel this project's HF jobs (label $JOB_LABEL) that are still scheduling or running, then list what is left.
#
# Usage: bash competition/sql/hf_jobs/stop_jobs.sh [job_id...]   (no ids: every running job of the project)

source "$(dirname "$0")/common.sh"
ids=("$@")
if (( ${#ids[@]} == 0 )); then
  while read -r id; do [[ -n $id ]] && ids+=("$id"); done \
    < <(hf jobs ps --status running,scheduling --label "$JOB_LABEL" -q)
fi
for id in ${ids[@]+"${ids[@]}"}; do
  echo "cancel $id"
  hf jobs cancel "$id"
done
hf jobs ps --status running,scheduling
