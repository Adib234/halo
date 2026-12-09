#!/usr/bin/env bash
# Upload SQL data to the private dataset repo that jobs mount read-only at /data.
#
# Usage: bash competition/sql/hf_jobs/upload_data.sh <part>...
#   staging   every folder under $STAGING as laid out there (bird_train/, messy/, sql-dataset-v3/, ...):
#             a new database set or dataset version is one more folder in staging and one more run
#   synsql    synsql/<db_id>/<db_id>.sqlite from $SQLDATA/databases; with SYNSQL_IDS=<file of db_ids>
#             only those databases
#   bird      bird/<db_id>/<db_id>.sqlite, the BIRD mini-dev .sqlite files only (no CSVs, no -wal/-shm)
# e.g. SYNSQL_IDS=/tmp/synsql_needed.txt bash competition/sql/hf_jobs/upload_data.sh staging synsql bird
# `hf upload` splits a large folder into several commits; rerun the same command to resume.
# SQLDATA (default ~/learning/sqldata) and STAGING (default $SQLDATA/hf-staging) are the local roots.

source "$(dirname "$0")/common.sh"
SQLDATA=${SQLDATA:-$HOME/learning/sqldata}
STAGING=${STAGING:-$SQLDATA/hf-staging}

upload() {  # <local dir> <repo folder> <include glob>
  hf upload "$DATA_REPO" "$1" "$2" --repo-type dataset --private --include "$3" --commit-message "Upload $2"
}

# Hard-links the listed databases into a temp tree so one upload carries only them.
upload_synsql_subset() {
  local tree
  tree=$(mktemp -d "$SQLDATA/.synsql-upload.XXXXXX")  # same filesystem, for hard links
  trap 'rm -rf "$tree"' RETURN
  while read -r db || [[ -n $db ]]; do
    mkdir -p "$tree/$db"
    ln "$SQLDATA/databases/$db/$db.sqlite" "$tree/$db/$db.sqlite"
  done < "$SYNSQL_IDS"
  upload "$tree" synsql '*/*.sqlite'
}

(( $# )) || { sed -n '2,13p' "$0"; exit 2; }
for part in "$@"; do
  case $part in
    staging) hf upload "$DATA_REPO" "$STAGING" . --repo-type dataset --private --commit-message "Upload staging" ;;
    synsql) if [[ -n "${SYNSQL_IDS:-}" ]]; then upload_synsql_subset; else upload "$SQLDATA/databases" synsql '*/*.sqlite'; fi ;;
    bird) upload "$SQLDATA/bird_minidev/minidev/MINIDEV/dev_databases" bird '*/*.sqlite' ;;
    *) echo "unknown part: $part" >&2; exit 2 ;;
  esac
done
