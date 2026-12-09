#!/usr/bin/env bash
# Upload a code snapshot of one commit to the private code repo, as snapshots/<full commit>.tar.gz.
# Jobs unpack it into a writable directory and run from there, so they run this checkout's code
# (the sql environment, its recipe) rather than the Halo 1.3.1 inside the image.
#
# Usage: bash competition/sql/hf_jobs/snapshot_code.sh [commit-ish]   (default HEAD; prints the full hash)
#   then launch with CODE_COMMIT=<that hash>.
# The archive holds only tracked files of the commit (`git archive`): no .git, no untracked .env. It refuses
# a commit that tracks a .env file other than .env.example.

source "$(dirname "$0")/common.sh"
commit=$(git rev-parse --verify "${1:-HEAD}^{commit}")
if git ls-tree -r --name-only "$commit" | grep -E '(^|/)\.env($|\.)' | grep -vqx '.env.example'; then
  echo "refusing: $commit tracks a .env file" >&2
  exit 1
fi
archive=$(mktemp -d)/$commit.tar.gz
git archive --format=tar.gz -o "$archive" "$commit"
hf upload "$CODE_REPO" "$archive" "snapshots/$commit.tar.gz" --private \
  --commit-message "Snapshot $commit" >&2
rm -f "$archive"
echo "$commit"
