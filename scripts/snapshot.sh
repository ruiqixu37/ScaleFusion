#!/bin/bash
# Atomically publish the current code tree to $SF_FAST/code/current, which every
# queued task runs from, so edits in progress never race a running job.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
stamp=$(date +%Y%m%d-%H%M%S)
dst=$SF_FAST/code/snap-$stamp
mkdir -p "$SF_FAST/code"
rsync -a --exclude .git --exclude '__pycache__' --exclude 'results/raw' "$SF_ROOT/" "$dst.tmp/"
mv "$dst.tmp" "$dst"
ln -sfn "$dst" "$SF_FAST/code/current.tmp" && mv -T "$SF_FAST/code/current.tmp" "$SF_FAST/code/current"
# keep the last 8 snapshots
ls -d "$SF_FAST"/code/snap-* | sort | head -n -8 | xargs -r rm -rf
echo "snapshot -> $dst"
