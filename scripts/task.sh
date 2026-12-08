#!/bin/bash
# scripts/task.sh NAME < body    -- queue a task for the agent node (scripts/pbs/agent_node.pbs).
# The body runs with cwd = $SF_FAST/code/current (a snapshot: run scripts/snapshot.sh first)
# after `source scripts/env.sh`. Tasks run in name order.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
name=$1
Q=$SF_FAST/jobq
mkdir -p "$Q/inbox"
{
  echo '#!/bin/bash'
  echo 'set -o pipefail; ulimit -c 0; source scripts/env.sh; echo "[task] $SF_TASK on $(hostname) code=$(readlink -f .)"'
  cat
} > "$Q/inbox/.$name.tmp"
mv "$Q/inbox/.$name.tmp" "$Q/inbox/$name.sh"
echo "queued $Q/inbox/$name.sh"
