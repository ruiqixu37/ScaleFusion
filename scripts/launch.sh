#!/bin/bash
# Launch one process per GPU inside a PBS job.
#   scripts/launch.sh NNODES [--net ofi|socket] [--nsys OUTPREFIX] -- python -m scalefusion.x args...
# Ranks get RANK/WORLD_SIZE/LOCAL_RANK from Cray PALS (PMI_RANK, PMI_SIZE,
# PALS_LOCAL_RANKID); scalefusion.dist_utils reads them. 4 GPUs per Polaris node.
set -euo pipefail
ulimit -c 0                      # never write core dumps (home quota is nearly full)
SF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$SF_ROOT/scripts/env.sh"
NNODES=$1; shift
NSYS_OUT=""
OFFSET=0
# One node: every peer is reached over NVLink, so do not load the network plugin at all
# (1-node launches with the AWS OFI plugin loaded segfaulted at NCCL init; 2-node ones did not).
[ "$NNODES" = 1 ] && export SF_NET=${SF_NET_1NODE:-local}
while [ $# -gt 0 ]; do
  case "$1" in
    --net) export SF_NET=$2; shift 2 ;;
    --nsys) NSYS_OUT=$2; shift 2 ;;
    --node-offset) OFFSET=$2; shift 2 ;;     # use nodes OFFSET..OFFSET+NNODES-1 of the job
    --) shift; break ;;
    *) break ;;
  esac
done
sf_net_setup
PPN=${PPN:-4}
NR=$((NNODES * PPN))
HOSTS=$SF_RUNS/hosts/${PBS_JOBID:-local}.$NNODES.$OFFSET
mkdir -p "$(dirname "$HOSTS")"
sort -u "$PBS_NODEFILE" | tail -n +$((OFFSET + 1)) | head -n "$NNODES" > "$HOSTS"
[ "$(wc -l < "$HOSTS")" -eq "$NNODES" ] || { echo "launch.sh: need $NNODES nodes from offset $OFFSET, job has $(sort -u "$PBS_NODEFILE" | wc -l)" >&2; exit 2; }
export MASTER_ADDR=$(head -1 "$HOSTS")
export MASTER_PORT=${MASTER_PORT:-$((20000 + RANDOM % 20000))}
cd "$SF_RUNS"
PRE=()
if [ -n "$NSYS_OUT" ]; then
  # Profile one rank only; SF_NSYS_RANK picks it.
  PRE=("$SF_ROOT/scripts/nsys_wrap.sh" "$NSYS_OUT")
fi
echo "[launch] nodes=$NNODES ranks=$NR net=${SF_NET:-ofi} master=$MASTER_ADDR:$MASTER_PORT cmd=$*"
mpiexec -n "$NR" --ppn "$PPN" --hostfile "$HOSTS" --cpu-bind depth -d 8 "${PRE[@]}" "$@"
