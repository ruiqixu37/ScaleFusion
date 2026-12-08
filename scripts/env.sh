# Shared environment for ScaleFusion scripts on Polaris. Source me:
#   source scripts/env.sh
#
# Code lives in this repo (home); everything large lives on Eagle under $SF_FAST:
# the conda env (~6 GB, home has <7 GB free of its 45 GB quota), weights,
# third-party sources, run outputs and traces.

export SF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"   # physical path: pins a snapshot
export SF_FAST=${SF_FAST:-/lus/eagle/projects/lighthouse-purdue/xu2201/ScaleFusion}
export SF_ENV=${SF_ENV_OVERRIDE:-$SF_FAST/envs/sf-py39}
export SF_OPENSORA=$SF_FAST/third_party/Open-Sora
export SF_VIDEOSYS=$SF_FAST/third_party/VideoSys
export SF_WEIGHTS=$SF_FAST/weights
export SF_RUNS=$SF_FAST/runs
export HF_HOME=$SF_FAST/hf_cache
export PIP_CACHE_DIR=$SF_FAST/.cache/pip
export XDG_CACHE_HOME=$SF_FAST/.cache
export TORCH_HOME=$SF_FAST/.cache/torch
export TRITON_CACHE_DIR=$SF_FAST/.cache/triton
export PYTHONNOUSERSITE=1
export PATH=$SF_ENV/bin:$PATH
export PYTHONPATH=$SF_ROOT          # Open-Sora is an editable install; nothing else needed
export NSYS=${NSYS:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.9/compilers/bin/nsys}

# Rules 1-2 in scalefusion/comm.py: never block the host in work.wait(); handles own their buffers.
unset TORCH_NCCL_BLOCKING_WAIT NCCL_BLOCKING_WAIT
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export PYTHONFAULTHANDLER=1          # Python traceback on SIGSEGV

# Inside a PBS job: compute nodes reach the internet only through the proxy.
if [ -n "${PBS_JOBID:-}" ]; then
  export http_proxy=http://proxy.alcf.anl.gov:3128
  export https_proxy=http://proxy.alcf.anl.gov:3128
fi

# Tasks: exit 75 (agent re-queues the task) when a prerequisite file is missing.
sf_need() {
  local f
  for f in "$@"; do
    [ -e "$f" ] || { echo "[task] prerequisite missing: $f"; exit 75; }
  done
}

# Cross-node NCCL transport (bench/m0_comm.py compares the two). SF_NET=ofi (default)
# uses ALCF's AWS OFI NCCL plugin over Slingshot with the settings ALCF's own
# conda modules export; SF_NET=socket forces NCCL's TCP sockets on the hsn NICs.
sf_net_setup() {
  local mode=${SF_NET:-ofi}
  export NCCL_SOCKET_IFNAME=hsn
  if [ "$mode" = local ]; then
    unset NCCL_NET                  # single node: NVLink P2P only, no network plugin
  elif [ "$mode" = ofi ]; then
    local aws=${SF_AWS_OFI:-/soft/libraries/aws-ofi-nccl/v1.9.1-aws}
    export LD_LIBRARY_PATH=$aws/lib:/soft/libraries/hwloc/lib:${LD_LIBRARY_PATH:-}
    export NCCL_NET="AWS Libfabric"
    export NCCL_NET_GDR_LEVEL=PHB
    export NCCL_CROSS_NIC=1
    export NCCL_COLLNET_ENABLE=1
    export FI_CXI_DISABLE_HOST_REGISTER=1
    export FI_MR_CACHE_MONITOR=userfaultfd
    export FI_CXI_DEFAULT_CQ_SIZE=131072
    export FI_CXI_DEFAULT_TX_SIZE=131072
    export FI_CXI_RDZV_PROTO=alt_read
    export FI_CXI_RX_MATCH_MODE=software
    export FI_CXI_REQ_BUF_SIZE=16MB
    export FI_CXI_RDZV_GET_MIN=0
    export FI_CXI_SAFE_DEVMEM_COPY_THRESHOLD=16000
    export FI_CXI_RDZV_THRESHOLD=2000
  else
    export NCCL_NET=Socket
  fi
}
