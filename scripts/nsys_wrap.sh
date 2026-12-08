#!/bin/bash
# nsys_wrap.sh OUTPREFIX cmd...   -- run `cmd` under Nsight Systems on selected ranks only.
# SF_NSYS_RANKS (space-separated, default "${SF_NSYS_RANK:-0}") picks the profiled ranks.
# Capture is limited to cudaProfilerStart/Stop, which the benchmark calls around the
# traced forwards; CUDA + NVTX tracing is all the breakdown needs.
out=$1; shift
me=${PMI_RANK:-0}
for r in ${SF_NSYS_RANKS:-${SF_NSYS_RANK:-0}}; do
  if [ "$me" = "$r" ]; then
    # NSYS is set by scripts/env.sh
    exec "${NSYS:-nsys}" profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop \
         -s none --cpuctxsw=none --cuda-memory-usage=false -f true -o "${out}.rank${me}" "$@"
  fi
done
exec "$@"
