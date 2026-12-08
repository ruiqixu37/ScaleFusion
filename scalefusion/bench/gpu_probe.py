"""Per-GPU speed probe: a multi-GPU step runs at the pace of its slowest GPU.

Every rank times a bf16 GEMM loop (compute-bound) and a large bf16 add (memory-bound)
on its own GPU, concurrently, and rank 0 prints one row per rank plus the spread.
Polaris traces showed one GPU in a pair of nodes ~20-25% slower on identical kernels,
which sets the step time of every system in that allocation.
  scripts/launch.sh NODES -- python -m scalefusion.bench.gpu_probe
"""
import json
import os
import socket

import torch
import torch.distributed as dist

from scalefusion.dist_utils import init_distributed


def bench(fn, iters):
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / 1e3 / iters


def main():
    rank, world, local, device = init_distributed()
    n = 8192
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    x = torch.randn(1 << 28, device=device, dtype=torch.bfloat16)      # 512 MiB
    y = torch.randn_like(x)
    dist.barrier()
    t_mm = bench(lambda: a @ b, 50)
    t_add = bench(lambda: x + y, 50)
    clocks = {}
    try:
        import subprocess
        q = subprocess.run(["nvidia-smi", "-i", str(local), "--query-gpu=clocks.sm,clocks.max.sm,clocks.mem,power.draw,"
                            "power.limit,temperature.gpu,clocks_throttle_reasons.active", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        clocks = {"nvidia_smi": q}
    except Exception as ex:  # noqa: BLE001
        clocks = {"nvidia_smi_error": str(ex)}
    row = {"rank": rank, "host": socket.gethostname(), "gpu": local,
           "gemm_TFLOPS": 2 * n ** 3 / t_mm / 1e12, "add_GBps": 3 * x.numel() * 2 / t_add / 1e9, **clocks}
    rows = [None] * world
    dist.all_gather_object(rows, row)
    if rank == 0:
        best = max(r["gemm_TFLOPS"] for r in rows)
        for r in rows:
            print(f"[gpu] rank {r['rank']:2d} {r['host']} gpu{r['gpu']}  GEMM {r['gemm_TFLOPS']:6.1f} TFLOPS "
                  f"({r['gemm_TFLOPS'] / best:5.1%})  add {r['add_GBps']:6.0f} GB/s  {r.get('nvidia_smi', '')}", flush=True)
        g = [r["gemm_TFLOPS"] for r in rows]
        print(f"[gpu] slowest/fastest GEMM = {min(g) / max(g):.3f}", flush=True)
        out = os.path.join(os.environ.get("SF_RUNS", "."), "gpu_probe")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"gpu-{os.environ.get('PBS_JOBID', 'local').split('.')[0]}.json"), "w") as f:
            json.dump(rows, f, indent=1)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
