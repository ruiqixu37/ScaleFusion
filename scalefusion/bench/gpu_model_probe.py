"""Sustained per-GPU speed on the model itself, with no communication.

Every rank independently runs the stock single-GPU STDiT3 forward on the same
small workload for ~30 s and reports its median step time, plus nvidia-smi clocks,
power and throttle reasons sampled while busy. Identical work on every GPU, so any
spread is the hardware (or its power/thermal state), not the partition or the network.
  scripts/launch.sh NODES -- python -m scalefusion.bench.gpu_model_probe [--workload t-720p-51]
"""
import argparse
import json
import os
import socket
import statistics
import subprocess
import threading
import time

import torch
import torch.distributed as dist

from scalefusion import os_import

os_import.install()
from scalefusion.dist_utils import init_distributed  # noqa: E402
from scalefusion.workloads import make_inputs  # noqa: E402


def smi(local):
    try:
        return subprocess.run(["nvidia-smi", "-i", str(local), "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                               "clocks_throttle_reasons.active", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as ex:  # noqa: BLE001
        return f"err {ex}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="t-720p-51")
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()
    rank, world, local, device = init_distributed()
    model = os_import.load_stdit3(os.path.join(os.environ["SF_WEIGHTS"], "OpenSora-STDiT-v3"), device=device)
    inp = make_inputs(model, args.workload, device)
    samples = []
    stop = threading.Event()

    def sampler():
        while not stop.wait(5):
            samples.append(smi(local))

    with torch.no_grad():
        model(**inp)
        torch.cuda.synchronize()
        dist.barrier()
        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        ts = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            model(**inp)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        stop.set()
    row = {"rank": rank, "host": socket.gethostname(), "gpu": local, "median_s": statistics.median(ts),
           "smi_busy": samples[-1] if samples else smi(local)}
    rows = [None] * world
    dist.all_gather_object(rows, row)
    if rank == 0:
        best = min(r["median_s"] for r in rows)
        for r in rows:
            print(f"[model-probe] rank {r['rank']:2d} {r['host']} gpu{r['gpu']}  {r['median_s']:.3f} s/step "
                  f"({r['median_s'] / best:5.1%} of fastest)  busy: {r['smi_busy']}", flush=True)
        m = [r["median_s"] for r in rows]
        print(f"[model-probe] slowest/fastest = {max(m) / min(m):.3f}", flush=True)
        out = os.path.join(os.environ.get("SF_RUNS", "."), "gpu_probe")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"model-{os.environ.get('PBS_JOBID', 'local').split('.')[0]}.json"), "w") as f:
            json.dump(rows, f, indent=1)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
