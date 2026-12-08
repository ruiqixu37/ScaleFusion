"""One timed forward per sampling step.

  scripts/launch.sh NODES -- python -m scalefusion.bench.step --workload 8s-1080p \
      --systems sf,intra,dsp,dsp-vs,os-fix --out $SF_RUNS/results/bench.jsonl

System specs (comma-separated; ':' adds arguments):
  sf[:NT,NS,LT,LS[,m]]   ScaleFusion (default 4,4,1,3; 'm' merges unlifted blocks per slice)
  intra[:NT,NS[,m]]      intra-layer scheduling only (L_T = L_S = 0; default 4,4)
  dsp                    block-boundary DSP: the ScaleFusion driver with N_T = N_S = 1, L_T = L_S = 0
  dsp-vs                 DSP with VideoSys's placement (scalefusion.baselines.dsp_ref)
  os | os-fix            Open-Sora v1.2's own sequence parallelism (stock / cross-attention fix)
  single                 stock single-GPU forward (world size 1)
  sync:NT,NS,LT,LS       ScaleFusion driver with blocking transfers (async off)

Per system: empty_cache, `--warmup` forwards, reset peak stats, `--iters` timed
forwards (barrier + synchronize before and after each; wall clock on rank 0),
then the median. Block-stack time comes from CUDA events (ScaleFusion: after the
prologue / before the epilogue; baselines: hooks on the first spatial and last
temporal block), maximum over ranks. Peak memory: max_memory_reserved and
max_memory_allocated, maximum over ranks. Outputs are compared with the first
system's output (bf16 tolerance) as a sanity check. Results append to a JSONL
file, one line per (workload, system, P); existing lines are skipped unless
--force. With --trace, one system is run under cudaProfilerStart/Stop with each
traced forward in an NVTX range "fwd:<system>:<k>" (launch with --nsys).
"""
import argparse
import datetime
import json
import os
import statistics
import subprocess
import time

import torch
import torch.distributed as dist

from scalefusion import os_import

os_import.install()
from scalefusion.adapter import ScaleFusionSTDiT3  # noqa: E402
from scalefusion.dist_utils import allreduce_max, init_distributed, log0  # noqa: E402
from scalefusion.workloads import describe, make_inputs  # noqa: E402


def parse_system(spec):
    name, _, arg = spec.partition(":")
    vals = [a for a in arg.split(",") if a] if arg else []
    merge = "m" in vals
    align = "a" in vals
    cap = "c" in vals
    nums = [int(v) for v in vals if v not in ("m", "a", "c")]
    if name == "sf":
        NT, NS, LT, LS = (nums + [4, 4, 1, 3][len(nums):])[:4]
        return dict(kind="sf", NT=NT, NS=NS, LT=LT, LS=LS, merge=merge, async_op=True, align=align, cap=cap)
    if name == "sync":
        NT, NS, LT, LS = (nums + [4, 4, 0, 0][len(nums):])[:4]
        return dict(kind="sf", NT=NT, NS=NS, LT=LT, LS=LS, merge=merge, async_op=False)
    if name == "intra":
        NT, NS = (nums + [4, 4][len(nums):])[:2]
        return dict(kind="sf", NT=NT, NS=NS, LT=0, LS=0, merge=merge, async_op=True, align=align, cap=cap)
    if name == "dsp":
        return dict(kind="sf", NT=1, NS=1, LT=0, LS=0, merge=False, async_op=True)
    if name in ("dsp-vs", "os", "os-fix", "single"):
        return dict(kind=name)
    raise ValueError(f"unknown system {spec}")


class BlockTimer:
    """CUDA events at the first spatial block's entry and the last temporal block's exit."""

    def __init__(self, model):
        self.start = self.end = None
        self.h = [model.spatial_blocks[0].register_forward_pre_hook(self._pre),
                  model.temporal_blocks[-1].register_forward_hook(self._post)]

    def _pre(self, mod, args):
        if self.start is None:
            self.start = torch.cuda.Event(enable_timing=True)
            self.start.record()

    def _post(self, mod, args, out):
        self.end = torch.cuda.Event(enable_timing=True)
        self.end.record()

    def reset(self):
        self.start = self.end = None

    def elapsed(self):
        if self.start is None or self.end is None:
            return None
        self.end.synchronize()
        return self.start.elapsed_time(self.end) / 1e3

    def remove(self):
        for h in self.h:
            h.remove()


def build(model, cfg, P):
    k = cfg["kind"]
    if k == "sf":
        return ScaleFusionSTDiT3(model, NT=cfg["NT"], NS=cfg["NS"], LT=cfg["LT"], LS=cfg["LS"],
                                 merge=cfg["merge"], async_op=cfg["async_op"], nvtx=cfg.get("nvtx", False),
                                 align=cfg.get("align", False), cap=cfg.get("cap", False))
    if k == "dsp-vs":
        from scalefusion.baselines.dsp_ref import DSPVideoSys
        return DSPVideoSys(model)
    if k in ("os", "os-fix"):
        from scalefusion.baselines.os_ulysses import OpenSoraUlysses
        return OpenSoraUlysses(model, fix_xattn=(k == "os-fix"))
    if k == "single":
        if P != 1:
            raise ValueError("single needs world size 1")
        return lambda **kw: model(**kw)
    raise ValueError(k)


def git_rev(root):
    try:
        return subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def gpu_probe_summary():
    """Per-GPU speed of this allocation from bench/gpu_probe.py (run at agent start), if present."""
    jid = os.environ.get("PBS_JOBID", "local").split(".")[0]
    fn = os.path.join(os.environ.get("SF_RUNS", "."), "gpu_probe", f"gpu-{jid}.json")
    try:
        rows = json.load(open(fn))
    except Exception:
        return None
    g = [r["gemm_TFLOPS"] for r in rows]
    slow = min(rows, key=lambda r: r["gemm_TFLOPS"])
    return {"min_over_max": min(g) / max(g), "slowest": f"{slow['host']}/gpu{slow['gpu']}", "min_TFLOPS": min(g),
            "hosts": sorted({r["host"] for r in rows})}


def done_keys(path):
    """(workload, system, P, net) already recorded, including OOM records written by other ranks."""
    import glob
    keys = set()
    if not path:
        return keys
    for fn in [path] + sorted(glob.glob(path + ".rank*")):
        if not os.path.exists(fn):
            continue
        with open(fn) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    keys.add((r["workload"], r["system"], r["P"], r.get("net", "")))
                except Exception:
                    pass
    return keys


def run_system(model, spec, inputs, args, P, rank, device, ref_out, base, workload):
    cfg = parse_system(spec)
    cfg["nvtx"] = args.nvtx_layers
    rec = {**base, "system": spec, **{k: v for k, v in cfg.items() if k != "nvtx"}}
    if cfg["kind"] in ("os", "os-fix"):
        from scalefusion.baselines.os_ulysses import check_supported
        why = check_supported(model, P, describe(workload)["S"])
        if why:
            rec.update(status="unsupported", reason=why)
            return rec, None
    torch.cuda.empty_cache()
    dist.barrier()
    fn = build(model, cfg, P)
    timer = BlockTimer(model) if cfg["kind"] != "sf" else None

    def once(tag=None):
        if timer:
            timer.reset()
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        if tag:
            torch.cuda.nvtx.range_push(tag)
        t0 = time.perf_counter()
        out = fn(**inputs)
        t_host = time.perf_counter() - t0
        torch.cuda.synchronize()
        dist.barrier()
        t1 = time.perf_counter() - t0
        if tag:
            torch.cuda.nvtx.range_pop()
        if cfg["kind"] == "sf":
            blocks = fn.timings()[1]
        else:
            blocks = timer.elapsed()
        return out, t1, t_host, blocks

    try:
        for _ in range(args.warmup):
            out, *_ = once()
            del out
        if args.trace:
            global _PROFILING
            if not _PROFILING:
                torch.cuda.profiler.start()       # one capture range for every traced system
                _PROFILING = True
            for k in range(args.iters):
                out, *_ = once(tag=f"fwd:{workload}:{spec}:{k}")
                del out
            rec.update(status="traced", trace_iters=args.iters)
            return rec, None
        torch.cuda.reset_peak_memory_stats()
        lat, host, blk = [], [], []
        out = None
        for _ in range(args.iters):
            out, t1, th, b = once()
            lat.append(t1)
            host.append(th)
            blk.append(allreduce_max(b, device) if b is not None else float("nan"))
        rec.update(
            status="ok",
            latency_s=statistics.median(lat), latencies=lat,
            block_stack_s=statistics.median(blk), host_return_s=statistics.median(host),
            peak_reserved_GiB=allreduce_max(torch.cuda.max_memory_reserved(), device) / 2**30,
            peak_alloc_GiB=allreduce_max(torch.cuda.max_memory_allocated(), device) / 2**30,
        )
        if cfg["kind"] == "sf":
            rec.update(NT_eff=fn.last.get("NT_eff"), LT_eff=fn.last.get("LT_eff"))
            rec.update(paths=dict(fn.paths), launches=fn.last["launches"], skipped=fn.last["skipped"],
                       bytes_sent_rank=fn.last["bytes_sent"], table=fn.last["table"])
        if rank == 0 and out is not None and args.check:
            o = out.float().cpu()
            if ref_out is None:
                ref_out = o
                rec["rel_l2_vs_first"] = 0.0
            else:
                rec["rel_l2_vs_first"] = ((o - ref_out).norm() / ref_out.norm()).item()
        del out
        return rec, ref_out
    except torch.cuda.OutOfMemoryError as e:
        # Other ranks may be blocked in a collective; record and leave so the job moves on.
        rec.update(status="OOM", error=str(e).split("\n")[0][:300])
        print(f"[step] rank {rank} OOM in {spec}: {rec['error']}", flush=True)
        _emit(args, rec, force_rank=rank)
        os._exit(17)
    finally:
        if timer:
            timer.remove()


_PROFILING = False


def _emit(args, rec, force_rank=None):
    line = json.dumps(rec)
    print("[result] " + line, flush=True)
    if args.out and (force_rank is not None or not dist.is_initialized() or dist.get_rank() == 0):
        path = args.out if force_rank in (None, 0) else f"{args.out}.rank{force_rank}"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a") as f:
            f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True, help="one name or a comma-separated list")
    ap.add_argument("--systems", default="sf,intra,dsp")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--nvtx-layers", action="store_true")
    ap.add_argument("--no-check", dest="check", action="store_false")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rank, P, local, device = init_distributed(timeout_s=int(os.environ.get("SF_PG_TIMEOUT", 600)))
    t0 = time.time()
    model = os_import.load_stdit3(os.path.join(os.environ["SF_WEIGHTS"], "OpenSora-STDiT-v3"),
                                  device=device, dtype=torch.bfloat16, enable_flash_attn=True)
    log0(f"[step] P={P} load={time.time() - t0:.1f}s workloads={args.workload} systems={args.systems}")
    seen = set() if (args.force or args.trace) else done_keys(args.out)
    probe = gpu_probe_summary()
    specs = [s for s in args.systems.split(";" if ";" in args.systems else ",") if s]
    for workload in args.workload.split(","):
        wl = describe(workload)
        base = {"workload": workload, "T": wl["T"], "S": wl["S"], "P": P,
                "nodes": max(1, P // max(torch.cuda.device_count(), 1)), "net": os.environ.get("SF_NET", "ofi"),
                "jobid": os.environ.get("PBS_JOBID", "local").split(".")[0],
                "git": git_rev(os.environ.get("SF_ROOT", ".")), "tag": args.tag,
                "nccl_hiprio": os.environ.get("SF_NCCL_HIPRIO") == "1",
                "xattn_mask_cache": os.environ.get("SF_XATTN_MASK_CACHE") == "1", "gpu_probe": probe}
        todo = [sp for sp in specs if (workload, sp, P, base["net"]) not in seen]
        if not todo:
            log0(f"[step] {workload}: all systems already in {args.out}")
            continue
        log0(f"[step] {workload}: {wl} systems={todo}")
        inputs = make_inputs(model, workload, device, torch.bfloat16)
        ref_out = None
        for spec in todo:
            t1 = time.time()
            rec, ref_out = run_system(model, spec, inputs, args, P, rank, device, ref_out, base, workload)
            rec["wall_s"] = time.time() - t1
            rec["time"] = datetime.datetime.now().isoformat(timespec="seconds")
            if rank == 0:
                _emit(args, rec)
            dist.barrier()
        del inputs, ref_out
        torch.cuda.empty_cache()
    if _PROFILING:
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
