"""M0: communication probe.

Checks, in order, on the launched world (and on its intra-node subgroups):
  1. zero-size pieces in list-form all_to_all are legal and correct;
  2. work.wait() returns to the host before the transfer ends (rule 1 in scalefusion/comm.py);
  3. all_to_all GB/s: per-rank algorithm bandwidth and per-node injection rate;
  4. list-form (P pieces) vs single-tensor all_to_all at block sizes;
  5. overlap smoke test: async A2A under a matmul loop. Gate: wall ~= max(compute, comm).
Writes one JSON per run under $SF_RUNS/m0/.
"""
import argparse
import json
import os
import socket
import statistics
import time

import torch
import torch.distributed as dist

from scalefusion.dist_utils import barrier_sync, init_distributed, log0


def timed(fn, iters, warmup, device):
    for _ in range(warmup):
        fn()
    barrier_sync(device)
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        dist.barrier()
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) / 1e3)
    t = torch.tensor([statistics.median(ts)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def zero_size_check(rank, world, device, group=None):
    """Jagged list-form A2A with zero-size pieces; values encode (src, dst, k)."""
    P = dist.get_world_size(group)
    me = dist.get_rank(group)

    def n(src, dst):  # deterministic jagged sizes, ~1/3 zero
        return ((src * 7 + dst * 3) % 3) * (src + dst + 1)

    send = [torch.arange(n(me, q), device=device, dtype=torch.float32) + 1000 * me + 10 * q for q in range(P)]
    recv = [torch.empty(n(p, me), device=device, dtype=torch.float32) for p in range(P)]
    work = dist.all_to_all(recv, send, group=group, async_op=True)
    work.wait()
    torch.cuda.synchronize()
    ok = all(torch.equal(recv[p], torch.arange(n(p, me), device=device, dtype=torch.float32) + 1000 * p + 10 * me)
             for p in range(P))
    zeros = sum(n(p, me) == 0 for p in range(P)) + sum(n(me, q) == 0 for q in range(P))
    flag = torch.tensor([0 if ok else 1], device=device)
    dist.all_reduce(flag)
    return {"ok": flag.item() == 0, "zero_pieces_on_rank": int(zeros)}


def host_wait_check(device, nbytes):
    """work.wait() must only make the compute stream wait, not the host."""
    x = torch.empty(nbytes // 2, dtype=torch.bfloat16, device=device)
    y = torch.empty_like(x)
    barrier_sync(device)
    t0 = time.perf_counter()
    w = dist.all_to_all_single(y, x, async_op=True)
    t1 = time.perf_counter()
    w.wait()
    t2 = time.perf_counter()
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    return {"launch_s": t1 - t0, "wait_return_s": t2 - t1, "gpu_done_s": t3 - t0,
            "nonblocking": (t2 - t1) < 0.25 * (t3 - t0)}


def a2a_bw(device, nbytes, group, iters, warmup):
    P = dist.get_world_size(group)
    numel = (nbytes // 2) // P * P
    x = torch.randn(numel, device=device).to(torch.bfloat16)
    y = torch.empty_like(x)
    t = timed(lambda: dist.all_to_all_single(y, x, group=group), iters, warmup, device)
    return t, numel * 2


def list_vs_single(device, block_bytes, group, iters, warmup):
    """Block A2A as P separate pieces vs one flat tensor, same bytes."""
    P = dist.get_world_size(group)
    per = max(block_bytes // 2 // P, 1)
    send = [torch.randn(per, device=device).to(torch.bfloat16) for _ in range(P)]
    recv = [torch.empty_like(s) for s in send]
    flat_in = torch.cat(send)
    flat_out = torch.empty_like(flat_in)
    t_list = timed(lambda: dist.all_to_all(recv, send, group=group), iters, warmup, device)
    t_single = timed(lambda: dist.all_to_all_single(flat_out, flat_in, group=group), iters, warmup, device)
    return {"block_bytes": per * P * 2, "list_s": t_list, "single_s": t_single}


def overlap_smoke(device, comm_bytes, algbw, mm=8192):
    """Size the matmul loop to the transfer time, so wall ~= max means overlap and ~= sum means none."""
    a = torch.randn(mm, mm, device=device, dtype=torch.bfloat16)
    b = torch.randn(mm, mm, device=device, dtype=torch.bfloat16)
    numel = comm_bytes // 2 // dist.get_world_size() * dist.get_world_size()
    x = torch.empty(numel, device=device, dtype=torch.bfloat16).normal_()
    y = torch.empty_like(x)
    t_mm = timed(lambda: a @ b, 5, 2, device)
    n_mm = max(4, int(round(comm_bytes / (algbw * 1e9) / t_mm)))

    def compute():
        c = None
        for _ in range(n_mm):
            c = a @ b
        return c

    def comm():
        dist.all_to_all_single(y, x)

    def both():
        w = dist.all_to_all_single(y, x, async_op=True)
        compute()
        w.wait()

    tc = timed(compute, 3, 1, device)
    tm = timed(comm, 3, 1, device)
    tb = timed(both, 3, 1, device)
    return {"compute_s": tc, "comm_s": tm, "both_s": tb, "max_s": max(tc, tm), "sum_s": tc + tm, "n_mm": n_mm,
            "comm_bytes": numel * 2, "overlap_ratio": tb / max(tc, tm),
            "gate_pass": tb < 0.85 * (tc + tm) and tb < 1.25 * max(tc, tm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--sizes-mb", default="8,32,128,512")
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()
    rank, world, local, device = init_distributed()
    ppn = min(torch.cuda.device_count(), world)
    nnodes = world // ppn
    info = {"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "nccl": ".".join(map(str, torch.cuda.nccl.version())), "world": world, "ppn": ppn,
            "net": os.environ.get("SF_NET", "ofi"), "nccl_net": os.environ.get("NCCL_NET", "")}
    hosts = [None] * world
    dist.all_gather_object(hosts, info["host"])
    log0("[m0] info", json.dumps(info), "hosts", sorted(set(hosts)))

    # intra-node subgroups: every rank must create every group
    node_groups = [dist.new_group(list(range(n * ppn, (n + 1) * ppn))) for n in range(nnodes)]
    my_node_group = node_groups[rank // ppn]

    res = {"info": info, "hosts": sorted(set(hosts))}
    res["zero_size_world"] = zero_size_check(rank, world, device)
    res["zero_size_node"] = zero_size_check(rank, world, device, my_node_group)
    log0("[m0] zero-size", res["zero_size_world"], res["zero_size_node"])
    res["host_wait"] = host_wait_check(device, 512 << 20)
    log0("[m0] host wait", res["host_wait"])

    bw = []
    for mb in [int(s) for s in args.sizes_mb.split(",")]:
        for scope, g in (("world", None), ("node", my_node_group)):
            if scope == "node" and nnodes == 1:
                continue
            P = dist.get_world_size(g)
            t, nb = a2a_bw(device, mb << 20, g, args.iters, 2)
            remote_frac = 0.0 if scope == "node" else (world - ppn) / world
            row = {"scope": scope, "P": P, "bytes_per_rank": nb, "time_s": t,
                   "algbw_GBps": nb / t / 1e9, "busbw_GBps": nb * (P - 1) / P / t / 1e9,
                   "node_injection_GBps": ppn * nb * remote_frac / t / 1e9}
            bw.append(row)
            log0("[m0] a2a", json.dumps(row))
    res["a2a"] = bw

    res["list_vs_single"] = []
    for kb in (256, 4096, 65536):
        r = list_vs_single(device, kb << 10, None, args.iters, 2)
        res["list_vs_single"].append(r)
        log0("[m0] list-vs-single", r)

    # overlap: ~0.15 s of transfer (at most 1 GiB per rank), matched by as much matmul work
    big = [r for r in bw if r["scope"] == "world"][-1]
    nbytes = int(min(big["algbw_GBps"] * 1e9 * 0.15, 1 << 30))
    res["overlap"] = overlap_smoke(device, comm_bytes=nbytes, algbw=big["algbw_GBps"])
    log0("[m0] overlap", res["overlap"])

    if rank == 0:
        out = os.path.join(os.environ.get("SF_RUNS", "."), "m0")
        os.makedirs(out, exist_ok=True)
        fn = os.path.join(out, f"m0-{os.environ.get('PBS_JOBID', 'local').split('.')[0]}-{info['net']}-P{world}{args.tag}.json")
        with open(fn, "w") as f:
            json.dump(res, f, indent=1)
        print("[m0] wrote", fn, flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
