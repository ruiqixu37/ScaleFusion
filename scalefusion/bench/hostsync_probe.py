"""Find host synchronization inside the forward (rule 4 in scalefusion/comm.py).

With ~1 s of matmuls queued on the stream, enqueueing GPU work should return in
microseconds; a call that blocks the host returns only after the backlog drains.
Single GPU:  python -m scalefusion.bench.hostsync_probe [--workload t-720p-51]
"""
import argparse
import os
import time

import torch

from scalefusion import os_import


def backlog(a, n):
    for _ in range(n):
        a @ a


def probe(name, fn, a, n_mm, rows):
    torch.cuda.synchronize()
    backlog(a, n_mm)
    t0 = time.perf_counter()
    fn()
    th = time.perf_counter() - t0
    torch.cuda.synchronize()
    tg = time.perf_counter() - t0
    rows.append((name, th, tg))
    print(f"[probe] {name:48s} host {th * 1e3:9.2f} ms   gpu-done {tg * 1e3:9.2f} ms   "
          f"{'BLOCKS HOST' if th > 0.5 * tg else 'async'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="t-720p-51")
    args = ap.parse_args()
    os.environ["SF_XATTN_MASK_CACHE"] = "0"            # start uncached; installed below
    os_import.install()
    from scalefusion.workloads import make_inputs
    from scalefusion.adapter import Prologue, ScaleFusionSTDiT3
    model = os_import.load_stdit3(os.path.join(os.environ["SF_WEIGHTS"], "OpenSora-STDiT-v3"), device="cuda")
    inp = make_inputs(model, args.workload, "cuda")
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter(); backlog(a, 10); torch.cuda.synchronize()
    n_mm = max(10, int(1.0 / ((time.perf_counter() - t0) / 10)))
    print(f"[probe] backlog: {n_mm} matmuls ~1 s", flush=True)
    rows = []
    with torch.no_grad():
        model(**inp)
        pro = Prologue(model, inp["x"], inp["timestep"], inp["y"], inp["mask"], inp["x_mask"],
                       inp["fps"], inp["height"], inp["width"])
        B, T, S, C = pro.B, pro.T, pro.S, model.hidden_size
        x = torch.randn(B, T * S, C, device="cuda", dtype=torch.bfloat16)
        blk, tblk = model.spatial_blocks[0], model.temporal_blocks[0]
        host = torch.tensor([0, 10, 20], dtype=torch.int32)
        probe("pageable int32[3] .to(cuda, non_blocking=True)", lambda: host.to("cuda", non_blocking=True), a, n_mm, rows)
        pinned = host.pin_memory()
        probe("pinned int32[3] .to(cuda, non_blocking=True)", lambda: pinned.to("cuda", non_blocking=True), a, n_mm, rows)
        for tag in ("uncached", "cached"):
            if tag == "cached":
                os.environ["SF_XATTN_MASK_CACHE"] = "1"
                os_import.install_xattn_mask_cache()
                blk.cross_attn(x, pro.y, pro.y_lens)       # populate the cache
                torch.cuda.synchronize()
            probe(f"cross_attn ({tag})", lambda: blk.cross_attn(x, pro.y, pro.y_lens), a, n_mm, rows)
            probe(f"spatial block ({tag})",
                  lambda: blk(x, pro.y, pro.t_mlp, pro.y_lens, pro.x_mask, pro.t0_mlp, T, S), a, n_mm, rows)
            probe(f"temporal block ({tag})",
                  lambda: tblk(x, pro.y, pro.t_mlp, pro.y_lens, pro.x_mask, pro.t0_mlp, T, S), a, n_mm, rows)
            probe(f"stock forward ({tag})", lambda: model(**inp), a, n_mm, rows)
            sf = ScaleFusionSTDiT3(model, NT=4, NS=4, LT=1, LS=3)
            sf(**inp)
            probe(f"ScaleFusion P=1 (4,4,1,3) ({tag})", lambda: sf(**inp), a, n_mm, rows)


if __name__ == "__main__":
    main()
