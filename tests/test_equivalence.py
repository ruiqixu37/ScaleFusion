"""GPU equivalence gates M1-M7. Run one process per GPU:

  scripts/launch.sh 1 -- python tests/test_equivalence.py --precision fp32 --stages m1,m2,m3,m4,m5,m6,m7

Stages: m1 the stock single-GPU reference reproduces itself; m2 partition table, sharded embed and
gather; m3 synchronous driver with N_T = N_S = 1; m4 sliced synchronous driver; m5 asynchronous
intra-layer scheduling; m6 inter-layer lifting; m7 the baselines.

fp32 mode forces one attention path (Open-Sora's plain matmul path; flash-attn
has no fp32 kernel) and disables TF32 for both cuBLAS and cuDNN, so the stock
single-GPU reference and the distributed forward differ only by GEMM shape
effects; bf16 mode keeps flash on and is judged by tolerance. Each rank computes
the reference on its own GPU and compares against the distributed output (which
every rank holds after the epilogue's gather). One JSON per run under
$SF_RUNS/equivalence/.
"""
import argparse
import itertools
import json
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scalefusion import os_import  # noqa: E402

os_import.install()
from scalefusion.adapter import ScaleFusionSTDiT3, patchify_latent  # noqa: E402
from scalefusion.comm import BlockComm, wait_cat  # noqa: E402
from scalefusion.dist_utils import init_distributed, log0  # noqa: E402
from scalefusion.partition import PartitionTable  # noqa: E402
from scalefusion.workloads import make_inputs, describe  # noqa: E402

TOL = {"fp32": 2e-5, "bf16": 3e-2}


def rel_err(a, b):
    a, b = a.double(), b.double()
    num = (a - b).norm()
    den = b.norm().clamp_min(1e-30)
    e = torch.stack([num / den, (a - b).abs().max()])
    if dist.is_initialized():
        dist.all_reduce(e, op=dist.ReduceOp.MAX)
    return e[0].item(), e[1].item()


class Recorder:
    def __init__(self, precision, tag):
        self.rows, self.precision, self.tag = [], precision, tag
        self.failed = 0

    def check(self, stage, name, out, ref, tol=None, extra=None):
        r, mx = rel_err(out, ref)
        tol = TOL[self.precision] if tol is None else tol
        ok = bool(r <= tol and torch.isfinite(out).all().item())
        flag = torch.tensor([0 if ok else 1], device=out.device)
        if dist.is_initialized():
            dist.all_reduce(flag)
        ok = flag.item() == 0
        self.failed += 0 if ok else 1
        row = {"stage": stage, "case": name, "rel_l2": r, "max_abs": mx, "tol": tol, "pass": ok}
        if extra:
            row.update(extra)
        self.rows.append(row)
        log0(f"[{stage}] {'PASS' if ok else 'FAIL'} {name:42s} rel_l2={r:.3e} max_abs={mx:.3e}")
        return ok


def m2_checks(rec, model, inp, P, me, device):
    """Sharded embed equals stock; scatter->gather and T2S->S2T are identities."""
    # (a) the conv patch embed is a per-token linear map
    x = inp["x"].to(model.x_embedder.proj.weight.dtype)
    stock = model.x_embedder(x)                                              # [B, T*S, C]
    w = model.x_embedder.proj.weight.reshape(model.hidden_size, -1)
    lin = torch.nn.functional.linear(patchify_latent(x, model.patch_size), w, model.x_embedder.proj.bias)
    rec.check("m2", "patch-embed conv == per-token linear", lin.flatten(1, 2), stock)
    # (b) table scatter -> gather_tokens identity, and T2S -> S2T roundtrip, over jagged tables
    g = torch.Generator(device="cpu").manual_seed(7)
    for (T, S, NT, NS) in [(15, 405, 4, 4), (10, 144, 3, 5), (7, 13, 4, 6), (60, 8160, 4, 4), (5, 9, 8, 3)]:
        tab = PartitionTable(T, S, P, NT, NS)
        tab.validate()
        full = torch.randn(2, T, S, 8, generator=g).to(device)
        sf = ScaleFusionSTDiT3(model, NT=NT, NS=NS, LT=0, LS=0)
        local = torch.cat([full[:, :, tab.owned_tokens(j, me)] for j in range(NS)], dim=2)
        back = sf.gather_tokens(local, tab, 2, T, 8)
        rec.check("m2", f"scatter-gather T={T} S={S} NT={NT} NS={NS}", back, full, tol=0.0)
        comm = BlockComm(tab, me, async_op=True)
        xs = [full[:, :, tab.owned_tokens(j, me)].contiguous() for j in range(NS)]
        ES = {}
        for i in range(NT):
            h = comm.launch_T2S(xs, [(i, j) for j in range(NS)])
            for j in range(NS):
                ES[i, j] = h
        ys = [wait_cat(ES, [(i, j) for j in range(NS)], dim=2) for i in range(NT)]
        ok_y = all(torch.equal(ys[i], full[:, tab.owned_frames(i, me)]) for i in range(NT))
        ET = {}
        for i in range(NT):
            for j in range(NS):
                ET[i, j] = comm.launch_S2T(ys, [(i, j)])
        xs2 = [wait_cat(ET, [(i, j) for i in range(NT)], dim=1) for j in range(NS)]
        ok_x = all(torch.equal(xs2[j], xs[j]) for j in range(NS))
        flag = torch.tensor([int(not (ok_x and ok_y))], device=device)
        dist.all_reduce(flag)
        rec.rows.append({"stage": "m2", "case": f"T2S->S2T roundtrip T={T} S={S} NT={NT} NS={NS}",
                         "pass": flag.item() == 0, "empty_pieces": tab.summary()["empty_frame_pieces"]})
        rec.failed += int(flag.item() != 0)
        log0(f"[m2] {'PASS' if flag.item() == 0 else 'FAIL'} T2S->S2T roundtrip T={T} S={S} NT={NT} NS={NS}"
             f" (empty frame pieces {tab.summary()['empty_frame_pieces']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--workload", default="t-240p-51")
    ap.add_argument("--os-workload", default="t-144p-34", help="shape with S % P == 0 for Open-Sora SP")
    ap.add_argument("--stages", default="m1,m2,m3,m4,m5,m6,m7")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="smaller (L_T, L_S) grid")
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    rank, P, local, device = init_distributed()
    if args.precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        dtype, flash = torch.float32, False
    else:
        dtype, flash = torch.bfloat16, True
    t0 = time.time()
    model = os_import.load_stdit3(os.path.join(os.environ["SF_WEIGHTS"], "OpenSora-STDiT-v3"),
                                  device=device, dtype=dtype, enable_flash_attn=flash)
    log0(f"[setup] P={P} precision={args.precision} model loaded in {time.time() - t0:.1f}s; "
         f"workload {describe(args.workload)}")
    rec = Recorder(args.precision, args.workload)
    inp = make_inputs(model, args.workload, device, dtype)

    with torch.no_grad():
        ref = model(**inp).contiguous()     # unpatchify's unpad slice is a view
        # M1: reference is reproducible run-to-run and identical on every GPU
        ref2 = model(**inp).contiguous()
        if "m1" in stages:
            rec.check("m1", "stock rerun reproduces itself", ref2, ref, tol=0.0)
            refs = [torch.empty_like(ref) for _ in range(P)]
            dist.all_gather(refs, ref)
            for p in range(1, P):
                rec.check("m1", f"stock ref rank{p} == rank0", refs[p], refs[0], tol=0.0)
            del refs
            path = os.path.join(os.environ["SF_RUNS"], "ref", f"{args.workload}-{args.precision}.pt")
            if rank == 0:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                if os.path.exists(path):
                    saved = torch.load(path, map_location=device)
                    ok = torch.equal(saved, ref)
                    rec.rows.append({"stage": "m1", "case": "rerun reproduces saved output", "pass": ok})
                    rec.failed += int(not ok)
                    print(f"[m1] {'PASS' if ok else 'FAIL'} rerun reproduces saved output {path}", flush=True)
                else:
                    torch.save(ref.cpu(), path)
                    print(f"[m1] saved reference {path} {tuple(ref.shape)}", flush=True)

        if "m2" in stages:
            m2_checks(rec, model, inp, P, rank, device)

        def run(stage, NT, NS, LT, LS, merge=False, async_op=True):
            sf = ScaleFusionSTDiT3(model, NT=NT, NS=NS, LT=LT, LS=LS, merge=merge, async_op=async_op)
            out = sf(**inp)
            name = f"NT={NT} NS={NS} LT={LT} LS={LS}{' merge' if merge else ''}{' sync' if not async_op else ''}"
            rec.check(stage, name, out, ref, extra={"NT": NT, "NS": NS, "LT": LT, "LS": LS, "merge": merge,
                                                    "async": async_op, "paths": dict(sf.paths),
                                                    "launches": sf.last["launches"],
                                                    "eff_t": sf.last["table"]["effective_temporal_slices"]})
            return out

        grid = [(1, 1), (2, 2), (4, 4), (3, 5), (5, 3), (8, 8), (16, 4)]
        if "m3" in stages:
            run("m3", 1, 1, 0, 0, async_op=False)
        if "m4" in stages:
            for NT, NS in grid:
                run("m4", NT, NS, 0, 0, async_op=False)
        if "m5" in stages:
            for NT, NS in grid:
                run("m5", NT, NS, 0, 0, async_op=True)
            # async on vs off over repeated forwards: must be bitwise identical
            sync_out = run("m5", 4, 4, 0, 0, async_op=False)
            worst = 0.0
            for r in range(args.repeat):
                out = ScaleFusionSTDiT3(model, NT=4, NS=4, LT=1, LS=3)(**inp)
                worst = max(worst, rel_err(out, sync_out)[1])
            ok = worst == 0.0
            rec.rows.append({"stage": "m5", "case": f"async==sync over {args.repeat} forwards (4,4,1,3)",
                             "max_abs": worst, "pass": ok})
            rec.failed += int(not ok)
            log0(f"[m5] {'PASS' if ok else 'FAIL'} async==sync over {args.repeat} forwards max_abs={worst:.3e}")
        if "m6" in stages:
            sets = [(2, 2), (4, 4), (3, 5)] if not args.quick else [(4, 4)]
            for NT, NS in sets:
                for LT, LS in itertools.product(range(NT + 1), range(NS + 1)):
                    run("m6", NT, NS, LT, LS)
            for LT, LS in itertools.product(range(5), range(5)):
                run("m6", 4, 4, LT, LS, merge=True)
            run("m6", 8, 8, 1, 1)
            run("m6", 8, 8, 1, 8, merge=True)

        if "m7" in stages:
            from scalefusion.baselines.dsp_ref import DSPVideoSys
            from scalefusion.baselines.os_ulysses import OpenSoraUlysses, check_supported
            rec.check("m7", f"DSP (VideoSys placement) {args.workload}", DSPVideoSys(model)(**inp), ref)
            inp2 = make_inputs(model, args.os_workload, device, dtype)
            ref2 = model(**inp2)
            rec.check("m7", f"DSP (VideoSys placement) {args.os_workload}", DSPVideoSys(model)(**inp2), ref2)
            rec.check("m7", f"SF default {args.os_workload}", ScaleFusionSTDiT3(model)(**inp2), ref2)
            d = describe(args.os_workload)
            why = check_supported(model, P, d["S"])
            if why:
                log0(f"[m7] SKIP Open-Sora SP: {why}")
            else:
                out_fix = OpenSoraUlysses(model, fix_xattn=True)(**inp2)
                rec.check("m7", f"Open-Sora SP + xattn fix {args.os_workload}", out_fix, ref2)
                out_stock = OpenSoraUlysses(model, fix_xattn=False)(**inp2)
                r, mx = rel_err(out_stock, ref2)
                rec.rows.append({"stage": "m7", "case": f"Open-Sora SP stock (B=2) {args.os_workload}",
                                 "rel_l2": r, "max_abs": mx, "pass": None,
                                 "note": "expected to differ for P>1: v1.2.0 cross-attn mixes samples"})
                log0(f"[m7] INFO Open-Sora SP stock (B=2) rel_l2={r:.3e} max_abs={mx:.3e} (bug check)")
                # B=1 should be exact even for the stock code
                inp1 = {k: (v[:1] if isinstance(v, torch.Tensor) and k != "mask" and v.dim() > 0 else v)
                        for k, v in inp2.items()}
                ref1 = model(**inp1)
                rec.check("m7", f"Open-Sora SP stock (B=1) {args.os_workload}",
                          OpenSoraUlysses(model, fix_xattn=False)(**inp1), ref1)

        if "edge" in stages:
            # (a) a mixed x_mask: frames with False take the t0 modulation, so the per-slice
            #     frame slicing of x_mask and the t0 path must both be right
            g = torch.Generator().manual_seed(3)
            xm = torch.rand(2, inp["x_mask"].shape[1], generator=g) < 0.5
            xm[:, 0], xm[:, -1] = True, False
            inp_m = dict(inp, x_mask=xm.to(device))
            ref_m = model(**inp_m)
            r_all, _ = rel_err(ref_m, ref)
            log0(f"[edge] mixed x_mask changes the stock output by rel_l2={r_all:.3e} (must be > 0)")
            for NT, NS, LT, LS, al in [(1, 1, 0, 0, False), (4, 4, 1, 3, False), (3, 5, 2, 2, False), (8, 8, 1, 1, False),
                                       (4, 4, 1, 3, True), (3, 5, 2, 2, True), (8, 4, 3, 3, "cap")]:
                sf = ScaleFusionSTDiT3(model, NT=NT, NS=NS, LT=LT, LS=LS, align=al is True, cap=al == "cap")
                rec.check("edge", f"x_mask mixed NT={NT} NS={NS} LT={LT} LS={LS}{' aligned' if al is True else ' capped' if al else ''}",
                          sf(**inp_m), ref_m)
            from scalefusion.baselines.dsp_ref import DSPVideoSys
            rec.check("edge", "x_mask mixed DSP (VideoSys placement)", DSPVideoSys(model)(**inp_m), ref_m)
            # (b) empty spatial pieces: s[j] < P so some c[j][p] == 0 (temporal calls and
            #     epilogue shards skipped on those ranks)
            inp2 = make_inputs(model, args.os_workload, device, dtype)
            ref2 = model(**inp2)
            S2 = describe(args.os_workload)["S"]
            NS = max(1, S2 // max(P - 1, 1)) if P > 1 else 4
            for NT, LT, LS, merge in [(2, 1, NS // 2, True), (2, 0, 0, False)]:
                sf = ScaleFusionSTDiT3(model, NT=NT, NS=NS, LT=LT, LS=LS, merge=merge)
                out = sf(**inp2)
                tabs = PartitionTable(describe(args.os_workload)["T"], S2, P, NT, NS).summary()
                rec.check("edge", f"empty token pieces NT={NT} NS={NS} LT={LT} LS={LS}{' merge' if merge else ''}",
                          out, ref2, extra={"empty_token_pieces": tabs["empty_token_pieces"]})

    summary = {"P": P, "precision": args.precision, "workload": args.workload, "failed": rec.failed,
               "n": len(rec.rows), "rows": rec.rows, "jobid": os.environ.get("PBS_JOBID", "local")}
    if rank == 0:
        out = os.path.join(os.environ["SF_RUNS"], "equivalence")
        os.makedirs(out, exist_ok=True)
        fn = os.path.join(out, f"eq-{summary['jobid'].split('.')[0]}-P{P}-{args.precision}-{args.workload}.json")
        with open(fn, "w") as f:
            json.dump(summary, f, indent=1)
        print(f"[done] {len(rec.rows)} checks, {rec.failed} failed -> {fn}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if rec.failed else 0)


if __name__ == "__main__":
    main()
