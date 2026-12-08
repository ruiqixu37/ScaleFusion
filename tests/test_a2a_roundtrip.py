#!/usr/bin/env python
"""GPU round trip for scalefusion.comm, which must guarantee that S->T after T->S returns the input, for random
jagged tables too, and that zero-size pieces are legal. Not a pytest file. Launch one process per GPU inside a
PBS job, e.g.

  scripts/launch.sh 1 -- python /home/flamaj/ScaleFusion/tests/test_a2a_roundtrip.py [--cases 48] [--repeat 20]

Section "a2a": for fixed and random jagged tables (the case list is a pure function of P and --seed, so all
ranks build the same one; the script checks that), including zero-size pieces, ranks that own nothing and wholly
empty blocks, a random [B, T, S, C] tensor (identical on every rank) is distributed in the x layout, moved to the
y layout with BlockComm.launch_T2S + wait_cat, and back with launch_S2T + wait_cat. Exact checks (torch.equal):
  * after T2S each rank holds exactly its frames of every temporal slice, with all tokens in true order;
  * after S2T each rank holds exactly its original x layout;
  * every handle is consumed and BlockComm counted every collective.
Transfers go one per block, one per slice (the schedule's merge flag), in random groups spanning several slices
launched in random order, or as one collective; async_op True and False; float32 and bfloat16. With async_op the
source tensors are dropped and same-sized NaN tensors allocated in their place, and the compute stream is kept
busy, between launch and wait (buffer lifetime, rule 2 in scalefusion/comm.py).

Section "sched" (--no-schedule skips it): scalefusion.schedule.run_blocks with order-sensitive toy layers in
float64 for several (NT, NS, LT, LS, merge, async) settings against an unsliced reference that every rank
computes, then --repeat async forwards (odd ones merged) that must be bitwise identical to a sync forward (they
differ if a buffer is reused before its asynchronous transfer ends).

Rank 0 prints one PASS/FAIL line per check and failing ranks print details. Exit status: 0 all passed, 1 some
check failed, 3 a rank raised (the other ranks may then sit in a collective until the process-group timeout).
The per-rank check functions take a BlockComm, so tests/test_schedule_cpu.py also runs them on CPU against a
fake all_to_all. (No function here is named test_*: pytest must not collect this script.)
"""
import argparse
import hashlib
import math
import os
import random
import sys
import traceback
from dataclasses import dataclass

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scalefusion.comm import BlockComm, wait_cat  # noqa: E402
from scalefusion.dist_utils import init_distributed, log0  # noqa: E402
from scalefusion.partition import PartitionTable  # noqa: E402
from scalefusion.schedule import run_blocks  # noqa: E402

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
GROUPINGS = ("block", "slice", "random", "all")
SCHED_ATOL = 1e-9       # toy layers run in float64; sliced and unsliced GEMMs may round differently

# (T, S, NT, NS). Zero-size pieces and wholly empty blocks come first, so that a hang on zero-size NCCL
# transfers shows up early in the log; then realistic token grids.
FIXED_TABLES = [
    (1, 1, 1, 1),        # P > 1: every rank but rank 0 owns nothing
    (1, 1, 2, 2),        # empty temporal and spatial slices: their collectives are skipped on every rank
    (2, 3, 4, 3),
    (3, 5, 4, 4),
    (5, 9, 8, 3),
    (7, 13, 4, 6),
    (10, 144, 3, 5),
    (15, 405, 4, 4),
    (60, 8160, 4, 4),    # the 8 s 1080p token grid
]
# per fixed table: (T2S grouping, S2T grouping, async_op)
FIXED_PLANS = [("block", "block", True), ("slice", "slice", False), ("random", "random", True),
               ("all", "slice", False)]
N_FIXED = len(FIXED_TABLES) * len(FIXED_PLANS)


@dataclass(frozen=True)
class RTCase:
    T: int
    S: int
    NT: int
    NS: int
    B: int
    C: int
    dtype: str
    t2s: str           # grouping of the T2S collectives, one of GROUPINGS
    s2t: str
    async_op: bool
    seed: int

    @property
    def name(self):
        return (f"T={self.T} S={self.S} NT={self.NT} NS={self.NS} B={self.B} C={self.C} {self.dtype} "
                f"T2S:{self.t2s} S2T:{self.s2t} {'async' if self.async_op else 'sync'}")


def make_roundtrip_cases(P, seed=2025, n_random=48):
    """The case list: a pure function of its arguments, so every rank builds the same one."""
    rng = random.Random(seed * 1009 + P)
    cases = []
    for k, (T, S, NT, NS) in enumerate(FIXED_TABLES):
        for q, (t2s, s2t, async_op) in enumerate(FIXED_PLANS):
            cases.append(RTCase(T, S, NT, NS, B=2, C=4 if T * S > 100000 else 8,
                                dtype=("float32", "bfloat16")[(k + q) % 2], t2s=t2s, s2t=s2t,
                                async_op=async_op, seed=rng.randrange(1 << 30)))
    for _ in range(n_random):
        NT, NS = rng.randint(1, 6), rng.randint(1, 6)
        T = rng.randint(1, 2 * NT * P + 2)      # often fewer frames than NT * P: zero-size pieces
        S = rng.randint(1, 3 * NS * P + 3)
        cases.append(RTCase(T, S, NT, NS, B=rng.choice((1, 2)), C=rng.choice((1, 3, 8)),
                            dtype=rng.choice(sorted(DTYPES)), t2s=rng.choice(GROUPINGS), s2t=rng.choice(GROUPINGS),
                            async_op=rng.random() < 0.6, seed=rng.randrange(1 << 30)))
    return cases


def case_tensor(case, device):
    """The full [B, T, S, C] tensor of a case: identical on every rank (CPU generator, then moved)."""
    g = torch.Generator().manual_seed(case.seed)
    return torch.randn(case.B, case.T, case.S, case.C, generator=g).to(DTYPES[case.dtype]).to(device)


def make_groups(tab, kind, direction, rng):
    """The collectives of one direction in launch order; each is a list of blocks (i, j).

    A T2S slice is one temporal slice (what a spatial layer consumes), an S2T slice one spatial slice.
    "random" packs a shuffled block order into groups of 1-4 blocks that span several slices; consumption is
    still slice by slice, so a merged handle is waited once and released by its last consumer.
    """
    NT, NS = tab.NT, tab.NS
    if direction == "T2S":
        slices = [[(i, j) for j in range(NS)] for i in range(NT)]
    elif direction == "S2T":
        slices = [[(i, j) for i in range(NT)] for j in range(NS)]
    else:
        raise ValueError(direction)
    flat = [b for sl in slices for b in sl]
    if kind == "block":
        return [[b] for b in flat]
    if kind == "slice":
        return slices
    if kind == "all":
        return [flat]
    if kind == "random":
        rng.shuffle(flat)
        groups = []
        while flat:
            n = rng.randint(1, min(4, len(flat)))
            groups.append(flat[:n])
            flat = flat[n:]
        return groups
    raise ValueError(kind)


def _launch(launch, src, groups):
    handles = {}
    for g in groups:
        h = launch(src, g)
        for b in g:
            handles[b] = h
    return handles


def _scribble(tensors):
    """Drop the tensors in `tensors` (clearing the caller's list) and allocate same-sized NaN tensors, which on
    a GPU usually recycle the freed blocks; then keep the compute stream busy. A transfer that still read the
    dropped tensors, or buffers its handle had not kept alive, would now see garbage."""
    specs = [(t.shape, t.dtype, t.device) for t in tensors]
    tensors.clear()
    junk = [torch.full(shape, float("nan"), dtype=dt, device=dev) for shape, dt, dev in specs]
    if specs and specs[0][2].type == "cuda":
        a = torch.randn(1024, 1024, device=specs[0][2])
        for _ in range(4):
            a = torch.tanh(a @ a)
    return junk


def _compare(got, want):
    """None if identical, else a short description of the difference."""
    if tuple(got.shape) != tuple(want.shape):
        return f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"
    if got.dtype != want.dtype:
        return f"dtype {got.dtype}, expected {want.dtype}"
    if torch.equal(got, want):
        return None
    d = (got.double() - want.double()).abs()
    return (f"{int((got != want).sum().item())} of {got.numel()} values differ, max |diff| {d.max().item():.3e} "
            f"at flat index {int(d.argmax().item())}")


def roundtrip_case(tab, me, full, comm, t2s_groups, s2t_groups, scribble=False):
    """x -> y -> x on rank `me`; `full` is the whole [B, T, S, C] tensor. Returns failure messages ([] = pass).

    Every rank must pass the same groups (collectives are issued in list order)."""
    NT, NS = tab.NT, tab.NS
    fails = []
    xs = [full[:, :, tab.owned_tokens(j, me)].contiguous() for j in range(NS)]
    x_keep = [t.clone() for t in xs]
    ES = _launch(comm.launch_T2S, xs, t2s_groups)
    if scribble:
        xs = _scribble(xs)
    ys = [wait_cat(ES, [(i, j) for j in range(NS)], dim=2) for i in range(NT)]
    if ES:
        fails.append(f"T2S blocks launched but never consumed: {sorted(ES)}")
    for i in range(NT):
        msg = _compare(ys[i], full[:, tab.owned_frames(i, me)])
        if msg:
            fails.append(f"y[{i}] after T2S: {msg}")
    ET = _launch(comm.launch_S2T, ys, s2t_groups)
    if scribble:
        ys = _scribble(ys)
    xs2 = [wait_cat(ET, [(i, j) for i in range(NT)], dim=1) for j in range(NS)]
    if ET:
        fails.append(f"S2T blocks launched but never consumed: {sorted(ET)}")
    for j in range(NS):
        msg = _compare(xs2[j], x_keep[j])
        if msg:
            fails.append(f"x[{j}] after T2S then S2T: {msg}")
    n = len(t2s_groups) + len(s2t_groups)
    if comm.n_launch + comm.n_skipped != n:
        fails.append(f"BlockComm counted {comm.n_launch} launched + {comm.n_skipped} skipped collectives; "
                     f"{n} were issued")
    return fails


# ---- toy schedule -------------------------------------------------------------------------------------------
class ToyLayers:
    """L (spatial, temporal) pairs of order-sensitive toy layers in float64, standing in for STDiT3 blocks.

    spatial(k, h[B, F, S, C], frames): per frame, mix along S with a fixed random S x S matrix, add a bias of
        the frames' global indices (like slicing x_mask), tanh. T is a batch dimension.
    temporal(k, h[B, T, Q, C], tokens): per token, cumulative sum along T, add a bias of the tokens' global
        indices, tanh. S is a batch dimension.
    """

    def __init__(self, T, S, C, L=2, seed=0, device="cpu"):
        g = torch.Generator().manual_seed(seed)
        f64 = torch.float64
        self.T, self.S, self.C, self.L = T, S, C, L
        self.W = [(torch.randn(S, S, generator=g, dtype=f64) / math.sqrt(S)).to(device) for _ in range(L)]
        self.fbias = [(0.5 * torch.randn(T, C, generator=g, dtype=f64)).to(device) for _ in range(L)]
        self.tbias = [(0.5 * torch.randn(S, C, generator=g, dtype=f64)).to(device) for _ in range(L)]

    def spatial(self, k, h, frames):
        z = torch.matmul(h.transpose(2, 3), self.W[k]).transpose(2, 3)
        return torch.tanh(z + 0.1 * (k + 1) + self.fbias[k][frames][None, :, None, :])

    def temporal(self, k, h, tokens):
        z = torch.cumsum(h, dim=1) / math.sqrt(self.T)
        return torch.tanh(z - 0.1 * (k + 1) + self.tbias[k][tokens][None, None, :, :])

    def reference(self, x):
        for k in range(self.L):
            x = self.spatial(k, x, slice(0, self.T))
            x = self.temporal(k, x, slice(0, self.S))
        return x


# (T, S, NT, NS, LT, LS, merge, async_op)
SCHEDULE_CASES = [
    (11, 13, 1, 1, 0, 0, False, False),    # one blocking A2A per layer: DSP as the paper draws it
    (11, 13, 1, 1, 1, 1, False, True),
    (13, 30, 4, 4, 0, 0, False, True),     # intra-layer scheduling only (SO)
    (13, 30, 4, 4, 1, 3, False, True),     # the paper's default
    (13, 30, 4, 4, 1, 3, True, True),
    (13, 30, 4, 4, 4, 4, False, True),     # every transfer lifted
    (13, 30, 4, 4, 2, 1, True, False),
    (7, 9, 3, 5, 3, 0, False, True),
    (3, 5, 4, 3, 1, 3, False, True),       # empty slices, zero-size pieces
    (2, 3, 2, 2, 1, 1, True, True),        # ranks that own nothing (P >= 3)
    (60, 64, 4, 4, 1, 3, False, True),
]
REPEAT_CASE = (60, 1024, 32, 4, 4, 1, 3)  # (T, S, C, NT, NS, LT, LS): async vs sync over --repeat forwards


def schedule_inputs(T, S, C=3, B=2, L=2, seed=7, device="cpu"):
    """(toy layers, full [B, T, S, C] float64 input), identical on every rank."""
    toy = ToyLayers(T, S, C, L=L, seed=seed, device=device)
    g = torch.Generator().manual_seed(seed + 1)
    return toy, torch.randn(B, T, S, C, generator=g, dtype=torch.float64).to(device)


def schedule_case(tab, me, full, comm, toy, LT, LS, merge, ref=None, check=True):
    """run_blocks on rank `me` with toy layers. Returns (output x layout, failure messages vs the reference)."""
    NT, NS = tab.NT, tab.NS
    xs = [full[:, :, tab.owned_tokens(j, me)].contiguous() for j in range(NS)]

    def spatial_fn(k, blk, i, tmp):
        return toy.spatial(k, tmp, tab.owned_frames(i, me))

    def temporal_fn(k, blk, j, tmp):
        return toy.temporal(k, tmp, tab.owned_tokens(j, me))

    out = run_blocks(xs, [(k, k) for k in range(toy.L)], comm, NT, NS, LT, LS, spatial_fn, temporal_fn,
                     merge=merge)
    fails = []
    if not check:
        return out, fails
    if ref is None:
        ref = toy.reference(full)
    for j in range(NS):
        want = ref[:, :, tab.owned_tokens(j, me)]
        got = out[j]
        if tuple(got.shape) != tuple(want.shape):
            fails.append(f"x[{j}] has shape {tuple(got.shape)}, expected {tuple(want.shape)}")
        elif got.numel() and not torch.allclose(got, want, rtol=0.0, atol=SCHED_ATOL):
            fails.append(f"x[{j}] differs from the unsliced reference: max |diff| "
                         f"{(got - want).abs().max().item():.3e}")
    return out, fails


# ---- driver -------------------------------------------------------------------------------------------------
class Report:
    """PASS/FAIL lines agreed over ranks: a check fails if it failed on any rank."""

    def __init__(self, rank, device):
        self.rank, self.device = rank, device
        self.n = self.failed = 0

    def __call__(self, section, name, fails):
        flag = torch.tensor([1 if fails else 0], device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        bad = bool(flag.item())
        self.n += 1
        self.failed += int(bad)
        if self.rank == 0:
            print(f"[{section}] {'FAIL' if bad else 'PASS'} {name}", flush=True)
        for msg in fails[:4]:
            print(f"[{section}]     rank {self.rank}: {msg}", flush=True)
        return not bad


def _guarded(section, name, rank, fn, *args, **kw):
    """Run a per-rank check. An exception on one rank desynchronizes the collectives, so report and exit."""
    try:
        return fn(*args, **kw)
    except Exception:
        print(f"[{section}] FAIL {name}: rank {rank} raised\n{traceback.format_exc()}", flush=True)
        sys.stderr.flush()
        os._exit(3)


def _agree(what, obj):
    sig = hashlib.sha1(repr(obj).encode()).hexdigest()
    sigs = [None] * dist.get_world_size()
    dist.all_gather_object(sigs, sig)
    if len(set(sigs)) != 1:          # every rank sees the same list, so all of them stop here
        log0(f"[setup] FAIL ranks built different {what}: {sigs}")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="BlockComm round trip and toy run_blocks on GPUs; one process per GPU.")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--cases", type=int, default=48, help="random jagged tables on top of the fixed ones")
    ap.add_argument("--repeat", type=int, default=20, help="async forwards compared bitwise with a sync forward")
    ap.add_argument("--no-schedule", action="store_true", help="skip the toy run_blocks section")
    ap.add_argument("--timeout", type=int, default=600, help="process-group timeout, seconds")
    args = ap.parse_args()

    rank, P, _local, device = init_distributed(timeout_s=args.timeout)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        nccl = ".".join(str(v) for v in torch.cuda.nccl.version())
    except Exception:  # noqa: BLE001 - informational only
        nccl = "?"
    log0(f"[setup] P={P} torch={torch.__version__} nccl={nccl} gpu={torch.cuda.get_device_name(device)} "
         f"TORCH_NCCL_AVOID_RECORD_STREAMS={os.environ.get('TORCH_NCCL_AVOID_RECORD_STREAMS')}")
    report = Report(rank, device)

    # ---- a2a: T2S then S2T round trips ----
    cases = make_roundtrip_cases(P, args.seed, args.cases)
    _agree("round-trip case lists", cases)
    log0(f"[a2a] {len(cases)} cases; the first ones carry zero-size pieces (a hang there: NCCL rejects them)")
    for idx, case in enumerate(cases):
        tab = PartitionTable(case.T, case.S, P, case.NT, case.NS)
        tab.validate()
        full = case_tensor(case, device)
        rng = random.Random(case.seed)
        t2s = make_groups(tab, case.t2s, "T2S", rng)
        s2t = make_groups(tab, case.s2t, "S2T", rng)
        comm = BlockComm(tab, rank, async_op=case.async_op)
        sm = tab.summary()
        name = f"#{idx} {case.name} empty-pieces={sm['empty_frame_pieces']}/{sm['empty_token_pieces']}"
        fails = _guarded("a2a", name, rank, roundtrip_case, tab, rank, full, comm, t2s, s2t,
                         scribble=case.async_op)
        torch.cuda.synchronize(device)
        report("a2a", f"{name} collectives={comm.n_launch} skipped={comm.n_skipped}", fails)

    # ---- sched: run_blocks with toy layers ----
    if not args.no_schedule:
        for (T, S, NT, NS, LT, LS, merge, async_op) in SCHEDULE_CASES:
            tab = PartitionTable(T, S, P, NT, NS)
            toy, full = schedule_inputs(T, S, device=device)
            ref = toy.reference(full)
            name = (f"run_blocks T={T} S={S} NT={NT} NS={NS} LT={LT} LS={LS}"
                    f"{' merge' if merge else ''}{'' if async_op else ' sync'}")
            comm = BlockComm(tab, rank, async_op=async_op)
            _, fails = _guarded("sched", name, rank, schedule_case, tab, rank, full, comm, toy, LT, LS, merge, ref)
            torch.cuda.synchronize(device)
            report("sched", name, fails)

        T, S, C, NT, NS, LT, LS = REPEAT_CASE
        tab = PartitionTable(T, S, P, NT, NS)
        toy, full = schedule_inputs(T, S, C=C, device=device)
        ref = toy.reference(full)
        name = f"run_blocks T={T} S={S} C={C} NT={NT} NS={NS} LT={LT} LS={LS}"
        sync_out, fails = _guarded("sched", name, rank, schedule_case, tab, rank, full,
                                   BlockComm(tab, rank, async_op=False), toy, LT, LS, False, ref)
        torch.cuda.synchronize(device)
        report("sched", f"{name} sync", fails)
        outs = []
        for r in range(args.repeat):       # no host sync between these forwards
            out, _ = _guarded("sched", name, rank, schedule_case, tab, rank, full,
                              BlockComm(tab, rank, async_op=True), toy, LT, LS, r % 2 == 1, check=False)
            outs.append(out)
        torch.cuda.synchronize(device)
        diffs = []
        for r, out in enumerate(outs):
            for j in range(NS):
                msg = _compare(out[j], sync_out[j])
                if msg:
                    diffs.append(f"forward {r}{' (merged)' if r % 2 else ''} x[{j}]: {msg}")
        report("sched", f"{name}: async == sync bitwise over {args.repeat} forwards (odd ones merged)", diffs)

    log0(f"[done] {report.n} checks, {report.failed} failed")
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if report.failed else 0)


if __name__ == "__main__":
    main()
