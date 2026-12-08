"""Two-stream timing model of the corrected schedule.

One representative rank runs two in-order streams, as in the paper and in
PyTorch's NCCL backend (see scalefusion/comm.py):

  compute  the layer slices, in schedule order. A slice starts once the
           previous slice has finished and every block it consumes has
           arrived (work.wait() makes the compute stream wait on the
           transfer's end event).
  comm     the block all-to-alls, in launch order. A transfer starts once the
           previous transfer has finished and the compute issued before its
           launch point has finished (a collective first makes the NCCL stream
           wait on the caller's stream), i.e. once its data exist.

Durations, from per-layer-pair inputs: a spatial slice takes Comp_S/N_T and a
temporal slice Comp_T/N_S; a block feeding a spatial layer takes
Comm_S/(N_T*N_S) and one feeding a temporal layer Comm_T/(N_T*N_S), where
Comm_S (Comm_T) is the time of one all-to-all of the full hidden state into the
spatial (temporal) layout. Optional fixed costs: `latency` per collective and
`overhead` per compute slice.

Both streams run in issue order and every dependency points backwards in issue
order, so one pass over the op list gives every start and end time exactly,
with no event queue. The op list is scalefusion.sim.schedule_sim.schedule_ops,
the same loops the numpy simulation verifies against an unsliced reference.

Exposed communication is the compute stream's idle time. Each wait is charged
to the layer pair of the slice that waited. The steady-state value per layer
pair is the mean over the pairs between the first and the last (the first
pair also pays for priming). Exposed communication is computed a second way,
as the trace parser (bench/trace.py) does: communication time minus its
intersection with compute. The identity total = compute + exposed is checked.

The paper's formulas, for slices that compute longer than they transfer:
  L_T = L_S = 0  (intra-layer only, "SO"):     Comm_S/N_T + Comm_T/N_S       per layer pair
  L_T, L_S >= 1  (intra + inter-layer, "SF"):  (Comm_S + Comm_T)/(N_T*N_S)   per layer pair
The second also needs every lifted transfer to fit under compute: a transfer
launched after slice k < last of a layer must finish before that layer's
compute does. The "lifted fit" column reports this from the timeline.

CLI:  python -m scalefusion.sim.timing_model            tables and checks (exit 1 if a check fails)
      python -m scalefusion.sim.timing_model --random 3000   property test on random costs and configurations
      python -m scalefusion.sim.timing_model --nt 4 --ns 4 --lt 1 --ls 3 \\
             --comp-s 1 --comp-t 0.6 --comm-s 0.5 --comm-t 0.4 [--pairs 28] [--merge] [--timeline]
"""
import argparse
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from scalefusion.sim.schedule_sim import FEED, Compute, Launch, schedule_ops

EPS = 1e-12
TOL = 1e-9          # relative tolerance of the formula checks (the model is exact up to float rounding)


@dataclass(frozen=True)
class Costs:
    """Per layer pair. comm_s / comm_t: one all-to-all of the full hidden state feeding a spatial / temporal layer."""
    comp_s: float
    comp_t: float
    comm_s: float
    comm_t: float
    latency: float = 0.0          # fixed cost per collective
    overhead: float = 0.0         # fixed cost per compute slice

    def __str__(self) -> str:
        s = (f"Comp_S={self.comp_s:g} Comp_T={self.comp_t:g} "
             f"Comm_S={self.comm_s:g} Comm_T={self.comm_t:g}")
        if self.latency or self.overhead:
            s += f" latency={self.latency:g} overhead={self.overhead:g}"
        return s


@dataclass
class Span:
    stream: str                       # "compute" or "comm"
    op: object                        # the Compute / Launch op
    start: float
    end: float
    wait: float = 0.0                 # compute: idle time of the compute stream right before this slice
    waited_for: Optional[Launch] = None   # compute: the transfer whose arrival ended that wait
    after: Optional[Compute] = None   # comm: the compute op issued right before the launch (its producer)


@dataclass
class Timeline:
    NT: int
    NS: int
    LT: int
    LS: int
    n_pairs: int
    costs: Costs
    merge: bool
    spans: List[Span]
    total: float
    compute: float                    # busy time of the compute stream
    comm: float                       # busy time of the comm stream
    overlap: float                    # time both streams are busy
    per_pair: List[float]             # compute-stream idle time charged to each layer pair
    misfits: List[Span]               # lifted transfers that outlast the layer that launched them

    @property
    def exposed(self) -> float:
        return self.total - self.compute

    @property
    def exposed_trace(self) -> float:
        return self.comm - self.overlap

    @property
    def first(self) -> float:
        return self.per_pair[0]

    @property
    def steady(self) -> float:
        mid = self.per_pair[1:-1] or self.per_pair[1:] or self.per_pair
        return sum(mid) / len(mid)

    @property
    def lifted_fit(self) -> bool:
        return not self.misfits

    def stalls(self, layer: int) -> List[Span]:
        return [s for s in self.spans if s.stream == "compute" and s.op.layer == layer and s.wait > EPS]


def _intersect(a: List[Tuple[float, float]], b: List[Tuple[float, float]]) -> float:
    """Total length of the intersection of two sorted lists of disjoint intervals."""
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def simulate(NT: int, NS: int, LT: int, LS: int, n_pairs: int, costs: Costs, merge: bool = False) -> Timeline:
    """Time the corrected schedule on one rank with one compute and one communication stream."""
    ops = schedule_ops(NT, NS, LT, LS, n_pairs, merge=merge)
    per_block = {"T2S": costs.comm_s / (NT * NS), "S2T": costs.comm_t / (NT * NS)}
    per_slice = {"spatial": costs.comp_s / NT + costs.overhead, "temporal": costs.comp_t / NS + costs.overhead}
    comp_free = comm_free = 0.0
    last: Optional[Compute] = None
    arrival: Dict[tuple, Tuple[float, Launch]] = {}
    spans: List[Span] = []
    for op in ops:
        if isinstance(op, Launch):
            start = max(comm_free, comp_free)       # stream order, and the launch point's compute is done
            comm_free = start + len(op.blocks) * per_block[op.kind] + costs.latency
            for b in op.blocks:
                arrival[(op.layer, op.kind, b)] = (comm_free, op)
            spans.append(Span("comm", op, start, comm_free, after=last))
            continue
        ready, src = 0.0, None
        for b in op.consumes:
            key = (op.layer, FEED[op.kind], b)
            if key not in arrival:
                raise ValueError(f"missing block ({b[0]},{b[1]}) for {op.label}")
            t, launch = arrival.pop(key)
            if t > ready:
                ready, src = t, launch
        start = max(comp_free, ready)
        wait = start - comp_free
        end = start + per_slice[op.kind]
        spans.append(Span("compute", op, start, end, wait=wait, waited_for=src if wait > EPS else None))
        comp_free, last = end, op
    if arrival:
        raise ValueError(f"{len(arrival)} transfers never consumed")

    comp_iv = [(s.start, s.end) for s in spans if s.stream == "compute"]
    comm_iv = [(s.start, s.end) for s in spans if s.stream == "comm"]
    per_pair = [0.0] * n_pairs
    for s in spans:
        if s.stream == "compute":
            per_pair[s.op.layer] += s.wait
    end_of = {(s.op.kind, s.op.layer, s.op.index): s.end for s in spans if s.stream == "compute"}
    misfits = []
    for s in spans:
        if s.stream != "comm" or not s.op.lifted or s.after is None:   # priming transfers have no producer
            continue
        p = s.after
        final = (NT if p.kind == "spatial" else NS) - 1
        if p.index < final and s.end > end_of[(p.kind, p.layer, final)] + EPS:
            misfits.append(s)
    return Timeline(NT, NS, LT, LS, n_pairs, costs, merge, spans,
                    total=max(comp_free, comm_free),
                    compute=sum(e - b for b, e in comp_iv),
                    comm=sum(e - b for b, e in comm_iv),
                    overlap=_intersect(comp_iv, comm_iv),
                    per_pair=per_pair, misfits=misfits)


def paper_formula(NT: int, NS: int, LT: int, LS: int, costs: Costs) -> float:
    """Exposed communication per layer pair when slices compute longer than they transfer.

    A layer exposes one slice of its all-to-all, or a single block of it once
    its leading slices are lifted into the previous layer (L_T >= 1 for
    spatial layers, L_S >= 1 for temporal ones).
    """
    return costs.comm_s / (NT * (NS if LT else 1)) + costs.comm_t / (NS * (NT if LS else 1))


def formula_text(LT: int, LS: int, NT: int = 0, NS: int = 0) -> str:
    if NT == NS == 1:
        return "Comm_S + Comm_T"
    if LT and LS:
        return "(Comm_S + Comm_T)/(N_T N_S)"
    s = "Comm_S/(N_T N_S)" if LT else "Comm_S/N_T"
    t = "Comm_T/(N_T N_S)" if LS else "Comm_T/N_S"
    return f"{s} + {t}"


def intra_exposed(NT: int, NS: int, costs: Costs) -> float:
    """Exact exposure per layer pair of intra-layer-only scheduling (L_T = L_S = 0) for any costs.

    Each layer exposes max(Comm/N, Comm - Comp (N-1)/N): its first slice's
    transfer when slices outlast transfers, or else everything but the compute
    of N-1 slices, since its last slice can only start after the whole A2A.
    """
    return (max(costs.comm_s / NT, costs.comm_s - costs.comp_s * (NT - 1) / NT)
            + max(costs.comm_t / NS, costs.comm_t - costs.comp_t * (NS - 1) / NS))


def lower_bound(costs: Costs) -> float:
    """No schedule exposes less per layer pair: the comm stream carries Comm_S + Comm_T per pair."""
    return max(0.0, costs.comm_s + costs.comm_t - costs.comp_s - costs.comp_t)


def slices_outlast_transfers(NT: int, NS: int, costs: Costs, merge: bool = False) -> bool:
    """Every slice computes at least as long as the transfer of one slice's blocks."""
    lat_s = costs.latency * (1 if merge else NS)
    lat_t = costs.latency * (1 if merge else NT)
    return (costs.comp_s / NT + costs.overhead >= costs.comm_s / NT + lat_s - EPS
            and costs.comp_t / NS + costs.overhead >= costs.comm_t / NS + lat_t - EPS)


def formula_expected(tl: Timeline) -> bool:
    """When the paper's formula should hold: nothing can overlap (N_T = N_S = 1), or compute-bound slices
    whose lifted transfers fit under compute. The formula has no per-collective latency term."""
    if tl.costs.latency:
        return False
    if tl.NT == tl.NS == 1:
        return True
    return slices_outlast_transfers(tl.NT, tl.NS, tl.costs, tl.merge) and tl.lifted_fit


def system_name(NT: int, NS: int, LT: int, LS: int) -> str:
    if NT == NS == 1 and LT == LS == 0:
        return "DSP"
    return "SO" if LT == LS == 0 else "SF"


def _blk(op: Launch) -> str:
    return " ".join(f"(t{i},s{j})" for i, j in op.blocks)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
CASES = (
    ("A", "slices compute longer than they transfer", Costs(1.0, 0.6, 0.5, 0.4),
     [(1, 1, 0, 0), (4, 4, 0, 0), (4, 4, 1, 0), (4, 4, 1, 1), (4, 4, 1, 2), (4, 4, 1, 3), (4, 4, 1, 4),
      (8, 8, 0, 0), (8, 8, 1, 6)]),
    ("B", "slices still outlast their transfers, but L_S decides whether the lifted transfers fit",
     Costs(1.0, 0.5, 0.95, 0.45),
     [(4, 4, 0, 0), (4, 4, 1, 1), (4, 4, 1, 2), (4, 4, 1, 3), (4, 4, 1, 4)]),
    ("C", "transfers longer than compute", Costs(1.0, 0.6, 1.5, 1.2),
     [(1, 1, 0, 0), (4, 4, 0, 0), (4, 4, 1, 1), (4, 4, 1, 3), (4, 4, 1, 4), (8, 8, 0, 0), (8, 8, 1, 6)]),
)
SWEEP_SHAPES = ((2, 2), (2, 4), (3, 5), (4, 2), (4, 4), (6, 6), (8, 8))


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOL * max(1.0, abs(b))


def _fit_text(tl: Timeline) -> str:
    if not (tl.LT or tl.LS):
        return "-"
    if tl.lifted_fit:
        return "yes"
    kinds = sorted({s.op.kind for s in tl.misfits})
    return "no: " + (kinds[0] if len(kinds) == 1 else "both")


def _table(name: str, title: str, costs: Costs, rows, n_pairs: int, merge: bool, failures: List[str]):
    print(f"case {name}: {title}")
    print(f"  ({costs}, per layer pair)")
    print(f"  {'system':<6} {'N_T':>3} {'N_S':>3} {'L_T':>3} {'L_S':>3}  {f'total({n_pairs})':>10}  "
          f"{'exposed/pair':>12}  {'first pair':>10}  {'formula':>8}  {'lifted fit':<10}  {'check':<8} formula")
    out = []
    for (NT, NS, LT, LS) in rows:
        tl = simulate(NT, NS, LT, LS, n_pairs, costs, merge)
        f = paper_formula(NT, NS, LT, LS, costs)
        if formula_expected(tl):
            ok = _close(tl.steady, f)
            check = "ok" if ok else "MISMATCH"
            if not ok:
                failures.append(f"case {name} {(NT, NS, LT, LS)}: exposed/pair {tl.steady:.6g} vs formula {f:.6g}")
        else:
            check = f"{tl.steady / f:.2f}x" if f > 0 else "-"
        if not _close(tl.total, tl.compute + tl.exposed_trace):
            failures.append(f"case {name} {(NT, NS, LT, LS)}: trace identity off by "
                            f"{tl.total - tl.compute - tl.exposed_trace:.3g}")
        mid = tl.per_pair[1:-1] or tl.per_pair
        if max(mid) - min(mid) > TOL * max(1.0, tl.steady):
            failures.append(f"case {name} {(NT, NS, LT, LS)}: exposure differs between steady layer pairs")
        print(f"  {system_name(NT, NS, LT, LS):<6} {NT:>3} {NS:>3} {LT:>3} {LS:>3}  {tl.total:>10.4f}  "
              f"{tl.steady:>12.5f}  {tl.first:>10.5f}  {f:>8.5f}  {_fit_text(tl):<10}  {check:<8} "
              f"{formula_text(LT, LS, NT, NS)}")
        out.append(tl)
    return out


def _print_timeline(tl: Timeline, layer: int):
    print(f"timeline of layer pair {layer} (N_T={tl.NT} N_S={tl.NS} L_T={tl.LT} L_S={tl.LS}; {tl.costs}):")
    lo = min(s.start for s in tl.spans if s.stream == "compute" and s.op.layer == layer)
    hi = max(s.end for s in tl.spans if s.stream == "compute" and s.op.layer == layer)
    for s in tl.spans:
        if s.end <= lo - EPS or s.start >= hi + EPS:
            continue
        if s.stream == "compute":
            extra = (f"  waited {s.wait:.5f} for {s.waited_for.kind} {_blk(s.waited_for)}"
                     if s.waited_for is not None else "")
            print(f"  {s.start:9.5f} {s.end:9.5f}  compute {s.op.tag:<8}{extra}")
        else:
            print(f"  {s.start:9.5f} {s.end:9.5f}  comm    {s.op.kind} {_blk(s.op):<24} "
                  f"feeds layer {s.op.layer}, launched {s.op.point}")


def _property_test(count: int, seed: int, n_pairs: int) -> int:
    """Random draws: the paper's formula wherever formula_expected says it applies, the exact intra-only
    formula for every L_T = L_S = 0 draw, the lower bound everywhere, and the trace identity."""
    import random
    rnd = random.Random(seed)
    expected = bad = so_n = so_bad = lb_bad = ident_bad = 0
    examples = []
    for _ in range(count):
        cs, ct = rnd.uniform(0.2, 2.0), rnd.uniform(0.1, 2.0)
        costs = Costs(cs, ct, rnd.uniform(0.01, 1.0) * cs * rnd.choice([1.0, 1.0, 1.5]),
                      rnd.uniform(0.01, 1.0) * ct * rnd.choice([1.0, 1.0, 1.5]))
        NT, NS = rnd.randint(1, 8), rnd.randint(1, 8)
        LT, LS = rnd.randint(0, min(2, NT)), rnd.randint(0, NS)
        merge = rnd.random() < 0.3
        tl = simulate(NT, NS, LT, LS, n_pairs, costs, merge)
        if formula_expected(tl):
            expected += 1
            if not _close(tl.steady, paper_formula(NT, NS, LT, LS, costs)):
                bad += 1
                examples.append((NT, NS, LT, LS, merge, str(costs), tl.steady))
        if not (LT or LS):
            so_n += 1
            so_bad += not _close(tl.steady, intra_exposed(NT, NS, costs))
        lb_bad += tl.steady < lower_bound(costs) - TOL
        ident_bad += not _close(tl.total, tl.compute + tl.exposed_trace)
    print(f"property test: {count} random draws (seed {seed}, {n_pairs} layer pairs)")
    print(f"  paper formula where expected (slices outlast transfers and lifted transfers fit, or N_T=N_S=1): "
          f"{expected - bad} of {expected} hold")
    print(f"  intra-only (L_T=L_S=0), any costs: max(Comm/N, Comm - Comp (N-1)/N) per layer in {so_n - so_bad} of {so_n}")
    print(f"  below the lower bound Comm_S + Comm_T - Comp_S - Comp_T: {lb_bad}; trace identity violated: {ident_bad}")
    for e in examples[:10]:
        print(f"  counterexample: {e}")
    return 1 if (bad or so_bad or lb_bad or ident_bad) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scalefusion.sim.timing_model", description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=int, default=28, help="layer pairs (default 28, STDiT3-XL/2)")
    ap.add_argument("--merge", action="store_true", help="merge the unlifted blocks of a slice into one transfer")
    ap.add_argument("--nt", type=int)
    ap.add_argument("--ns", type=int)
    ap.add_argument("--lt", type=int, default=1)
    ap.add_argument("--ls", type=int, default=3)
    ap.add_argument("--comp-s", type=float, default=1.0)
    ap.add_argument("--comp-t", type=float, default=0.6)
    ap.add_argument("--comm-s", type=float, default=0.5)
    ap.add_argument("--comm-t", type=float, default=0.4)
    ap.add_argument("--latency", type=float, default=0.0, help="fixed cost per collective")
    ap.add_argument("--overhead", type=float, default=0.0, help="fixed cost per compute slice")
    ap.add_argument("--timeline", action="store_true", help="print one steady-state layer pair op by op")
    ap.add_argument("--random", type=int, default=0, metavar="N",
                    help="property test on N random (costs, N_T, N_S, L_T, L_S, merge) draws instead of the tables")
    ap.add_argument("--seed", type=int, default=1, help="seed for --random")
    args = ap.parse_args(argv)
    L = args.pairs

    if args.random:
        return _property_test(args.random, args.seed, min(L, 6))

    if args.nt is not None or args.ns is not None:         # one custom configuration
        NT, NS = args.nt or 4, args.ns or 4
        costs = Costs(args.comp_s, args.comp_t, args.comm_s, args.comm_t, args.latency, args.overhead)
        tl = simulate(NT, NS, args.lt, args.ls, L, costs, args.merge)
        f = paper_formula(NT, NS, args.lt, args.ls, costs)
        print(f"N_T={NT} N_S={NS} L_T={args.lt} L_S={args.ls} pairs={L} merge={args.merge}; {costs}")
        print(f"  total {tl.total:.6g} = compute {tl.compute:.6g} + exposed {tl.exposed:.6g} "
              f"(trace method: comm {tl.comm:.6g} - overlap {tl.overlap:.6g} = {tl.exposed_trace:.6g})")
        print(f"  exposed per layer pair: steady {tl.steady:.6g}, first {tl.first:.6g}; paper formula "
              f"{formula_text(args.lt, args.ls, NT, NS)} = {f:.6g}; slices outlast transfers: "
              f"{slices_outlast_transfers(NT, NS, costs, args.merge)}; lifted fit: {_fit_text(tl)}")
        if not (args.lt or args.ls):
            print(f"  intra-only, any costs: max(Comm/N, Comm - Comp (N-1)/N) per layer = "
                  f"{intra_exposed(NT, NS, costs):.6g}")
        print(f"  lower bound for any schedule: {lower_bound(costs):.6g} per pair")
        if args.timeline:
            _print_timeline(tl, L // 2)
        return 0

    failures: List[str] = []
    print(f"timing_model: corrected schedule on one compute and one communication stream; {L} layer pairs;")
    print("  'exposed/pair' = compute-stream idle time per layer pair in steady state; 'check' compares it with the")
    print("  paper's formula where that formula applies, else prints exposed/pair as a multiple of the formula")
    for name, title, costs, rows in CASES:
        print()
        tls = _table(name, title, costs, rows, L, args.merge, failures)
        if name == "B":
            why = {"T2S": "lifted T2S outlast the temporal layer (too little of its traffic was lifted out)",
                   "S2T": "lifted S2T outlast the spatial layer (too much traffic was lifted into it)"}
            fit = [tl for tl in tls if tl.LT and tl.lifted_fit]
            holds = all(_close(tl.steady, paper_formula(tl.NT, tl.NS, tl.LT, tl.LS, costs)) for tl in fit)
            print(f"  L_S = {', '.join(str(tl.LS) for tl in fit)}: lifted transfers fit and the formula "
                  f"{'holds' if holds else 'DOES NOT hold'}")
            for tl in tls:
                if tl.LT and not tl.lifted_fit:
                    kinds = sorted({s.op.kind for s in tl.misfits})
                    print(f"  L_S = {tl.LS}: {'; '.join(why[k] for k in kinds)}, exposing "
                          f"{tl.steady - paper_formula(tl.NT, tl.NS, tl.LT, tl.LS, costs):+.5f} beyond the formula")
        if name == "C":
            so = [(tl, intra_exposed(tl.NT, tl.NS, costs)) for tl in tls if not (tl.LT or tl.LS)]
            so_good = all(_close(tl.steady, v) for tl, v in so)
            if not so_good:
                failures.append("case C: intra-only exposure differs from max(Comm/N, Comm - Comp (N-1)/N)")
            print(f"  without lifting each layer exposes max(Comm/N, Comm - Comp (N-1)/N): "
                  + ", ".join(f"({tl.NT},{tl.NS}) {v:.5f}" for tl, v in so)
                  + f" -> {'ok' if so_good else 'MISMATCH'}")
            lb = lower_bound(costs)
            print(f"  no schedule exposes less than Comm_S + Comm_T - Comp_S - Comp_T = {lb:.5f} per pair; "
                  f"lifting rows are above it by "
                  + ", ".join(f"({tl.NT},{tl.NS},{tl.LT},{tl.LS}) {tl.steady - lb:+.5f}" for tl in tls if tl.LT or tl.LS))
            if any(tl.steady < lb - TOL for tl in tls):
                failures.append("case C: a schedule beats the communication lower bound")

    # ---- checks over a sweep of slice counts ---------------------------------------------
    costs = CASES[0][2]
    so_ok = so_n = sf_ok = sf_n = unfit = 0
    for NT, NS in SWEEP_SHAPES:
        tl = simulate(NT, NS, 0, 0, L, costs, args.merge)
        so_n += 1
        so_ok += _close(tl.steady, paper_formula(NT, NS, 0, 0, costs))
        for LS in range(1, NS + 1):
            tl = simulate(NT, NS, 1, LS, L, costs, args.merge)
            if not tl.lifted_fit:
                unfit += 1
                continue
            sf_n += 1
            sf_ok += _close(tl.steady, paper_formula(NT, NS, 1, LS, costs))
    default = simulate(4, 4, 1, 3, L, costs, args.merge)
    k = L // 2
    st = default.stalls(k)
    exp_txt = "; ".join(f"{s.op.tag} waits {s.wait:.5f} for {s.waited_for.kind} {_blk(s.waited_for)} "
                        f"(launched {s.waited_for.point})" for s in st)
    exposed_ok = ([(s.op.kind, s.op.index, s.waited_for.kind, s.waited_for.blocks) for s in st]
                  == [("spatial", 0, "T2S", ((0, 3),)), ("temporal", 0, "S2T", ((3, 0),))])

    print()
    shapes = " ".join(f"({a},{b})" for a, b in SWEEP_SHAPES)
    print(f"checks, case A costs, (N_T,N_S) in {shapes}:")
    print(f"  L_T = L_S = 0: exposed/pair = Comm_S/N_T + Comm_T/N_S in {so_ok} of {so_n}")
    print(f"  L_T = 1, every L_S in 1..N_S whose lifted transfers fit: exposed/pair = (Comm_S + Comm_T)/(N_T N_S) "
          f"in {sf_ok} of {sf_n} ({unfit} did not fit)")
    print(f"  every table row: total = compute + (comm - overlap), the trace identity; steady layer pairs identical")
    print(f"  default (4,4,1,3), case A, layer pair {k}: {exp_txt}")
    print(f"    -> {'matches' if exposed_ok else 'DOES NOT MATCH'} the expected launch order, where (t0, s3) and (t3, s0) "
          f"are the only exposed blocks")
    if so_ok != so_n:
        failures.append(f"intra-only formula off in {so_n - so_ok} of {so_n}")
    if sf_ok != sf_n:
        failures.append(f"inter-layer formula off in {sf_n - sf_ok} of {sf_n}")
    if not exposed_ok:
        failures.append("exposed blocks at the default are not (t0, s3) and (t3, s0)")
    if args.timeline:
        print()
        _print_timeline(default, k)
    print()
    if failures:
        print("FAILED checks:")
        for f in failures:
            print("  " + f)
        return 1
    print("all checks pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
