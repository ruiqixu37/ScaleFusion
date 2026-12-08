"""Numpy simulation of the block schedule on P ranks.

Checks two claims about the paper's Algorithm 1:

  * the corrected Algorithm 1 reproduces an unsliced reference exactly, for
    jagged tables, a P that divides neither T nor S, empty pieces and empty
    slices, N_T = N_S = 1, and every (L_T, L_S) in [0..N_T] x [0..N_S];
  * the loops as printed in the paper (the three errata undone) fail on a
    missing block for every (L_T, L_S) except (0, 0) and (N_T, N_S).

It is an independent re-implementation: pure python + numpy, sharing only the
partition table (scalefusion.partition, no torch) with scalefusion.schedule and
scalefusion.comm, which it does not import.

What is simulated
-----------------
* P ranks, each a Python generator that holds its own numpy arrays in the
  two layouts and runs the schedule on them:
      x[j] = [B, T, c[j][r], C]    all frames, own tokens  -> temporal layers
      y[i] = [B, m[i][r], S, C]    own frames, all tokens  -> spatial layers
* Block all-to-alls as explicit numpy copies between simulated ranks. A
  launch copies the rank's send pieces at its launch point, which is where the
  real code packs its send buffer, so data written later cannot leak in. An
  engine matches the k-th collective of every rank, checks that all ranks
  agree on its kind, its blocks and every piece's shape (a disagreement would
  hang or corrupt NCCL), and copies each piece to its destination. A wait
  blocks the rank until every rank has joined that collective; if every live
  rank is blocked, the run is reported as a hang.
* The schedule as an op list in issue order (schedule_ops): the corrected
  loops, the printed loops, or any subset of the errata undone, optionally
  merging the unlifted blocks of a slice into one transfer (the merge flag of
  scalefusion.schedule). The same op list drives timing_model.py.
* Toy layers that are sensitive to token order and to token identity. The
  spatial layer mixes all S tokens of each frame with a fixed random S x S
  matrix and adds a term indexed by the global frame (the role x_mask's
  per-frame modulation plays). The temporal layer weights frames by position
  (a RoPE stand-in), takes a running sum along T and adds a term indexed by the
  global token. Each layer also mixes channels and applies z / (1 + |z|) with a
  residual. Every reduction runs in a fixed order through elementwise IEEE
  operations, without BLAS, pairwise sums or libm, so the sliced run must match
  the unsliced [B, T, S, C] reference bit for bit, and the check is exact
  equality.

Detected faults: "missing block (i,j)" (a slice consumes a block that has no
transfer in flight), a block launched again before it is consumed, a block
consumed twice in one layer, transfers left in flight at the end, a send read
from a slice that has not been produced, ranks that disagree on a collective, a
hang, and any value that differs from the reference. A pass also requires
each layer pair to move exactly 2 x B*T*S*C elements, which is the whole hidden
state once in each direction, as in DSP.

CLI:  python -m scalefusion.sim.schedule_sim [--pairs 3] [--random N] [--list]
      python -m scalefusion.sim.schedule_sim --one T S P NT NS LT LS [--variant printed] [--merge]
Exit code 1 if the corrected schedule fails anywhere, 2 if a negative control
goes undetected, 0 otherwise.
"""
import argparse
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scalefusion.partition import PartitionTable

Block = Tuple[int, int]

ERRATA = {
    1: "line 9: unlifted spatial-layer loop runs j over [L_S, N_S), not [0, N_S)",
    2: "line 17: unlifted temporal-layer loop runs i over [L_T, N_T), not [0, N_T)",
    3: "line 18: temporal-layer A2A reads x, not y (the spatial layer's output)",
}
CORRECTED: Tuple[int, ...] = ()
PRINTED: Tuple[int, ...] = (1, 2, 3)
FEED = {"spatial": "T2S", "temporal": "S2T"}      # consumer layer -> the A2A that feeds it

FAULTS = {   # negative controls: deliberate bugs the simulation must catch
    "rank_order": "spatial gather concatenates the source ranks in reverse order",
    "slice_order": "temporal gather concatenates the temporal slices in reverse order",
    "local_frames": "spatial layer gets slice-relative frame indices (x_mask sliced wrong)",
    "early_lift": "lifted T2S launched before the temporal slice that produces it",
    "relaunch": "unlifted spatial-layer loop also covers the lifted slices i < L_T",
    "skip_empty": "a rank whose pieces are all zero-size skips the collective",
}
_SCHEDULE_FAULTS = ("early_lift", "relaunch")


def variant_name(errata: Sequence[int]) -> str:
    e = tuple(sorted(set(errata)))
    if not e:
        return "corrected"
    if e == PRINTED:
        return "printed"
    return "erratum " + "+".join(map(str, e))


# --------------------------------------------------------------------------
# The schedule as an op list (issue order)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Launch:
    """Start one block all-to-all: one collective, carrying several blocks when merged."""
    kind: str                     # "T2S": x -> y, feeds a spatial layer; "S2T": y -> x, feeds a temporal layer
    blocks: Tuple[Block, ...]
    layer: int                    # layer pair whose consumer reads these blocks
    lifted: bool                  # launched while the previous layer computes (inter-layer scheduling)
    src: str                      # array the send pieces are cut from: "x" or "y"
    point: str                    # launch point, for timelines: "prime", "start S2", "after T1.s3", ...


@dataclass(frozen=True)
class Compute:
    """Run one slice of a layer once all its blocks have arrived."""
    kind: str                     # "spatial" (runs temporal slice `index`) or "temporal" (spatial slice `index`)
    layer: int
    index: int
    consumes: Tuple[Block, ...]   # in concatenation order: (i, 0..NS-1) or (0..NT-1, j)

    @property
    def tag(self) -> str:
        return f"S{self.layer}.t{self.index}" if self.kind == "spatial" else f"T{self.layer}.s{self.index}"

    @property
    def label(self) -> str:
        if self.kind == "spatial":
            return f"spatial layer {self.layer} slice t{self.index}"
        return f"temporal layer {self.layer} slice s{self.index}"


def schedule_ops(NT: int, NS: int, LT: int, LS: int, n_pairs: int, errata: Sequence[int] = CORRECTED,
                 merge: bool = False, fault: Optional[str] = None) -> List[object]:
    """Algorithm 1 as an issue-order list of Launch / Compute ops.

    errata=() gives the corrected loops; errata=(1, 2, 3) the loops as
    printed in the paper; any subset undoes only those fixes. Erratum 3 marks
    the unlifted temporal-layer sends with src="x" (see _rank_program for what
    reading x means). merge=True sends the unlifted blocks of a slice as one
    transfer; lifted blocks always go one per block, each as soon as its
    producer finishes. `fault` injects one of the schedule-level negative
    controls ("early_lift", "relaunch").
    """
    if not (0 <= LT <= NT and 0 <= LS <= NS):
        raise ValueError(f"need 0 <= LT <= NT and 0 <= LS <= NS, got NT={NT} NS={NS} LT={LT} LS={LS}")
    if n_pairs < 1:
        raise ValueError("need at least one layer pair")
    if set(errata) - set(ERRATA):
        raise ValueError(f"unknown errata {sorted(set(errata) - set(ERRATA))}")
    ops: List[object] = []

    def launch(kind, blocks, layer, lifted, src, point):
        groups = ([blocks] if blocks else []) if (merge and not lifted) else [[b] for b in blocks]
        for g in groups:
            ops.append(Launch(kind, tuple(g), layer, lifted, src, point))

    for j in range(NS):                                        # prime layer 0 as if a temporal layer came first
        for i in range(LT):
            launch("T2S", [(i, j)], 0, True, "x", "prime")
    for k in range(n_pairs):
        last = k == n_pairs - 1
        # ---- spatial layer k: one temporal slice at a time ----
        js = range(LS, NS) if 1 in errata else range(NS)       # erratum 1
        for i in range(0 if fault == "relaunch" else LT, NT):
            launch("T2S", [(i, j) for j in js], k, False, "x", f"start S{k}")
        for i in range(NT):
            ops.append(Compute("spatial", k, i, tuple((i, j) for j in range(NS))))
            for j in range(LS):                                # lifted: feeds temporal layer k
                launch("S2T", [(i, j)], k, True, "y", f"after S{k}.t{i}")
        # ---- temporal layer k: one spatial slice at a time ----
        is_ = range(LT, NT) if 2 in errata else range(NT)      # erratum 2
        src = "x" if 3 in errata else "y"                      # erratum 3
        for j in range(LS, NS):
            launch("S2T", [(i, j) for i in is_], k, False, src, f"start T{k}")
        for j in range(NS):
            if not last and fault == "early_lift":
                for i in range(LT):
                    launch("T2S", [(i, j)], k + 1, True, "x", f"before T{k}.s{j}")
            ops.append(Compute("temporal", k, j, tuple((i, j) for i in range(NT))))
            if not last and fault != "early_lift":
                for i in range(LT):                            # lifted: feeds spatial layer k + 1
                    launch("T2S", [(i, j)], k + 1, True, "x", f"after T{k}.s{j}")
    return ops


def coverage(ops: Sequence[object]):
    """Walk an op list without data.

    Returns (missing, leftover): missing[(layer, consumer kind)] lists the
    blocks that consumer reads while no transfer of them is in flight;
    leftover lists the (kind, block) still in flight at the end.
    """
    inflight = {"T2S": set(), "S2T": set()}
    missing: Dict[Tuple[int, str], List[Block]] = defaultdict(list)
    for op in ops:
        if isinstance(op, Launch):
            inflight[op.kind].update(op.blocks)
        else:
            box = inflight[FEED[op.kind]]
            for b in op.consumes:
                if b in box:
                    box.remove(b)
                else:
                    missing[(op.layer, op.kind)].append(b)
    leftover = [(kind, b) for kind in ("T2S", "S2T") for b in sorted(inflight[kind])]
    return dict(missing), leftover


# --------------------------------------------------------------------------
# Toy layers: order-sensitive, bitwise reproducible for any slice shape
# --------------------------------------------------------------------------
def _squash(z: np.ndarray) -> np.ndarray:
    """Smooth bounded nonlinearity from correctly rounded IEEE operations only (no libm call)."""
    return z / (1.0 + np.abs(z))


def _mix(h: np.ndarray, W: np.ndarray, axis: int) -> np.ndarray:
    """out[.., a, ..] = sum_u W[a, u] * h[.., u, ..] along `axis`.

    Accumulated in fixed u order with elementwise multiply/add (no BLAS, no
    pairwise summation), so every output element is computed by the same
    operation sequence whatever the sizes of the other dimensions.
    """
    n = h.shape[axis]
    shape = [1] * h.ndim
    shape[axis] = n
    out = np.zeros(h.shape)
    for u in range(n):
        out += W[:, u].reshape(shape) * np.take(h, [u], axis=axis)
    return out


class ToySpatial:
    """Spatial-layer stand-in: frames are a batch dimension; all S tokens of a frame are mixed."""

    def __init__(self, rng, T: int, S: int, C: int):
        self.W = rng.standard_normal((S, S)) / np.sqrt(S)   # dense random: any token permutation shows
        self.V = rng.standard_normal((C, C)) / np.sqrt(C)
        self.frame_term = rng.standard_normal((T, C))      # indexed by global frame, like x_mask's modulation

    def __call__(self, h: np.ndarray, frames: np.ndarray) -> np.ndarray:   # h [B, t, S, C], frames [t]
        z = _mix(_mix(h, self.W, 2), self.V, 3) + self.frame_term[frames][None, :, None, :]
        return h + _squash(z)


class ToyTemporal:
    """Temporal-layer stand-in: tokens are a batch dimension; all T frames of a token are mixed in order."""

    def __init__(self, rng, T: int, S: int, C: int):
        self.pos = rng.uniform(0.5, 1.5, (T, C))           # per-frame weight: a RoPE stand-in
        self.V = rng.standard_normal((C, C)) / np.sqrt(C)
        self.token_term = rng.standard_normal((S, C))      # indexed by global token

    def __call__(self, h: np.ndarray, tokens: np.ndarray) -> np.ndarray:   # h [B, T, s, C], tokens [s]
        z = np.cumsum(h * self.pos[None, :, None, :], axis=1)              # running sum: order-dependent in T
        z = _mix(z, self.V, 3) + self.token_term[tokens][None, None, :, :]
        return h + _squash(z)


def reference(x: np.ndarray, layers) -> np.ndarray:
    """The unsliced model on the full [B, T, S, C] array."""
    frames, tokens = np.arange(x.shape[1]), np.arange(x.shape[2])
    for spatial, temporal in layers:
        x = temporal(spatial(x, frames), tokens)
    return x


@lru_cache(maxsize=64)
def _problem(T: int, S: int, n_pairs: int, B: int, C: int, seed: int):
    rng = np.random.default_rng([seed, T, S, n_pairs, B, C])
    layers = tuple((ToySpatial(rng, T, S, C), ToyTemporal(rng, T, S, C)) for _ in range(n_pairs))
    x = rng.standard_normal((B, T, S, C))
    return x, layers, reference(x, layers)


# --------------------------------------------------------------------------
# Errors the simulation reports
# --------------------------------------------------------------------------
class SimError(Exception):
    status = "error"


class MissingBlock(SimError):
    status = "missing block"

    def __init__(self, block: Block, op: Compute, rank: int):
        self.block, self.op, self.rank = block, op, rank
        super().__init__(f"missing block ({block[0]},{block[1]}): {op.label} on rank {rank} consumes it, "
                         f"but no {FEED[op.kind]} transfer of it is in flight")


class DoubleLaunch(SimError):
    status = "double launch"


class DoubleConsume(SimError):
    status = "double consume"


class Unconsumed(SimError):
    status = "unconsumed block"


class StaleRead(SimError):
    status = "read before produced"


class Disagree(SimError):
    status = "ranks disagree"


class Hang(SimError):
    status = "hang"


class BadPiece(SimError):
    status = "bad piece shape"


def _fmt(blocks) -> str:
    return " ".join(f"({i},{j})" for i, j in blocks)


# --------------------------------------------------------------------------
# One simulated rank, and the engine that connects the ranks
# --------------------------------------------------------------------------
@dataclass
class Stats:
    collectives: int = 0
    block_transfers: int = 0
    pieces: int = 0
    empty_pieces: int = 0
    elements: int = 0             # every piece, a rank's piece to itself included
    remote_elements: int = 0      # pieces that cross ranks


def _rank_program(r: int, tab: PartitionTable, ops, x_local: List[np.ndarray], layers, fault: Optional[str]):
    """Rank r runs the op list on its own arrays.

    Yields ("post", kind, blocks, send) and receives the collective's sequence
    number; yields ("wait", seq) and receives {block: [P pieces, source-rank
    order]}. Returns its final x.

    Erratum 3 ("the temporal-layer A2A reads x") sends, for each block, the
    values the hidden state had before the spatial layer instead of the
    spatial layer's output. Each rank still holds those values in y layout as
    the spatial layer's gathered input, so the S->T send cuts them from there.
    """
    P, NT, NS, S = tab.P, tab.NT, tab.NS, tab.S
    B, C = x_local[0].shape[0], x_local[0].shape[-1]
    x: List[Optional[np.ndarray]] = list(x_local)    # x[j]: [B, T, c[j][r], C]
    y: List[Optional[np.ndarray]] = [None] * NT      # y[i]: [B, m[i][r], S, C], spatial output
    y_in: List[Optional[np.ndarray]] = [None] * NT   # spatial input, same layout (erratum 3 reads it)
    inflight: Dict[str, Dict[Block, Optional[int]]] = {"T2S": {}, "S2T": {}}
    arrived: Dict[int, Dict[Block, List[np.ndarray]]] = {}
    consumed = set()

    def recv_shape(kind, i, j, src):
        return (B, tab.m[i][r], tab.c[j][src], C) if kind == "T2S" else (B, tab.m[i][src], tab.c[j][r], C)

    for op in ops:
        if isinstance(op, Launch):
            box = inflight[op.kind]
            send: List[List[np.ndarray]] = [[] for _ in range(P)]      # send[dst][n]: piece of block n
            for (i, j) in op.blocks:
                if (i, j) in box:
                    raise DoubleLaunch(f"{op.kind} block ({i},{j}) launched again ({op.point}) on rank {r} "
                                       f"while an earlier transfer of it is still unconsumed")
                if op.kind == "T2S":         # rank r sends rank q the frames q owns: [B, m[i][q], c[j][r], C]
                    for q in range(P):
                        send[q].append(np.array(x[j][:, tab.owned_frames(i, q)], copy=True))
                else:                        # rank r sends rank p the tokens p owns: [B, m[i][r], c[j][p], C]
                    buf = y[i] if op.src == "y" else y_in[i]
                    if buf is None:
                        raise StaleRead(f"S2T ({i},{j}) at {op.point} reads temporal slice {i} on rank {r} "
                                        f"before any spatial layer produced it")
                    for p in range(P):
                        send[p].append(np.array(buf[:, :, tab.owned_tokens(j, p)], copy=True))
            if (fault == "skip_empty" and all(a.size == 0 for row in send for a in row)
                    and all(0 in recv_shape(op.kind, i, j, s) for (i, j) in op.blocks for s in range(P))):
                for b in op.blocks:
                    box[b] = None            # the faulty rank thinks it has nothing to exchange
                continue
            seq = yield ("post", op.kind, op.blocks, send)
            for b in op.blocks:
                box[b] = seq
            continue

        feed = FEED[op.kind]
        box = inflight[feed]
        order = op.consumes[::-1] if (fault == "slice_order" and op.kind == "temporal") else op.consumes
        pieces: List[np.ndarray] = []
        for b in order:
            key = (op.layer, op.kind, b)
            if key in consumed:
                raise DoubleConsume(f"{op.label} on rank {r} consumes block ({b[0]},{b[1]}) a second time")
            consumed.add(key)
            if b not in box:
                raise MissingBlock(b, op, r)
            seq = box.pop(b)
            if seq is None:                  # skipped by the skip_empty fault
                got = [np.zeros(recv_shape(feed, b[0], b[1], s)) for s in range(P)]
            else:
                if seq not in arrived:
                    arrived[seq] = yield ("wait", seq)
                got = arrived[seq].pop(b)
                if not arrived[seq]:
                    del arrived[seq]
            if fault == "rank_order" and op.kind == "spatial":
                got = got[::-1]
            pieces.extend(got)

        if op.kind == "spatial":
            i = op.index
            h = np.concatenate(pieces, axis=2)                       # [B, m[i][r], S, C], (slice, rank) order
            if h.shape != (B, tab.m[i][r], S, C):
                raise BadPiece(f"{op.label} on rank {r}: gathered {h.shape}, want {(B, tab.m[i][r], S, C)}")
            fr = tab.rows(i, r) if fault == "local_frames" else tab.owned_frames(i, r)
            y_in[i] = h
            y[i] = layers[op.layer][0](h, np.arange(fr.start, fr.stop)) if tab.m[i][r] else h  # empty: skip call
        else:
            j = op.index
            h = np.concatenate(pieces, axis=1)                       # [B, T, c[j][r], C]
            if h.shape != (B, tab.T, tab.c[j][r], C):
                raise BadPiece(f"{op.label} on rank {r}: gathered {h.shape}, want {(B, tab.T, tab.c[j][r], C)}")
            to = tab.owned_tokens(j, r)
            x[j] = layers[op.layer][1](h, np.arange(to.start, to.stop)) if tab.c[j][r] else h

    left = [f"{kind} ({b[0]},{b[1]})" for kind in ("T2S", "S2T") for b in sorted(inflight[kind])]
    if left:
        raise Unconsumed(f"rank {r} ends with transfers never consumed: {', '.join(left)}")
    return x


def _exchange(tab: PartitionTable, seq: int, posts, stats: Stats):
    """Execute collective #seq once every rank has posted it: check agreement, copy every piece."""
    P = tab.P
    kind, blocks = posts[0][0], posts[0][1]
    for q in range(1, P):
        if (posts[q][0], posts[q][1]) != (kind, blocks):
            raise Disagree(f"collective #{seq}: rank 0 posts {kind} {_fmt(blocks)}, "
                           f"rank {q} posts {posts[q][0]} {_fmt(posts[q][1])}")
    recv: List[Dict[Block, List[np.ndarray]]] = [dict() for _ in range(P)]
    for n, (i, j) in enumerate(blocks):
        for dst in range(P):
            got = []
            for src in range(P):
                piece = posts[src][2][dst][n]
                want = (tab.m[i][dst], tab.c[j][src]) if kind == "T2S" else (tab.m[i][src], tab.c[j][dst])
                if piece.ndim != 4 or tuple(piece.shape[1:3]) != want:
                    raise BadPiece(f"collective #{seq} {kind} ({i},{j}): rank {src} sends rank {dst} "
                                   f"{piece.shape}, the table says [B, {want[0]}, {want[1]}, C]")
                got.append(np.array(piece, copy=True))       # the wire: src's send buffer -> dst's receive buffer
                stats.pieces += 1
                stats.elements += piece.size
                stats.empty_pieces += int(piece.size == 0)
                if src != dst:
                    stats.remote_elements += piece.size
            recv[dst][(i, j)] = got
    stats.collectives += 1
    stats.block_transfers += len(blocks)
    return recv


def _run_ranks(tab: PartitionTable, programs, stats: Stats):
    """Drive the rank generators; collectives complete once every rank has posted them (in post order)."""
    P = tab.P
    posted: List[list] = [[] for _ in range(P)]
    delivered: Dict[int, list] = {}
    request: List[Optional[tuple]] = [None] * P
    result: List[Optional[list]] = [None] * P
    live: List[int] = []
    for r, g in enumerate(programs):
        try:
            request[r] = next(g)
            live.append(r)
        except StopIteration as stop:
            result[r] = stop.value
    while live:
        progressed = False
        for r in list(live):
            while True:
                what = request[r]
                if what[0] == "post":
                    posted[r].append(what[1:])
                    reply = len(posted[r]) - 1
                else:
                    seq = what[1]
                    if seq not in delivered:
                        if any(len(posted[q]) <= seq for q in range(P)):
                            break                           # blocked until every rank joins #seq
                        delivered[seq] = _exchange(tab, seq, [posted[q][seq] for q in range(P)], stats)
                    reply, delivered[seq][r] = delivered[seq][r], None
                progressed = True
                try:
                    request[r] = programs[r].send(reply)
                except StopIteration as stop:
                    result[r] = stop.value
                    live.remove(r)
                    break
        if not progressed:
            raise Hang("every live rank waits forever: "
                       + ", ".join(f"rank {r} on collective #{request[r][1]}" for r in live)
                       + f"; collectives posted per rank: {[len(p) for p in posted]}")
    counts = [len(p) for p in posted]
    if len(set(counts)) > 1:
        raise Disagree(f"ranks posted different numbers of collectives: {counts}")
    for seq in range(counts[0]):                            # collectives nobody waited on must still match
        if seq not in delivered:
            _exchange(tab, seq, [posted[q][seq] for q in range(P)], stats)
    return result


# --------------------------------------------------------------------------
# Configurations
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    T: int
    S: int
    P: int
    NT: int
    NS: int
    LT: int
    LS: int

    def __str__(self) -> str:
        return (f"T={self.T} S={self.S} P={self.P} NT={self.NT} NS={self.NS} "
                f"LT={self.LT} LS={self.LS}")

    def table(self) -> PartitionTable:
        return PartitionTable(self.T, self.S, self.P, self.NT, self.NS)


@dataclass
class Result:
    cfg: Config
    variant: str
    status: str                   # "exact", "wrong output", "wrong volume", or a SimError status
    detail: str = ""
    merge: bool = False
    fault: Optional[str] = None
    max_abs: float = 0.0
    stats: Stats = field(default_factory=Stats)

    @property
    def ok(self) -> bool:
        return self.status == "exact"


def run_config(cfg: Config, errata: Sequence[int] = CORRECTED, n_pairs: int = 3, merge: bool = False,
               fault: Optional[str] = None, B: int = 2, C: int = 3, seed: int = 0) -> Result:
    """Simulate one configuration on cfg.P ranks and compare with the unsliced reference."""
    if fault is not None and fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}; known: {sorted(FAULTS)}")
    tab = cfg.table()
    tab.validate()
    x, layers, ref = _problem(cfg.T, cfg.S, n_pairs, B, C, seed)
    ops = schedule_ops(cfg.NT, cfg.NS, cfg.LT, cfg.LS, n_pairs, errata, merge,
                       fault if fault in _SCHEDULE_FAULTS else None)
    rank_fault = None if fault in _SCHEDULE_FAULTS else fault
    stats = Stats()
    res = Result(cfg, variant_name(errata), "exact", merge=merge, fault=fault, stats=stats)
    programs = [_rank_program(r, tab, ops,
                              [np.array(x[:, :, tab.owned_tokens(j, r)], copy=True) for j in range(cfg.NS)],
                              layers, rank_fault)
                for r in range(cfg.P)]
    try:
        finals = _run_ranks(tab, programs, stats)
    except SimError as e:
        res.status, res.detail = e.status, str(e)
        return res
    out = np.full(x.shape, np.nan)
    for r in range(cfg.P):                                   # gather x layout back to [B, T, S, C]
        for j in range(cfg.NS):
            piece = finals[r][j]
            if piece.shape != (B, cfg.T, tab.c[j][r], C):
                res.status = BadPiece.status
                res.detail = f"rank {r} returns x[{j}] of shape {piece.shape}"
                return res
            out[:, :, tab.owned_tokens(j, r)] = piece
    if not np.array_equal(out, ref):
        diff = np.abs(out - ref)
        res.max_abs = float(np.nanmax(diff)) if np.isfinite(diff).any() else float("nan")
        res.status = "wrong output"
        res.detail = (f"{int(np.count_nonzero(~(out == ref)))} of {out.size} values differ, "
                      f"max |out - ref| = {res.max_abs:.3g}")
        return res
    want = 2 * n_pairs * x.size
    if stats.elements != want:
        res.status = "wrong volume"
        res.detail = f"moved {stats.elements} elements, want 2 x {n_pairs} x {x.size} = {want}"
    return res


# Default grid: 5 shapes x the 4 (LT, LS) at NT = NS = 1, plus every (LT, LS) of 8 (NT, NS) sweeps,
# each on its own jagged (T, S, P): 20 + 118 = 138 configurations.
NT1_SHAPES = ((8, 12, 4), (7, 10, 3), (2, 3, 4), (5, 6, 1), (9, 7, 2))
SWEEPS = (((2, 2), (3, 5, 4)), ((2, 3), (7, 10, 3)), ((3, 2), (9, 13, 4)), ((3, 4), (2, 3, 2)),
          ((4, 3), (11, 7, 2)), ((4, 4), (10, 11, 3)), ((1, 4), (6, 13, 3)), ((4, 1), (13, 6, 5)))
DEFAULT = Config(10, 11, 3, 4, 4, 1, 3)      # the paper's default (NT, NS, LT, LS) on a jagged table


def default_grid() -> List[Config]:
    grid = [Config(T, S, P, 1, 1, LT, LS) for (T, S, P) in NT1_SHAPES for LT in range(2) for LS in range(2)]
    for (NT, NS), (T, S, P) in SWEEPS:
        grid += [Config(T, S, P, NT, NS, LT, LS) for LT in range(NT + 1) for LS in range(NS + 1)]
    return grid


def random_grid(count: int, seed: int) -> List[Config]:
    rnd = random.Random(seed)
    out = []
    for _ in range(count):
        NT, NS = rnd.randint(1, 5), rnd.randint(1, 5)
        out.append(Config(rnd.randint(1, 14), rnd.randint(1, 14), rnd.randint(1, 5), NT, NS,
                          rnd.randint(0, NT), rnd.randint(0, NS)))
    return out


def features(cfg: Config) -> List[str]:
    tab = cfg.table()
    f = []
    if any(len(set(v)) > 1 for v in [tab.n, tab.s] + list(tab.m) + list(tab.c)):
        f.append("jagged")
    if cfg.P > 1 and cfg.T % cfg.P and cfg.S % cfg.P:
        f.append("P divides neither T nor S")
    if any(v == 0 for row in tab.m + tab.c for v in row):
        f.append("empty pieces")
    if 0 in tab.n or 0 in tab.s:
        f.append("empty slices")
    if cfg.NT == cfg.NS == 1:
        f.append("NT=NS=1")
    if cfg.P == 1:
        f.append("P=1")
    return f


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
_CHAR = {"exact": ".", "missing block": "M", "wrong output": "W"}


def _grid_rows(results: Dict[Tuple[int, int], str], NT: int, NS: int) -> List[str]:
    return [" ".join(_CHAR.get(results[(lt, ls)], "?") for ls in range(NS + 1)) for lt in range(NT + 1)]


def _shape_of(cfgs: List[Config]) -> str:
    shapes = sorted({(c.T, c.S, c.P) for c in cfgs})
    if len(shapes) == 1:
        T, S, P = shapes[0]
        return f"T={T} S={S} P={P}"
    return f"{len(shapes)} shapes"


def _one(args) -> int:
    T, S, P, NT, NS, LT, LS = args.one
    errata = {"corrected": CORRECTED, "printed": PRINTED}.get(args.variant)
    if errata is None:
        errata = tuple(int(e) for e in args.variant.split(","))
    cfg = Config(T, S, P, NT, NS, LT, LS)
    r = run_config(cfg, errata, args.pairs, merge=args.merge, fault=args.fault)
    tab = cfg.table()
    print(f"{cfg}  variant={r.variant} merge={args.merge} fault={args.fault} pairs={args.pairs}")
    print(f"  n={tab.n} s={tab.s}\n  m={tab.m}\n  c={tab.c}")
    print(f"  status: {r.status}{'  -- ' + r.detail if r.detail else ''}")
    st = r.stats
    print(f"  collectives {st.collectives}, block transfers {st.block_transfers}, pieces {st.pieces} "
          f"({st.empty_pieces} zero-size), elements moved {st.elements} ({st.remote_elements} across ranks)")
    return 0 if r.ok or errata or args.fault else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scalefusion.sim.schedule_sim", description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=int, default=3, help="layer pairs per forward (default 3)")
    ap.add_argument("--random", type=int, default=0, metavar="N",
                    help="also run N random configurations of the corrected schedule")
    ap.add_argument("--seed", type=int, default=0, help="seed for --random")
    ap.add_argument("--list", action="store_true", help="print every configuration's result")
    ap.add_argument("--one", type=int, nargs=7, metavar=("T", "S", "P", "NT", "NS", "LT", "LS"),
                    help="run a single configuration and print its details")
    ap.add_argument("--variant", default="corrected", help="with --one: corrected, printed, or errata like 1,3")
    ap.add_argument("--merge", action="store_true", help="with --one: merge the unlifted blocks of a slice")
    ap.add_argument("--fault", choices=sorted(FAULTS), help="with --one: inject a negative control")
    args = ap.parse_args(argv)
    if args.one:
        return _one(args)

    t0 = time.time()
    L = args.pairs
    grid = default_grid()
    n = len(grid)
    print(f"schedule_sim: corrected vs printed Algorithm 1 on P simulated numpy ranks; {L} layer pairs, B=2, C=3;")
    print("  outputs compared bit for bit with the unsliced [B, T, S, C] reference")
    feats = Counter(f for cfg in grid for f in features(cfg))
    print(f"grid: {n} configurations = {len(NT1_SHAPES)} shapes x 4 (LT,LS) at NT=NS=1 + every (LT,LS) in "
          f"[0..NT]x[0..NS] for (NT,NS) in {' '.join(f'({a},{b})' for (a, b), _ in SWEEPS)}")
    print("  contains: " + ", ".join(f"{k} {v}" for k, v in sorted(feats.items(), key=lambda kv: -kv[1])))

    # ---- 1. corrected schedule ----------------------------------------------------------
    print()
    corrected_fail = 0
    runs = [("one transfer per block", grid, False), ("unlifted blocks merged per slice", grid, True)]
    if args.random:
        runs.append((f"{args.random} random configurations (seed {args.seed})",
                     random_grid(args.random, args.seed), False))
    for title, cfgs, merge in runs:
        res = [run_config(c, CORRECTED, L, merge=merge) for c in cfgs]
        ok = sum(r.ok for r in res)
        corrected_fail += len(res) - ok
        print(f"corrected, {title}: {len(res)} configurations, {ok} pass"
              + ("" if ok == len(res) else f", {len(res) - ok} FAIL"))
        for r in res:
            if args.list or not r.ok:
                print(f"    {'ok  ' if r.ok else 'FAIL'} {r.cfg}  {r.status}  {r.detail}")
        if not merge and cfgs is grid and ok == len(res):
            empties = sum(r.stats.empty_pieces > 0 for r in res)
            print(f"    each pass: every block consumed exactly once per layer, 2 x B*T*S*C elements moved per "
                  f"layer pair; {empties} configurations exchanged zero-size pieces")

    # ---- 2. printed schedule ------------------------------------------------------------
    print()
    res_p = [run_config(c, PRINTED, L) for c in grid]
    cnt = Counter(r.status for r in res_p)
    print(f"printed Algorithm 1 (errata 1-3 undone): {n} configurations: "
          + ", ".join(f"{v} {k}" for k, v in cnt.most_common()))
    groups: Dict[Tuple[int, int], List[Result]] = defaultdict(list)
    for r in res_p:
        groups[(r.cfg.NT, r.cfg.NS)].append(r)
    claim = True
    print(f"    {'(NT,NS)':<8} {'table':<15} {'missing block at':<22} other (LT,LS)")
    for (NT, NS), rs in groups.items():
        by: Dict[Tuple[int, int], set] = defaultdict(set)
        for r in rs:
            by[(r.cfg.LT, r.cfg.LS)].add(r.status)
        missing = sorted(k for k, v in by.items() if v == {"missing block"})
        others = sorted(k for k in by if k not in missing)
        claim &= set(others) == {(0, 0), (NT, NS)}
        other_txt = ", ".join(f"({a},{b}) {'/'.join(sorted(by[(a, b)]))}" for a, b in others)
        print(f"    ({NT},{NS}){'':<3} {_shape_of([r.cfg for r in rs]):<15} "
              f"{f'{len(missing)} of {len(by)}':<22} {other_txt}")
    print(f"    claim 'fail on a missing block for every (L_T, L_S) except (0, 0) and (N_T, N_S)': "
          f"{'holds' if claim else 'DOES NOT HOLD'} in all {len(groups)} (NT,NS) groups")
    first = next(r for r in res_p if r.cfg == DEFAULT)
    print(f"    at the default ({DEFAULT}): {first.detail}")
    at00 = sorted({r.status for r in res_p if (r.cfg.LT, r.cfg.LS) == (0, 0)})
    atNN = sorted({r.status for r in res_p if (r.cfg.LT, r.cfg.LS) == (r.cfg.NT, r.cfg.NS)})
    print(f"    (0,0): {'/'.join(at00)}. Nothing is lifted, so every block is launched, but erratum 3 sends each "
          f"temporal layer the spatial layer's input")
    print(f"    (NT,NS): {'/'.join(atNN)}. Everything is lifted, so the loops the errata touch never run")
    miss, left = coverage(schedule_ops(4, 4, 1, 3, L, PRINTED))
    per = defaultdict(set)
    for (layer, kind), blocks in miss.items():
        per[kind].add(len(blocks))
    sp = "/".join(map(str, sorted(per["spatial"]))) or "0"
    te = "/".join(map(str, sorted(per["temporal"]))) or "0"
    print(f"    static count, printed loops at (NT,NS,LT,LS)=(4,4,1,3): each spatial layer is missing {sp} of 16 "
          f"block transfers, each temporal layer {te} of 16 (expected: 9 and 1); in flight at the end: {len(left)}")

    # ---- 3. errata one at a time on the default sweep ---------------------------------
    print()
    (NT, NS), (T, S, P) = next(s for s in SWEEPS if s[0] == (4, 4))
    variants = [CORRECTED, (1,), (2,), (3,), PRINTED]
    grids = []
    for e in variants:
        st = {(lt, ls): run_config(Config(T, S, P, NT, NS, lt, ls), e, L).status
              for lt in range(NT + 1) for ls in range(NS + 1)}
        grids.append(_grid_rows(st, NT, NS))
    w = 2 * (NS + 1) + 3
    print(f"errata one at a time, (NT,NS)=({NT},{NS}), T={T} S={S} P={P}; rows L_T=0..{NT}, columns L_S=0..{NS};")
    print("  . exact, M missing block, W wrong output")
    print("    " + "".join(f"{variant_name(e):<{w}}" for e in variants))
    for row in range(NT + 1):
        print("    " + "".join(f"{g[row]:<{w}}" for g in grids))
    for e, text in ERRATA.items():
        print(f"    erratum {e}: {text}")

    # ---- 4. negative controls -------------------------------------------------------------
    print()
    print("negative controls (deliberate bugs; each must be caught):")
    empty_cfg = Config(3, 5, 4, 2, 2, 1, 1)
    undetected = 0
    for name, text in FAULTS.items():
        cfg = empty_cfg if name == "skip_empty" else DEFAULT
        r = run_config(cfg, CORRECTED, L, fault=name)
        undetected += r.ok
        print(f"    {name:<13} {'caught' if not r.ok else 'NOT CAUGHT'}: {r.status:<15} "
              f"[{text}; {cfg}]")
        if not r.ok:
            print(f"    {'':<13} {r.detail}")

    print()
    code = 1 if corrected_fail else (2 if undetected else 0)
    print(f"summary: corrected schedule {'passes everywhere' if not corrected_fail else f'FAILS in {corrected_fail} runs'}; "
          f"printed-loop claim {'holds' if claim else 'does not hold'}; "
          f"{len(FAULTS) - undetected}/{len(FAULTS)} controls caught; {time.time() - t0:.1f} s; exit {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
