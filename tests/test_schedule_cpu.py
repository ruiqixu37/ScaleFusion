"""CPU simulation of the ScaleFusion schedule with P ranks as threads. The guarantee under test: every block is
launched once per layer, and the output equals the unsliced model.

The REAL scalefusion.schedule.run_blocks and scalefusion.comm.BlockComm run for P simulated ranks, one Python
thread per rank. BlockComm's `a2a` hook is a FakeWorld with all_to_all semantics across the threads: for its
k-th collective every rank deposits its send list and the ranks rendezvous; each rank then checks that all ranks
are in the same transfer (the (kind, blocks) entry BlockComm logged just before calling the hook) and that the
piece every peer addressed to it has exactly the shape and dtype of its own contiguous receive buffer, and
copies it in. It fails fast instead of hanging: a rank that raises aborts the world, a rank that returns while
others wait in a collective it never joins fails them, and every wait has a timeout.

Modes of the fake:
  sync      async_op=False; data delivered at launch; returns None, like dist.all_to_all
  async     async_op=True;  data delivered at launch; work.wait() is a no-op
  deferred  async_op=True;  receive buffers stay NaN until work.wait() delivers the data, so a receive piece
            read before its wait() poisons the output

Toy layers (float64) are order-sensitive and position-aware like the real ones: spatial mixes along S within
each frame with a fixed random S x S matrix and adds a per-frame bias (cf. slicing x_mask), temporal takes a
cumulative sum along T for each token and adds a per-token bias; both add a per-layer constant and end in tanh.
The unsliced reference applies the same layers to the full [B, T, S, C] tensor.

Per case: output equals the reference; every block is carried by exactly one T2S feeding each spatial layer and
one S2T feeding each temporal layer (the prime counts for layer 0); all ranks logged the identical sequence;
counters, bytes and work handles are consistent; and the launch order is the corrected Algorithm 1.

Run (torch import is slow on the login node; single process):
  cd /home/flamaj/ScaleFusion && source scripts/env.sh && \\
    nice -n 19 timeout 1500 python -m pytest -q -x tests/test_schedule_cpu.py
"""
import importlib
import math
import os
import random
import sys
import threading
import time
import traceback
import zlib
from collections import Counter
from dataclasses import dataclass

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scalefusion.comm import BlockComm, wait_cat  # noqa: E402
from scalefusion.partition import PartitionTable  # noqa: E402
from scalefusion.schedule import run_blocks  # noqa: E402

torch.set_num_threads(1)     # P rank threads on a shared login node: no intra-op thread pools

DTYPE = torch.float64
B, C, L = 2, 3, 2            # batch (CFG pair), channels, layer pairs
ATOL = 1e-9                  # float64; sliced and unsliced GEMMs may round differently in the last bits
MODES = ("async", "deferred", "sync")
WAIT_TIMEOUT = float(os.environ.get("SF_FAKE_WAIT_TIMEOUT", "180"))   # one rank, one rendezvous
RUN_TIMEOUT = float(os.environ.get("SF_FAKE_RUN_TIMEOUT", "600"))     # one simulated run


# ---- fake all_to_all ---------------------------------------------------------------------------------------
class FakeWork:
    """Stands in for a torch.distributed Work. In deferred mode wait() is what delivers the data."""

    def __init__(self, deliver=None):
        self._deliver = deliver
        self.waits = 0

    def wait(self):
        self.waits += 1
        if self._deliver is not None:
            deliver, self._deliver = self._deliver, None
            deliver()
        return True


class FakeWorld:
    """all_to_all across P rank threads, as BlockComm's `a2a(recv_list, send_list, async_op)` hook."""

    def __init__(self, P, logs=None, mode="async", timeout=WAIT_TIMEOUT):
        assert mode in MODES, mode
        self.P, self.logs, self.mode, self.timeout = P, logs, mode, timeout
        self.cv = threading.Condition()
        self.slots = {}                     # collective number -> deposits
        self.calls = [0] * P                # collectives joined per rank
        self.finished = [None] * P          # per rank: number of collectives when it returned
        self.error = None
        self.works = [[] for _ in range(P)]

    def hook(self, me):
        def a2a(recv, send, async_op):
            return self._a2a(me, recv, send, async_op)
        return a2a

    def abort(self, msg):
        with self.cv:
            if self.error is None:
                self.error = msg
            self.cv.notify_all()

    def finish(self, me):
        with self.cv:
            self.finished[me] = self.calls[me]
            self.cv.notify_all()

    def _rendezvous(self, me, send, tag):
        P = self.P
        with self.cv:
            if self.error is not None:
                raise RuntimeError(f"rank {me}: world already aborted: {self.error}")
            seq = self.calls[me]
            self.calls[me] += 1
            slot = self.slots.setdefault(seq, {"send": [None] * P, "tag": [None] * P, "arrived": 0, "left": 0})
            slot["send"][me] = list(send)
            slot["tag"][me] = tag
            slot["arrived"] += 1
            self.cv.notify_all()

            def gone():
                return [r for r in range(P) if self.finished[r] is not None and self.finished[r] <= seq]

            ok = self.cv.wait_for(lambda: slot["arrived"] == P or self.error is not None or bool(gone()),
                                  self.timeout)
            if self.error is not None:
                raise RuntimeError(f"rank {me}: world aborted while in collective #{seq} {tag}: {self.error}")
            if slot["arrived"] < P:
                if ok:
                    msg = (f"rank {me} waits in collective #{seq} {tag}, but rank(s) {gone()} returned after "
                           f"{[self.finished[r] for r in gone()]} collectives: ranks issued different numbers "
                           f"of collectives")
                else:
                    missing = [r for r in range(P) if slot["send"][r] is None]
                    msg = (f"rank {me} waited {self.timeout:.0f}s in collective #{seq} {tag} for rank(s) "
                           f"{missing}: hang")
                self.error = msg
                self.cv.notify_all()
                raise RuntimeError(msg)
            slot["left"] += 1
            if slot["left"] == P:
                del self.slots[seq]
            return seq, slot["send"], slot["tag"]

    def _a2a(self, me, recv, send, async_op):
        P = self.P
        tag = self.logs[me][-1] if self.logs is not None and self.logs[me] else None
        seq, sends, tags = self._rendezvous(me, send, tag)
        if len(set(tags)) != 1:
            raise AssertionError(f"collective #{seq}: ranks launched different transfers: "
                                 + ", ".join(f"rank {r} {t}" for r, t in enumerate(tags)))
        if len(send) != P or len(recv) != P:
            raise AssertionError(f"rank {me} collective #{seq} {tag}: {len(send)} send and {len(recv)} receive "
                                 f"buffers for {P} ranks")
        for p in range(P):
            src, dst = sends[p][me], recv[p]
            if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype:
                raise AssertionError(f"collective #{seq} {tag}: rank {p} sends rank {me} {tuple(src.shape)} "
                                     f"{src.dtype}, rank {me} receives into {tuple(dst.shape)} {dst.dtype}")
            if not (src.is_contiguous() and dst.is_contiguous()):
                raise AssertionError(f"collective #{seq} {tag}: non-contiguous buffer between ranks {p} and {me} "
                                     f"(rule 3 in scalefusion/comm.py)")

        def deliver():
            for p in range(P):
                recv[p].copy_(sends[p][me])

        if not async_op:
            deliver()
            return None
        if self.mode == "deferred":
            for t in recv:
                t.fill_(float("nan"))
            work = FakeWork(deliver)
        else:
            deliver()
            work = FakeWork()
        self.works[me].append(work)
        return work


def run_threads(P, world, target, timeout=RUN_TIMEOUT):
    """Run target(me) for every rank on its own thread and return the results.

    Raises AssertionError naming the first rank that failed (the root cause: the others usually only saw the
    world abort), or the ranks still running at the deadline."""
    results = [None] * P
    errors = []
    lock = threading.Lock()

    def body(me):
        try:
            results[me] = target(me)
        except BaseException as e:  # noqa: BLE001 - reported to the main thread
            with lock:
                errors.append((me, "".join(traceback.format_exception(type(e), e, e.__traceback__))))
            if world is not None:
                world.abort(f"rank {me} raised {type(e).__name__}: {e}")
        else:
            if world is not None:
                world.finish(me)

    threads = [threading.Thread(target=body, args=(me,), name=f"sim-rank{me}", daemon=True) for me in range(P)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + timeout
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    alive = [me for me, t in enumerate(threads) if t.is_alive()]
    if alive:
        if world is not None:
            world.abort(f"run exceeded {timeout:.0f}s")
        for t in threads:
            t.join(5.0)
        raise AssertionError(f"ranks {alive} still running after {timeout:.0f}s: hang")
    if errors:
        me, tb = errors[0]
        later = sorted({r for r, _ in errors[1:]})
        raise AssertionError(f"rank {me} failed first (then ranks {later}):\n{tb}")
    return results


# ---- toy model ---------------------------------------------------------------------------------------------
class Toy:
    """L order-sensitive (spatial, temporal) layer pairs; spatial treats T as batch, temporal treats S as batch."""

    def __init__(self, T, S, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.T, self.S = T, S
        self.W = [torch.randn(S, S, generator=g, dtype=DTYPE) / math.sqrt(S) for _ in range(L)]
        self.fbias = [0.5 * torch.randn(T, C, generator=g, dtype=DTYPE) for _ in range(L)]
        self.tbias = [0.5 * torch.randn(S, C, generator=g, dtype=DTYPE) for _ in range(L)]

    def spatial(self, k, h, frames):
        """h [B, F, S, C] holds the global frames `frames`; mixes along S within each frame."""
        z = torch.matmul(h.transpose(2, 3), self.W[k]).transpose(2, 3)
        return torch.tanh(z + 0.1 * (k + 1) + self.fbias[k][frames][None, :, None, :])

    def temporal(self, k, h, tokens):
        """h [B, T, Q, C] holds the global tokens `tokens`; mixes along T for each token."""
        z = torch.cumsum(h, dim=1) / math.sqrt(self.T)
        return torch.tanh(z - 0.1 * (k + 1) + self.tbias[k][tokens][None, None, :, :])

    def reference(self, x):
        for k in range(L):
            x = self.spatial(k, x, slice(0, self.T))
            x = self.temporal(k, x, slice(0, self.S))
        return x


def _rand(T, S, seed=0):
    return torch.randn(B, T, S, C, generator=torch.Generator().manual_seed(seed), dtype=DTYPE)


def _scatter(full, tab, me):
    """x layout of rank `me`: x[j] = full[:, :, owned_tokens(j, me)]."""
    return [full[:, :, tab.owned_tokens(j, me)].clone() for j in range(tab.NS)]


def _first_diff(a, b):
    for k, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


# ---- one simulated run -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Case:
    P: int
    T: int
    S: int
    NT: int
    NS: int
    LT: int
    LS: int
    merge: bool
    mode: str

    @property
    def id(self):
        return (f"P{self.P}-T{self.T}-S{self.S}-NT{self.NT}-NS{self.NS}-LT{self.LT}-LS{self.LS}-"
                f"{'merge' if self.merge else 'block'}-{self.mode}")


@dataclass
class Sim:
    tab: PartitionTable
    out: torch.Tensor        # [B, T, S, C], shards reassembled in (slice, rank) order
    shards: list             # shards[p][j]: rank p's output for spatial slice j
    ref: torch.Tensor        # unsliced reference
    logs: list               # per rank: BlockComm entries, compute events and layer markers, in order
    stats: list              # per rank: (n_launch, n_skipped, bytes_sent)
    calls: list              # per rank: a2a calls
    works: list              # per rank: FakeWork handles
    inputs_intact: bool


_SIMS = {}


def simulate(case):
    if case in _SIMS:
        return _SIMS[case]
    P, T, S, NT, NS = case.P, case.T, case.S, case.NT, case.NS
    tab = PartitionTable(T, S, P, NT, NS)
    tab.validate()
    seed = zlib.crc32(f"{T},{S}".encode())
    toy = Toy(T, S, seed=seed)
    full = _rand(T, S, seed=seed + 1)
    ref = toy.reference(full)
    logs = [[] for _ in range(P)]
    world = FakeWorld(P, logs, mode=case.mode) if P > 1 else None
    pairs = [(("spatial", k), ("temporal", k)) for k in range(L)]
    inputs = [_scatter(full, tab, me) for me in range(P)]
    pristine = [[t.clone() for t in xs] for xs in inputs]
    # run_blocks consumes its input list in place (entries are dropped to free memory and
    # refilled with outputs), so keep our own references to the input tensors
    held = [list(xs) for xs in inputs]

    def rank(me):
        log = logs[me]
        comm = BlockComm(tab, me, async_op=case.mode != "sync", a2a=world.hook(me) if world else None, log=log)

        def spatial_fn(k, blk, i, tmp):
            log.append(("spatial", k, i))
            assert blk == ("spatial", k), f"spatial layer {k} was handed block {blk}"
            want = (B, tab.m[i][me], S, C)
            assert tuple(tmp.shape) == want, \
                f"rank {me} spatial layer {k} slice {i}: input {tuple(tmp.shape)}, table says {want}"
            assert bool(torch.isfinite(tmp).all()), \
                f"rank {me} spatial layer {k} slice {i}: NaN input (a receive piece read before its wait()?)"
            return toy.spatial(k, tmp, tab.owned_frames(i, me))

        def temporal_fn(k, blk, j, tmp):
            log.append(("temporal", k, j))
            assert blk == ("temporal", k), f"temporal layer {k} was handed block {blk}"
            want = (B, T, tab.c[j][me], C)
            assert tuple(tmp.shape) == want, \
                f"rank {me} temporal layer {k} slice {j}: input {tuple(tmp.shape)}, table says {want}"
            assert bool(torch.isfinite(tmp).all()), \
                f"rank {me} temporal layer {k} slice {j}: NaN input (a receive piece read before its wait()?)"
            return toy.temporal(k, tmp, tab.owned_tokens(j, me))

        def on_layer(k, kind, phase):
            log.append(("layer", k, kind, phase))

        out = run_blocks(inputs[me], pairs, comm, NT, NS, case.LT, case.LS, spatial_fn, temporal_fn,
                         merge=case.merge, on_layer=on_layer)
        return list(out), (comm.n_launch, comm.n_skipped, comm.bytes_sent)

    results = run_threads(P, world, rank)
    shards = [r[0] for r in results]
    for p in range(P):
        assert len(shards[p]) == NS, f"rank {p} returned {len(shards[p])} spatial slices, expected {NS}"
        for j in range(NS):
            want = (B, T, tab.c[j][p], C)
            assert tuple(shards[p][j].shape) == want, \
                f"rank {p} output slice {j} has shape {tuple(shards[p][j].shape)}, expected {want}"
    out = torch.cat([shards[p][j] for j in range(NS) for p in range(P)], dim=2)
    intact = all(torch.equal(a, b) for xs, ys in zip(held, pristine) for a, b in zip(xs, ys))
    sim = Sim(tab, out, shards, ref, logs, [r[1] for r in results],
              list(world.calls) if world else [0], [list(w) for w in world.works] if world else [[]], intact)
    _SIMS[case] = sim
    return sim


# ---- checks ------------------------------------------------------------------------------------------------
def check_output(case, sim):
    err = (sim.out - sim.ref).abs().max().item()
    if err <= ATOL:
        return
    bad = []
    for p in range(case.P):
        for j in range(case.NS):
            got, want = sim.shards[p][j], sim.ref[:, :, sim.tab.owned_tokens(j, p)]
            if got.numel():
                e = (got - want).abs().max().item()
                if not e <= ATOL:
                    bad.append(f"rank {p} slice {j}: {e:.2e}")
    pytest.fail(f"output differs from the unsliced reference: max |diff| {err:.3e}; {'; '.join(bad[:8])}")


def check_logs(case, sim):
    tab, P, NT, NS = sim.tab, case.P, case.NT, case.NS
    logs = sim.logs

    def comm_of(log):
        return [e for e in log if e[0] in ("T2S", "S2T")]

    # every rank issued the identical launch sequence (and the identical event sequence)
    c0 = comm_of(logs[0])
    for p in range(1, P):
        cp = comm_of(logs[p])
        k = _first_diff(c0, cp)
        assert k is None, (f"rank 0 and rank {p} launched different collective sequences, first difference at "
                           f"#{k}: {c0[k:k + 2]} vs {cp[k:k + 2]}")
        k = _first_diff(logs[0], logs[p])
        assert k is None, f"rank 0 and rank {p} event logs differ at #{k}: {logs[0][k:k + 2]} vs {logs[p][k:k + 2]}"

    # each block exactly once per layer: a T2S feeding spatial layer k is launched after spatial layer k-1 ends
    # (its data comes from temporal layer k-1) and before spatial layer k ends; likewise S2T for temporal layers
    every = Counter((i, j) for i in range(NT) for j in range(NS))
    win = {"T2S": [Counter() for _ in range(L + 1)], "S2T": [Counter() for _ in range(L + 1)]}
    ends = {"T2S": 0, "S2T": 0}
    for e in logs[0]:
        if e[0] == "layer" and e[3] == "end":
            ends["T2S" if e[2] == "spatial" else "S2T"] += 1
        elif e[0] in win:
            win[e[0]][ends[e[0]]].update(e[1])
    assert ends == {"T2S": L, "S2T": L}, f"on_layer reported {ends} layer ends for {L} layer pairs"
    for kind, feeds in (("T2S", "spatial"), ("S2T", "temporal")):
        for k in range(L):
            got = win[kind][k]
            missing, extra = sorted(every - got), sorted((got - every).elements())
            assert not missing and not extra, (f"{feeds} layer {k}: blocks never carried by a {kind}: {missing}; "
                                               f"carried more than once: {extra}")
        assert not win[kind][L], f"{kind} launched after the last {feeds} layer: {sorted(win[kind][L])}"

    # every layer runs every slice once, spatial k before temporal k before spatial k+1
    compute = [(e[0], e[1], e[2]) for e in logs[0] if e[0] in ("spatial", "temporal")]
    want = [(kind, k, x) for k in range(L) for kind, N in (("spatial", NT), ("temporal", NS)) for x in range(N)]
    assert Counter(compute) == Counter(want), f"layer calls {Counter(compute) - Counter(want)} extra, " \
                                              f"{Counter(want) - Counter(compute)} missing"
    assert [c[:2] for c in compute] == [w[:2] for w in want], "spatial and temporal layers ran out of order"

    # counters, bytes and work handles
    esz = torch.empty(0, dtype=DTYPE).element_size()
    for p in range(P):
        n_launch, n_skipped, bytes_sent = sim.stats[p]
        entries = comm_of(logs[p])
        assert n_launch + n_skipped == len(entries), \
            f"rank {p}: {n_launch} launched + {n_skipped} skipped, but {len(entries)} transfers logged"
        empty = sum(all(tab.block_empty(i, j) for i, j in blocks) for _, blocks in entries)
        assert n_skipped == empty, f"rank {p}: {n_skipped} skipped collectives, {empty} carry only empty blocks"
        t2s = sum(tab.m[i][q] * tab.c[j][p] for i in range(NT) for j in range(NS) for q in range(P) if q != p)
        s2t = sum(tab.m[i][p] * tab.c[j][q] for i in range(NT) for j in range(NS) for q in range(P) if q != p)
        want_bytes = L * (t2s + s2t) * B * C * esz      # the whole hidden state twice per layer pair
        assert bytes_sent == want_bytes, f"rank {p}: bytes_sent {bytes_sent}, expected {want_bytes}"
        if P > 1:
            assert sim.calls[p] == n_launch, f"rank {p}: {sim.calls[p]} a2a calls for {n_launch} launches"
            works = sim.works[p]
            if case.mode == "sync":
                assert not works, f"rank {p}: async work handles in sync mode"
            else:
                assert len(works) == n_launch, f"rank {p}: {len(works)} work handles for {n_launch} launches"
                unwaited = sum(w.waits == 0 for w in works)
                assert not unwaited, f"rank {p}: {unwaited} transfers were never waited on"
    assert sim.inputs_intact, "run_blocks modified its input tensors in place"


def expected_events(NT, NS, LT, LS, nlayers, merge):
    """Launch and compute order of the corrected Algorithm 1, with merge as schedule.py defines it (the
    unlifted blocks of a slice in one transfer, lifted blocks one per block)."""
    ev = []
    for j in range(NS):                      # prime layer 0 as if a temporal layer came before it
        for i in range(LT):
            ev.append(("T2S", ((i, j),)))
    for k in range(nlayers):
        for i in range(LT, NT):              # FIX 1: every j
            if merge:
                ev.append(("T2S", tuple((i, j) for j in range(NS))))
            else:
                ev.extend(("T2S", ((i, j),)) for j in range(NS))
        for i in range(NT):
            ev.append(("spatial", k, i))
            ev.extend(("S2T", ((i, j),)) for j in range(LS))       # lifted: feeds the next temporal layer
        for j in range(LS, NS):              # FIX 2: every i (FIX 3, reading y, is checked by the output)
            if merge:
                ev.append(("S2T", tuple((i, j) for i in range(NT))))
            else:
                ev.extend(("S2T", ((i, j),)) for i in range(NT))
        for j in range(NS):
            ev.append(("temporal", k, j))
            if k < nlayers - 1:
                ev.extend(("T2S", ((i, j),)) for i in range(LT))   # lifted: feeds the next spatial layer
    return ev


# ---- cases -------------------------------------------------------------------------------------------------
def build_cases():
    cases = []

    def add(P, T, S, NT, NS, LT, LS, merge):
        c = Case(P, T, S, NT, NS, LT, LS, merge, MODES[(len(cases) + P) % len(MODES)])
        if c not in cases:
            cases.append(c)

    # 1. every (LT, LS) in [0..NT] x [0..NS], per block and merged, for P = 1..4; jagged, with empty pieces
    for P, (T, S, NT, NS) in {1: (5, 7, 3, 2), 2: (7, 9, 2, 3), 3: (8, 10, 3, 2), 4: (11, 13, 2, 3)}.items():
        for LT in range(NT + 1):
            for LS in range(NS + 1):
                for merge in (False, True):
                    add(P, T, S, NT, NS, LT, LS, merge)
    # 2. the paper's slicing NT = NS = 4 on 4 ranks: the full grid per block; corners and the default merged
    for LT in range(5):
        for LS in range(5):
            add(4, 13, 30, 4, 4, LT, LS, False)
    for LT, LS in ((0, 0), (1, 3), (4, 4), (0, 4), (4, 0), (2, 1)):
        add(4, 13, 30, 4, 4, LT, LS, True)
    # 3. NT = NS = 1 (with LT = LS = 0: DSP as the paper draws it)
    for P in (1, 2, 3, 4):
        for LT, LS in ((0, 0), (1, 1), (1, 0), (0, 1)):
            add(P, 5 + P, 6 + 2 * P, 1, 1, LT, LS, (LT + LS) % 2 == 1)
    # 4. tiny tables: empty slices (T < NT, S < NS) whose collectives are skipped everywhere, ranks that own
    #    no frames or no tokens at all (T < P, S < P), S < NS * P
    for P, T, S, NT, NS in ((4, 3, 5, 4, 3), (3, 1, 2, 2, 3), (2, 2, 1, 3, 2), (4, 2, 3, 2, 2), (3, 2, 7, 5, 4),
                            (4, 1, 1, 1, 1), (2, 1, 1, 2, 2)):
        for LT, LS, merge in ((0, 0, False), (1, NS, True), (NT, 1, False), (NT, NS, True)):
            add(P, T, S, NT, NS, LT, LS, merge)
    # 5. more slices than the default
    for LT, LS, merge in ((0, 0, True), (1, 3, False), (2, 5, True), (6, 6, False)):
        add(3, 17, 23, 6, 6, LT, LS, merge)
    return cases


CASES = build_cases()
IDS = [c.id for c in CASES]


# ---- the harness itself --------------------------------------------------------------------------------------
def test_toy_layers_are_order_and_position_sensitive():
    """A misplaced token, frame or slice cannot pass: the toy layers notice all of them."""
    T, S = 6, 7
    toy = Toy(T, S, seed=3)
    h = _rand(T, S, seed=4)
    allf, allt = slice(0, T), slice(0, S)

    def far(a, b):
        return (a - b).abs().max().item() > 1e-3

    def near(a, b):
        return (a - b).abs().max().item() <= ATOL

    tp = list(range(S))
    tp[0], tp[1] = tp[1], tp[0]
    fp = list(range(T))
    fp[0], fp[1] = fp[1], fp[0]
    out = toy.spatial(0, h, allf)
    assert far(toy.spatial(0, h[:, :, tp], allf), out[:, :, tp])       # mixes along S: token order matters
    assert far(toy.spatial(0, h[:, fp], allf), out[:, fp])             # knows which frame it holds
    assert near(toy.spatial(0, h[:, 2:4], slice(2, 4)), out[:, 2:4])   # T is a batch dimension
    out = toy.temporal(0, h, allt)
    assert far(toy.temporal(0, h[:, fp], allt), out[:, fp])            # mixes along T: frame order matters
    assert far(toy.temporal(0, h[:, :, tp], allt), out[:, :, tp])      # knows which token it holds
    assert near(toy.temporal(0, h[:, :, 3:5], slice(3, 5)), out[:, :, 3:5])   # S is a batch dimension
    assert far(toy.spatial(1, h, allf), toy.spatial(0, h, allf))       # layers differ
    ref = toy.reference(h)
    assert (ref.abs() > 0.999).double().mean().item() < 0.05, "toy layers saturate (tanh hides misplacements)"


def test_fake_world_rejects_mismatched_transfers():
    """Ranks in the 'same' collective with different, equally sized blocks: shapes alone would match."""
    tab = PartitionTable(4, 4, 2, 2, 2)          # every block piece is [B, 1, 1, C]
    logs = [[], []]
    world = FakeWorld(2, logs)
    full = _rand(4, 4)

    def rank(me):
        comm = BlockComm(tab, me, a2a=world.hook(me), log=logs[me])
        comm.launch_T2S(_scatter(full, tab, me), [(0, me)])    # rank 0 sends block (0, 0), rank 1 (0, 1)

    t0 = time.monotonic()
    with pytest.raises(AssertionError, match="different transfers"):
        run_threads(2, world, rank, timeout=120)
    assert time.monotonic() - t0 < 60


def test_fake_world_fails_fast_when_ranks_issue_different_numbers_of_collectives():
    tab = PartitionTable(4, 4, 2, 2, 2)
    logs = [[], []]
    world = FakeWorld(2, logs)
    full = _rand(4, 4)

    def rank(me):
        comm = BlockComm(tab, me, a2a=world.hook(me), log=logs[me])
        xs = _scatter(full, tab, me)
        comm.launch_T2S(xs, [(0, 0)])
        if me == 0:
            comm.launch_T2S(xs, [(1, 0)])        # rank 1 never joins this one

    t0 = time.monotonic()
    with pytest.raises(AssertionError, match="returned after"):
        run_threads(2, world, rank, timeout=120)
    assert time.monotonic() - t0 < 60, "should fail as soon as rank 1 returns, not at the timeout"


def test_fake_world_times_out_instead_of_hanging():
    tab = PartitionTable(4, 4, 2, 2, 2)
    logs = [[], []]
    world = FakeWorld(2, logs, timeout=1.0)
    full = _rand(4, 4)

    def rank(me):
        comm = BlockComm(tab, me, a2a=world.hook(me), log=logs[me])
        xs = _scatter(full, tab, me)
        if me == 1:
            time.sleep(5.0)                      # stuck elsewhere past rank 0's wait timeout
        comm.launch_T2S(xs, [(0, 0)])

    with pytest.raises(AssertionError, match="hang"):
        run_threads(2, world, rank, timeout=120)


def test_deferred_mode_poisons_receive_buffers_until_wait():
    tab = PartitionTable(5, 6, 2, 2, 2)          # every piece non-empty
    logs = [[], []]
    world = FakeWorld(2, logs, mode="deferred")
    full = _rand(5, 6, seed=1)

    def rank(me):
        seen = []
        hook = world.hook(me)

        def spy(recv, send, async_op):
            w = hook(recv, send, async_op)
            seen.append((recv, w))
            return w

        comm = BlockComm(tab, me, async_op=True, a2a=spy, log=logs[me])
        xs = _scatter(full, tab, me)
        ES = {}
        for i in range(tab.NT):
            h = comm.launch_T2S(xs, [(i, j) for j in range(tab.NS)])
            for j in range(tab.NS):
                ES[i, j] = h
        poisoned = all(bool(torch.isnan(r).all()) for recv, _ in seen for r in recv)
        ys = [wait_cat(ES, [(i, j) for j in range(tab.NS)], dim=2) for i in range(tab.NT)]
        right = all(torch.equal(ys[i], full[:, tab.owned_frames(i, me)]) for i in range(tab.NT))
        return poisoned, right, [w.waits for _, w in seen]

    for poisoned, right, waits in run_threads(2, world, rank):
        assert poisoned, "receive buffers were readable before wait()"
        assert right, "T2S delivered wrong data"
        assert waits == [1] * tab.NT, f"each transfer waited exactly once, got {waits}"


# ---- the schedule ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_schedule_matches_unsliced_reference(case):
    sim = simulate(case)
    check_output(case, sim)
    check_logs(case, sim)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_launch_order_is_the_corrected_algorithm_1(case):
    """Spec conformance: the exact interleaving of launches and layer calls of the corrected Algorithm 1."""
    sim = simulate(case)
    got = [e for e in sim.logs[0] if e[0] != "layer"]
    want = expected_events(case.NT, case.NS, case.LT, case.LS, L, case.merge)
    k = _first_diff(got, want)
    assert k is None, f"event #{k}: run_blocks did {got[k:k + 3]}, the corrected Algorithm 1 does {want[k:k + 3]}"


def test_modes_and_merge_agree_bitwise():
    """Async on and async off give the same output (here also deferred delivery and merge)."""
    outs = {}
    for merge in (False, True):
        for mode in MODES:
            outs[merge, mode] = simulate(Case(3, 13, 30, 4, 4, 1, 3, merge, mode)).out
    first = outs[False, "sync"]
    for key, out in outs.items():
        assert torch.equal(out, first), f"{key} differs from (per block, sync)"


def test_run_blocks_rejects_inconsistent_arguments():
    tab = PartitionTable(4, 6, 1, 2, 3)
    comm = BlockComm(tab, 0, async_op=False)
    xs = _scatter(_rand(4, 6), tab, 0)

    def ident(k, blk, idx, t):
        return t

    for NT, NS, LT, LS in ((3, 3, 0, 0), (2, 3, 3, 0), (2, 3, 0, 4)):   # table NT=2 NS=3; LT > NT; LS > NS
        with pytest.raises(AssertionError):
            run_blocks(xs, [(None, None)], comm, NT, NS, LT, LS, ident, ident)


# ---- the GPU script's per-rank checks, run here against the fake ---------------------------------------------
def test_gpu_roundtrip_checks_pass_on_fake_world():
    gpu = importlib.import_module("test_a2a_roundtrip")
    n = 0
    for P in (1, 2, 3, 4):
        all_cases = gpu.make_roundtrip_cases(P)
        small = [c for c in all_cases if c.B * c.T * c.S * c.C <= 25000]
        picked = [c for c in small if c in all_cases[:gpu.N_FIXED]] + \
                 [c for c in small if c not in all_cases[:gpu.N_FIXED]][:10]
        for case in picked:
            tab = PartitionTable(case.T, case.S, P, case.NT, case.NS)
            full = gpu.case_tensor(case, torch.device("cpu"))
            logs = [[] for _ in range(P)]
            world = FakeWorld(P, logs, mode="deferred") if P > 1 else None

            def rank(me):
                rng = random.Random(case.seed)
                t2s = gpu.make_groups(tab, case.t2s, "T2S", rng)
                s2t = gpu.make_groups(tab, case.s2t, "S2T", rng)
                comm = BlockComm(tab, me, async_op=case.async_op, a2a=world.hook(me) if world else None,
                                 log=logs[me])
                return gpu.roundtrip_case(tab, me, full, comm, t2s, s2t, scribble=case.async_op)

            fails = [m for f in run_threads(P, world, rank) for m in f]
            assert not fails, f"P={P} {case.name}: {fails[:4]}"
            n += 1
    assert n >= 100, n


def test_gpu_schedule_checks_pass_on_fake_world():
    gpu = importlib.import_module("test_a2a_roundtrip")
    n = 0
    for P in (1, 2, 3, 4):
        for (T, S, NT, NS, LT, LS, merge, async_op) in gpu.SCHEDULE_CASES:
            if T * S > 1000:
                continue
            tab = PartitionTable(T, S, P, NT, NS)
            toy, full = gpu.schedule_inputs(T, S)
            ref = toy.reference(full)
            logs = [[] for _ in range(P)]
            world = FakeWorld(P, logs, mode="deferred") if P > 1 else None

            def rank(me):
                comm = BlockComm(tab, me, async_op=async_op, a2a=world.hook(me) if world else None, log=logs[me])
                return gpu.schedule_case(tab, me, full, comm, toy, LT, LS, merge, ref)

            fails = [m for _, f in run_threads(P, world, rank) for m in f]
            assert not fails, f"P={P} {(T, S, NT, NS, LT, LS, merge, async_op)}: {fails[:4]}"
            n += 1
    assert n >= 30, n
