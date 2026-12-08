"""Property tests for scalefusion.partition, which must guarantee that sizes sum to T and S, that per-rank totals
are within one, and that the table is identical on every rank.

Pure python: imports scalefusion.partition only (no torch), so it runs anywhere in a few seconds:

  cd /home/flamaj/ScaleFusion && source scripts/env.sh && nice -n 19 python -m pytest -q tests/test_partition.py

Checked for every table, over edge cases (T < NT, T < P, S < NS*P, P = 1, NT = NS = 1, the paper's
workloads up to T=480, S=32400, P=64), an exhaustive sweep of small tables and a seeded random loop:
  * n / s are even contiguous splits that sum to T / S; m[i] / c[j] are even splits of each slice over the
    P ranks that sum to the slice size;
  * per-rank totals (frames and tokens) differ by at most one;
  * frames()/tokens() tile [0, T) / [0, S) in slice order, and owned_frames()/owned_tokens() tile them in
    (slice, rank) order -- the order that restores true token order when blocks are concatenated;
  * rows()/cols() are owned_frames()/owned_tokens() relative to the slice start, and tile each slice;
  * rank_* / effective_* / block_empty / summary agree with the raw sizes; validate() passes;
  * signature() is deterministic (same table, fresh object, separate process with another hash seed)
    and tells different tables apart.
"""
import json
import os
import random
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scalefusion.partition import PartitionTable, even_split, rotated_shards  # noqa: E402

ELEMENT_LIMIT = 40000      # also check the tiling element by element up to this many frames / tokens

# (T, S, P, NT, NS)
EDGE = [
    (1, 1, 1, 1, 1),
    (1, 1, 4, 1, 1),            # T < P and S < P: three ranks own nothing at all
    (1, 1, 1, 4, 4),            # T < NT, S < NS: empty slices
    (3, 5, 4, 4, 3),            # T < NT, T < P, S < NS * P
    (2, 1, 3, 5, 4),
    (5, 9, 8, 3, 3),
    (7, 13, 4, 6, 4),
    (15, 405, 4, 4, 4),
    (10, 144, 3, 5, 5),
    (4, 4, 4, 4, 4),            # one frame per slice, so each slice lives on a single rank
    (60, 8160, 1, 4, 4),        # P = 1
    (60, 8160, 8, 1, 1),        # NT = NS = 1
    (60, 8160, 32, 4, 4),       # 8 s 1080p on 32 GPUs: every rank owns 1-2 frames
    (60, 8160, 32, 20, 20),
    (120, 14400, 16, 16, 4),
    (240, 8160, 31, 7, 13),     # P divides neither T nor S
    (480, 8160, 32, 4, 4),
    (480, 32400, 32, 4, 4),
    (480, 32400, 32, 20, 20),
    (480, 32400, 32, 480, 1),   # one frame per temporal slice
    (480, 32400, 64, 3, 50),
    (100, 3, 7, 2, 3),
]

# (T, S) of the paper's eight workloads
WORKLOADS = [(60, 8160), (120, 8160), (240, 8160), (480, 8160), (60, 14400), (120, 14400), (60, 32400), (120, 32400)]


def random_configs(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        P = rng.choice([1, 2, 3, 4, 5, 7, 8, 16, 32]) if rng.random() < 0.8 else rng.randint(1, 64)
        NT, NS = rng.randint(1, 12), rng.randint(1, 12)
        r = rng.random()
        if r < 0.3:      # tiny: many empty pieces and empty slices
            T, S = rng.randint(1, NT * P + 1), rng.randint(1, NS * P + 1)
        elif r < 0.55:   # a few frames / tokens per (slice, rank)
            T, S = rng.randint(1, 3 * NT * P), rng.randint(1, 3 * NS * P)
        else:            # workload-sized
            T, S = rng.randint(1, 480), rng.randint(1, 32400)
        out.append((T, S, P, NT, NS))
    return out


# ---------------------------------------------------------------------------------------------------------
def _check_side(ctx, total, N, P, sizes, shards, whole, rel, owned, rank_total, eff):
    """One side of the table: frames (T, NT, n, m) or tokens (S, NS, s, c)."""
    assert isinstance(sizes, list) and len(sizes) == N, f"{ctx}: {N} slice sizes expected, got {sizes!r}"
    assert all(isinstance(v, int) and v >= 0 for v in sizes), f"{ctx}: sizes {sizes}"
    assert sum(sizes) == total, f"{ctx}: slice sizes {sizes} sum to {sum(sizes)}, not {total}"
    assert max(sizes) - min(sizes) <= 1, f"{ctx}: uneven slice sizes {sizes}"
    assert len(shards) == N and all(len(row) == P for row in shards), f"{ctx}: shard table is not {N} x {P}"
    pos = 0
    for i in range(N):
        sl, row = whole(i), shards[i]
        assert (sl.start, sl.stop, sl.step) == (pos, pos + sizes[i], None), f"{ctx}: slice {i} is {sl}"
        assert all(isinstance(v, int) and v >= 0 for v in row), f"{ctx}: slice {i} shards {row}"
        assert sum(row) == sizes[i], f"{ctx}: slice {i} shards {row} sum to {sum(row)}, not {sizes[i]}"
        base, rem = divmod(sizes[i], P)
        assert all(v in (base, base + 1) for v in row) and sum(v > base for v in row) == rem, \
            f"{ctx}: slice {i} of {sizes[i]} is not split evenly over {P} ranks: {row}"
        rpos = 0
        for q in range(P):
            r, o = rel(i, q), owned(i, q)
            assert (r.start, r.stop, r.step) == (rpos, rpos + row[q], None), \
                f"{ctx}: relative range of slice {i} on rank {q} is {r}, expected [{rpos}, {rpos + row[q]})"
            assert (o.start, o.stop, o.step) == (sl.start + r.start, sl.start + r.stop, None), \
                f"{ctx}: owned range of slice {i} on rank {q} is {o}, but slice start {sl.start} + {r}"
            assert o.start == pos, f"{ctx}: (slice, rank) order has a gap or overlap at slice {i} rank {q}"
            pos, rpos = o.stop, r.stop
        assert rpos == sizes[i], f"{ctx}: rank pieces of slice {i} cover {rpos} of {sizes[i]}"
    assert pos == total, f"{ctx}: (slice, rank) order covers [0, {pos}), not [0, {total})"
    totals = [rank_total(q) for q in range(P)]
    assert totals == [sum(shards[i][q] for i in range(N)) for q in range(P)], f"{ctx}: rank totals {totals}"
    assert max(totals) - min(totals) <= 1, f"{ctx}: per-rank totals differ by more than one: {totals}"
    assert set(totals) <= {total // P, -(-total // P)}, f"{ctx}: per-rank totals {totals}"
    assert [eff(q) for q in range(P)] == [sum(shards[i][q] > 0 for i in range(N)) for q in range(P)], \
        f"{ctx}: effective slice counts"
    if total <= ELEMENT_LIMIT:
        seq = []
        for i in range(N):
            for q in range(P):
                o = owned(i, q)
                seq.extend(range(o.start, o.stop))
        assert seq == list(range(total)), f"{ctx}: concatenating pieces in (slice, rank) order is not 0..{total - 1}"
    return totals


def check_table(tab):
    T, S, P, NT, NS = tab.T, tab.S, tab.P, tab.NT, tab.NS
    ctx = f"PartitionTable(T={T}, S={S}, P={P}, NT={NT}, NS={NS})"
    tf = _check_side(ctx + " frames", T, NT, P, tab.n, tab.m, tab.frames, tab.rows, tab.owned_frames,
                     tab.rank_frames, tab.effective_temporal_slices)
    tt = _check_side(ctx + " tokens", S, NS, P, tab.s, tab.c, tab.tokens, tab.cols, tab.owned_tokens,
                     tab.rank_tokens, tab.effective_spatial_slices)
    tab.validate()
    for i in range(NT):
        for j in range(NS):
            assert tab.block_empty(i, j) == (tab.n[i] == 0 or tab.s[j] == 0), f"{ctx}: block_empty({i}, {j})"
    sm = tab.summary()
    assert (sm["T"], sm["S"], sm["P"], sm["NT"], sm["NS"]) == (T, S, P, NT, NS), ctx
    assert sm["frames_per_rank"] == tf and sm["tokens_per_rank"] == tt, ctx
    assert sm["effective_temporal_slices"] == sorted({tab.effective_temporal_slices(q) for q in range(P)}), ctx
    assert sm["effective_spatial_slices"] == sorted({tab.effective_spatial_slices(p) for p in range(P)}), ctx
    assert sm["empty_frame_pieces"] == sum(v == 0 for row in tab.m for v in row), ctx
    assert sm["empty_token_pieces"] == sum(v == 0 for row in tab.c for v in row), ctx
    twin = PartitionTable(T, S, P, NT, NS)
    assert twin == tab, f"{ctx}: two tables built from the same arguments differ"
    sig = tab.signature()
    assert sig == twin.signature() == tab.signature(), f"{ctx}: signature() is not deterministic"
    assert isinstance(sig, str) and len(sig) == 40 and int(sig, 16) >= 0, f"{ctx}: signature {sig!r}"


# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cfg", EDGE, ids=["T%d-S%d-P%d-NT%d-NS%d" % c for c in EDGE])
def test_edge_cases(cfg):
    check_table(PartitionTable(*cfg))


def test_paper_workloads():
    for T, S in WORKLOADS:
        for P in (1, 4, 8, 16, 32):
            for NT, NS in ((1, 1), (4, 4), (6, 6), (8, 8), (12, 12), (20, 20)):
                check_table(PartitionTable(T, S, P, NT, NS))


def test_exhaustive_small():
    """Every (total, P, N) with total <= 24, P <= 9, N <= 9 on both sides (sides are independent)."""
    for P in range(1, 10):
        for N in range(1, 10):
            for total in range(1, 25):
                check_table(PartitionTable(total, total, P, N, N))
    for P in (1, 2, 3, 5, 8):   # and independent sides
        for NT, NS in ((1, 7), (7, 1), (2, 5), (6, 3)):
            for T, S in ((1, 30), (30, 1), (11, 17), (4, 40)):
                check_table(PartitionTable(T, S, P, NT, NS))


def test_random_tables():
    for cfg in random_configs(800, seed=20251117):
        check_table(PartitionTable(*cfg))


# ---------------------------------------------------------------------------------------------------------
def test_golden_rotation():
    """Remainders go to consecutive ranks, starting where the previous slice's remainder stopped."""
    tab = PartitionTable(10, 7, 3, 2, 2)
    assert tab.n == [5, 5] and tab.s == [4, 3]
    assert tab.m == [[2, 2, 1], [2, 1, 2]]
    assert tab.c == [[2, 1, 1], [1, 1, 1]]
    assert (tab.rows(1, 2), tab.owned_frames(1, 2)) == (slice(3, 5), slice(8, 10))
    assert (tab.cols(0, 1), tab.owned_tokens(1, 2)) == (slice(2, 3), slice(6, 7))
    tab = PartitionTable(7, 1, 4, 3, 1)
    assert tab.n == [3, 2, 2]
    assert tab.m == [[1, 1, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0]]
    assert [tab.rank_frames(q) for q in range(4)] == [2, 2, 2, 1]
    assert tab.c == [[1, 0, 0, 0]]


def test_8s_1080p_on_32_gpus_cannot_fill_four_slices():
    """For 8 s video on 32 GPUs a rank holds under 2 frames, so NT = 4 cannot give four non-empty
    slices; Fig. 10's 8 s rows match two effective temporal slices."""
    tab = PartitionTable(60, 8160, 32, 4, 4)
    sm = tab.summary()
    assert sorted(set(sm["frames_per_rank"])) == [1, 2]
    assert sm["effective_temporal_slices"] == [1, 2]
    assert sm["tokens_per_rank"] == [255] * 32
    assert sm["effective_spatial_slices"] == [4]


def test_signature_distinguishes_tables():
    cfgs = sorted(set(EDGE + random_configs(300, seed=5) + [(T, S, 8, 4, 4) for T, S in WORKLOADS]))
    seen = {}
    for cfg in cfgs:
        sig = PartitionTable(*cfg).signature()
        assert sig not in seen, f"{cfg} and {seen[sig]} share signature {sig}"
        seen[sig] = cfg


def test_signature_identical_across_processes():
    """Ranks are separate processes: the table and its signature must not depend on per-process state such
    as hash randomization."""
    cfgs = EDGE + random_configs(40, seed=11)
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); "
            "from scalefusion.partition import PartitionTable; "
            "cfgs = json.loads(sys.stdin.read()); "
            "print(json.dumps([PartitionTable(*c).signature() for c in cfgs]))")
    env = dict(os.environ, PYTHONHASHSEED="12345")
    res = subprocess.run([sys.executable, "-c", code, ROOT], input=json.dumps(cfgs), capture_output=True,
                         text=True, timeout=900, env=env, cwd=ROOT)
    assert res.returncode == 0, res.stderr
    theirs = json.loads(res.stdout.strip().splitlines()[-1])
    assert theirs == [PartitionTable(*c).signature() for c in cfgs]


# ---------------------------------------------------------------------------------------------------------
def test_even_split():
    for total in range(0, 60):
        for parts in range(1, 15):
            v = even_split(total, parts)
            assert len(v) == parts and sum(v) == total and max(v) - min(v) <= 1, (total, parts, v)
            assert v == sorted(v, reverse=True), f"even_split({total}, {parts}) = {v}: larger parts first"
    for bad in ((3, 0), (-1, 2)):
        with pytest.raises(ValueError):
            even_split(*bad)


def test_rotated_shards_balances_any_slice_list():
    """rotated_shards keeps per-rank totals within one for arbitrary (not only even) slice sizes."""
    rng = random.Random(99)
    for _ in range(1500):
        P = rng.randint(1, 40)
        slices = [rng.randint(0, 3 * P) for _ in range(rng.randint(1, 20))]
        sh = rotated_shards(slices, P)
        assert len(sh) == len(slices)
        for n, row in zip(slices, sh):
            assert len(row) == P and sum(row) == n and min(row) >= 0 and max(row) - min(row) <= 1, (P, slices)
        tot = [sum(row[q] for row in sh) for q in range(P)]
        assert max(tot) - min(tot) <= 1, (P, slices, tot)


@pytest.mark.parametrize("args", [(0, 1, 1, 1, 1), (1, 0, 1, 1, 1), (1, 1, 0, 1, 1), (1, 1, 1, 0, 1),
                                  (1, 1, 1, 1, 0), (-3, 5, 2, 1, 1)])
def test_rejects_nonpositive_arguments(args):
    with pytest.raises(ValueError):
        PartitionTable(*args)
