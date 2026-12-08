"""Partition table: how the [B, T, S, C] hidden state is cut into slices and shards.

T is cut into NT contiguous temporal slices of n[i] frames; slice i is cut across
the P ranks into m[i][q] frames, in rank order. S is cut into NS contiguous
spatial slices of s[j] tokens; slice j is cut across ranks into c[j][p] tokens.
"Slice first, then shard": a rank owns one piece of every slice, so
concatenating blocks in (slice, rank) order restores true token order (RoPE in
temporal attention makes that a correctness requirement).

Sizes are jagged. Each slice is split evenly; within a slice the remainder goes
to consecutive ranks starting where the previous slice's remainder stopped, so
per-rank totals over all slices differ by at most one. Every rank derives the
same table from (T, S, P, NT, NS); schedules and buffer sizes come from it,
never from a local tensor's shape.
"""
import hashlib
from dataclasses import dataclass, field
from typing import List


def even_split(total: int, parts: int) -> List[int]:
    """Contiguous split of `total` into `parts` sizes differing by at most one (larger first)."""
    if parts < 1 or total < 0:
        raise ValueError(f"even_split({total}, {parts})")
    base, rem = divmod(total, parts)
    return [base + (1 if k < rem else 0) for k in range(parts)]


def rotated_shards(slices: List[int], P: int) -> List[List[int]]:
    """Cut each slice across P ranks; rotate remainders so per-rank totals differ by <= 1."""
    out, offset = [], 0
    for n in slices:
        base, rem = divmod(n, P)
        out.append([base + (1 if (q - offset) % P < rem else 0) for q in range(P)])
        offset = (offset + rem) % P
    return out


def aligned_split(total: int, parts: int, P: int) -> List[int]:
    """Slice sizes that are multiples of P where possible, remainder in the last slice.

    Every slice boundary is a collective that waits for the slowest rank, so what the
    schedule pays is sum_i max_q m[i][q]; equal-size slices can make that exceed the
    busiest rank's total (e.g. T=120, P=8, NT=4: slices of 30 give [4,...,4,3,3] in each
    slice, a 16-frame critical path for a 15-frame rank). Multiples of P make every slice
    but the last perfectly balanced. Falls back to even_split when T < NT * P.
    """
    units, rem = divmod(total, P)
    if units < parts:
        return even_split(total, parts)
    sizes = [u * P for u in even_split(units, parts)]
    sizes[-1] += rem
    return sizes


def _prefix(xs: List[int]) -> List[int]:
    acc, out = 0, []
    for v in xs:
        out.append(acc)
        acc += v
    return out


@dataclass(frozen=True)
class PartitionTable:
    T: int
    S: int
    P: int
    NT: int
    NS: int
    align: bool = False                       # P-aligned slice sizes (opt-in; see aligned_split)
    n: List[int] = field(init=False)          # frames per temporal slice
    m: List[List[int]] = field(init=False)    # m[i][q]: frames of slice i on rank q
    s: List[int] = field(init=False)          # tokens per spatial slice
    c: List[List[int]] = field(init=False)    # c[j][p]: tokens of slice j on rank p

    def __post_init__(self):
        for name in ("T", "S", "P", "NT", "NS"):
            if getattr(self, name) < 1:
                raise ValueError(f"PartitionTable: {name} must be >= 1, got {getattr(self, name)}")
        split = (lambda t, k: aligned_split(t, k, self.P)) if self.align else even_split
        n = split(self.T, self.NT)
        s = split(self.S, self.NS)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "s", s)
        object.__setattr__(self, "m", rotated_shards(n, self.P))
        object.__setattr__(self, "c", rotated_shards(s, self.P))
        object.__setattr__(self, "_f0", _prefix(n))
        object.__setattr__(self, "_t0", _prefix(s))
        object.__setattr__(self, "_r0", [_prefix(row) for row in self.m])
        object.__setattr__(self, "_c0", [_prefix(row) for row in self.c])

    # ---- temporal side -------------------------------------------------
    def frames(self, i: int) -> slice:
        """Global frame range of temporal slice i."""
        return slice(self._f0[i], self._f0[i] + self.n[i])

    def rows(self, i: int, q: int) -> slice:
        """Frames of slice i owned by rank q, relative to the slice start."""
        r = self._r0[i][q]
        return slice(r, r + self.m[i][q])

    def owned_frames(self, i: int, q: int) -> slice:
        """Global frame range of slice i owned by rank q."""
        r = self._f0[i] + self._r0[i][q]
        return slice(r, r + self.m[i][q])

    # ---- spatial side --------------------------------------------------
    def tokens(self, j: int) -> slice:
        """Global token range of spatial slice j."""
        return slice(self._t0[j], self._t0[j] + self.s[j])

    def cols(self, j: int, p: int) -> slice:
        """Tokens of slice j owned by rank p, relative to the slice start."""
        r = self._c0[j][p]
        return slice(r, r + self.c[j][p])

    def owned_tokens(self, j: int, p: int) -> slice:
        """Global token range of slice j owned by rank p."""
        r = self._t0[j] + self._c0[j][p]
        return slice(r, r + self.c[j][p])

    # ---- per-rank summaries -------------------------------------------
    def rank_frames(self, q: int) -> int:
        return sum(self.m[i][q] for i in range(self.NT))

    def rank_tokens(self, p: int) -> int:
        return sum(self.c[j][p] for j in range(self.NS))

    def effective_temporal_slices(self, q: int) -> int:
        return sum(1 for i in range(self.NT) if self.m[i][q] > 0)

    def effective_spatial_slices(self, p: int) -> int:
        return sum(1 for j in range(self.NS) if self.c[j][p] > 0)

    def block_empty(self, i: int, j: int) -> bool:
        """True when block (i, j) holds no token on any rank (its A2A can be skipped everywhere)."""
        return self.n[i] == 0 or self.s[j] == 0

    def signature(self) -> str:
        """Digest of the whole table; ranks compare it to prove they agree."""
        blob = repr((self.T, self.S, self.P, self.NT, self.NS, self.align, self.n, self.m, self.s, self.c)).encode()
        return hashlib.sha1(blob).hexdigest()

    def summary(self) -> dict:
        return {
            "T": self.T, "S": self.S, "P": self.P, "NT": self.NT, "NS": self.NS, "align": self.align,
            "critical_frames": sum(max(row) for row in self.m), "critical_tokens": sum(max(row) for row in self.c),
            "frames_per_rank": [self.rank_frames(q) for q in range(self.P)],
            "tokens_per_rank": [self.rank_tokens(p) for p in range(self.P)],
            "effective_temporal_slices": sorted({self.effective_temporal_slices(q) for q in range(self.P)}),
            "effective_spatial_slices": sorted({self.effective_spatial_slices(p) for p in range(self.P)}),
            "empty_frame_pieces": sum(1 for row in self.m for v in row if v == 0),
            "empty_token_pieces": sum(1 for row in self.c for v in row if v == 0),
        }

    def validate(self) -> None:
        assert sum(self.n) == self.T and len(self.n) == self.NT
        assert sum(self.s) == self.S and len(self.s) == self.NS
        for i in range(self.NT):
            assert sum(self.m[i]) == self.n[i] and min(self.m[i]) >= 0
        for j in range(self.NS):
            assert sum(self.c[j]) == self.s[j] and min(self.c[j]) >= 0
        tf = [self.rank_frames(q) for q in range(self.P)]
        tt = [self.rank_tokens(p) for p in range(self.P)]
        assert max(tf) - min(tf) <= 1, f"frame totals {tf}"
        assert max(tt) - min(tt) <= 1, f"token totals {tt}"
        # (slice, rank) order tiles [0, T) and [0, S) exactly
        pos = 0
        for i in range(self.NT):
            for q in range(self.P):
                sl = self.owned_frames(i, q)
                assert sl.start == pos
                pos = sl.stop
        assert pos == self.T
        pos = 0
        for j in range(self.NS):
            for p in range(self.P):
                sl = self.owned_tokens(j, p)
                assert sl.start == pos
                pos = sl.stop
        assert pos == self.S
