"""The schedule: the paper's Algorithm 1 with three fixes (listed below).

  N_T  temporal slices; spatial layers run one temporal slice at a time
  N_S  spatial slices; temporal layers run one spatial slice at a time
  L_T  leading temporal slices of each spatial layer whose A2A is cut along S
       and launched during the previous temporal layer
  L_S  leading spatial slices of each temporal layer whose A2A is cut along T
       and launched during the previous spatial layer

  L_T = L_S = 0                    intra-layer scheduling only ("SO")
  N_T = N_S = 1, L_T = L_S = 0     one blocking A2A per layer: DSP as the paper draws it

Fixes relative to the printed algorithm: unlifted spatial-layer blocks loop over
all j (line 9), unlifted temporal-layer blocks loop over all i (line 17), and the
temporal-layer A2A reads y, the spatial layer's output, not x (line 18).

`merge=True` sends the unlifted blocks of a slice as one transfer (the paper
leaves open whether a transfer covers a block or a slice); lifted blocks always
go one per block, since each is launched as soon as its producer finishes.
"""
from typing import Callable, Dict, List, Sequence

import torch

from scalefusion.comm import BlockComm, Handle, wait_cat


def run_blocks(
    x: List[torch.Tensor],
    pairs: Sequence,
    comm: BlockComm,
    NT: int,
    NS: int,
    LT: int,
    LS: int,
    spatial_fn: Callable,
    temporal_fn: Callable,
    merge: bool = False,
    on_layer: Callable = None,
) -> List[torch.Tensor]:
    """Run all (spatial, temporal) block pairs on this rank.

    x[j]: this rank's tokens of spatial slice j, [B, T, c[j][me], C]; returns the same layout.
    spatial_fn(k, block, i, tmp[B, m[i][me], S, C]) -> [B, m[i][me], S, C]
    temporal_fn(k, block, j, tmp[B, T, c[j][me], C]) -> [B, T, c[j][me], C]
    on_layer(k, "spatial"|"temporal", "begin"|"end") is an optional hook (NVTX, counters).
    """
    tab = comm.tab
    assert (tab.NT, tab.NS) == (NT, NS), "table and schedule disagree on slice counts"
    assert 0 <= LT <= NT and 0 <= LS <= NS, (LT, LS, NT, NS)
    ES: Dict = {}   # (i, j) -> Handle of A2A T->S (feeds spatial)
    ET: Dict = {}   # (i, j) -> Handle of A2A S->T (feeds temporal)
    # x is the caller's list and is consumed in place: clearing entries below must also
    # drop the caller's references, or the input shards stay alive for the whole stack.
    assert isinstance(x, list) and len(x) == NS

    def t2s(blocks):
        h = comm.launch_T2S(x, blocks)
        for b in blocks:
            assert b not in ES, f"T2S block {b} launched twice"
            ES[b] = h

    def s2t(y, blocks):
        h = comm.launch_S2T(y, blocks)
        for b in blocks:
            assert b not in ET, f"S2T block {b} launched twice"
            ET[b] = h

    for j in range(NS):                       # prime layer 0 as if a temporal layer came before it
        for i in range(LT):
            t2s([(i, j)])

    for k, (spatial, temporal) in enumerate(pairs):
        # ---- spatial layer: one temporal slice at a time ----
        if on_layer:
            on_layer(k, "spatial", "begin")
        for i in range(LT, NT):
            if merge:
                t2s([(i, j) for j in range(NS)])
            else:
                for j in range(NS):           # FIX 1: paper has range(L_S, N_S)
                    t2s([(i, j)])
        for j in range(NS):                   # every block of x is now packed into a send buffer
            x[j] = None
        y = [None] * NT
        for i in range(NT):
            tmp = wait_cat(ES, [(i, j) for j in range(NS)], dim=2)      # [B, m[i][me], S, C]
            y[i] = spatial_fn(k, spatial, i, tmp)
            del tmp
            for j in range(LS):               # lifted: feeds the next temporal layer
                s2t(y, [(i, j)])
        if on_layer:
            on_layer(k, "spatial", "end")

        # ---- temporal layer: one spatial slice at a time ----
        if on_layer:
            on_layer(k, "temporal", "begin")
        for j in range(LS, NS):
            if merge:
                s2t(y, [(i, j) for i in range(NT)])
            else:
                for i in range(NT):           # FIX 2: paper has range(L_T, N_T)
                    s2t(y, [(i, j)])          # FIX 3: paper reads x
        y = None                              # likewise for y
        last = k == len(pairs) - 1
        for j in range(NS):
            tmp = wait_cat(ET, [(i, j) for i in range(NT)], dim=1)      # [B, T, c[j][me], C]
            x[j] = temporal_fn(k, temporal, j, tmp)
            del tmp
            if not last:
                for i in range(LT):           # lifted: feeds the next spatial layer
                    t2s([(i, j)])
        if on_layer:
            on_layer(k, "temporal", "end")

    assert not ES and not ET, f"unconsumed transfers: {sorted(ES)} {sorted(ET)}"
    return x
