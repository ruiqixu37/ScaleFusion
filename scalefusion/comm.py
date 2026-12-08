"""Block-level all-to-all between the two layouts.

Layouts, for block (i, j) on rank `me`:
  x (spatial-distributed):  x[j]  = [B, T, c[j][me], C]   (all frames, own tokens)  -> temporal layers
  y (temporal-distributed): y[i]  = [B, m[i][me], S, C]   (own frames, all tokens)  -> spatial layers

A2A T->S (x to y), block (i, j): rank p sends rank q the frames q owns,
  a [B, m[i][q], c[j][p], C] piece; q concatenates the P pieces along S.
A2A S->T (y to x), block (i, j): rank q sends rank p the tokens p owns,
  a [B, m[i][q], c[j][p], C] piece; p concatenates along T.

One collective may carry several blocks (the schedule's merge flag): each peer's
pieces are packed back to back into one flat, contiguous buffer, and received
pieces are contiguous views into the receive buffer, so per-block and merged
transfers share one code path.

Asynchrony needs no custom CUDA code: with async_op=True the NCCL backend
enqueues the collective on the process group's stream after making it wait for
the caller's stream, and Work.wait() makes the *current* stream wait for the
transfer's end event. Four rules keep this path asynchronous and correct (other
modules cite them by number):
  1. TORCH_NCCL_BLOCKING_WAIT and its alias NCCL_BLOCKING_WAIT stay unset, or
     Work.wait() blocks the host (refused in dist_utils);
  2. the Handle owns every send and receive buffer until wait_cat(), and
     TORCH_NCCL_AVOID_RECORD_STREAMS=1 is set (scripts/env.sh);
  3. buffers are contiguous;
  4. nothing synchronizes the host inside the block loop (nothing here does).
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

Block = Tuple[int, int]


@dataclass
class Handle:
    """One in-flight block all-to-all."""
    work: object                      # torch.distributed Work, or None (sync / skipped / P == 1)
    send: Optional[list]              # kept alive until wait()
    recv: Optional[list]
    pieces: Optional[Dict[Block, List[torch.Tensor]]]   # block -> P views, source-rank order
    kind: str = ""
    blocks: Tuple[Block, ...] = ()
    nbytes: int = 0                   # bytes this rank sends to other ranks
    done: bool = False


def _dist_a2a(group):
    def a2a(recv, send, async_op):
        return dist.all_to_all(recv, send, group=group, async_op=async_op)
    return a2a


@dataclass
class BlockComm:
    tab: object                       # PartitionTable
    me: int
    group: object = None
    async_op: bool = True
    a2a: Optional[Callable] = None    # (recv_list, send_list, async_op) -> work; default dist.all_to_all
    log: Optional[list] = None        # if a list, every launch appends (kind, blocks)
    n_launch: int = 0
    n_skipped: int = 0
    bytes_sent: int = 0

    def __post_init__(self):
        if self.a2a is None and self.tab.P > 1:
            self.a2a = _dist_a2a(self.group)

    # ------------------------------------------------------------------
    def _exchange(self, kind, blocks, send_sizes, recv_shapes, fill_send, like):
        """Common path: allocate flat buffers, pack, launch, build receive views.

        send_sizes[q]: numel sent to q;  recv_shapes[p]: list of per-block shapes from p.
        fill_send(q, flat): copies this rank's pieces for q into the flat buffer.
        """
        P, tab = self.tab.P, self.tab
        if self.log is not None:
            self.log.append((kind, tuple(blocks)))
        if all(tab.block_empty(i, j) for (i, j) in blocks):
            # No rank owns a token of these blocks: every rank skips the same collective.
            self.n_skipped += 1
            pieces = {b: [like.new_empty(recv_shapes[p][k]) for p in range(P)] for k, b in enumerate(blocks)}
            return Handle(None, None, None, pieces, kind, tuple(blocks), 0)
        send = []
        for q in range(P):
            flat = like.new_empty(send_sizes[q])
            fill_send(q, flat)
            send.append(flat)
        nbytes = sum(send[q].numel() for q in range(P) if q != self.me) * like.element_size()
        if P == 1:
            recv, work = send, None       # self-exchange: the send buffer *is* the receive buffer
        else:
            recv = [like.new_empty(sum(_numel(s) for s in recv_shapes[p])) for p in range(P)]
            work = self.a2a(recv, send, self.async_op)
        pieces = {}
        for k, b in enumerate(blocks):
            pieces[b] = []
        for p in range(P):
            off = 0
            for k, b in enumerate(blocks):
                shp = recv_shapes[p][k]
                n = _numel(shp)
                pieces[b].append(recv[p][off:off + n].view(shp))
                off += n
        self.n_launch += 1
        self.bytes_sent += nbytes
        return Handle(work, send, recv, pieces, kind, tuple(blocks), nbytes)

    # ------------------------------------------------------------------
    def launch_T2S(self, x: Sequence[torch.Tensor], blocks: List[Block]) -> Handle:
        """x -> y for `blocks`; x[j] is this rank's [B, T, c[j][me], C]."""
        tab, me, P = self.tab, self.me, self.tab.P
        like = x[blocks[0][1]]
        B, C = like.shape[0], like.shape[-1]
        send_sizes = [sum(B * tab.m[i][q] * tab.c[j][me] * C for (i, j) in blocks) for q in range(P)]
        recv_shapes = [[(B, tab.m[i][me], tab.c[j][p], C) for (i, j) in blocks] for p in range(P)]

        def fill_send(q, flat):
            off = 0
            for (i, j) in blocks:
                src = x[j][:, tab.owned_frames(i, q)]           # [B, m[i][q], c[j][me], C]
                n = src.numel()
                if n:
                    flat[off:off + n].view(src.shape).copy_(src)
                off += n

        return self._exchange("T2S", blocks, send_sizes, recv_shapes, fill_send, like)

    def launch_S2T(self, y: Sequence[torch.Tensor], blocks: List[Block]) -> Handle:
        """y -> x for `blocks`; y[i] is this rank's [B, m[i][me], S, C]."""
        tab, me, P = self.tab, self.me, self.tab.P
        like = y[blocks[0][0]]
        B, C = like.shape[0], like.shape[-1]
        send_sizes = [sum(B * tab.m[i][me] * tab.c[j][p] * C for (i, j) in blocks) for p in range(P)]
        recv_shapes = [[(B, tab.m[i][q], tab.c[j][me], C) for (i, j) in blocks] for q in range(P)]

        def fill_send(p, flat):
            off = 0
            for (i, j) in blocks:
                src = y[i][:, :, tab.owned_tokens(j, p)]          # [B, m[i][me], c[j][p], C]
                n = src.numel()
                if n:
                    flat[off:off + n].view(src.shape).copy_(src)
                off += n

        return self._exchange("S2T", blocks, send_sizes, recv_shapes, fill_send, like)


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def wait_cat(handles: Dict[Block, Handle], keys: List[Block], dim: int) -> torch.Tensor:
    """Wait for the transfers carrying `keys`, then concatenate their pieces.

    dim=2 after T2S (keys (i, 0..NS-1) -> [B, m[i][me], S, C]),
    dim=1 after S2T (keys (0..NT-1, j) -> [B, T, c[j][me], C]).
    Pieces are taken in key order, and within a key in source-rank order: the
    (slice, rank) order that restores true token order. Pops the keys.
    """
    hs = [handles.pop(k) for k in keys]
    seen = set()
    for h in hs:
        if id(h) not in seen:
            seen.add(id(h))
            if h.work is not None and not h.done:
                h.work.wait()          # stalls the compute stream, not the host
                h.done = True
    out = torch.cat([piece for k, h in zip(keys, hs) for piece in h.pieces[k]], dim=dim)
    for k, h in zip(keys, hs):
        h.pieces.pop(k)
        if not h.pieces:               # last consumer of a (merged) handle releases its buffers
            h.send = h.recv = None
    return out
