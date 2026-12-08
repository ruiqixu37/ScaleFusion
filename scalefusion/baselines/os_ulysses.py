"""Baseline 1: stock Open-Sora v1.2 sequence parallelism (Ulysses-style).

Open-Sora builds SeqParallelAttention / SeqParallelMultiHeadCrossAttention for
spatial blocks when enable_sequence_parallelism=True. Both have exactly the
parameters of Attention / MultiHeadCrossAttention, so we switch an already
loaded model in and out of that mode by swapping the module classes, which lets
one model instance serve every system in a benchmark process. The forward is
Open-Sora's own STDiT3.forward; the hidden state is sharded along S, the
sequence and head dimensions are swapped around spatial self- and
cross-attention, and the full 1152-channel hidden state is all-gathered before
the final layer. Needs heads % P == 0 and S % P == 0 (v1.2.0 does not pad).

Finding: v1.2.0's SeqParallelMultiHeadCrossAttention views q as [1, B*N/P, H, D]
before its all-to-all, so with B > 1 (classifier-free guidance) the gathered
queries are ordered (rank, sample, token) while the block-diagonal mask assumes
(sample, token): queries attend to the other sample's text and the output
returns to the wrong rank. `fix_xattn=True` keeps the batch dimension through
the all-to-all (same bytes moved, same kernels), which restores the single-GPU
result; the benchmark reports both.
"""
from contextlib import contextmanager

import torch
import torch.distributed as dist
import xformers.ops

from scalefusion import os_import

os_import.install()

from opensora.acceleration.communications import all_to_all, split_forward_gather_backward
from opensora.acceleration import parallel_states
from opensora.acceleration.parallel_states import get_sequence_parallel_group, set_sequence_parallel_group
from opensora.models.layers.blocks import (
    Attention,
    MultiHeadCrossAttention,
    SeqParallelAttention,
    SeqParallelMultiHeadCrossAttention,
)


class FixedSeqParallelMultiHeadCrossAttention(SeqParallelMultiHeadCrossAttention):
    def forward(self, x, cond, mask=None):
        sp_group = get_sequence_parallel_group()
        sp_size = dist.get_world_size(sp_group)
        B, SUB_N, C = x.shape
        N = SUB_N * sp_size
        q = self.q_linear(x).view(B, -1, self.num_heads, self.head_dim)          # FIX: keep B
        kv = self.kv_linear(cond).view(1, -1, 2, self.num_heads, self.head_dim)
        kv = split_forward_gather_backward(kv, sp_group, dim=3, grad_scale="down")
        k, v = kv.unbind(2)
        q = all_to_all(q, sp_group, scatter_dim=2, gather_dim=1)                  # [B, N, H/P, D]
        q = q.view(1, -1, self.num_heads // sp_size, self.head_dim)               # (sample, token) order
        k = k.view(1, -1, self.num_heads // sp_size, self.head_dim)
        v = v.view(1, -1, self.num_heads // sp_size, self.head_dim)
        attn_bias = None
        if mask is not None:
            attn_bias = xformers.ops.fmha.BlockDiagonalMask.from_seqlens([N] * B, mask)
        x = xformers.ops.memory_efficient_attention(q, k, v, p=self.attn_drop.p, attn_bias=attn_bias)
        x = x.view(B, -1, self.num_heads // sp_size, self.head_dim)               # [B, N, H/P, D]
        x = all_to_all(x, sp_group, scatter_dim=1, gather_dim=2)                  # [B, N/P, H, D]
        x = x.view(B, -1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def check_supported(model, P, S):
    if model.num_heads % P:
        return f"needs heads % P == 0 (heads={model.num_heads}, P={P})"
    if S % P:
        return f"needs S % P == 0 (S={S}, P={P}); Open-Sora v1.2.0 does not pad"
    return None


@contextmanager
def opensora_sp(model, group=None, fix_xattn=False):
    """Put a loaded STDiT3 into Open-Sora's own sequence-parallel mode, then restore it."""
    prev_group = parallel_states._GLOBAL_PARALLEL_GROUPS.get("sequence")
    set_sequence_parallel_group(group if group is not None else dist.group.WORLD)
    saved = []
    xcls = FixedSeqParallelMultiHeadCrossAttention if fix_xattn else SeqParallelMultiHeadCrossAttention
    for blk in model.spatial_blocks:
        saved.append((blk, blk.attn.__class__, blk.cross_attn.__class__, blk.enable_sequence_parallelism))
        assert type(blk.attn) is Attention and type(blk.cross_attn) is MultiHeadCrossAttention
        assert not blk.attn.rope, "SeqParallelAttention does not support RoPE (spatial blocks have none)"
        blk.attn.__class__ = SeqParallelAttention
        blk.cross_attn.__class__ = xcls
        blk.enable_sequence_parallelism = True
    model_prev = model.enable_sequence_parallelism
    model.enable_sequence_parallelism = True
    try:
        yield model
    finally:
        model.enable_sequence_parallelism = model_prev
        for blk, acls, xc, flag in saved:
            blk.attn.__class__ = acls
            blk.cross_attn.__class__ = xc
            blk.enable_sequence_parallelism = flag
        if prev_group is None:
            parallel_states._GLOBAL_PARALLEL_GROUPS.pop("sequence", None)
        else:
            set_sequence_parallel_group(prev_group)


class OpenSoraUlysses:
    """Callable with the STDiT3.forward signature; runs Open-Sora's own SP forward."""

    def __init__(self, model, group=None, fix_xattn=False):
        self.model, self.group, self.fix_xattn = model, group, fix_xattn
        self.P = dist.get_world_size(group) if dist.is_initialized() else 1

    @torch.no_grad()
    def __call__(self, *args, **kwargs):
        with opensora_sp(self.model, self.group, self.fix_xattn):
            return self.model(*args, **kwargs)
