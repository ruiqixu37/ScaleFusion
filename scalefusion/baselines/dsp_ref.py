"""Baseline 2: DSP with VideoSys's placement of the all-to-alls.

VideoSys (videosys/models/transformers/open_sora_transformer_3d.py) keeps the
hidden state sharded along S for the whole stack and calls `dynamic_switch`
right before and after *spatial self-attention only*: an all-to-all that
scatters T and gathers S (padding either dimension up to a multiple of P), the
attention over all S tokens, and the inverse all-to-all. Temporal blocks,
cross-attention and MLPs run on the S-sharded layout. Like VideoSys, the
prologue embeds the full latent on every rank and splits it, and the epilogue
all-gathers the full hidden state before the final layer.

We port that placement onto Open-Sora v1.2's own blocks by wrapping each spatial
block's Attention: STDiT3Block.forward stays unchanged, and the wrapper sees
[(B*T), S/P, C], switches to [(B*T/P), S, C], attends, and switches back. That
is exactly where VideoSys puts its two A2As, since the rearranges around
self.attn commute with them. The N_T = N_S = 1, L_T = L_S = 0 ScaleFusion
driver gives the paper's block-boundary variant for comparison.
"""
from contextlib import contextmanager

import torch
import torch.distributed as dist
from einops import rearrange

from scalefusion import os_import

os_import.install()

from opensora.models.layers.blocks import Attention


def _pad_to(n, P):
    return (P - n % P) % P


def _a2a(x, group, scatter_dim, gather_dim):
    P = dist.get_world_size(group)
    inp = [t.contiguous() for t in torch.tensor_split(x, P, scatter_dim)]
    out = [torch.empty_like(inp[0]) for _ in range(P)]
    dist.all_to_all(out, inp, group=group)
    return torch.cat(out, dim=gather_dim)


def all_to_all_with_pad(x, group, scatter_dim, gather_dim, scatter_pad=0, gather_pad=0):
    """VideoSys's all_to_all_with_pad: zero-pad the scattered dim, narrow the gathered one."""
    if scatter_pad > 0:
        shp = list(x.shape)
        shp[scatter_dim] = scatter_pad
        x = torch.cat([x, x.new_zeros(shp)], dim=scatter_dim)
    assert x.shape[scatter_dim] % dist.get_world_size(group) == 0
    x = _a2a(x, group, scatter_dim, gather_dim)
    if gather_pad > 0:
        x = x.narrow(gather_dim, 0, x.size(gather_dim) - gather_pad)
    return x


class _Ctx:
    B = None
    pad_t = 0
    pad_s = 0
    group = None


class DSPSpatialAttention(Attention):
    """Spatial self-attention with VideoSys's dynamic_switch on both sides."""

    def forward(self, x):
        ctx = _Ctx
        BT, s_loc, C = x.shape
        B = ctx.B
        T = BT // B
        x = x.view(B, T, s_loc, C)
        x = all_to_all_with_pad(x, ctx.group, scatter_dim=1, gather_dim=2,
                                scatter_pad=ctx.pad_t, gather_pad=ctx.pad_s)      # [B, T'/P, S, C]
        t_loc, S = x.shape[1], x.shape[2]
        x = super().forward(x.reshape(B * t_loc, S, C)).view(B, t_loc, S, C)
        x = all_to_all_with_pad(x, ctx.group, scatter_dim=2, gather_dim=1,
                                scatter_pad=ctx.pad_s, gather_pad=ctx.pad_t)      # [B, T, S'/P, C]
        return x.reshape(BT, s_loc, C)


@contextmanager
def _dsp_attn(model):
    saved = []
    for blk in model.spatial_blocks:
        assert type(blk.attn) is Attention
        saved.append(blk)
        blk.attn.__class__ = DSPSpatialAttention
    try:
        yield
    finally:
        for blk in saved:
            blk.attn.__class__ = Attention


def _split(x, group, dim, pad):
    P, r = dist.get_world_size(group), dist.get_rank(group)
    if pad:
        shp = list(x.shape)
        shp[dim] = pad
        x = torch.cat([x, x.new_zeros(shp)], dim=dim)
    return x.chunk(P, dim=dim)[r].contiguous()


def _gather(x, group, dim, pad):
    P = dist.get_world_size(group)
    parts = [torch.empty_like(x) for _ in range(P)]
    dist.all_gather(parts, x.contiguous(), group=group)
    out = torch.cat(parts, dim=dim)
    if pad:
        out = out.narrow(dim, 0, out.size(dim) - pad)
    return out


class DSPVideoSys:
    """Callable with the STDiT3.forward signature: DSP placement as in VideoSys."""

    def __init__(self, model, group=None):
        self.model, self.group = model, group
        self.P = dist.get_world_size(group) if dist.is_initialized() else 1

    @torch.no_grad()
    def __call__(self, x, timestep, y, mask=None, x_mask=None, fps=None, height=None, width=None, **kwargs):
        m, group, P = self.model, self.group, self.P
        dtype = m.x_embedder.proj.weight.dtype
        B = x.size(0)
        x = x.to(dtype)
        timestep = timestep.to(dtype)
        y = y.to(dtype)
        _, _, Tx, Hx, Wx = x.size()
        T, H, W = m.get_dynamic_size(x)
        S = H * W
        base_size = round(S ** 0.5)
        resolution_sq = (height[0].item() * width[0].item()) ** 0.5
        scale = resolution_sq / m.input_sq_size
        pos_emb = m.pos_embed(x, H, W, scale=scale, base_size=base_size)
        t = m.t_embedder(timestep, dtype=x.dtype)
        fps_e = m.fps_embedder(fps.unsqueeze(1), B)
        t = t + fps_e
        t_mlp = m.t_block(t)
        t0 = t0_mlp = None
        if x_mask is not None:
            t0 = m.t_embedder(torch.zeros_like(timestep), dtype=x.dtype) + fps_e
            t0_mlp = m.t_block(t0)
        if m.config.skip_y_embedder:
            y_lens = mask.long().tolist() if isinstance(mask, torch.Tensor) else mask
        else:
            y, y_lens = m.encode_text(y, mask)

        x = m.x_embedder(x)                                   # full latent on every rank, as VideoSys
        x = rearrange(x, "B (T S) C -> B T S C", T=T, S=S)
        x = x + pos_emb
        pad_s, pad_t = _pad_to(S, P), _pad_to(T, P)
        x = _split(x, group, dim=2, pad=pad_s)                 # [B, T, (S+pad)/P, C]
        s_loc = x.shape[2]
        x = rearrange(x, "B T S C -> B (T S) C")
        _Ctx.B, _Ctx.pad_t, _Ctx.pad_s, _Ctx.group = B, pad_t, pad_s, group
        with _dsp_attn(m):
            for sb, tb in zip(m.spatial_blocks, m.temporal_blocks):
                x = sb(x, y, t_mlp, y_lens, x_mask, t0_mlp, T, s_loc)
                x = tb(x, y, t_mlp, y_lens, x_mask, t0_mlp, T, s_loc)
        x = rearrange(x, "B (T S) C -> B T S C", T=T, S=s_loc)
        x = _gather(x, group, dim=2, pad=pad_s)                # full hidden state on every rank
        x = rearrange(x, "B T S C -> B (T S) C")
        x = m.final_layer(x, t, x_mask, t0, T, S)
        x = m.unpatchify(x, T, H, W, Tx, Hx, Wx)
        return x.to(torch.float32)
