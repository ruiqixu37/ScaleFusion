"""ScaleFusion around Open-Sora v1.2's STDiT3.

* Prologue: embed only local tokens. PatchEmbed3D is a Conv3d with stride ==
  kernel, i.e. a per-token linear map of each (Cin, pt, ph, pw) patch, so each
  rank applies the conv weight as a matrix to its own patches and adds the
  matching rows of the 2D sin-cos position embedding. Timestep, fps and text
  embeddings are computed on every rank (tiny); y_lens is read once here, never
  inside the block loop.
* Blocks: STDiT3Block.forward unchanged. A spatial block on temporal slice i
  gets T' = m[i][me], S' = S and the slice's frames of x_mask; a temporal block
  on spatial slice j gets T' = T, S' = c[j][me]. Empty slices skip the call but
  still join every collective (zero-size pieces).
* Epilogue: the final layer runs on each shard and only its 32-channel output is
  gathered; the full [B, T, S, 1152] hidden state never exists on one GPU.
"""
import math
from collections import Counter
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from scalefusion.comm import BlockComm
from scalefusion.partition import PartitionTable
from scalefusion.schedule import run_blocks


def patchify_latent(x: torch.Tensor, patch_size) -> torch.Tensor:
    """[B, Cin, Tx, Hx, Wx] -> [B, T, S, Cin*pt*ph*pw], padded exactly like PatchEmbed3D.

    Feature order (Cin, pt, ph, pw) matches Conv3d.weight.reshape(C, -1); token
    order s = h * W + w matches PatchEmbed3D's flatten(2).
    """
    pt, ph, pw = patch_size
    _, _, D, H, W = x.shape
    if W % pw:
        x = F.pad(x, (0, pw - W % pw))
    if H % ph:
        x = F.pad(x, (0, 0, 0, ph - H % ph))
    if D % pt:
        x = F.pad(x, (0, 0, 0, 0, 0, pt - D % pt))
    B, Cin, D, H, W = x.shape
    x = x.view(B, Cin, D // pt, pt, H // ph, ph, W // pw, pw).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(B, D // pt, (H // ph) * (W // pw), Cin * pt * ph * pw)


def attn_path(attn, batch: int, seqlen: int) -> str:
    """The kernel Open-Sora's Attention picks: flash only when sequence length N exceeds batch size B."""
    return "flash" if (attn.enable_flash_attn and seqlen > batch) else "plain"


class Prologue:
    """Shared prologue values (stock math, computed on every rank)."""

    def __init__(self, model, x, timestep, y, mask, x_mask, fps, height, width):
        m = model
        dtype = m.x_embedder.proj.weight.dtype
        self.B = x.size(0)
        self.x = x.to(dtype)
        timestep = timestep.to(dtype)
        y = y.to(dtype)
        _, _, self.Tx, self.Hx, self.Wx = self.x.size()
        self.T, self.H, self.W = m.get_dynamic_size(self.x)
        self.S = self.H * self.W
        base_size = round(self.S ** 0.5)
        resolution_sq = (height[0].item() * width[0].item()) ** 0.5   # host sync: prologue only
        scale = resolution_sq / m.input_sq_size
        self.pos_emb = m.pos_embed(self.x, self.H, self.W, scale=scale, base_size=base_size)  # [1, S, C]
        t = m.t_embedder(timestep, dtype=self.x.dtype)
        fps_e = m.fps_embedder(fps.unsqueeze(1), self.B)
        self.t = t + fps_e
        self.t_mlp = m.t_block(self.t)
        self.t0 = self.t0_mlp = None
        if x_mask is not None:
            t0 = m.t_embedder(torch.zeros_like(timestep), dtype=self.x.dtype)
            self.t0 = t0 + fps_e
            self.t0_mlp = m.t_block(self.t0)
        if m.config.skip_y_embedder:
            y_lens = mask
            if isinstance(y_lens, torch.Tensor):
                y_lens = y_lens.long().tolist()
            self.y, self.y_lens = y, y_lens
        else:
            self.y, self.y_lens = m.encode_text(y, mask)                 # .tolist(): prologue only
        self.x_mask = x_mask


class ScaleFusionSTDiT3:
    """Distributed, sliced STDiT3 forward. Lossless: same math, reordered transfers."""

    def __init__(self, model, NT=4, NS=4, LT=1, LS=3, merge=False, async_op=True, group=None,
                 check_table=True, nvtx=False, align=False, cap=False):
        self.model = model
        self.NT, self.NS, self.LT, self.LS = NT, NS, LT, LS
        self.merge, self.async_op, self.group = merge, async_op, group
        self.P = dist.get_world_size(group) if dist.is_initialized() else 1
        self.me = dist.get_rank(group) if dist.is_initialized() else 0
        self.check_table = check_table
        self.align = align
        # cap=True: N_T,eff = min(N_T, ceil(T / P)) (and L_T capped with it), so every temporal slice
        # gives almost every rank a frame. Slices that leave most ranks empty make the T->S all-to-all
        # many-to-few (all P ranks send to the few that own a frame), which NCCL 2.19 over the OFI
        # plugin runs 20-100x slower than its byte count at P = 32 (results/FINDINGS.md).
        self.cap = cap
        self.nvtx = nvtx
        self.paths = Counter()
        self.last = {}
        self._checked = set()
        self.events = None        # (start, after_prologue, after_blocks, end) CUDA events of the last call

    def table(self, T, S) -> PartitionTable:
        tab = PartitionTable(T, S, self.P, getattr(self, '_NT', self.NT), self.NS, align=self.align)
        key = (T, S)
        if self.check_table and self.P > 1 and key not in self._checked:
            sigs = [None] * self.P
            # the launch sequence depends on the schedule too, not only on the table
            mine = (tab.signature(), getattr(self, '_LT', self.LT), self.LS, self.merge, self.async_op,
                    len(self.model.spatial_blocks))
            dist.all_gather_object(sigs, mine, group=self.group)
            if len(set(sigs)) != 1:
                raise RuntimeError(f"ranks disagree on the partition table: {sigs}")
            tab.validate()
            self._checked.add(key)
        return tab

    def _on_layer(self, k, kind, phase):
        if phase == "begin":
            torch.cuda.nvtx.range_push(f"{kind}{k}")
        else:
            torch.cuda.nvtx.range_pop()

    @torch.no_grad()
    def __call__(self, x, timestep, y, mask=None, x_mask=None, fps=None, height=None, width=None, **kwargs):
        m, me, P = self.model, self.me, self.P
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        pro = Prologue(m, x, timestep, y, mask, x_mask, fps, height, width)
        B, T, S, C = pro.B, pro.T, pro.S, m.hidden_size
        NT, LT = self.NT, self.LT
        if self.cap:
            NT = min(NT, max(1, math.ceil(T / P)))
            LT = min(LT, NT)
        self._NT, self._LT = NT, LT
        tab = self.table(T, S)

        # ---- sharded embed: only this rank's tokens, slice by slice ----
        patches = patchify_latent(pro.x, m.patch_size)                     # [B, T, S, K]
        w = m.x_embedder.proj.weight.reshape(C, -1)
        b = m.x_embedder.proj.bias
        xs = []
        for j in range(self.NS):
            sl = tab.owned_tokens(j, me)
            xs.append(F.linear(patches[:, :, sl], w, b) + pro.pos_emb[:, sl])   # [B, T, c[j][me], C]
        del patches
        ev[1].record()

        y_, t_mlp, y_lens, xm, t0_mlp = pro.y, pro.t_mlp, pro.y_lens, pro.x_mask, pro.t0_mlp
        paths = self.paths

        def spatial_fn(k, blk, i, tmp):
            mi = tab.m[i][me]
            if mi == 0:
                return tmp
            fr = tab.owned_frames(i, me)
            paths["spatial:" + attn_path(blk.attn, B * mi, S)] += 1
            out = blk(tmp.reshape(B, mi * S, C), y_, t_mlp, y_lens,
                      None if xm is None else xm[:, fr], t0_mlp, mi, S)
            return out.view(B, mi, S, C)

        def temporal_fn(k, blk, j, tmp):
            cj = tab.c[j][me]
            if cj == 0:
                return tmp
            paths["temporal:" + attn_path(blk.attn, B * cj, T)] += 1
            out = blk(tmp.reshape(B, T * cj, C), y_, t_mlp, y_lens, xm, t0_mlp, T, cj)
            return out.view(B, T, cj, C)

        comm = BlockComm(tab, me, group=self.group, async_op=self.async_op)
        pairs = list(zip(m.spatial_blocks, m.temporal_blocks))
        xs = run_blocks(xs, pairs, comm, NT, self.NS, LT, self.LS, spatial_fn, temporal_fn,
                        merge=self.merge, on_layer=self._on_layer if self.nvtx else None)
        ev[2].record()

        # ---- epilogue: final layer per shard, gather only its 32-channel output ----
        outs = []
        D = math.prod(m.patch_size) * m.out_channels
        for j in range(self.NS):
            cj = tab.c[j][me]
            if cj == 0:
                outs.append(xs[j].new_empty(B, T, 0, D))
                continue
            o = m.final_layer(xs[j].reshape(B, T * cj, C), pro.t, xm, pro.t0, T, cj)
            outs.append(o.view(B, T, cj, D))
        del xs
        full = self.gather_tokens(torch.cat(outs, dim=2), tab, B, T, D)            # [B, T, S, D]
        out = m.unpatchify(full.view(B, T * S, D), T, pro.H, pro.W, pro.Tx, pro.Hx, pro.Wx).to(torch.float32)
        ev[3].record()
        self.events = ev
        self.last = {"launches": comm.n_launch, "skipped": comm.n_skipped, "bytes_sent": comm.bytes_sent,
                     "table": tab.summary(), "NT_eff": NT, "LT_eff": LT}
        return out

    def gather_tokens(self, local, tab, B, T, D):
        """All-gather each rank's [B, T, tokens_of_rank, D] and reassemble in (slice, rank) order."""
        P, me = tab.P, self.me
        if P == 1:
            return local
        tot = [tab.rank_tokens(p) for p in range(P)]
        mx = max(tot)
        buf = local.new_zeros(B, T, mx, D)
        buf[:, :, :tot[me]] = local
        g = local.new_empty(P, B, T, mx, D)
        dist.all_gather_into_tensor(g, buf, group=self.group)
        pieces, off = [], [0] * P
        for j in range(tab.NS):
            for p in range(P):
                pieces.append(g[p, :, :, off[p]:off[p] + tab.c[j][p]])
                off[p] += tab.c[j][p]
        return torch.cat(pieces, dim=2)

    def timings(self):
        """(prologue, blocks, epilogue, total) seconds of the last call; syncs on the events."""
        if self.events is None:
            return None
        e = self.events
        e[3].synchronize()
        return tuple(a.elapsed_time(b) / 1e3 for a, b in ((e[0], e[1]), (e[1], e[2]), (e[2], e[3]), (e[0], e[3])))
