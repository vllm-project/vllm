# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4-Pro mono decode layer: host side.

One `MonoRunner` a TP rank runs every mono layer of a decode step (at most
`MAX_TOKENS` rows): two persistent launches a layer (`layer`) from the
layer's inputs at the attention seam to its outputs at the next one -- the
MoE's reduced output, the residual after the FFN seam and that seam's mixes --
with both TP all-reduces inside the kernels (symmetric peer memory). Every
argument is a device pointer: the launches can be captured in a HIP graph. The
kernels move their mailbox epoch on themselves; every rank runs the same
launches, so the ranks' epochs agree.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .common.plan import BLOCKS, PAIR_BYTES
from .dims import (
    EXPERTS,
    HC,
    HEAD_DIM,
    HIDDEN,
    INDEX_TOPK,
    MAX_TOKENS,
    Q_RANK,
    QKV_ROWS,
    TWO_HOP_ROWS,
    Dims,
    ld,
)
from .layer import (
    EPOCH_WORDS,
    MonoBuild,
    build_mono_k1,
    build_mono_k2,
    peer_half_bytes,
    scratch_bytes,
    scratch_layout,
)

__all__ = [
    "BLOCKS",
    "MAX_TOKENS",
    "AttnView",
    "AttnWeights",
    "MonoLayerWeights",
    "MonoRunner",
]

_LOG2E = 1.4426950408889634


def _ensure_writable_flydsl_cache() -> None:
    """Aiter points FlyDSL at its bundled, read-only cache; new kernels need a
    writable one."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def _check_tensors(owner, tag: str, want: dict, lds: dict | None = None) -> None:
    """Each named tensor of `owner` has the (shape, dtype) the kernels read,
    contiguous -- or a 2-D one's rows `lds[name]` apart: their buffer loads
    are unbounded, so a mismatch would read garbage rather than fault."""
    for name, (shape, dtype) in want.items():
        t = getattr(owner, name)
        ld = (lds or {}).get(name)
        laid = t.is_contiguous() if ld is None else t.stride() == (ld, 1)
        assert tuple(t.shape) == shape and t.dtype == dtype and laid, (
            f"{tag} {name}: {tuple(t.shape)} {t.dtype} {t.stride()}, want {shape} "
            f"{dtype}" + ("" if ld is None else f" rows {ld} apart")
        )


@dataclass(slots=True)
class AttnWeights:
    """One layer's attention tensors on this rank, in vLLM's loaded layout."""

    layer_id: int
    # [2048, 7168] e4m3: [wq_a; wkv], aiter (16, 16) shuffle
    wqkv: torch.Tensor
    wqkv_scale: torch.Tensor  # [64, 224] uint8 E8M0 (32 x 32 blocks)
    q_norm: torch.Tensor  # [1536] bf16
    kv_norm: torch.Tensor  # [512] bf16
    wq_b: torch.Tensor  # [H * 512, 1536] e4m3, padded rows (``dims.ld``)
    wq_b_scale: torch.Tensor  # [H * 16, 48] uint8
    wo_a: torch.Tensor  # [G * 1024, group_k] e4m3, padded rows
    wo_a_scale: torch.Tensor  # [G * 32, group_k / 32] uint8
    wo_b: torch.Tensor  # [7168, G * 1024] e4m3, aiter (16, 16) shuffle
    wo_b_scale: torch.Tensor  # [hidden / 32, G * 32] uint8
    attn_sink: torch.Tensor  # [>= H] f32
    cos_sin: torch.Tensor  # [positions, 64] f32 (the layer's rope table)
    ratio: int  # the layer's compress ratio

    def check(self, d: Dims) -> None:
        h, g, k, q = d.heads, d.groups, HIDDEN, Q_RANK
        want = {
            "wqkv": ((QKV_ROWS, k), torch.float8_e4m3fn),
            "wqkv_scale": ((QKV_ROWS // 32, k // 32), torch.uint8),
            "wq_b": ((h * HEAD_DIM, q), torch.float8_e4m3fn),
            "wq_b_scale": ((h * HEAD_DIM // 32, q // 32), torch.uint8),
            "wo_a": ((g * 1024, d.group_k), torch.float8_e4m3fn),
            "wo_a_scale": ((g * 32, d.group_k // 32), torch.uint8),
            "wo_b": ((k, g * 1024), torch.float8_e4m3fn),
            "wo_b_scale": ((k // 32, g * 32), torch.uint8),
        }
        lds = {"wq_b": ld(q), "wo_a": ld(d.group_k)}
        _check_tensors(self, f"layer {self.layer_id}", want, lds)
        assert self.cos_sin.dtype == torch.float32 and self.cos_sin.shape[-1] == 64


@dataclass(slots=True)
class MonoLayerWeights:
    """One layer's tensors on this rank, in vLLM's loaded layout."""

    attn: AttnWeights
    hc_attn_fn: torch.Tensor  # [24, 4 * hidden] f32
    hc_attn_scale: torch.Tensor  # [3] f32
    hc_attn_base: torch.Tensor  # [24] f32
    attn_norm: torch.Tensor  # [hidden] bf16
    hc_ffn_fn: torch.Tensor
    hc_ffn_scale: torch.Tensor
    hc_ffn_base: torch.Tensor
    ffn_norm: torch.Tensor
    gate_w: torch.Tensor  # [experts, hidden] bf16
    # [experts] f32 (e_score_correction_bias); None for a hash layer, whose
    # tokens' experts each step gives (``route_ids``)
    bias: torch.Tensor | None
    w13: torch.Tensor  # [experts, 2 inter, hidden / 2] fp4x2, aiter (16, 16) shuffle
    w13_s: torch.Tensor  # its scales, aiter shuffle_scale order
    w2: torch.Tensor  # [experts, hidden, inter / 2] fp4x2
    w2_s: torch.Tensor
    # shared gate_up [2 inter, hidden] e4m3, aiter (16, 16) shuffle
    sgu: torch.Tensor
    sgu_s: torch.Tensor  # [2 inter / 32, hidden / 32] E8M0
    sw2: torch.Tensor  # shared down [hidden, inter] e4m3
    sw2_s: torch.Tensor

    def check(self, d: Dims) -> None:
        """The MoE's tensors: every routed expert, TP-sharded intermediates (the
        routed one padded as the loader pads it), AITER's A8W4 layout, 32 x 32
        E8M0 blocks for the shared expert."""
        fp4, e4m3, u8 = torch.float4_e2m1fn_x2, torch.float8_e4m3fn, torch.uint8
        e, k = EXPERTS, HIDDEN
        want = {
            "gate_w": ((e, k), torch.bfloat16),
            "w13": ((e, 2 * d.inter, k // 2), fp4),
            "w13_s": ((e * 2 * d.inter, k // 32), u8),
            "w2": ((e, k, d.inter // 2), fp4),
            "w2_s": ((e * k, d.down_scale_cols), u8),
            "sgu": ((2 * d.sh_inter, k), e4m3),
            "sgu_s": ((2 * d.sh_inter // 32, k // 32), u8),
            "sw2": ((k, d.sh_inter), e4m3),
            "sw2_s": ((k // 32, d.sh_inter // 32), u8),
        }
        if self.bias is not None:
            want["bias"] = ((e,), torch.float32)
        _check_tensors(self, "MoE", want)


@dataclass(frozen=True, slots=True)
class AttnView:
    """What `MonoRunner.attn_view` read back out of the ATTN peer region.

    `pend`: `[tokens, hidden]` bf16, the attention's all-reduced output as the
    FFN seam's fold read it. `parts`: `[tp, tokens, hidden]` bf16, the ranks'
    partials it was summed from, live only over the columns `owned` (every
    column on one hop, this rank's share on two)."""

    pend: torch.Tensor
    parts: torch.Tensor
    owned: slice


class MonoRunner:
    """The mono decode runner of one TP rank (`group`: its TP group, for the
    peer-memory handle exchange; a gloo / CPU group)."""

    def __init__(
        self,
        tp: int,
        rank: int,
        group,
        device: torch.device | str = "cuda",
        max_topk: int = 0,
        timeline: bool = False,
    ):
        """`max_topk`: the widest key table a layer's build takes (`Dims.topk`),
        past the CSA top-k. `timeline`: the kernels' stage stamps into
        `tl` (K1's, K2's: [BLOCKS, points] of the device clock), a profile."""
        _ensure_writable_flydsl_cache()
        from .common.peer_memory import PeerBuffer

        self.tp, self.rank = tp, rank
        self.d = d = Dims(tp)
        keys = Dims(tp, max(max_topk, INDEX_TOPK)).keys
        rows = MAX_TOKENS
        dev = self.device = torch.device(device)
        self._scratch: dict[tuple[int, int], torch.Tensor] = {}
        # [epoch, -, -, -, a mark per CTA, the MoE's counters]
        self.epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=dev)
        self.q = torch.zeros(rows, d.heads, HEAD_DIM, dtype=torch.bfloat16, device=dev)
        self.kt = torch.zeros(rows * keys, dtype=torch.int32, device=dev)
        self.klen = torch.zeros(2 * rows, dtype=torch.int32, device=dev)
        self._dummy = torch.zeros(4, dtype=torch.int32, device=dev)
        self._zero_rec = torch.zeros(1024, dtype=torch.uint8, device=dev)
        # an index source's K1 outputs, vLLM's indexer's inputs
        self.normed = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.qr = torch.zeros(rows, Q_RANK, dtype=torch.bfloat16, device=dev)
        # the attention seam's outputs, K1 -> K2 (its pre-mix unread: the FFN
        # seam collapses with its own)
        self.res_mid = torch.zeros(rows, HC, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.post_a = torch.zeros(rows, HC, dtype=torch.float32, device=dev)
        self.comb_a = torch.zeros(rows, HC, HC, dtype=torch.float32, device=dev)
        self.pre_a = torch.zeros(rows, HC, dtype=torch.float32, device=dev)
        self.peer = PeerBuffer(2 * peer_half_bytes(tp), group, rank, tp, dev)
        self.peer.bytes.zero_()
        self._qk_scale = (
            torch.tensor([HEAD_DIM**-0.5 * _LOG2E], dtype=torch.float32)
            .view(torch.int32)
            .item()
        )
        self._kernels: dict = {}
        self.timeline = timeline
        self.tl = (
            torch.zeros(2, BLOCKS, 64, dtype=torch.int64, device=dev)
            if timeline
            else None
        )

    def scratch(self, tokens: int, topk: int = 0) -> torch.Tensor:
        """Step width `tokens`'s scratch (of the builds of key table width
        `topk`): a layout has memory of its own (`layer.scratch_layout`).
        Allocated at the width's first step, which is eager: vLLM runs every
        graph's batch eagerly before capturing it."""
        buf = self._scratch.get((tokens, topk))
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Mono decode: step width {tokens} first reached inside "
                    "a CUDA graph capture"
                )
            buf = torch.zeros(
                scratch_bytes(tokens, self.tp, topk),
                dtype=torch.uint8,
                device=self.device,
            )
            self._scratch[(tokens, topk)] = buf
        return buf

    def supports(self, tokens: int) -> bool:
        return 1 <= tokens <= MAX_TOKENS

    @staticmethod
    def two_hop(tokens: int) -> bool:
        """A step width's all-reduces in two hops (`stages.allreduce`)."""
        return tokens >= TWO_HOP_ROWS

    def kernels(
        self,
        tokens: int,
        ratio: int,
        fold: bool = True,
        hash_route: bool = False,
        topk: int = 0,
        global_keys: bool = False,
    ):
        key = (tokens, ratio, fold, hash_route, topk, global_keys)
        if key not in self._kernels:
            b = MonoBuild(
                tokens,
                self.tp,
                ratio,
                fold=fold,
                hash_route=hash_route,
                topk=topk,
                global_keys=global_keys,
                timeline=self.timeline,
                two_hop=self.two_hop(tokens),
            )
            self._kernels[key] = (build_mono_k1(b), build_mono_k2(b))
        return self._kernels[key]

    @staticmethod
    def _route(w: MonoLayerWeights, route_ids: torch.Tensor | None) -> torch.Tensor:
        """The MoE's bias argument: the layer's bias, or a hash layer's step
        experts ([M, topk] int32)."""
        if route_ids is None:
            assert w.bias is not None
            return w.bias
        assert route_ids.dtype == torch.int32 and route_ids.is_contiguous()
        return route_ids

    def _outs(self, M: int, residual: torch.Tensor) -> tuple:
        dev = residual.device
        return (
            torch.empty(M, HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.empty_like(residual),
            torch.empty(M, HC, 1, dtype=torch.float32, device=dev),
            torch.empty(M, HC, HC, dtype=torch.float32, device=dev),
            torch.empty(M, HC, dtype=torch.float32, device=dev),
        )

    def forward(
        self,
        w: MonoLayerWeights,
        x: torch.Tensor,  # [M, hidden] bf16: the previous FFN output (reduced)
        residual: torch.Tensor,  # [M, 4, hidden] bf16
        post_mix: torch.Tensor,  # [M, 4, 1] f32
        res_mix: torch.Tensor,  # [M, 4, 4] f32
        positions: torch.Tensor,  # [M] int64
        slot_mapping: torch.Tensor,  # [M] int64
        swa_cache: torch.Tensor,  # [blocks, block, 584] uint8
        swa_indices: torch.Tensor,  # [>= M, 1, 128] int32
        swa_lens: torch.Tensor,  # [>= M] int32
        token_to_req: torch.Tensor,  # [>= M] int32
        topk_indices: torch.Tensor,
        comp_cache: torch.Tensor,  # [blocks, block / ratio, 584] uint8
        select: Callable[[torch.Tensor, torch.Tensor], None],
        comp_block_table: torch.Tensor | None = None,
        outs: tuple | None = None,
        fold: bool = True,
        route_ids: torch.Tensor | None = None,
        topk: int = 0,
        global_keys: bool = False,
    ):
        """-> (out, residual, post_mix, res_mix, pre_mix): the layer's outputs
        (`outs`: buffers to write them into). `select(normed, qr)`: vLLM's
        compressor and, on a CSA layer, its top-k selection into
        `topk_indices`, run between the kernels on K1's normed input and qr.
        `route_ids`: a hash layer's experts of the step's tokens. `topk`:
        the build's key table width (`Dims.topk`); `global_keys`:
        `topk_indices` holds compressed slots (a row of its own width), not
        indices through `comp_block_table`."""
        M = x.shape[0]
        assert self.supports(M), M
        a = w.attn
        ratio = a.ratio
        assert ratio > 0
        k1, k2 = self.kernels(M, ratio, fold, route_ids is not None, topk, global_keys)
        scratch = self.scratch(M, topk)
        st = torch.cuda.current_stream()
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        for t_ in (x, residual, post_mix, res_mix, positions, slot_mapping):
            assert t_.is_contiguous()
        assert positions.dtype == slot_mapping.dtype == torch.int64
        assert swa_indices.dtype == swa_lens.dtype == token_to_req.dtype == torch.int32
        assert swa_indices.stride(0) == 128 and swa_cache.dtype == torch.uint8
        assert swa_cache.shape[-1] == 584 and swa_cache.stride(1) == 584
        swa_block = swa_cache.shape[1]
        assert topk_indices.dtype == torch.int32
        assert comp_cache.dtype == torch.uint8 and comp_cache.stride(1) == 584
        comp, comp_stride, comp_block = (
            comp_cache,
            comp_cache.stride(0),
            comp_cache.shape[1],
        )
        if global_keys:
            # the table's own width where the block table's stride was
            width = topk_indices.stride(0)
            assert width <= Dims(self.tp, topk).topk_width
            bt, bt_stride, topk_t = self._dummy, width, topk_indices
        else:
            assert comp_block_table is not None
            assert topk_indices.stride(0) == self.d.topk_width
            assert comp_block_table.dtype == torch.int32
            bt, bt_stride, topk_t = (
                comp_block_table,
                comp_block_table.stride(0),
                topk_indices,
            )
        _run_compiled(
            k1,
            residual.data_ptr(),
            x.data_ptr(),
            post_mix.data_ptr(),
            res_mix.data_ptr(),
            self._dummy.data_ptr(),  # pre_in, unread
            w.hc_attn_fn.data_ptr(),
            w.hc_attn_scale.data_ptr(),
            w.hc_attn_base.data_ptr(),
            w.attn_norm.data_ptr(),
            self.res_mid.data_ptr(),
            self.post_a.data_ptr(),
            self.comb_a.data_ptr(),
            self.pre_a.data_ptr(),
            a.wqkv.data_ptr(),
            a.wqkv_scale.data_ptr(),
            a.q_norm.data_ptr(),
            a.kv_norm.data_ptr(),
            a.wq_b.data_ptr(),
            a.wq_b_scale.data_ptr(),
            a.cos_sin.data_ptr(),
            positions.data_ptr(),
            slot_mapping.data_ptr(),
            swa_cache.data_ptr(),
            swa_cache.stride(0),
            swa_block,
            self.q.data_ptr(),
            swa_indices.data_ptr(),
            swa_lens.data_ptr(),
            comp_block,
            bt.data_ptr(),
            bt_stride,
            topk_t.data_ptr(),
            token_to_req.data_ptr(),
            self.kt.data_ptr(),
            self.klen.data_ptr(),
            self.normed.data_ptr(),
            self.qr.data_ptr(),
            scratch.data_ptr(),
            self.epoch.data_ptr(),
            self.tl[0].data_ptr() if self.tl is not None else 0,
            st,
        )
        select(self.normed[:M], self.qr[:M])
        _run_compiled(
            k2,
            self.q.data_ptr(),
            swa_cache.data_ptr(),
            swa_cache.stride(0),
            swa_block,
            comp.data_ptr(),
            comp_stride,
            comp_block,
            self.kt.data_ptr(),
            self.klen.data_ptr(),
            slot_mapping.data_ptr(),
            swa_indices.data_ptr(),
            swa_lens.data_ptr(),
            token_to_req.data_ptr(),
            topk_t.data_ptr(),
            bt.data_ptr(),
            bt_stride,
            positions.data_ptr(),
            a.attn_sink.data_ptr(),
            self._qk_scale,
            a.cos_sin.data_ptr(),
            a.wo_a.data_ptr(),
            a.wo_a_scale.data_ptr(),
            a.wo_b.data_ptr(),
            a.wo_b_scale.data_ptr(),
            self._zero_rec.data_ptr(),
            self.res_mid.data_ptr(),
            self.post_a.data_ptr(),
            self.comb_a.data_ptr(),
            self._dummy.data_ptr(),  # pre_in, unread
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            self._route(w, route_ids).data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            scratch.data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            self.tl[1].data_ptr() if self.tl is not None else 0,
            st,
        )
        return outs

    # ---------------------------------------------------------- read-backs
    # What a launch decided, and what it summed, taken back out of the memory
    # it decided it in. A numerics test declares the FFN half's arithmetic
    # (`tests/models/deepseek_v4/amd/mono/test_decode_numerics.py`) and both
    # of these are operands of that declaration that no argument carries.

    def route_view(
        self, tokens: int, topk: int, keys: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The picks the MoE of the last `forward` made, read back out of
        scratch: `[tokens, topk]` int32 expert ids and `[tokens, topk]` f32
        weights, the weights already scaled by `ROUTED_SCALE / sum`.

        Which experts ran is a discrete choice, so no bound on the output can
        speak to it: one flipped expert of a top-k-of-`EXPERTS` moves a token
        far past any roundoff, and a test that only compared outputs would
        call that a numerical failure somewhere else. The decision has to be
        read.

        `stages.moe.stage_route` publishes it to the `route` region as mailbox
        pairs, `topk` ids then `topk` weights a token (`stages.moe.load_route`
        is the device-side reader). All `ROUTE_COPIES` copies carry the same
        values, one per CTA group to keep them off each other's lines, so copy
        0 is the whole answer. `keys`: the build's key table width, which the
        step's scratch is keyed by and whose regions sit ahead of the MoE's.
        Copied rather than viewed, so the next launch overwriting the region
        cannot change an answer already returned."""
        layout = scratch_layout(tokens, self.tp, keys)
        off, region_bytes = layout["route"]
        pairs = tokens * 2 * topk
        assert pairs * PAIR_BYTES <= region_bytes, (tokens, topk, region_bytes)
        words = self.scratch(tokens, keys).view(torch.int32)
        # pair i is words [2i, 2i + 1], value then tag
        value = words[off // 4 : off // 4 + 2 * pairs : 2].reshape(tokens, 2, topk)
        ids, weights = value[:, 0].contiguous(), value[:, 1].contiguous()
        return ids, weights.view(torch.float32)

    def attn_view(self, tokens: int) -> AttnView:
        """The attention output the last `forward`'s FFN seam folded, read
        back out of the ATTN peer region, and the per-rank partials it was
        summed from.

        The seam's fold starts from a value the kernels never write to an
        argument: the attention's TP all-reduce lands in peer memory and is
        staged straight into LDS (`stages.seam.stage_reduce`). A declaration
        of the fold has to start from the same value, so it is read here
        rather than re-derived, and the attention above it is outside what
        that declaration covers.

        The partials come back too, because summing them is itself a step the
        declaration can replay: fp32 in rank order, then one bf16 rounding
        (`stages.allreduce`). On one hop every rank holds every rank's partial
        for every column. On two hops a rank holds them only for the columns
        it owns, and takes the other columns' sums, already bf16, from the
        SUM region; `AttnView.owned` says which columns the partials cover."""
        ep = int(self.epoch[0].item()) - 1
        assert ep >= 0, "no launch has run on this runner yet"
        # peer regions alternate by the epoch's parity, ATTN first (`layer`)
        base = (ep & 1) * peer_half_bytes(self.tp) // 4
        words = self.peer.bytes.view(torch.int32)
        tp, s, cols = self.tp, tokens, HIDDEN // 2
        n = tp * s * cols

        def pairs_bf16(at: int, shape: tuple[int, ...]) -> torch.Tensor:
            """`shape` bf16 pairs from pair `at`, unpacked (the last dimension
            doubled): a pair is words [2i, 2i + 1], value then tag, and a
            value word packs the even column in its low half and the odd one
            in its high half."""
            v = words[base + 2 * at : base + 2 * (at + math.prod(shape)) : 2]
            return v.reshape(shape).contiguous().view(torch.bfloat16)

        parts = pairs_bf16(0, (tp, s, cols))
        acc = parts[0].float()
        for src in range(1, tp):
            acc = acc + parts[src].float()
        pend = acc.bfloat16()
        owned = slice(0, HIDDEN)
        if self.two_hop(tokens):
            width = HIDDEN // tp
            owned = slice(self.rank * width, (self.rank + 1) * width)
            # SUM follows PART; the owner pushes it to every rank but itself,
            # so this rank's own columns come from the replay above
            summed = pairs_bf16(n, (s, cols)).clone()
            summed[:, owned] = pend[:, owned]
            pend = summed
        return AttnView(pend, parts, owned)
