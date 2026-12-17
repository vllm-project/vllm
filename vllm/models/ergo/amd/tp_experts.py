# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's tensor-parallel routed experts (no expert parallelism) on AITER's
MXFP4 experts: w1 sharded along the intermediate dim, w2 by its output
(hidden) rows and whole along the intermediate dim.

Each rank runs stage 1 on its intermediate slice and all-gathers the
intermediate (MXFP8 where the experts' activations resolve to MXFP8), then
runs stage 2 at full depth on its hidden rows. The per-expert norm needs each
route's sum of squares over the whole hidden dim: the ranks all-reduce their
fp32 partial sums, normalize and weight their own columns, and all-gather the
routed rows. No routed partial sum crosses ranks. The shared expert takes
the same split: its intermediate is gathered with the routed one, its down
projection runs on this rank's hidden rows whole along K, its sum of squares
joins the routed ones and its normed rows are added to the routed rows before
their gather. The monokernel reads the same tensors (`mono.stages.tpx`).
"""

import itertools
from typing import TYPE_CHECKING

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import covered
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import copy_weight_
from vllm.triton_utils import tl, triton

from .ops.moe import (
    ROUTES,
    relu2_mxfp4_stage1,
    relu2_mxfp4_stage2,
    relu2_route_sort,
    relu2_topk_sort,
    relu2_tp_stage1_mxfp8,
    relu2_tp_stage2_mxfp8,
    tp_stage1_blocker,
    tp_stage2_blocker,
)

if TYPE_CHECKING:
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.tp import (
        TensorParallelExperts,
    )

    from vllm.distributed.device_communicators.rocm_sdma_all_gather import SdmaAllGather

logger = init_logger(__name__)

# Fewest routes whose intermediate is gathered as MXFP8: below, quantizing
# costs more than the FP8 stage 2 saves.
MXFP8_MIN_ROUTES = 512
# CK-Tile block_m of the MXFP8 stage 2.
MXFP8_BLOCK_M = 32
# Fewest tokens whose routed rows are gathered along dim 0 and interleaved by
# one copy; fewer take the last-dim all-gather.
GATHER_DIM0_MIN_TOKENS = 512
# Fewest tokens whose intermediate and routed rows are gathered on the copy
# engines (`SdmaAllGather`), pipelined with the experts in token chunks.
CE_MIN_TOKENS = 3072
# Copy-engine steps from this many tokens run in CE_CHUNKS token chunks, so
# a chunk's copies run under the next chunk's experts; smaller ones run in
# one, where each chunk's host-side submissions cost more than the overlap.
CE_CHUNK_MIN_TOKENS = 6144
CE_CHUNKS = 2


def ce_chunks(num_tokens: int) -> int:
    """The token chunks of a copy-engine step of `num_tokens` tokens."""
    return CE_CHUNKS if num_tokens >= CE_CHUNK_MIN_TOKENS else 1


# columns a program of the route-sum and finalize kernels
COLS = 1024


@triton.jit
def _route_ssq_kernel(rows_ptr, shared_ptr, n_rows, out_ptr, H, BLOCK: tl.constexpr):
    """Sums of squares of the `n_rows` rows of `rows`, then of the rows of
    `shared`, into `out` in that order."""
    row = tl.program_id(0).to(tl.int64)
    first = row < n_rows
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(0, H, BLOCK):
        offs = c + tl.arange(0, BLOCK)
        m = offs < H
        x = tl.load(rows_ptr + row * H + offs, mask=m & first, other=0.0)
        y = tl.load(shared_ptr + (row - n_rows) * H + offs, mask=m & ~first, other=0.0)
        x = x.to(tl.float32) + y.to(tl.float32)
        acc += x * x
    tl.store(out_ptr + row, tl.sum(acc, 0))


@triton.jit
def _finalize_slice_kernel(
    rows_ptr,
    shared_ptr,
    ssq_ptr,
    shared_ssq_ptr,
    scale_ptr,
    shared_scale_ptr,
    tw_ptr,
    ids_ptr,
    out_ptr,
    Hs,
    H,
    col0,
    eps,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """`fused_post_expert_finalize` (each route normed with its expert's
    scale, rounded, weighted, summed over the top-k), rounded, plus the
    shared expert's row normed with its scale and rounded (the FFN boundary's
    shared term, `residual_norm`), on columns `col0 .. col0 + Hs` from the
    whole-row sums of squares."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < Hs
    dt = out_ptr.dtype.element_ty
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(K):
        r = t * K + k
        expert = tl.load(ids_ptr + r).to(tl.int64)
        live = mask & (expert >= 0)
        x = tl.load(rows_ptr + r * Hs + cols, mask=live, other=0.0).to(tl.float32)
        w = tl.load(scale_ptr + expert * H + col0 + cols, mask=live, other=0.0)
        y = x * tl.rsqrt(tl.load(ssq_ptr + r) / H + eps) * w
        acc += y.to(dt).to(tl.float32) * tl.load(tw_ptr + r).to(tl.float32)
    rms = tl.sqrt(tl.load(shared_ssq_ptr + t) / H + eps)
    sh = tl.load(shared_ptr + t * Hs + cols, mask=mask, other=0.0).to(tl.float32)
    sw = tl.load(shared_scale_ptr + col0 + cols, mask=mask, other=0.0)
    term = (sh / rms * sw).to(dt).to(tl.float32)
    out = acc.to(dt).to(tl.float32) + term
    tl.store(out_ptr + t * Hs + cols, out.to(dt), mask=mask)


@triton.jit
def _route_sort_kernel(
    ids_ptr,
    valid_ptr,
    out_ids_ptr,
    out_valid_ptr,
    routes_ptr,
    n_ids,
    n_zero,
    tokens,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Stage 2's top-1 sort from stage 1's top-k sort at the same block size:
    each id `t | k << 24` becomes route `t TOPK + k` (padding: `tokens TOPK |
    1 << 24`), the valid counts carry the route count, and the programs past
    the ids zero the `[routes, w2 rows]` output stage 2 accumulates into."""
    pid = tl.program_id(0)
    n_id_blocks = tl.cdiv(n_ids, BLOCK)
    offs = tl.arange(0, BLOCK)
    if pid < n_id_blocks:
        ii = pid * BLOCK + offs
        m = ii < n_ids
        v = tl.load(ids_ptr + ii, mask=m, other=0)
        t = v & 0xFFFFFF
        r = t * TOPK + ((v >> 24) & 0xFF)
        pad = tokens * TOPK | 1 << 24
        tl.store(out_ids_ptr + ii, tl.where(t < tokens, r, pad), mask=m)
        if pid == 0:
            tl.store(out_valid_ptr, tl.load(valid_ptr))
            tl.store(out_valid_ptr + 1, tokens * TOPK)
    else:
        z = (pid - n_id_blocks).to(tl.int64) * BLOCK + offs
        tl.store(routes_ptr + z, tl.zeros([BLOCK], dtype=tl.int32), mask=z < n_zero)


@triton.jit
def _interleave_kernel(
    src_ptr,
    dst_ptr,
    T,
    dst_stride,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """`dst[t, s * D + c] = src[s, t, c]`: the all-gathered `[tp, T, D]`
    slices into the `[T, tp * D]` output, whole slice rows per program."""
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    s = tl.program_id(1)
    cols = tl.arange(0, BLOCK_D)
    m = (t[:, None] < T) & (cols[None, :] < D)
    x = tl.load(src_ptr + (s * T + t[:, None]).to(tl.int64) * D + cols[None, :], mask=m)
    dst = dst_ptr + t[:, None].to(tl.int64) * dst_stride + s * D + cols[None, :]
    tl.store(dst, x, mask=m)


@triton.jit
def _mxfp8_dequant_kernel(codes_ptr, scales_ptr, out_ptr, K, BLOCK: tl.constexpr):
    """`out[r] = codes[r] * 2^(scales[r] - 127)`: e4m3 codes in 32-wide e8m0
    blocks, exactly in bf16."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(codes_ptr + row * K + cols).to(tl.float8e4nv, bitcast=True)
    e = tl.load(scales_ptr + row * (K // 32) + cols // 32).to(tl.float32) - 127.0
    tl.store(out_ptr + row * K + cols, (q.to(tl.float32) * tl.exp2(e)).to(tl.bfloat16))


class HsplitMxfp4MoEMethod(Mxfp4MoEMethod):
    """MXFP4 experts whose w2 each rank holds as `[E, hidden / tp,
    intermediate]` where the experts kernel is AITER's CK MXFP4 (BF16
    activations), nothing is padded and the TP size divides the hidden size;
    the row-parallel layout otherwise."""

    def __init__(
        self, moe: FusedMoEConfig, activation_key: QuantKey | None = None
    ) -> None:
        super().__init__(moe, activation_key)
        self.w2_output_sharded = (
            self.mxfp4_backend == Mxfp4MoeBackend.AITER_MXFP4_BF16
            and not moe.has_bias
            and not moe.tp_shard_with_padding
            and moe.hidden_dim % moe.moe_parallel_config.tp_size == 0
        )

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        sizes = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )
        self.w2_output_sharded &= sizes == (
            hidden_size,
            intermediate_size_per_partition,
        )
        return sizes

    def _w2_shape(self, hidden_size: int, intermediate_size: int) -> tuple[int, int]:
        if not self.w2_output_sharded:
            return super()._w2_shape(hidden_size, intermediate_size)
        tp_size = self.moe.moe_parallel_config.tp_size
        return hidden_size // tp_size, intermediate_size * tp_size


class ErgoRoutedExperts(RoutedExperts):
    """Ergo's routed experts. Tensor-parallel (no EP) MXFP4 experts take
    `HsplitMxfp4MoEMethod`, and their w2 then loads this rank's hidden rows
    with the whole intermediate."""

    @property
    def w2_output_sharded(self) -> bool:
        return getattr(self.quant_method, "w2_output_sharded", False)

    def _get_quant_method(self, prefix, quant_config, moe_config):
        quant_method = super()._get_quant_method(prefix, quant_config, moe_config)
        parallel = moe_config.moe_parallel_config
        if (
            type(quant_method) is Mxfp4MoEMethod
            and parallel.tp_size > 1
            and not parallel.use_ep
        ):
            quant_method = HsplitMxfp4MoEMethod(
                moe_config, activation_key=quant_method.activation_key
            )
        return quant_method

    def _load_w2(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        if not self.w2_output_sharded or loaded_weight.ndim == 0:
            return super()._load_w2(
                expert_data, shard_dim, loaded_weight, tp_rank, load_full
            )
        dim = self._get_hidden_dim(shard_dim, expert_data.ndim)
        rows = expert_data.shape[dim]
        copy_weight_(expert_data, loaded_weight.narrow(dim, rows * tp_rank, rows))


CeGathers = tuple["SdmaAllGather", "SdmaAllGather", "SdmaAllGather"]
_ONES: dict[torch.device, torch.Tensor] = {}


def _ones(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    """A shared fp32 ones buffer of at least `rows x cols` on `device` (the
    unit route weights the sorts read)."""
    buf = _ONES.get(device)
    if buf is None or buf.numel() < rows * cols:
        buf = _ONES[device] = torch.ones(
            rows * cols, dtype=torch.float32, device=device
        )
    return buf


def copy_engine_gathers(
    max_tokens: int,
    top_k: int,
    inter_slice: int,
    hidden_slice: int,
    shared_slice: int,
    layers: int,
) -> CeGathers | None:
    """SDMA all-gathers of the MXFP8 intermediate (`[routes, I / tp]` codes
    and their e8m0 scales), of the BF16 routed rows (`[tokens, H / tp]`) and
    of the shared expert's MXFP8 intermediate (`[tokens, I_shared / tp]`) for
    the `layers` MoE layers of one model, each running one exchange of each a
    step; None where the copy engines are unusable (all then go over RCCL).
    Collective over TP; the caller closes them."""
    from vllm.distributed.device_communicators.rocm_sdma_all_gather import SdmaAllGather
    from vllm.distributed.pp_transport.copy_engine import CopyEngineUnavailable

    made: list[SdmaAllGather] = []
    try:
        for rows, widths, chunks in (
            (max_tokens * top_k, (inter_slice, inter_slice // 32), CE_CHUNKS),
            (max_tokens, (2 * hidden_slice,), CE_CHUNKS),
            # the shared intermediate: one exchange of the whole step
            (max_tokens, (shared_slice, shared_slice // 32), 1),
        ):
            # Two steps of exchanges: with one step launched while the
            # previous one runs, `begin` re-arms finished exchanges only.
            ring = 2 * layers
            made.append(SdmaAllGather(get_tp_group(), rows, widths, chunks, ring))
    except CopyEngineUnavailable as err:
        logger.warning("Ergo TP experts: all-gathers over RCCL (%s)", err)
        for gather in made:
            gather.close()
        return None
    return made[0], made[1], made[2]


class HsplitExperts:
    """One layer's routed experts on the output-sharded w2, and its shared
    expert on its down projection's hidden rows (`moe.shared_down_proj`):
    writes into `output` the finalized routed rows (each route normed with its
    expert's scale and weighted, summed over the top-k) plus the shared
    expert's normed row, from the shared intermediate this rank's shared up
    projection handed over for the step (`take_shared`)."""

    def __init__(self, moe, experts, mxfp8: bool):
        self.moe, self.experts, self.mxfp8 = moe, experts, mxfp8
        self.routed: RoutedExperts = moe.experts.routed_experts
        routed, self.eps = self.routed, moe.eps
        # the step's shared intermediate, or whether it is on the copy engines
        self.shared_act: torch.Tensor | None = None
        self._shared_pushed = False
        tp = get_tp_group()
        self.tp_size, self.tp_rank = tp.world_size, tp.rank_in_group
        num_experts, hidden_slice, _ = routed.w2_weight.shape
        self.hidden = hidden_slice * self.tp_size
        # Shape stand-ins for AITER's size inference (never read): a
        # row-parallel w2 for stage 1, and for stage 2 a w1 whose packed K is
        # the hidden slice.
        like = torch.empty(1, dtype=torch.uint8, device=routed.w2_weight.device)
        inter_slice = routed.w13_weight.shape[1]
        self._w2_like = like.expand(num_experts, self.hidden, inter_slice // 2)
        self._w1_like = like.expand(num_experts, 1, hidden_slice // 2)
        # unit route weights for the sorts, made before any graph capture
        self._ones = _ones(moe.max_tokens, moe.top_k, routed.w2_weight.device)
        # amd_kernels routes, on the calls their entries serve
        self.mxfp8_stage1 = mxfp8 and ROUTES.on("tp_stage1")  # `_stage1_mxfp8`
        self.landed_stage2 = mxfp8 and ROUTES.on("tp_stage2")  # landed intermediate

    def take_shared(self, act: torch.Tensor) -> None:
        """This step's shared intermediate `act` (`[tokens, I_shared / tp]`):
        on a copy-engine step its gather starts now, ahead of the routing and
        the routed chain; otherwise the chain gathers it with the routed one."""
        num_tokens = act.shape[0]
        mxfp8 = self.mxfp8 and num_tokens * self.routed.top_k >= MXFP8_MIN_ROUTES
        gathers = self._copy_engine_gathers(num_tokens) if mxfp8 else None
        if gathers is None:
            self.shared_act = act
            return
        gathers[2].begin()
        gathers[2].push(0, 0, list(self._quant(act)))
        self._shared_pushed = True

    def __call__(
        self,
        output: torch.Tensor,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> None:
        num_tokens, top_k = topk_ids.shape
        num_routes = num_tokens * top_k
        topk_ids = topk_ids.to(torch.int32)
        ones = self._ones[:num_routes].view(num_tokens, top_k)
        mxfp8 = self.mxfp8 and num_routes >= MXFP8_MIN_ROUTES
        act, self.shared_act = self.shared_act, None
        pushed, self._shared_pushed = self._shared_pushed, False
        gathers = self._copy_engine_gathers(num_tokens) if mxfp8 else None
        assert (gathers is not None) == pushed and pushed == (act is None)
        if gathers is None:
            routes, shared = self._experts(x, topk_ids, ones, mxfp8, act)
            mine = self._finalize(routes, topk_weights, topk_ids, shared)
            self._all_gather(mine, output)
        else:
            self._experts_pipelined(output, x, topk_weights, topk_ids, ones, *gathers)

    def _copy_engine_gathers(self, num_tokens: int) -> CeGathers | None:
        """The SDMA all-gathers for an eager step of `CE_MIN_TOKENS` tokens up
        to their rows without micro-batching; None for RCCL."""
        from vllm.v1.worker.ubatching import dbo_enabled

        if (
            not CE_MIN_TOKENS <= num_tokens <= self.moe.max_tokens
            or dbo_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        return self.moe.ce_gathers

    def _stage1(self, x, topk_ids, ones, srt=None) -> torch.Tensor:
        """`[tokens * top_k, I / tp]` ReLU² rows of this rank's slice (on the
        top-k sort `srt` when given)."""
        w13 = self.routed.w13_weight
        act = relu2_mxfp4_stage1(
            x, w13, self._w2_like, self.experts.quant_config.w1_scale, topk_ids, ones,
            srt=srt,
        )  # fmt: skip
        return act.view(topk_ids.numel(), -1)

    def _stage2(self, act, act_scale, srt, block_m=None) -> torch.Tensor:
        """`[routes, H / tp]`: stage 2 at full depth on this rank's hidden rows
        (`relu2_mxfp4_stage2`)."""
        return relu2_mxfp4_stage2(
            act, act_scale, self._w1_like, self.routed.w2_weight,
            self.experts.quant_config.w2_scale, srt, block_m,
        )  # fmt: skip

    def _stage1_mxfp8(self, x, topk_ids, ones) -> tuple[torch.Tensor, torch.Tensor]:
        """A copy-engine chunk's MXFP8 stage-1 rows of this rank's slice as
        codes and e8m0 (`_quant`'s layout): route `tp_stage1` where it serves
        the call, else AITER's stage 1 + quant. Steps on the RCCL path keep
        AITER's: there the route's per-call cost outweighs its GEMM."""
        w1, w1_scale = self.routed.w13_weight, self.experts.quant_config.w1_scale
        rows, top_k = topk_ids.shape
        if self.mxfp8_stage1 and covered(
            "tp_stage1", tp_stage1_blocker(w1, w1_scale, rows, top_k)
        ):
            return relu2_tp_stage1_mxfp8(x, w1, w1_scale, topk_ids)
        return self._quant(self._stage1(x, topk_ids, ones))

    def _quant(self, act) -> tuple[torch.Tensor, torch.Tensor]:
        """MXFP8 codes and e8m0 scales of `act`'s rows, unswizzled. A 32-wide
        block never crosses a rank's slice: every rank's slices are the codes
        and scales of the whole intermediate."""
        from aiter import dtypes
        from aiter.ops.quant import per_1x32_mx_quant_hip

        codes, scales = per_1x32_mx_quant_hip(
            act, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0, shuffle=False
        )
        return codes.view(torch.uint8), scales.view(torch.uint8)

    def _experts(self, x, topk_ids, ones, mxfp8: bool, shared_act):
        """(`[routes, H / tp]`, the shared expert's `[tokens, H / tp]`): stage 1,
        RCCL all-gathers of the routed and shared intermediates (MXFP8: one, the
        shared rows split to the routed width; bf16: one each, written where
        stage 2 and the shared down read them), stage 2, the shared down
        projection. On bf16 steps stage 2's sort is derived from stage 1's,
        which shares its block size."""
        srt1 = None
        if not mxfp8:
            srt1 = relu2_topk_sort(
                topk_ids, ones, self.routed.w13_weight, self._w2_like, x.dtype
            )
        if mxfp8:
            (codes, sh_codes), (scales, sh_scales) = (
                self._gather_rows(a, b)
                for a, b in zip(
                    self._quant(self._stage1(x, topk_ids, ones)),
                    self._quant(shared_act),
                )
            )
            act, act_scale, block_m = codes, scales, MXFP8_BLOCK_M
            shared = self._shared_rows(sh_codes, sh_scales)
        else:
            tp = get_tp_group()
            act = tp.all_gather(self._stage1(x, topk_ids, ones, srt1), dim=-1)
            act_scale, block_m = None, None
            shared = self._shared_rows(tp.all_gather(shared_act, dim=-1))
        if srt1 is None:
            srt = relu2_route_sort(
                topk_ids, ones, self.routed.w2_weight, x.dtype, None, block_m
            )
        else:
            srt = self._route_sort(srt1, topk_ids.shape[0], x.dtype)
        return self._stage2(act, act_scale, srt, block_m), shared

    def _route_sort(self, srt1, num_tokens: int, dtype) -> tuple:
        """`relu2_route_sort` derived from stage 1's top-k sort `srt1` (same
        block size) in one launch, with its zeroed output."""
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids = srt1
        top_k = self.moe.top_k
        routes = torch.empty(
            num_tokens * top_k, self.routed.w2_weight.shape[1], dtype=dtype,
            device=sorted_ids.device,
        )  # fmt: skip
        ids, valid = torch.empty_like(sorted_ids), torch.empty_like(num_valid_ids)
        n_ids, n_zero, block = sorted_ids.numel(), routes.numel() // 2, 1024
        grid = (triton.cdiv(n_ids, block) + triton.cdiv(n_zero, block),)
        _route_sort_kernel[grid](
            sorted_ids, num_valid_ids, ids, valid, routes.view(torch.int32),
            n_ids, n_zero, num_tokens, TOPK=top_k, BLOCK=block, num_warps=4,
        )  # fmt: skip
        return ids, sorted_weights, sorted_expert_ids, valid, routes

    def _gather_rows(self, a, b):
        """(`a`, `b`) of every rank side by side along the last dim (rank
        order), from one all-gather of `a` with `b`'s rows split to its width
        appended."""
        w, rows, tokens = a.shape[1], a.shape[0], b.shape[0]
        g = get_tp_group().all_gather(torch.cat([a, b.reshape(-1, w)]), dim=-1)
        split = g[rows:].view(tokens, b.shape[1] // w, self.tp_size, w)
        return g[:rows], split.transpose(1, 2).reshape(tokens, -1)

    def _shared_rows(self, act, scales=None) -> torch.Tensor:
        """`[tokens, H / tp]`: the shared expert's down projection on this
        rank's hidden rows of the whole intermediate `act` (bf16, or MXFP8
        codes with their e8m0 `scales`)."""
        if scales is not None:
            codes, (tokens, k) = act, act.shape
            act = codes.new_empty(tokens, k, dtype=torch.bfloat16)
            _mxfp8_dequant_kernel[(tokens, k // COLS)](
                codes, scales, act, k, BLOCK=COLS, num_warps=4
            )
        return self.moe.shared_down_proj(act)[0]

    def _experts_pipelined(
        self,
        output,
        x,
        topk_weights,
        topk_ids,
        ones,
        inter_gather,
        out_gather,
        shared_gather,
    ) -> None:
        """The routed rows into `output` with the MXFP8 intermediate and the
        routed rows gathered on the copy engines. Stage 1 by token chunk, each
        chunk's intermediate pushed as it lands, so its copies run under the
        next chunk's stage 1 and the previous chunk's stage 2; then per chunk
        the sort (routing only, while the copies are in flight), the gather,
        stage 2 (with route `tp_stage2`: a wait for the chunk's arrival and
        stage 2 on every rank's intermediate where it landed), and the
        finalize of this rank's columns with the shared rows, pushed in turn;
        last every chunk's rows gathered into `output`. The shared down
        projection runs after stage 1, while the first chunk's copies land, on
        the shared intermediate `take_shared` pushed. Each push follows an
        all-reduce of the sums that every rank enters after its previous
        gathers from, or reads of, the same buffer."""
        num_tokens, top_k = topk_ids.shape
        n_chunks = ce_chunks(num_tokens)
        bounds = [num_tokens * c // n_chunks for c in range(n_chunks + 1)]
        chunks = list(itertools.pairwise(bounds))
        inter_gather.begin()
        out_gather.begin()
        for c, (t0, t1) in enumerate(chunks):
            inter_gather.push(
                c,
                t0 * top_k,
                self._stage1_mxfp8(x[t0:t1], topk_ids[t0:t1], ones[t0:t1]),
            )
        shared = self._shared_rows(*shared_gather.gather(0, 0, num_tokens))
        w2, w2_scale = self.routed.w2_weight, self.experts.quant_config.w2_scale
        for c, (t0, t1) in enumerate(chunks):
            ids = topk_ids[t0:t1]
            landed = None
            if self.landed_stage2:
                landed = [
                    slot[:, t0 * top_k : t1 * top_k] for slot in inter_gather.slots
                ]
                if not covered(
                    "tp_stage2", tp_stage2_blocker(*landed, w2, w2_scale, ids)
                ):
                    landed = None
            if landed is not None:
                inter_gather.wait(c)
                routes = relu2_tp_stage2_mxfp8(*landed, w2, w2_scale, ids)
            else:
                srt = relu2_route_sort(
                    ids, ones[t0:t1], w2, x.dtype, None, MXFP8_BLOCK_M
                )
                codes, scales = inter_gather.gather(c, t0 * top_k, (t1 - t0) * top_k)
                routes = self._stage2(codes, scales, srt, MXFP8_BLOCK_M)
            mine = self._finalize(
                routes, topk_weights[t0:t1], topk_ids[t0:t1], shared[t0:t1]
            )
            out_gather.push(c, t0, [mine])
        rows = output.view(torch.uint8)
        for c, (t0, t1) in enumerate(chunks):
            out_gather.gather(c, t0, t1 - t0, [rows[t0:t1]])

    def _finalize(self, routes, topk_weights, topk_ids, shared) -> torch.Tensor:
        """`[tokens, H / tp]`: this rank's columns of the finalized routed rows
        plus the shared expert's normed rows `shared` (its columns, as the FFN
        boundary adds them), from each route's and each shared row's sum of
        squares over the whole hidden dim: one all-reduce of the sums."""
        num_tokens, top_k = topk_ids.shape
        num_routes, hidden_slice = routes.shape
        n = num_routes + num_tokens
        # padded to whole 16-byte granules, which the custom all-reduce takes
        ssq = routes.new_empty(-(-n // 4) * 4, dtype=torch.float32)
        _route_ssq_kernel[(n,)](
            routes, shared, num_routes, ssq, hidden_slice, BLOCK=COLS, num_warps=4
        )
        ssq = get_tp_group().all_reduce(ssq)
        mine = routes.new_empty(num_tokens, hidden_slice)
        _finalize_slice_kernel[(num_tokens, triton.cdiv(hidden_slice, COLS))](
            routes, shared, ssq, ssq[num_routes:], self.routed.expert_output_norm_scale,
            self.moe.shared_expert_output_norm.scale, topk_weights.contiguous(),
            topk_ids, mine, hidden_slice, self.hidden, self.tp_rank * hidden_slice,
            self.eps, K=top_k, BLOCK=COLS, num_warps=4,
        )  # fmt: skip
        return mine

    def _all_gather(self, mine, output) -> None:
        """Every rank's columns `mine` into `output`, over RCCL."""
        tp = get_tp_group()
        num_tokens, hidden_slice = mine.shape
        if num_tokens >= GATHER_DIM0_MIN_TOKENS:
            _interleave_kernel[(triton.cdiv(num_tokens, 8), self.tp_size)](
                tp.all_gather(mine, dim=0), output, num_tokens, output.stride(0),
                D=hidden_slice, BLOCK_T=8, BLOCK_D=triton.next_power_of_2(hidden_slice),
                num_warps=4,
            )  # fmt: skip
        else:
            output.copy_(tp.all_gather(mine, dim=-1))


# One fused-launch engine per device, shared by the layers (its IPC pool and
# control words are collective to create).
_tp_fused_engine: dict[torch.device, "TensorParallelExperts"] = {}
# Whether the next poll reads the state as of now (a wait): the first poll, and
# the first after a graph capture (whose warm-up calls ran no poll).
_tp_fused_sync_poll = True
# Steps back the polls read: async scheduling keeps one step in flight, so the
# copy started two steps earlier has landed and the read needs no host sync.
TP_FUSED_POLL_LAG = 2


def _tp_fused_kw(moe) -> dict:
    """The fused launch's group and shape arguments for `moe`'s layer."""
    tp = get_tp_group()
    w13 = moe.experts.routed_experts.w13_weight
    return dict(
        rank=tp.rank_in_group,
        world=tp.world_size,
        group=tp.cpu_group,
        device=moe.router_bias.device,
        hidden=moe.gate.weight.shape[1],
        inter=w13.shape[1] * tp.world_size,
        top_k=moe.top_k,
    )


def tp_fused_package_reason() -> str | None:
    """Why the installed `amd_kernels` cannot run route `tp_fused`, or None: an
    entry it calls (`akr_glue._ENTRIES`), or a router without the expert sort."""
    import inspect

    from .akr_glue import _ENTRIES, _missing

    if missing := _missing(_ENTRIES["moe_router"] + _ENTRIES["tp_fused"]):
        return f"amd_kernels has no {missing}"
    from amd_kernels.moe import prepare_expert_routing

    if "sort" not in inspect.signature(prepare_expert_routing).parameters:
        return "amd_kernels' expert routing cannot skip the sort"
    return None


def _tp_fused_reason(moe) -> str | None:
    """Why route `tp_fused` cannot serve this model, or None. Every rank decides
    alike (config and group facts only)."""
    from vllm.distributed.parallel_state import in_the_same_node_as

    if reason := tp_fused_package_reason():
        return reason
    if not moe.mxfp8_activations:
        return "the routed activations resolve to BF16, not MXFP8"
    if not all(in_the_same_node_as(get_tp_group().cpu_group, source_rank=0)):
        return "the TP group spans nodes"
    from amd_kernels.moe import relu2_norm_tensor_parallel_blocker

    kw = _tp_fused_kw(moe)
    return relu2_norm_tensor_parallel_blocker(
        kw.pop("rank"), kw.pop("world"), kw.pop("group"), kw.pop("device"), **kw
    )


class TpFusedExperts:
    """Route `tp_fused`: one layer's routed experts and shared term on
    amd-kernels' tensor-parallel fused launch, at the step sizes its blocker
    takes. The router gives MXFP8 rows and the global top-k (no sort); the sort
    launch and the fused launch then leave every rank holding the whole rows
    (routed plus the shared expert's normed rows)."""

    def __init__(self, moe, experts, routing, engine) -> None:
        self.moe, self.routing, self.engine = moe, routing, engine
        routed = moe.experts.routed_experts
        qc = experts.quant_config
        u8 = torch.uint8
        self.w = (routed.w13_weight.view(u8), qc.w1_scale.view(u8),
                  routed.w2_weight.view(u8), qc.w2_scale.view(u8))  # fmt: skip
        self.norm_scale = routed.expert_output_norm_scale
        self.shared_scale = moe.shared_expert_output_norm.scale
        self._serves: dict[int, bool] = {}

    @classmethod
    def prepare(cls, moe, experts) -> "TpFusedExperts | None":
        global _tp_fused_sync_poll
        if not ROUTES.on("tp_fused"):
            return None
        if reason := _tp_fused_reason(moe):
            ROUTES.fail("tp_fused", reason)
            return None
        from amd_kernels.moe import (
            prepare_expert_routing,
            prepare_relu2_norm_tensor_parallel,
        )

        routing = prepare_expert_routing(
            moe.gate.weight.data,
            moe.router_bias.data,
            moe.top_k,
            float(moe.routed_scaling_factor),
            expert_offset=0,
            sort=False,
        )
        if isinstance(routing, str):
            ROUTES.fail("tp_fused", routing)
            return None
        dev = moe.router_bias.device
        first = dev not in _tp_fused_engine
        if first:
            # collective: every rank creates it at its first MoE layer
            kw = _tp_fused_kw(moe)
            engine = prepare_relu2_norm_tensor_parallel(
                kw.pop("rank"), kw.pop("world"), kw.pop("group"), kw.pop("device"), **kw
            )
            if isinstance(engine, str):
                ROUTES.fail("tp_fused", engine)
                return None
            _tp_fused_engine[dev] = engine
            _tp_fused_sync_poll = True
        self = cls(moe, experts, routing, _tp_fused_engine[dev])
        if first:
            self.engine.warm_up(
                *self.w, self.norm_scale, shared_scale=self.shared_scale
            )
            logger.info("Ergo TP fused experts: route tp_fused on")
        return self

    def serves(self, x: torch.Tensor) -> bool:
        """Whether the fused launch takes a step of `x`'s rows (the library's
        measured row ranges); the same on every rank."""
        rows = x.shape[0]
        if (served := self._serves.get(rows)) is None:
            from amd_kernels.moe import relu2_norm_tensor_parallel_blocker

            kw = _tp_fused_kw(self.moe)
            reason = relu2_norm_tensor_parallel_blocker(
                kw.pop("rank"), kw.pop("world"), kw.pop("group"), kw.pop("device"),
                rows=rows, **kw,
            )  # fmt: skip
            served = self._serves[rows] = reason is None
        return served

    def __call__(self, x: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        global _tp_fused_sync_poll
        _tp_fused_sync_poll |= torch.cuda.is_current_stream_capturing()
        r = self.routing(x.contiguous())
        out = self.engine(
            r.codes, r.scales, *self.w, r.topk_weights, r.topk_ids, self.norm_scale,
            self.moe.eps, shared=shared, shared_scale=self.shared_scale,
        )  # fmt: skip
        return out


def poll_tp_fused() -> None:
    """Fail-stop when a rank's fused launch set its sticky error (a wait for a
    peer passed its deadline, or the ranks' routing differed). The launches
    record it as the group's error on every rank at the same call, and every
    rank reads that state `TP_FUSED_POLL_LAG` steps back, at the same point of
    its stream: all ranks stop at the same step, so none is left in a
    collective a stopped rank never joins. Graph replays never reach Python, so
    the model state polls this every step on every rank; the first poll and the
    first after a graph capture read the state as of now (a wait), so a startup
    failure stops the server before a step's output."""
    global _tp_fused_sync_poll
    if torch.cuda.is_current_stream_capturing():
        return
    wait, _tp_fused_sync_poll = _tp_fused_sync_poll, False
    for engine in _tp_fused_engine.values():
        err = engine.poll_errors(lag=0 if wait else TP_FUSED_POLL_LAG)
        if engine.poll_stalls:
            logger.warning_once(
                "Ergo TP fused experts: the error poll waited for the GPU; the "
                "host runs more than %d steps ahead",
                TP_FUSED_POLL_LAG,
            )
        if err & engine.PEER_ERROR:
            raise RuntimeError(
                f"Ergo TP fused experts: rank {engine.rank} error word {err} "
                "(a wait for a peer rank timed out, or the ranks' routing differed)"
            )
