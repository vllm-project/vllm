# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mask canvas (rows staged after each request's verify rows) and the
draft heads."""

import importlib.util
from typing import TYPE_CHECKING

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .common import _LAUNCH_PDL, _PDL

if TYPE_CHECKING:
    from .mixed_graphs import _FullMixedPlan

_HAS_FI_FP8_LINEAR: bool | None = None
_FI_FP8_LINEAR_ARCHS = (100, 103, 107)
_FI_FP8_LINEAR_MIN_M = 129
_FI_FP8_API_CACHE: dict[int, tuple[object, object]] = {}


def _has_fi_fp8_linear() -> bool:
    global _HAS_FI_FP8_LINEAR
    if _HAS_FI_FP8_LINEAR is None:
        try:
            _HAS_FI_FP8_LINEAR = (
                importlib.util.find_spec("flashinfer.prims_ts.gemm.api") is not None
            )
        except ModuleNotFoundError:
            _HAS_FI_FP8_LINEAR = False
    return _HAS_FI_FP8_LINEAR


def _fi_fp8_linear_arch(device: torch.device) -> int | None:
    """Return supported SM10x arch (100, 103, 107) for PrimsTS fp8_linear, else None."""
    if not current_platform.is_cuda() or device.type != "cuda":
        return None
    device_id = 0 if device.index is None else device.index
    cc = current_platform.get_device_capability(device_id=device_id)
    if cc is None:
        return None
    arch = cc.to_int()
    if arch not in _FI_FP8_LINEAR_ARCHS or not _has_fi_fp8_linear():
        return None
    return arch


def _get_fi_fp8_linear(arch: int):
    entry = _FI_FP8_API_CACHE.get(arch)
    if entry is None:
        from flashinfer.prims_ts.gemm.api import fp8_linear
        from flashinfer.prims_ts.gemm.config import PrimsTsGemmConfig

        cfg = PrimsTsGemmConfig(
            arch=arch,
            operand_format="fp8_e4m3",
            output_format="bf16",
            epilogue="linear",
            has_bias=False,
            head_dim=None,
            is_neox=None,
            tile_m=256,
            tile_n=256,
            tile_k=128,
            cluster_shape=(2, 1, 1),
            scheduler="clc_dynamic",
            epilogue_warps=4,
            ab_stages=6,
            use_tma_store=True,
        )
        entry = (fp8_linear, cfg)
        _FI_FP8_API_CACHE[arch] = entry
    return entry


def canvas_padding_mask(
    is_padding: torch.Tensor | None, buffer: torch.Tensor, num_rows: int
) -> torch.Tensor | None:
    """The forward context's `is_padding` for `num_rows` rows, of which the
    rows past the runner's mask are canvas rows, which are never padding.

    The runner's mask covers the scheduled rows only. Consumers such as
    MegaMoE read it for every row they are given, so canvas rows would read
    whatever the runner's persistent mask buffer last held there and could be
    dropped as padding. `buffer` (at least `num_rows` long) keeps a fixed
    address for CUDA graphs.
    """
    if is_padding is None or is_padding.shape[0] >= num_rows:
        return is_padding
    mask = buffer[:num_rows]
    scheduled = is_padding.shape[0]
    mask[:scheduled].copy_(is_padding)
    mask[scheduled:].fill_(False)
    return mask


class ZayaCanvas:
    """The mask canvas of one forward pass, shared by every layer.

    With single-forward drafting, each request's scheduled rows are
    followed by `rows` mask tokens at positions `anchor + 1 ...`. The canvas
    attends to the request's tokens up to its anchor and bidirectionally to
    itself, and continues the anchor's CCA state without changing it. The anchor
    is a decode request's first row (the last verified token) or a prefill
    chunk's last row.
    """

    def __init__(
        self, rows: int, mask_token_id: int, max_model_len: int, max_reqs: int
    ):
        self.rows = rows
        self.mask_token_id = mask_token_id
        self.max_model_len = max_model_len
        self.max_reqs = max_reqs
        self.active = False
        self.num_tokens = 0  # scheduled rows before the canvas
        self.num_reqs = 0
        # Double-forward drafting runs the canvas alone, after the request's newest
        # token, which attends causally; the CCA state is read at the accepted
        # offset rather than its start.
        self.segment_rows = rows
        self.leading_token = False
        self.num_accepted: torch.Tensor | None = None
        self.anchor_positions: torch.Tensor | None = None
        self.state_indices: torch.Tensor | None = None
        self.context_lens: torch.Tensor | None = None
        self.query_start_loc: torch.Tensor | None = None
        self.block_table: torch.Tensor | None = None
        # With decode requests only, each request's scheduled rows and canvas
        # can attend in one pass, packed together (see `_joint_attention`)
        self.packed_rows: torch.Tensor | None = None  # packed row of each row
        self.packed_sources: torch.Tensor | None = None  # row of each packed row
        self.packed_canvas_start: torch.Tensor | None = None
        self.scheduled_query_start_loc: torch.Tensor | None = None
        # Joint attention with unquantized queries: each layer's CCA writes its
        # queries straight into packed order
        self.joint = False
        self.pack_queries = False
        self.packed_queries: torch.Tensor | None = None
        self.packed_query_start_loc: torch.Tensor | None = None
        self.max_packed_rows = 0
        # FA4 split arguments of the joint pass, FA4's plan included: the
        # step's lengths are the same in every layer, so the first layer builds
        # them and the others reuse them (see `_joint_fa4_args`). Reset per step.
        self.fa4_args: dict | None = None
        # Switches (`additional_config`, see `ZayaForCausalLM`)
        self.fa4_plan_once = True
        self.fa4_split_policy = True
        self.trtllm_bf16 = False
        self.trtllm_bf16_max_reqs = 32
        # The step plan of a FULL-graph mixed prefill+decode step
        # (`ZayaMixedGraphs`)
        self.mixed_plan: _FullMixedPlan | None = None


@triton.jit
def _stage_canvas_kernel(
    input_ids_ptr,
    positions_ptr,
    query_start_loc_ptr,
    state_ptr,
    state_stride,
    block_table_ptr,
    block_table_stride,
    draft_block_table_ptr,
    draft_block_table_stride,
    block_table_cols,
    is_padding_in_ptr,
    is_padding_out_ptr,
    ids_ptr,
    pos_ptr,
    anchors_ptr,
    context_lens_ptr,
    draft_state_ptr,
    packed_ptr,
    sources_ptr,
    canvas_start_ptr,
    packed_query_start_loc_ptr,
    num_tokens,
    num_reqs,
    mask_token_id,
    ROWS: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BT_BLOCK: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    PDL: tl.constexpr,
):
    """Decode-only canvas staging: program `p < num_reqs` stages request `p`'s
    scheduled rows, canvas rows and packing; the last program places the
    padding rows after the last request. Writes the values of the torch ops in
    `ZayaForCausalLM._stage_canvas`, `_pack_canvas`, and `canvas_padding_mask`."""
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    p = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    if p < num_reqs:
        start = tl.load(query_start_loc_ptr + p)
        end = tl.load(query_start_loc_ptr + p + 1)
        # The anchor: the request's first row
        anchor = tl.load(
            positions_ptr + tl.minimum(tl.maximum(start, 0), num_tokens - 1)
        )
        tl.store(anchors_ptr + p, anchor)
        tl.store(context_lens_ptr + p, (anchor + 1).to(tl.int32))
        tl.store(draft_state_ptr + p, tl.load(state_ptr + p * state_stride))
        canvas_start = start.to(tl.int64) + ROWS * p
        tl.store(canvas_start_ptr + p, canvas_start)
        tl.store(packed_query_start_loc_ptr + p, canvas_start.to(tl.int32))
        # Scheduled rows: packed after the request's canvas
        for r0 in range(start, end, BLOCK):
            r = r0 + offs
            m = r < end
            tl.store(ids_ptr + r, tl.load(input_ids_ptr + r, mask=m), mask=m)
            tl.store(pos_ptr + r, tl.load(positions_ptr + r, mask=m), mask=m)
            if HAS_PADDING:
                tl.store(
                    is_padding_out_ptr + r,
                    tl.load(is_padding_in_ptr + r, mask=m),
                    mask=m,
                )
            dst = r.to(tl.int64) + ROWS * (p + 1)
            tl.store(packed_ptr + r, dst, mask=m)
            tl.store(sources_ptr + dst, r.to(tl.int64), mask=m)
        # Canvas rows: mask tokens at the positions after the anchor
        c = tl.arange(0, ROWS_PAD)
        mc = c < ROWS
        row = num_tokens + p * ROWS + c
        mask_ids = tl.full([ROWS_PAD], mask_token_id, tl.int32)
        tl.store(ids_ptr + row, mask_ids.to(ids_ptr.dtype.element_ty), mask=mc)
        tl.store(pos_ptr + row, anchor + 1 + c, mask=mc)
        if HAS_PADDING:
            tl.store(
                is_padding_out_ptr + row,
                tl.zeros([ROWS_PAD], dtype=tl.int1),
                mask=mc,
            )
        tl.store(packed_ptr + row, canvas_start + c, mask=mc)
        tl.store(sources_ptr + canvas_start + c, row.to(tl.int64), mask=mc)
        # Kept for double-forward drafting, as the draft block table
        b = tl.arange(0, BT_BLOCK)
        src = block_table_ptr + p.to(tl.int64) * block_table_stride
        dst_bt = draft_block_table_ptr + p.to(tl.int64) * draft_block_table_stride
        for b0 in range(0, block_table_cols, BT_BLOCK):
            mb = b0 + b < block_table_cols
            tl.store(dst_bt + b0 + b, tl.load(src + b0 + b, mask=mb), mask=mb)
    else:
        # Padding rows after the last request keep their places after the canvases
        last = tl.load(query_start_loc_ptr + num_reqs)
        tl.store(
            packed_query_start_loc_ptr + num_reqs,
            (last + ROWS * num_reqs).to(tl.int32),
        )
        for r0 in range(last, num_tokens, BLOCK):
            r = r0 + offs
            m = r < num_tokens
            tl.store(ids_ptr + r, tl.load(input_ids_ptr + r, mask=m), mask=m)
            tl.store(pos_ptr + r, tl.load(positions_ptr + r, mask=m), mask=m)
            if HAS_PADDING:
                tl.store(
                    is_padding_out_ptr + r,
                    tl.load(is_padding_in_ptr + r, mask=m),
                    mask=m,
                )
            dst = r.to(tl.int64) + ROWS * num_reqs
            tl.store(packed_ptr + r, dst, mask=m)
            tl.store(sources_ptr + dst, r.to(tl.int64), mask=m)


def _stage_canvas_decode(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    block_table: torch.Tensor,
    draft_block_table: torch.Tensor,
    out: tuple[torch.Tensor, ...],
    rows: int,
    mask_token_id: int,
    is_padding_in: torch.Tensor | None = None,
    is_padding_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Decode-only canvas staging in one launch (`_stage_canvas_kernel`).

    `out`: persistent buffers for the ids, positions, anchors, context lengths,
    state indices, packed rows, packed sources, packed canvas starts and packed
    query start locations, large enough for any step. Returns them sliced to
    this step, with the first `num_reqs` rows of `draft_block_table` filled
    from `block_table` (`[num_reqs, cols]`)."""
    num_tokens = input_ids.shape[0]
    num_reqs = block_table.shape[0]
    total = num_tokens + num_reqs * rows
    ids, pos, anchors, context_lens, state, packed, sources, canvas_start, pqsl = out
    has_padding = (
        is_padding_in is not None
        and is_padding_out is not None
        and is_padding_in.shape[0] == num_tokens
        and is_padding_in.is_contiguous()
        and is_padding_out.is_contiguous()
    )
    _stage_canvas_kernel[(num_reqs + 1,)](
        input_ids,
        positions,
        query_start_loc,
        state_indices,
        state_indices.stride(0),
        block_table,
        block_table.stride(0),
        draft_block_table,
        draft_block_table.stride(0),
        block_table.shape[1],
        is_padding_in if has_padding else ids,
        is_padding_out if has_padding else ids,
        ids,
        pos,
        anchors,
        context_lens,
        state,
        packed,
        sources,
        canvas_start,
        pqsl,
        num_tokens,
        num_reqs,
        mask_token_id,
        ROWS=rows,
        ROWS_PAD=triton.next_power_of_2(rows),
        BLOCK=64,
        BT_BLOCK=1024,
        HAS_PADDING=has_padding,
        PDL=_PDL,
        num_warps=4,
        **_LAUNCH_PDL,
    )
    return (
        ids[:total],
        pos[:total],
        anchors[:num_reqs],
        context_lens[:num_reqs],
        state[:num_reqs],
        packed[:total],
        sources[:total],
        canvas_start[:num_reqs],
        pqsl[: num_reqs + 1],
    )


# From this many requests the fused Markov chain computes each draft step's
# bias with one FP8 GEMM instead of in its step kernel
# (`Fp8FusedMarkov.gemm_rows`).
MARKOV_GEMM_ROWS = 33


class _Fp8Rows(nn.Module):
    """`x @ weight.T` for a `[N, K]` weight kept as FP8 rows (one scale per
    row) on the platform's FP8 linear kernel, with dynamic per-token FP8
    activations: the layout of `Fp8PtpcOnlineLinearMethod`."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        fp8_max = torch.finfo(current_platform.fp8_dtype()).max
        scale = weight.float().abs().amax(1, keepdim=True).clamp(min=1e-12) / fp8_max
        fp8 = (weight.float() / scale).to(current_platform.fp8_dtype()).contiguous()
        # `[N, K]` FP8 rows and their `[N, 1]` scales
        self.rows = (fp8, scale)
        # The kernel takes the weight column-major as `[K, N]`
        self.weight = nn.Parameter(fp8.t(), requires_grad=False)
        self.weight_scale = nn.Parameter(scale, requires_grad=False)
        self._weight_scale_1d = self.weight_scale.view(-1)
        self._out_dtype = weight.dtype
        self._n, self._k = fp8.shape
        self.input_scale = None
        self.kernel = init_fp8_linear_kernel(
            activation_quant_key=kFp8DynamicTokenSym,
            weight_quant_key=kFp8StaticChannelSym,
            weight_shape=tuple(fp8.shape),
            input_dtype=weight.dtype,
            out_dtype=weight.dtype,
            module_name=self.__class__.__name__,
        )
        self.kernel.process_weights_after_loading(self)
        self._fi_fp8_shape_ok = (
            self._out_dtype == torch.bfloat16
            and (self._k >= 512)
            and (self._k % 128 == 0)
            and (self._n % 128 == 0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fi_fp8_shape_ok and x.dtype == torch.bfloat16 and x.stride(-1) == 1:
            arch = _fi_fp8_linear_arch(x.device)
            if arch is not None:
                orig_shape = x.shape
                x_2d = x if x.ndim == 2 else x.reshape(-1, self._k)
                m = x_2d.shape[0]
                if m >= _FI_FP8_LINEAR_MIN_M:
                    x_q, x_s = ops.scaled_fp8_quant(
                        x_2d.contiguous(), None, use_per_token_if_dynamic=True
                    )
                    fp8_linear, cfg = _get_fi_fp8_linear(arch)
                    out = fp8_linear(
                        x_q,
                        self.rows[0],
                        x_s.view(-1),
                        self._weight_scale_1d,
                        config=cfg,
                    )
                    return out.view(*orig_shape[:-1], self._n)
        return self.kernel.apply_weights(self, x)


class ZayaSingleForwardHead(nn.Module):
    """Draft heads: a vocabulary projection of canvas hidden states and a
    low-rank Markov bias from the previously drafted token."""

    def __init__(self, config: ZayaConfig):
        super().__init__()
        rank = config.single_forward["markov_rank"]
        self.output_weight = nn.Parameter(
            torch.empty(config.vocab_size, config.hidden_size), requires_grad=False
        )
        self.markov_w1 = nn.Parameter(
            torch.empty(config.vocab_size, rank), requires_grad=False
        )
        self.markov_w2 = nn.Parameter(
            torch.empty(rank, config.vocab_size), requires_grad=False
        )

        # FP8 copies (`quantize_fp8`), not submodules: derived state that is
        # never loaded
        self._fp8: tuple[_Fp8Rows, _Fp8Rows] | None = None

    def quantize_fp8(self) -> None:
        """Run the draft projection and the Markov bias on FP8 copies of their
        weights, (re)derived from the loaded ones. On a later load the copies
        are refreshed in place, so captured graphs keep valid tensors."""
        fresh = (_Fp8Rows(self.output_weight.data), _Fp8Rows(self.markov_w2.data.T))
        if self._fp8 is None:
            self._fp8 = fresh
            return
        for old, new in zip(self._fp8, fresh):
            for dst, src in zip(old.rows, new.rows):
                dst.copy_(src)
            old.weight.copy_(new.weight)
            old.weight_scale.copy_(new.weight_scale)

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._fp8 is not None:
            return self._fp8[0](hidden_states)
        return hidden_states @ self.output_weight.T

    def add_markov_bias(
        self, logits: torch.Tensor, token_ids: torch.Tensor
    ) -> torch.Tensor:
        """`logits` plus the Markov bias of the previous tokens `token_ids`."""
        if self._fp8 is not None:
            return logits + self._fp8[1](self.markov_w1[token_ids])
        return torch.addmm(logits, self.markov_w1[token_ids], self.markov_w2)

    def sequential_sampler(self, max_rows: int, device, use_fp64: bool):
        """With FP8 draft heads on CUDA or gfx950: the fused Markov chain (one
        launch per draft step) as the speculator's `sample_sequential`, draw for
        draw the speculator loop's sampling up to 16 rows and the same law
        above. Otherwise None, and the loop runs."""
        if self._fp8 is None:
            return None
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx950

            if not on_gfx950():
                return None
        elif not current_platform.is_cuda():
            return None
        from vllm.models.zaya.nvidia.specialized_decode.sampling.fp8_markov import (
            Fp8FusedMarkov,
            quantize_markov_w1,
        )

        w1 = quantize_markov_w1(self.markov_w1.data, self._fp8[1].kernel.quant_fp8)
        # The FP8 rows the loop's Markov bias multiplies, not a copy
        w2 = self._fp8[1].rows
        vocab, rank = w2[0].shape
        # Vocabulary per program: 512 up to 16 rows, 1024 above. Above 16 rows
        # the draw is two-stage (range masses, then the Gumbel argmax in one
        # range), which takes the per-token noise off the step; from
        # MARKOV_GEMM_ROWS rows each step's bias is one FP8 GEMM.
        chains = [
            Fp8FusedMarkov(
                vocab,
                rank,
                max_rows,
                device,
                use_fp64,
                vb=vb,
                two_stage=vb == 1024,
                gemm_rows=MARKOV_GEMM_ROWS if vb == 1024 else None,
                logits_dtype=self.output_weight.dtype,
                # 17-32 rows: 128 vocabulary entries x 32 requests per tile,
                # the vocabulary as the MMA's M
                tile=(128, 32, True, 4) if vb == 1024 else (64, 16, False, 4),
            )
            for vb in (512, 1024)
        ]

        def sample_sequential(
            base_logits,
            prev,
            idx_mapping,
            pos,
            temperature,
            seeds,
            cache,
            row_mapping,
            tokens,
            inv_scale=None,
        ) -> None:
            num_reqs = base_logits.shape[0]
            chains[num_reqs > 16].run(
                num_reqs,
                prev,
                base_logits,
                w1,
                w2,
                cache,
                row_mapping,
                idx_mapping,
                pos,
                temperature,
                seeds,
                tokens,
                inv_scale,
            )

        return sample_sequential
