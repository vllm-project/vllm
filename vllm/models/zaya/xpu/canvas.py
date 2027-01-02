# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mask canvas (rows staged after each request's verify rows) and the
draft heads."""

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def canvas_padding_mask(
    is_padding: torch.Tensor | None, buffer: torch.Tensor, num_rows: int
) -> torch.Tensor | None:
    """The forward context's `is_padding` for `num_rows` rows, of which the
    rows past the runner's mask are canvas rows, which are never padding.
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

    def __init__(self, rows: int, mask_token_id: int, max_model_len: int):
        self.rows = rows
        self.mask_token_id = mask_token_id
        self.max_model_len = max_model_len
        self.active = False
        self.num_tokens = 0  # scheduled rows before the canvas
        self.num_reqs = 0
        # Double-forward drafting runs the canvas alone, after the request's newest
        # token, which attends causally; the CCA state is read at the accepted
        # offset rather than its start.
        self.segment_rows = rows
        self.leading_token = False
        self.num_accepted: torch.Tensor | None = None
        self.state_indices: torch.Tensor | None = None
        self.context_lens: torch.Tensor | None = None
        self.query_start_loc: torch.Tensor | None = None
        self.block_table: torch.Tensor | None = None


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
    num_tokens,
    num_reqs,
    mask_token_id,
    ROWS: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BT_BLOCK: tl.constexpr,
    HAS_PADDING: tl.constexpr,
) -> None:
    """Stage scheduled and canvas rows for one decode-only step."""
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
    """Stage a decode-only canvas into persistent graph buffers."""
    num_tokens = input_ids.shape[0]
    num_reqs = block_table.shape[0]
    total = num_tokens + num_reqs * rows
    ids, pos, anchors, context_lens, state = out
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
        num_tokens,
        num_reqs,
        mask_token_id,
        ROWS=rows,
        ROWS_PAD=triton.next_power_of_2(rows),
        BLOCK=64,
        BT_BLOCK=1024,
        HAS_PADDING=has_padding,
        num_warps=4,
    )
    return (
        ids[:total],
        pos[:total],
        context_lens[:num_reqs],
        state[:num_reqs],
    )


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
