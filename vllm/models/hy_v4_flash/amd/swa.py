# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm sparse MLA backends and causal window indexing for HYV4 Flash.

The AITER sparse path reads each row's first `paged_kv_indptr` delta entries
and maps an invalid index to slot 0 rather than skipping it, so every indexer
must pack its live indices to the front of the row, and the builder must count
exactly the live entries of each row.
"""

from typing import Any

import torch
from torch import nn

from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseBackend,
    ROCMAiterMLASparseMetadataBuilder,
)


@triton.jit
def _live_counts_kernel(
    seq_lens_ptr,
    query_start_loc_ptr,
    out_ptr,
    WINDOW: tl.constexpr,
    RATIO: tl.constexpr,
    GROUP_BUDGET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(query_start_loc_ptr + request)
    end = tl.load(query_start_loc_ptr + request + 1)
    mask = start + offsets < end
    seq_len = tl.load(seq_lens_ptr + request)
    logical = seq_len - (end - start) + offsets
    if WINDOW > 0:
        count = tl.minimum(logical + 1, WINDOW)
    else:
        groups = tl.minimum(logical // RATIO, GROUP_BUDGET)
        count = groups * RATIO + logical % RATIO + 1
    count = tl.where((seq_len > 0) & (logical >= 0), count, 0)
    tl.store(out_ptr + start + offsets, count, mask=mask)


def live_counts(
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_tokens: int,
    max_query_len: int,
    window: int,
    ratio: int,
    group_budget: int,
) -> torch.Tensor:
    """Live top-k entries per query token, given its logical position.

    A window row holds `min(pos + 1, window)` entries. A compressed row holds
    up to `group_budget` whole history groups plus the `pos % ratio + 1`
    tokens of its open group, which is `pos + 1` until the budget saturates.
    """
    out = torch.zeros(num_tokens, dtype=torch.int32, device=seq_lens.device)
    num_reqs = query_start_loc.numel() - 1
    if num_tokens == 0 or num_reqs == 0:
        return out
    block = 64
    _live_counts_kernel[(num_reqs, triton.cdiv(max_query_len, block))](
        seq_lens,
        query_start_loc,
        out,
        WINDOW=window,
        RATIO=ratio,
        GROUP_BUDGET=group_budget,
        BLOCK=block,
    )
    return out


class FlashSparseMetadataBuilder(ROCMAiterMLASparseMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        assert layer.topk_buffer_width is not None
        self.topk_tokens = layer.topk_buffer_width
        config = vllm_config.model_config.hf_text_config
        sliding = getattr(layer, "sliding_window", None)
        self.window = int(sliding) if sliding else 0
        self.ratio = config.compressed_indexer_compress_ratio
        self.group_budget = config.compressed_indexer_group_topk - 1
        if self.window:
            assert self.window <= self.topk_tokens
        else:
            assert (self.group_budget + 1) * self.ratio <= self.topk_tokens

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build=fast_build
        )
        cm = common_attn_metadata
        num_reqs = metadata.num_reqs
        num_tokens = int(cm.query_start_loc_cpu[num_reqs].item())
        counts = live_counts(
            cm.seq_lens[:num_reqs],
            cm.query_start_loc[: num_reqs + 1],
            num_tokens,
            cm.max_query_len,
            self.window,
            self.ratio,
            self.group_budget,
        )
        torch.cumsum(counts, dim=0, out=self.paged_kv_indptr[1 : num_tokens + 1])
        tail = self.paged_kv_indptr[num_tokens + 1 :]
        tail.copy_(self.paged_kv_indptr[num_tokens].expand_as(tail))
        return metadata


class FlashSparseBackend(ROCMAiterMLASparseBackend):
    @staticmethod
    def get_builder_cls():
        return FlashSparseMetadataBuilder

    @classmethod
    def supports_pcp(cls):
        return False

    @classmethod
    def supports_dcp(cls):
        return False


class FlashSWABackend(FlashSparseBackend):
    @classmethod
    def supports_sliding_window(cls):
        return True


@triton.jit(do_not_specialize=["num_reqs", "num_actual_tokens"])
def _window_rows_kernel(
    out_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    num_reqs,
    num_actual_tokens,
    out_stride,
    WINDOW: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # One program per token row: find its request, derive its logical
    # position, then write the causal window packed to the front of the row.
    row = tl.program_id(0).to(tl.int64)
    count = tl.sum(tl.zeros((BLOCK_R,), dtype=tl.int64), axis=0)
    for base in range(0, num_reqs, BLOCK_R):
        r = base + tl.arange(0, BLOCK_R)
        inside = r < num_reqs
        ends = tl.load(query_start_loc_ptr + 1 + r, mask=inside, other=0).to(tl.int64)
        count += tl.sum((inside & (ends <= row)).to(tl.int64), axis=0)
    request = tl.minimum(count, num_reqs - 1)
    start = tl.load(query_start_loc_ptr + request).to(tl.int64)
    end = tl.load(query_start_loc_ptr + request + 1).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + request).to(tl.int64)
    logical = seq_len - (end - start) + row - start
    total = tl.load(query_start_loc_ptr + num_reqs).to(tl.int64)
    live = (row < num_actual_tokens) & (row < total)
    position = tl.where(live, logical, -1)
    columns = tl.arange(0, BLOCK_W).to(tl.int64)
    first = tl.maximum(position - WINDOW + 1, 0)
    count = tl.minimum(tl.maximum(position + 1, 0), WINDOW)
    keep = (position >= 0) & (columns < count)
    tl.store(
        out_ptr + row * out_stride + columns,
        tl.where(keep, first + columns, -1).to(tl.int32),
        mask=columns < WIDTH,
    )


class FlashWindowIndexer(nn.Module):
    def __init__(self, window: int, topk_indices_buffer, attention_prefix: str):
        super().__init__()
        self.window = window
        self.attention_prefix = attention_prefix
        # Logical-to-physical remapping uses 128-column tiles.
        width = round_up(window, 128)
        if window < 1 or topk_indices_buffer.shape[1] < width:
            raise ValueError("SWA index width must cover its causal window")
        rows = topk_indices_buffer.shape[0]
        # Reuse the shared scratch storage with a packed, window-sized stride.
        self.topk_indices_buffer = topk_indices_buffer.view(-1)[: rows * width].view(
            rows, width
        )

    def forward(self, hidden_states, q_c, positions, rope=None):
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return output.fill_(-1)
        if not isinstance(metadata, dict):
            raise TypeError("Flash SWA requires per-layer metadata")
        meta: Any = metadata[self.attention_prefix]
        if meta.num_actual_tokens == 0 or meta.seq_lens.numel() == 0:
            return output.fill_(-1)
        num_reqs = meta.query_start_loc.numel() - 1
        _window_rows_kernel[(output.shape[0],)](
            output,
            meta.seq_lens,
            meta.query_start_loc,
            num_reqs,
            meta.num_actual_tokens,
            output.stride(0),
            WINDOW=self.window,
            WIDTH=output.shape[1],
            BLOCK_W=triton.next_power_of_2(output.shape[1]),
            BLOCK_R=min(1024, triton.next_power_of_2(max(num_reqs, 16))),
        )
        return output
