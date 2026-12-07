# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal window indexing over engine-managed sliding MLA pages."""

from typing import Any

from torch import nn

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.models.hy_v4.nvidia.flashmla_sparse import HYV4FlashMLASparseBackend
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import max_decode_query_len


class FlashSparseBackend(HYV4FlashMLASparseBackend):
    require_uniform_decodes = False

    def _topk_tokens(self, layer: MLAAttention) -> int:
        assert layer.topk_buffer_width is not None
        return layer.topk_buffer_width

    def _fp8_mixed_batch(self) -> bool:
        # The direct paged kernel never gathers evicted SWA history.
        return True

    def get_varlen_cudagraph_max_query_len(self) -> int | None:
        # Both BF16 and mixed FP8 kernels use device per-token request indices.
        return max_decode_query_len(self.vllm_config)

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


@triton.jit(do_not_specialize=["num_requests", "num_tokens"])
def _window_indices_kernel(
    Out,
    Starts,
    SeqLens,
    num_requests,
    num_tokens,
    OUT_ROW,
    WINDOW: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
):
    row = tl.program_id(0)
    lo = 0
    hi = num_requests
    while lo < hi:
        mid = (lo + hi) // 2
        right = tl.load(Starts + mid + 1) <= row
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    request = tl.minimum(lo, num_requests - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    position = tl.load(SeqLens + request) - (end - start) + row - start
    live = (row < num_tokens) & (row < tl.load(Starts + num_requests))
    position = tl.where(live, position, -1)
    column = tl.arange(0, WIDTH_P2)
    index = position - WINDOW + 1 + column
    valid = (position >= 0) & (column < WINDOW) & (index >= 0)
    tl.store(
        Out + row.to(tl.int64) * OUT_ROW + column,
        tl.where(valid, index, -1),
        column < WIDTH,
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
        attn_backends = get_forward_context().attn_backends
        if attn_backends is None:
            return output.fill_(-1)
        if not isinstance(attn_backends, dict):
            raise TypeError("Flash SWA requires per-layer attention backends")
        backend: Any = attn_backends[self.attention_prefix]
        if backend.num_actual_tokens == 0 or backend.seq_lens.numel() == 0:
            return output.fill_(-1)
        num_requests = backend.query_start_loc.numel() - 1
        _window_indices_kernel[(output.shape[0],)](
            output,
            backend.query_start_loc,
            backend.seq_lens,
            num_requests,
            backend.num_actual_tokens,
            output.stride(0),
            self.window,
            output.shape[1],
            triton.next_power_of_2(output.shape[1]),
        )
        return output
