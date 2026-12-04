# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 short convolutions with their state kept in a sliding-window cache.

Each decoder layer owns one `Inkling2ConvState` (Inkling v1's conv state)
holding its four conv streams (K, V, attn-out, mlp-out) packed head-major. K/V
are TP-sharded with the KV heads; the attn-/mlp-output streams are replicated
full-width on every rank.
"""

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling.amd.sconv_swa_attn import (
    InklingConvState,
    InklingSconvMetadata,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheLayerConfig

from .ops.linear import linear_k_groups
from .ops.sconv import short_conv

K_STREAM, V_STREAM, ATTN_STREAM, MLP_STREAM = range(4)


# Conv-state positions each allocation backs beyond the window, as planned:
# the prefix-hit alignment (the LCM of the KV cache groups' block sizes) of
# Inkling 2 Mini on ROCm. `Inkling2ConvStateManager` raises it to a larger one.
CONV_TAIL_MARGIN = 64


class Inkling2ConvStateManager(DFlashSlidingWindowManager):
    """Tail-only allocation (as DFlash context KV) with plain sliding-window
    prefix hits.

    The short convolutions read the cache only for the `sliding_window - 1`
    positions before a step's first token, so a long chunk's earlier tokens
    need no blocks (they write into the null block). Unlike a drafter, a hit
    at `h` reads the positions just before `h`, so hits take the plain
    sliding-window rule (real cached blocks covering `[h - W + 1, h)`), and
    each allocation backs `tail_margin` more positions of its tail so that an
    aligned hit below the end of an earlier prefill finds them. Only chunk
    tails are backed, so the scheduler ends a chunk at a shared-prefix
    junction for its state to be cached there.
    """

    junction_needs_chunk_end = True

    @dataclass(frozen=True, slots=True)
    class Params(DFlashSlidingWindowManager.Params):
        tail_margin: int = 0
        """Positions backed below the window, raised to the prefix-hit
        alignment by the manager. (`extra_retained_tokens` is reset by the KV
        cache planner.)"""

        @property
        def tail_tokens(self) -> int:
            return (
                super(Inkling2ConvStateManager.Params, self).tail_tokens
                + self.tail_margin
            )

    find_longest_cache_hit = SlidingWindowManager.__dict__["find_longest_cache_hit"]
    reachable_block_mask = SlidingWindowManager.__dict__["reachable_block_mask"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, Inkling2ConvStateManager.Params)
        # Hits land on multiples of the alignment: the backed tail must reach
        # back across one, or no hit finds the blocks before it. The alignment
        # (128 tokens for Inkling 2 Small at TP4 on MI355X) is resolved only
        # after the layer config is made, so the tail and each in-flight
        # step's share of the admission bound grow by the difference here.
        extra = self.cache_hit_alignment_tokens - params.tail_margin
        if extra > 0:
            self.tail_tokens += extra
            assert self.max_admission_blocks_per_request is not None
            self.max_admission_blocks_per_request += (
                params.max_in_flight_steps + 1
            ) * cdiv(extra, self.group_block_size)


class Inkling2ConvState(InklingConvState):
    """Inkling v1's conv state with the hidden streams replicated: each rank
    spreads the full hidden width over its local KV heads (the NVIDIA
    state's `replicate_hidden`)."""

    def __init__(self, *, hidden_size: int, **kwargs) -> None:
        # The v1 state divides the hidden width over the KV heads of all ranks.
        tp_size = get_tensor_model_parallel_world_size()
        super().__init__(hidden_size=hidden_size * tp_size, **kwargs)

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        """Back only each chunk's tail (`Inkling2ConvStateManager`).

        As a plain sliding window, every in-flight token held a block of this
        wide state (~3,000 blocks, a quarter of the pool on 2x R9700); the
        tail is a few blocks. The tail keeps one block-size alignment unit
        more, so a prefix hit at the last aligned position below the end of an
        earlier request's prefill (a chat follow-up) still finds its conv
        state. A shared start of different prompts is cached at the junction
        the scheduler ends a chunk at, as for plain sliding window.
        """
        spec = super().get_kv_cache_config(vllm_config).spec
        return Inkling2ConvStateManager.layer_config(
            spec,
            sliding_window=self.sliding_window,
            tail_margin=CONV_TAIL_MARGIN,
            num_speculative_tokens=vllm_config.num_speculative_tokens,
            max_in_flight_steps=vllm_config.max_concurrent_batches,
            num_lookahead_tokens=vllm_config.num_lookahead_tokens,
        )


def conv_metadata(owner: InklingConvState) -> InklingSconvMetadata | None:
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict) or owner.kv_cache.numel() == 0:
        return None
    return cast(InklingSconvMetadata | None, attn_metadata.get(owner.prefix))


class Inkling2ShortConv(nn.Module):
    """Causal depthwise conv (+ residual, scaled) over one conv-state stream.

    Static: `weight` of shape `(dim, 1, W)`. Dynamic: per-token taps
    `static_w (W, dim) + weight_proj(dynamic_input)` per head. The K/V convs
    only hold weights; the attention prologue kernel runs both.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        owner: InklingConvState,
        stream: int,
        *,
        dynamic_input_size: int | None = None,
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.owner = owner
        self.stream = stream
        self.dynamic = dynamic_input_size is not None
        self.tp_rank = get_tensor_model_parallel_rank()
        if dynamic_input_size is not None:
            self.static_w = nn.Parameter(
                torch.empty(kernel_size, dim), requires_grad=False
            )
            self.weight_proj = nn.Parameter(
                torch.empty(num_heads * kernel_size, dynamic_input_size),
                requires_grad=False,
            )
            set_weight_attrs(self.static_w, {"weight_loader": self._load_dim1})
            set_weight_attrs(self.weight_proj, {"weight_loader": self._load_dim0})
        else:
            self.weight = nn.Parameter(
                torch.empty(dim, 1, kernel_size), requires_grad=False
            )
            set_weight_attrs(self.weight, {"weight_loader": self._load_dim0})

    def _load(self, param: nn.Parameter, loaded: torch.Tensor, dim: int) -> None:
        size = param.shape[dim]
        if loaded.shape[dim] != size:
            loaded = loaded.narrow(dim, self.tp_rank * size, size)
        param.data.copy_(loaded)

    def _load_dim0(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        self._load(param, loaded, 0)

    def _load_dim1(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        self._load(param, loaded, 1)

    @property
    def conv_weight(self) -> torch.Tensor:
        """Static `(dim, W)` taps, or `(W, dim)` static part of dynamic taps."""
        return self.static_w if self.dynamic else self.weight.squeeze(1)

    def dynamic_taps(self, x: torch.Tensor) -> torch.Tensor | None:
        """Per-token tap deltas `(T, num_heads * W)` projected from `x`."""
        if not self.dynamic:
            return None
        # Same dispatch as the reference ``linear``: fp32 1024-wide K groups.
        if self.weight_proj.shape[1] >= 2560 and self.weight_proj.shape[0] not in (
            1,
            2,
            4,
        ):
            return linear_k_groups(x.contiguous(), self.weight_proj, x.dtype)
        return nn.functional.linear(x, self.weight_proj)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        addend: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        owner: InklingConvState | None = None,
    ) -> torch.Tensor:
        """Static conv of `x`; with `addend`, returns `(residual + addend)
        + conv(x)` accumulated in fp32 (written to `out` if given). `owner`
        overrides the conv state (a loop pass's)."""
        assert not self.dynamic
        if owner is None:
            owner = self.owner
        m = conv_metadata(owner)
        if m is None:
            # No conv state (profile run): skip the conv, keep the residual sum.
            if addend is not None:
                acc = addend.float() if residual is None else residual + addend.float()
                x = (acc + x.to(addend.dtype).float()).to(addend.dtype)
            return x if out is None else out.copy_(x)
        offset, width = owner.stream_ranges[self.stream]
        return short_conv(
            x,
            self.conv_weight,
            owner.kv_cache,
            positions,
            m.block_table,
            m.seq_idx,
            m.slot_mapping,
            m.query_start,
            offset,
            width,
            addend,
            residual,
            out,
        )
