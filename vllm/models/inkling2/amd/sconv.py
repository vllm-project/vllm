# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 short convolutions with their state kept in a sliding-window cache.

Each decoder layer owns one `Inkling2ConvState` (Inkling v1's conv state)
holding its four conv streams (K, V, attn-out, mlp-out) packed head-major. K/V
are TP-sharded with the KV heads; the attn-/mlp-output streams are replicated
full-width on every rank.
"""

from collections.abc import Sequence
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
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheLayerConfig, ManagerConfig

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
    aligned hit below the end of an earlier prefill finds them. It also backs
    the blocks a hit at a request's (aligned) shared-prefix junction reads, so
    prompts sharing only their start reuse it as with plain sliding window.
    """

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

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        tails = super().max_admission_blocks(
            config, block_size, max_in_flight_tokens, max_model_len
        )
        assert tails is not None
        assert isinstance(config.params, Inkling2ConvStateManager.Params)
        return tails + cdiv(config.params.sliding_window - 1, block_size)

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
        self._junction_need = cdiv(params.sliding_window - 1, self.block_size)
        # req_id -> blocks a hit at its shared-prefix junction reads.
        self._junction_blocks: dict[str, range] = {}

    def note_shared_prefix_boundary(self, request_id: str, boundary: int) -> None:
        align = self.cache_hit_alignment_tokens
        end = boundary // align * align // self.block_size
        self._junction_blocks[request_id] = range(
            max(end - self._junction_need, 0), end
        )

    def _null_junction_blocks(
        self, request_id: str, start: int, num_tokens: int, num_tokens_main_model: int
    ) -> range:
        """Junction blocks from `start` on that the tail leaves null."""
        junction = self._junction_blocks.get(request_id, range(0))
        end = min(
            junction.stop,
            self._num_unbacked_leading_blocks(num_tokens_main_model),
            cdiv(num_tokens, self.block_size),
        )
        return range(max(junction.start, start), end)

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        num_blocks = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
            prefill_end,
        )
        start = len(self.req_to_blocks.get(request_id, ()))
        if request_id not in self.num_cached_block:
            start += len(new_computed_blocks)
            # The window below an external load's end, backed with the load.
            skipped = self.get_num_skipped_tokens(total_computed_tokens)
            load_tail = range(
                max(start, skipped // self.block_size),
                min(
                    cdiv(total_computed_tokens, self.block_size),
                    self._num_unbacked_leading_blocks(num_tokens_main_model),
                ),
            )
            num_blocks += len(load_tail)
        junction = self._null_junction_blocks(
            request_id, start, num_tokens, num_tokens_main_model
        )
        return num_blocks + len(junction)

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        # The step's first token reads the conv state just before the load's
        # end, so back (and load) the tail there, not below the step's end.
        super().allocate_external_computed_blocks(
            request_id,
            num_local_computed_tokens,
            num_external_computed_tokens,
            record_for_zeroing,
            num_local_computed_tokens + num_external_computed_tokens,
        )

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        req_blocks = self.req_to_blocks[request_id]
        start = len(req_blocks)
        # The new block-table entries lead the returned list.
        new_blocks = super().allocate_new_blocks(
            request_id, num_tokens, num_tokens_main_model
        )
        junction = self._null_junction_blocks(
            request_id, start, num_tokens, num_tokens_main_model
        )
        for i, block in zip(junction, self.block_pool.get_new_blocks(len(junction))):
            req_blocks[i] = new_blocks[i - start] = block
            if self._record_new_block_ids:
                self.new_block_ids.append(block.block_id)
        return new_blocks

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._junction_blocks.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)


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
        state, and so does a hit at a shared-prefix junction.
        """
        spec = super().get_kv_cache_config(vllm_config).spec
        # One launch writes the current tokens' conv inputs and reads the
        # earlier ones (see `ops/sconv.py`): no hits on blocks other requests
        # fill in the same step.
        return Inkling2ConvStateManager.layer_config(
            spec,
            sliding_window=self.sliding_window,
            same_step_hits=False,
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
