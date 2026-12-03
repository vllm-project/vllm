# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 short convolutions with their state kept in a sliding-window cache.

Each decoder layer owns one `InklingConvState` (shared with Inkling v1)
holding its four conv streams (K, V, attn-out, mlp-out) packed head-major. K/V
are TP-sharded with the KV heads; the attn-/mlp-output streams are replicated
full-width on every rank (`replicate_hidden=True`).
"""

from typing import cast

import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingConvState,
    InklingSconvBackend,
    InklingSconvMetadata,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionBackend

from .ops.allreduce import Inkling2AllReduceWorkspace, all_reduce_conv_mix
from .ops.conv_mix import conv_mix as fused_conv_mix
from .ops.linear import linear_k_groups, use_bi_k_groups
from .ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm
from .ops.sconv import short_conv
from .ops.seq_parallel import SeqParallel

K_STREAM, V_STREAM, ATTN_STREAM, MLP_STREAM = range(4)


def supports_batch_invariance() -> bool:
    """Inkling2 is batch invariant where validated: A100 (SM80), RTX A5000
    (SM86, the SM80 kernels and K tiles), H100 (SM90) and B200 (SM100)."""
    return any(current_platform.is_device_capability(c) for c in (80, 86, 90, 100))


class Inkling2SconvBackend(InklingSconvBackend):
    """The conv-state cache's metadata; it runs no kernel."""

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return supports_batch_invariance()


class Inkling2ConvState(InklingConvState):
    """`InklingConvState` with Inkling2's batch-invariance support."""

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2SconvBackend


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
        if (
            self.weight_proj.shape[1] >= 2560
            and self.weight_proj.shape[0] not in (1, 2, 4)
        ) or use_bi_k_groups(self.weight_proj):
            return linear_k_groups(x.contiguous(), self.weight_proj, x.dtype)
        if use_sm12x_bf16_ll_gemm(x, self.weight_proj):
            return sm12x_bf16_ll_gemm(x, self.weight_proj)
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
        overrides the conv-state cache (a loop pass after the first)."""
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

    def conv_mix(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor,
        stack: torch.Tensor,
        last: torch.Tensor | None,
        queries: torch.Tensor,
        norm: nn.Module | None,
        addend: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        sp: SeqParallel | None = None,
        halo: int = 0,
        prefix_align: int = 0,
        owner: InklingConvState | None = None,
    ) -> torch.Tensor:
        """Convolve the reduced `x` into `out` like `forward` and return
        the AttnRes mixes of `[*stack, (last +) out]` with `queries`
        through `norm` (the fp32 mixes without it). With `sp`, the hidden
        stream is this rank's token shard, `x` its reduce-scatter (after
        `halo` rows) and the mixes are all-gathered. `owner` overrides the
        conv-state cache (a loop pass after the first)."""
        assert not self.dynamic
        if owner is None:
            owner = self.owner
        m = conv_metadata(owner)
        cache = owner.kv_cache
        if m is None:
            m, cache, align = self._profile_metadata(positions)
            prefix_align = align if sp is not None else 0
        offset, width = owner.stream_ranges[self.stream]
        return fused_conv_mix(
            x,
            self.conv_weight,
            cache,
            positions,
            m.block_table,
            m.seq_idx,
            m.slot_mapping,
            m.query_start,
            offset,
            width,
            out,
            residual,
            addend,
            stack,
            last,
            queries,
            None if norm is None else norm.weight,
            0.0 if norm is None else norm.eps,
            sp=sp,
            halo=halo,
            prefix_align=prefix_align,
        )

    def all_reduce_mix(
        self,
        workspace: Inkling2AllReduceWorkspace,
        positions: torch.Tensor,
        out: torch.Tensor,
        stack: torch.Tensor,
        last: torch.Tensor | None,
        queries: torch.Tensor,
        norm: nn.Module | None,
        x: torch.Tensor | None = None,
        combine: tuple[torch.Tensor, torch.Tensor] | None = None,
        addend: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        two_shot: bool = False,
        owner: InklingConvState | None = None,
    ) -> torch.Tensor:
        """All-reduce this rank's partial sum (`x`, or the MoE `combine`)
        in one or `two_shot`s, convolve it into `out` like `forward`,
        and return the AttnRes mixes of `[*stack, (last +) out]` with
        `queries` through `norm` (the fp32 mixes without it). `owner`
        overrides the conv-state cache."""
        if owner is None:
            owner = self.owner
        m = conv_metadata(owner)
        assert m is not None and not self.dynamic
        offset, width = owner.stream_ranges[self.stream]
        return all_reduce_conv_mix(
            workspace,
            x,
            combine,
            self.conv_weight,
            owner.kv_cache,
            positions,
            m.block_table,
            m.seq_idx,
            m.slot_mapping,
            m.query_start,
            offset,
            width,
            out,
            residual,
            addend,
            stack,
            last,
            queries,
            None if norm is None else norm.weight,
            0.0 if norm is None else norm.eps,
            two_shot=two_shot,
        )

    def _profile_metadata(
        self, positions: torch.Tensor
    ) -> tuple[InklingSconvMetadata, torch.Tensor, int]:
        """Metadata of a batch without conv-state cache slots, a one-block
        cache and a prefix alignment for it."""
        owner = self.owner
        zeros = torch.zeros_like(positions, dtype=torch.int32)
        metadata = InklingSconvMetadata(
            block_table=zeros[:1].view(1, 1),
            slot_mapping=torch.full_like(positions, -1),
            seq_idx=zeros,
            query_start=zeros,
        )
        cache = torch.empty(
            (1, owner.num_kv_heads, owner.block_size, owner.head_size),
            dtype=torch.bfloat16,
            device=positions.device,
        )
        return metadata, cache, owner.block_size
