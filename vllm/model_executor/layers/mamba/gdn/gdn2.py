# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaNet-2 on packed, projected tokens (arXiv:2605.22791)."""

from functools import cache

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateShapeCalculator,
    create_conv_temporal_state_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MambaSpec


@cache
def _fla_chunk_ops():
    try:
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    except ImportError as exc:
        raise ImportError("Chunked GDN-2 needs fla-core==0.6.0") from exc
    return chunk_gdn2_fwd, l2norm_fwd


@triton.jit
def _gdn2_scan(
    Q,
    K,
    V,
    G,
    B,
    W,
    State,
    Starts,
    Slots,
    HasState,
    Out,
    page_stride,
    slot_stride,
    q_stride,
    k_stride,
    v_stride,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    NORMALIZE: tl.constexpr,
    NULL_SLOT: tl.constexpr,
):
    # One program owns a disjoint set of value columns for this request/head.
    # The entire key dimension must fit so neither reduction needs atomics.
    row = tl.program_id(0) // tl.cdiv(DV, BV)
    seq, head = row // H, row % H
    start = tl.load(Starts + seq)
    end = tl.load(Starts + seq + 1)
    slot = tl.load(Slots + seq * slot_stride).to(tl.int64)
    if (start == end) | (slot <= NULL_SLOT):
        return

    i = tl.arange(0, BK)
    j = (tl.program_id(0) % tl.cdiv(DV, BV)) * BV + tl.arange(0, BV)
    valid = (i[:, None] < DK) & (j[None, :] < DV)
    page = State + slot * page_stride + head * DK * DV
    addr = page + i[:, None] * DV + j[None, :]
    read = valid
    if HasState is not None:
        read = valid & tl.load(HasState + seq)
    state = tl.load(addr, mask=read, other=0.0).to(tl.float32)
    for t in range(start, end):
        ki = head * DK + i
        vj = head * DV + j
        q = tl.load(Q + t * q_stride + ki, i < DK, 0.0).to(tl.float32)
        k = tl.load(K + t * k_stride + ki, i < DK, 0.0).to(tl.float32)
        v = tl.load(V + t * v_stride + vj, j < DV, 0.0).to(tl.float32)
        g = tl.load(G + t * H * DK + ki, i < DK, 0.0).to(tl.float32)
        b = tl.load(B + t * H * DK + ki, i < DK, 0.0).to(tl.float32)
        w = tl.load(W + t * H * DV + vj, j < DV, 0.0).to(tl.float32)
        if NORMALIZE:
            q = q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
        state *= tl.exp(g)[:, None]
        erased = tl.sum((b * k)[:, None] * state, 0)
        state += k[:, None] * (w * v - erased)[None, :]
        y = tl.sum((q * SCALE)[:, None] * state, 0)
        tl.store(Out + t * H * DV + vj, y, j < DV)
    tl.store(addr, state, valid)


@PluggableLayer.register("gated_delta_net_2_attention")
class GatedDeltaNet2Attention(PluggableLayer, MambaBase):
    """Forward-only GPU layer with rank-local heads and a [H, K, V] cache.

    Pass projected [tokens, heads, channels] tensors in FLA order. The caller
    supplies activated gates: natural log decay g and erase b on K, write w
    on V. With conv_kernel_size=0, Q/K/V are already convolution outputs.
    Optional L2 normalization follows the convolution. Output is [T, H, V].

    By default one fused scan handles all requests. A positive chunk_threshold
    opts into fla-core 0.6.0 when the longest prefill reaches that many
    tokens (mean length if the runner omits host offsets). It needs the Triton
    GDN backend's packed 64-token chunk indices.
    """

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        value_dim: int,
        vllm_config: VllmConfig,
        prefix: str,
        dtype: torch.dtype,
        conv_kernel_size: int = 0,
        normalize_qk: bool = False,
        chunk_threshold: int | None = None,
    ) -> None:
        super().__init__()
        if num_heads < 1 or not 1 <= key_dim <= 256 or value_dim < 1:
            raise ValueError("GDN-2 requires positive dimensions and K <= 256")
        if conv_kernel_size and not 2 <= conv_kernel_size <= 7:
            raise ValueError("conv_kernel_size must be 0 or in [2, 7]")
        self.prefix = prefix
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.normalize_qk = normalize_qk
        if chunk_threshold is not None:
            if chunk_threshold < 1:
                raise ValueError("chunk_threshold must be positive")
            extra = vllm_config.additional_config
            if (
                not isinstance(extra, dict)
                or extra.get("gdn_prefill_backend") != "triton"
            ):
                raise ValueError("Set gdn_prefill_backend to triton for chunked GDN-2")
        self.chunk_threshold = chunk_threshold
        self.conv_kernel_size = conv_kernel_size
        self.dtype = dtype
        self.channels = num_heads * (2 * key_dim + value_dim)
        self.conv1d: nn.Conv1d | None = None
        if conv_kernel_size:
            if self.channels * (conv_kernel_size - 1) * dtype.itemsize % 4:
                raise ValueError("The convolution state must align the FP32 state")
            self.conv1d = nn.Conv1d(
                self.channels,
                self.channels,
                kernel_size=conv_kernel_size,
                groups=self.channels,
                bias=False,
                dtype=dtype,
            )
        layers = vllm_config.compilation_config.static_forward_context
        if prefix in layers:
            raise ValueError(f"Duplicate layer name: {prefix}")
        layers[prefix] = self

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        state = (self.num_heads, self.key_dim, self.value_dim)
        if self.conv1d is None:
            return (state,)
        conv, _ = MambaStateShapeCalculator.gated_delta_net_state_shape(
            1,
            self.num_heads,
            self.num_heads,
            self.key_dim,
            self.value_dim,
            self.conv_kernel_size,
        )
        return conv, state

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        if self.conv1d is None:
            return (torch.float32,)
        return self.dtype, torch.float32

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        spec = super().get_kv_cache_spec(vllm_config)
        if self.conv1d is None:
            return spec
        k = self.num_heads * self.key_dim
        v = self.num_heads * self.value_dim
        return create_conv_temporal_state_spec(spec, {"q": k, "k": k, "v": v})

    def _should_chunk(
        self, m: GDNAttentionMetadata, offsets_cpu: torch.Tensor | None
    ) -> bool:
        threshold = self.chunk_threshold
        if (
            threshold is None
            or not m.num_prefills
            or m.num_prefill_tokens < threshold
            or envs.VLLM_BATCH_INVARIANT
        ):
            return False
        # scatter_states requires every FP32 state row to be 16-byte aligned.
        state = self.kv_cache[-1]
        if state.storage_offset() % 4 or state.stride(0) % 4:
            return False
        # The longest recurrence determines the tail. Only inspect host offsets
        # when the batch totals alone cannot determine the answer.
        if m.num_prefill_tokens >= threshold * m.num_prefills:
            return True
        if offsets_cpu is None:
            return False
        assert offsets_cpu.device.type == "cpu"
        starts = offsets_cpu[m.num_decodes : m.num_decodes + m.num_prefills + 1]
        return int(starts.diff().max()) >= threshold

    def _convolve(
        self,
        x: torch.Tensor,
        m: GDNAttentionMetadata,
        slots: torch.Tensor,
        starts: torch.Tensor,
    ) -> torch.Tensor:
        assert self.conv1d is not None
        state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            state = state.transpose(-1, -2)
        weight = self.conv1d.weight.squeeze(1)
        # In batch-invariant mode the precomputed convolution schedule
        # excludes the leading single-token decodes.
        split = m.convolve_decodes_separately
        n = m.num_decode_tokens if split else 0
        decoded = None
        if not m.num_prefills or split:
            size = n if split else x.size(0)
            # A cast to the cache dtype can leave the original x unchanged.
            decoded = causal_conv1d_update(
                x[:size],
                state,
                weight,
                activation="silu",
                conv_state_indices=slots[: m.num_decodes] if split else slots,
                query_start_loc=starts[: m.num_decodes + 1] if split else starts,
                max_query_len=1,
            )
            if not m.num_prefills:
                return decoded
        assert m.has_initial_state is not None
        offset = m.num_decodes if split else 0
        prefill = causal_conv1d_fn(
            x[n:].T,
            weight,
            None,
            activation="silu",
            conv_states=state,
            has_initial_state=m.has_initial_state[offset:],
            cache_indices=slots[offset:],
            query_start_loc=m.prefill_query_start_loc if split else starts,
            metadata=m,
        ).T
        return torch.cat((decoded, prefill)) if decoded is not None else prefill

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        b: torch.Tensor,
        w: torch.Tensor,
    ) -> torch.Tensor:
        t = q.size(0)
        keys = (t, self.num_heads, self.key_dim)
        values = (t, self.num_heads, self.value_dim)
        if any(x.shape != keys for x in (q, k, g, b)) or any(
            x.shape != values for x in (v, w)
        ):
            raise ValueError(f"Expected q/k/g/b {keys} and v/w {values}")
        out = v.new_zeros(values)
        self._forward(q, k, v, g, b, w, out)
        return out

    @eager_break_during_capture
    def _forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        b: torch.Tensor,
        w: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        ctx = get_forward_context()
        metadata = ctx.attn_metadata
        if metadata is None:
            return
        assert isinstance(metadata, dict)
        m = metadata.get(self.prefix)
        if m is None:  # profiling
            return
        assert isinstance(m, GDNAttentionMetadata)
        if (
            m.num_spec_decodes
            or m.spec_sequence_masks is not None
            or m.checkpoint is not None
            or m.write_pos_d is not None
        ):
            raise NotImplementedError(
                "GDN-2 does not support speculative, ReplaySSM or checkpoint batches"
            )
        starts = m.non_spec_query_start_loc
        slots = m.non_spec_state_indices_tensor
        assert starts is not None and slots is not None
        if not m.num_actual_tokens:
            return
        h, dk, dv = self.num_heads, self.key_dim, self.value_dim
        chunk = self._should_chunk(m, ctx.query_start_loc_cpu)
        if chunk:
            if m.chunk_indices is None or m.prefill_query_start_loc is None:
                raise ValueError("Missing Triton GDN prefill metadata")
            _fla_chunk_ops()  # Fail before mutating the convolution state.
        if self.conv1d is not None:
            x = torch.cat([a[: m.num_actual_tokens].flatten(1) for a in (q, k, v)], -1)
            x = self._convolve(x, m, slots, starts)
            q, k, v = x.split((h * dk, h * dk, h * dv), -1)
        else:
            q, k, v = (x.contiguous() for x in (q, k, v))
        state = self.kv_cache[-1]
        if chunk:
            self._chunk_prefill(q, k, v, g, b, w, m, slots, out)
            if not m.num_decodes:
                return
            slots = slots[: m.num_decodes]
        bv, warps = 32, 4
        # Keep decode reductions identical whether or not prefills share the batch.
        # Only pure prefills may change the reduction tree for higher occupancy.
        if (
            m.num_prefills
            and not m.num_decodes
            and dk == 128
            and not envs.VLLM_BATCH_INVARIANT
        ):
            bv, warps = (8, 1) if slots.numel() == 1 else (32, 2)
        _gdn2_scan[(triton.cdiv(dv, bv) * slots.numel() * h,)](
            q,
            k,
            v,
            g.contiguous(),
            b.contiguous(),
            w.contiguous(),
            state,
            starts,
            slots,
            m.has_initial_state.contiguous()
            if m.has_initial_state is not None
            else None,
            out,
            state.stride(0),
            slots.stride(0),
            q.stride(0),
            k.stride(0),
            v.stride(0),
            h,
            dk,
            dv,
            triton.next_power_of_2(dk),
            bv,
            dk**-0.5,
            self.normalize_qk,
            NULL_BLOCK_ID,
            num_warps=warps,
        )

    def _chunk_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        b: torch.Tensor,
        w: torch.Tensor,
        m: GDNAttentionMetadata,
        slots: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        # The autograd wrapper rebuilds chunk indices with a host sync.
        # Use the inference entry point and the builder's prefill-only indices.
        chunk_gdn2_fwd, l2norm_fwd = _fla_chunk_ops()
        assert m.prefill_query_start_loc is not None and m.has_initial_state is not None
        rows = slice(m.num_decodes, m.num_decodes + m.num_prefills)
        tokens = slice(m.num_decode_tokens, m.num_decode_tokens + m.num_prefill_tokens)
        ids = slots[rows]
        pool = self.kv_cache[-1]
        state = gather_initial_states(pool, ids, m.has_initial_state[rows])
        q, k, v, g, b, w = (
            x[tokens].contiguous().view(1, m.num_prefill_tokens, self.num_heads, -1)
            for x in (q, k, v, g, b, w)
        )
        if self.normalize_qk:
            q = l2norm_fwd(q)[0]
            k = l2norm_fwd(k)[0]
        # A fresh view excludes graph padding and avoids reusing cached
        # offsets when a scheduler buffer is refilled at the same address.
        y, final = chunk_gdn2_fwd(
            q,
            k,
            v,
            g,
            b,
            w,
            scale=self.key_dim**-0.5,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=m.prefill_query_start_loc[: m.num_prefills + 1],
            chunk_indices=m.chunk_indices,
        )[:2]
        out[tokens].copy_(y[0])
        scatter_states(pool, final, ids)
