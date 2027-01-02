# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA layer for XPU.

The short conv and the gated delta rule run on DeepKLOX: `causal_conv1d_*`
for the conv, `kda_prefill_with_conv` (q/k conv fused) for prefill,
`kda_decode` for decode, and `kda_mtp` for spec-decode verify. DeepKLOX
must be built with the `kda`,
`causal_conv1d` and `gdn` kernel groups; there is no fallback.

The recurrent state stays in the KV cache's v-major `[H, V, K]` layout, which
DeepKLOX reads and updates in place.
"""

import torch
from torch import nn
from transformers import Glm5NextTextConfig as Glm5NextConfig

import vllm.envs as envs
from vllm._xpu_ops import xpu_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import divide
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.common.ops.xpu.ag_gemm import get_ag_gemm
from vllm.models.common.ops.xpu.gemm_rs import get_gemm_rs
from vllm.models.glm5next.xpu.kda_metadata import (
    Glm5NextKDAAttentionBackend,
)
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

# vLLM reserves mamba state slot 0 as the null block.
_NULL_BLOCK_ID = 0


@triton.jit
def _rms_norm_gated_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    y_ptr,
    n_rows,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SWISH: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    mask = (rows < n_rows)[:, None] & col_mask[None, :]
    offs = rows[:, None] * D + cols[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
    y = x * rstd[:, None]
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        y = y * w[None, :]
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = y * g * tl.sigmoid(g) if SWISH else y * tl.sigmoid(g)
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


class _XPUFusedRMSNormGated(FusedRMSNormGated):
    """`FusedRMSNormGated` as one fused Triton kernel on XPU.

    The upstream Triton kernel addresses memory through `tl.make_block_ptr`,
    which Intel Triton no longer supports, so this kernel uses plain pointer
    arithmetic. It normalizes `x` in place.
    """

    # (max rows, rows per program, num_warps, warp_size), tuned on CRI for
    # D=128; the last entry covers everything larger. Override to retune.
    LAUNCH_CONFIGS: tuple[tuple[int, int, int, int], ...] = (
        (1024, 8, 8, 32),
        (4096, 1, 1, 16),
        (16384, 2, 1, 16),
        (32768, 4, 1, 16),
        (2**62, 4, 4, 16),
    )

    def forward_xpu(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ) -> torch.Tensor:
        assert residual is None and not prenorm
        if (
            x.numel() != g.numel()
            or x.shape[-1] != g.shape[-1]
            or not x.is_contiguous()
            or not g.is_contiguous()
            or x.numel() == 0
            or x.numel() >= 2**31
        ):
            return self.forward_native(x, g)
        D = x.shape[-1]
        n_rows = x.numel() // D
        _, rows, num_warps, warp_size = next(
            c for c in self.LAUNCH_CONFIGS if n_rows <= c[0]
        )
        _rms_norm_gated_kernel[(triton.cdiv(n_rows, rows),)](
            x,
            g,
            self.weight if self.weight is not None else x,
            x,
            n_rows,
            self.eps,
            D=D,
            BLOCK_D=triton.next_power_of_2(D),
            ROWS=rows,
            HAS_WEIGHT=self.weight is not None,
            SWISH=self.activation in ("swish", "silu"),
            num_warps=num_warps,
            warp_size=warp_size,
        )
        return x


def fg_b_bmm(
    projected: torch.Tensor, fg_b_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """f_b(f_a) and g_b(g_a) as one bmm.

    f_a and g_a are the last `2 * head_dim` columns of the fused
    `[T, q|k|v|b|f_a|g_a]` projection; `fg_b_weight` is
    `[2, head_dim, N]` (the two weights, transposed and stacked).
    """
    head_dim = fg_b_weight.shape[1]
    fg_a = projected[:, -2 * head_dim :].unflatten(-1, (2, head_dim))
    fg = torch.bmm(fg_a.transpose(0, 1), fg_b_weight)
    return fg[0], fg[1]


def _conv_weight(module: nn.Module) -> torch.Tensor:
    weight = module.weight
    return weight.view(weight.size(0), weight.size(2))


class _Glm5NextMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged projection with multiple replicated output shards.

    Extends K3's `_KimiGDNMergedColumnParallelLinear` to support two
    replicated shards (f_a, g_a) instead of one. Pre-multiplies each
    replicated entry's output_size by tp_size so the per-rank shard
    divides back to the full size, and forces tp_rank=0 during weight
    loading for replicated shards.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_ids: tuple[int, ...],
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_ids = set(replicated_shard_ids)
        output_sizes = output_sizes.copy()
        for sid in self.replicated_shard_ids:
            output_sizes[sid] *= tp_size
        super().__init__(input_size, output_sizes, **kwargs)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader_v2(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank


class Glm5NextLinearAttention(GatedDeltaNetAttention):
    head_dim: int
    num_heads: int
    conv_size: int

    def get_state_dtype(
        self,
    ) -> tuple[torch.dtype, torch.dtype]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # conv_state width must include num_spec so the spec-decode conv update
        # (causal_conv1d_update with num_accepted_tokens + max_query_len) can
        # slide the window across the draft-verify tokens without reading past
        # the allocated width. Matches qwen_gdn_linear_attn.get_state_shape.
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Glm5NextKDAAttentionBackend

    def __init__(
        self,
        config: Glm5NextConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        # KDA projections remain BF16 because fp8 checkpoints omit their scales.
        saved_quant_config = vllm_config.quant_config
        try:
            vllm_config.quant_config = None
            super().__init__(config, vllm_config, prefix)
        finally:
            vllm_config.quant_config = saved_quant_config

        self.head_dim = config.linear_head_dim
        self.num_heads = config.linear_num_heads
        self.conv_size = config.linear_conv_kernel_dim
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.tp_size)

        projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(projection_size, self.tp_size)

        # Merge q, k, v, b, f_a, g_a projections into one GEMM (6→1 launches).
        # Order matches checkpoint's fused_qkvbfg_a_proj convention.
        # Shards 4 (f_a) and 5 (g_a) are replicated across TP ranks.
        self.in_proj_qkvbfg_a = _Glm5NextMergedColumnParallelLinear(
            self.hidden_size,
            [
                projection_size,  # q (shard 0)
                projection_size,  # k (shard 1)
                projection_size,  # v (shard 2)
                self.num_heads,  # b (shard 3)
                self.head_dim,  # f_a (shard 4, replicated)
                self.head_dim,  # g_a (shard 5, replicated)
            ],
            replicated_shard_ids=(4, 5),
            tp_size=self.tp_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_qkvbfg_a",
        )

        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(divide(projection_size, self.tp_size), dtype=torch.float32)
        )

        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.q_conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.q_conv1d",
        )
        self.k_conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.k_conv1d",
        )
        self.v_conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.v_conv1d",
        )
        # unsqueeze to fit conv1d weights shape into the linear weights shape.
        # Can't do this in `weight_loader` since it already exists in
        # `ColumnParallelLinear` and `set_weight_attrs`
        # doesn't allow to override it
        self.q_conv1d.weight.data = self.q_conv1d.weight.data.unsqueeze(1)
        self.k_conv1d.weight.data = self.k_conv1d.weight.data.unsqueeze(1)
        self.v_conv1d.weight.data = self.v_conv1d.weight.data.unsqueeze(1)
        # DeepKLOX conv weights, built on the first forward after weight load.
        self._conv_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (
            None
        )

        self.A_log = nn.Parameter(
            torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(2)})

        self.g_b_proj = ColumnParallelLinear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.g_b_proj",
        )
        # [2, head_dim, projection_size / TP]: f_b and g_b weights stacked for
        # one batched GEMM, set by ``fuse_fg_b_weights`` after weight loading.
        self._fg_b_weight: torch.Tensor | None = None
        self.o_norm = _XPUFusedRMSNormGated(self.head_dim, activation="sigmoid")
        self.o_proj = RowParallelLinear(
            projection_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.ag_gemm = get_ag_gemm(self.in_proj_qkvbfg_a)
        self.gemm_rs = get_gemm_rs(self.o_proj)

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        # Checkpoints store A_log as 1-D; the model parameter is 4-D.
        def _a_log_weight_loader(param, loaded_weight):
            if loaded_weight.dim() == 1:
                loaded_weight = loaded_weight.view([1, 1, -1, 1])
            return sharded_weight_loader(2)(param, loaded_weight)

        self.A_log.weight_loader = _a_log_weight_loader

        # GLM-5.3-Flash uses a bounded sigmoid gate instead of the default
        # unbounded softplus gate.
        self.kda_safe_gate = True
        self.kda_lower_bound = config.linear_lower_bound

        if vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError(
                "GLM-5.3-Flash KDA on XPU requires bfloat16, got "
                f"{vllm_config.model_config.dtype}."
            )
        if is_conv_state_dim_first():
            raise ValueError(
                "GLM-5.3-Flash KDA on XPU needs the sequence-dim-first conv "
                "state layout used by the DeepKLOX conv kernels."
            )
        # The fused projection row must be a multiple of 8 elements for the
        # DeepKLOX conv kernels.
        if self.local_num_heads % 8 != 0:
            raise ValueError(
                "GLM-5.3-Flash KDA on XPU needs a multiple of 8 KDA heads per "
                f"rank, got {self.local_num_heads} (tensor_parallel_size="
                f"{self.tp_size})."
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        is_sp: bool = False,
    ) -> torch.Tensor:
        num_tokens = positions.size(0) if is_sp else hidden_states.size(0)

        # One merged GEMM for q, k, v, b, f_a, g_a (replaces 6 separate GEMMs).
        if is_sp:
            projected = self.ag_gemm(hidden_states, num_tokens)
        else:
            projected = self.in_proj_qkvbfg_a(hidden_states)[0]
        qkv, beta_raw, f_a, g_a = projected.split(
            [
                3 * self.local_projection_size,
                self.local_num_heads,
                self.head_dim,
                self.head_dim,
            ],
            dim=-1,
        )

        # Beta stays raw (bf16): the DeepKLOX KDA kernels apply the sigmoid.
        beta = beta_raw.unsqueeze(0)
        if self._fg_b_weight is not None:
            g1, g_proj_states = fg_b_bmm(projected, self._fg_b_weight)
        else:
            g1 = self.f_b_proj(f_a)[0]
            g_proj_states = self.g_b_proj(g_a)[0]
        g1 = g1.reshape(1, -1, self.local_num_heads, self.head_dim)
        g2 = g_proj_states.reshape(-1, self.local_num_heads, self.head_dim)

        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        # Call the decorated eager break directly so host-side prefill branches
        # are not captured by PIECEWISE CUDA graphs.
        self._forward(
            qkv_proj_states=qkv,
            g1=g1,
            beta=beta,
            core_attn_out=core_attn_out,
        )
        core_attn_out = self.o_norm(core_attn_out, g2)
        core_attn_out = core_attn_out.reshape(core_attn_out.size(1), -1)
        if is_sp:
            return self.gemm_rs(core_attn_out)
        return self.o_proj(core_attn_out)[0]

    @eager_break_during_capture
    def _forward(
        self,
        qkv_proj_states: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        attn_metadata_raw = get_forward_context().attn_metadata
        if attn_metadata_raw is None:
            return

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            # Profile/warmup dummy runs may omit mamba-family metadata.
            return
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        md = attn_metadata
        num_tokens = md.num_actual_tokens
        if num_tokens == 0:
            return

        num_heads, head_dim = self.local_num_heads, self.head_dim
        num_spec = md.num_spec_decodes
        num_non_spec = md.num_prefills + md.num_decodes
        mixed = num_spec > 0 and num_non_spec > 0
        # Verify rows first (Model Runner V2): both sides are row slices.
        lead = mixed and bool(getattr(md, "spec_rows_lead", False))
        n_spec = 0
        if lead:
            assert md.spec_token_indx is not None
            n_spec = md.spec_token_indx.numel()
        conv_state, recurrent_state = self.kv_cache

        if md.num_prefills > 0:
            # Non-spec prefill: kda_prefill_with_conv fuses the q/k conv where that
            # is faster; it reads the strided qkv slice in place.
            assert md.non_spec_query_start_loc is not None
            assert md.non_spec_state_indices_tensor is not None
            assert md.has_initial_state is not None
            if self._conv_weights is None:
                weight = xpu_ops.causal_conv1d_prepare_weight(
                    [
                        _conv_weight(m)
                        for m in (self.q_conv1d, self.k_conv1d, self.v_conv1d)
                    ]
                )
                self._conv_weights = (
                    weight,
                    weight.t().contiguous(),
                    weight[:, 2 * self.local_projection_size :].contiguous(),
                )
            weight = self._conv_weights[0]
            # A column of the block table: strided when MTP adds spec columns.
            state_indices = md.non_spec_state_indices_tensor[:num_non_spec].contiguous()
            has_initial_state = md.has_initial_state[:num_non_spec]
            # Pool mode reads every valid slot as the initial state, so zero the
            # slots of new sequences. Existing and padded (negative) slots are
            # redirected to the null block to avoid a host sync on the mask.
            zero_slots = torch.where(
                has_initial_state | (state_indices < 0),
                torch.full_like(state_indices, _NULL_BLOCK_ID),
                state_indices,
            )
            recurrent_state.index_fill_(0, zero_slots.long(), 0)
            qkv = qkv_proj_states[:num_tokens]
            g = g1[0, :num_tokens]
            b = beta[0, :num_tokens]
            out = core_attn_out[0, :num_tokens]
            if lead:
                qkv, g, b = qkv[n_spec:], g[n_spec:], b[n_spec:]
                # kda_prefill_with_conv needs a 64 B aligned qkv base.
                if qkv.data_ptr() % 64:
                    qkv = qkv.contiguous()
                ns_dst = out[n_spec:]
            elif mixed:
                assert md.non_spec_token_indx is not None
                non_spec_indx = md.non_spec_token_indx.long()
                qkv, g, b = (x.index_select(0, non_spec_indx) for x in (qkv, g, b))
                ns_dst = None
            else:
                ns_dst = out
            ns_out = xpu_ops.kda_prefill_with_conv(
                qkv,
                g,
                b,
                md.non_spec_query_start_loc[: num_non_spec + 1],
                self.A_log.view(-1),
                self.dt_bias.view(num_heads, head_dim),
                weight,
                conv_state[:, : weight.size(0) - 1],
                has_initial_state,
                recurrent_state,
                state_indices,
                lower_bound=self.kda_lower_bound,
                v_conv_weight_tap_major=self._conv_weights[2],
                out=ns_dst,
            )
            if not mixed:
                return
            if ns_dst is None:
                out.index_copy_(0, non_spec_indx, ns_out)

        q_proj, k_proj, v_proj = qkv_proj_states[:num_tokens].split(
            self.local_projection_size, dim=-1
        )

        spec_token_indx = md.spec_token_indx

        # The non-spec prefill part of a mixed batch ran above; only its spec
        # tokens remain.
        assert not mixed or md.num_prefills > 0
        q, k, v = self._short_conv(
            q_proj, k_proj, v_proj, conv_state, md, spec_token_indx
        )
        q = q.view(-1, num_heads, head_dim)
        k = k.view(-1, num_heads, head_dim)
        v = v.view(-1, num_heads, head_dim)
        g = g1[0, :num_tokens]
        b = beta[0, :num_tokens]
        out = core_attn_out[0, :num_tokens]
        if lead:
            g, b, spec_dst = g[:n_spec], b[:n_spec], out[:n_spec]
        elif mixed:
            assert spec_token_indx is not None
            g, b = (x.index_select(0, spec_token_indx) for x in (g, b))
            spec_dst = None
        else:
            spec_dst = out
        a_log = self.A_log.view(-1)
        dt_bias = self.dt_bias.view(num_heads, head_dim)

        if num_spec > 0:
            spec_query_start_loc = md.spec_query_start_loc
            spec_state_indices = md.spec_state_indices_tensor
            num_accepted_tokens = md.num_accepted_tokens
            assert spec_query_start_loc is not None
            assert spec_state_indices is not None
            assert num_accepted_tokens is not None
            spec_out = xpu_ops.kda_mtp(
                q,
                k,
                v,
                g,
                b,
                recurrent_state,
                spec_state_indices[:num_spec],
                a_log,
                dt_bias,
                cu_seqlens=spec_query_start_loc[: num_spec + 1],
                num_accepted_tokens=num_accepted_tokens[:num_spec],
                lower_bound=self.kda_lower_bound,
                null_block_id=_NULL_BLOCK_ID,
                out=spec_dst,
            )
            if spec_dst is None:
                assert spec_token_indx is not None
                out.index_copy_(0, spec_token_indx.long(), spec_out)
            return

        non_spec_state_indices = md.non_spec_state_indices_tensor
        assert non_spec_state_indices is not None
        state_indices = non_spec_state_indices[:num_non_spec].contiguous()

        # Plain decode: one token per sequence, dense token order.
        assert not mixed
        num_decodes = md.num_decodes
        # Graph-padded rows point at the null block; kda_decode has no
        # null_block_id, so map it to -1 (skipped) instead of updating it.
        state_indices = torch.where(
            state_indices == _NULL_BLOCK_ID,
            torch.full_like(state_indices, -1),
            state_indices,
        )
        # kda_decode reads the strided g/beta views and slot-contiguous
        # page-strided state pools.
        xpu_ops.kda_decode(
            q[:num_decodes],
            k[:num_decodes],
            v[:num_decodes],
            g[:num_decodes],
            b[:num_decodes],
            recurrent_state,
            state_indices,
            a_log,
            dt_bias,
            lower_bound=self.kda_lower_bound,
            out=out[:num_decodes],
        )

    def fuse_fg_b_weights(self) -> None:
        """Stack the f_b/g_b weights into one `[2, head_dim, N]` bmm operand.

        Both projections are plain BF16 (KDA keeps no quantization), and the
        bmm gives bitwise the same result as the two GEMMs. The layers'
        weights become views of the stacked buffer, so no memory is added.
        Batch-invariant mode keeps the two GEMMs (its own matmul kernels).
        """
        if envs.VLLM_BATCH_INVARIANT or not (
            type(self.f_b_proj.quant_method) is UnquantizedLinearMethod
            and type(self.g_b_proj.quant_method) is UnquantizedLinearMethod
            and self.f_b_proj.bias is None
            and self.g_b_proj.bias is None
        ):
            return
        fused = torch.stack(
            [self.f_b_proj.weight.data, self.g_b_proj.weight.data]
        ).transpose(1, 2)
        fused = fused.contiguous()
        self.f_b_proj.weight.data = fused[0].t()
        self.g_b_proj.weight.data = fused[1].t()
        self._fg_b_weight = fused

    def _short_conv(
        self,
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        conv_state: torch.Tensor,
        md: GDNAttentionMetadata,
        spec_token_indx: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """DeepKLOX short conv + SiLU for spec tokens (only those of a mixed
        batch) or plain decodes; prefills run in kda_prefill_with_conv."""
        if self._conv_weights is None:
            weight = xpu_ops.causal_conv1d_prepare_weight(
                [_conv_weight(m) for m in (self.q_conv1d, self.k_conv1d, self.v_conv1d)]
            )
            # Tap-major [W, dim] for the varlen kernels, [dim, W] for the
            # spec-decode update (which also takes the tap-major copy so it
            # skips a per-call transpose).
            self._conv_weights = (
                weight,
                weight.t().contiguous(),
                weight[:, 2 * self.local_projection_size :].contiguous(),
            )
        weight, update_weight, _ = self._conv_weights
        num_spec = md.num_spec_decodes
        num_non_spec = md.num_prefills + md.num_decodes
        mixed = num_spec > 0 and num_non_spec > 0
        xs = [q_proj, k_proj, v_proj]
        proj_size = q_proj.size(1)

        if num_spec > 0:
            spec_state_indices = md.spec_state_indices_tensor
            assert spec_state_indices is not None
            assert md.spec_query_start_loc is not None
            assert md.num_accepted_tokens is not None
            if mixed and bool(getattr(md, "spec_rows_lead", False)):
                assert spec_token_indx is not None
                n_spec = spec_token_indx.numel()
                x = torch.cat([p[:n_spec] for p in xs], dim=-1)
            else:
                x = torch.cat(xs, dim=-1)
                if mixed:
                    assert spec_token_indx is not None
                    x = x.index_select(0, spec_token_indx)
            spec_qkv = xpu_ops.causal_conv1d_update(
                x,
                conv_state.transpose(-1, -2),
                update_weight,
                activation="silu",
                conv_state_indices=spec_state_indices[:num_spec, 0].contiguous(),
                num_accepted_tokens=md.num_accepted_tokens[:num_spec],
                query_start_loc=md.spec_query_start_loc[: num_spec + 1],
                max_seq_len=min(spec_state_indices.size(-1), x.size(0)),
                num_q_heads=self.local_num_heads,
                num_k_heads=self.local_num_heads,
                num_v_heads=self.local_num_heads,
                head_q_dim=self.head_dim,
                head_k_dim=self.head_dim,
                head_v_dim=self.head_dim,
                weight_tap_major=weight,
            ).split(proj_size, dim=-1)
            return list(spec_qkv)

        assert md.non_spec_state_indices_tensor is not None
        assert md.num_prefills == 0
        state_indices = md.non_spec_state_indices_tensor[:num_non_spec].contiguous()
        return xpu_ops.causal_conv1d_varlen_update(
            xs,
            conv_state[:, : weight.size(0) - 1],
            weight,
            conv_state_indices=state_indices,
            activation="silu",
        )


__all__ = ["Glm5NextLinearAttention"]
