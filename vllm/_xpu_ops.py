# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func
from vllm_xpu_kernels.rotary import apply_rotary_emb

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.import_utils import mayiuse_deepklox
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_DEEPKLOX_AVAILABLE = mayiuse_deepklox()

if _DEEPKLOX_AVAILABLE:
    from deepklox import (
        GDN_PREFILL_CHECKPOINT_ALIGNMENT as _DEEPKLOX_GDN_CHECKPOINT_ALIGNMENT,
    )
    from deepklox import (
        causal_conv1d_prepare_weight as _deepklox_prepare_conv_weight,
    )
    from deepklox import causal_conv1d_update as _deepklox_causal_conv1d_update
    from deepklox import causal_conv1d_varlen as _deepklox_causal_conv1d_varlen
    from deepklox import (
        causal_conv1d_varlen_update as _deepklox_causal_conv1d_varlen_update,
    )
    from deepklox import chunk_gated_delta_rule as _deepklox_chunk_gated_delta_rule
    from deepklox import flash_mla_sparse_fwd as _deepklox_flash_mla_sparse_fwd
    from deepklox import flash_mla_with_kvcache as _deepklox_flash_mla_with_kvcache
    from deepklox import fp8_fp4_mqa_logits as _deepklox_fp8_fp4_mqa_logits
    from deepklox import (
        fp8_fp4_paged_mqa_logits as _deepklox_fp8_fp4_paged_mqa_logits,
    )
    from deepklox import (
        fp8_fp4_paged_sparse_mqa_logits as _deepklox_paged_sparse_mqa_logits,
    )
    from deepklox import fp8_fp4_sparse_mqa_logits as _deepklox_sparse_mqa_logits
    from deepklox import (
        fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert as _deepklox_qnorm_rope_kv_insert,  # noqa: E501
    )
    from deepklox import (
        gated_delta_rule_decode as _deepklox_gated_delta_rule_decode,
    )
    from deepklox import (
        gated_delta_rule_verify as _deepklox_gated_delta_rule_verify,
    )
    from deepklox import (
        gated_delta_rule_verify_state_size as _deepklox_gdn_verify_state_size,
    )
    from deepklox import (
        get_paged_sparse_mqa_logits_metadata as _deepklox_paged_sparse_mqa_meta,
    )
    from deepklox import (
        get_sparse_mqa_logits_metadata as _deepklox_sparse_mqa_meta,
    )
    from deepklox import hc_head_fused as _hc_head_fused
    from deepklox import mhc_fused_post_pre as _mhc_fused_post_pre
    from deepklox import (
        mhc_fused_post_pre_delayed as _mhc_fused_post_pre_delayed,
    )
    from deepklox import mhc_post as _mhc_post
    from deepklox import mhc_pre as _mhc_pre
    from deepklox import mhc_pre_delayed as _mhc_pre_delayed
else:
    _hc_head_fused = torch.ops._xpu_C.hc_head_fused
    _mhc_fused_post_pre = torch.ops._xpu_C.mhc_fused_post_pre
    _mhc_post = torch.ops._xpu_C.mhc_post
    _mhc_pre = torch.ops._xpu_C.mhc_pre
    _mhc_pre_delayed = None  # type: ignore[assignment]
    _mhc_fused_post_pre_delayed = None  # type: ignore[assignment]
    _DEEPKLOX_GDN_CHECKPOINT_ALIGNMENT = None  # type: ignore[assignment]
    _deepklox_prepare_conv_weight = None  # type: ignore[assignment]
    _deepklox_causal_conv1d_update = None  # type: ignore[assignment]
    _deepklox_causal_conv1d_varlen = None  # type: ignore[assignment]
    _deepklox_causal_conv1d_varlen_update = None  # type: ignore[assignment]
    _deepklox_chunk_gated_delta_rule = None  # type: ignore[assignment]
    _deepklox_gated_delta_rule_decode = None  # type: ignore[assignment]
    _deepklox_gated_delta_rule_verify = None  # type: ignore[assignment]
    _deepklox_gdn_verify_state_size = None  # type: ignore[assignment]
    _deepklox_flash_mla_sparse_fwd = None  # type: ignore[assignment]
    _deepklox_flash_mla_with_kvcache = None  # type: ignore[assignment]
    _deepklox_fp8_fp4_mqa_logits = None  # type: ignore[assignment]
    _deepklox_fp8_fp4_paged_mqa_logits = None  # type: ignore[assignment]
    _deepklox_qnorm_rope_kv_insert = None  # type: ignore[assignment]
    _deepklox_paged_sparse_mqa_logits = None  # type: ignore[assignment]
    _deepklox_sparse_mqa_logits = None  # type: ignore[assignment]
    _deepklox_paged_sparse_mqa_meta = None  # type: ignore[assignment]
    _deepklox_sparse_mqa_meta = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from vllm.v1.attention.backends.xpu_gdn_attn import DeepKloXGDNSpecMetadata

# Only DeepKLOX's MHC kernels accept norm_weight/norm_eps; the
# vllm-xpu-kernels fallback does not.
MHC_FUSED_NORM_SUPPORTED = _DEEPKLOX_AVAILABLE

if TYPE_CHECKING:

    def register_fake(fn):
        return lambda name: fn
else:
    try:
        from torch.library import register_fake
    except ImportError:
        from torch.library import impl_abstract as register_fake

if hasattr(torch.ops._xpu_C, "fp8_gemm"):

    @register_fake("_xpu_C::fp8_gemm")
    def _fp8_gemm_fake(
        q_input: torch.Tensor,
        q_weight: torch.Tensor,
        out_dtype: torch.dtype,
        input_scales: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_2d = q_input.view(-1, q_input.shape[-1])
        M = input_2d.size(0)
        N = q_weight.size(1)
        return torch.empty((M, N), dtype=out_dtype, device=q_input.device)


if hasattr(torch.ops._xpu_C, "fp8_gemm_w8a16"):

    @register_fake("_xpu_C::fp8_gemm_w8a16")
    def _fp8_gemm_w8a16_fake(
        input: torch.Tensor,
        q_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N = q_weight.size(-1)
        out_shape = (*input.shape[:-1], N)
        return torch.empty(out_shape, dtype=input.dtype, device=input.device)


if hasattr(torch.ops._xpu_C, "fp4_gemm"):

    @register_fake("_xpu_C::fp4_gemm")
    def _fp4_gemm_fake(
        input: torch.Tensor,
        weight: torch.Tensor,
        scale_act: torch.Tensor,
        scale_wei: torch.Tensor,
        out_dtype: torch.dtype | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.size(0)
        N = weight.size(-1)
        result_dtype = out_dtype if out_dtype is not None else torch.get_default_dtype()
        return torch.empty((M, N), dtype=result_dtype, device=input.device)


if hasattr(torch.ops._xpu_C, "int4_gemm_w4a8"):

    @register_fake("_xpu_C::int4_gemm_w4a8")
    def _int4_gemm_w4a8_fake(
        input: torch.Tensor,
        input_scales: torch.Tensor,
        input_zero_points: torch.Tensor,
        q_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zp: torch.Tensor,
        group_size: int,
        g_idx: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.size(0)
        N = q_weight.size(1)
        return torch.empty((M, N), dtype=torch.float16, device=input.device)


if hasattr(torch.ops._xpu_C, "int4_gemm_w4a16"):

    @register_fake("_xpu_C::int4_gemm_w4a16")
    def _int4_gemm_w4a16_fake(
        input: torch.Tensor,
        q_weight: torch.Tensor,
        bias: torch.Tensor | None,
        weight_scale: torch.Tensor,
        qzeros: torch.Tensor,
        group_size: int,
        group_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.size(0)
        N = q_weight.size(1)
        return torch.empty((M, N), dtype=input.dtype, device=input.device)


def _gemma_rms_norm_impl(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> None:
    # GemmaRMSNorm: computes out = (x_normed_fp32 * (1 + weight.float())
    # ).to(dtype) with a raw (bf16/fp16) weight; the +1 offset and fp32
    # multiply are done in-kernel. See vllm-xpu-kernels gemma_rms_norm.
    torch.ops._C.gemma_rms_norm(out, input, weight, epsilon)


def _fused_add_gemma_rms_norm_impl(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> None:
    torch.ops._C.fused_add_gemma_rms_norm(input, residual, weight, epsilon)


def _layer_norm_impl(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float,
) -> None:
    torch.ops._C.layer_norm(out, input, weight, bias, epsilon)


def _fused_add_layer_norm_impl(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float,
) -> None:
    torch.ops._C.fused_add_layer_norm(input, residual, weight, bias, epsilon)


def _nemotron_layer_norm_impl(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float,
) -> None:
    torch.ops._C.nemotron_layer_norm(out, input, weight, bias, epsilon)


def _fused_add_nemotron_layer_norm_impl(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float,
) -> None:
    torch.ops._C.fused_add_nemotron_layer_norm(input, residual, weight, bias, epsilon)


# The SYCL GDN kernel processes prefills in 64-token chunks.
SYCL_GDN_CHECKPOINT_ALIGNMENT = 64


def _deepklox_conv_state_sd(self) -> torch.Tensor:
    """Return the bound conv state as the [slots, width - 1, dim] view."""
    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first,
    )

    conv_state = self.kv_cache[0]
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    width = self.conv1d.weight.size(-1)
    return conv_state[..., : width - 1].transpose(-1, -2)


def _deepklox_gdn_replay_log(self) -> torch.Tensor | None:
    """View every slot's conv-state region as fp32 for verify replay logs."""
    conv = self.kv_cache[0]
    log = getattr(self, "_deepklox_gdn_log", None)
    if log is not None and log.data_ptr() == conv.data_ptr():
        return log
    for view in (conv, conv.transpose(-1, -2)):
        if view[0].is_contiguous() and view[0].numel() % 2 == 0:
            try:
                log = view.flatten(1).view(torch.float32)
            except RuntimeError:
                continue
            if log.data_ptr() == conv.data_ptr():
                self._deepklox_gdn_log = log
                return log
    return None


def _deepklox_gdn_verify_supported(self, width: int) -> bool:
    """Whether the replay-log verify can serve `width` tokens per request."""
    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first,
    )

    if (
        not _DEEPKLOX_AVAILABLE
        or self.kv_cache[1].dtype not in (torch.bfloat16, torch.float32)
        or self.head_k_dim != 128
        or self.head_v_dim not in (64, 128, 256)
        or not 1 <= width <= 8
    ):
        return False
    conv_width = self.kv_cache[0].size(-1 if is_conv_state_dim_first() else -2)
    if conv_width < self.conv1d.weight.size(-1) + width - 2:
        return False
    log = _deepklox_gdn_replay_log(self)
    assert _deepklox_gdn_verify_state_size is not None
    state_size = _deepklox_gdn_verify_state_size(
        self.num_v_heads // self.tp_size, self.head_v_dim
    )
    return log is not None and log.size(1) >= state_size


def _can_use_deepklox_gdn(
    self,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    attn_metadata,
) -> bool:
    """Whether DeepKLOX can consume the scheduler's GDN state metadata."""
    is_prefill = attn_metadata.num_prefills > 0
    is_decode = attn_metadata.num_decodes > 0
    is_spec = (
        attn_metadata.num_spec_decodes > 0
        and attn_metadata.spec_sequence_masks is not None
    )
    if (
        not _DEEPKLOX_AVAILABLE
        or self.gqa_interleaved_layout
        or not (is_prefill or is_decode or is_spec)
        or projected_states_qkvz.device.type != "xpu"
        or projected_states_qkvz.dtype != torch.bfloat16
        or projected_states_ba.dtype != torch.bfloat16
        or self.kv_cache[0].dtype != torch.bfloat16
        or self.head_k_dim % 64 != 0
        or self.head_v_dim % 64 != 0
    ):
        return False
    if is_spec:
        if getattr(attn_metadata, "deepklox_spec", None) is None and not getattr(
            attn_metadata, "deepklox_spec_pending", False
        ):
            return False
        if getattr(attn_metadata, "deepklox_replay", None) is None:
            return False
        width = attn_metadata.spec_state_indices_tensor.size(1)
        if not _deepklox_gdn_verify_supported(self, width):
            return False
    elif (
        attn_metadata.spec_sequence_masks is not None
        or attn_metadata.num_spec_decodes != 0
    ):
        return False
    state_dtype = self.kv_cache[1].dtype
    # DeepKLOX prefill takes a bf16 state only up to head_k_dim 128.
    if is_prefill and state_dtype == torch.bfloat16 and self.head_k_dim > 128:
        return False
    return state_dtype in (torch.bfloat16, torch.float32)


def _deepklox_gdn_dt_bias_f32(self) -> torch.Tensor:
    """Cache fp32 dt_bias to avoid per-call conversion in DeepKLOX."""
    dt_bias = getattr(self, "_deepklox_dt_bias_f32", None)
    if dt_bias is None:
        dt_bias = self.dt_bias.detach().float().contiguous()
        self._deepklox_dt_bias_f32 = dt_bias
    return dt_bias


def _deepklox_decode_state_indices(attn_metadata, batch_size: int) -> torch.Tensor:
    """Map int32 decode slots with null slot 0 -> -1, shared across layers."""
    cached = getattr(attn_metadata, "_deepklox_decode_slots", None)
    if cached is not None and cached.size(0) == batch_size:
        return cached
    state_indices = attn_metadata.non_spec_state_indices_tensor
    if state_indices is None:
        raise RuntimeError("DeepKLOX GDN decode requires state indices")
    state_indices = state_indices[:batch_size].to(torch.int32).contiguous()
    state_indices = torch.where(state_indices > 0, state_indices, -1)
    attn_metadata._deepklox_decode_slots = state_indices
    return state_indices


def _deepklox_gdn_spec_decode(
    self,
    core_attn_out: torch.Tensor,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    spec: "DeepKloXGDNSpecMetadata",
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    prepared_weight: torch.Tensor,
    dt_bias_f32: torch.Tensor,
    ssm_state: torch.Tensor,
    split_kwargs: dict,
    split_qkv: Callable[..., tuple[torch.Tensor, ...]],
    zero_from: int | None = None,
) -> None:
    """Verify draft tokens via DeepKLOX replay-log verify."""
    token_indices = spec.token_indices
    if token_indices is None:
        core_attn_out[spec.num_tokens if zero_from is None else zero_from :].zero_()
        spec_qkv = mixed_qkv[: spec.num_tokens].contiguous()
        spec_a = a[: spec.num_tokens]
        spec_b = b[: spec.num_tokens]
    else:
        core_attn_out.zero_()
        spec_qkv = mixed_qkv.index_select(0, token_indices)
        spec_a = a.index_select(0, token_indices)
        spec_b = b.index_select(0, token_indices)
    assert _deepklox_causal_conv1d_update is not None
    assert _deepklox_gated_delta_rule_verify is not None
    convolved = _deepklox_causal_conv1d_update(
        spec_qkv,
        conv_state,
        conv_weights,
        self.conv1d.bias,
        self.activation,
        conv_state_indices=spec.conv_state_indices,
        num_accepted_tokens=spec.num_accepted_tokens,
        query_start_loc=spec.query_start_loc,
        weight_tap_major=prepared_weight,
        **split_kwargs,
    )
    query, key, value = split_qkv(convolved)
    direct_out = None
    if token_indices is None and core_attn_out.is_contiguous():
        direct_out = core_attn_out[: spec.num_tokens].unsqueeze(0)
    assert spec.state_slots is not None
    output = _deepklox_gated_delta_rule_verify(
        query.unsqueeze(0),
        key.unsqueeze(0),
        value.unsqueeze(0),
        state=ssm_state,
        state_slots=spec.state_slots,
        A_log=self.A_log,
        a=spec_a.unsqueeze(0),
        dt_bias=dt_bias_f32,
        b=spec_b.unsqueeze(0),
        output=direct_out,
        verify_state=_deepklox_gdn_replay_log(self),
        log_slots=spec.log_slots,
        num_replay=spec.num_replay,
        cu_seqlens=spec.query_start_loc,
        use_qk_l2norm=True,
    )
    if token_indices is None:
        if direct_out is None:
            core_attn_out[: spec.num_tokens].copy_(output.squeeze(0))
    else:
        core_attn_out.index_copy_(0, token_indices, output.squeeze(0))


def _deepklox_gdn_pure_decode(
    self,
    core_attn_out: torch.Tensor,
    z: torch.Tensor | None,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    attn_metadata,
) -> bool:
    """Decode-only fast path with layout glue folded into DeepKLOX kernels."""
    batch_size = attn_metadata.num_decodes
    num_actual_tokens = attn_metadata.num_actual_tokens
    qkvz, ba = projected_states_qkvz, projected_states_ba
    if (
        batch_size <= 0
        or batch_size > num_actual_tokens
        or qkvz.stride(-1) != 1
        or ba.stride(-1) != 1
        or not core_attn_out.is_contiguous()
        or (z is not None and not z.is_contiguous())
    ):
        return False
    assert _deepklox_prepare_conv_weight is not None
    assert _deepklox_causal_conv1d_varlen_update is not None
    assert _deepklox_gated_delta_rule_decode is not None
    conv_state = _deepklox_conv_state_sd(self)
    element_bytes = conv_state.element_size()
    if (
        conv_state.stride(-1) != 1
        or conv_state.stride(0) * element_bytes % 64 != 0
        or conv_state.stride(1) * element_bytes % 16 != 0
        or conv_state.data_ptr() % 64 != 0
    ):
        return False
    prepared_weight = getattr(self, "_deepklox_conv_tap_major", None)
    if prepared_weight is None:
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        prepared_weight = _deepklox_prepare_conv_weight(conv_weights)
        self._deepklox_conv_tap_major = prepared_weight

    rows = batch_size
    state_indices = _deepklox_decode_state_indices(attn_metadata, rows)
    num_key_heads = self.num_k_heads // self.tp_size
    num_value_heads = self.num_v_heads // self.tp_size
    key_width = num_key_heads * self.head_k_dim
    value_width = num_value_heads * self.head_v_dim
    dtype, device = qkvz.dtype, qkvz.device

    z_offset = 2 * key_width + value_width
    if z is not None:
        z[:rows].view(rows, value_width).copy_(
            qkvz[:rows, z_offset : z_offset + value_width]
        )
    gates = torch.empty(2, rows, 1, num_value_heads, dtype=dtype, device=device)
    gates.view(2, rows, num_value_heads).copy_(
        ba[:rows, : 2 * num_value_heads].view(rows, 2, num_value_heads).transpose(0, 1)
    )
    b, a = gates[0], gates[1]
    query = torch.empty(
        rows, 1, num_key_heads, self.head_k_dim, dtype=dtype, device=device
    )
    key = torch.empty_like(query)
    value = torch.empty(
        rows, 1, num_value_heads, self.head_v_dim, dtype=dtype, device=device
    )
    _deepklox_causal_conv1d_varlen_update(
        [
            qkvz[:rows, :key_width],
            qkvz[:rows, key_width : 2 * key_width],
            qkvz[:rows, 2 * key_width : 2 * key_width + value_width],
        ],
        conv_state,
        prepared_weight,
        conv_state_indices=state_indices,
        bias=self.conv1d.bias,
        activation=self.activation,
        out=[query.view(rows, -1), key.view(rows, -1), value.view(rows, -1)],
    )
    _deepklox_gated_delta_rule_decode(
        query,
        key,
        value,
        state=None,
        A_log=self.A_log.contiguous(),
        a=a,
        dt_bias=_deepklox_gdn_dt_bias_f32(self),
        b=b,
        output=core_attn_out[:rows].view(rows, 1, num_value_heads, self.head_v_dim),
        initial_state=self.kv_cache[1],
        initial_state_indices=state_indices,
        output_state_indices=state_indices,
        use_qk_l2norm=True,
    )
    # Rows past the batch (graph padding) must stay zero.
    core_attn_out[rows:].zero_()
    if z is not None:
        z[rows:].zero_()
    return True


def _deepklox_gdn_checkpointed_prefill(
    self,
    plan,
    checkpoint,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    output: torch.Tensor | None,
) -> torch.Tensor:
    """Two-pass DeepKLOX prefill split at each row's internal checkpoint."""
    assert _deepklox_chunk_gated_delta_rule is not None
    num_pass1_seqs = plan.pass1_cu_seqlens.numel() - 1
    finals = initial_state.new_empty(
        (num_pass1_seqs + plan.pass2_initial_rows.numel(), *initial_state.shape[1:])
    )
    if output is None:
        output = torch.empty_like(value)
    gdn_kwargs = dict(
        output_final_state=True,
        use_fused_gdn_gating=True,
        A_log=self.A_log.contiguous(),
        dt_bias=self.dt_bias.contiguous(),
        use_qk_l2norm_in_kernel=True,
    )
    head = slice(0, plan.num_pass1_tokens)
    _deepklox_chunk_gated_delta_rule(
        query[head],
        key[head],
        value[head],
        g=a[head],
        beta=b[head],
        initial_state=initial_state,
        initial_state_indices=plan.pass1_initial_rows,
        cu_seqlens=plan.pass1_cu_seqlens,
        output=output[head],
        output_state=finals[:num_pass1_seqs],
        **gdn_kwargs,
    )
    tokens = plan.pass2_token_indices
    if tokens is None:
        tail = slice(plan.num_pass1_tokens, query.size(0))
        tail_query, tail_key, tail_value, tail_a, tail_b = (
            x[tail] for x in (query, key, value, a, b)
        )
        tail_output = output[tail]
    else:
        tail_query, tail_key, tail_value, tail_a, tail_b = (
            x.index_select(0, tokens) for x in (query, key, value, a, b)
        )
        tail_output = None
    tail_output, _ = _deepklox_chunk_gated_delta_rule(
        tail_query,
        tail_key,
        tail_value,
        g=tail_a,
        beta=tail_b,
        initial_state=finals[:num_pass1_seqs],
        initial_state_indices=plan.pass2_initial_rows,
        cu_seqlens=plan.pass2_cu_seqlens,
        output=tail_output,
        output_state=finals[num_pass1_seqs:],
        **gdn_kwargs,
    )
    if tokens is not None:
        output.index_copy_(0, tokens, tail_output)
    slots = torch.cat(
        (
            state_indices,
            checkpoint.state_indices[plan.checkpoint_row_offset :].to(torch.int64),
            plan.null_slot,
        )
    )
    ssm_state.index_copy_(0, slots.index_select(0, plan.final_slot_sources), finals)
    return output


def _deepklox_gdn_attention_core_xpu(
    self,
    core_attn_out: torch.Tensor,
    z: torch.Tensor | None,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    attn_metadata,
) -> None:
    """Run GDN with DeepKLOX prefill, decode, and speculative verify kernels."""
    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first,
    )
    from vllm.v1.attention.backends.xpu_gdn_attn import (
        XPUGDNAttentionMetadata,
        deepklox_spec_metadata,
    )

    num_actual_tokens = attn_metadata.num_actual_tokens
    if (
        attn_metadata.num_spec_decodes == 0
        and attn_metadata.num_prefills == 0
        and _deepklox_gdn_pure_decode(
            self,
            core_attn_out,
            z,
            projected_states_qkvz,
            projected_states_ba,
            attn_metadata,
        )
    ):
        return
    qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
    z_size = self.value_dim // self.tp_size
    mixed_qkv, output_gate = projected_states_qkvz[:num_actual_tokens].split(
        [qkv_size, z_size],
        dim=-1,
    )
    if z is not None:
        z[:num_actual_tokens].copy_(output_gate.reshape_as(z[:num_actual_tokens]))
        # Eager-SP pad rows: a garbage gate makes norm(0) * silu(z) NaN.
        z[num_actual_tokens:].zero_()
    b, a = (
        projected_states_ba[:num_actual_tokens]
        .unflatten(-1, (2, -1))
        .transpose(0, 1)
        .contiguous()
        .unbind(0)
    )

    conv_state = self.kv_cache[0]
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    ssm_state = self.kv_cache[1]
    assert _deepklox_prepare_conv_weight is not None
    assert _deepklox_causal_conv1d_varlen_update is not None
    assert _deepklox_gated_delta_rule_decode is not None
    assert _deepklox_causal_conv1d_varlen is not None
    assert _deepklox_chunk_gated_delta_rule is not None
    conv_weights = self.conv1d.weight.view(
        self.conv1d.weight.size(0),
        self.conv1d.weight.size(2),
    )
    num_key_heads = self.num_k_heads // self.tp_size
    num_value_heads = self.num_v_heads // self.tp_size
    split_kwargs = {
        "apply_qkv_split": False,
        "num_q_heads": num_key_heads,
        "num_k_heads": num_key_heads,
        "num_v_heads": num_value_heads,
        "head_q_dim": self.head_k_dim,
        "head_k_dim": self.head_k_dim,
        "head_v_dim": self.head_v_dim,
        "apply_l2norm": False,
    }
    prepared_weight = getattr(self, "_deepklox_conv_tap_major", None)
    if prepared_weight is None:
        prepared_weight = _deepklox_prepare_conv_weight(conv_weights)
        self._deepklox_conv_tap_major = prepared_weight
    dt_bias_f32 = _deepklox_gdn_dt_bias_f32(self)

    def split_qkv(
        convolved: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        query, key, value = convolved.split(
            [
                num_key_heads * self.head_k_dim,
                num_key_heads * self.head_k_dim,
                num_value_heads * self.head_v_dim,
            ],
            dim=-1,
        )
        query = query.reshape(-1, num_key_heads, self.head_k_dim).contiguous()
        key = key.reshape(-1, num_key_heads, self.head_k_dim).contiguous()
        value = value.reshape(-1, num_value_heads, self.head_v_dim).contiguous()
        return query, key, value

    non_spec_token_indices = None
    out_offset = 0
    if attn_metadata.num_spec_decodes == 0:
        # Rows past the batch (graph padding) must stay zero.
        core_attn_out[num_actual_tokens:].zero_()
    else:
        spec = deepklox_spec_metadata(attn_metadata)
        assert spec is not None
        mixed = attn_metadata.num_prefills > 0 or attn_metadata.num_decodes > 0
        _deepklox_gdn_spec_decode(
            self,
            core_attn_out,
            mixed_qkv,
            a,
            b,
            spec,
            conv_state,
            conv_weights,
            prepared_weight,
            dt_bias_f32,
            ssm_state,
            split_kwargs,
            split_qkv,
            zero_from=num_actual_tokens if mixed else None,
        )
        if not mixed:
            return
        if spec.token_indices is None:
            # The spec rows lead the batch, so the rest is one contiguous slice.
            out_offset = spec.num_tokens
            mixed_qkv = mixed_qkv[out_offset:]
            a = a[out_offset:]
            b = b[out_offset:]
        else:
            non_spec_token_indices = attn_metadata.non_spec_token_indx.to(torch.int64)
            mixed_qkv = mixed_qkv.index_select(0, non_spec_token_indices)
            a = a.index_select(0, non_spec_token_indices)
            b = b.index_select(0, non_spec_token_indices)

    conv_state_sd = conv_state[..., : conv_weights.size(1) - 1].transpose(-1, -2)
    element_bytes = conv_state_sd.element_size()
    native_conv_state = conv_state_sd
    if (
        conv_state_sd.stride(-1) != 1
        or conv_state_sd.stride(0) * element_bytes % 64 != 0
        or conv_state_sd.stride(1) * element_bytes % 16 != 0
        or conv_state_sd.data_ptr() % 64 != 0
    ):
        native_conv_state = conv_state_sd.contiguous()

    batch_size = attn_metadata.num_decodes
    if batch_size > 0:
        state_indices = _deepklox_decode_state_indices(attn_metadata, batch_size)
        convolved = _deepklox_causal_conv1d_varlen_update(
            mixed_qkv[:batch_size].contiguous(),
            native_conv_state,
            prepared_weight,
            conv_state_indices=state_indices,
            bias=self.conv1d.bias,
            activation=self.activation,
        )
        if native_conv_state is not conv_state_sd:
            conv_state_sd.copy_(native_conv_state)
        query, key, value = split_qkv(convolved)
        output, _ = _deepklox_gated_delta_rule_decode(
            query.unsqueeze(1),
            key.unsqueeze(1),
            value.unsqueeze(1),
            state=None,
            A_log=self.A_log.contiguous(),
            a=a[:batch_size].unsqueeze(1).contiguous(),
            dt_bias=dt_bias_f32,
            b=b[:batch_size].unsqueeze(1).contiguous(),
            initial_state=ssm_state,
            initial_state_indices=state_indices,
            output_state_indices=state_indices,
            use_qk_l2norm=True,
        )
        if non_spec_token_indices is None:
            core_attn_out[out_offset : out_offset + batch_size].copy_(output.squeeze(1))
        else:
            core_attn_out.index_copy_(
                0, non_spec_token_indices[:batch_size], output.squeeze(1)
            )

    if attn_metadata.num_prefills > 0:
        query_start_loc = attn_metadata.prefill_query_start_loc
        state_indices = attn_metadata.prefill_state_indices
        has_initial_state = attn_metadata.prefill_has_initial_state
        if (
            query_start_loc is None
            or state_indices is None
            or has_initial_state is None
        ):
            raise RuntimeError("DeepKLOX GDN prefill requires prefill state metadata")
        query_start_loc = query_start_loc.to(torch.int32).contiguous()
        state_indices = state_indices.to(torch.int32).contiguous()
        has_initial_state = has_initial_state.contiguous()

        qkv_segments = mixed_qkv[batch_size:].split(
            [
                num_key_heads * self.head_k_dim,
                num_key_heads * self.head_k_dim,
                num_value_heads * self.head_v_dim,
            ],
            dim=-1,
        )
        query, key, value = _deepklox_causal_conv1d_varlen(
            qkv_segments,
            prepared_weight,
            query_start_loc,
            conv_states=native_conv_state,
            cache_indices=state_indices,
            has_initial_state=has_initial_state,
            bias=self.conv1d.bias,
            activation=self.activation,
        )
        if native_conv_state is not conv_state_sd:
            conv_state_sd.copy_(native_conv_state)
        query = query.view(-1, num_key_heads, self.head_k_dim)
        key = key.view(-1, num_key_heads, self.head_k_dim)
        value = value.view(-1, num_value_heads, self.head_v_dim)
        prefill_out = None
        if non_spec_token_indices is None:
            prefill_out = core_attn_out[out_offset + batch_size : num_actual_tokens]
            if not prefill_out.is_contiguous():
                prefill_out = None
        state_indices_long = state_indices.to(torch.int64)
        initial_state = ssm_state.index_select(0, state_indices_long).contiguous()
        initial_state.masked_fill_(
            ~has_initial_state[:, None, None, None],
            0,
        )
        checkpoint_plan = (
            attn_metadata.deepklox_checkpoint_plan
            if isinstance(attn_metadata, XPUGDNAttentionMetadata)
            else None
        )
        if checkpoint_plan is not None:
            assert attn_metadata.checkpoint is not None
            assert attn_metadata.non_spec_query_start_loc is not None
            output = _deepklox_gdn_checkpointed_prefill(
                self,
                checkpoint_plan,
                attn_metadata.checkpoint,
                query,
                key,
                value,
                a[batch_size:],
                b[batch_size:],
                initial_state,
                ssm_state,
                state_indices_long,
                prefill_out,
            )
            self._checkpoint_exporter.export(
                attn_metadata.checkpoint,
                raw_qkv=mixed_qkv,
                conv_state=conv_state[..., : conv_weights.size(1) - 1],
                cu_seqlens=attn_metadata.non_spec_query_start_loc,
            )
        elif attn_metadata.checkpoint is not None and (
            attn_metadata.flashinfer_checkpoint_plan is None
        ):
            raise RuntimeError("GDN prefill checkpoints need a DeepKLOX plan")
        else:
            native_plan = attn_metadata.flashinfer_checkpoint_plan
            state_checkpoints = None
            if native_plan is not None:
                # DeepKLOX chunk_gated_delta_rule writes every interval state
                # without checkpoint_state_indices; batches with skipped slots
                # use deepklox_checkpoint_plan above.
                assert native_plan.slots is None
                from vllm.v1.worker.workspace import current_workspace_manager

                (state_checkpoints,) = current_workspace_manager().get_simultaneous(
                    self._checkpoint_buffer_spec
                )
                state_checkpoints = state_checkpoints[: native_plan.num_checkpoints]
            output, final_state = _deepklox_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=a[batch_size:],
                beta=b[batch_size:],
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=query_start_loc.to(torch.int64),
                use_fused_gdn_gating=True,
                A_log=self.A_log.contiguous(),
                dt_bias=self.dt_bias.contiguous(),
                use_qk_l2norm_in_kernel=True,
                output=prefill_out,
                state_checkpoints=state_checkpoints,
                checkpoint_cu_starts=(
                    None if native_plan is None else native_plan.cu_starts
                ),
                checkpoint_every_n_tokens=(
                    0 if native_plan is None else native_plan.every_n_tokens
                ),
            )
            ssm_state.index_copy_(0, state_indices_long, final_state)
            if native_plan is not None:
                assert attn_metadata.checkpoint is not None
                assert attn_metadata.non_spec_query_start_loc is not None
                self._checkpoint_exporter.export(
                    attn_metadata.checkpoint,
                    raw_qkv=mixed_qkv,
                    conv_state=conv_state[..., : conv_weights.size(1) - 1],
                    cu_seqlens=attn_metadata.non_spec_query_start_loc,
                    recurrent_checkpoint=state_checkpoints,
                    recurrent_state=ssm_state,
                    recurrent_rows=native_plan.rows,
                )
        if non_spec_token_indices is not None:
            core_attn_out.index_copy_(0, non_spec_token_indices[batch_size:], output)
        elif prefill_out is None:
            core_attn_out[out_offset + batch_size : num_actual_tokens].copy_(output)


def _gdn_attention_core_xpu_impl(
    core_attn_out: torch.Tensor,
    z: torch.Tensor | None,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    layer_name: str,
) -> None:
    """Custom op wrapping the XPU GDN kernel (DeepKLOX or SYCL) for torch.compile."""
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    forward_context = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    attn_metadata_raw = forward_context.attn_metadata

    if attn_metadata_raw is None:
        if self._exports_checkpoints and _DEEPKLOX_GDN_CHECKPOINT_ALIGNMENT is not None:
            from vllm.v1.worker.workspace import current_workspace_manager

            # Size the checkpoint workspace while profiling; it is locked later.
            current_workspace_manager().get_simultaneous(self._checkpoint_buffer_spec)
        core_attn_out.zero_()
        if z is not None:
            z.zero_()
        return

    assert isinstance(attn_metadata_raw, dict)
    attn_metadata = attn_metadata_raw[self.prefix]
    assert isinstance(attn_metadata, GDNAttentionMetadata)

    num_actual_tokens = attn_metadata.num_actual_tokens
    num_accepted_tokens = attn_metadata.num_accepted_tokens

    num_prefills = attn_metadata.num_prefills
    num_decodes = attn_metadata.num_decodes
    num_spec_decodes = attn_metadata.num_spec_decodes

    if num_prefills == 0 and num_decodes == 0 and num_spec_decodes == 0:
        core_attn_out.zero_()
        if z is not None:
            z.zero_()
        return

    has_initial_state = attn_metadata.has_initial_state

    non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
    non_spec_token_indx = attn_metadata.non_spec_token_indx
    non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
    non_spec_state_indices_tensor = (
        non_spec_state_indices_tensor.contiguous()
        if non_spec_state_indices_tensor is not None
        else None
    )

    spec_query_start_loc = attn_metadata.spec_query_start_loc
    spec_token_indx = attn_metadata.spec_token_indx
    spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501

    spec_sequence_masks = attn_metadata.spec_sequence_masks
    if spec_sequence_masks is not None:
        if non_spec_token_indx is not None:
            non_spec_token_indx = non_spec_token_indx.to(torch.int32)
        if spec_token_indx is not None:
            spec_token_indx = spec_token_indx.to(torch.int32)

    conv_weights = self.conv1d.weight.view(
        self.conv1d.weight.size(0), self.conv1d.weight.size(2)
    )

    if _can_use_deepklox_gdn(
        self,
        projected_states_qkvz,
        projected_states_ba,
        attn_metadata,
    ):
        logger.info_once("Using DeepKLOX fused GDN kernels for prefill/decode/MTP.")
        _deepklox_gdn_attention_core_xpu(
            self,
            core_attn_out,
            z,
            projected_states_qkvz,
            projected_states_ba,
            attn_metadata,
        )
        return
    # Only the DeepKLOX path writes every row of the torch.empty output.
    core_attn_out.zero_()
    is_xe3p_arch = getattr(torch.ops._xpu_C, "is_xe3p_arch", None)
    if (is_xe3p_arch is not None and is_xe3p_arch()) or not hasattr(
        torch.ops._xpu_C, "gdn_attention"
    ):
        raise RuntimeError(
            "DeepKLOX GDN kernel cannot serve this batch and "
            "torch.ops._xpu_C.gdn_attention is unavailable on this XPU."
        )
    if z is None:
        # The SYCL kernel always writes the gate; the caller does not read it.
        z = torch.empty_like(core_attn_out)

    # Only passed when set, so kernels without checkpoint support still work.
    checkpoint_kwargs: dict[str, torch.Tensor] = {}
    checkpoint = attn_metadata.checkpoint
    if checkpoint is not None:
        assert non_spec_query_start_loc is not None
        num_pad_rows = (
            non_spec_query_start_loc.numel() - 1 - checkpoint.checkpoint_offsets.numel()
        )
        checkpoint_kwargs = {
            "checkpoint_offsets": torch.nn.functional.pad(
                checkpoint.checkpoint_offsets, (0, num_pad_rows)
            ),
            "checkpoint_state_indices": torch.nn.functional.pad(
                checkpoint.state_indices.to(torch.int32), (0, num_pad_rows)
            ),
        }

    torch.ops._xpu_C.gdn_attention(
        core_attn_out,
        z,
        projected_states_qkvz,
        projected_states_ba,
        self.num_k_heads,
        self.num_v_heads,
        self.head_k_dim,
        self.head_v_dim,
        conv_state=self.kv_cache[0],
        ssm_state=self.kv_cache[1],
        conv_weights=conv_weights,
        conv_bias=self.conv1d.bias,
        activation=self.activation,
        A_log=self.A_log,
        dt_bias=self.dt_bias,
        num_prefills=num_prefills,  # type: ignore[attr-defined]
        num_decodes=num_decodes,  # type: ignore[attr-defined]
        num_spec_decodes=num_spec_decodes,  # type: ignore[attr-defined]
        has_initial_state=has_initial_state,  # type: ignore[attr-defined]
        non_spec_query_start_loc=non_spec_query_start_loc,  # type: ignore[attr-defined]
        non_spec_token_indx=non_spec_token_indx,  # type: ignore[attr-defined]
        non_spec_state_indices_tensor=non_spec_state_indices_tensor,  # type: ignore[attr-defined]
        spec_query_start_loc=spec_query_start_loc,  # type: ignore[attr-defined]
        spec_token_indx=spec_token_indx,  # type: ignore[attr-defined]
        spec_state_indices_tensor=spec_state_indices_tensor,
        num_accepted_tokens=num_accepted_tokens,  # type: ignore[attr-defined]
        num_actual_tokens=num_actual_tokens,  # type: ignore[attr-defined]
        tp_size=self.tp_size,
        reorder_input=not self.gqa_interleaved_layout,
        **checkpoint_kwargs,
    )


def _xpu_ops_deepseek_scaling_rope_impl(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    offsets: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    rotary_dim: int,
    is_neox_style: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert key is not None
    return torch.ops._xpu_C.deepseek_scaling_rope(
        positions, query, key, offsets, cos_sin_cache, rotary_dim, is_neox_style
    )


def _xpu_ops_deepseek_scaling_rope_fake(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    offsets: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    rotary_dim: int,
    is_neox_style: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return query, key


def _xpu_apply_rotary_emb_impl(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_neox_style: bool,
) -> torch.Tensor:
    return apply_rotary_emb(x, cos, sin, is_neox_style)


def _xpu_apply_rotary_emb_fake(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_neox_style: bool,
) -> torch.Tensor:
    return torch.empty_like(x)


def _xpu_fp8_bmm_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """XPU FP8 batched GEMM implementation for `torch.ops.vllm.xpu_fp8_bmm`.

    Computes batched matrix multiplication over the leading group dimension:
    `[G, M, K] @ [G, K, N] -> [G, M, N]`.

    Args:
        a: FP8 activation tensor with shape `[G, M, K]`.
            Does not need to be contiguous.
        b: FP8 weight tensor with shape `[G, K, N]`.
            Does not need to be contiguous.
        out_dtype: Output dtype accepted by the kernel (typically
            `torch.bfloat16` for the DeepSeek-V4 O-proj path).
        a_scale: Activation scale tensor for `a`.
            In current DeepSeek-V4 XPU usage it is block-scaled with shape
            `[G, M, K/bs]` (`bs` is the quant block size, e.g. 128).
            Must be contiguous.
        b_scale: Weight scale tensor for `b`.
            In current DeepSeek-V4 XPU usage it is block-scaled with shape
            `[G, K/bs, N/bs]` (`bs` is the quant block size, e.g. 128).
            Must be contiguous.
        bias: Optional bias tensor. Pass `None` when no bias is required.

    Returns:
        Output tensor with shape `[G, M, N]` and dtype `out_dtype`.

    Notes:
        This implementation centralizes access to
        `torch.ops._xpu_C.fp8_bmm`. Both scales must be contiguous, while
        `a` and `b` may be non-contiguous views.

    """
    return torch.ops._xpu_C.fp8_bmm(a, b, out_dtype, a_scale, b_scale, bias)


def _xpu_fp8_bmm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    # [G, M, K] @ [G, K, N] => [G, M, N]
    return torch.empty(
        (a.shape[0], a.shape[1], b.shape[2]),
        dtype=out_dtype,
        device=a.device,
    )


def _xpu_fp8_mqa_logits_impl(
    q: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    return torch.ops._xpu_C.fp8_mqa_logits(
        q,
        k_quant,
        k_scale,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
    )


def _xpu_fp8_mqa_logits_fake(
    q: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(
        (q.shape[0], k_quant.shape[0]),
        dtype=torch.float32,
        device=q.device,
    )


def _xpu_fp8_paged_mqa_logits_impl(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    return torch.ops._xpu_C.fp8_paged_mqa_logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
    )


def _xpu_fp8_paged_mqa_logits_fake(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    batch_size, next_n = q.shape[:2]
    return torch.empty(
        (batch_size * next_n, max_model_len),
        dtype=torch.float32,
        device=q.device,
    )


def _topk_topp_sample_impl(
    random_sampled: torch.Tensor,
    logits_to_return: torch.Tensor | None,
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    logprobs_mode: str,
    seeds: torch.Tensor | None,
    lambda_: float = 1.0,
) -> None:
    torch.ops._xpu_C.topk_topp_sampler(
        random_sampled, logits_to_return, logits, k, p, logprobs_mode, seeds, lambda_
    )
    return


def _topk_topp_sample_fake(
    random_sampled: torch.Tensor,
    logits_to_return: torch.Tensor | None,
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    logprobs_mode: str,
    seeds: torch.Tensor | None,
    lambda_: float = 1.0,
) -> None:
    return


def _xpu_deepseek_fused_indexer_q_rope_fp8_impl(
    index_q: torch.Tensor,
    positions: torch.Tensor,
    index_q_cos_sin_cache: torch.Tensor,
    index_weights: torch.Tensor,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    index_q_fp8: torch.Tensor,
    index_weights_out: torch.Tensor,
) -> None:
    """Fused RoPE + FP8 quant of the DeepSeek-V4 sparse-indexer Q (XPU).
    Writes `index_q_fp8` and `index_weights_out` in place (no return).
    Requires head_dim=128, rope_dim=64, and num_heads divisible by 2.

    Args:
        index_q: (T, H, 128) bfloat16 Q before RoPE. Contiguous.
        positions: (T,) int64 absolute token positions.
        index_q_cos_sin_cache: (max_pos, 64) float32 RoPE cos/sin cache.
        index_weights: (T, H) bfloat16 raw indexer weights.
        index_weights_softmax_scale: scalar softmax scale.
        index_weights_head_scale: scalar per-head scale.
        index_q_fp8: (T, H, 128) fp8 (e4m3) output, preallocated. [written]
        index_weights_out: (T, H) float32 output, preallocated;
            = index_weights * q_scale * softmax_scale * head_scale (the
            per-(token, head) q_scale is folded in here). [written]

    """
    torch.ops._xpu_C.deepseek_fused_indexer_q_rope_fp8(
        index_q,
        positions,
        index_q_cos_sin_cache,
        index_weights,
        index_weights_softmax_scale,
        index_weights_head_scale,
        index_q_fp8,
        index_weights_out,
    )


def _xpu_deepseek_fused_indexer_q_rope_mxfp4_impl(
    index_q: torch.Tensor,
    positions: torch.Tensor,
    index_q_cos_sin_cache: torch.Tensor,
    index_weights: torch.Tensor,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    index_q_packed: torch.Tensor,
    index_q_scale: torch.Tensor,
    index_weights_out: torch.Tensor,
) -> None:
    """Fused RoPE + MXFP4 quant of the DeepSeek-V4 sparse-indexer Q (XPU).
    Writes `index_q_packed`, `index_q_scale` and `index_weights_out` in
    place (no return). Requires head_dim=128, rope_dim=64, and num_heads
    divisible by 4.

    Args:
        index_q: (T, H, 128) bfloat16 Q before RoPE. Contiguous.
        positions: (T,) int64 absolute token positions.
        index_q_cos_sin_cache: (max_pos, 64) float32 RoPE cos/sin cache.
        index_weights: (T, H) bfloat16 raw indexer weights.
        index_weights_softmax_scale: scalar softmax scale.
        index_weights_head_scale: scalar per-head scale.
        index_q_packed: (T, H, 64) uint8 packed E2M1 nibbles (2 per byte),
            preallocated. [written]
        index_q_scale: (T, H, 4) uint8 ue8m0 per-block (32-elem) scales,
            preallocated. [written]
        index_weights_out: (T, H) float32 output, preallocated;
            = index_weights * softmax_scale * head_scale (no q_scale folded;
            per-block scales live in index_q_scale). [written]

    """
    torch.ops._xpu_C.deepseek_fused_indexer_q_rope_mxfp4(
        index_q,
        positions,
        index_q_cos_sin_cache,
        index_weights,
        index_weights_softmax_scale,
        index_weights_head_scale,
        index_q_packed,
        index_q_scale,
        index_weights_out,
    )


def _xpu_mxfp8_quantize_impl(
    x: torch.Tensor, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    MXFP8_BLOCK_SIZE = 32
    assert x.shape[-1] % MXFP8_BLOCK_SIZE == 0
    if dtype is not None:
        assert dtype in (torch.float8_e4m3fn, torch.float8_e5m2), (
            f"Unsupported dtype for xpu_mxfp8_quantize: {dtype}. "
            f"Expected torch.float8_e4m3fn or torch.float8_e5m2."
        )
    else:
        dtype = current_platform.fp8_dtype()

    finfo = torch.finfo(dtype)
    fp8_min = finfo.min
    fp8_max = finfo.max
    eps = 1e-10

    x_q = torch.empty_like(x, device=x.device, dtype=dtype)
    shape = x.shape[:-1] + (x.shape[-1] // MXFP8_BLOCK_SIZE,)
    x_s = torch.empty(shape, device=x.device, dtype=torch.float32)
    torch.ops._C.per_token_group_fp8_quant(
        x,
        x_q,
        x_s,
        MXFP8_BLOCK_SIZE,
        eps,
        fp8_min,
        fp8_max,
        True,
        False,
        False,  # dummy_is_scale_transposed, dummy_is_tma_aligned
    )
    x_s = x_s.to(torch.float8_e8m0fnu)
    return x_q, x_s


def _xpu_mxfp8_quantize_fake(
    x: torch.Tensor, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if dtype is None:
        dtype = current_platform.fp8_dtype()

    MXFP8_BLOCK_SIZE = 32

    shape = x.shape[:-1] + (x.shape[-1] // MXFP8_BLOCK_SIZE,)
    x_s = torch.zeros(shape, device=x.device, dtype=torch.float32)

    return x.to(dtype), x_s.to(torch.float8_e8m0fnu)


def _xpu_mxfp4_quantize_impl(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    MXFP4_BLOCK_SIZE = 32
    eps = 1e-10
    assert x.ndim == 2, "input must be 2-D"
    assert x.shape[-1] % MXFP4_BLOCK_SIZE == 0, (
        f"last dimension {x.shape[-1]} must be divisible by group_size "
        f"{MXFP4_BLOCK_SIZE}"
    )
    assert x.is_contiguous(), "input groups must be contiguous"

    M, N = x.shape

    # Packed FP4 output: two nibbles per byte
    x_q = torch.empty(M, N // 2, device=x.device, dtype=torch.uint8)
    x_s = torch.empty(M, N // MXFP4_BLOCK_SIZE, device=x.device, dtype=torch.float32)

    torch.ops._C.per_token_group_quant_mxfp4(x, x_q, x_s, MXFP4_BLOCK_SIZE, eps)

    x_q = x_q.view(torch.float4_e2m1fn_x2)
    x_s = x_s.to(dtype=torch.float8_e8m0fnu, memory_format=torch.preserve_format)
    return x_q, x_s


def _xpu_mxfp4_quantize_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    MXFP4_BLOCK_SIZE = 32
    M, N = x.shape

    # Packed FP4 output: two nibbles per byte
    x_q = torch.empty(M, N // 2, device=x.device, dtype=torch.uint8)
    x_s = torch.empty(M, N // MXFP4_BLOCK_SIZE, device=x.device, dtype=torch.float32)

    x_q = x_q.view(torch.float4_e2m1fn_x2)
    x_s = x_s.to(dtype=torch.float8_e8m0fnu, memory_format=torch.preserve_format)
    return x_q, x_s


def _xpu_fused_input_norm_impl(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    visual_dtype: torch.dtype,
) -> torch.Tensor:
    patches, size = x.shape
    out = torch.empty(
        (patches, size),
        dtype=visual_dtype,
        device=x.device,
    )
    torch.ops._xpu_C.fused_input_norm(out, x.contiguous(), weight, bias)
    return out


def _xpu_fused_input_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    visual_dtype: torch.dtype,
) -> torch.Tensor:
    patches, size = x.shape
    out = torch.empty(
        (patches, size),
        dtype=visual_dtype,
        device=x.device,
    )
    return out


# Global flag to ensure ops are registered only once
_OPS_REGISTERED = False


def _multimodal_rotary_embedding_impl(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    mrope_section: list[int],
    mrope_interleaved: bool,
) -> None:
    torch.ops._xpu_C.multimodal_rotary_embedding(
        positions,
        query,
        key,
        head_size,
        cos_sin_cache,
        is_neox,
        mrope_section,
        mrope_interleaved,
    )


class xpu_ops:
    @staticmethod
    @functools.cache
    def supports_fp8_compute() -> bool:
        """Whether the device computes FP8 natively (Xe3p: CRI, Nova Lake-P);
        older XPUs convert FP8 to 16-bit. False if the installed
        vllm-xpu-kernels lacks the arch query."""
        try:
            return bool(torch.ops._xpu_C.is_xe3p_arch())
        except (AttributeError, RuntimeError):
            return False

    @staticmethod
    @torch.compile
    def dynamic_per_token_int8_quant_ref(
        input: torch.Tensor, use_sym_quant: bool, bits: int
    ):
        original_sizes = input.size()
        # view is not safe in torch.compile if input is not contiguous
        input = input.reshape(
            -1, original_sizes[-1]
        )  # Flatten except for the last dimension
        qmin = -(2 ** (bits - 1)) if use_sym_quant else 0
        qmax = 2 ** (bits - 1) - 1 if use_sym_quant else 2**bits - 1
        min_val = torch.min(input, dim=-1)[0].to(dtype=torch.float32).unsqueeze(-1)
        max_val = torch.max(input, dim=-1)[0].to(dtype=torch.float32).unsqueeze(-1)
        if use_sym_quant:
            scale = (
                torch.maximum(torch.abs(min_val), torch.abs(max_val)) / qmax
            ).clamp(min=1e-5)
            zero_point = torch.zeros_like(scale).to(dtype=torch.int32)
        else:
            scale = ((max_val - min_val) / qmax).clamp(min=1e-5)
            zero_point = -1 * torch.round(min_val / scale).to(dtype=torch.int32)
        scale = scale.to(dtype=input.dtype)
        quantized = torch.clamp(
            torch.round(input / scale.to(dtype=torch.float32) + zero_point),
            qmin,
            qmax,
        ).to(dtype=torch.int8 if use_sym_quant else torch.uint8)
        return (
            quantized.view(original_sizes),
            scale.view(original_sizes[:-1] + (1,)),
            zero_point.view(original_sizes[:-1] + (1,)),
        )

    @staticmethod
    def flash_attn_varlen_func(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float | None = None,
        causal: bool = False,
        out: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        alibi_slopes: torch.Tensor | None = None,
        window_size: list[int] | None = None,
        softcap: float | None = 0.0,
        seqused_k: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        # passed in qwen vl
        dropout_p: float = 0.0,
        num_splits=0,
        # The following parameters are not used in xpu kernel currently,
        # we keep API compatible to CUDA's.
        scheduler_metadata=None,
        fa_version: int = 2,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        return_softmax_lse: bool | None = False,
        s_aux: torch.Tensor | None = None,
        return_attn_probs: bool | None = False,
        dynamic_causal: torch.Tensor | None = None,
        mask_mod: Callable | None = None,
        aux_tensors: list | None = None,
        is_mix_batch: bool = True,
        bidir_range: torch.Tensor | None = None,
        bidir_clamp: bool = False,
        **kwargs,
    ):
        assert cu_seqlens_k is not None or seqused_k is not None, (
            "cu_seqlens_k or seqused_k must be provided"
        )
        assert cu_seqlens_k is None or seqused_k is None, (
            "cu_seqlens_k and seqused_k cannot be provided at the same time"
        )
        assert block_table is None or seqused_k is not None, (
            "when enable block_table, seqused_k is needed"
        )
        assert block_table is not None or cu_seqlens_k is not None, (
            "when block_table is disabled, cu_seqlens_k is needed"
        )
        if out is None:
            out = torch.empty(
                q.shape[:-1] + (v.shape[-1],),
                dtype=q.dtype,
                device=q.device,
            )
        real_window_size: tuple[int, int]
        if window_size is None:
            real_window_size = (-1, -1)
        else:
            assert len(window_size) == 2
            real_window_size = (window_size[0], window_size[1])  # noqa: F841

        return flash_attn_varlen_func(
            out=out,
            q=q,
            k=k,
            v=v,
            num_splits_kv=num_splits if num_splits > 0 else None,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            block_table=block_table,
            s_aux=s_aux,
            window_size=real_window_size,
            alibi_slopes=alibi_slopes,
            softcap=softcap,
            return_softmax_lse=return_softmax_lse,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            dynamic_causal=dynamic_causal,
            is_mix_batch=is_mix_batch,
            bidir_range=bidir_range,
            bidir_clamp=bidir_clamp,
        )

    @staticmethod
    def get_scheduler_metadata(
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
        num_heads_q,
        num_heads_kv,
        headdim,
        cache_seqlens: torch.Tensor,
        qkv_dtype=torch.bfloat16,
        headdim_v=None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k_new: torch.Tensor | None = None,
        cache_leftpad: torch.Tensor | None = None,
        page_size: int | None = None,
        max_seqlen_k_new=0,
        causal=False,
        window_size=(-1, -1),  # -1 means infinite context window
        has_softcap=False,
        num_splits=0,  # Can be tuned for speed
        pack_gqa=None,  # Can be tuned for speed
        sm_margin=0,  # Can be tuned if some SMs are used for communication
    ) -> None:
        logger.warning_once(
            "get_scheduler_metadata is not implemented for xpu_ops, returning None."
        )
        return None

    @staticmethod
    def mhc_pre(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
        fn_split: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        args: tuple[Any, ...] = (
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
        if fn_split is not None:
            args += (norm_weight, norm_eps, fn_split)
        elif norm_weight is not None and MHC_FUSED_NORM_SUPPORTED:
            args += (norm_weight, norm_eps)
        return _mhc_pre(*args)

    @staticmethod
    def mhc_pre_delayed(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        pre_mix: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert _mhc_pre_delayed is not None
        return _mhc_pre_delayed(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix,
            norm_weight,
            norm_eps,
        )

    @staticmethod
    def mhc_fused_post_pre_delayed(
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        pre_mix: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert _mhc_fused_post_pre_delayed is not None
        return _mhc_fused_post_pre_delayed(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix,
            norm_weight,
            norm_eps,
        )

    @staticmethod
    def mhc_post(
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        return _mhc_post(x, residual, post_layer_mix, comb_res_mix)

    @staticmethod
    def hc_head_fused(
        hs_flat: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_norm_eps: float,
        hc_eps: float,
    ) -> torch.Tensor:
        num_tokens, _, hidden_size = hs_flat.shape
        out = torch.empty(
            num_tokens,
            hidden_size,
            dtype=torch.bfloat16,
            device=hs_flat.device,
        )
        _hc_head_fused(hs_flat, hc_fn, hc_scale, hc_base, out, rms_norm_eps, hc_eps)
        return out

    @staticmethod
    def mhc_fused_post_pre(
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
        fn_split: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        args: tuple[Any, ...] = (
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
        if fn_split is not None:
            args += (norm_weight, norm_eps, fn_split)
        elif norm_weight is not None and MHC_FUSED_NORM_SUPPORTED:
            args += (norm_weight, norm_eps)
        return _mhc_fused_post_pre(*args)

    @staticmethod
    def fp8_fp4_mqa_logits(
        q: torch.Tensor,
        q_scale: torch.Tensor | None,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        cu_seqlen_ks: torch.Tensor,
        cu_seqlen_ke: torch.Tensor,
        clean_logits: bool = True,
    ) -> torch.Tensor:
        assert _deepklox_fp8_fp4_mqa_logits is not None
        return _deepklox_fp8_fp4_mqa_logits(
            (q, q_scale),
            (k, k_scale),
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            clean_logits=clean_logits,
        )

    @staticmethod
    def fp8_fp4_paged_mqa_logits(
        q: torch.Tensor,
        q_scale: torch.Tensor | None,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_tables: torch.Tensor,
        schedule_metadata: torch.Tensor | None,
        max_model_len: int,
        clean_logits: bool = True,
    ) -> torch.Tensor:
        assert _deepklox_fp8_fp4_paged_mqa_logits is not None
        return _deepklox_fp8_fp4_paged_mqa_logits(
            (q, q_scale),
            kv_cache,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len=max_model_len,
            clean_logits=clean_logits,
        )

    @staticmethod
    def has_deepklox_sparse_mqa_logits() -> bool:
        return _DEEPKLOX_AVAILABLE

    @staticmethod
    def get_sparse_mqa_logits_metadata(
        cu_seqlen_ks: torch.Tensor,
        cu_seqlen_ke: torch.Tensor,
        num_kv_tokens: int,
        sparse_block_indices: torch.Tensor,
        qk_dtype: torch.dtype,
        sparse_block_kv: int,
        use_unaligned_ks: bool = False,
    ) -> torch.Tensor:
        assert _deepklox_sparse_mqa_meta is not None
        return _deepklox_sparse_mqa_meta(
            cu_seqlen_ks,
            cu_seqlen_ke,
            num_kv_tokens,
            sparse_block_indices,
            qk_dtype,
            sparse_block_kv,
            use_unaligned_ks,
        )

    @staticmethod
    def fp8_fp4_sparse_mqa_logits(
        q: torch.Tensor,
        q_scale: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        metadata: torch.Tensor,
        num_sparse_blocks: int,
        sparse_block_kv: int,
        use_unaligned_ks: bool = False,
    ) -> torch.Tensor:
        assert _deepklox_sparse_mqa_logits is not None
        return _deepklox_sparse_mqa_logits(
            (q, q_scale),
            (k, k_scale),
            weights,
            metadata,
            num_sparse_blocks,
            sparse_block_kv,
            use_unaligned_ks,
        )

    @staticmethod
    def get_paged_sparse_mqa_logits_metadata(
        context_lens: torch.Tensor,
        block_tables: torch.Tensor,
        indices: torch.Tensor,
        page_kv: int,
        sparse_block_indices: torch.Tensor,
        qk_dtype: torch.dtype,
        sparse_block_kv: int,
    ) -> torch.Tensor:
        assert _deepklox_paged_sparse_mqa_meta is not None
        return _deepklox_paged_sparse_mqa_meta(
            context_lens,
            block_tables,
            indices,
            page_kv,
            sparse_block_indices,
            qk_dtype,
            sparse_block_kv,
        )

    @staticmethod
    def fp8_fp4_paged_sparse_mqa_logits(
        q: torch.Tensor,
        q_scale: torch.Tensor,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        metadata: torch.Tensor,
        num_sparse_blocks: int,
        sparse_block_kv: int,
    ) -> torch.Tensor:
        assert _deepklox_paged_sparse_mqa_logits is not None
        return _deepklox_paged_sparse_mqa_logits(
            (q, q_scale),
            kv_cache,
            weights,
            metadata,
            num_sparse_blocks,
            sparse_block_kv,
        )

    @staticmethod
    def sparse_mla_decode(
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        extra_kv_cache: torch.Tensor | None,
        swa_only: bool,
        indices: torch.Tensor,
        topk_length: torch.Tensor | None,
        extra_indices: torch.Tensor | None,
        extra_topk_length: torch.Tensor | None,
        head_dim: int,
        nope_head_dim: int,
        rope_head_dim: int,
        attn_sink: float | torch.Tensor | None,
        softmax_scale: float,
        output: torch.Tensor,
    ) -> None:
        if _DEEPKLOX_AVAILABLE:
            assert _deepklox_flash_mla_with_kvcache is not None
            kv_cache_4d = kv_cache.unsqueeze(-2).view(torch.float8_e4m3fn)
            extra_kv_cache_4d = (
                extra_kv_cache.unsqueeze(-2).view(torch.float8_e4m3fn)
                if extra_kv_cache is not None
                else None
            )
            q_4d = q.unsqueeze(1)
            out_4d = output.unsqueeze(1)
            _deepklox_flash_mla_with_kvcache(
                q=q_4d,
                k_cache=kv_cache_4d,
                block_table=None,
                cache_seqlens=None,
                head_dim_v=head_dim,
                tile_scheduler_metadata=None,
                is_fp8_kvcache=True,
                indices=indices,
                topk_length=topk_length,
                softmax_scale=softmax_scale,
                attn_sink=attn_sink,
                extra_k_cache=extra_kv_cache_4d if not swa_only else None,
                extra_indices_in_kvcache=extra_indices if not swa_only else None,
                extra_topk_length=extra_topk_length if not swa_only else None,
                out=out_4d,
            )
        else:
            from vllm.models.deepseek_v4.xpu.xpu_sparse_decode_fp8 import (
                xpu_sparse_decode_fp8 as _xpu_sparse_decode_fp8,
            )

            _xpu_sparse_decode_fp8(
                q=q,
                kv_cache=extra_kv_cache,
                swa_kv_cache=kv_cache,
                swa_only=swa_only,
                topk_indices=extra_indices,
                topk_lens=extra_topk_length,
                swa_indices=indices,
                swa_lens=topk_length,
                attn_sink=attn_sink,
                softmax_scale=softmax_scale,
                head_dim=head_dim,
                nope_head_dim=nope_head_dim,
                rope_head_dim=rope_head_dim,
                out=output,
            )

    @staticmethod
    def sparse_mla_prefill(
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        sm_scale: float,
        d_v: int,
        attn_sink: torch.Tensor | None = None,
        topk_length: torch.Tensor | None = None,
        return_softmax_lse: bool = True,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if _DEEPKLOX_AVAILABLE:
            assert _deepklox_flash_mla_sparse_fwd is not None
            out, _, _ = _deepklox_flash_mla_sparse_fwd(
                q=q,
                kv=kv,
                indices=indices,
                sm_scale=sm_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=topk_length,
                return_softmax_lse=return_softmax_lse,
                out=output,
            )
        else:
            from vllm.v1.attention.ops.xpu_mla_sparse import (
                triton_bf16_mla_sparse_interface as _triton_bf16_mla_sparse_interface,
            )

            out, _, _ = _triton_bf16_mla_sparse_interface(
                q=q,
                kv=kv,
                indices=indices,
                sm_scale=sm_scale,
                d_v=d_v,
                block_dpe=q.shape[-1] - d_v,
                attn_sink=attn_sink,
            )
            if output is not None:
                output.copy_(out)
                out = output
        return out

    @staticmethod
    def deepseek_qnorm_rope_kv_insert(
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        eps: float,
        block_size: int,
        kv_cache_dtype: str = "fp8_ds_mla",
    ) -> None:
        torch.ops._xpu_C.deepseek_qnorm_rope_kv_insert(
            q,
            kv,
            kv_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            eps,
            block_size,
            kv_cache_dtype,
        )

    @staticmethod
    def has_qnorm_rope_kv_quant_insert() -> bool:
        return _DEEPKLOX_AVAILABLE

    @staticmethod
    def qnorm_rope_kv_quant_insert(
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        q_head_padded: int,
        eps: float,
        block_size: int,
        apply_q_norm: bool = True,
        kv_mxfp8: bool = False,
        apply_q_rope: bool = True,
        is_q_interleaved: bool = False,
    ) -> torch.Tensor:
        assert _deepklox_qnorm_rope_kv_insert is not None
        return _deepklox_qnorm_rope_kv_insert(
            q,
            kv,
            kv_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            q_head_padded,
            eps,
            block_size,
            apply_q_norm,
            kv_mxfp8,
            apply_q_rope,
            is_q_interleaved,
        )

    @staticmethod
    def deepseek_inv_rope_fp8_quant(
        attn_output: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        n_groups: int,
        heads_per_group: int,
        nope_dim: int,
        rope_dim: int,
        use_mxfp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops._xpu_C.deepseek_inv_rope_fp8_quant(
            attn_output,
            positions,
            cos_sin_cache,
            n_groups=n_groups,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            use_mxfp8=use_mxfp8,
        )

    @staticmethod
    def register_ops_once() -> None:
        global _OPS_REGISTERED
        if not _OPS_REGISTERED:
            # register all the custom ops here
            if hasattr(torch.ops._C, "gemma_rms_norm"):
                direct_register_custom_op(
                    op_name="xpu_gemma_rms_norm",
                    op_func=_gemma_rms_norm_impl,
                    mutates_args=["out"],
                )

                direct_register_custom_op(
                    op_name="xpu_fused_add_gemma_rms_norm",
                    op_func=_fused_add_gemma_rms_norm_impl,
                    mutates_args=["input", "residual"],
                )

            if hasattr(torch.ops._C, "layer_norm"):
                direct_register_custom_op(
                    op_name="xpu_layer_norm",
                    op_func=_layer_norm_impl,
                    mutates_args=["out"],
                )

                direct_register_custom_op(
                    op_name="xpu_fused_add_layer_norm",
                    op_func=_fused_add_layer_norm_impl,
                    mutates_args=["input", "residual"],
                )

            if hasattr(torch.ops._C, "nemotron_layer_norm"):
                direct_register_custom_op(
                    op_name="xpu_nemotron_layer_norm",
                    op_func=_nemotron_layer_norm_impl,
                    mutates_args=["out"],
                )

                direct_register_custom_op(
                    op_name="xpu_fused_add_nemotron_layer_norm",
                    op_func=_fused_add_nemotron_layer_norm_impl,
                    mutates_args=["input", "residual"],
                )

            direct_register_custom_op(
                op_name="xpu_ops_deepseek_scaling_rope",
                op_func=_xpu_ops_deepseek_scaling_rope_impl,
                mutates_args=[],
                fake_impl=_xpu_ops_deepseek_scaling_rope_fake,
                dispatch_key=current_platform.dispatch_key,
            )

            direct_register_custom_op(
                op_name="xpu_apply_rotary_emb",
                op_func=_xpu_apply_rotary_emb_impl,
                fake_impl=_xpu_apply_rotary_emb_fake,
            )

            direct_register_custom_op(
                op_name="xpu_mxfp8_quantize",
                op_func=_xpu_mxfp8_quantize_impl,
                fake_impl=_xpu_mxfp8_quantize_fake,
            )

            direct_register_custom_op(
                op_name="xpu_mxfp4_quantize",
                op_func=_xpu_mxfp4_quantize_impl,
                fake_impl=_xpu_mxfp4_quantize_fake,
            )

            direct_register_custom_op(
                op_name="xpu_fp8_bmm",
                op_func=_xpu_fp8_bmm_impl,
                fake_impl=_xpu_fp8_bmm_fake,
            )

            direct_register_custom_op(
                op_name="xpu_fp8_mqa_logits",
                op_func=_xpu_fp8_mqa_logits_impl,
                fake_impl=_xpu_fp8_mqa_logits_fake,
            )

            direct_register_custom_op(
                op_name="xpu_fp8_paged_mqa_logits",
                op_func=_xpu_fp8_paged_mqa_logits_impl,
                fake_impl=_xpu_fp8_paged_mqa_logits_fake,
            )

            direct_register_custom_op(
                op_name="gdn_attention_core_xpu",
                op_func=eager_break_during_capture(_gdn_attention_core_xpu_impl),
                mutates_args=["core_attn_out", "z"],
            )

            direct_register_custom_op(
                op_name="xpu_topk_topp_sampler",
                op_func=_topk_topp_sample_impl,
                fake_impl=_topk_topp_sample_fake,
            )

            direct_register_custom_op(
                op_name="xpu_deepseek_fused_indexer_q_rope_fp8",
                op_func=_xpu_deepseek_fused_indexer_q_rope_fp8_impl,
                mutates_args=["index_q_fp8", "index_weights_out"],
            )

            direct_register_custom_op(
                op_name="xpu_deepseek_fused_indexer_q_rope_mxfp4",
                op_func=_xpu_deepseek_fused_indexer_q_rope_mxfp4_impl,
                mutates_args=[
                    "index_q_packed",
                    "index_q_scale",
                    "index_weights_out",
                ],
            )

            direct_register_custom_op(
                op_name="xpu_fused_input_norm",
                op_func=_xpu_fused_input_norm_impl,
                fake_impl=_xpu_fused_input_norm_fake,
            )

            direct_register_custom_op(
                op_name="xpu_multimodal_rotary_embedding",
                op_func=_multimodal_rotary_embedding_impl,
                mutates_args=["query", "key"],
            )

            _OPS_REGISTERED = True


xpu_ops.register_ops_once()
