# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 Gated DeltaProduct on ROCm."""

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, VllmConfig
from vllm.config.model import ModelDType
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    create_conv_temporal_state_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    tensor_cache,
)
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    async_tensor_h2d,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.kv_cache_interface import MambaSpec


@triton.jit(do_not_specialize=["logits_token_stride"])
def _gdp_gates_kernel(
    logits_ptr,
    a_log_ptr,
    dt_bias_ptr,
    g_ptr,
    beta_ptr,
    logits_token_stride,
    lower_bound,
    heads: tl.constexpr,
    updates: tl.constexpr,
    block_size: tl.constexpr,
    has_lower_bound: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.arange(0, block_size)
    logit_mask = cols < heads * (1 + updates)
    logits = tl.load(
        logits_ptr + token * logits_token_stride + cols,
        mask=logit_mask,
        other=0.0,
    ).to(tl.float32)
    head_mask = cols < heads
    a_log = tl.load(a_log_ptr + cols, mask=head_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + cols, mask=head_mask, other=0.0).to(tl.float32)
    x = logits + dt_bias
    log1p = tl.extra.hip.libdevice.log1p(tl.exp(tl.minimum(x, 20.0)))
    softplus = tl.where(x <= 20.0, log1p, x)
    g = -tl.exp(a_log) * softplus
    if has_lower_bound:
        g = tl.maximum(g, lower_bound)
    tl.store(g_ptr + token * heads + cols, g, mask=head_mask)
    beta_cols = cols - heads
    beta_mask = (cols >= heads) & logit_mask
    tl.store(
        beta_ptr + token * heads * updates + beta_cols,
        tl.sigmoid(logits),
        mask=beta_mask,
    )


def _fused_gate_outputs(
    logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    updates: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = logits.shape[0]
    heads = a_log.shape[0]
    assert logits.ndim == 2 and logits.stride(1) == 1
    assert logits.shape[1] == heads * (1 + updates)
    g = torch.empty((tokens, heads), dtype=torch.float32, device=logits.device)
    beta = torch.empty(
        (tokens, heads * updates), dtype=torch.float32, device=logits.device
    )
    if not tokens:
        return g, beta.view(tokens, heads, updates)
    _gdp_gates_kernel[(tokens,)](
        logits,
        a_log,
        dt_bias,
        g,
        beta,
        logits.stride(0),
        lower_bound if lower_bound is not None else 0.0,
        heads=heads,
        updates=updates,
        block_size=triton.next_power_of_2(heads * (1 + updates)),
        has_lower_bound=lower_bound is not None,
        num_warps=1,
    )
    return g, beta.view(tokens, heads, updates)


def _expand_householder_updates(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Translate GDP into GDN steps: decay at the first, read at the last."""
    updates = k.size(2)
    if updates == 1:
        return (
            q.unsqueeze(0),
            k.squeeze(2).unsqueeze(0),
            v.squeeze(2).unsqueeze(0),
            g.unsqueeze(0),
            beta.squeeze(2).unsqueeze(0),
        )
    expanded_q = q.new_zeros(q.size(0), updates, *q.shape[1:])
    expanded_q[:, -1] = q
    expanded_g = g.new_zeros(g.size(0), updates, g.size(1))
    expanded_g[:, 0] = g
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        expanded_g.flatten(0, 1).unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


@tensor_cache
def _prefill_chunks(
    cu_seqlens: torch.Tensor,
    updates: int,
    query_lens_cpu: list[int] | None = None,
    first_prefill: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # FLA infers sequence IDs from nonempty chunks; supply explicit IDs to
    # preserve them even if a packed batch has an empty sequence.
    if query_lens_cpu is None:
        with gpu_sync_allowed():
            lengths = cu_seqlens.diff().tolist()
    else:
        num_prefills = cu_seqlens.numel() - 1
        lengths = query_lens_cpu[first_prefill : first_prefill + num_prefills]
        assert len(lengths) == num_prefills
    indices = [
        (seq, chunk)
        for seq, length in enumerate(lengths)
        for chunk in range(cdiv(length * updates, FLA_CHUNK_SIZE))
    ]
    chunks = torch.tensor(indices, dtype=cu_seqlens.dtype, device="cpu").reshape(-1, 2)
    return cu_seqlens * updates, async_tensor_h2d(chunks, device=cu_seqlens.device)


def gated_delta_net_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    query_lens_cpu: list[int] | None = None,
    first_prefill: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return packed token outputs and FP32 final states in [seq, head, V, K].

    Q is [token, qk_head, K]; K and V are [token, head, update, dim].
    Log decay and beta are [token, v_head] and [token, v_head, update].
    """
    tokens, heads, updates, value_dim = v.shape
    if not tokens:
        return q.new_empty(0, heads, value_dim), initial_state.float()
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    step_starts, chunk_indices = _prefill_chunks(
        cu_seqlens, updates, query_lens_cpu, first_prefill
    )
    output, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=step_starts,
        chunk_indices=chunk_indices,
        use_qk_l2norm_in_kernel=True,
        use_gfx950_small_bv=True,
    )
    assert final_state is not None
    return output[0, updates - 1 :: updates], final_state


@triton.heuristics(
    {"IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None}
)
@triton.jit(
    do_not_specialize=[
        "N",
        "stride_q_tok",
        "stride_q_head",
        "stride_q_dim",
        "stride_k_tok",
        "stride_k_head",
        "stride_k_update",
        "stride_k_dim",
        "stride_v_tok",
        "stride_v_head",
        "stride_v_update",
        "stride_v_dim",
        "stride_g_tok",
        "stride_g_head",
        "stride_beta_tok",
        "stride_beta_head",
        "stride_beta_update",
        "stride_state_token",
        "stride_indices_seq",
        "stride_indices_tok",
    ]
)
def _gdp_recurrent_decode_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,
    stride_q_tok: tl.int64,
    stride_q_head: tl.int64,
    stride_q_dim: tl.int64,
    stride_k_tok: tl.int64,
    stride_k_head: tl.int64,
    stride_k_update: tl.int64,
    stride_k_dim: tl.int64,
    stride_v_tok: tl.int64,
    stride_v_head: tl.int64,
    stride_v_update: tl.int64,
    stride_v_dim: tl.int64,
    stride_g_tok: tl.int64,
    stride_g_head: tl.int64,
    stride_beta_tok: tl.int64,
    stride_beta_head: tl.int64,
    stride_beta_update: tl.int64,
    stride_state_token: tl.int64,
    stride_indices_seq: tl.int64,
    stride_indices_tok: tl.int64,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    UPDATES: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
):
    i_v, i_nh = tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    live = tl.load(cu_seqlens + N).to(tl.int64)
    T = eos - bos
    if T == 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1 if IS_SPEC_DECODING else 0
    state_idx = tl.load(
        ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok
    ).to(tl.int64)
    if state_idx <= 0:
        return
    p_h0 = h0 + state_idx * stride_state_token
    p_h0 += i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_token in range(0, T):
        token = bos + i_token
        p_q = q + token * stride_q_tok + i_h * stride_q_head + o_k * stride_q_dim
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_g = tl.load(g + token * stride_g_tok + i_hv * stride_g_head).to(tl.float32)
        p_o = o + (token * HV + i_hv) * V + o_v
        state_idx = tl.load(
            ssm_state_indices + i_n * stride_indices_seq + i_token * stride_indices_tok
        ).to(tl.int64)

        for update in tl.static_range(UPDATES):
            p_k = (
                k
                + token * stride_k_tok
                + i_h * stride_k_head
                + update * stride_k_update
                + o_k * stride_k_dim
            )
            b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            p_v = (
                v
                + token * stride_v_tok
                + i_hv * stride_v_head
                + update * stride_v_update
                + o_v * stride_v_dim
            )
            b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)

            if update == 0:
                b_h *= exp(b_g)
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            p_beta = (
                beta
                + token * stride_beta_tok
                + i_hv * stride_beta_head
                + update * stride_beta_update
            )
            b_v *= tl.load(p_beta).to(tl.float32)
            b_h += b_v[:, None] * b_k[None, :]

            if update == UPDATES - 1:
                b_o = tl.sum(b_h * b_q[None, :], 1)
                tl.store(
                    p_o,
                    b_o.to(p_o.dtype.element_ty),
                    mask=mask_v & (token < live),
                )
            if state_idx > 0:
                p_ht = h0 + state_idx * stride_state_token
                p_ht += i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def gated_delta_net_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Process ragged decode windows without expanding Householder updates.

    Input strides are preserved and the output is contiguous. Each window starts
    at slot `num_accepted_tokens - 1`, or slot zero when not speculating. Rows
    beyond the packed offsets are zero. A provided `out` must be contiguous and
    is zeroed before the launch.
    """
    tokens, value_heads, updates, value_dim = v.shape
    if out is not None and (
        out.shape != (tokens, value_heads, value_dim)
        or out.dtype != q.dtype
        or out.device != q.device
        or not out.is_contiguous()
    ):
        raise ValueError("GDP decode output must match the dense output layout")
    if not tokens or not state_indices.size(0):
        if out is not None:
            return out.zero_()
        return q.new_zeros(tokens, value_heads, value_dim)

    key_heads, key_dim = k.shape[1], k.shape[-1]
    block_k = triton.next_power_of_2(key_dim)
    block_v = min(triton.next_power_of_2(value_dim), 32)
    if key_dim == 128 and value_dim == 64 and ssm_state.dtype == torch.float32:
        block_v = 4
    num_sequences = query_start_loc.numel() - 1
    stride_q_tok, stride_q_head, stride_q_dim = q.stride()
    stride_k_tok, stride_k_head, stride_k_update, stride_k_dim = k.stride()
    stride_v_tok, stride_v_head, stride_v_update, stride_v_dim = v.stride()
    stride_g_tok, stride_g_head = g.stride()
    stride_beta_tok, stride_beta_head, stride_beta_update = beta.stride()
    if out is None:
        output = torch.zeros(
            (tokens, value_heads, value_dim), dtype=q.dtype, device=q.device
        )
    else:
        output = out.zero_()
    if state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = state_indices.stride()
    _gdp_recurrent_decode_kernel[
        (1, triton.cdiv(value_dim, block_v), num_sequences * value_heads)
    ](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=output,
        h0=ssm_state,
        cu_seqlens=query_start_loc,
        ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=key_dim**-0.5,
        N=num_sequences,
        stride_q_tok=stride_q_tok,
        stride_q_head=stride_q_head,
        stride_q_dim=stride_q_dim,
        stride_k_tok=stride_k_tok,
        stride_k_head=stride_k_head,
        stride_k_update=stride_k_update,
        stride_k_dim=stride_k_dim,
        stride_v_tok=stride_v_tok,
        stride_v_head=stride_v_head,
        stride_v_update=stride_v_update,
        stride_v_dim=stride_v_dim,
        stride_g_tok=stride_g_tok,
        stride_g_head=stride_g_head,
        stride_beta_tok=stride_beta_tok,
        stride_beta_head=stride_beta_head,
        stride_beta_update=stride_beta_update,
        stride_state_token=ssm_state.stride(0),
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        H=key_heads,
        HV=value_heads,
        K=key_dim,
        V=value_dim,
        BK=block_k,
        BV=block_v,
        UPDATES=updates,
        num_warps=1,
        num_stages=3,
    )
    return output


class MistralGDPAttention(GatedDeltaNetAttention):
    """Gated DeltaProduct with the same weights and cache ABI as Mistral 5."""

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str, reduce_results: bool = True
    ) -> None:
        config = vllm_config.model_config.hf_text_config
        super().__init__(config, vllm_config, prefix)
        self.config = config
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        num_key_heads = config.linear_num_key_heads
        # AITER's gated RMSNorm fusion discovers this global head count
        # through GatedDeltaNetAttention layers in the static forward context.
        self.num_v_heads = config.linear_num_value_heads
        self.local_k_heads = num_key_heads // self.tp_size
        self.local_v_heads = self.num_v_heads // self.tp_size

        self.q_dim = num_key_heads * self.head_k_dim
        self.k_dim = self.q_dim * self.num_householder
        self.output_dim = self.num_v_heads * self.head_v_dim
        self.v_dim = self.output_dim * self.num_householder
        qkv_dims = [self.q_dim, self.k_dim, self.v_dim]
        self.wqkv_gate = MergedColumnParallelLinear(
            self.hidden_size,
            [*qkv_dims, self.output_dim],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wqkv_gate",
        )
        self.w_decay_beta = MergedColumnParallelLinear(
            self.hidden_size,
            [self.num_v_heads, self.num_v_heads * self.num_householder],
            bias=False,
            prefix=f"{prefix}.w_decay_beta",
        )
        self.o_proj = RowParallelLinear(
            self.output_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=None,
            prefix=f"{prefix}.o_proj",
        )
        self.conv1d = MergedColumnParallelLinear(
            self.conv_kernel_size, qkv_dims, bias=False, prefix=f"{prefix}.conv1d"
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_v_heads, dtype=torch.float32)
        )
        self.A_log = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        self.o_norm = RMSNormGated(
            self.output_dim // self.tp_size,
            eps=config.rms_norm_eps,
            group_size=self.head_v_dim,
            norm_before_gate=False,
            activation="silu",
        )
        for parameter in (self.dt_bias, self.A_log, self.o_norm.weight):
            set_weight_attrs(parameter, {"weight_loader": sharded_weight_loader(0)})

        static_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_context[prefix] = self

    @classmethod
    def state_shape(
        cls, config: PreTrainedConfig, tp_size: int, num_spec: int
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        conv_dim = (
            key_dim + config.linear_num_householder * (key_dim + value_dim)
        ) // tp_size
        conv_len = config.linear_conv_kernel_dim - 1 + num_spec
        conv_shape = (
            (conv_dim, conv_len) if is_conv_state_dim_first() else (conv_len, conv_dim)
        )
        return conv_shape, (
            config.linear_num_value_heads // tp_size,
            config.linear_value_head_dim,
            config.linear_key_head_dim,
        )

    @classmethod
    def state_dtype(
        cls, model_dtype: ModelDType | torch.dtype, cache_config: CacheConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        ssm_dtype = cache_config.mamba_ssm_cache_dtype
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            model_dtype,
            cache_config.mamba_cache_dtype,
            "float32" if ssm_dtype == "auto" else ssm_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.state_shape(self.config, self.tp_size, self.num_spec)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return self.state_dtype(self.model_config.dtype, self.cache_config)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        # The GDN base assumes equally sized Q and K and no repeated V.
        spec = MambaBase.get_kv_cache_spec(self, vllm_config)
        return create_conv_temporal_state_spec(
            spec,
            {
                "q": self.q_dim // self.tp_size,
                "k": self.k_dim // self.tp_size,
                "v": self.v_dim // self.tp_size,
            },
        )

    def _split_qkv(
        self, mixed_qkv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = mixed_qkv.split(
            [dim // self.tp_size for dim in (self.q_dim, self.k_dim, self.v_dim)],
            dim=-1,
        )
        return (
            q.unflatten(-1, (self.local_k_heads, self.head_k_dim)),
            k.unflatten(
                -1, (self.local_k_heads, self.num_householder, self.head_k_dim)
            ),
            v.unflatten(
                -1, (self.local_v_heads, self.num_householder, self.head_v_dim)
            ),
        )

    def _gates(self, gate_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _fused_gate_outputs(
            gate_logits,
            self.A_log,
            self.dt_bias,
            self.decay_lower_bound,
            self.num_householder,
        )

    def _conv_state_and_weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        conv_state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        weight = self.conv1d.weight
        assert isinstance(weight, torch.Tensor)
        return conv_state, weight

    def _decode(
        self,
        mixed_qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        slots: torch.Tensor,
        starts: torch.Tensor,
        accepted: torch.Tensor | None = None,
        *,
        convolve: bool = True,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if convolve:
            conv_state, conv_weight = self._conv_state_and_weight()
            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weight,
                activation="silu",
                conv_state_indices=slots[:, 0],
                num_accepted_tokens=accepted,
                query_start_loc=starts,
                max_query_len=slots.size(1),
                out=torch.empty_like(mixed_qkv),
            )
        q, k, v = self._split_qkv(mixed_qkv)
        g, beta = self._gates(gate_logits)
        return gated_delta_net_decode(
            q, k, v, g, beta, self.kv_cache[1], slots, starts, accepted, out=out
        )

    def _forward_non_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        slots = metadata.non_spec_state_indices_tensor
        starts = metadata.non_spec_query_start_loc
        assert slots is not None and starts is not None
        if not metadata.num_prefills:
            self._decode(mixed_qkv, gate_logits, slots[:, None], starts, out=output)
            return

        prefill_slots = metadata.prefill_state_indices
        prefill_starts = metadata.prefill_query_start_loc
        has_state = metadata.prefill_has_initial_state
        assert prefill_slots is not None and prefill_starts is not None
        assert has_state is not None

        conv_state, conv_weight = self._conv_state_and_weight()
        num_decodes = metadata.num_decode_tokens
        separate_conv = metadata.convolve_decodes_separately
        first_conv = num_decodes if separate_conv else 0
        mixed_conv = causal_conv1d_fn(
            mixed_qkv[first_conv:].transpose(0, 1),
            conv_weight,
            bias=None,
            activation="silu",
            conv_states=conv_state,
            has_initial_state=(
                has_state if separate_conv else metadata.has_initial_state
            ),
            cache_indices=prefill_slots if separate_conv else slots,
            query_start_loc=prefill_starts if separate_conv else starts,
            metadata=metadata,
        ).transpose(0, 1)
        if num_decodes:
            decode_qkv = mixed_qkv if separate_conv else mixed_conv
            output[:num_decodes] = self._decode(
                decode_qkv[:num_decodes],
                gate_logits[:num_decodes],
                slots[:num_decodes, None],
                starts[: num_decodes + 1],
                convolve=separate_conv,
            )

        # Trailing zero-length graph padding owns no state pool slot.
        if prefill_slots.size(0) != metadata.num_prefills:
            prefill_slots = prefill_slots[: metadata.num_prefills]
            prefill_starts = prefill_starts[: metadata.num_prefills + 1]
            has_state = has_state[: metadata.num_prefills]
        ssm_state = self.kv_cache[1]
        initial_state = ssm_state[prefill_slots]
        initial_state.masked_fill_(~has_state[:, None, None, None], 0)
        prefill_end = num_decodes + metadata.num_prefill_tokens
        q, k, v = self._split_qkv(
            mixed_conv[num_decodes - first_conv : prefill_end - first_conv]
        )
        g, beta = self._gates(gate_logits[num_decodes:prefill_end])
        assert metadata.non_spec_query_lens_cpu is not None
        result, final_state = gated_delta_net_prefill(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            prefill_starts,
            query_lens_cpu=metadata.non_spec_query_lens_cpu,
            first_prefill=metadata.num_decodes,
        )
        output[num_decodes:prefill_end] = result
        ssm_state[prefill_slots] = final_state.to(ssm_state.dtype)
        output[prefill_end:].zero_()

    def _forward_core(
        self, mixed_qkv: torch.Tensor, gate_logits: torch.Tensor, output: torch.Tensor
    ) -> None:
        metadata_map = get_forward_context().attn_metadata
        if metadata_map is None:
            output.zero_()
            return
        assert isinstance(metadata_map, dict)
        metadata = metadata_map.get(self.prefix)
        if metadata is None:
            output.zero_()
            return
        assert isinstance(metadata, GDNAttentionMetadata)
        output = output.unflatten(-1, (self.local_v_heads, self.head_v_dim))

        has_non_spec = bool(metadata.num_prefills or metadata.num_decodes)
        if not metadata.num_spec_decodes:
            if has_non_spec:
                self._forward_non_spec(metadata, mixed_qkv, gate_logits, output)
            else:
                output.zero_()
            return

        slots = metadata.spec_state_indices_tensor
        starts = metadata.spec_query_start_loc
        accepted = metadata.num_accepted_tokens
        assert slots is not None and starts is not None and accepted is not None
        if not has_non_spec:
            # Keep full padded shapes for graph replay; offsets bound real work.
            self._decode(mixed_qkv, gate_logits, slots, starts, accepted, out=output)
            return

        spec_rows = metadata.spec_token_indx
        non_spec_rows = metadata.non_spec_token_indx
        assert spec_rows is not None and non_spec_rows is not None
        output[spec_rows] = self._decode(
            mixed_qkv[spec_rows], gate_logits[spec_rows], slots, starts, accepted
        )
        non_spec_output = output.new_empty(
            len(non_spec_rows), self.local_v_heads, self.head_v_dim
        )
        self._forward_non_spec(
            metadata,
            mixed_qkv[non_spec_rows],
            gate_logits[non_spec_rows],
            non_spec_output,
        )
        output[non_spec_rows] = non_spec_output
        output[len(spec_rows) + len(non_spec_rows) :].zero_()

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation | None = None,
    ) -> torch.Tensor:
        del positions
        if qkv_gate_input is None:
            qkv_gate_input = hidden_states
        qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
        output_dim = self.output_dim // self.tp_size
        mixed_qkv, gate = qkv_gate.split(
            [(self.q_dim + self.k_dim + self.v_dim) // self.tp_size, output_dim], dim=-1
        )
        gate_logits, _ = self.w_decay_beta(hidden_states)
        output = hidden_states.new_empty(hidden_states.size(0), output_dim)
        torch.ops.vllm.mistral5_amd_gdp_attention(
            mixed_qkv,
            gate_logits,
            output,
            layer_name=_encode_layer_name(self.prefix),
        )
        output, _ = self.o_proj(self.o_norm(output, gate))
        return output


@eager_break_during_capture
def mistral5_amd_gdp_attention(
    mixed_qkv: torch.Tensor,
    gate_logits: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    layer._forward_core(mixed_qkv, gate_logits, output)


direct_register_custom_op(
    op_name="mistral5_amd_gdp_attention",
    op_func=mistral5_amd_gdp_attention,
    mutates_args=["output"],
)
