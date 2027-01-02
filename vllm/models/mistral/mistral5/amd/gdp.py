# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 Gated DeltaProduct on ROCm."""

import torch
import torch.nn.functional as F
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
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    tensor_cache,
)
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

if current_platform.is_rocm():
    from vllm.platforms.rocm import get_cdna_version

    from .gdp_decode import run_decode

    _USE_NANO_DECODE = get_cdna_version() == 4
else:
    _USE_NANO_DECODE = False


def compute_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> torch.Tensor:
    g = -a_log.float().exp() * F.softplus(decay.float() + dt_bias.float())
    return g if lower_bound is None else g.clamp_min(lower_bound)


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
    )
    assert final_state is not None
    return output[0, updates - 1 :: updates], final_state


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
) -> torch.Tensor:
    """Process ragged decode windows and store each token's state in its slot.

    Each window starts at slot `num_accepted_tokens - 1` (or slot zero in its
    block table when not speculating). Rows beyond the packed offsets are zero.
    """
    tokens, heads, updates, value_dim = v.shape
    if not tokens or not state_indices.size(0):
        return q.new_zeros(tokens, heads, value_dim)
    # Nano verification starts from one of four snapshots.
    # Keep the FP32 gates and skip expanding the three Householder steps.
    windows = state_indices.shape[0]
    if (
        _USE_NANO_DECODE
        and num_accepted_tokens is not None
        and (heads, updates, value_dim) == (24, 3, 64)
        and 1 <= windows <= 128
        and state_indices.shape == (windows, 4)
        and query_start_loc.shape == (windows + 1,)
        and num_accepted_tokens.shape == (windows,)
        and q.shape == (tokens, heads, 128)
        and k.shape == (tokens, heads, updates, 128)
        and g.shape == (tokens, heads)
        and beta.shape == (tokens, heads, updates)
        and ssm_state.shape[1:] == (heads, value_dim, 128)
        and ssm_state.dtype == g.dtype == beta.dtype == torch.float32
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.stride()[1:] == (128, 1)
        and k.stride()[1:] == (384, 128, 1)
        and v.stride()[1:] == (192, 64, 1)
        and g.stride(1) == 1
        and beta.stride()[1:] == (3, 1)
        and ssm_state.stride()[1:] == (8192, 128, 1)
        and query_start_loc.is_contiguous()
        and num_accepted_tokens.is_contiguous()
    ):
        return run_decode(
            q,
            k,
            v,
            g,
            beta,
            ssm_state,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
        )
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    # Reuse the token's slot for each step; the last update leaves its snapshot.
    # The recurrent op supports padded pool strides and must update the original.
    output, _ = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=query_start_loc * updates,
        ssm_state_indices=state_indices.repeat_interleave(updates, dim=1),
        num_accepted_tokens=(
            None if num_accepted_tokens is None else num_accepted_tokens * updates
        ),
        use_qk_l2norm_in_kernel=True,
    )
    output = output[0, updates - 1 :: updates]
    live = torch.arange(tokens, device=q.device) < query_start_loc[-1]
    return output.masked_fill(~live[:, None, None], 0)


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
        decay, beta = gate_logits.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )
        g = compute_log_decay(self.A_log, decay, self.dt_bias, self.decay_lower_bound)
        # Sigmoid on BF16 would round large update strengths up to one.
        beta = beta.unflatten(-1, (self.local_v_heads, self.num_householder))
        return g, beta.float().sigmoid()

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
            q, k, v, g, beta, self.kv_cache[1], slots, starts, accepted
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
            output.copy_(self._decode(mixed_qkv, gate_logits, slots[:, None], starts))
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
            output.copy_(self._decode(mixed_qkv, gate_logits, slots, starts, accepted))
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
