# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral's Gated DeltaNet layer.

It covers one delta-rule update per token (GDN) and several Householder updates
per token (Gated DeltaProduct, `linear_num_householder > 1`): the linear-attention
mixer of ML5 and of native trunks whose ragged_attention has GDP layers.
KDA is in `mistral_kda_linear_attn`."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, VllmConfig
from vllm.config.model import ModelDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    _LAYER_NORM_FWD_KERNEL,
)
from vllm.third_party.flash_linear_attention.ops.utils import (
    tensor_cache,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


def _expand_householder_updates(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lay out each token's Householder updates as consecutive steps of the gated
    delta rule, in the kernels' [1, steps, heads, dim] layout.

    Only the first step applies the token's decay: the others get a zero
    log-decay, which is what the native model's -inf decay logits become after
    softplus. Only the last step reads the state with q.
    """
    num_tokens, _, num_householder, _ = k.shape
    expanded_q = q.new_zeros(num_tokens, num_householder, *q.shape[1:])
    expanded_q[:, -1] = q
    expanded_g = g.new_zeros(num_tokens, num_householder, g.shape[1])
    expanded_g[:, 0] = g
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        expanded_g.flatten(0, 1).unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


@tensor_cache
def _householder_step_offsets(
    cu_seqlens: torch.Tensor, num_householder: int
) -> torch.Tensor:
    """Step offsets of the sequences once their tokens are expanded into
    num_householder steps.
    """
    return cu_seqlens * num_householder


def gated_delta_net_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated DeltaNet over packed sequences: each token applies its decay, then
    its num_householder delta-rule updates, then reads the state with q.

    Runs each token's updates as consecutive steps of the vendored chunked gated
    delta rule kernel, on devices without `gated_delta_net_prefill_cudnn_in_pool`.

    Args:
        q: [tokens, heads, key_dim].
        k: [tokens, heads, num_householder, key_dim].
        v: [tokens, value_heads, num_householder, value_dim].
        g: [tokens, value_heads] log decays, in float32.
        beta: [tokens, value_heads, num_householder] update strengths.
        initial_state: [sequences, value_heads, value_dim, key_dim].
        cu_seqlens: [sequences + 1] token offsets of the sequences.

    Returns:
        The outputs, [tokens, value_heads, value_dim], and the final states,
        [sequences, value_heads, value_dim, key_dim] in float32.

    """
    num_householder = k.shape[2]
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    output, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=True,
    )
    assert final_state is not None, "GDN kernel did not return its final state"
    return output[0].unflatten(0, (-1, num_householder))[:, -1], final_state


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
    """`gated_delta_net_prefill` for windows of tokens whose states live in
    `ssm_state` [slots, value_heads, value_dim, key_dim]. Updates those states in
    place and returns the outputs.

    For bfloat16 states, and for float32 states that
    `gated_delta_net_decode_fp32_state` doesn't support.

    Args:
        q: [tokens, heads, key_dim] queries.
        k: [tokens, heads, num_householder, key_dim] keys.
        v: [tokens, value_heads, num_householder, value_dim] values.
        g: [tokens, value_heads] log decays.
        beta: [tokens, value_heads, num_householder] update strengths.
        ssm_state: [slots, value_heads, value_dim, key_dim] recurrent states.
        state_indices: [sequences, window]: token `t` of a sequence stores its
            state in column `t`.
        query_start_loc: [sequences + 1] token offsets; a window may hold fewer
            tokens than `window`.
        num_accepted_tokens: [sequences]: each sequence starts from column
            `num_accepted_tokens - 1`, the state after the previous step's last
            accepted token. None starts from column 0.

    """
    num_householder = k.shape[2]
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    # The recurrent kernel stores the state after every step, at the step's index:
    # repeat each token's slot over its Householder steps so that the slot ends
    # with the state after the token's last update.
    output, _ = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=query_start_loc * num_householder,
        ssm_state_indices=state_indices.repeat_interleave(num_householder, dim=1),
        # In steps: the last Householder step of the last accepted token.
        num_accepted_tokens=(
            None
            if num_accepted_tokens is None
            else num_accepted_tokens * num_householder
        ),
        use_qk_l2norm_in_kernel=True,
    )
    return output[0].unflatten(0, (-1, num_householder))[:, -1]


def compute_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> torch.Tensor:
    log_decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias)
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


class MistralGDPAttention(GatedDeltaNetAttention):
    """Gated DeltaNet with Householder products (Gated DeltaProduct)."""

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str, reduce_results: bool = True
    ) -> None:
        config = vllm_config.model_config.hf_text_config
        super().__init__(config, vllm_config, prefix)
        self.config = config
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs

        tp_size = get_tensor_model_parallel_world_size()
        self.local_k_heads = self.num_k_heads // tp_size
        self.local_v_heads = self.num_v_heads // tp_size
        self.vllm_config = vllm_config
        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim
        hidden_size = config.hidden_size

        # q, k, v and the output gate read the same input, and so do the decay and
        # beta logits: one GEMM per group quantizes and reads the input once.
        self.wqkv_gate = MergedColumnParallelLinear(
            hidden_size,
            [self.q_dim, self.k_dim, self.v_dim, self.output_dim],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wqkv_gate",
        )
        # Per-head decay/beta projections stay BF16: a few dozen outputs per rank
        # are below quantized GEMM minimums (MXFP8 needs N >= 128) and too small
        # to gain from quantization.
        self.w_decay_beta = MergedColumnParallelLinear(
            hidden_size,
            [self.num_v_heads, self.num_v_heads * self.num_householder],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.w_decay_beta",
        )
        self.o_proj = RowParallelLinear(
            self.output_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=None,
            prefix=f"{prefix}.o_proj",
        )

        # The checkpoint's q_conv1d, k_conv1d and v_conv1d, stacked like the q, k
        # and v that the convolution runs over.
        self.conv1d = MergedColumnParallelLinear(
            self.conv_kernel_size,
            [self.q_dim, self.k_dim, self.v_dim],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.conv1d",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_v_heads, dtype=torch.float32)
        )
        self.A_log = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        self.o_norm = RMSNormGated(
            self.output_dim // tp_size,
            eps=config.rms_norm_eps,
            group_size=self.head_v_dim,
            norm_before_gate=False,
            activation="silu",
        )
        set_weight_attrs(
            self.o_norm.weight, {"weight_loader": sharded_weight_loader(0)}
        )

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        if vllm_config.kernel_config.enable_jit_warmup:
            self._register_jit_warmup(vllm_config)

    def _register_jit_warmup(self, vllm_config: VllmConfig) -> None:
        """Warm `o_norm`'s Triton keys for every prefill size: the profile run
        and the decode captures leave them to compile on the first requests."""
        _LAYER_NORM_FWD_KERNEL.register_warmup(
            max_num_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            # o_norm runs over [tokens, local_v_heads * head_v_dim] rows: one
            # group of head_v_dim per local value head.
            rows_per_token=1,
            groups_per_row=self.local_v_heads,
            group_size=self.head_v_dim,
            x_dtype=vllm_config.model_config.dtype,
            weight_dtype=self.o_norm.weight.dtype,
            device=vllm_config.device_config.device,
            norm_before_gate=False,
            is_rms_norm=True,
            activation="silu",
        )

    @classmethod
    def state_shape(
        cls, config: PreTrainedConfig, tp_size: int, num_spec: int
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        """Per-rank shapes of a Gated DeltaNet layer's convolution and recurrent
        states. The convolution runs over q and the num_householder keys and values
        of each token, and keeps `num_spec` more inputs so that a speculative step
        can roll back to its accepted prefix."""
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        conv_dim = key_dim + config.linear_num_householder * (key_dim + value_dim)
        conv_len = config.linear_conv_kernel_dim - 1 + num_spec
        if is_conv_state_dim_first():
            conv_shape = (conv_dim // tp_size, conv_len)
        else:
            conv_shape = (conv_len, conv_dim // tp_size)
        recurrent_shape = (
            config.linear_num_value_heads // tp_size,
            config.linear_value_head_dim,
            config.linear_key_head_dim,
        )
        return conv_shape, recurrent_shape

    @classmethod
    def state_dtype(
        cls, model_dtype: ModelDType | torch.dtype, cache_config: CacheConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        """The convolution state in the cache dtype; the recurrent state in float32
        unless mamba_ssm_cache_dtype says otherwise, as the trainer keeps it."""
        ssm_cache_dtype = cache_config.mamba_ssm_cache_dtype
        conv_dtype, ssm_dtype = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            model_dtype,
            cache_config.mamba_cache_dtype,
            "float32" if ssm_cache_dtype == "auto" else ssm_cache_dtype,
        )
        return conv_dtype, ssm_dtype

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.state_shape(self.config, self.tp_size, self.num_spec)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return self.state_dtype(self.model_config.dtype, self.cache_config)

    def _gates(
        self, decay: torch.Tensor, beta_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The log decays and update strengths of the FLA and cuDNN kernels."""
        g = compute_log_decay(self.A_log, decay, self.dt_bias, self.decay_lower_bound)
        # In float32 as in training: in bf16, any beta above ~0.998 rounds to 1.
        return g, beta_logits.float().sigmoid()

    def _split_qkv(
        self, mixed_qkv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Views of the per-head q, k and v of the batch's tokens."""
        num_tokens = mixed_qkv.shape[0]
        q, k, v = mixed_qkv.split(
            [
                self.q_dim // self.tp_size,
                self.k_dim // self.tp_size,
                self.v_dim // self.tp_size,
            ],
            dim=-1,
        )
        return (
            q.view(num_tokens, self.local_k_heads, self.head_k_dim),
            k.view(
                num_tokens, self.local_k_heads, self.num_householder, self.head_k_dim
            ),
            v.view(
                num_tokens, self.local_v_heads, self.num_householder, self.head_v_dim
            ),
        )

    def _beta_logits(self, beta: torch.Tensor) -> torch.Tensor:
        """The projection's [tokens, heads * householder] beta logits as
        [tokens, heads, householder]."""
        return beta.unflatten(-1, (self.local_v_heads, self.num_householder))

    def _metadata(self) -> GDNAttentionMetadata | None:
        metadata_map = get_forward_context().attn_metadata
        if metadata_map is None:
            return None
        assert isinstance(metadata_map, dict)
        # FlashInfer autotuning runs the model without metadata for this layer.
        if self.prefix not in metadata_map:
            return None
        metadata = metadata_map[self.prefix]
        assert isinstance(metadata, GDNAttentionMetadata), (
            f"Expected GDN metadata for {self.prefix}, got {type(metadata)}"
        )
        return metadata

    def _decay_beta(self, hidden_states: torch.Tensor) -> torch.Tensor:
        decay_beta, _ = self.w_decay_beta(hidden_states)
        return decay_beta

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Write the delta-rule output of the batch's tokens to `output` and
        zero any unwritten graph padding rows."""
        if get_forward_context().attn_metadata is None:
            output.zero_()
            return
        metadata = self._metadata()
        if metadata is None:
            output.zero_()
            return

        num_tokens = metadata.num_actual_tokens
        mixed_qkv = mixed_qkv[:num_tokens]
        core_output = output[:num_tokens].unflatten(
            -1, (self.local_v_heads, self.head_v_dim)
        )
        num_written = (
            metadata.num_prefill_tokens
            + metadata.num_decode_tokens
            + metadata.num_spec_decode_tokens
        )
        decay, beta = decay[:num_tokens], beta[:num_tokens]
        has_non_spec = bool(metadata.num_prefills or metadata.num_decodes)
        if not metadata.num_spec_decodes:
            if has_non_spec:
                self._forward_non_spec(metadata, mixed_qkv, decay, beta, core_output)
        else:
            # Without other tokens, the windows lead and any rest is graph
            # padding.
            spec_rows = (
                metadata.spec_token_indx
                if has_non_spec
                else slice(metadata.num_spec_decode_tokens)
            )
            assert spec_rows is not None, "A mixed batch needs its token indices"
            core_output[spec_rows] = self._forward_spec(
                metadata, mixed_qkv[spec_rows], decay[spec_rows], beta[spec_rows]
            )
            if has_non_spec:
                rows = metadata.non_spec_token_indx
                assert rows is not None, "A mixed batch needs its token indices"
                non_spec_output = core_output.new_empty(core_output[rows].shape)
                self._forward_non_spec(
                    metadata,
                    mixed_qkv[rows],
                    decay[rows],
                    beta[rows],
                    non_spec_output,
                )
                core_output[rows] = non_spec_output
        if num_written < output.shape[0]:
            output[num_written:].zero_()

    def _conv_state_and_weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The convolution state as [slots, dim, inputs], and the filter."""
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_weight = self.conv1d.weight
        assert isinstance(conv_weight, torch.Tensor), (
            f"Expected the conv1d weight to be a tensor, got {type(conv_weight)}"
        )
        return conv_state, conv_weight

    def _forward_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Verify the speculative windows: each starts from the state after the
        previous step's last accepted token and stores its state after every
        token in that token's slot. Returns their outputs."""
        state_indices = metadata.spec_state_indices_tensor
        query_start_loc = metadata.spec_query_start_loc
        num_accepted_tokens = metadata.num_accepted_tokens
        assert (
            state_indices is not None
            and query_start_loc is not None
            and num_accepted_tokens is not None
        ), "Speculative windows need their slots, offsets and accepted counts"
        # The CUDA-graph buffers have rows past the batch's windows.
        num_windows = metadata.num_spec_decodes
        state_indices = state_indices[:num_windows]
        query_start_loc = query_start_loc[: num_windows + 1]
        num_accepted_tokens = num_accepted_tokens[:num_windows]

        conv_state, conv_weight = self._conv_state_and_weight()
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weight,
            None,
            "silu",
            conv_state_indices=state_indices[:, 0],
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=state_indices.shape[1],
            validate_data=False,
        )
        output = mixed_qkv.new_empty(
            mixed_qkv.shape[0], self.local_v_heads, self.head_v_dim
        )
        self._decode(
            mixed_qkv,
            decay,
            self._beta_logits(beta),
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            output,
        )
        return output

    def _decode(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_accepted_tokens: torch.Tensor | None,
        output: torch.Tensor,
    ) -> None:
        """The delta rule over convolved windows of tokens, in FLA's recurrent
        kernel. Updates their slots and writes their outputs in place.
        `beta_logits` are [tokens, heads, householder]."""
        q, k, v = self._split_qkv(mixed_qkv)
        ssm_state = self.kv_cache[1]
        g, beta = self._gates(decay, beta_logits)
        output.copy_(
            gated_delta_net_decode(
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
        )

    def _forward_non_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Prefills and one-token decodes, which update their slots in place.
        Writes their outputs to `output` [tokens, value_heads, value_dim]."""
        num_tokens = mixed_qkv.shape[0]
        conv_state, conv_weight = self._conv_state_and_weight()
        ssm_state = self.kv_cache[1]
        state_indices = metadata.non_spec_state_indices_tensor
        query_start_loc = metadata.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None

        if metadata.num_prefills:
            mixed_qkv = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1),
                conv_weight,
                None,
                activation="silu",
                conv_states=conv_state,
                has_initial_state=metadata.has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=metadata,
            ).transpose(0, 1)
        else:
            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weight,
                None,
                "silu",
                conv_state_indices=state_indices[:num_tokens],
                validate_data=True,
            )

        num_decode_tokens = metadata.num_decode_tokens
        if num_decode_tokens:
            num_decodes = metadata.num_decodes
            assert num_decode_tokens == num_decodes, (
                f"Expected one token per decode, got {num_decode_tokens=} for "
                f"{num_decodes=}"
            )
            self._decode(
                mixed_qkv[:num_decodes],
                decay[:num_decodes],
                self._beta_logits(beta[:num_decodes]),
                state_indices[:num_decodes, None],
                query_start_loc[: num_decodes + 1],
                None,
                output[:num_decodes],
            )
        if metadata.num_prefills:
            prefill_indices = metadata.prefill_state_indices
            prefill_has_state = metadata.prefill_has_initial_state
            prefill_starts = metadata.prefill_query_start_loc
            assert (
                prefill_indices is not None
                and prefill_has_state is not None
                and prefill_starts is not None
            )
            q, k, v = self._split_qkv(mixed_qkv)
            beta_logits = self._beta_logits(beta)
            initial_state = ssm_state[prefill_indices]
            initial_state[~prefill_has_state] = 0
            g, beta = self._gates(
                decay[num_decode_tokens:], beta_logits[num_decode_tokens:]
            )
            prefill_output, final_state = gated_delta_net_prefill(
                q[num_decode_tokens:],
                k[num_decode_tokens:],
                v[num_decode_tokens:],
                g,
                beta,
                initial_state,
                prefill_starts,
            )
            output[num_decode_tokens:] = prefill_output
            ssm_state[prefill_indices] = final_state.to(ssm_state.dtype)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        """Gated DeltaNet reads no positions. `qkv_gate_input` is wqkv_gate's input:
        hidden_states, or the same tensor pre-quantized."""
        del positions
        qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
        mixed_qkv, gate = qkv_gate.split(
            [
                (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                self.output_dim // self.tp_size,
            ],
            dim=-1,
        )
        layer_name = _encode_layer_name(self.prefix)
        decay_beta = self._decay_beta(hidden_states)
        decay, beta = decay_beta.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )
        # `_forward_core` zeroes any unwritten trailing rows.
        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        torch.ops.vllm.mistral_large5_xpu_gdp_attention(
            mixed_qkv,
            decay,
            beta,
            hidden_states,
            output,
            layer_name=layer_name,
        )
        output, _ = self.o_proj(self.o_norm(output, gate))
        return output


@eager_break_during_capture
def mistral_large5_xpu_gdp_attention(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run a Gated DeltaNet layer's convolution and delta rule outside the
    compiled graph: they read the batch's attention metadata."""
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    layer._forward_core(mixed_qkv, decay, beta, hidden_states, output)


direct_register_custom_op(
    op_name="mistral_large5_xpu_gdp_attention",
    op_func=mistral_large5_xpu_gdp_attention,
    mutates_args=["output"],
)
