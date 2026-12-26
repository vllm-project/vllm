# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-resident Qwen4Exp position-learning enhancement layers."""

from collections.abc import Sequence

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
)

from ..common.hyperconnection import GroupedGemmaRMSNorm
from .ngram_embedding import Qwen4ExpNGramEmbedding
from .ops.ple import ple_conv, ple_gate


class Qwen4ExpPLELayer(nn.Module, MambaBase):
    # The spec-decode conv reads and writes only the running block: its
    # window holds the draft rows (see PleShortConvAttentionMetadataBuilder).
    uses_speculative_state_blocks = False

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        vllm_config: VllmConfig,
        layer_idx: int = 0,
        ple_dense_layer_id: int | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.model_config: ModelConfig = model_config
        self.cache_config: CacheConfig = cache_config
        self.layer_idx = layer_idx
        self.ple_dense_layer_id = (
            int(ple_dense_layer_id)
            if ple_dense_layer_id is not None
            else int(layer_idx)
        )
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self.activation = "silu"
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            int(config.ple_embed_dim),
            self.ple_dense_layer_id,
            prefix=f"{prefix}.ple_embedding",
            quant_config=quant_config,
            params_dtype=model_config.dtype,
        )
        self.kv_proj = MergedColumnParallelLinear(
            int(config.ple_embed_dim),
            [self.hc_hidden_size, self.hidden_size],
            bias=False,
            params_dtype=model_config.dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_proj",
            disable_tp=True,
        )
        norm_args = (
            self.hc_hidden_size,
            config.rms_norm_eps,
            self.hidden_size,
            model_config.dtype,
        )
        self.norm_key = GroupedGemmaRMSNorm(*norm_args)
        self.norm_query = GroupedGemmaRMSNorm(*norm_args)
        self.norm_conv = GroupedGemmaRMSNorm(*norm_args)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=self.conv_state_len,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=model_config.dtype,
        )
        nn.init.zeros_(self.conv1d.weight)
        self.conv1d.weight._no_reinit = True
        self.kv_cache = (torch.tensor([]),)
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:
        return PleShortConvAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        return None

    def get_state_shape(self) -> Sequence[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.hc_hidden_size,
            conv_kernel=self.conv_state_len + 1,
            num_spec=self.num_spec_tokens,
        )

    def _short_conv_dilated_dispatch(
        self,
        inputs: torch.Tensor,
        residual: torch.Tensor,
        metadata: PleShortConvAttentionMetadata,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
    ) -> None:
        if metadata.checkpoint is not None:
            raise NotImplementedError(
                "CPU Qwen4Exp PLE does not support prefill checkpoint export."
            )
        num_prefills = metadata.num_prefills
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        num_prefill_tokens = metadata.num_prefill_tokens
        has_prefill = num_prefills > 0
        has_decode = num_decodes > 0
        has_spec = metadata.spec_sequence_masks is not None
        has_non_spec = has_prefill or has_decode
        if not (has_spec or has_non_spec):
            return
        inputs = inputs[: metadata.num_actual_tokens]
        residual = residual[: metadata.num_actual_tokens]
        # Every launch writes its rows in the original token order; the
        # residual is updated once all rows have read the previous state.
        conv_output = torch.empty_like(inputs)

        spec_token_indices = None
        non_spec_token_indices = None
        if has_spec and has_non_spec:
            assert metadata.spec_token_indx is not None
            assert metadata.non_spec_token_indx is not None
            spec_token_indices = metadata.spec_token_indx
            non_spec_token_indices = metadata.non_spec_token_indx

        if has_spec:
            assert metadata.spec_state_indices_tensor is not None
            assert metadata.spec_query_start_loc is not None
            assert metadata.num_accepted_tokens is not None
            ple_conv(
                inputs=inputs,
                conv_output=conv_output,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=metadata.spec_state_indices_tensor[
                    : metadata.num_spec_decodes
                ],
                mode="spec",
                dilation=self.short_conv_dilation,
                query_start_loc=metadata.spec_query_start_loc,
                num_accepted_tokens=metadata.num_accepted_tokens,
                spec_query_len=metadata.spec_query_len,
                token_indices=spec_token_indices,
            )

        if has_non_spec:
            state_indices = metadata.state_indices_tensor
            assert state_indices is not None
            if has_prefill:
                state_indices_d, state_indices_p = torch.split(
                    state_indices, [num_decodes, num_prefills], dim=0
                )
                if non_spec_token_indices is None:
                    inputs_d, inputs_p = torch.split(
                        inputs, [num_decode_tokens, num_prefill_tokens], dim=0
                    )
                    output_d, output_p = torch.split(
                        conv_output, [num_decode_tokens, num_prefill_tokens], dim=0
                    )
                    token_indices_d = token_indices_p = None
                else:
                    inputs_d = inputs_p = inputs
                    output_d = output_p = conv_output
                    token_indices_d, token_indices_p = torch.split(
                        non_spec_token_indices,
                        [num_decode_tokens, num_prefill_tokens],
                        dim=0,
                    )

                if has_decode:
                    ple_conv(
                        inputs=inputs_d,
                        conv_output=output_d,
                        conv_state=conv_state,
                        conv_weights=conv_weights,
                        state_indices=state_indices_d,
                        mode="decode",
                        dilation=self.short_conv_dilation,
                        has_initial_states=metadata.has_initial_states_d,
                        token_indices=token_indices_d,
                    )

                query_start_loc = metadata.query_start_loc_p
                if query_start_loc is None:
                    raise ValueError(
                        "query_start_loc_p is required for prefill short-conv"
                    )
                has_initial_states = metadata.has_initial_states_p
                if has_initial_states is None:
                    raise ValueError(
                        "has_initial_states_p is required for prefill short-conv"
                    )
                ple_conv(
                    inputs=inputs_p,
                    conv_output=output_p,
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices=state_indices_p,
                    mode="prefill",
                    dilation=self.short_conv_dilation,
                    query_start_loc=query_start_loc,
                    has_initial_states=has_initial_states,
                    token_indices=token_indices_p,
                )
            else:
                num_decode_rows = (
                    non_spec_token_indices.numel()
                    if non_spec_token_indices is not None
                    else inputs.size(0)
                )
                ple_conv(
                    inputs=inputs,
                    conv_output=conv_output,
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices=state_indices[:num_decode_rows],
                    mode="decode",
                    dilation=self.short_conv_dilation,
                    has_initial_states=metadata.has_initial_states_d,
                    token_indices=non_spec_token_indices,
                )
        residual.add_(conv_output)

    def _short_conv(self, inputs: torch.Tensor, residual: torch.Tensor) -> None:
        torch.ops.vllm.qwen4_exp_cpu_ple_short_conv(inputs, residual, self.prefix)

    def _short_conv_impl(self, inputs: torch.Tensor, residual: torch.Tensor) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            return
        if not isinstance(attn_metadata, dict):
            raise RuntimeError(
                "PLE short-conv expects per-layer attention metadata dict "
                f"during inference, got {type(attn_metadata).__name__}."
            )

        layer_attn_metadata = attn_metadata.get(self.prefix)
        if layer_attn_metadata is None:
            return
        if not isinstance(layer_attn_metadata, PleShortConvAttentionMetadata):
            raise TypeError(
                "Expected PleShortConvAttentionMetadata for layer "
                f"'{self.prefix}', got {type(layer_attn_metadata).__name__}."
            )

        conv_state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        conv_weights = self.conv1d.weight.squeeze(1)

        state_capacity = self.conv_state_len + self.num_spec_tokens
        if state_capacity > 0:
            state_size = conv_state.size(-1)
            if state_size < state_capacity:
                raise RuntimeError(
                    "PLE short-conv cache is smaller than expected for "
                    f"dilated convolution: got {state_size}, "
                    f"expect at least {state_capacity}."
                )
            conv_state = conv_state[..., -state_capacity:]
        self._short_conv_dilated_dispatch(
            inputs=inputs,
            residual=residual,
            metadata=layer_attn_metadata,
            conv_state=conv_state,
            conv_weights=conv_weights.to(dtype=inputs.dtype),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        input_ids = input_ids.reshape(-1)
        if input_ids.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                "PLE expects input_ids and hidden_states to have the same "
                f"token length, got {input_ids.shape[0]} and "
                f"{hidden_states.shape[0]}"
            )
        embeddings = self.ple_embedding(
            input_ids,
            query_start_loc,
            ngram_context,
        )
        embeddings = self.ple_embedding.ngram_embedding.dequantize(
            embeddings,
            hidden_states.dtype,
        )
        kv, _ = self.kv_proj(embeddings)
        key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
        gated_output, conv_input = ple_gate(
            key,
            value,
            hidden_states,
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.norm_key.variance_epsilon,
        )
        self._short_conv(conv_input, gated_output)
        return gated_output


def qwen4_exp_cpu_ple_short_conv(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    layer_name: str,
) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpPLELayer):
        raise TypeError(f"{layer_name} is not a Qwen4Exp PLE owner")
    layer._short_conv_impl(inputs, residual)


direct_register_custom_op(
    op_name="qwen4_exp_cpu_ple_short_conv",
    op_func=qwen4_exp_cpu_ple_short_conv,
    mutates_args=["residual"],
    dispatch_key="CPU",
)


__all__ = [
    "Qwen4ExpPLELayer",
]
