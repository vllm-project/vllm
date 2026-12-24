# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaNet layer for the Qwen4Exp CPU model.

Every step runs the layer core (conv, gated delta rule and gated RMSNorm) as
one C++ op; this module only maps the step's metadata onto the op's
speculative, decode and prefill token groups, following the shared CPU path in
vllm/model_executor/layers/mamba/ops/cpu/gdn_attention.py.
"""

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


class Qwen4ExpCPUGatedDeltaNet(QwenGatedDeltaNetAttention):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert not self.gqa_interleaved_layout and self.activation == "silu"
        assert self.norm.activation in ("silu", "sigmoid")

    def forward_cpu(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        core_attn_out = torch.empty(
            (hidden_states.size(0), self.value_dim // self.tp_size),
            dtype=hidden_states.dtype,
        )
        torch.ops.vllm.qwen4_exp_cpu_gdn(mixed_qkvz, ba, core_attn_out, self.prefix)
        output, _ = self.out_proj(core_attn_out)
        return output

    def _core(
        self, mixed_qkvz: torch.Tensor, ba: torch.Tensor, output: torch.Tensor
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            output.zero_()
            return
        assert isinstance(attn_metadata, dict)
        metadata = attn_metadata[self.prefix]
        assert isinstance(metadata, GDNAttentionMetadata)
        gdn_forward(self, metadata, mixed_qkvz, ba, output)


def gdn_forward(
    layer: QwenGatedDeltaNetAttention,
    md: GDNAttentionMetadata,
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Run the core of `layer` for one step's metadata into `output`."""
    num_tokens = md.num_actual_tokens
    output[num_tokens:].zero_()
    if num_tokens == 0:
        return
    conv_cache, ssm_cache = layer.kv_cache
    spec_args: list[torch.Tensor | None] = [None, None, None, None]
    num_decodes = 0
    decode_args: list[torch.Tensor | None] = [None, None]
    prefill_indices = prefill_args = None
    prefill_start = 0
    checkpoint_args: list[torch.Tensor | None] = [None, None]

    if md.spec_sequence_masks is not None:
        rows = md.num_spec_decodes
        mixed = md.num_prefills > 0 or md.num_decodes > 0
        assert md.spec_state_indices_tensor is not None
        assert md.num_accepted_tokens is not None
        assert md.spec_query_start_loc is not None
        spec_args = [
            md.spec_token_indx if mixed else None,
            md.spec_state_indices_tensor[:rows].to(torch.int32),
            md.num_accepted_tokens[:rows].to(torch.int32),
            md.spec_query_start_loc[: rows + 1],
        ]
        if mixed and md.non_spec_token_indx is not None:
            prefill_indices = md.non_spec_token_indx
            prefill_args = (
                md.prefill_state_indices,
                md.prefill_query_start_loc,
                md.has_initial_state,
            )
    else:
        state_indices = md.non_spec_state_indices_tensor
        query_start_loc = md.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None
        decodes, prefills = md.num_decodes, md.num_prefills
        if decodes:
            num_decodes = md.num_decode_tokens
            decode_args = [
                state_indices[:decodes],
                query_start_loc[: decodes + 1],
            ]
        if prefills:
            assert md.has_initial_state is not None
            prefill_start = md.num_decode_tokens
            rows = slice(decodes, decodes + prefills)
            prefill_args = (
                state_indices[rows],
                query_start_loc[decodes : decodes + prefills + 1] - prefill_start,
                md.has_initial_state[rows],
            )
            # Speculative decoding's wide conv buffers take no checkpoints.
            wide_conv_buffer = conv_cache.size(1) > layer.conv_kernel_size - 1
            if md.checkpoint is not None and not wide_conv_buffer:
                slots = md.checkpoint.state_indices[rows]
                checkpoint_args = [
                    md.checkpoint.checkpoint_offsets[rows].masked_fill(
                        slots == NULL_BLOCK_ID, 0
                    ),
                    slots,
                ]

    torch.ops._C.gdn_forward_cpu(
        mixed_qkvz[:num_tokens],
        ba[:num_tokens],
        conv_cache,
        layer.conv1d.weight,
        layer.conv1d._cpu_unpacked_conv_weight,
        layer.conv1d.bias,
        layer.A_log,
        layer.dt_bias,
        ssm_cache,
        layer.norm.weight,
        layer.norm.eps,
        layer.norm.activation == "sigmoid",
        layer.num_k_heads // layer.tp_size,
        layer.head_k_dim,
        *spec_args,
        num_decodes,
        *decode_args,
        prefill_indices,
        prefill_start,
        *(prefill_args or (None, None, None)),
        *checkpoint_args,
        output[:num_tokens],
    )


def qwen4_exp_cpu_gdn(
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpCPUGatedDeltaNet):
        raise TypeError(f"{layer_name} is not a Qwen4Exp CPU GDN layer")
    layer._core(mixed_qkvz, ba, output)


direct_register_custom_op(
    op_name="qwen4_exp_cpu_gdn",
    op_func=qwen4_exp_cpu_gdn,
    mutates_args=["output"],
    dispatch_key="CPU",
)
