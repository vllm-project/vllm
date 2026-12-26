# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA compressed convolutional attention (CCA): the layer and its per-step
arguments."""

from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata

from .canvas import ZayaCanvas
from .cca_ops import cca_qkv, cca_update_state

# cca_qkv's weight arguments: cos_sin_cache, depthwise weight and bias, grouped
# weight and bias, k_temperature, delayed_init, then the q/kv head counts, head
# dim and rotary dim.
CCAWeights = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    int,
    int,
]

if TYPE_CHECKING:
    from .attention import ZayaAttention


def _cca_state_shapes(
    vllm_config: VllmConfig,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """`(raw q/k inputs, delayed values)` of one CCA layer.

    The two inputs and one delayed value before the next token, plus one more of
    each per speculative token (see `cca_ops`).
    """
    config = vllm_config.model_config.hf_config
    heads = config.num_attention_heads + config.num_key_value_heads
    history = config.cca_time0 + config.cca_time1 - 2
    num_spec = vllm_config.num_speculative_tokens
    delayed_dim = config.num_key_value_heads * config.head_dim // 2
    return (history + num_spec, heads * config.head_dim), (1 + num_spec, delayed_dim)


def _cca_state_dtypes(vllm_config: VllmConfig) -> tuple[torch.dtype, torch.dtype]:
    (dtype,) = MambaStateDtypeCalculator.short_conv_state_dtype(
        vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype
    )
    return dtype, dtype


class ZayaCCA(MambaBase, nn.Module):
    """Compressed Convolutional Attention q/k/v projection.

    q/k mix over a causal conv of the raw projections, and half of v comes from the
    previous token, so each request keeps that history in Mamba state. QK-norm and
    RoPE are fused into the same kernel.
    """

    def __init__(
        self,
        config: ZayaConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.prefix = prefix
        self.num_q_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        q_dim = self.num_q_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.qk_dim = q_dim + kv_dim
        self.delayed_offset = self.qk_dim + kv_dim // 2
        # q_proj, k_proj, v_proj_current, v_proj_delayed
        self.proj = MergedColumnParallelLinear(
            config.hidden_size,
            [q_dim, kv_dim, kv_dim // 2, kv_dim // 2],
            bias=config.attention_bias,
            quant_config=quant_config,
            return_bias=False,
            disable_tp=True,
            prefix=f"{prefix}.proj",
        )
        self.conv_qk_depthwise = nn.Conv1d(
            self.qk_dim, self.qk_dim, config.cca_time0, groups=self.qk_dim
        )
        self.conv_qk_grouped = nn.Conv1d(
            self.qk_dim,
            self.qk_dim,
            config.cca_time1,
            groups=self.num_q_heads + self.num_kv_heads,
        )
        assert config.cca_time0 == config.cca_time1 == 2

        self.vllm_config = get_current_vllm_config()
        self.vllm_config.compilation_config.static_forward_context[prefix] = self
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        self.canvas: ZayaCanvas | None = None
        self._weight_args: CCAWeights | None = None

    def bind(self, attention: "ZayaAttention") -> None:
        # Held outside the module tree: they belong to the parent attention layer
        self._qk_inputs = (attention.qk_norm.temp, attention.rotary_emb)

    def process_weights_after_loading(self) -> None:
        """Lay the grouped conv out as `[heads, tap, in, out]` for the kernel."""
        heads = self.num_q_heads + self.num_kv_heads
        weight = self.conv_qk_grouped.weight.view(heads, self.head_dim, -1, 2)
        self.grouped_weight = weight.permute(0, 3, 2, 1).contiguous()
        self.depthwise_weight = self.conv_qk_depthwise.weight.view(-1, 2)
        # The delayed value before a request's first token is v_proj_delayed(0)
        delayed_dim = self.num_kv_heads * self.head_dim // 2
        bias = self.proj.bias
        self.delayed_init = (
            bias[-delayed_dim:]
            if bias is not None
            else self.proj.weight.new_zeros(delayed_dim, dtype=torch.float32)
        )

    def forward(
        self, proj: torch.Tensor, positions: torch.Tensor, output: torch.Tensor
    ) -> None:
        torch.ops.vllm.zaya_cca_xpu(proj, positions, output, self.prefix)

    def _weights(self) -> CCAWeights:
        """`cca_qkv`'s weight arguments, fixed once the weights are loaded."""
        if self._weight_args is None:
            k_temperature, rotary_emb = self._qk_inputs
            self._weight_args = (
                rotary_emb.cos_sin_cache,
                self.depthwise_weight,
                self.conv_qk_depthwise.bias,
                self.grouped_weight,
                self.conv_qk_grouped.bias,
                k_temperature,
                self.delayed_init,
                self.num_q_heads,
                self.num_kv_heads,
                self.head_dim,
                rotary_emb.rotary_dim,
            )
        return self._weight_args

    def mix(
        self, proj: torch.Tensor, positions: torch.Tensor, output: torch.Tensor
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        metadata: ShortConvAttentionMetadata | None = None
        if attn_metadata is not None:
            assert isinstance(attn_metadata, dict)
            metadata = attn_metadata.get(self.prefix)  # ty: ignore[invalid-assignment]
        canvas = self.canvas
        drafting = canvas is not None and canvas.active and canvas.num_tokens == 0
        if drafting:
            metadata = None  # A double-forward draft: the canvas alone
        kwargs: dict[str, Any] = {}
        decode_rows = 0
        canvas_rows: dict[str, Any] = {}
        num_tokens = proj.shape[0]
        if metadata is not None:  # Not a profile run
            rows = self.kv_cache[0].shape[-2] - 1  # 1 + num_spec
            kwargs, num_tokens, decode_rows = _cca_step_args(metadata, rows)
            if canvas is not None and canvas.active:
                # Single-forward drafting: the canvas follows the scheduled rows
                canvas_rows = dict(
                    canvas_start=canvas.num_tokens, canvas_rows=canvas.rows
                )
        if drafting:
            num_tokens = 0
        conv_state, delayed_state = self.kv_cache
        state = (conv_state, delayed_state) if metadata is not None else (None, None)
        weights = self._weights()
        accepted = None if metadata is None else metadata.num_accepted_tokens
        committed = True
        if num_tokens:
            committed = cca_qkv(  # type: ignore[misc, call-arg, arg-type]
                proj,
                output,
                positions,
                *weights,
                num_tokens,
                *state,
                num_accepted_tokens=accepted,
                decode_rows=decode_rows,
                **canvas_rows,
                **kwargs,
            )
        if metadata is not None:
            cca_update_state(
                proj,
                positions,
                conv_state,
                delayed_state,
                self.qk_dim,
                self.delayed_offset,
                committed,
                **kwargs,
                checkpoint=metadata.checkpoint,
            )
        if drafting:
            draft_canvas: ZayaCanvas = canvas  # type: ignore[assignment]
            # Continue from the accepted tokens without changing the state
            cca_qkv(
                proj,
                output,
                positions,
                *weights,
                draft_canvas.num_reqs * draft_canvas.segment_rows,
                conv_state,
                delayed_state,
                num_decodes=draft_canvas.num_reqs,
                num_decode_tokens=draft_canvas.num_reqs * draft_canvas.segment_rows,
                state_indices_d=draft_canvas.state_indices,
                num_accepted_tokens=draft_canvas.num_accepted,
                query_start_loc_d=draft_canvas.query_start_loc,
                decode_rows=draft_canvas.segment_rows,
                commit=False,
            )

    def get_cache_checkpoint_alignment(self) -> int | None:
        # The state at a checkpoint is a copy of its last inputs.
        return 1

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return _cca_state_shapes(self.vllm_config)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return _cca_state_dtypes(self.vllm_config)

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        # CCA needs only the per-request slots, which is all ShortConv's metadata has
        return MambaAttentionBackendEnum.SHORT_CONV


@eager_break_during_capture
def _zaya_cca(
    proj: torch.Tensor, positions: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    get_forward_context().no_compile_layers[layer_name].mix(proj, positions, output)


direct_register_custom_op(
    op_name="zaya_cca_xpu", op_func=_zaya_cca, mutates_args=["output"]
)

# The last step's CCA arguments; every layer of a step shares one metadata object
_CCA_STEP: list = [None, None]


def _cca_step_args(
    metadata: ShortConvAttentionMetadata, rows: int
) -> tuple[dict[str, Any], int, int]:
    """`cca_qkv`'s per-step arguments (request slots, query starts, token
    counts), built once per step rather than once per layer."""
    if _CCA_STEP[0] is not metadata or _CCA_STEP[1][3] != rows:
        assert isinstance(metadata, ShortConvAttentionMetadata)
        state_d = metadata.state_indices_tensor_d
        kwargs = dict(
            num_decodes=metadata.num_decodes,
            num_decode_tokens=metadata.num_decode_tokens,
            state_indices_d=None if state_d is None else state_d[:, 0],
            query_start_loc_d=metadata.query_start_loc_d,
            state_indices_p=metadata.state_indices_tensor_p,
            has_initial_state_p=metadata.has_initial_states_p,
            query_start_loc_p=metadata.query_start_loc_p,
        )
        num_tokens = metadata.num_decode_tokens + metadata.num_prefill_tokens
        decode_rows = (
            rows if metadata.num_decode_tokens == metadata.num_decodes * rows else 0
        )
        # Holding the metadata keeps its id from being reused by a later step
        _CCA_STEP[0] = metadata
        _CCA_STEP[1] = (kwargs, num_tokens, decode_rows, rows)
    kwargs, num_tokens, decode_rows, _ = _CCA_STEP[1]
    return kwargs, num_tokens, decode_rows
