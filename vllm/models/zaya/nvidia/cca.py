# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA compressed convolutional attention (CCA): the layer and its per-step
arguments."""

import importlib.util
import os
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
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata

from .attention_ops import _fused_kv_cache
from .canvas import ZayaCanvas
from .cca_ops import cca_qkv, cca_update_state
from .common import _PDL

_HAS_CUTEDSL_CCA = (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)


def _cutedsl_cca_enabled() -> bool:
    if not _HAS_CUTEDSL_CCA:
        return False
    env = os.environ.get("ZAYA_CUTEDSL_CCA")
    if env is not None:
        return env not in ("0", "false", "False", "no")
    return True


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
        # Set by the attention layer (ZayaAttention): AR and SM100 TF verify
        # steps' keys and values go to its paged cache from here
        self.stores_kv = False
        self._ar_kv: tuple | None = None
        self._kv_stored = False

    def bind(self, attention: "ZayaAttention") -> None:
        # Held outside the module tree: they belong to the parent attention layer
        self._qk_inputs = (attention.qk_norm.temp, attention.rotary_emb)
        self._attention = (attention,)

    def process_weights_after_loading(self) -> None:
        """Lay the grouped conv out as `[heads, tap, in, out]` for the kernel.

        Runs again on a weight reload: the derived tensors are refilled in
        place so captured CUDA graphs keep their addresses, and the cached
        `cca_qkv` arguments are dropped so `_weights()` rebuilds them.
        """
        self._weight_args = None
        heads = self.num_q_heads + self.num_kv_heads
        weight = self.conv_qk_grouped.weight.view(heads, self.head_dim, -1, 2)
        refill_derived(self, "grouped_weight", weight.permute(0, 3, 2, 1).contiguous())
        self.depthwise_weight = self.conv_qk_depthwise.weight.view(-1, 2)
        # The delayed value before a request's first token is v_proj_delayed(0)
        delayed_dim = self.num_kv_heads * self.head_dim // 2
        bias = self.proj.bias
        delayed_init = (
            bias[-delayed_dim:].clone()  # refill_derived needs its own storage
            if bias is not None
            else self.proj.weight.new_zeros(delayed_dim, dtype=torch.float32)
        )
        refill_derived(self, "delayed_init", delayed_init)

    def forward(
        self, proj: torch.Tensor, positions: torch.Tensor, output: torch.Tensor
    ) -> None:
        torch.ops.vllm.zaya_cca(proj, positions, output, self.prefix)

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
        self._kv_stored = False
        attn_metadata = get_forward_context().attn_metadata
        metadata: ShortConvAttentionMetadata | None = None
        if attn_metadata is not None:
            assert isinstance(attn_metadata, dict)
            metadata = attn_metadata.get(self.prefix)  # ty: ignore[invalid-assignment]
        canvas = self.canvas
        if canvas is not None and canvas.active and canvas.mixed_plan is not None:
            self._mix_full_graph(proj, positions, output, canvas, canvas.mixed_plan)
            return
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
                if canvas.joint:
                    # The joint attention reads the cache this writes
                    canvas_rows.update(kv_cache=_fused_kv_cache(*self._attention))
                if canvas.pack_queries:
                    packed_rows: torch.Tensor = canvas.packed_rows  # type: ignore[assignment]
                    q_scale = self._pack_queries(canvas, output, packed_rows.shape[0])
                    canvas_rows.update(
                        q_out=canvas.packed_queries,
                        q_rows=packed_rows,
                        q_scale=q_scale,
                    )
        # On gfx950 drafting steps store their scheduled rows here too, as AR steps do
        rocm_single_forward = canvas is not None and current_platform.is_rocm()
        if (
            metadata is not None
            and (canvas is None or rocm_single_forward)
            and self.stores_kv
        ):
            ar_kv = self._ar_kv_cache()
            if ar_kv is not None:
                canvas_rows["kv_cache"] = ar_kv
        if drafting:
            num_tokens = 0
        conv_state, delayed_state = self.kv_cache
        state = (conv_state, delayed_state) if metadata is not None else (None, None)
        weights = self._weights()
        accepted = None if metadata is None else metadata.num_accepted_tokens
        committed = True
        cutedsl_base_ok = (
            _cutedsl_cca_enabled()
            and self.num_q_heads == 8
            and self.num_kv_heads == 2
            and self.head_dim == 128
            and weights[10] == 64
            and self.proj.bias is None
            and proj.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and conv_state.dtype == torch.bfloat16
            and delayed_state.dtype == torch.bfloat16
            and positions.dtype == torch.int64
        )
        if num_tokens:
            state_indices_d = kwargs.get("state_indices_d")
            slots_i32 = (
                state_indices_d is not None and state_indices_d.dtype == torch.int32
            )
            decode_base_ok = (
                cutedsl_base_ok
                and metadata is not None
                and metadata.num_prefill_tokens == 0
                and state_indices_d is not None
                and kwargs.get("num_decodes", 0) > 0
            )
            sf_cutedsl_ok = (
                decode_base_ok
                and canvas is not None
                and canvas.active
                and decode_rows == 8
                and canvas_rows.get("canvas_rows") == 16
                and (
                    canvas_rows.get("q_rows") is None
                    or canvas_rows["q_rows"].dtype == torch.int64
                )
                and (
                    canvas_rows.get("kv_cache") is None
                    or canvas_rows["kv_cache"][4].dtype == torch.int64
                )
            )
            tf_verify_cutedsl_ok = (
                not sf_cutedsl_ok
                and decode_base_ok
                and accepted is not None
                and not canvas_rows
                and decode_rows == 16
                and conv_state.shape[-2] > decode_rows
                and slots_i32
            )
            tf_kv: tuple[torch.Tensor, ...] | None = None
            if (
                tf_verify_cutedsl_ok
                and self.stores_kv
                and canvas is not None
                and not canvas.active
            ):
                tf_kv = self._tf_kv_cache(num_tokens)
            ar_cutedsl_ok = (
                not sf_cutedsl_ok
                and not tf_verify_cutedsl_ok
                and decode_base_ok
                and canvas is None
                and decode_rows == 1
                and conv_state.shape[-2] > 1
                and slots_i32
                and (
                    canvas_rows.get("kv_cache") is None
                    or (
                        canvas_rows["kv_cache"][0].dtype == torch.bfloat16
                        and canvas_rows["kv_cache"][4].dtype == torch.int64
                    )
                )
            )
            if sf_cutedsl_ok or tf_verify_cutedsl_ok or ar_cutedsl_ok:
                from .cutedsl_cca import cutedsl_cca_qkv

                committed = cutedsl_cca_qkv(
                    proj,
                    output,
                    positions,
                    weights[0],  # cos_sin_cache
                    weights[1],  # depthwise_weight
                    weights[2],  # depthwise_bias
                    weights[3],  # grouped_weight
                    weights[4],  # grouped_bias
                    weights[5],  # k_temperature
                    conv_state,
                    delayed_state,
                    kwargs["state_indices_d"],
                    kwargs["num_decodes"],
                    decode_rows=decode_rows,
                    canvas_start=canvas_rows.get("canvas_start"),
                    canvas_rows=canvas_rows.get("canvas_rows", 0),
                    q_out=canvas_rows.get("q_out"),
                    q_rows=canvas_rows.get("q_rows"),
                    q_scale=canvas_rows.get("q_scale"),
                    kv_cache=(
                        tf_kv if tf_kv is not None else canvas_rows.get("kv_cache")
                    ),
                    commit=True,
                    enable_pdl=_PDL,
                )
                if tf_kv is not None:
                    self._kv_stored = True
            else:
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
                self._kv_stored = canvas_rows.get("kv_cache") is not None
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
            if (
                cutedsl_base_ok
                and draft_canvas.num_reqs > 0
                and draft_canvas.segment_rows == 17
                and draft_canvas.state_indices is not None
                and draft_canvas.state_indices.dtype == torch.int32
            ):
                from .cutedsl_cca import cutedsl_cca_qkv

                cutedsl_cca_qkv(
                    proj,
                    output,
                    positions,
                    weights[0],  # cos_sin_cache
                    weights[1],  # depthwise_weight
                    weights[2],  # depthwise_bias
                    weights[3],  # grouped_weight
                    weights[4],  # grouped_bias
                    weights[5],  # k_temperature
                    conv_state,
                    delayed_state,
                    draft_canvas.state_indices,
                    draft_canvas.num_reqs,
                    decode_rows=draft_canvas.segment_rows,
                    canvas_rows=0,
                    commit=False,
                    enable_pdl=_PDL,
                )
            else:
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

    def _pack_queries(
        self, canvas: ZayaCanvas, output: torch.Tensor, rows: int
    ) -> torch.Tensor | None:
        """Allocate `canvas.packed_queries`: FP8 when the attention takes FP8
        queries (FP8 KV cache), else the model dtype. Returns their scale."""
        attn = self._attention[0].attn
        fp8_q = attn.query_quant is not None and attn.impl.supports_quant_query_input
        canvas.packed_queries = output.new_empty(
            rows,
            self.num_q_heads * self.head_dim,
            dtype=current_platform.fp8_dtype() if fp8_q else None,
        )
        return attn._q_scale if fp8_q else None

    def _mix_full_graph(
        self,
        proj: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        canvas: ZayaCanvas,
        plan,
    ) -> None:
        """`mix` in a FULL-graph mixed step (`ZayaMixedGraphs`):
        the step's requests come from the step plan's persistent buffers and its
        counts from the device, so one graph replays any step that fits it."""
        conv_state, delayed_state = self.kv_cache
        q_scale = self._pack_queries(canvas, output, output.shape[0])
        cca_qkv(  # type: ignore[misc, call-arg, arg-type]
            proj,
            output,
            positions,
            *self._weights(),
            output.shape[0],
            conv_state,
            delayed_state,
            num_decodes=plan.max_reqs,
            num_decode_tokens=0,
            state_indices_d=plan.slot_d,
            num_accepted_tokens=plan.slot_d,  # speculative decode rows (unread)
            query_start_loc_d=plan.qsl_d,
            state_indices_p=plan.slot_p,
            has_initial_state_p=plan.init_p,
            query_start_loc_p=plan.qsl_p,
            decode_rows=plan.decode_rows,
            canvas_start=0,
            canvas_rows=canvas.rows,
            q_out=canvas.packed_queries,
            q_rows=plan.packed,
            q_scale=q_scale,
            kv_cache=_fused_kv_cache(*self._attention),
            block_t=16,
            num_warps=4,
            counts=plan.counts,
            max_reqs=plan.max_reqs,
        )
        cca_update_state(
            proj,
            positions,
            conv_state,
            delayed_state,
            self.qk_dim,
            self.delayed_offset,
            True,
            0,
            0,
            plan.slot_d,
            plan.qsl_d,
            plan.slot_p,
            plan.init_p,
            plan.qsl_p,
            counts=plan.counts,
            checkpoint=plan.checkpoint,
        )

    def _paged_kv_cache(
        self,
    ) -> tuple[tuple[torch.Tensor, ...] | None, Any]:
        """Layer's cached K/V views + step's slot mapping, and attention metadata."""
        from vllm.model_executor.layers.attention.attention import (
            get_attention_context,
        )

        attention = self._attention[0]
        attn_meta, layer, kv_cache, slot_mapping = get_attention_context(
            attention.attn.layer_name
        )
        if slot_mapping is None or kv_cache.ndim < 4 or kv_cache.numel() == 0:
            return None, attn_meta
        cached = self._ar_kv
        if cached is None or cached[0] is not kv_cache:
            if current_platform.is_rocm():
                from ..amd.rocm import split_kv_cache

                key_cache, value_cache = split_kv_cache(kv_cache, layer.head_size)
            else:
                key_cache, value_cache = kv_cache.transpose(1, 2).split(
                    layer.head_size, dim=-1
                )
            cached = (kv_cache, key_cache, value_cache, layer._k_scale, layer._v_scale)
            self._ar_kv = cached
        return (*cached[1:], slot_mapping), attn_meta

    def _ar_kv_cache(self) -> tuple[torch.Tensor, ...] | None:
        """`cca_qkv`'s `kv_cache` for an AR step (`stores_kv`): the layer's
        key / value views, kept across steps, and the step's slots."""
        return self._paged_kv_cache()[0]

    def _tf_kv_cache(self, num_tokens: int) -> tuple[torch.Tensor, ...] | None:
        """`cutedsl_cca_qkv`'s BF16 `kv_cache` for a pure-decode TF verify step."""
        kv, attn_meta = self._paged_kv_cache()
        if kv is None or attn_meta is None:
            return None
        if getattr(attn_meta, "num_actual_tokens", num_tokens) > num_tokens:
            return None
        key_cache, value_cache, _, _, slot_mapping = kv
        if (
            key_cache.dtype != torch.bfloat16
            or value_cache.dtype != torch.bfloat16
            or key_cache.shape[2] != self.num_kv_heads
            or key_cache.shape[3] != self.head_dim
            or key_cache.stride() != value_cache.stride()
            or key_cache.stride(3) != 1
            or slot_mapping.dtype != torch.int64
            or not slot_mapping.is_contiguous()
            or slot_mapping.shape[0] < num_tokens
        ):
            return None
        return kv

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
    op_name="zaya_cca", op_func=_zaya_cca, mutates_args=["output"]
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
