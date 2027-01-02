# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2025 The vLLM team.
# Copyright 2025 The Qwen Team.
# Copyright 2025 The HuggingFace Inc. team.
# All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only Qwen3.5 Series compatible with HuggingFace weights."""

from collections.abc import Iterable
from itertools import islice
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import (
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
)

import vllm.envs as envs
from vllm.config import CompilationMode, MultiModalConfig, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
    get_input_scale_layout,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    nvfp4_weight_padding_bytes,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    ScaleLayout,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsReplaySSM,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5MoeProcessingInfo,
    Qwen3_5ProcessingInfo,
)
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP as Qwen3NextMLP
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextDecoderLayer,
    Qwen3NextModel,
    Qwen3NextSparseMoeBlock,
    QwenNextMixtureOfExperts,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    mrope_positions_factor,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import aux_stream, current_stream

from ..common.fused_gdn_gated_norm import fused_gdn_gated_rms_norm
from .ops.ag_gemm import ag_gemm
from .ops.fused_norm_quant import (
    FP8_DTYPE,
    NORM_QUANT,
    gemma_add_rms_norm,
    gemma_add_rms_norm_quant,
)
from .ops.gemm_rs import gemm_rs
from .sequence_parallel import init_fused_sp_min_tokens, use_fused_sp


def _norm_quant_spec(
    linear: nn.Module,
) -> tuple[QuantKey, ScaleLayout | None] | None:
    """The input quant key and scale layout of `linear` that the fused norms
    can produce.

    Checked per call: keys are exposed after weight loading, and LoRA hides
    them (requires_unquantized_input).
    """
    layout = get_input_scale_layout(linear)
    key = get_input_quant_key(linear, layout)
    if key is None or (key, layout) not in NORM_QUANT:
        return None
    if key in (kFp8Dynamic128Sym, kMxfp8Dynamic):
        return (key, layout) if linear.input_size_per_partition % 128 == 0 else None
    # The norm writes block scales for K = hidden_size in whole 4-column tiles;
    # swizzled NVFP4 consumers also require unpadded weights.
    if key == kNvfp4Dynamic and (
        linear.input_size_per_partition % 64
        or (layout is None and nvfp4_weight_padding_bytes(linear))
    ):
        return None
    return key, layout


def _fused_gdn_gated_rms_norm_quant(
    *,
    x: torch.Tensor,
    out: torch.Tensor,
    out_proj: LinearBase,
    **kwargs,
) -> torch.Tensor | QuantizedActivation:
    """GDN gated norm, quantized for out_proj when it takes static FP8."""
    if get_input_quant_key(out_proj) != kFp8StaticTensorSym:
        fused_gdn_gated_rms_norm(x=x, out=out, **kwargs)
        return out
    scale = out_proj.input_scale
    q = torch.empty(x.shape, dtype=FP8_DTYPE, device=x.device)
    fused_gdn_gated_rms_norm(x=x, out=q, scale=scale, **kwargs)
    return QuantizedActivation(
        data=q,
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kFp8StaticTensorSym,
    )


class Qwen3_5RMSNorm(nn.Module):
    """Gemma-style RMSNorm: flashinfer kernels, or the Triton
    `gemma_add_rms_norm` below SM80 / without FlashInfer (whose norm
    module cannot JIT-build there).

    With `residual`, both paths update it in place; the flashinfer path
    also updates `x` in place. Use the returned tensors.

    `reduce_inputs`: in `forward_fused`, an `x` that comes with a
    residual is the un-reduced TP partial of a row-parallel linear, and the
    norm absorbs its all-reduce. An `x` without a residual (first decoder
    layer, MTP layer) is always complete.
    """

    def __init__(
        self, hidden_size: int, eps: float = 1e-6, reduce_inputs: bool = False
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        set_weight_attrs(self.weight, {"dummy_weight_value": 0.0})
        self.variance_epsilon = eps
        self.reduce_inputs = reduce_inputs
        self.use_flashinfer = (
            current_platform.has_device_capability(80) and has_flashinfer()
        )

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not self.use_flashinfer:
            y = gemma_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
            return (y, residual) if residual is not None else y

        from flashinfer.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm

        if residual is None:
            return gemma_rmsnorm(x, self.weight, self.variance_epsilon)

        gemma_fused_add_rmsnorm(x, residual, self.weight, self.variance_epsilon)
        return x, residual

    def forward_fused(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        linear: LinearBase | None,
        *,
        write_y: bool = False,
    ) -> tuple[QuantizedActivation | None, torch.Tensor | None, torch.Tensor]:
        """`forward` with the preceding TP all-reduce (`reduce_inputs`)
        and the consumer `linear`'s input quantization fused in.

        When `linear`'s input quant key is supported, the normed activation
        is quantized for it; x is then not modified.

        Returns the quantized normed activation (or None), the normed
        activation in x's dtype (when the quantized one is None, or when
        `write_y`; else None) and the residual (x when `residual` is None).
        """
        allreduce = self.reduce_inputs and residual is not None
        spec = None if linear is None else _norm_quant_spec(linear)
        if spec is None:
            if allreduce:
                assert residual is not None
                from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
                    fused_allreduce_gemma_rms_norm,
                )

                return None, *fused_allreduce_gemma_rms_norm(x, residual, self)
            if residual is None:
                return None, self(x), x
            return None, *self(x, residual)

        assert linear is not None
        key, layout = spec
        if key == kNvfp4Dynamic:
            scale = linear.input_global_scale_inv
        elif key == kFp8StaticTensorSym:
            scale = linear.input_scale
        else:
            scale = None
        if allreduce:
            assert residual is not None
            from .ops.fused_allreduce_norm_quant import (
                fused_allreduce_gemma_rms_norm_quant,
            )

            out = fused_allreduce_gemma_rms_norm_quant(
                x, residual, self.weight, self.variance_epsilon, scale, key, layout
            )
            if out is not None:
                return out
            # No FlashInfer AR+norm (unavailable or above its workspace
            # budget): explicit all-reduce, then the Triton norm-quant.
            x = tensor_model_parallel_all_reduce(x)
        q, block_scale, y = gemma_add_rms_norm_quant(
            x, residual, self.weight, self.variance_epsilon, scale, key, write_y, layout
        )
        qa = QuantizedActivation(
            data=q,
            scale=block_scale,
            orig_dtype=x.dtype,
            orig_shape=x.shape,
            quant_key=key,
            scale_layout=layout,
        )
        return qa, y, x if residual is None else residual


def _use_tp_mlp_overlap(vllm_config: VllmConfig) -> bool:
    extra = vllm_config.additional_config
    if not isinstance(extra, dict) or extra.get("qwen3_5_tp_mlp_overlap") is not True:
        return False
    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    return (
        model.hf_text_config.model_type == "qwen3_5_text"
        and not getattr(model.hf_text_config, "layer_scale", False)
        and model.dtype == torch.bfloat16
        and parallel.tensor_parallel_size > 1
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not parallel.use_ubatching
        and vllm_config.quant_config is None
        and vllm_config.lora_config is None
        and vllm_config.speculative_config is None
        and vllm_config.compilation_config.mode == CompilationMode.NONE
        and not envs.VLLM_BATCH_INVARIANT
    )


class Qwen3_5DecoderLayer(Qwen3NextDecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super(Qwen3NextDecoderLayer, self).__init__()

        config = vllm_config.model_config.hf_text_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        parallel_config = vllm_config.parallel_config
        quant_config = vllm_config.quant_config

        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        is_moe_layer = config.model_type == "qwen3_5_moe_text"
        self.use_attn_reduce_scatter_for_moe = (
            parallel_config.use_sequence_parallel_moe and is_moe_layer
        )
        self.mlp_stream = aux_stream() if _use_tp_mlp_overlap(vllm_config) else None
        if self.mlp_stream is not None:
            self.mlp_events = (torch.cuda.Event(), torch.cuda.Event())
            # Keep small GEMMs and graph buckets intact.
            self.mlp_overlap_threshold = max(
                512, vllm_config.compilation_config.max_cudagraph_capture_size or 0
            )

        # Defer row-parallel all-reduces to the following norm
        # (deepseek_v32 pattern); exclude PP and SP.
        self.use_fused_allreduce_norm = (
            get_tensor_model_parallel_world_size() > 1
            and parallel_config.pipeline_parallel_size == 1
            and not self.use_attn_reduce_scatter_for_moe
            and self.mlp_stream is None
        )
        if self.use_fused_allreduce_norm:
            from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
                flashinfer_trtllm_fused_allreduce_norm,
            )

            self.use_fused_allreduce_norm = (
                flashinfer_trtllm_fused_allreduce_norm is not None
            )
        # Whether this layer's MLP/MoE leaves an un-reduced partial, i.e.
        # whether the *next* norm (or the final norm) must do the all-reduce.
        self.mlp_output_is_partial = self.use_fused_allreduce_norm
        reduce_results = not (
            self.use_attn_reduce_scatter_for_moe
            or self.use_fused_allreduce_norm
            or self.mlp_stream is not None
        )

        if self.layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config=config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=reduce_results,
                # This path runs outside torch.compile, as the overlap requires.
                overlap_ba_proj=True,
                # Recover the inductor gated-norm fusion (z read strided
                # from packed qkvz), with out_proj's input quant fused in.
                fused_gdn_gated_rms_norm=_fused_gdn_gated_rms_norm_quant,
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(
                config,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=reduce_results,
                mrope_positions_factor=mrope_positions_factor(vllm_config),
            )
            self.self_attn.use_fused_output_gate = True
        else:
            raise ValueError(f"Invalid layer_type {self.layer_type}")

        if config.model_type == "qwen3_5_moe_text":
            self.mlp = Qwen3NextSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
                reduce_results=not self.use_fused_allreduce_norm,
            )
            if self.use_fused_allreduce_norm:
                # reduce_results=False is only honored on the plain-TP late-AR
                # path (skip_final_all_reduce); EP/all2all, SP, zero experts,
                # and replicated shared experts all produce or add a complete
                # output, which a downstream fused norm would all-reduce again.
                # NOTE: moe_config is shared across layers; the condition is
                # layer-uniform, so this reset is idempotent.
                moe_config = self.mlp.experts.moe_config
                moe_partial_ok = (
                    moe_config.skip_final_all_reduce
                    and moe_config.tp_size > 1
                    and moe_config.ep_size == 1
                    and moe_config.dp_size == 1
                    and not self.mlp.replicate_shared_expert
                )
                if moe_config.skip_final_all_reduce and not moe_partial_ok:
                    moe_config.skip_final_all_reduce = False
                self.mlp_output_is_partial = moe_partial_ok
        elif config.model_type == "qwen3_5_text":
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=reduce_results,
            )
        else:
            raise ValueError(f"Invalid model_type {config.model_type}")

        # The previous layer's MLP output is a partial whenever this layer's
        # is (layer-uniform); attention output whenever its all-reduce is
        # deferred.
        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            reduce_inputs=self.mlp_output_is_partial,
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            reduce_inputs=self.use_fused_allreduce_norm,
        )

        self.layer_scale = getattr(config, "layer_scale", False)
        if self.layer_scale:
            self.attn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )
            self.ffn_layer_scale = torch.nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    config.hidden_size,
                ),
            )

    def _overlap_mlp(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Overlap each slice's dense MLP with the other slice's TP reduction."""
        stream = self.mlp_stream
        assert stream is not None
        reduce = tensor_model_parallel_all_reduce
        mlp = self.mlp
        assert isinstance(mlp, Qwen3NextMLP)
        if (
            x.shape[0] <= self.mlp_overlap_threshold
            or torch.cuda.is_current_stream_capturing()
        ):
            hidden, residual = self.post_attention_layernorm(reduce(x), residual)
            hidden = mlp(hidden)
            return reduce(hidden), residual

        def run_mlp(inp: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
            # RMSNorm updates disjoint residual views in place.
            hidden, _ = self.post_attention_layernorm(inp, res)
            gate_up, _ = mlp.gate_up_proj(hidden)
            hidden = mlp.act_fn(gate_up)
            del gate_up  # Let down_proj reuse this stream's storage.
            return mlp.down_proj(hidden)[0]

        cut = x.shape[0] // 2
        head = reduce(x[:cut])
        # Keep all collectives on the caller stream. Reuse the out-of-place
        # reduction buffer to release the head output before the tail MLP.
        tail, head_out = maybe_execute_in_parallel(
            lambda: reduce(x[cut:]),
            lambda: head.copy_(run_mlp(head, residual[:cut])),
            *self.mlp_events,
            aux_stream=stream,
        )
        first, tail_out = maybe_execute_in_parallel(
            lambda: reduce(head_out),
            lambda: run_mlp(tail, residual[cut:]),
            *self.mlp_events,
            aux_stream=stream,
        )
        last = reduce(tail_out)
        # Order auxiliary stream reuse after the caller's last read of tail_out.
        stream.wait_stream(current_stream())
        return torch.cat((first, last)), residual

    def _gdn_sp_output(self, x: torch.Tensor) -> torch.Tensor:
        return gemm_rs(self.linear_attn.out_proj, x)

    def _fused_sp_attention(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = positions.shape[-1]
        if self.layer_type == "linear_attention":
            # Both GDN input projections consume the same gathered stream.
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
            hidden_states = self.linear_attn.forward_cuda(
                hidden_states, output_projection=self._gdn_sp_output
            )
        else:
            attn = self.self_attn
            qkv = ag_gemm(attn.qkv_proj, hidden_states, num_tokens)
            q, k, v, gate = attn._project_qkv_gate(qkv, positions)
            hidden_states = attn.attn(q, k, v)
            if gate is not None:
                hidden_states, _ = fused_sigmoid_gate_mul(hidden_states, gate)
            hidden_states = gemm_rs(attn.o_proj, hidden_states)

        if self.layer_scale:
            hidden_states = hidden_states * (
                self.attn_layer_scale.to(hidden_states.dtype)[0] + 1
            )
        return hidden_states

    def _forward_sp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        fuse_sp: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if fuse_sp:
            hidden_states = self._fused_sp_attention(hidden_states, positions)
        else:
            hidden_states = self._forward_attention(hidden_states, positions)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if self.use_attn_reduce_scatter_for_moe:
            hidden_states = self.mlp(hidden_states, already_sequence_parallel=True)
        else:
            assert isinstance(self.mlp, Qwen3NextMLP)
            gate_up = ag_gemm(self.mlp.gate_up_proj, hidden_states, positions.shape[-1])
            hidden_states = gemm_rs(self.mlp.down_proj, self.mlp.act_fn(gate_up))
        if self.layer_scale:
            hidden_states = hidden_states * (
                self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
            )
        return hidden_states, residual

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs: object,
    ):
        fuse_sp = kwargs.get("fuse_sp") is True
        if self.use_attn_reduce_scatter_for_moe or fuse_sp:
            return self._forward_sp(hidden_states, residual, positions, fuse_sp)

        # Each norm absorbs the preceding row-parallel linear's deferred
        # all-reduce (reduce_inputs) and quantizes for its consumer when it
        # can. layer_scale commutes with the deferred all-reduce.
        is_gdn = self.layer_type == "linear_attention"
        in_proj = self.linear_attn.in_proj_qkvz if is_gdn else self.self_attn.qkv_proj
        # GDN's in_proj_ba reads the unquantized normed activation.
        in_proj_input, hidden_states, residual = self.input_layernorm.forward_fused(
            hidden_states,
            residual,
            in_proj,
            write_y=is_gdn,
        )
        if is_gdn:
            hidden_states = self.linear_attn.forward_cuda(
                hidden_states, qkvz_input=in_proj_input
            )
        else:
            hidden_states = self.self_attn(
                hidden_states=hidden_states if in_proj_input is None else in_proj_input,
                positions=positions,
            )

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                hidden_states = hidden_states * (
                    self.attn_layer_scale.to(hidden_states.dtype) + 1
                )

        if self.mlp_stream is not None:
            return self._overlap_mlp(hidden_states, residual)

        # The MoE router needs the unquantized activation.
        gate_up = self.mlp.gate_up_proj if isinstance(self.mlp, Qwen3NextMLP) else None
        mlp_input, hidden_states, residual = (
            self.post_attention_layernorm.forward_fused(
                hidden_states, residual, gate_up
            )
        )
        hidden_states = self.mlp(hidden_states if mlp_input is None else mlp_input)

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
                )
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, "
                    f"{len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (
                    self.ffn_layer_scale.to(hidden_states.dtype) + 1
                )

        return hidden_states, residual


class Qwen3_5Model(nn.Module, EagleModelMixin):
    # Qwen3.5 ships the GDN in_proj checkpoints separately (qwen3-next
    # pre-fuses them); fuse them on top of the qwen3-next QKV/gate_up mapping.
    hf_to_vllm_mapper = Qwen3NextModel.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_stacked={
            ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)),
            ".in_proj_z": (".in_proj_qkvz", 3),
            ".in_proj_b": (".in_proj_ba", 0),
            ".in_proj_a": (".in_proj_ba", 1),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig = (
            vllm_config.model_config.hf_text_config
        )
        parallel_config = vllm_config.parallel_config

        eplb_config = parallel_config.eplb_config
        self.num_redundant_experts = eplb_config.num_redundant_experts

        self.config = config
        self.quant_config = vllm_config.quant_config

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank or (
            config.tie_word_embeddings and get_pp_group().is_last_rank
        ):
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str):
            return Qwen3_5DecoderLayer(
                vllm_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        # Dense can switch to SP dynamically. MoE requires an existing SP layout.
        self.fused_sp_min_tokens = (
            init_fused_sp_min_tokens(vllm_config)
            if config.model_type == "qwen3_5_text" or self.use_sequence_parallel
            else None
        )
        # Mirror of the decoder layers' flag (uniform across layers): when
        # True, every layer returns its MLP/MoE output as an un-reduced TP
        # partial, so the final norm and eagle aux captures must all-reduce.
        self.mlp_output_is_partial = getattr(
            self.layers[self.start_layer], "mlp_output_is_partial", False
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"],
            config.hidden_size,
            sequence_parallel=self.use_sequence_parallel,
        )

        if get_pp_group().is_last_rank:
            self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @property
    def use_sequence_parallel(self) -> bool:
        return self.layers[self.start_layer].use_attn_reduce_scatter_for_moe

    def _maybe_add_hidden_state(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        use_sequence_parallel: bool = False,
    ) -> list[torch.Tensor]:
        if residual is None and layer_idx in self.aux_hidden_state_layers:
            # The layer-0 capture aliases the embeddings, which become the
            # first residual and are mutated in place by the next layer's
            # fused-add norm; capture by value.
            hidden_states = hidden_states.clone()
        if (
            residual is not None
            and self.mlp_output_is_partial
            and not use_sequence_parallel
            and layer_idx in self.aux_hidden_state_layers
        ):
            # hidden_states is an un-reduced TP partial; the aux capture needs
            # the complete hidden state.
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return super()._maybe_add_hidden_state(
            aux_hidden_states, layer_idx, hidden_states, residual
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        full_num_tokens = positions.shape[-1]
        fuse_sp = use_fused_sp(full_num_tokens, self.fused_sp_min_tokens)
        use_sequence_parallel = self.use_sequence_parallel or fuse_sp
        if use_sequence_parallel and get_pp_group().is_first_rank:
            hidden_states = sequence_parallel_chunk(hidden_states)

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
                fuse_sp=fuse_sp,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states,
                layer_idx + 1,
                hidden_states,
                residual,
                use_sequence_parallel=use_sequence_parallel,
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        if self.mlp_output_is_partial and not use_sequence_parallel:
            # The last layer's MLP/MoE output is an un-reduced TP partial;
            # fuse its all-reduce into the final norm.
            from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
                fused_allreduce_gemma_rms_norm,
            )

            hidden_states, _ = fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.norm
            )
        else:
            hidden_states, _ = self.norm(hidden_states, residual)
        if use_sequence_parallel:
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                hidden_states = torch.cat([hidden_states, *aux_hidden_states], dim=-1)
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                hidden_states = hidden_states[:full_num_tokens]
                hidden_states, *aux_hidden_states = hidden_states.split(
                    hidden_size, dim=-1
                )
            else:
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                hidden_states = hidden_states[:full_num_tokens]
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class Qwen3_5ForCausalLMBase(
    nn.Module,
    HasInnerState,
    IsHybrid,
    SupportsEagle3,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsReplaySSM,
):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["gate_proj", "up_proj"],
        # GDN fused projections.
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    # Maps PEFT embed/lm_head LoRA targets onto vLLM embedding wrappers.
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    # Some community text-only checkpoints keep the extraneous
    # `model.language_model.` prefix inherited from the VL training stack.
    # Strip it so both prefixed and clean checkpoints load correctly.
    # Pooling checkpoints saved from the VL classes also carry the vision tower,
    # and the bare `Qwen3_5Model` layout has no leading `model.`.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": None,
            "language_model.": "model.",
            "visual.": None,
            "mtp.": None,
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        scheduler_config = vllm_config.scheduler_config
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.scheduler_config = scheduler_config
        self.model = Qwen3_5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = layers

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
            vllm_config.cache_config.use_replayssm,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        cache_config = vllm_config.cache_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
            cache_config.replayssm_buffer_len if cache_config.use_replayssm else None,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0


class Qwen3_5ForCausalLM(Qwen3_5ForCausalLMBase):
    pass


class Qwen3_5MoeForCausalLM(Qwen3_5ForCausalLMBase, QwenNextMixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        # set MoE hyperparameters
        self.set_moe_parameters()


########################################################
# Qwen3_5-Dense
########################################################


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5ForConditionalGeneration(
    Qwen3VLForConditionalGeneration, IsHybrid, SupportsReplaySSM
):
    supports_multimodal_pruning = True

    hf_to_vllm_mapper = (
        Qwen3VLForConditionalGeneration.hf_to_vllm_mapper
        | WeightsMapper(orig_to_new_prefix={"mtp.": None})
    )

    packed_modules_mapping = Qwen3VLForConditionalGeneration.packed_modules_mapping | {
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # protocols have not __init__ method, so we need to use nn.Module.__init__
        nn.Module.__init__(self)
        config: Qwen3_5Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = cast(
            MultiModalConfig, vllm_config.model_config.multimodal_config
        )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(multimodal_config)
        self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

        # attributes needed by EVS-related functions inherited from Qwen3-VL
        self.use_deepstack = hasattr(config.vision_config, "deepstack_visual_indexes")
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )
        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)

        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        is_multimodal = _require_is_multimodal(is_multimodal)

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        """Run forward pass for Qwen3.5.

        With mrope enabled (default for Qwen3VL-class models), `positions`
        has shape `(3, seq_len)`, otherwise `(seq_len,)`.
        """
        if intermediate_tensors is not None:
            inputs_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

        return hidden_states

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits_local(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
            vllm_config.cache_config.use_replayssm,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        cache_config = vllm_config.cache_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
            cache_config.replayssm_buffer_len if cache_config.use_replayssm else None,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()


########################################################
# Qwen3_5-MoE
########################################################


class Qwen3_5_MoeMixtureOfExperts(MixtureOfExperts):
    language_model: Qwen3_5MoeForCausalLM
    num_local_physical_experts: int

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.language_model.model.layers:
            if isinstance(layer.mlp, Qwen3NextSparseMoeBlock):
                moe = layer.mlp
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def set_moe_parameters(self):
        self.moe_layers = []
        example_moe = None
        for layer in self.language_model.model.layers:
            if isinstance(layer, Qwen3_5DecoderLayer) and isinstance(
                layer.mlp, Qwen3NextSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)

        if example_moe is None:
            raise RuntimeError(
                "No Qwen3_5 layer found in the language_model.model.layers."
            )

        # Set MoE hyperparameters
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5MoeForConditionalGeneration(
    Qwen3_5ForConditionalGeneration, Qwen3_5_MoeMixtureOfExperts
):
    # For MoE LoRA weights loading
    is_3d_moe_weight: ClassVar[bool] = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # protocols have not __init__ method, so we need to use nn.Module.__init__
        nn.Module.__init__(self)
        config: Qwen3_5MoeConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = cast(
            MultiModalConfig, vllm_config.model_config.multimodal_config
        )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(multimodal_config)
        self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

        # attributes needed by EVS-related functions inherited from Qwen3-VL
        self.use_deepstack = hasattr(config.vision_config, "deepstack_visual_indexes")
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5MoeForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )
        self._init_marker_embed_tokens(vllm_config, prefix, use_quant_config=False)

        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )

        # set MoE hyperparameters
        self.set_moe_parameters()
