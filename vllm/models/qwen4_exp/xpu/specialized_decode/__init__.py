# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP2 whole-layer decode for the Qwen4Exp 35B-A3B BF16/FP8 checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.scaled_mm.xpu import XPUW8A16FP8LinearKernel
from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExpertsFp8
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from .peer import FailStop, agree, region

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from ..model import Qwen4ExpDecoderLayer

logger = init_logger(__name__)

MAX_ROWS = 8
SHORT_CONTEXT = 33_792
MAX_CONTEXT = 1_048_576


def validate_config(config: VllmConfig) -> None:
    model, parallel, cache = (
        config.model_config,
        config.parallel_config,
        config.cache_config,
    )
    spec = config.speculative_config
    compilation = config.compilation_config
    text = model.hf_text_config
    shapes = {
        "hidden_size": 2048,
        "hc_count": 4,
        "hc_lowrank": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
    }
    errors = [
        f"{name} must be {size}"
        for name, size in shapes.items()
        if getattr(text, name, None) != size
    ]
    checks = (
        (
            parallel.tensor_parallel_size != 2
            or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.nnodes != 1
            or parallel.enable_expert_parallel
            or parallel.enable_eplb
            or parallel.use_sequence_parallel_moe
            or parallel.use_ubatching
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1,
            "one local TP2 group is required",
        ),
        (
            model.dtype != torch.bfloat16
            or model.quantization != "fp8_per_tensor"
            or cache.cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_cache_dtype not in ("auto", "bfloat16")
            or model.max_model_len > MAX_CONTEXT,
            (
                "requires online fp8_per_tensor, BF16 activations/KV and at most "
                f"{MAX_CONTEXT} tokens"
            ),
        ),
        (
            not getattr(text, "norm_topk_prob", True) or text.hidden_act != "silu",
            "requires renormalized top-k and SiLU experts",
        ),
        (
            spec is not None
            and (
                spec.method != "mtp"
                or not 1 <= spec.num_speculative_tokens <= 7
                or spec.enable_adaptive_verification
                or spec.uses_dynamic_speculative_decoding()
            ),
            "requires fixed-width MTP with up to seven draft tokens",
        ),
        (
            compilation.mode != CompilationMode.NONE,
            "requires compilation mode 0",
        ),
        (
            config.attention_config.hisparse_config is not None,
            "requires device-resident QSA caches without HiSparse",
        ),
        (
            config.lora_config is not None
            or config.kv_transfer_config is not None
            or config.weight_transfer_config is not None
            or config.aux_output_config.enable_return_routed_experts
            or model.enable_sleep_mode
            or config.offload_config.uva.cpu_offload_gb > 0
            or config.offload_config.prefetch.offload_group_size > 0
            or envs.VLLM_BATCH_INVARIANT,
            (
                "requires resident weights without LoRA, cache transfer, "
                "routed-expert export, sleep or batch-invariant mode"
            ),
        ),
    )
    errors.extend(reason for bad, reason in checks if bad)
    if errors:
        raise ValueError("Qwen4 XPU mono: " + "; ".join(errors))


def _fp8(linear) -> list[torch.Tensor]:
    if linear.bias is not None or not isinstance(
        linear.quant_method.fp8_linear, XPUW8A16FP8LinearKernel
    ):
        raise ValueError("Qwen4 XPU mono requires bias-free W8A16 FP8 linears")
    return [linear.weight.t(), linear.weight_scale]


def _expert_matrix(weight: torch.Tensor, outputs: int) -> torch.Tensor:
    return weight if weight.shape[1] == outputs else weight.transpose(1, 2)


def _weights(layer: Qwen4ExpDecoderLayer) -> list[torch.Tensor]:
    result = []
    for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
        result.extend(
            [
                hc.hc_norm.weight,
                hc.input_mix_weight_down_block_inject.weight,
                hc.input_mix_weight_up.weight,
            ]
        )

    mlp = layer.mlp
    if (
        layer.use_hc_sequence_parallel
        or mlp.is_sequence_parallel
        or mlp.replicate_shared_expert
        or mlp.shared_expert is None
    ):
        raise ValueError("Qwen4 XPU mono requires TP-sharded routed and shared experts")
    routed, shared = mlp.experts.routed_experts, mlp.shared_expert
    kernel = routed.quant_method.moe_kernel
    if kernel is None or not isinstance(kernel.fused_experts, XPUExpertsFp8):
        raise ValueError("Qwen4 XPU mono requires the XPU FP8 expert backend")
    experts = kernel.fused_experts
    # The upstream FP8 loader pre-packs these parameters in place.
    if experts.fused_moe_impl is None:
        raise ValueError("Qwen4 XPU mono requires loaded and packed expert weights")
    mixer = (
        layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    )
    out = mixer.out_proj if layer.layer_type == "linear_attention" else mixer.o_proj
    result.extend(
        [
            *_fp8(out),
            mlp.gate.weight,
            mlp.shared_expert_gate.weight,
            _expert_matrix(routed.w13_weight, 512),
            routed.w13_weight_scale,
            _expert_matrix(routed.w2_weight, 2048),
            routed.w2_weight_scale,
            *_fp8(shared.gate_up_proj),
            *_fp8(shared.down_proj),
        ]
    )
    if layer.layer_type == "linear_attention":
        if mixer.conv1d.bias is not None or mixer.gqa_interleaved_layout:
            raise ValueError("Qwen4 XPU mono requires noninterleaved, bias-free GDN")
        return result + [
            *_fp8(mixer.in_proj_qkvz),
            *_fp8(mixer.in_proj_ba),
            mixer.conv1d.weight,
            mixer.A_log,
            mixer.dt_bias,
            mixer.norm.weight,
        ]

    rope = mixer.rotary_emb
    if (
        not mixer.fuse_indexer_projection
        or mixer.kv_cache_torch_dtype != torch.bfloat16
        or mixer.indexer.indexer_dtype != torch.bfloat16
        or rope.rotary_dim != 64
        or not rope.is_neox_style
        or (
            getattr(rope, "mrope_section", None) is not None
            and (list(rope.mrope_section) != [11, 11, 10] or not rope.mrope_interleaved)
        )
    ):
        raise ValueError("Qwen4 XPU mono requires BF16 QSA and the 64D Qwen4 RoPE")
    return result + [
        *_fp8(mixer.qkv_proj),
        mixer.q_norm.weight,
        mixer.k_norm.weight,
        mixer.indexer.q_layernorm.weight,
        mixer.indexer.k_layernorm.weight,
        rope.cos_sin_cache,
    ]


class MonoLayer:
    def __init__(
        self, layer: Qwen4ExpDecoderLayer, index, ipc, workspace, control, selection
    ):
        self.layer = layer
        self.qsa = layer.layer_type != "linear_attention"
        self.selection = selection
        self.prefix = (
            layer.self_attn.layer_name if self.qsa else layer.linear_attn.prefix
        )
        self.native = torch.classes.qwen4_mono.Layer(
            ipc,
            index,
            workspace,
            control,
            _weights(layer),
            self.qsa,
            layer.config.rms_norm_eps,
        )

    def launch(
        self,
        step: Step,
        hidden: torch.Tensor,
        previous: torch.Tensor | None,
        injection: torch.Tensor | None,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = hidden.shape[0]
        combined = torch.empty_like(hidden)
        output = hidden.new_empty((rows, self.layer.config.hidden_size))
        logits = hidden.new_empty((rows, self.layer.config.hc_count))
        args = (hidden, previous, injection, combined, output, logits)
        md = step.metadata[self.prefix]
        if self.qsa:
            a = self.layer.self_attn
            indexer = a.indexer
            raw = step.metadata[indexer.raw_key_cache.prefix]
            compressed = step.metadata[indexer.compressed_key_cache.prefix]
            self.native.qsa(
                *args,
                positions,
                [
                    md.block_table,
                    raw.block_table,
                    compressed.block_table,
                    md.slot_mapping,
                    raw.slot_mapping,
                    compressed.slot_mapping,
                    raw.logical_positions,
                    raw.token_to_req,
                ],
                [
                    a.kv_cache,
                    indexer.raw_key_cache.kv_cache,
                    indexer.compressed_key_cache.kv_cache,
                ],
                self.selection,
                md.num_actual_tokens,
                False,
            )
        else:
            mixer = self.layer.linear_attn
            conv, state = mixer.kv_cache
            if step.width == 1:
                slots = md.non_spec_state_indices_tensor.unsqueeze(-1)
                accepted = None
            else:
                slots = md.spec_state_indices_tensor
                accepted = md.num_accepted_tokens
            self.native.gdn(
                *args,
                conv,
                state,
                slots,
                accepted,
                step.width,
                mixer.norm.activation == "sigmoid",
            )
        return combined, output, logits


@dataclass(frozen=True)
class Step:
    metadata: dict
    width: int


class SpecializedDecode:
    def __init__(self, config: VllmConfig, model, draft):
        tp = get_tp_group()
        ops = torch.ops.qwen4_mono
        max_context = config.model_config.max_model_len
        long_context = max_context > SHORT_CONTEXT
        errors = []
        if not hasattr(ops, "supported") or not ops.supported():
            errors.append("requires the Qwen4 native extension on a 32-core Xe2 GPU")
        if long_context and not (
            hasattr(ops, "workspace_bytes_for_context")
            and hasattr(ops, "long_qsa_kernel_resources")
        ):
            errors.append(
                f"windows above {SHORT_CONTEXT} tokens require the native "
                "long-context QSA extension"
            )
        if model.use_hc_sequence_parallel or (
            draft is not None and draft.use_hc_sequence_parallel
        ):
            errors.append("HC sequence parallelism is enabled")
        agree(errors, tp.cpu_group, "configuration")

        resources = []
        errors = []
        try:
            resources = [ops.kernel_resources(qsa) for qsa in (False, True)]
            if long_context:
                resources.append(ops.long_qsa_kernel_resources())
            if any(len(r) != 4 or r[0] < 32 for r in resources):
                errors.append(f"32 resident work-groups required, got {resources}")
            workspace_bytes = (
                ops.workspace_bytes_for_context(max_context)
                if long_context
                else ops.workspace_bytes()
            )
        except RuntimeError as error:
            errors.append(str(error))
        agree(errors, tp.cpu_group, "native kernel setup")

        target_layers = list(model.layers)
        # Drafts that reuse step-0 indices need one layout across eager/graph
        # and across the eight-row dispatch boundary.
        draft_layers = (
            list(draft.layers)
            if draft is not None and draft.topk_positions_buffer is None
            else []
        )
        if draft is not None and not draft_layers:
            logger.info_once(
                "Qwen4 XPU mono uses the standard MTP drafter with top-k reuse."
            )
        all_layers = target_layers + draft_layers
        ipc = region(len(all_layers), tp)
        device = next(model.parameters()).device
        workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
        control = torch.zeros(
            (len(all_layers), ops.control_words()), dtype=torch.int32, device=device
        )
        # The native QSA selection stores token positions and a valid count.
        # The upstream model's top-k buffer stores compressed block indices.
        selection = torch.empty(
            (MAX_ROWS, config.model_config.hf_text_config.indexer_budget + 4),
            dtype=torch.int32,
            device=device,
        )
        layers = []
        errors = []
        for i, layer in enumerate(all_layers):
            try:
                layers.append(
                    MonoLayer(layer, i, ipc, workspace, control[i], selection)
                )
            except (AttributeError, RuntimeError, ValueError) as error:
                errors.append(f"layer {i}: {error}")
                break
        agree(errors, tp.cpu_group, "weight binding")
        n = len(target_layers)
        self.layers = layers[:n]
        self.draft_layers = layers[n:]
        self.gdn_prefix = next(layer.prefix for layer in self.layers if not layer.qsa)
        self.qsa_prefix = next(layer.prefix for layer in self.layers if layer.qsa)
        self.fail_stop = FailStop(ipc.health(), tp.cpu_group)
        self.target_width = config.num_speculative_tokens + 1
        model.specialized_decode = self
        if draft_layers:
            draft.specialized_decode = self
        logger.info(
            "Qwen4 XPU mono registered %d target layers and %d MTP layers. "
            "Level Zero resources (resident groups, static SLM, private, spill): %s",
            len(self.layers),
            len(self.draft_layers),
            resources,
        )

    def _metadata(self, positions: torch.Tensor) -> dict | None:
        # Check the step's physical rows, including any graph padding.
        rows = positions.shape[-1]
        if not 1 <= rows <= MAX_ROWS or not is_forward_context_available():
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        metadata = context.attn_metadata
        return metadata if isinstance(metadata, dict) else None

    def plan(self, positions: torch.Tensor) -> Step | None:
        metadata = self._metadata(positions)
        if metadata is None:
            return None
        gdn = metadata.get(self.gdn_prefix)
        qsa = metadata.get(self.qsa_prefix)
        if not isinstance(gdn, GDNAttentionMetadata) or qsa is None or gdn.num_prefills:
            return None
        rows = positions.shape[-1]
        if not gdn.num_spec_decodes:
            if 1 <= gdn.num_decodes <= rows and qsa.max_query_len == 1:
                logger.info_once("Qwen4 XPU mono target decode with %d rows", rows)
                return Step(metadata, 1)
            return None
        width = gdn.uniform_spec_sequence_length
        if (
            not gdn.num_decodes
            and width == self.target_width
            and gdn.num_spec_decodes * width <= rows
            and rows % width == 0
            and qsa.max_query_len == width
        ):
            logger.info_once(
                "Qwen4 XPU mono target verify with %d rows, width %d", rows, width
            )
            return Step(metadata, width)
        return None

    def plan_draft(self, positions: torch.Tensor, index: int) -> Step | None:
        metadata = self._metadata(positions)
        if metadata is None:
            return None
        layer = self.draft_layers[index].layer.self_attn
        main = metadata.get(layer.layer_name)
        raw = metadata.get(layer.indexer.raw_key_cache.prefix)
        if main is None or raw is None or raw.num_prefills:
            return None
        if 1 <= main.max_query_len <= self.target_width:
            logger.info_once(
                "Qwen4 XPU mono draft with %d rows, width %d",
                positions.shape[-1],
                main.max_query_len,
            )
            return Step(metadata, main.max_query_len)
        return None
