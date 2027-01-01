# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM's CUDA DSA entry point and GLM-5.3 specialized decode."""

from functools import partial

import torch

from vllm import envs
from vllm.config import CompilationMode, CUDAGraphMode, ParallelGroup, VllmConfig
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.model_executor.layers.fused_embed_norm import (
    fused_embed_eh_norm,
    fused_embed_norm,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.models.common.ops.fused_eh_norm import fused_eh_norm
from vllm.models.common.ops.sequence_parallel import is_sequence_parallel_active
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.import_utils import has_cutedsl

from ..glm52_low_latency_gemm import run_glm52_plan
from ..model import DeepseekV32ForCausalLM
from ..mtp import DeepseekV32MTP, DeepseekV32MultiTokenPredictorLayer

logger = init_logger(__name__)

MAX_TOKENS = 32


def use_glm53_specialized_decode(vllm_config: VllmConfig) -> bool:
    model = vllm_config.model_config
    if model.hf_config.model_type != "glm_moe_dsa":
        return False
    extra = vllm_config.additional_config
    backend = extra.get("decode_backend", "auto") if isinstance(extra, dict) else "auto"
    if backend == "stock":
        return False
    if backend not in ("auto", "latency_specialized"):
        raise ValueError(
            "Supported decode_backend values are auto/stock/latency_specialized"
        )
    # Earlier GLM checkpoints share the same architecture and geometry.
    if backend == "auto" and not {"glm-5.3", "models--zai-org--glm-5.3"}.intersection(
        model.model.lower().split("/")
    ):
        return False

    parallel = vllm_config.parallel_config
    compilation = vllm_config.compilation_config
    offload = vllm_config.offload_config
    spec = vllm_config.speculative_config
    quant = vllm_config.quant_config
    graphs = compilation.cudagraph_mode
    checks = (
        (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(90)
            and has_cutedsl()
            and model.dtype == torch.bfloat16,
            "Hopper with NVLink multicast, CuTe DSL and BF16 activations",
        ),
        (
            model.quantization == "fp8"
            and isinstance(quant, Fp8Config)
            and quant.is_checkpoint_fp8_serialized
            and quant.weight_block_size == [128, 128]
            and quant.online_quantization_config is None
            and model.hf_text_config.hidden_size == 6144
            and getattr(model.hf_text_config, "num_experts_per_tok", None) == 8,
            "native 128x128 block-FP8 weights and GLM-5.3 geometry",
        ),
        (
            parallel.tensor_parallel_size in (4, 8)
            and parallel.pipeline_parallel_size
            == parallel.data_parallel_size
            == parallel.max_dcp_size
            == parallel.for_group(ParallelGroup.Q_PROJ).prefill_context_parallel_size
            == 1
            and not parallel.enable_expert_parallel
            and not parallel.use_sequence_parallel_moe
            and not parallel.use_ubatching,
            "TP4 or TP8 without PP, DP, EP, SP, context parallelism or DBO",
        ),
        (
            graphs is not None
            and graphs.separate_routine()
            and compilation.mode
            in (CompilationMode.NONE, CompilationMode.VLLM_COMPILE),
            "separate FULL decode CUDA graphs",
        ),
        (
            spec is None
            or (spec.method == "mtp" and not spec.enable_adaptive_verification),
            "no speculation or uniform MTP verification",
        ),
        (
            vllm_config.lora_config is None
            and not envs.VLLM_BATCH_INVARIANT
            and not model.enable_sleep_mode
            and not offload.uva.cpu_offload_gb
            and not offload.prefetch.offload_group_size,
            "LoRA, batch invariance, sleep mode and weight offloading disabled",
        ),
    )
    missing = [requirement for ok, requirement in checks if not ok]
    if missing:
        if backend == "auto":
            return False
        raise ValueError("GLM-5.3 latency_specialized requires " + "; ".join(missing))
    if backend == "auto":
        comm = getattr(get_tp_group().device_communicator, "symm_mem_comm", None)
        return comm is not None and not comm.disabled
    return True


def _build_mlp(mlp, tokens):
    from vllm.models.glm5next.nvidia.specialized_decode.shared_expert import (
        uses_ue8m0_activation,
    )

    from .fp8 import DecodeWeights, DenseMlp, block_fp8_params

    gate, down = mlp.gate_up_proj, mlp.down_proj
    w13 = block_fp8_params(gate)
    w2 = block_fp8_params(down)
    if w13 is None or w2 is None:
        return None
    ue8m0 = uses_ue8m0_activation(gate)
    if ue8m0 != uses_ue8m0_activation(down):
        return None
    stage = DenseMlp(w13[0], w13[1], w2[0], w2[1], float("inf"), ue8m0)
    stage.prepare(tokens)
    if not stage.compiled:
        return None
    mlp.decode_weights = DecodeWeights(
        (w13[0], stage.w13), (w13[1], stage.s13), (w2[0], stage.w2), (w2[1], stage.s2)
    )
    return stage


def _dense_forward(x, stage, mlp):
    return stage(x) if x.shape[0] in stage.compiled else mlp(x)


def _build_moe(moe, stream):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    from .moe import RouteMajorExperts, RouteMajorMoEOutput

    routed = moe.experts.routed_experts
    stock = routed.quant_method.moe_kernel
    if (
        stock is None
        or type(stock.fused_experts) is not TritonExperts
        or type(stock.prepare_finalize) is not MoEPrepareAndFinalizeNoDPEPModular
        or routed.apply_router_weight_on_input
        or routed.expert_map is not None
        or moe.shared_experts is None
    ):
        return moe
    experts = stock.fused_experts
    if (
        not experts.quant_config.use_fp8_w8a8
        or experts.block_shape != [128, 128]
        or experts.expects_unquantized_inputs
        or experts.quantization_emulation
    ):
        return moe
    kernel = RouteMajorExperts(routed, stock)
    shared = moe.shared_experts
    stage = _build_mlp(shared, (1, 2))
    shared_forward = (
        shared if stage is None else partial(_dense_forward, stage=stage, mlp=shared)
    )

    def run(x):
        main = torch.cuda.current_stream(x.device)
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            shared_output = shared_forward(x)
        weights, ids = moe.experts.router.select_experts(
            hidden_states=x,
            router_logits=moe.experts.gate(x)[0],
            topk_indices_dtype=torch.int32,
        )
        output = kernel(x, weights, ids)
        main.wait_stream(stream)
        return RouteMajorMoEOutput(output, weights, ids, shared_output)

    logger.info_once("GLM-5.3 specialized decode uses route-major MoE finalize")
    return run


class Glm53Decode:
    def __init__(self, layers, final_norm):
        self.layers = layers
        self.final_norm = final_norm
        self.attn_name = layers[0].self_attn.layer_name
        self.ar_norm = None
        self.logits_gather = None
        self.lm_head = None

    def _prepare(self):
        from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

        from .all_reduce_norm import Glm53AllReduceNorm
        from .attention import PROJECTION_TOKENS, Glm53DsaDecode

        final_norm = self.final_norm
        # On TP8, use the fused boundary where the small-token projections
        # also run. At larger sizes the stock boundary is faster.
        max_tokens = (
            max(PROJECTION_TOKENS) if get_tp_group().world_size == 8 else MAX_TOKENS
        )
        ar_norm = Glm53AllReduceNorm(
            hidden_size=final_norm.weight.numel(),
            max_num_tokens=max_tokens,
            top_k=8,
            eps=final_norm.variance_epsilon,
            device=final_norm.weight.device,
        )
        self.stages = []
        stream = torch.cuda.Stream(device=final_norm.weight.device)
        next_norms = [layer.input_layernorm for layer in self.layers[1:]] + [final_norm]
        for layer, next_norm in zip(self.layers, next_norms, strict=True):
            mlp = layer.mlp
            ffn = mlp
            if isinstance(mlp, DeepseekV2MoE):
                ffn = _build_moe(mlp, stream)
            elif (stage := _build_mlp(mlp, PROJECTION_TOKENS)) is not None:
                ffn = partial(_dense_forward, stage=stage, mlp=mlp)
            attention = Glm53DsaDecode(layer.self_attn)
            # run after the attention post-load hook has rebuilt W_UV.
            layer.decode_weights = attention.decode_weights
            self.stages.append(
                (attention, layer.post_attention_layernorm, ffn, next_norm)
            )
        self.ar_norm = ar_norm

    def supports(self, positions: torch.Tensor) -> bool:
        if not torch.cuda.is_current_stream_capturing():
            if self.ar_norm is None:
                self._prepare()
            return False
        if (
            self.ar_norm is None
            or not self.ar_norm.supports(positions.shape[0])
            or not is_forward_context_available()
        ):
            return False
        context = get_forward_context()
        if context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            return False
        metadata = context.attn_metadata
        md = metadata.get(self.attn_name) if isinstance(metadata, dict) else None
        return isinstance(md, MLACommonMetadata) and (
            md.num_decode_tokens == positions.shape[0]
        )

    def compute_logits(self, processor, lm_head, x):
        if (
            not 1 <= x.shape[0] <= MAX_TOKENS
            or x.dtype != torch.bfloat16
            or lm_head.weight.dtype != torch.bfloat16
            or lm_head.weight.shape[0] % 8
            or processor.head_dtype not in (None, torch.bfloat16)
            or processor.logits_as_input
            or not processor.use_all_gather
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        if self.logits_gather is None:
            from vllm.models.glm5next.nvidia.specialized_decode.gemm import Projection
            from vllm.models.glm5next.nvidia.specialized_decode.logits_gather import (
                LogitsGather,
            )

            weight = lm_head.weight
            self.logits_gather = LogitsGather(
                columns=weight.shape[0], capacity=MAX_TOKENS, device=weight.device
            )
            if processor.soft_cap is None and processor.scale == 1.0:
                self.lm_head = Projection(weight)
        if (
            self.lm_head is not None
            and x.shape[0] <= 2
            and self.lm_head.supports(x.shape[0])
            and x.is_contiguous()
        ):
            logits = self.lm_head(x)
        else:
            logits = processor(lm_head, x, skip_gather=True)
        return self.logits_gather(logits)[:, : processor.org_vocab_size]

    def run(self, positions, x, attn_in=None):
        logger.info_once("GLM-5.3 specialized decode captures %d tokens", x.shape[0])
        ar_norm = self.ar_norm
        assert ar_norm is not None
        residual = x
        x = self.layers[0].input_layernorm(x) if attn_in is None else attn_in
        for attention, post_attention_norm, ffn, next_norm in self.stages:
            x = attention(positions, x)
            x, residual = ar_norm(x, residual, post_attention_norm.weight.data)
            x, residual = ar_norm(ffn(x), residual, next_norm.weight.data)
        return x


class GlmMoeDsaForCausalLM(DeepseekV32ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.specialized_decode = (
            Glm53Decode(self.model.layers, self.model.norm)
            if use_glm53_specialized_decode(vllm_config)
            else None
        )

    def get_model_state_cls(self):
        from ..request_parallel import GlmDsaModelState

        return GlmDsaModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        request_plan=None,
    ) -> torch.Tensor | IntermediateTensors:
        if request_plan is not None and request_plan.mla:
            from ..request_parallel import run_mla_model

            return run_mla_model(
                self.model, input_ids, positions, inputs_embeds, request_plan
            )
        if request_plan is not None:
            return self.model.forward_with_layout(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                request_plan=request_plan,
            )
        model = self.model
        decode = self.specialized_decode
        if (
            decode is None
            or intermediate_tensors is not None
            or (
                model.use_residual_sequence_parallel
                and is_sequence_parallel_active(
                    True, positions.shape[0], model.residual_sp_min_tokens
                )
            )
            or not decode.supports(positions)
        ):
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )

        attn_in = None
        if inputs_embeds is None:
            assert input_ids is not None
            if model.replicated_embed:
                inputs_embeds, attn_in = fused_embed_norm(
                    input_ids,
                    model.embed_tokens.weight,
                    chain_weight=model.layers[model.start_layer].input_layernorm.weight,
                    eps=model.config.rms_norm_eps,
                )
            else:
                inputs_embeds = model.embed_input_ids(input_ids)
        return decode.run(positions, inputs_embeds, attn_in)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        decode = self.specialized_decode
        if decode is not None:
            logits = decode.compute_logits(
                self.logits_processor, self.lm_head, hidden_states
            )
            if logits is not None:
                return logits
        return super().compute_logits(hidden_states)

    def configure_mtp_draft(self, draft_model: torch.nn.Module) -> None:
        if self.specialized_decode is None or type(draft_model) is not DeepseekV32MTP:
            return
        layers = draft_model.model.layers
        for layer in layers.values():
            layer.forward = _Glm53MtpDecode(layer).forward
        draft_model.prefer_local_argmax_reduction = bool(layers)


class _Glm53MtpDecode:
    def __init__(self, layer: DeepseekV32MultiTokenPredictorLayer):
        self.layer = layer
        self.decode = Glm53Decode([layer.mtp_block], layer.shared_head.norm)
        self.stock_forward = layer.forward

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        embed_table: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not self.decode.supports(positions):
            return self.stock_forward(
                input_ids,
                positions,
                previous_hidden_states,
                inputs_embeds,
                embed_table,
                spec_step_index,
            )

        layer = self.layer
        if embed_table is not None:
            eh_input = fused_embed_eh_norm(
                positions,
                input_ids,
                embed_table,
                previous_hidden_states,
                layer.enorm.weight,
                layer.hnorm.weight,
                layer.enorm.variance_epsilon,
            )
        else:
            assert inputs_embeds is not None
            eh_input = fused_eh_norm(
                positions,
                inputs_embeds,
                previous_hidden_states,
                layer.enorm.weight,
                layer.hnorm.weight,
                layer.enorm.variance_epsilon,
            )
        projected = run_glm52_plan(layer._eh_plan, eh_input, layer.eh_proj.weight)
        if projected is None:
            projected = layer.eh_proj(eh_input)
        hidden_states = self.decode.run(positions, projected)
        return hidden_states, hidden_states
