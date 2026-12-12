# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's MoE on one DeepGEMM MegaMoE launch (`--moe-backend
deep_gemm_mega_moe`): the routed ReLU² experts, the shared expert (BF16 or
online MXFP8) and every per-expert output RMSNorm. MXFP4 at TEP4/TEP8 runs
small replicated steps on TRT-LLM over the same weights."""

from collections.abc import Iterable

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    MegaMoEWeightFormat,
    MegaMoEWeightSpec,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4Mxfp8ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    UnfinalizedMoEOutput,
    convert_flashinfer_moe_output,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    convert_weight_to_mxfp4_moe_kernel_format,
)
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    activation_to_flashinfer_int,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import aux_stream

from ..configs import ErgoConfig
from .moe import ErgoSharedExpert
from .ops.sparse_down_sm100 import ErgoSparseDown, sparse_down_supported

# Total tokens of a step up to which TRT-LLM beats MegaMoE: on B300 at TEP4 and
# TEP8 with DSpark k=8, TRT-LLM wins at 32 requests (288 tokens) and MegaMoE at
# 40 (360 tokens).
_TRTLLM_MAX_TOKENS = 288


def trtllm_max_tokens(vllm_config: VllmConfig) -> int:
    """Tokens up to which a step stays replicated and runs TRT-LLM on the
    MegaMoE weights; 0 without the hybrid."""
    parallel = vllm_config.parallel_config
    if (
        vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        and isinstance(vllm_config.quant_config, Mxfp4Config)
        and not parallel.enable_eplb
        and parallel.tensor_parallel_size in (4, 8)
        and parallel.data_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
    ):
        return _TRTLLM_MAX_TOKENS
    return 0


def _online_config(vllm_config: VllmConfig) -> OnlineQuantizationConfig | None:
    quant_config = vllm_config.quant_config
    if isinstance(quant_config, OnlineQuantizationConfig):
        return quant_config
    return getattr(quant_config, "online_quantization_config", None)


def _shared_expert_spec(vllm_config: VllmConfig, prefix: str) -> MegaMoEWeightSpec:
    """The fused shared expert's MegaMoE precision: MXFP8 when online
    quantization selects MXFP8 for the shared expert at `prefix`, else BF16.

    Raises:
        NotImplementedError: If online quantization selects another scheme,
            or only one of the shared expert's linears.

    """
    online_config = _online_config(vllm_config)
    if online_config is None:
        return MEGA_MOE_BF16.routed
    linears = {
        f"{prefix}.up_proj": ColumnParallelLinear,
        f"{prefix}.down_proj": RowParallelLinear,
    }
    resolved = {
        name: online_config.resolve_quant_method_cls(cls, name)
        for name, cls in linears.items()
    }
    if all(r is None for r in resolved.values()):
        return MEGA_MOE_BF16.routed
    if not all(
        r is not None and r[3].weight == kMxfp8Static for r in resolved.values()
    ):
        raise NotImplementedError(
            f"Ergo MegaMoE fuses the shared expert {prefix} in BF16 or MXFP8; "
            "online quantization must select MXFP8 for both up_proj and "
            "down_proj, or neither."
        )
    for name, r in resolved.items():
        assert r is not None
        online_config.quantized_layers[name] = (r[0].value, r[1], r[2])
    return MEGA_MOE_MXFP8.routed


def _check_online_mxfp8(vllm_config: VllmConfig, prefix: str) -> None:
    """MegaMoE quantizes BF16 checkpoint experts to MXFP8 as they load;
    require the online config that asks for it on the FusedMoE path.

    Raises:
        NotImplementedError: If the experts at `prefix` are not set to online
            MXFP8.

    """
    online_config = _online_config(vllm_config)
    if (
        online_config is None
        or (resolved := online_config.resolve_quant_method_cls(RoutedExperts, prefix))
        is None
        or resolved[3].weight != kMxfp8Static
    ):
        raise NotImplementedError(
            "Ergo MegaMoE runs MXFP8 routed experts; pass --quantization online "
            """--quantization-config '{"moe": "mxfp8"}'."""
        )
    source, quant_key_str, target_pattern, _, _ = resolved
    # Counted in the online quantization summary like a FusedMoE layer.
    online_config.quantized_layers[prefix] = (
        source.value,
        quant_key_str,
        target_pattern,
    )


def _weight_format(
    vllm_config: VllmConfig, config: ErgoConfig, prefix: str
) -> MegaMoEWeightFormat:
    """The routed experts' MegaMoE format: MXFP4 or MXFP8 under EP, fused with
    the shared expert.

    Raises:
        NotImplementedError: If MegaMoE cannot run this configuration.

    """
    if not vllm_config.parallel_config.enable_expert_parallel:
        raise NotImplementedError(
            "Ergo MegaMoE requires expert parallel. Enable it with "
            "--enable-expert-parallel."
        )
    assert config.shared_intermediate_size is not None
    assert config.moe_intermediate_size is not None
    if config.shared_intermediate_size % config.moe_intermediate_size:
        raise NotImplementedError(
            f"Ergo's shared expert width {config.shared_intermediate_size} is "
            f"not a multiple of the routed {config.moe_intermediate_size}."
        )
    quant_config = vllm_config.quant_config
    if isinstance(quant_config, Mxfp4Config):
        return MEGA_MOE_MXFP4
    if not isinstance(quant_config, ModelOptMxFp8Config):
        _check_online_mxfp8(vllm_config, prefix)
    return MEGA_MOE_MXFP8


class ErgoMegaMoEExperts(DeepGemmMegaMoEExperts):
    """MegaMoE experts loaded from an Ergo checkpoint, fusing its BF16 shared
    expert, whose unsharded weights they own, as BF16 or online MXFP8.

    Pre-quantized experts are stored `[E, out, in]` with `<name>_scale`
    scales. BF16 experts are stored `[E, in, out]` and quantized to MXFP8 as
    they load, once per local logical expert.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        shared_intermediate_size: int,
        shared_spec: MegaMoEWeightSpec,
        prequantized: bool,
        **kwargs,
    ):
        self._shared_intermediate_size = shared_intermediate_size
        self._shared_spec = shared_spec
        self._prequantized = prequantized
        super().__init__(vllm_config, **kwargs)

    def _fusable_shared_experts(
        self, shared_experts: nn.Module | None
    ) -> tuple[int, MegaMoEWeightSpec | None]:
        """Ergo's shared expert, fused unconditionally."""
        return (
            self._shared_intermediate_size // self.intermediate_size,
            self._shared_spec,
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Load the stacked `up_proj` / `down_proj` experts and their scales,
        and the BF16 `shared_experts.*` tensors, quantized to MXFP8 if fused
        so."""
        for name, weight in weights:
            leaf = name.removesuffix("_scale")
            if name.startswith("shared_experts.") and self._shared_spec.scale_group_k:
                weight = weight.to(self.shared_l1_weight.device, torch.bfloat16)
                values, scales = mxfp8_e4m3_quantize(weight.contiguous())
                yield from super().load_weights(
                    [(name, values), (f"{name}_scale", scales)]
                )
            elif leaf not in ("up_proj", "down_proj"):
                yield from super().load_weights([(name, weight)])
            elif self._prequantized:
                suffix = "weight_scale" if leaf != name else "weight"
                yield from super().load_weights([(f"{leaf}.{suffix}", weight)])
            else:
                yield from self._load_bf16_experts(leaf, weight)

    def _load_bf16_experts(self, leaf: str, experts: torch.Tensor) -> Iterable[str]:
        shard_id, prefix = ("w1", "w13") if leaf == "up_proj" else ("w2", "w2")
        names = (f"{prefix}_weight", f"{prefix}_weight_scale")
        params = [getattr(self, n) for n in names]
        local_logicals = {
            p % self.num_logical_experts
            for p in range(self.experts_start_idx, self.experts_end_idx)
        }
        for logical in sorted(local_logicals):
            weight = experts[logical].t().to(params[0].device, torch.bfloat16)
            for name, param, tensor in zip(
                names, params, mxfp8_e4m3_quantize(weight.contiguous())
            ):
                self.weight_loader(
                    param, tensor, name, shard_id=shard_id, expert_id=logical
                )
        yield from names


class ErgoHybridMoEExperts(ErgoMegaMoEExperts):
    """TRT-LLM for small replicated batches; MegaMoE for sequence shards.

    The routed MXFP4 experts are stored once, in TRT-LLM's layout, which
    MegaMoE reads as `weight_layout="trtllm"`.
    """

    def __init__(self, vllm_config: VllmConfig, **kwargs) -> None:
        self.trtllm_max_tokens = trtllm_max_tokens(vllm_config)
        super().__init__(vllm_config, **kwargs)
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.sparse_down_max_tokens = min(
            config.gathered_down_max_tokens, self.trtllm_max_tokens
        )
        if self.sparse_down_max_tokens and not sparse_down_supported():
            raise ValueError(
                "Ergo gathered_down_max_tokens on the TRT-LLM path needs an "
                "SM100 GPU and a FlashInfer built from source patched with "
                "tools/ergo/flashinfer_gemm2_hook.py."
            )
        self.sparse_down: ErgoSparseDown | None = None
        self._kernel_kwargs["weight_layout"] = "trtllm"
        # Local slot of each expert, -1 for other ranks' experts.
        expert_map = torch.full((self.num_experts,), -1, dtype=torch.int32)
        expert_map[self.experts_start_idx : self.experts_end_idx] = torch.arange(
            self.num_local_experts, dtype=torch.int32
        )
        self.register_buffer("_expert_map", expert_map, persistent=False)

    def _create_weights(self) -> None:
        super()._create_weights()
        # UE8M0 bytes `[E, N, K / 32]`, shuffled in place after loading.
        for name in ("w13", "w2"):
            e, n, packed_k = getattr(self, f"{name}_weight").shape
            scale = torch.zeros(e, n, packed_k // 16, dtype=torch.uint8)
            self.register_parameter(
                f"{name}_weight_scale", nn.Parameter(scale, requires_grad=False)
            )

    def _load_weight(
        self, dst: torch.Tensor, src: torch.Tensor, shard_id: str, is_scale: bool
    ) -> None:
        # TRT-LLM's routed scales; a fused MXFP8 shared expert's are native.
        if is_scale and dst.dtype == torch.uint8:
            dst.copy_(src.view(torch.uint8))
        else:
            super()._load_weight(dst, src, shard_id, is_scale)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        if self.sparse_down_max_tokens and not self.w2_weight.is_meta:
            # From the checkpoint layout, before TRT-LLM's shuffle below.
            assert self.post_expert_norm_eps is not None
            self.sparse_down = ErgoSparseDown(
                self.w2_weight.view(torch.uint8),
                self.w2_weight_scale,
                self.post_expert_norm_scale,
                self.post_expert_norm_eps,
                self._expert_map,
                self.sparse_down_max_tokens,
                self.top_k,
                self.prefix,
            )
        params = (
            self.w13_weight,
            self.w2_weight,
            self.w13_weight_scale,
            self.w2_weight_scale,
        )
        if self.w13_weight.is_meta:
            return
        converted = convert_weight_to_mxfp4_moe_kernel_format(
            Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
            TrtLlmMxfp4Mxfp8ExpertsModular,
            self,
            *params,
        )
        for param, tensor in zip(params, converted):
            assert isinstance(tensor, torch.Tensor)
            param.data.copy_(tensor.view(param.dtype))

    def forward_trtllm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """This rank's experts' share of the routed output of replicated
        tokens, unreduced."""
        num_tokens = hidden_states.shape[0]
        topk_ids = topk_ids.to(torch.int32)
        output = torch.empty_like(hidden_states)
        sparse_down = self.sparse_down
        if sparse_down is not None and sparse_down.applies(num_tokens):
            # The sparse GEMM2 writes the finalized output itself.
            with sparse_down.armed(output):
                self._trtllm_moe(hidden_states, topk_weights, topk_ids)
            return output
        raw = self._trtllm_moe(hidden_states, topk_weights, topk_ids)
        routed = convert_flashinfer_moe_output(
            raw, do_finalize=False, num_tokens=num_tokens, top_k=self.top_k
        )
        assert isinstance(routed, UnfinalizedMoEOutput)
        assert self.post_expert_norm_eps is not None
        fused_post_expert_finalize(
            routed.gemm2_permuted,
            self.post_expert_norm_scale,
            routed.expert_weights,
            self.post_expert_norm_eps,
            0.0,
            False,
            output,
            topk_ids=topk_ids,
            expert_map=self._expert_map,
            permuted_idx=routed.expanded_idx_to_permuted_idx,
            round_routes=True,
        )
        return output

    def _trtllm_moe(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor | list[torch.Tensor]:
        """TRT-LLM's routed MoE without its finalize."""
        from flashinfer import trtllm_fp4_block_scale_routed_moe

        x, x_scale = mxfp8_e4m3_quantize(hidden_states, False, 256)
        return trtllm_fp4_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=x,
            hidden_states_scale=x_scale.view(torch.float8_e4m3fn),
            gemm1_weights=self.w13_weight.view(torch.uint8),
            gemm1_weights_scale=self.w13_weight_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            gemm2_weights=self.w2_weight.view(torch.uint8),
            gemm2_weights_scale=self.w2_weight_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=None,
            output1_scale_gate_scalar=None,
            output2_scale_scalar=None,
            num_experts=self.num_experts,
            top_k=self.top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=self.intermediate_size,
            local_expert_offset=self.experts_start_idx,
            local_num_experts=self.num_local_experts,
            routed_scaling_factor=None,
            routing_method_type=RoutingMethodType.Renormalize,
            do_finalize=False,
            enable_pdl=True,
            activation_type=activation_to_flashinfer_int(MoEActivation.RELU2_NO_MUL),
            tune_max_num_tokens=self.trtllm_max_tokens,
        )


class ErgoMegaMoE(nn.Module):
    """`ErgoMoE` as one MegaMoE launch, which applies every norm and sums the
    shared expert in. The shared expert is replicated on every rank (about
    12.7 GB more per GPU than TP4 on the released model). Under TP the layer
    routes this rank's token shard of the batch."""

    # Checkpoint tensors (after the model's mapper) the experts own.
    _SHARED_TENSORS = {
        "shared_expert.up_proj.weight": "shared_experts.w1.weight",
        "shared_expert.down_proj.weight": "shared_experts.w2.weight",
    }
    _NORM_SCALES = {
        "experts.routed_experts.expert_output_norm_scale": "post_expert_norm_scale",
        "shared_expert_output_norm.scale": "shared_post_expert_norm_scale",
    }

    def __init__(self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str):
        super().__init__()
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        parallel_config = vllm_config.parallel_config
        if parallel_config.enable_elastic_ep:
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        num_experts = config.num_experts
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts
            if parallel_config.enable_eplb
            else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        ep_group = get_ep_group()
        if self.n_physical_experts % ep_group.world_size:
            raise ValueError(
                f"{self.n_physical_experts} experts do not divide evenly over "
                f"{ep_group.world_size} EP ranks."
            )
        self.n_local_physical_experts = self.n_physical_experts // ep_group.world_size
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0

        self.gate = GateLinear(
            config.hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        experts_prefix = f"{prefix}.experts"
        weight_format = _weight_format(vllm_config, config, experts_prefix)
        self.use_hybrid_moe = trtllm_max_tokens(vllm_config) > 0
        experts_cls = (
            ErgoHybridMoEExperts if self.use_hybrid_moe else ErgoMegaMoEExperts
        )
        self.experts = experts_cls(
            vllm_config,
            shared_intermediate_size=config.shared_intermediate_size,
            shared_spec=_shared_expert_spec(vllm_config, f"{prefix}.shared_expert"),
            prequantized=weight_format == MEGA_MOE_MXFP4
            or isinstance(vllm_config.quant_config, ModelOptMxFp8Config),
            num_experts=self.n_physical_experts,
            num_local_experts=self.n_local_physical_experts,
            experts_start_idx=ep_group.rank_in_group * self.n_local_physical_experts,
            num_logical_experts=num_experts,
            top_k=self.top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation("relu2"),
            weight_format=weight_format,
            # Each TP rank routes only its shard of the batch.
            max_num_tokens=cdiv(
                vllm_config.scheduler_config.max_num_batched_tokens,
                get_tensor_model_parallel_world_size(),
            ),
            post_expert_norm_eps=config.rms_norm_eps,
            prefix=experts_prefix,
        )
        if self.use_hybrid_moe:
            # TRT-LLM steps run the shared expert tensor-parallel, as `ErgoMoE`,
            # reduced together with the routed output, overlapping it on
            # the aux stream.
            self.shared_expert = ErgoSharedExpert(
                config,
                vllm_config.quant_config,
                prefix=f"{prefix}.shared_expert",
                reduce_results=False,
            )
            self._aux_stream = (
                None if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM else aux_stream()
            )
            self._events = (torch.cuda.Event(), torch.cuda.Event())

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if name in self._SHARED_TENSORS:
                if self.use_hybrid_moe:
                    param = params[name]
                    param.weight_loader(param, weight)
                    loaded.add(name)
                name, weight = self._SHARED_TENSORS[name], weight.to(torch.bfloat16)
            if name in self._NORM_SCALES:
                name = f"experts.{self._NORM_SCALES[name]}"
            elif name.startswith(("up_proj", "down_proj", "shared_experts.")):
                loaded.update(
                    f"experts.{n}" for n in self.experts.load_weights([(name, weight)])
                )
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def forward(
        self, x: torch.Tensor, sequence_parallel: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """MegaMoE: the routed plus normed shared output. TRT-LLM (hybrid,
        small replicated batches): the routed output and the shared expert's
        before its norm."""
        experts = self.experts
        if not sequence_parallel and isinstance(experts, ErgoHybridMoEExperts):
            overlap = x.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
            routed, shared = maybe_execute_in_parallel(
                lambda: experts.forward_trtllm(x, *self._route(x)),
                lambda: self.shared_expert(x),
                *self._events,
                self._aux_stream if overlap else None,
            )
            # One 2-D all-reduce sums both partial outputs.
            routed, shared = tensor_model_parallel_all_reduce(
                torch.cat((routed, shared))
            ).chunk(2)
            return routed, shared
        return experts(x, *self._route(x)), None

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits, _ = self.gate(x)
        return fused_topk_bias(
            hidden_states=x,
            gating_output=router_logits,
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            topk=self.top_k,
            renormalize=True,
            routed_scaling_factor=self.routed_scaling_factor,
        )
