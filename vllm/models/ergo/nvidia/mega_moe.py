# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo ReLU² experts and per-route RMSNorm on DeepGEMM MegaMoE."""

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
    MEGA_MOE_MXFP4_SM90,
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
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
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
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    clamp_fp4_exponent_span_for_sm90_mega_moe,
    relayout_fp4_weights_for_sm90_mega_moe,
    transform_fp4_sf_for_sm90_mega_moe,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import aux_stream

from ..configs import ErgoConfig
from .moe import ErgoSharedExpert, non_expert_linear_quant_config
from .norm import ErgoNormScale
from .ops.allreduce_norm import Mxfp8Input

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
        and current_platform.is_device_capability_family(100)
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
    """Select the routed format with fused (SM100) or separate (SM90) shared MLP.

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
    if (
        not current_platform.is_device_capability(90)
        and config.shared_intermediate_size % config.moe_intermediate_size
    ):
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


class _Sm90Fp4Method(QuantizeMethodBase):
    supports_pre_processed_weights = True

    def create_weights(self, layer: nn.Module, *args, **kwargs) -> None:
        raise NotImplementedError("MegaMoE experts allocate weights at construction")

    def apply(self, layer: nn.Module, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError("MegaMoE experts run through their forward")

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        assert isinstance(layer, ErgoMegaMoEExperts)
        layer._finalize_sm90_fp4_weights()

    def abort_layerwise_reload(self, layer: nn.Module) -> None:
        assert isinstance(layer, ErgoMegaMoEExperts)
        layer._sm90_loaded_slots.clear()


class ErgoMegaMoEExperts(DeepGemmMegaMoEExperts):
    """Ergo's SM100 experts also own the fused BF16 or online MXFP8 shared MLP.

    Pre-quantized experts are stored `[E, out, in]` with `<name>_scale`
    scales. BF16 experts are stored `[E, in, out]` and quantized to MXFP8 as
    they load, once per local logical expert.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        shared_intermediate_size: int,
        shared_spec: MegaMoEWeightSpec | None,
        prequantized: bool,
        **kwargs,
    ):
        self._shared_intermediate_size = shared_intermediate_size
        self._shared_spec = shared_spec
        self._prequantized = prequantized
        super().__init__(vllm_config, **kwargs)
        if self.weight_format == MEGA_MOE_MXFP4_SM90:
            self.quant_method = _Sm90Fp4Method()
            self._sm90_loaded_slots: dict[str, set[int]] = {}
            self._sm90_direct: set[str] | None = None
            self._sm90_finalized = False

    @property
    def _uses_raw_mxfp4_scales(self) -> bool:
        return self.weight_format == MEGA_MOE_MXFP4_SM90

    def _create_weights(self) -> None:
        super()._create_weights()
        if self._uses_raw_mxfp4_scales:
            # UE8M0 bytes `[E, N, K / 32]`, transformed in place after loading.
            for name in ("w13", "w2"):
                e, n, packed_k = getattr(self, f"{name}_weight").shape
                scale = torch.zeros(e, n, packed_k // 16, dtype=torch.uint8)
                self.register_parameter(
                    f"{name}_weight_scale", nn.Parameter(scale, requires_grad=False)
                )

    def _fusable_shared_experts(
        self, shared_experts: nn.Module | None
    ) -> tuple[int, MegaMoEWeightSpec | None]:
        if self.weight_format.sm90:
            return 0, None
        return (
            self._shared_intermediate_size // self.intermediate_size,
            self._shared_spec,
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Load stacked routed experts and any fused shared weights."""
        for name, weight in weights:
            leaf = name.removesuffix("_scale")
            if (
                name.startswith("shared_experts.")
                and self._shared_spec is not None
                and self._shared_spec.scale_group_k
            ):
                weight = weight.to(self.shared_l1_weight.device, torch.bfloat16)
                values, scales = mxfp8_e4m3_quantize(weight.contiguous())
                yield from super().load_weights(
                    [(name, values), (f"{name}_scale", scales)]
                )
            elif leaf not in ("up_proj", "down_proj"):
                yield from super().load_weights([(name, weight)])
            elif self._prequantized:
                if (
                    self.weight_format.sm90
                    and weight.shape[0] != self.num_logical_experts
                ):
                    raise ValueError(
                        f"{self.prefix}: {name} has {weight.shape[0]} experts, "
                        f"expected {self.num_logical_experts}"
                    )
                suffix = "weight_scale" if leaf != name else "weight"
                yield from super().load_weights([(f"{leaf}.{suffix}", weight)])
            else:
                yield from self._load_bf16_experts(leaf, weight)

    def _sm90_fp4_shard(
        self, src: torch.Tensor, device: torch.device, is_scale: bool
    ) -> torch.Tensor:
        return src

    def _load_weight(
        self, dst: torch.Tensor, src: torch.Tensor, shard_id: str, is_scale: bool
    ) -> None:
        if is_scale and dst.dtype == torch.uint8:
            if self.weight_format.sm90:
                src = self._expand_scale(src, *dst.shape)
            dst.copy_(src.view(torch.uint8))
        else:
            super()._load_weight(dst, src, shard_id, is_scale)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        ok = super().weight_loader(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success=True
        )
        if (
            ok
            and self.weight_format.sm90
            and not (param.is_meta or loaded_weight.is_meta)
        ):
            name = weight_name.rsplit(".", 1)[-1]
            self._sm90_loaded_slots.setdefault(name, set()).update(
                self._map_global_expert_id(expert_id)
            )
        return ok if return_success else None

    def post_expert_norm_scale_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        super().post_expert_norm_scale_loader(param, loaded_weight)
        if self.weight_format.sm90 and not (param.is_meta or loaded_weight.is_meta):
            self._sm90_loaded_slots["post_expert_norm_scale"] = set(
                range(self.num_local_experts)
            )

    def prepare_direct_reload(self, loaded: set[str], first: bool) -> None:
        if missing := self._sm90_loaded_slots.keys() - loaded:
            raise ValueError(f"{self.prefix}: unreported writes to {sorted(missing)}")
        self._sm90_loaded_slots.clear()
        if first and (missing := self._parameters.keys() - loaded):
            raise ValueError(f"{self.prefix}: missing {sorted(missing)}")
        self._sm90_direct = loaded

    @staticmethod
    def _sm90_kernel_scale(param: nn.Parameter) -> torch.Tensor:
        e, rows, k_scales = param.shape
        return param.view(torch.int32).view(e, k_scales // 4, rows).transpose(1, 2)

    def _kernel_weights(
        self, name: str
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.weight_format == MEGA_MOE_MXFP4_SM90 and name in ("w13", "w2"):
            return (
                getattr(self, f"{name}_weight"),
                self._sm90_kernel_scale(getattr(self, f"{name}_weight_scale")),
            )
        return super()._kernel_weights(name)

    @torch.no_grad()
    def _finalize_sm90_fp4_weights(self) -> None:
        if self.w13_weight.is_meta:
            return
        slots, self._sm90_loaded_slots = self._sm90_loaded_slots, {}
        loaded, self._sm90_direct = self._sm90_direct, None
        if is_weights_pre_processed():
            self._sm90_finalized = True
            return
        if loaded is None:
            if not slots and self._sm90_finalized:
                return
            # Dummy initialization fills the parameters without calling loaders.
            loaded = set(self._parameters)
            if slots:
                missing = [
                    n for n in loaded if len(slots.get(n, ())) != self.num_local_experts
                ]
                if missing:
                    raise ValueError(f"{self.prefix}: missing {missing}")
        for name in ("w13_weight", "w2_weight"):
            if (name in loaded) != (f"{name}_scale" in loaded):
                raise ValueError(f"{self.prefix}: reload {name} and its scale together")

        # Clamping a row's exponent span can change both its FP4 codes and scales.
        for name, shard in (("w13_weight", "w1"), ("w2_weight", "w2")):
            if name not in loaded:
                continue
            weight = getattr(self, name)
            scale = getattr(self, f"{name}_scale")
            kernel_scale = self._sm90_kernel_scale(scale)
            for i, codes in enumerate(weight):
                w, sf = clamp_fp4_exponent_span_for_sm90_mega_moe(
                    codes, scale[i].view(torch.int32)
                )
                sf = transform_fp4_sf_for_sm90_mega_moe(sf, w)
                self._load_weight(kernel_scale[i], sf, shard, is_scale=True)
                codes.copy_(relayout_fp4_weights_for_sm90_mega_moe(w))
        self._sm90_finalized = True

    def process_weights_after_loading(self) -> None:
        if self.weight_format == MEGA_MOE_MXFP4_SM90:
            self._finalize_sm90_fp4_weights()
        super().process_weights_after_loading()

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

    _uses_raw_mxfp4_scales = True

    def __init__(self, vllm_config: VllmConfig, **kwargs) -> None:
        self.trtllm_max_tokens = trtllm_max_tokens(vllm_config)
        super().__init__(vllm_config, **kwargs)
        self._kernel_kwargs["weight_layout"] = "trtllm"
        # Local slot of each expert, -1 for other ranks' experts.
        expert_map = torch.full((self.num_experts,), -1, dtype=torch.int32)
        expert_map[self.experts_start_idx : self.experts_end_idx] = torch.arange(
            self.num_local_experts, dtype=torch.int32
        )
        self.register_buffer("_expert_map", expert_map, persistent=False)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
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
        hidden_states_mxfp8: Mxfp8Input | None = None,
    ) -> torch.Tensor:
        """This rank's experts' share of the routed output of replicated
        tokens, unreduced."""
        from flashinfer import trtllm_fp4_block_scale_routed_moe

        num_tokens = hidden_states.shape[0]
        topk_ids = topk_ids.to(torch.int32)
        if hidden_states_mxfp8 is None:
            x, x_scale = mxfp8_e4m3_quantize(hidden_states, False, 256)
        else:
            x, x_scale, _ = hidden_states_mxfp8
        raw = trtllm_fp4_block_scale_routed_moe(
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
        routed = convert_flashinfer_moe_output(
            raw, do_finalize=False, num_tokens=num_tokens, top_k=self.top_k
        )
        assert isinstance(routed, UnfinalizedMoEOutput)
        assert self.post_expert_norm_eps is not None
        output = torch.empty_like(hidden_states)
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


class ErgoMegaMoE(nn.Module):
    """Ergo's shared expert stays TP-sharded on SM90 and runs fused on SM100."""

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
        placement = parallel_config.expert_placement_strategy
        if placement != "linear":
            raise NotImplementedError(
                "Ergo MegaMoE places experts linearly; got "
                f"--expert-placement-strategy {placement}."
            )
        self.tp_size = get_tensor_model_parallel_world_size()
        self.use_sequence_parallel = self.tp_size > 1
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
        shared_spec = (
            None
            if current_platform.is_device_capability(90)
            else _shared_expert_spec(vllm_config, f"{prefix}.shared_expert")
        )
        max_batched = vllm_config.scheduler_config.max_num_batched_tokens
        max_num_tokens = cdiv(max_batched, self.tp_size)
        if not self.use_hybrid_moe:
            # Nonhybrid steps with T < TP stay replicated and pass T rows per rank.
            max_num_tokens = max(max_num_tokens, min(max_batched, self.tp_size - 1))
        self.experts = experts_cls(
            vllm_config,
            shared_intermediate_size=config.shared_intermediate_size,
            shared_spec=shared_spec,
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
            max_num_tokens=max_num_tokens,
            post_expert_norm_eps=config.rms_norm_eps,
            prefix=experts_prefix,
        )
        self.shared_expert: ErgoSharedExpert | None = None
        self.shared_expert_output_norm: ErgoNormScale | None = None
        if self.use_hybrid_moe or not self.experts.has_fused_shared_experts:
            self.shared_expert = ErgoSharedExpert(
                config,
                non_expert_linear_quant_config(vllm_config.quant_config),
                prefix=f"{prefix}.shared_expert",
                reduce_results=False,
            )
        if not self.experts.has_fused_shared_experts:
            self.shared_expert_output_norm = ErgoNormScale(config.hidden_size)
        if self.use_hybrid_moe:
            assert self.shared_expert is not None
            kernel = getattr(self.shared_expert.up_proj.quant_method, "kernel", None)
            # Whether the shared expert takes an MXFP8 input with FlashInfer's
            # swizzled scales.
            self.mxfp8_shared_expert = (
                kernel is not None and kernel.input_quant_key() == kMxfp8Dynamic
            )
            self._aux_stream = (
                None if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM else aux_stream()
            )
            self._events = (torch.cuda.Event(), torch.cuda.Event())

    @property
    def shared_norm_scale(self) -> torch.Tensor:
        if self.experts.has_fused_shared_experts:
            return self.experts.shared_post_expert_norm_scale
        assert self.shared_expert_output_norm is not None
        return self.shared_expert_output_norm.scale

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        fused_shared = self.experts.has_fused_shared_experts
        for name, weight in weights:
            if name in self._SHARED_TENSORS:
                if self.shared_expert is not None:
                    param = params[name]
                    param.weight_loader(param, weight)
                    loaded.add(name)
                if not fused_shared:
                    continue
                name, weight = self._SHARED_TENSORS[name], weight.to(torch.bfloat16)
            if name in self._NORM_SCALES and (
                fused_shared or name != "shared_expert_output_norm.scale"
            ):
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
        self,
        x: torch.Tensor,
        sequence_parallel: bool = True,
        x_mxfp8: Mxfp8Input | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the shared output separately before its norm when unfused.
        Only TRT-LLM leaves both outputs TP-partial for the block boundary."""
        experts = self.experts
        if not sequence_parallel and isinstance(experts, ErgoHybridMoEExperts):
            assert self.shared_expert is not None
            shared_expert = self.shared_expert
            overlap = x.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
            shared_x: torch.Tensor | QuantizedActivation = x
            if x_mxfp8 is not None and x_mxfp8.scale_swizzled is not None:
                shared_x = QuantizedActivation(
                    x_mxfp8.data,
                    x_mxfp8.scale_swizzled,
                    x.dtype,
                    x.shape,
                    kMxfp8Dynamic,
                )
            return maybe_execute_in_parallel(
                lambda: experts.forward_trtllm(x, *self._route(x), x_mxfp8),
                lambda: shared_expert(shared_x),
                *self._events,
                self._aux_stream if overlap else None,
            )
        routed = experts(x, *self._route(x))
        if experts.has_fused_shared_experts:
            return routed, None
        assert self.shared_expert is not None
        if sequence_parallel and self.use_sequence_parallel:
            shared = sp_reduce_scatter(self.shared_expert(sp_all_gather(x)))
        else:
            shared = tensor_model_parallel_all_reduce(self.shared_expert(x))
        return routed, shared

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


ErgoMegaMoEExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
