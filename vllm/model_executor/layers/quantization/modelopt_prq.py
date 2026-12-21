# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ1/PRQ2/PRQ3 pseudo-random seed weights with BF16 or NVFP4 activations.

Each output row stores uint8 seed bytes (K/8 for PRQ1, K/4 for PRQ2, 3K/8 for
PRQ3), signed E4M3 scales per group of input weights, and an optional FP32
`weight_scale_2` multiplier. FlashInfer B12X decodes them on SM12x.
"""

from typing import Any

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.b12x import B12xExperts
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import (
    FusedMoeWeightScaleSupported,
)
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.model_executor.parameter import (
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.utils.b12x import (
    B12xWarmupUnit,
    get_b12x_blockscaled,
    get_b12x_fused_moe,
    plan_b12x_blockscaled,
)

# quant_algo -> seed bytes per weight.
_SEED_BYTES = {"PRQ1": (1, 8), "PRQ2": (1, 4), "PRQ3": (3, 8)}
PRQ_QUANT_ALGOS = tuple(_SEED_BYTES)
PRQ_PREFILL_ACTIVATIONS = {kNvfp4Dynamic}
_GROUP_SIZES = (16, 32, 64, 128, 256)


def check_prq_recipe(recipe: dict[str, Any], prefix: str) -> None:
    """Reject `quantized_layers` PRQ entries that the B12X kernels cannot run."""
    group = recipe.get("group_size")
    if (
        group not in _GROUP_SIZES
        or recipe.get("moe_w2_group_size", group) != group
        or str(recipe.get("scale_kind", "direct")).lower() != "direct"
        or str(recipe.get("seed_decode_codebook", "dual32")).lower() != "dual32"
    ):
        raise ValueError(
            f"unsupported PRQ recipe for {prefix}: {recipe}; expected group_size "
            f"in {_GROUP_SIZES} for both projections, direct scales and the "
            "dual32 codebook"
        )


def _input_scale(scales: torch.Tensor) -> torch.Tensor:
    # B12X shares one calibrated scale across the entire projection.
    scale = scales.flatten()[:1]
    if not ((scales == scale) & torch.isfinite(scales) & (scales > 0)).all():
        raise ValueError(
            "PRQ NVFP4 requires one positive finite input_scale per projection"
        )
    return scale


def _seed_bytes(quant_algo: str, k: int) -> int:
    num, den = _SEED_BYTES[quant_algo]
    return k * num // den


def _require_b12x_prq(quant_algo: str) -> None:
    moe, dense = get_b12x_fused_moe(), get_b12x_blockscaled()
    if moe is None or dense is None or not hasattr(moe, "PRQ2Weights"):
        raise ValueError(f"{quant_algo} requires a FlashInfer with B12X PRQ support")
    if not dense.is_supported():
        raise ValueError(f"{quant_algo} requires B12X on SM12x")


@register_weight_loader_v2_supported_method
class ModelOptPrqLinearMethod(LinearMethodBase):
    """Load PRQ seeds and scales and run the prepared B12X dense API."""

    def __init__(self, quant_algo: str, group_size: int, hybrid: bool = False):
        _require_b12x_prq(quant_algo)
        self.quant_algo, self.group_size = quant_algo, group_size
        self.hybrid = hybrid

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        n, k = sum(output_partition_sizes), input_size_per_partition
        if params_dtype != torch.bfloat16 or k % self.group_size:
            raise ValueError(
                f"{self.quant_algo} dense weights require BF16 and an input width "
                f"per rank ({k}) divisible by group_size {self.group_size}"
            )
        weight_loader = extra_weight_attrs["weight_loader"]
        for name, cols, dtype in (
            ("weight", _seed_bytes(self.quant_algo, k), torch.uint8),
            ("weight_scale", k // self.group_size, torch.float8_e4m3fn),
        ):
            layer.register_parameter(
                name,
                ModelWeightParameter(
                    data=torch.empty(n, cols, dtype=dtype),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=weight_loader,
                ),
            )
        for name, default in (("weight_scale_2", 1.0), ("input_scale", float("nan"))):
            layer.register_parameter(
                name,
                PerTensorScaleParameter(
                    data=torch.full(
                        (len(output_partition_sizes),), default, dtype=torch.float32
                    ),
                    weight_loader=weight_loader,
                ),
            )

    def process_weights_after_loading(self, layer):
        api = get_b12x_blockscaled()
        assert api is not None
        scale_2 = layer.weight_scale_2.data
        if not torch.all(scale_2 == scale_2[0]):
            raise ValueError(
                f"{self.quant_algo} fused projections need one weight_scale_2, "
                f"got {scale_2.tolist()}"
            )
        packed = api.pack_weight(
            layer.weight.data,
            layer.weight_scale.data,
            recipe=self.quant_algo.lower(),
            weight_scale_2=scale_2[:1],
        )
        _, layer.b12x_prq_plan = plan_b12x_blockscaled(
            api,
            get_current_vllm_config(),
            dict(
                recipe=packed.codec,
                in_features=packed.in_features,
                padded_in_features=packed.in_features,
                out_features=packed.out_features,
                activation_mode="quantized" if self.hybrid else "a16",
                activation_scale_available=self.hybrid,
                global_scale_kind=packed.global_scale_kind,
            ),
            **({"prepare_both_modes": True} if self.hybrid else {}),
        )
        layer.b12x_prq_input_scale = (
            _input_scale(layer.input_scale).reciprocal() if self.hybrid else None
        )
        layer.b12x_prq_weight = packed
        # The packed weight holds retiled copies; free the loaded tensors.
        for name in ("weight", "weight_scale", "weight_scale_2"):
            replace_parameter(layer, name, getattr(layer, name).new_empty(0))
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self, layer, token_counts: tuple[int, ...], output_dtype: torch.dtype
    ) -> B12xWarmupUnit:
        plan, packed = layer.b12x_prq_plan, layer.b12x_prq_weight

        def compile() -> None:
            for tokens in sorted(set(token_counts) | set(plan.token_counts)):
                x = torch.zeros(
                    (tokens, packed.in_features),
                    dtype=output_dtype,
                    device=packed.values.device,
                )
                self.apply(layer, x)
                if self.hybrid:
                    api = get_b12x_blockscaled()
                    assert api is not None
                    api.mm(
                        x,
                        packed,
                        plan=plan,
                        activation_global_scale=layer.b12x_prq_input_scale,
                        required_mode="quantized",
                    )

        # Every layer owns a plan that must be prepared before capture.
        return B12xWarmupUnit(
            name=f"{self.quant_algo} linear",
            key=(type(self), plan.handle),
            compile=compile,
        )

    def apply(self, layer, x, bias=None):
        api = get_b12x_blockscaled()
        assert api is not None
        packed = layer.b12x_prq_weight
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        if self.hybrid:
            from vllm.model_executor.kernels.linear.nvfp4.b12x import b12x_disagg_mm

            output = b12x_disagg_mm(
                x_2d, packed, layer.b12x_prq_plan, layer.b12x_prq_input_scale, bias
            )
        else:
            output = api.mm(x_2d, packed, plan=layer.b12x_prq_plan, bias=bias)
        return output.view(*x.shape[:-1], packed.out_features)


class ModelOptPrqMoEMethod(FusedMoEMethodBase):
    """PRQ routed experts on the B12X modular kernel."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_algo: str,
        group_size: int,
        hybrid: bool = False,
    ):
        super().__init__(moe_config)
        _require_b12x_prq(quant_algo)
        self.quant_algo, self.group_size = quant_algo, group_size
        self.hybrid = hybrid
        if moe_config.moe_backend not in ("auto", "b12x"):
            raise ValueError(f"{quant_algo} routed experts require the b12x backend")
        if not B12xExperts._supports_parallel_config(moe_config.moe_parallel_config):
            raise ValueError(
                f"{quant_algo} routed experts support tensor parallelism without EP"
            )
        if (
            moe_config.in_dtype != torch.bfloat16
            or moe_config.activation != MoEActivation.RELU2_NO_MUL
            or moe_config.has_bias
        ):
            raise ValueError(
                f"{quant_algo} routed experts require BF16, bias-free ReLU2 experts"
            )

    def maybe_roundup_sizes(
        self,
        hidden_size,
        intermediate_size_per_partition,
        act_dtype,
        moe_parallel_config,
    ):
        alignment = max(128, self.group_size)
        if hidden_size % alignment or intermediate_size_per_partition % alignment:
            raise ValueError(
                f"{self.quant_algo} hidden size {hidden_size} and per-rank "
                f"intermediate size {intermediate_size_per_partition} must align "
                f"to {alignment}"
            )
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        self.maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, params_dtype, None
        )
        h, i, g = hidden_size, intermediate_size_per_partition, self.group_size
        algo, e4m3 = self.quant_algo, torch.float8_e4m3fn
        block = {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value}
        tensor = {"quant_method": FusedMoeWeightScaleSupported.TENSOR.value}
        # A checkpoint without weight_scale_2 keeps the multipliers at 1.
        for name, shape, dtype, attrs in (
            ("w13_weight", (i, _seed_bytes(algo, h)), torch.uint8, {}),
            ("w2_weight", (h, _seed_bytes(algo, i)), torch.uint8, {}),
            ("w13_weight_scale", (i, h // g), e4m3, block),
            ("w2_weight_scale", (h, i // g), e4m3, block),
            ("w13_weight_scale_2", (1,), torch.float32, tensor),
            ("w2_weight_scale_2", (), torch.float32, tensor),
            ("w13_input_scale", (), torch.float32, tensor),
            ("w2_input_scale", (), torch.float32, tensor),
        ):
            param = torch.nn.Parameter(
                torch.ones(num_experts, *shape, dtype=dtype), requires_grad=False
            )
            if name.endswith("input_scale"):
                param.data.fill_(float("nan"))
            layer.register_parameter(name, param)
            set_weight_attrs(param, extra_weight_attrs | attrs)

    def get_fused_moe_quant_config(self, layer):
        return FusedMoEQuantConfig(
            _a1=FusedMoEQuantDesc(
                scale=_input_scale(layer.w13_input_scale) if self.hybrid else None
            ),
            _a2=FusedMoEQuantDesc(
                scale=_input_scale(layer.w2_input_scale) if self.hybrid else None
            ),
            _w1=FusedMoEQuantDesc(
                dtype=self.quant_algo.lower(),
                scale=layer.w13_weight_scale,
                alpha_or_gscale=layer.w13_weight_scale_2,
            ),
            _w2=FusedMoEQuantDesc(
                dtype=self.quant_algo.lower(),
                scale=layer.w2_weight_scale,
                alpha_or_gscale=layer.w2_weight_scale_2,
            ),
        )

    def process_weights_after_loading(self, layer):
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare_finalize = maybe_make_prepare_finalize(
            moe=self.moe,
            quant_config=self.moe_quant_config,
            routing_tables=layer._expert_routing_tables(),
            allow_new_interface=True,
        )
        assert prepare_finalize is not None
        experts = B12xExperts(self.moe, self.moe_quant_config)
        self.moe_kernel = mk.FusedMoEKernel(prepare_finalize, experts)
        experts.process_weights_after_loading(layer)

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
