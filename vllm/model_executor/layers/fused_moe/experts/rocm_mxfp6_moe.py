# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP6 routed experts on AMD CDNA4 (gfx950) through aiter's FlyDSL grouped MoE.

Every Quark OCP MX MoE scheme that involves 6-bit floats runs here: weights in
MXFP4 (E2M1), MXFP6 E2M3 or MXFP6 E3M2, activations in MXFP6 E2M3, MXFP6 E3M2
or MXFP8 E4M3 (at least one of the two is MXFP6). The weight and the activation
format are independent, and both come from the checkpoint's quantization config.
The activation is quantized inside the kernels (scale = 2^ceil(log2(amax /
fmt_max)), round to nearest even), and the products run on the matrix
instruction of the wider of the two formats, not on bf16.

The expert weights are preshuffled once at load by aiter
(`prepare_mxfp6_moe_packed_weights`); the loaded parameters are then replaced by
shape-only stubs so the weights are not held twice.
"""

import functools

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp6E2M3Dynamic,
    kMxfp6E2M3Static,
    kMxfp6E3M2Dynamic,
    kMxfp6E3M2Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

# Quark / OCP MX dtype name -> aiter format name.
_WEIGHT_FMT = {"mxfp4": "e2m1", "mxfp6_e2m3": "e2m3", "mxfp6_e3m2": "e3m2"}
_ACTIVATION_FMT = {"mxfp6_e2m3": "e2m3", "mxfp6_e3m2": "e3m2", "mxfp8_e4m3": "e4m3"}

_WEIGHT_KEYS = (kMxfp4Static, kMxfp6E2M3Static, kMxfp6E3M2Static)
_ACTIVATION_KEYS = (kMxfp6E2M3Dynamic, kMxfp6E3M2Dynamic, kMxfp8Dynamic)


@functools.cache
def flydsl_mxfp6_moe_unavailable_reason() -> str | None:
    """Why the FlyDSL MXFP6 MoE cannot run here, or None if it can."""
    if not (current_platform.is_rocm() and current_platform.supports_mx()):
        return "it needs an AMD gfx950 GPU"
    try:
        from aiter.ops.flydsl import (  # noqa: F401
            flydsl_mxfp6_moe,
            prepare_mxfp6_moe_packed_weights,
        )
    except Exception as e:  # ImportError or a failing FlyDSL import
        return (
            "the installed aiter has no flydsl_mxfp6_moe / "
            f"prepare_mxfp6_moe_packed_weights (ROCm/aiter PR 8942): {e}"
        )
    return None


logger = init_logger(__name__)


class RocmMxfp6Experts(TritonExperts):
    """MXFP6 / MXFP4-weight routed experts on aiter's FlyDSL MXFP6 grouped MoE."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config, quant_config)
        self.w_fmt = _WEIGHT_FMT[quant_config._w1.dtype]
        self.a_fmt = _ACTIVATION_FMT[quant_config._a1.dtype]
        cfg = ApplyMoEActivationConfig.from_configs(moe_config, quant_config)
        self.swiglu = (float(cfg.alpha), float(cfg.clamp_limit or 0.0))
        self._fly = None
        # The kernels own the weights after `process_weights_after_loading`.
        self.w1_scale_val = quant_config.w1_scale
        self.w2_scale_val = quant_config.w2_scale
        quant_config._w1.scale = quant_config._w2.scale = None

    @staticmethod
    def _supports_current_device() -> bool:
        return flydsl_mxfp6_moe_unavailable_reason() is None

    @staticmethod
    def _supports_expert_bias() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key in _WEIGHT_KEYS and activation_key in _ACTIVATION_KEYS

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (MoEActivation.SILU, MoEActivation.SWIGLUOAI_UNINTERLEAVE)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.use_ep

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return False

    @property
    def expects_unquantized_inputs(self) -> bool:
        # The kernels quantize the activations themselves.
        return True

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        # The checkpoint layout is kept; `process_weights_after_loading` preshuffles.
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # The kernels allocate their own intermediates.
        return ((0,), (0,), (M, K))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from aiter.ops.flydsl import prepare_mxfp6_moe_packed_weights

        self._fly = prepare_mxfp6_moe_packed_weights(
            layer.w13_weight.data,
            layer.w13_weight_scale.data,
            layer.w2_weight.data,
            layer.w2_weight_scale.data,
            a_fmt=self.a_fmt,
            w_fmt=self.w_fmt,
        )
        # The prepared layer owns the weights now: keep shape-only views (the
        # modular kernel reads the logical sizes from them) on 1-element storage.
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            p = getattr(layer, name)
            stub = torch.empty(1, dtype=p.dtype, device=p.device).as_strided(
                p.shape, (0,) * p.dim()
            )
            replace_parameter(layer, name, stub)
        self.w1_scale_val, self.w2_scale_val = (
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )
        torch.accelerator.empty_cache()

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        from aiter.ops.flydsl import flydsl_mxfp6_moe

        if (
            hidden_states.dtype != torch.bfloat16
            or expert_map is not None
            or apply_router_weight_on_input
        ):
            raise NotImplementedError(
                "The FlyDSL MXFP6 MoE needs bf16 activations, no expert map and "
                "router weights applied on the output"
            )
        logger.info_once(
            "RocmMxfp6Experts: first call of aiter flydsl_mxfp6_moe (weights %s, "
            "activations %s)",
            self.w_fmt,
            self.a_fmt,
        )
        alpha, limit = self.swiglu
        if activation == MoEActivation.SILU:
            if limit > 0.0:
                raise NotImplementedError("silu with a clamp limit")
            alpha = 0.0
        else:
            assert limit > 0.0, "swigluoai needs a clamp limit"
        output.copy_(
            flydsl_mxfp6_moe(
                hidden_states.contiguous(),
                self._fly,
                topk_weights,
                topk_ids,
                swiglu_alpha=alpha,
                swiglu_limit=limit,
            )
        )
