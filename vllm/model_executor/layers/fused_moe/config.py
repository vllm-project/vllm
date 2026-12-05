# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import TYPE_CHECKING, Union

import torch

import vllm.envs as envs
from vllm.config import ParallelConfig, SchedulerConfig
from vllm.config.kernel import MoEBackend
from vllm.distributed import get_dp_group, get_pcp_group, get_tensor_model_parallel_rank
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_DTYPES,
    OCP_MX_Scheme,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import get_triton_kernels_version
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )

logger = init_logger(__name__)

_triton_kernels_version = get_triton_kernels_version()

if _triton_kernels_version is not None:
    try:
        if _triton_kernels_version == "3.8":
            from triton_kernels.matmul import PrecisionConfig
        else:
            from triton_kernels.matmul_ogs import PrecisionConfig
    except (ImportError, AttributeError) as e:
        logger.error(
            "Failed to import Triton kernels. Please make sure your triton "
            "version is compatible. Error: %s",
            e,
        )


def _get_config_dtype_str(
    dtype: torch.dtype,
    use_fp8_w8a8: bool = False,
    use_fp8_w8a16: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
) -> str | None:
    """Return a string used to construct the filename that contains the
    tuning info for a particular quantization scheme.  See
    try_get_optimal_moe_config in fused_moe.py.
    """
    if use_fp8_w8a8:
        return "fp8_w8a8"
    elif use_fp8_w8a16:
        return "fp8_w8a16"
    elif use_int8_w8a16:
        return "int8_w8a16"
    elif use_int4_w4a16:
        return "int4_w4a16"
    elif ocp_mx_scheme is not None:
        # The output of this function is passed to `try_get_optimal_moe_config`,
        # and as we only simulate OCP MX execution in fused_moe for now,
        # we will NOT look for `*,dtype=w_mxfp4_a_mxfp4.json` for now.
        return None
    elif dtype == torch.float:
        # avoiding cases where kernel fails when float32 MoE
        # use fp16/bfloat16 configs
        return "float32"
    return None


def _weight_group_shape(key: QuantKey | None) -> GroupShape | None:
    """Group shape a weight `QuantKey` describes, in the descriptor convention.

    Quant keys name the scale of a weight in its own layout, where one scale per
    output channel is `PER_CHANNEL`; the MoE descriptors spell the same thing
    `PER_TOKEN`, since they only look at the input axis of the group.
    """
    if key is None:
        return None
    shape = key.scale.group_shape
    return GroupShape.PER_TOKEN if shape == GroupShape.PER_CHANNEL else shape


def block_shape_of(
    activation_quant_key: QuantKey | None, weight_quant_key: QuantKey | None
) -> list[int] | None:
    """Block size of block-wise quantization, from the layer's schemes.

    Both the weight and the activation key of a block-quantized layer carry the
    same block width, which the prepare/finalize paths that quantize activations
    use as the group size.
    """
    for shape in (
        _weight_group_shape(weight_quant_key),
        None
        if activation_quant_key is None
        else activation_quant_key.scale.group_shape,
    ):
        if shape is not None and shape not in (
            GroupShape.PER_TENSOR,
            GroupShape.PER_TOKEN,
            GroupShape.PER_CHANNEL,
        ):
            return [shape.row, shape.col]
    return None


class RoutedScaleMode(Enum):
    """Where routed_scaling_factor is applied in a MoE layer."""

    # The scale is passed to the router and the experts kernel instead of the
    # runner: grouped top-k folds it into the top-k weights, and some kernels
    # (e.g. ROCm AITER) apply it themselves.
    ROUTER = "router"
    # The runner multiplies the routed expert output by the scale.
    OUTPUT = "output"
    # Like OUTPUT, except that in FP16 with shared experts the runner divides
    # the shared expert output by the scale instead, to avoid overflow. The
    # model's decoder layer must compensate with matching divisions (see
    # DeepseekV2DecoderLayer).
    OUTPUT_FP16_GUARD = "output_fp16_guard"

    @property
    def scales_output(self) -> bool:
        return self is not RoutedScaleMode.ROUTER


# The type of method in top-K routing
# Please keep this in sync with the counterpart defined in https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/trtllm/fused_moe/runner.h
class RoutingMethodType(IntEnum):
    # Default: Softmax -> TopK
    Default = (0,)
    # Renormalize: TopK -> Softmax
    Renormalize = (1,)
    # DeepSeekV3: Sigmoid -> RoutingBiasAdd -> Top2 in group -> Top4 groups
    # -> Top8 experts from the Top4 groups
    DeepSeekV3 = (2,)
    # Llama4: Top1 -> Sigmoid
    Llama4 = (3,)
    # RenormalizeNaive: Softmax -> TopK -> Renormalize
    RenormalizeNaive = (4,)
    # TopK: TopK (no softmax)
    TopK = (5,)
    # SigmoidRenorm: Sigmoid -> TopK -> Renormalize (divide by sum of top-K)
    SigmoidRenorm = (6,)
    # MiniMax2: Sigmoid + Bias -> TopK -> ScaledSumNormalize
    # (routeScale=routed_scaling_factor, epsilon=1e-20)
    MiniMax2 = (7,)
    # Sigmoid: Sigmoid -> TopK (no renormalization)
    Sigmoid = (8,)
    # Unspecified
    Unspecified = (9,)
    # other routing types (not passed to FlashInfer kernels)
    # Deepseek V4 -> sqrtsoftplus + Bias + Normalize
    DeepseekV4 = (100,)
    Custom = (101,)
    Simulated = (102,)


def get_routing_method_type(
    scoring_func: str,
    top_k: int,
    renormalize: bool,
    num_expert_group: int | None,
    has_e_score_bias: bool,
) -> RoutingMethodType:
    if scoring_func == "sqrtsoftplus":
        # DeepSeek V4 uses sqrtsoftplus routing with optional routing bias
        # and top-k renormalization.
        if renormalize:
            return RoutingMethodType.DeepseekV4
        else:
            return RoutingMethodType.Unspecified

    if has_e_score_bias:
        if scoring_func == "sigmoid":
            if not renormalize:
                return RoutingMethodType.Unspecified
            if (num_expert_group or 0) > 0:
                return RoutingMethodType.DeepSeekV3
            return RoutingMethodType.MiniMax2
        else:
            return RoutingMethodType.Unspecified

    if scoring_func == "sigmoid":
        if renormalize:
            return RoutingMethodType.SigmoidRenorm
        return RoutingMethodType.Sigmoid

    if scoring_func == "softmax":
        if renormalize:
            return RoutingMethodType.RenormalizeNaive
        else:
            return RoutingMethodType.Default

    return RoutingMethodType.Unspecified


@dataclass
class FusedMoEQuantDesc:
    """A quantization descriptor for fused MoE ops. This class can describe
    either activations or weights.
    """

    # TODO: add FusedMoEQuantDesc.key: QuantKey | None and remove
    # FusedMoEQuantDesc.dtype, shape. `dtype` is a kernel tag, not the key's
    # storage dtype; `shape` is the key's group shape, except for the W4A16
    # `row=0` layouts and Humming's schema-derived shapes, which no key spells.

    # The quantized type of this parameters.  None means unquantized or
    # already quantized.
    # TODO (bnell): use scalar_type instead of Union.
    dtype: torch.dtype | str | None = None

    # A field that describes the quantization group shape, from quant_utils.py.
    #  * (-1, -1)   for per-tensor quantization
    #  * (1, -1)    for per-row quantization
    #  * (-1, 1)    for per-column quantization
    #  * (128, 128) for 128x128 deepseek style block quantization
    #  * (1, 128)   for deepseek style activation quantization
    #               (i.e. per-token-per-group)
    shape: GroupShape | None = None

    # Quantization scales.
    # TODO(bnell): maybe put PrecisionConfigs in subclass of QuantDesc?
    scale: Union[torch.Tensor, "PrecisionConfig", None] = None

    # Quantization alphas or gscales, used for nvfp4 types.
    # W4A8 FP8: used for per-channel scales
    # TODO(bnell): put some of these in subclasses
    alpha_or_gscale: torch.Tensor | None = None

    # Zero points for int4/int8 types
    zp: torch.Tensor | None = None

    # Biases for GPT triton MoE
    bias: torch.Tensor | None = None


# TODO(bnell): have subclasses for specific moe methods?
# e.g. for specific arguments bias, precision, etc.
@dataclass
class FusedMoEQuantConfig:
    """The FusedMoEQuantConfig contains all the quantization parameters for
    a single FusedMoEMethodBase operation.  It consists of four
    FusedMoEQuantDescs, one for each activation and set of weights.

    Each FusedMoEMethodBase must implement a get_fused_moe_quant_config
    method to construct a FusedMoEQuantConfig for use with that class.

    FusedMoEQuant configs are only used for modular kernels, fused_experts
    (from fused_moe.py), cutlass_moe_fp[48], rocm_aiter_fused_experts and
    triton_kernel_moe_forward.  Other MoE methods can ignore the
    FusedMoEQuantConfig (for now) and hardcode it to None.

    There are currently some restrictions on what can be expressed:
    - Most MoE ops only support similar quantization strategies for
      each parameter, e.g. both weights must have the same GroupShape
      and both activations must share the same GroupShape.  One exception to
      this is the cutlass moe which allows per channel quantization on the
      outputs.  Note: this restrictions are not always rigorously checked.
    - Not all fused MoE functions support all the parameters, e.g. zero points,
      global scales, alphas and biases are not universally supported.
    - Fully general GroupShapes are not allowed.  Activations only support
      per token, per tensor or K-blocked.
    - Weights are not required to have a GroupShape since they have already
      been quantized.

    Other notes:
    - PrecisionConfigs are specific to GPT OSS Triton.
    - As a follow up it would probably make sense to subclass FusedMoEQuantDesc
      or FusedMoEQuantConfig for particular FusedMoEMethodBase subclasses
      so that only the required quantization parameters are used/stored.
    """

    # TODO(bnell) make sure a1_scales/a2_scales don't interfere with chunking
    _a1: FusedMoEQuantDesc
    _a2: FusedMoEQuantDesc
    _w1: FusedMoEQuantDesc
    _w2: FusedMoEQuantDesc
    is_scale_swizzled: bool = True
    # Emit block-quant activation scales column-major (physical [G, M] layout).
    is_scale_transposed: bool = False

    # MXFP4-specific TRTLLM parameters for SwiGLU activation clamping.
    # These correspond to gemm1_alpha, gemm1_beta, gemm1_clamp_limit
    # in TrtLlmMxfp4ExpertsBase.
    gemm1_alpha: float | None = None
    gemm1_beta: float | None = None
    gemm1_clamp_limit: float | None = None

    mx_alignment: int = 0

    # Quantization the experts apply to their own unquantized (``_a1``) input,
    # e.g. MXFP8 for AITER's MXFP4 w4a16 kernels. An all-to-all may apply it
    # before dispatch instead, which the experts then consume as is.
    # The quantization schemes the layer asked for. `_a1`/`_a2` run
    # `activation_quant_key` (None: unquantized), `_w1`/`_w2` run
    # `weight_quant_key`; the granularity properties below are derived from
    # them, so producers never pass `per_act_token_quant`-style booleans.
    #
    # `activation_quant_key` always names the activations the layer runs, even
    # when `_a1` stores unquantized values and the experts apply it themselves
    # (see `is_deferred_activation_quant`).
    activation_quant_key: QuantKey | None = None
    weight_quant_key: QuantKey | None = None

    def __post_init__(self):
        assert not self.per_act_token_quant or self.block_shape is None, (
            "illegal quantization"
        )

    #
    # Convenience accessors for various properties.
    #

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return self._a1.dtype

    @property
    def weight_quant_dtype(self) -> torch.dtype | str | None:
        return self._w1.dtype

    @property
    def is_quantized(self) -> bool:
        return self.quant_dtype is not None

    @property
    def is_per_act_token(self) -> bool:
        return self._a1.shape == GroupShape.PER_TOKEN

    @property
    def per_act_token_quant(self) -> bool:
        return self._a1.shape == GroupShape.PER_TOKEN

    @property
    def is_deferred_activation_quant(self) -> bool:
        """Whether the experts quantize their own unquantized input.

        `_a1` then describes stored unquantized values while
        `activation_quant_key` names the quantization the experts apply, which
        an all-to-all may apply before dispatch instead.
        """
        return self.activation_quant_key is not None and self._a1.dtype is None

    @property
    def per_out_ch_quant(self) -> bool:
        return self._w1.shape in (GroupShape.PER_TOKEN, GroupShape.PER_CHANNEL)

    @property
    def is_per_tensor(self) -> bool:
        return self._a1.shape == GroupShape.PER_TENSOR

    @property
    def block_shape(self) -> list[int] | None:
        """Block size of block-wise quantization, from the layer's schemes."""
        # A deferred key describes what the experts apply to an unquantized
        # input, not how the dispatched activations are stored.
        activation_key = (
            None if self.is_deferred_activation_quant else self.activation_quant_key
        )
        block_shape = block_shape_of(activation_key, self.weight_quant_key)
        if block_shape is not None:
            return block_shape
        # Configs built from descriptor shapes rather than quant keys (e.g. the
        # W4A16 group layouts) still report the block they describe.
        for shape in (self._w1.shape, self._a1.shape):
            if shape is not None and shape not in (
                GroupShape.PER_TENSOR,
                GroupShape.PER_TOKEN,
                GroupShape.PER_CHANNEL,
            ):
                return [shape.row, shape.col]
        return None

    @property
    def is_block_quantized(self) -> bool:
        return self.block_shape is not None

    def act_scale_is_tensor_wide(self, scale: torch.Tensor | None) -> bool:
        """Whether `scale` is a runtime-reduced, tensor-wide act scale.

        Only native fp8/int8 per-tensor quantization derives its scale from
        every element of the activation, so only that scheme is affected by
        rows that hold no route (e.g. `PaddedStandard` padding) and must be
        masked out of the reduction. Per-token and block scales are row-local,
        and a static scale does not depend on the data at all.

        Args:
            scale: Configured a1 or a2 activation scale.

        Returns:
            True if the scale has to be computed over routed rows only.

        """
        return (
            scale is None
            and self.is_per_tensor
            and (self.use_fp8_w8a8 or self.use_int8_w8a8)
        )

    @property
    def a1_scale(self) -> torch.Tensor | None:
        assert self._a1.scale is None or isinstance(self._a1.scale, torch.Tensor)
        return self._a1.scale

    @property
    def a1_gscale(self) -> torch.Tensor | None:
        return self._a1.alpha_or_gscale

    @property
    def a2_scale(self) -> torch.Tensor | None:
        assert self._a2.scale is None or isinstance(self._a2.scale, torch.Tensor)
        return self._a2.scale

    @property
    def a2_gscale(self) -> torch.Tensor | None:
        return self._a2.alpha_or_gscale

    @property
    def w1_scale(self) -> torch.Tensor | None:
        assert self._w1.scale is None or isinstance(self._w1.scale, torch.Tensor)
        return self._w1.scale

    @property
    def w1_zp(self) -> torch.Tensor | None:
        return self._w1.zp

    @property
    def w1_bias(self) -> torch.Tensor | None:
        return self._w1.bias

    @property
    def w1_precision(self) -> "PrecisionConfig | None":
        assert self._w1.scale is None or isinstance(self._w1.scale, PrecisionConfig)
        return self._w1.scale

    @property
    def g1_alphas(self) -> torch.Tensor | None:
        return self._w1.alpha_or_gscale

    @property
    def w2_scale(self) -> torch.Tensor | None:
        assert self._w2.scale is None or isinstance(self._w2.scale, torch.Tensor)
        return self._w2.scale

    @property
    def w2_zp(self) -> torch.Tensor | None:
        return self._w2.zp

    @property
    def w2_bias(self) -> torch.Tensor | None:
        return self._w2.bias

    @property
    def w2_precision(self) -> "PrecisionConfig | None":
        assert self._w2.scale is None or isinstance(self._w2.scale, PrecisionConfig)
        return self._w2.scale

    @property
    def g2_alphas(self) -> torch.Tensor | None:
        return self._w2.alpha_or_gscale

    @property
    def use_fp8_w8a8(self) -> bool:
        return self.quant_dtype == current_platform.fp8_dtype()

    @property
    def use_int8_w8a8(self) -> bool:
        return self.quant_dtype == torch.int8

    @property
    def use_int8_w8a16(self) -> bool:
        return self._a1.dtype is None and self._w1.dtype == torch.int8

    @property
    def use_fp8_w8a16(self) -> bool:
        return self._a1.dtype is None and self._w1.dtype == current_platform.fp8_dtype()

    @property
    def use_int4_w4a16(self) -> bool:
        return self._a1.dtype is None and self._w1.dtype == "int4"

    @property
    def use_nvfp4_w4a16(self) -> bool:
        return self._a1.dtype is None and self._w1.dtype == "nvfp4"

    @property
    def ocp_mx_scheme(self) -> str | None:
        if not hasattr(self, "_ocp_mx_scheme"):
            if (self._a1.dtype is not None and not isinstance(self._a1.dtype, str)) or (
                self._w1.dtype is not None and not isinstance(self._w1.dtype, str)
            ):
                self._ocp_mx_scheme = None
            else:
                ocp_mx_scheme = OCP_MX_Scheme.from_quant_dtype(
                    self._a1.dtype, self._w1.dtype
                )

                if ocp_mx_scheme is not None:
                    ocp_mx_scheme = ocp_mx_scheme.value

                self._ocp_mx_scheme = ocp_mx_scheme

        return self._ocp_mx_scheme

    @property
    def use_mxfp4_w4a16(self) -> bool:
        return self._a1.dtype is None and self._w1.dtype == "mxfp4"

    @property
    def use_mxfp4_w4a4(self) -> bool:
        return self._a1.dtype == "mxfp4" and self._w1.dtype == "mxfp4"

    @property
    def use_nvfp4_w4a4(self) -> bool:
        return self.quant_dtype == "nvfp4"

    @property
    def use_mxfp4_w4a8(self) -> bool:
        return self._a1.dtype == "fp8" and self._w1.dtype == "mxfp4"

    def config_name(self, dtype: torch.dtype) -> str | None:
        """Return a string used to construct the filename that contains the
        tuning info for a particular quantization scheme.  See
        try_get_optimal_moe_config in fused_moe.py.
        """
        return _get_config_dtype_str(
            use_fp8_w8a8=self.use_fp8_w8a8,
            use_fp8_w8a16=self.use_fp8_w8a16,
            use_int8_w8a16=self.use_int8_w8a16,
            use_int4_w4a16=self.use_int4_w4a16,
            ocp_mx_scheme=self.ocp_mx_scheme,
            dtype=dtype,
        )

    def scale_shape(
        self,
        max_tokens: int,
        hidden_dim: int,
    ) -> tuple[int, int] | None:
        """Construct the proper activation scale shape for this
        config.
        """
        if self.is_quantized:
            if self.is_block_quantized:
                assert self.block_shape is not None
                _, block_k = self.block_shape
                k_tiles = cdiv(hidden_dim, block_k)
                return (max_tokens, k_tiles)
            elif self.is_per_act_token:
                return (max_tokens, 1)
            else:
                return (1, 1)
        else:
            return None

    def batched_scale_shape(
        self,
        num_experts: int,
        max_tokens: int,
        hidden_dim: int,
    ) -> tuple[int, int, int] | None:
        """Construct the proper activation batched scale shape for this
        config, e.g. (num experts, *scale_shape).
        """
        if self.is_quantized:
            scale_shape = self.scale_shape(max_tokens, hidden_dim)
            assert scale_shape is not None
            return (num_experts, *scale_shape)
        else:
            return None

    @staticmethod
    def make(
        quant_dtype: torch.dtype | str | None = None,
        activation_quant_key: QuantKey | None = None,
        weight_quant_key: QuantKey | None = None,
        w1_scale: Union[torch.Tensor, "PrecisionConfig", None] = None,
        w2_scale: Union[torch.Tensor, "PrecisionConfig", None] = None,
        a1_scale: torch.Tensor | None = None,
        a2_scale: torch.Tensor | None = None,
        g1_alphas: torch.Tensor | None = None,
        g2_alphas: torch.Tensor | None = None,
        a1_gscale: torch.Tensor | None = None,
        a2_gscale: torch.Tensor | None = None,
        w1_bias: torch.Tensor | None = None,
        w2_bias: torch.Tensor | None = None,
        w1_zp: torch.Tensor | None = None,
        w2_zp: torch.Tensor | None = None,
        weight_dtype: torch.dtype | str | None = None,
        is_scale_swizzled: bool = True,
        is_scale_transposed: bool = False,
        gemm1_alpha: float | None = None,
        gemm1_beta: float | None = None,
        gemm1_clamp_limit: float | None = None,
    ) -> "FusedMoEQuantConfig":
        """General builder function for a FusedMoEQuantConfig.
        - quant_dtype: Optional quantization type. None if activations are
          unquantized or quantized prior to calling.  Note: "nvfp4", "mxfp4",
          "mxfp6_e3m2", "mxfp6_e2m3" are the only valid string values
          for quant_dtype.
        - activation_quant_key: Quantization scheme the activations run, which
          gives their `GroupShape` (None: unquantized, or per-tensor when
          `quant_dtype` is set, so already-quantized inputs keep working). When
          `quant_dtype` is None the stored activations are unquantized and the
          key describes what the experts (or a pre-dispatch quantization)
          apply, see `is_deferred_activation_quant`.
        - weight_quant_key: Quantization scheme the weights run, which gives
          their `GroupShape` (e.g. one scale per output channel).
        - w1_scale: Optional scale to be used for w1.
        - w2_scale: Optional scale to be used for w2.
        - a1_scale: Optional scale to be used for a1.
        - a2_scale: Optional scale to be used for a2.
        - g1_alphas: Optional global quantization scales for w1 (for nvfp4).
                     Optional per-channel scales for w1 (for W4A8 FP8).
                     Optional dq scale i.e. w_scale * a_scale (for W8A8 fp8).
        - g2_alphas: Optional global quantization scales for w2 (for nvfp4).
                     Optional per-channel scales for w2 (for W4A8 FP8).
                     Optional dq scale i.e. w_scale * a_scale (for W8A8 fp8).
        - a1_gscale: Optional global quantization scales for a1 (1.0 /a2_scale).
        - a2_gscale: Optional global quantization scales for a2 (1.0 /a2_scale).

        - w1_bias: Optional biases for w1 (GPT OSS Triton).
        - w2_bias: Optional biases for w1 (GPT OSS Triton).
        - w1_zp: Optional w1 zero points for int4/int8 quantization.
        - w2_zp: Optional w2 zero points for int4/int8 quantization.
        - is_scale_swizzled: Whether the activation scale-factor layout is
          swizzled. Pass through to the underlying quantization kernel for
          dtypes that distinguish layouts (nvfp4, mxfp8). Defaults to True.
        - is_scale_transposed: Whether block-quantized activation scales are
          emitted column-major (physical [num_groups, num_tokens] layout) by
          the quantize step. Defaults to False.
        - gemm1_alpha: Optional MXFP4 TRTLLM SwiGLU alpha parameter.
        - gemm1_beta: Optional MXFP4 TRTLLM SwiGLU beta parameter.
        - gemm1_clamp_limit: Optional MXFP4 TRTLLM SwiGLU clamp limit.
        """
        assert not isinstance(quant_dtype, str) or quant_dtype in {
            "nvfp4",
            "mxfp4",
            "mxfp6_e3m2",
            "mxfp6_e2m3",
            "mxfp8",
        }
        assert not isinstance(weight_dtype, str) or weight_dtype in {
            "nvfp4",
            "mxfp4",
            "mxfp6_e3m2",
            "mxfp6_e2m3",
            "int4",
            "mxfp8",
        }

        if weight_dtype is None:
            weight_dtype = quant_dtype

        a_shape = (
            activation_quant_key.scale.group_shape
            if activation_quant_key is not None and quant_dtype is not None
            else (None if quant_dtype is None else GroupShape.PER_TENSOR)
        )
        w_shape = _weight_group_shape(weight_quant_key)
        quant_config = FusedMoEQuantConfig(
            _a1=FusedMoEQuantDesc(quant_dtype, a_shape, a1_scale, a1_gscale),
            _a2=FusedMoEQuantDesc(quant_dtype, a_shape, a2_scale, a2_gscale),
            _w1=FusedMoEQuantDesc(
                weight_dtype, w_shape, w1_scale, g1_alphas, w1_zp, w1_bias
            ),
            _w2=FusedMoEQuantDesc(
                weight_dtype, w_shape, w2_scale, g2_alphas, w2_zp, w2_bias
            ),
            is_scale_swizzled=is_scale_swizzled,
            is_scale_transposed=is_scale_transposed,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
            activation_quant_key=activation_quant_key,
            weight_quant_key=weight_quant_key,
        )
        return quant_config


def fp8_w8a8_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    activation_quant_key: QuantKey | None = None,
    weight_quant_key: QuantKey | None = None,
    a1_gscale: torch.Tensor | None = None,
    a2_gscale: torch.Tensor | None = None,
    g1_alphas: torch.Tensor | None = None,
    g2_alphas: torch.Tensor | None = None,
    is_scale_transposed: bool = False,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for fp8 activations and fp8 weights."""
    return FusedMoEQuantConfig.make(
        current_platform.fp8_dtype(),
        w1_scale=w1_scale,
        g1_alphas=g1_alphas,
        w2_scale=w2_scale,
        g2_alphas=g2_alphas,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        a1_scale=a1_scale,
        a1_gscale=a1_gscale,
        a2_scale=a2_scale,
        a2_gscale=a2_gscale,
        activation_quant_key=activation_quant_key,
        weight_quant_key=weight_quant_key,
        is_scale_transposed=is_scale_transposed,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )


def int8_w8a8_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    activation_quant_key: QuantKey | None = None,
    weight_quant_key: QuantKey | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for int8 activations and int8 weights."""
    return FusedMoEQuantConfig.make(
        torch.int8,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        activation_quant_key=activation_quant_key,
        weight_quant_key=weight_quant_key,
    )


def gptq_marlin_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    weight_bits: int,
    group_size: int,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
):
    """Construct a quant config for gptq marlin quantization."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    w_shape = None if group_size == -1 else GroupShape(row=1, col=group_size)

    # Activations are NOT quantized for GPTQ (fp16/bf16)
    a_shape = w_shape  # Same as weight shape for alignment

    # Determine weight dtype
    if weight_bits == 4:
        weight_dtype = "int4"
    elif weight_bits == 8:
        weight_dtype = torch.int8
    else:
        raise ValueError(f"Unsupported weight_bits: {weight_bits}")

    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(dtype=None, shape=a_shape),
        _a2=FusedMoEQuantDesc(dtype=None, shape=a_shape),
        _w1=FusedMoEQuantDesc(weight_dtype, w_shape, w1_scale, None, w1_zp, w1_bias),
        _w2=FusedMoEQuantDesc(weight_dtype, w_shape, w2_scale, None, w2_zp, w2_bias),
    )


def mxfp4_w4a16_moe_quant_config(
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for unquantized activations and mxfp4 weights."""
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(),
        _a2=FusedMoEQuantDesc(),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_scale, None, None, w1_bias),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_scale, None, None, w2_bias),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )


def mxfp4_mxfp8_moe_quant_config(
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
    mx_alignment: int = 0,
    is_scale_swizzled: bool = True,
) -> FusedMoEQuantConfig:
    """Construct a quant config for mxfp4 activations and mxfp4 weights."""
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc("mxfp8"),
        _a2=FusedMoEQuantDesc("mxfp8"),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_scale, None, None, w1_bias),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_scale, None, None, w2_bias),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        mx_alignment=mx_alignment,
        is_scale_swizzled=is_scale_swizzled,
    )


def mxfp4_w4a8_moe_quant_config(
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    gemm1_clamp_limit: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for fp8 activations and mxfp4 weights."""
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc("fp8", None, a1_scale, None, None, None),
        _a2=FusedMoEQuantDesc("fp8", None, a2_scale, None, None, None),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_scale, None, None, w1_bias),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_scale, None, None, w2_bias),
        gemm1_clamp_limit=gemm1_clamp_limit,
    )


def ocp_mx_moe_quant_config(
    quant_dtype: str,
    w1_scale: Union[torch.Tensor, "PrecisionConfig"],
    w2_scale: Union[torch.Tensor, "PrecisionConfig"],
    weight_dtype: str | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    activation_quant_key: QuantKey | None = None,
    weight_quant_key: QuantKey | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for OCP MX activations and weights."""
    assert quant_dtype in OCP_MX_DTYPES
    return FusedMoEQuantConfig.make(
        quant_dtype=quant_dtype,
        weight_dtype=weight_dtype,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        activation_quant_key=activation_quant_key,
        weight_quant_key=weight_quant_key,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )


def nvfp4_moe_quant_config(
    g1_alphas: torch.Tensor,
    g2_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    is_scale_swizzled: bool = True,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for nvfp4 activations and nvfp4 weights.

    Activations carry one global scale (`a1_gscale`/`a2_gscale`) next to their
    per-token ones, so the descriptor stays per-tensor; `per_token_activation`
    consumers read the key from the layer's method.
    """
    return FusedMoEQuantConfig.make(
        "nvfp4",
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        g1_alphas=g1_alphas,
        g2_alphas=g2_alphas,
        is_scale_swizzled=is_scale_swizzled,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )


def mxfp4_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> FusedMoEQuantConfig:
    """Construct a quant config for MXFP4 x MXFP4 MoE.
    MXFP4 uses block scaling only (E8M0 scales, 32-element groups), with no
    separate alphas / global activation scales in this config.
    """
    return FusedMoEQuantConfig.make(
        "mxfp4",
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )


def nvfp4_w4a16_moe_quant_config(
    g1_alphas: torch.Tensor,
    g2_alphas: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for 16-but activations and nvp4 weights."""
    return FusedMoEQuantConfig.make(
        quant_dtype=None,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        g1_alphas=g1_alphas,
        g2_alphas=g2_alphas,
        weight_dtype="nvfp4",
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )


def int4_w4a16_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    a1_gscale: torch.Tensor | None = None,
    a2_gscale: torch.Tensor | None = None,
    gemm1_clamp_limit: float | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for 16-bit float activations and int4 weights."""
    group_shape = GroupShape(*block_shape) if block_shape is not None else None
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(shape=group_shape, alpha_or_gscale=a1_gscale),
        _a2=FusedMoEQuantDesc(shape=group_shape, alpha_or_gscale=a2_gscale),
        _w1=FusedMoEQuantDesc("int4", group_shape, w1_scale, None, w1_zp, w1_bias),
        _w2=FusedMoEQuantDesc("int4", group_shape, w2_scale, None, w2_zp, w2_bias),
        gemm1_clamp_limit=gemm1_clamp_limit,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
    )


def fp8_w8a16_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for 16-bit float activations and fp8 weights."""
    group_shape = GroupShape(*block_shape) if block_shape is not None else None
    fp8_dtype = current_platform.fp8_dtype()
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(),
        _a2=FusedMoEQuantDesc(),
        _w1=FusedMoEQuantDesc(
            fp8_dtype,
            group_shape,
            w1_scale,
            None,
            None,
            w1_bias,
        ),
        _w2=FusedMoEQuantDesc(
            fp8_dtype,
            group_shape,
            w2_scale,
            None,
            None,
            w2_bias,
        ),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )


def int8_w8a16_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    a1_gscale: torch.Tensor | None = None,
    a2_gscale: torch.Tensor | None = None,
    gemm1_clamp_limit: float | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for 16-bit float activations and int8 weights."""
    group_shape = GroupShape(*block_shape) if block_shape is not None else None
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(shape=group_shape, alpha_or_gscale=a1_gscale),
        _a2=FusedMoEQuantDesc(shape=group_shape, alpha_or_gscale=a2_gscale),
        _w1=FusedMoEQuantDesc(torch.int8, group_shape, w1_scale, None, w1_zp, w1_bias),
        _w2=FusedMoEQuantDesc(torch.int8, group_shape, w2_scale, None, w2_zp, w2_bias),
        gemm1_clamp_limit=gemm1_clamp_limit,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
    )


def int4_w4afp8_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    g1_alphas: torch.Tensor,
    g2_alphas: torch.Tensor,
    activation_quant_key: QuantKey | None = None,
    weight_quant_key: QuantKey | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for fp8 activations and int4 weights."""
    return FusedMoEQuantConfig.make(
        torch.float8_e4m3fn,  # quant dtype for activations
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        g1_alphas=g1_alphas,
        g2_alphas=g2_alphas,
        activation_quant_key=activation_quant_key,
        weight_quant_key=weight_quant_key,
        weight_dtype="int4",  # weight dtype for weights
    )


def biased_moe_quant_config(
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
) -> FusedMoEQuantConfig:
    """Construct a quant config for unquantized activations with biases.

    gemm1_alpha/gemm1_beta/gemm1_clamp_limit carry the SwiGLU gate params
    through to the fused activation kernel (e.g. swigluoai_uninterleave).
    """
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(),
        _a2=FusedMoEQuantDesc(),
        _w1=FusedMoEQuantDesc(bias=w1_bias),
        _w2=FusedMoEQuantDesc(bias=w2_bias),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
    )


# A FusedMoEQuantConfig constant for an unquantized MoE op.
FUSED_MOE_UNQUANTIZED_CONFIG: FusedMoEQuantConfig = FusedMoEQuantConfig.make()


@dataclass(slots=True)
class FusedMoEParallelConfig:
    tp_size: int
    pcp_size: int
    dp_size: int
    ep_size: int
    tp_rank: int
    pcp_rank: int
    dp_rank: int
    ep_rank: int
    sp_size: int

    use_ep: bool  # whether to use EP or not
    all2all_backend: str  # all2all backend for MoE communication
    enable_eplb: bool  # whether to enable expert load balancing
    mori_ep_v2: bool = False  # whether the "mori" all2all backend runs EPv2

    @property
    def is_sequence_parallel(self) -> bool:
        return self.sp_size > 1

    @property
    def use_all2all_kernels(self):
        return self.use_ep and (
            self.dp_size > 1 or self.pcp_size > 1 or self.is_sequence_parallel
        )

    @property
    def use_deepep_ht_kernels(self):
        return (
            self.use_all2all_kernels
            and self.all2all_backend == "deepep_high_throughput"
        )

    @property
    def use_deepep_ll_kernels(self):
        return self.use_all2all_kernels and self.all2all_backend == "deepep_low_latency"

    @property
    def use_fi_nvl_two_sided_kernels(self):
        return self.use_all2all_kernels and (
            self.all2all_backend == "flashinfer_all2allv"
            or self.all2all_backend == "flashinfer_nvlink_two_sided"
        )

    @property
    def use_fi_nvl_one_sided_kernels(self):
        return (
            self.use_all2all_kernels
            and self.all2all_backend == "flashinfer_nvlink_one_sided"
        )

    @property
    def needs_round_robin_routing_tables(self):
        return (
            self.use_deepep_ll_kernels
            or self.use_nixl_ep_kernels
            or self.use_mooncake_ep_kernels
        )

    @property
    def use_ag_rs_all2all_kernels(self):
        return (
            self.use_all2all_kernels
            and self.all2all_backend == "allgather_reducescatter"
        )

    @property
    def use_passthrough_all2all(self):
        # Not gated on use_all2all_kernels: the experts dispatch and combine
        # internally in every EP topology, including TP-only.
        return self.all2all_backend == "passthrough"

    @property
    def use_alltoall_batched_kernels(self):
        return self.use_all2all_kernels and self.all2all_backend == "alltoall_batched"

    @property
    def use_mori_epv1_kernels(self):
        if self.all2all_backend == "mori":
            return self.use_all2all_kernels and not self.mori_ep_v2
        return self.use_all2all_kernels and self.all2all_backend in (
            "mori_high_throughput",
            "mori_low_latency",
        )

    @property
    def use_mori_epv2_kernels(self):
        return (
            self.use_all2all_kernels
            and self.all2all_backend == "mori"
            and self.mori_ep_v2
        )

    @property
    def use_mooncake_ep_kernels(self):
        return self.use_all2all_kernels and self.all2all_backend == "mooncake_ep"

    @property
    def use_nixl_ep_kernels(self):
        return self.use_all2all_kernels and self.all2all_backend == "nixl_ep"

    @property
    def use_deepep_v2_kernels(self):
        return self.use_all2all_kernels and self.all2all_backend == "deepep_v2"

    @property
    def use_moonep_kernels(self):
        return self.use_all2all_kernels and self.all2all_backend == "moonep"

    @staticmethod
    def flatten_tp_across_dp_and_pcp(
        tp_size: int, dp_size: int, dp_rank: int, pcp_size: int, pcp_rank: int
    ) -> tuple[int, int]:
        tp_rank = 0 if tp_size == 1 else get_tensor_model_parallel_rank()
        # There are actually dp_size * pcp_size * tp_size devices.
        # Update tp_size and tp_rank so we shard across all devices.
        flatten_tp_size = dp_size * pcp_size * tp_size
        flatten_tp_rank = dp_rank * pcp_size * tp_size + pcp_rank * tp_size + tp_rank
        return flatten_tp_size, flatten_tp_rank

    @staticmethod
    def make(
        tp_size_: int,
        pcp_size_: int,
        dp_size_: int,
        sp_size_: int,
        vllm_parallel_config: ParallelConfig,
    ) -> "FusedMoEParallelConfig":
        """Determine MoE parallel configuration. Based on the input `tp_size_`,
        `dp_size_` and vllm's parallel config, determine what
        level's of parallelism to use in the fused moe layer.

        Args:
            tp_size_ (int): `tp_size` passed into the FusedMoEFactory constructor.
            pcp_size_ (int): `pcp_size` passed into the FusedMoEFactory constructor.
            dp_size_ (int): `dp_size` passed into the FusedMoEFactory constructor.
            sp_size_ (int): `sp_size` passed into the FusedMoEFactory constructor.
            vllm_parallel_config (ParallelConfig): vLLM's parallel config
                object which contains the `enable_expert_parallel` flag.

        Examples:
            When there is no parallelism requested,
            i.e. `tp_size_` = `pcp_size_` = `dp_size_` = 1, we simply return the sizes
            unaltered and the ranks set to 0.

            Expert Parallelism is considered only when either `dp_size_`, `pcp_size_` or
            `tp_size_` is non trivial.

            Note that PCP serves the same function as DP here.

            When TP = 2, DP(PCP) = 1 and EP = False, the configuration on different
            devices:

            - device 0 : TP = {2, 0} DP = {1, 0} EP = {1, 0} //
                legend : {size, rank}
            - device 1 : TP = {2, 1} DP = {1, 0} EP = {1, 0}
            - Comment : Tensors are sharded across 2 devices.

            When TP = 1, DP(PCP) = 2 and EP = False, the configuration on different
                devices:

            - device 0 : TP = {2, 0} DP = {2, 0} EP = {1, 0}
            - device 1 : TP = {2, 1} DP = {2, 1} EP = {1, 0}
            - Comment: There are 2 engine instances and the tensors are sharded
                across 2 decvices.

            When TP = 2, DP(PCP) = 2 and EP = False, the configuration on different
                devices:

            - device 0: TP = {4, 0} DP = {2, 0} EP = {1, 0}
            - device 1: TP = {4, 1} DP = {2, 0} EP = {1, 0}
            - device 2: TP = {4, 2} DP = {2, 1} EP = {1, 0}
            - device 3: TP = {4, 3} DP = {2, 1} EP = {1, 0}
            - Comment: There are 2 engine instances and the tensors are sharded
                across 4 devices.

            When, TP = 2, DP(PCP) = 1 and EP = True, the configuration on different
                devices:

            - device 0: TP = {1, 0} DP = {1, 0} EP = {2, 0}
            - device 1: TP = {1, 0} DP = {1, 0} EP = {2, 1}
            - Comment: The experts are split between the 2 devices.

            When, TP = 1, DP(PCP) = 2 and EP = True, the configuration on different
                devices:

            - device 0: TP = {1, 0} DP = {2, 0} EP = {2, 0}
            - device 1: TP = {1, 0} DP = {2, 1} EP = {2, 1}
            - Comment: There are 2 engine instances and the experts are split
                between the 2 devices.

            When TP = 2, DP(PCP) = 2 and EP = True, the configuration on different
                devices:

            - device 0: TP = {1, 0} DP = {2, 0} EP = {4, 0}
            - device 1: TP = {1, 0} DP = {2, 0} EP = {4, 1}
            - device 2: TP = {1, 0} DP = {2, 1} EP = {4, 2}
            - device 3: TP = {1, 0} DP = {2, 1} EP = {4, 3}
            - Comment: There are 2 engine instances and the experts are split
                between the 4 devices.

        """
        use_ep = (
            dp_size_ * pcp_size_ * tp_size_ > 1
            and vllm_parallel_config.enable_expert_parallel
        )

        dp_size = dp_size_
        dp_rank = get_dp_group().rank_in_group if dp_size > 1 else 0
        pcp_size = pcp_size_
        pcp_rank = get_pcp_group().rank_in_group if pcp_size > 1 else 0
        tp_size, tp_rank = FusedMoEParallelConfig.flatten_tp_across_dp_and_pcp(
            tp_size_, dp_size_, dp_rank, pcp_size_, pcp_rank
        )

        if not use_ep:
            return FusedMoEParallelConfig(
                tp_size=tp_size,
                tp_rank=tp_rank,
                pcp_size=pcp_size,
                pcp_rank=pcp_rank,
                dp_size=dp_size,
                dp_rank=dp_rank,
                ep_size=1,
                ep_rank=0,
                sp_size=sp_size_,
                use_ep=False,
                all2all_backend=vllm_parallel_config.all2all_backend,
                enable_eplb=vllm_parallel_config.enable_eplb,
                mori_ep_v2=bool(vllm_parallel_config.mori_ep_v2),
            )
        # DP + EP / TP + EP / DP + TP + EP
        assert use_ep
        # In EP, each device owns a set of experts fully. There is no tensor
        # parallel update tp_size, tp_rank, ep_size and ep_rank to reflect that.
        ep_size = tp_size
        ep_rank = tp_rank
        return FusedMoEParallelConfig(
            tp_size=1,
            tp_rank=0,
            pcp_size=pcp_size,
            pcp_rank=pcp_rank,
            dp_size=dp_size,
            dp_rank=dp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            sp_size=sp_size_,
            use_ep=True,
            all2all_backend=vllm_parallel_config.all2all_backend,
            enable_eplb=vllm_parallel_config.enable_eplb,
            mori_ep_v2=bool(vllm_parallel_config.mori_ep_v2),
        )

    @classmethod
    def make_no_parallel(cls) -> "FusedMoEParallelConfig":
        """For usage in CI/CD and testing."""
        return FusedMoEParallelConfig(
            tp_size=1,
            tp_rank=0,
            pcp_size=1,
            pcp_rank=0,
            dp_size=1,
            dp_rank=0,
            ep_size=1,
            ep_rank=0,
            sp_size=1,
            use_ep=False,
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
        )


# Model types validated for VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1. This flag
# also changes the MXFP4 weight shuffle layout, so using it on other models
# can produce garbled output.
_AITER_MOE_A4W4_DSV4_VALIDATED_MODEL_TYPES = ("deepseek_v41", "deepseek_v41_text")


# Adapted from pplx-kernels tests/all_to_all_utils.py
@dataclass
class FusedMoEConfig:
    num_experts: int
    experts_per_token: int
    hidden_dim: int
    intermediate_size: int
    num_local_experts: int
    num_logical_experts: int
    activation: MoEActivation
    device: torch.device | str
    routing_method: RoutingMethodType
    moe_parallel_config: FusedMoEParallelConfig

    # The activation type.
    in_dtype: torch.dtype

    # Defaults to in_dtype if not specified.
    router_logits_dtype: torch.dtype | None = None

    # Defaults to hidden_dim if not specified.
    hidden_dim_unpadded: int | None = None
    # Defaults to intermediate_size_per_partition if not specified.
    intermediate_size_per_partition_unpadded: int | None = None
    # Model specific override
    intermediate_pad: int | None = None

    moe_backend: MoEBackend = "auto"
    max_num_tokens: int = SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS_FOR_BATCHED_DP
    elastic_ep_max_dp_size: int | None = None
    has_bias: bool = False
    is_lora_enabled: bool = False
    has_hash_routing: bool = False
    # Routes are adjusted between routing and expert execution.
    require_decomposed_backend: bool = False
    shared_expert_prefix: str | None = None

    # When True, the MoE skips its final cross-rank all-reduce (and the separate
    # shared-expert reduce), returning the partial per-rank sum. The caller is
    # then responsible for the reduction (e.g. fusing it into the next RMSNorm).
    # Only honored on the non-reduced (late-AR) TP path. Default False.
    skip_final_all_reduce: bool = False

    # Requested through `defer_moe_finalize()`, read through
    # `should_defer_moe_finalize()`.
    _defer_moe_finalize: bool = field(default=False, init=False)
    # Most tokens a deferred call covers: the consumer's capacity, lowered by
    # experts that would split a larger call across kernel launches. Negative
    # means unbounded.
    defer_moe_finalize_max_num_tokens: int = -1

    # SwiGLU clamp limit. When set, backends that do not implement the clamp
    # are filtered out by `FusedMoEExperts.is_supported_config` so the oracle
    # cannot silently select one and drop the clamp.
    swiglu_limit: float | None = None
    swiglu_alpha: float | None = None
    swiglu_beta: float | None = None

    # SituGLU parameters used by Kimi sit(u/v2) activations.
    activation_situ_beta: float | None = None
    activation_situ_linear_beta: float | None = None

    max_capture_size: int = 0

    # Set by __post_init__
    intermediate_size_per_partition: int = -1
    # Use the allocated width as the checkpoint TP stride, including for scales.
    tp_shard_with_padding: bool = False
    rocm_aiter_fmoe_enabled: bool = False
    is_fused_shared_expert_requested: bool = False
    # Activation scheme the routed experts were trained (QAT) against, when the
    # checkpoint does not record it. Quant methods use it in place of their
    # default: MiniMax-M3.1 quantizes the FC1 input per token and ships a 1.0
    # ``input_global_scale`` placeholder, which is indistinguishable from a
    # calibrated per-tensor scale of 1.0.
    qat_activation_key: QuantKey | None = None
    # Whether to force MXFP4 (a4w4) MoE activations for DeepSeek V4.1 on
    # ROCm/AITER. Opt-in via VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1; rejected
    # for any other model type. Resolved here, not in the forward path,
    # because get_current_vllm_config() isn't set there.
    use_mxfp4_w4a4_dsv4: bool = False

    def __post_init__(self):
        from vllm._aiter_ops import rocm_aiter_ops

        tp_size = self.moe_parallel_config.tp_size
        assert self.intermediate_size % tp_size == 0
        self.intermediate_size_per_partition = self.intermediate_size // tp_size

        if self.dp_size > 1:
            logger.debug_once(
                "Using FusedMoEConfig::max_num_tokens=%d", self.max_num_tokens
            )

        assert self.max_num_tokens > 0

        if self.router_logits_dtype is None:
            self.router_logits_dtype = self.in_dtype

        if self.hidden_dim_unpadded is None:
            self.hidden_dim_unpadded = self.hidden_dim
        if self.intermediate_size_per_partition_unpadded is None:
            self.intermediate_size_per_partition_unpadded = (
                self.intermediate_size_per_partition
            )

        if self.is_act_and_mul:
            self.rocm_aiter_fmoe_enabled = rocm_aiter_ops.is_fused_moe_enabled()
            self.is_fused_shared_expert_requested = bool(
                rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
            )

        if self.rocm_aiter_fmoe_enabled and envs.VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
            model_type = (
                getattr(vllm_config.model_config.hf_config, "model_type", None)
                if vllm_config is not None
                else None
            )
            if model_type not in _AITER_MOE_A4W4_DSV4_VALIDATED_MODEL_TYPES:
                raise ValueError(
                    f"VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 only supports "
                    f"model_type in {_AITER_MOE_A4W4_DSV4_VALIDATED_MODEL_TYPES}, "
                    f"got {model_type!r}. Unset this env var for this model."
                )
            if not rocm_aiter_ops.fused_moe_supports_quant_dtype_a():
                raise ValueError(
                    "VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 needs an AITER build "
                    "with fused_moe(quant_dtype_a=...) support "
                    "(ROCm/aiter#5439+). Upgrade AITER or unset this env var."
                )
            self.use_mxfp4_w4a4_dsv4 = True

        if self.use_mori_epv1_kernels:
            assert self.rocm_aiter_fmoe_enabled, (
                "MoRI EPv1 needs to be used with aiter fused_moe for now."
            )
        if self.use_mori_epv1_kernels or self.use_mori_epv2_kernels:
            assert not self.is_fused_shared_expert_requested, (
                "Mori does not support fusion shared expert now. "
                "Turn it off by setting VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0"
            )

        if not self.is_act_and_mul and not (
            current_platform.is_cuda_alike() or current_platform.is_xpu()
        ):
            raise NotImplementedError(
                "is_act_and_mul=False is supported only for CUDA, XPU and ROCm for now"
            )

    @property
    def use_batched_activation_format(self):
        return self.activation_format.is_batched

    @property
    def activation_format(self) -> "FusedMoEActivationFormat":
        """The all2all activation format."""
        from vllm.model_executor.layers.fused_moe.modular_kernel import (
            FusedMoEActivationFormat,
        )

        conf = self.moe_parallel_config
        if (
            conf.use_deepep_ll_kernels
            or conf.use_nixl_ep_kernels
            or conf.use_mooncake_ep_kernels
            or conf.use_alltoall_batched_kernels
            or self.moe_backend == "batched_triton"
        ):
            return FusedMoEActivationFormat.BatchedExperts
        elif conf.use_deepep_v2_kernels:
            return FusedMoEActivationFormat.PaddedStandard
        else:
            return FusedMoEActivationFormat.Standard

    @property
    def is_act_and_mul(self) -> bool:
        return self.activation.is_gated

    @property
    def w13_num_shards(self) -> int:
        """Number of shards fused into w13: gate and up for gated, up only."""
        return 2 if self.is_act_and_mul else 1

    @property
    def tp_size(self):
        return self.moe_parallel_config.tp_size

    @property
    def dp_size(self):
        return self.moe_parallel_config.dp_size

    @property
    def pcp_size(self):
        return self.moe_parallel_config.pcp_size

    @property
    def ep_size(self):
        return self.moe_parallel_config.ep_size

    @property
    def sp_size(self):
        return self.moe_parallel_config.sp_size

    @property
    def is_sequence_parallel(self):
        return self.moe_parallel_config.is_sequence_parallel

    @property
    def tp_rank(self):
        return self.moe_parallel_config.tp_rank

    @property
    def dp_rank(self):
        return self.moe_parallel_config.dp_rank

    @property
    def pcp_rank(self):
        return self.moe_parallel_config.pcp_rank

    @property
    def ep_rank(self):
        return self.moe_parallel_config.ep_rank

    @property
    def use_ep(self):
        return self.moe_parallel_config.use_ep

    @property
    def use_deferred_moe_finalize(self) -> bool:
        """Whether experts may return an unfinalized output on this deployment.

        Evaluated on read rather than in `__post_init__` because deferral is
        requested after construction, like `skip_final_all_reduce`.
        """
        # The consumer fuses a TP all-reduce. Other parallel modes require a
        # combine or reduce-scatter after the experts and cannot defer it, and
        # the consumer has no way to strip hidden-dim padding from GEMM2 rows.
        return (
            self._defer_moe_finalize
            and self.tp_size > 1
            and self.dp_size == 1
            and self.ep_size == 1
            and self.pcp_size == 1
            and not self.is_sequence_parallel
            and self.hidden_dim == self.hidden_dim_unpadded
        )

    def defer_moe_finalize(self, max_num_tokens: int = -1) -> None:
        """Ask the experts to leave the top-k reduction to the layer's consumer.

        A layer whose consumer can fuse the top-k reduction (e.g. into its TP
        all-reduce) calls this once while the model is built, and only when its
        experts are TRTLLM-Gen ones that can stop after GEMM2 (the
        `do_finalize=False` path). Other experts ignore the request and
        always finalize, which `should_defer_moe_finalize` can't see, so the
        layer checks the quant method's `experts_cls` first, as Kimi-K3 does.
        From then on:

        - The experts return an `UnfinalizedMoEOutput` instead of finalized
          states for every call `should_defer_moe_finalize` accepts.
        - `should_defer_moe_finalize(num_tokens)` is the answer for a call:
          it requires a TP-only deployment without hidden-dim padding
          (`use_deferred_moe_finalize`), a non-empty call and at most
          `defer_moe_finalize_max_num_tokens` tokens. The cap starts at
          `max_num_tokens` and only ever goes down: experts that would split a
          larger call across kernel launches lower it to their single-launch
          size when they are built, since each launch permutes into its own
          buffer.
        - The model asks `should_defer_moe_finalize` before each call and takes
          the matching path. A deferred call runs the runner's `_forward_impl`
          directly, since the MoE custom op returns tensors only, and the
          consumer then owns the top-k reduction, the shared-expert add and the
          all-reduce.

        Args:
            max_num_tokens: Most tokens per call the consumer can take in
                deferred form. Negative means no limit of its own.

        """
        self._defer_moe_finalize = True
        self.limit_deferred_moe_finalize(max_num_tokens)

    def should_defer_moe_finalize(self, num_tokens: int) -> bool:
        """Return whether this invocation may defer the top-k reduction."""
        max_num_tokens = self.defer_moe_finalize_max_num_tokens
        return (
            self.use_deferred_moe_finalize
            and num_tokens > 0
            and (max_num_tokens < 0 or num_tokens <= max_num_tokens)
        )

    def limit_deferred_moe_finalize(self, max_num_tokens: int) -> None:
        """Finalize calls above `max_num_tokens` even when deferring.

        Negative means no limit, and leaves the current one in place.
        """
        current = self.defer_moe_finalize_max_num_tokens
        if max_num_tokens >= 0 and (current < 0 or max_num_tokens < current):
            self.defer_moe_finalize_max_num_tokens = max_num_tokens

    @property
    def use_deepep_ht_kernels(self):
        return self.moe_parallel_config.use_deepep_ht_kernels

    @property
    def use_deepep_ll_kernels(self):
        return self.moe_parallel_config.use_deepep_ll_kernels

    @property
    def use_passthrough_all2all(self):
        return self.moe_parallel_config.use_passthrough_all2all

    @property
    def use_mori_epv1_kernels(self):
        return self.moe_parallel_config.use_mori_epv1_kernels

    @property
    def use_mori_epv2_kernels(self):
        return self.moe_parallel_config.use_mori_epv2_kernels

    @property
    def use_fi_nvl_two_sided_kernels(self):
        return self.moe_parallel_config.use_fi_nvl_two_sided_kernels

    @property
    def use_fi_nvl_one_sided_kernels(self):
        return self.moe_parallel_config.use_fi_nvl_one_sided_kernels

    @property
    def use_ag_rs_all2all_kernels(self):
        return self.moe_parallel_config.use_ag_rs_all2all_kernels

    @property
    def use_alltoall_batched_kernels(self):
        return self.moe_parallel_config.use_alltoall_batched_kernels

    @property
    def use_mooncake_ep_kernels(self):
        return self.moe_parallel_config.use_mooncake_ep_kernels

    @property
    def use_nixl_ep_kernels(self):
        return self.moe_parallel_config.use_nixl_ep_kernels

    @property
    def use_deepep_v2_kernels(self):
        return self.moe_parallel_config.use_deepep_v2_kernels

    @property
    def use_moonep_kernels(self):
        return self.moe_parallel_config.use_moonep_kernels

    @property
    def needs_round_robin_routing_tables(self):
        return self.moe_parallel_config.needs_round_robin_routing_tables
