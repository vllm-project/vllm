# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch
from torch.nn import Module

if TYPE_CHECKING:
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    fp8_scaled_mm_is_batch_invariant,
    init_fp8_linear_kernel,
    init_wfp8_a16_linear_kernel,
)
from vllm.model_executor.kernels.linear.fp8 import (
    CutlassFp8LinearKernel,
    MarlinFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.cutlass import (
    CutlassFp8BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.humming import (
    HummingFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.pytorch import (
    TorchW8A16Fp8LinearKernel,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    expose_input_quant_key,
)
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
)
from vllm.model_executor.layers.quantization.online.moe_base import (
    OnlineMoEMethodBase,
)
from vllm.model_executor.layers.quantization.online.requantization import (
    OnlineRequantizationMixin,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    amax_for_moe_weight_quant,
    amax_for_tp_weight_quant,
    create_fp8_quant_key,
    get_fp8_min_max,
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockE8M0Sym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kMxfp4Static,
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
    kMxfp8Static,
    weight_amax,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    cutlass_fp8_supported,
)
from vllm.model_executor.model_loader.reload.layerwise import (
    initialize_online_processing,
)
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import per_block_cast_to_fp8
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Online FP8 Linear Methods
# ---------------------------------------------------------------------------


def _fp8_max(device: torch.device) -> torch.Tensor:
    # A 0-d tensor divisor keeps the true division the quant kernels do;
    # dividing by a Python float lowers to multiply-by-reciprocal instead.
    return torch.tensor(get_fp8_min_max()[1], device=device, dtype=torch.float32)


def _fp8_scale(amax: torch.Tensor) -> torch.Tensor:
    amax = amax.to(torch.float32)
    return amax / _fp8_max(amax.device)


def _fp8_channel_scale(amax: torch.Tensor) -> torch.Tensor:
    fp8_max = _fp8_max(amax.device)
    return _fp8_scale(amax).clamp_min(1.0 / (fp8_max * 512))


# Chunk so the fp32 intermediate from the divide stays under ~64 MB, regardless
# of how wide the weight is.
_QUANT_CHUNK_ELEMS = 16 * 1024 * 1024


def _fp8_quant_per_channel(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # True division, matching the dynamic per-token kernel; the static kernel
    # multiplies by the reciprocal instead and can round a value that sits on a
    # representable midpoint the other way.
    fp8_min, fp8_max = get_fp8_min_max()
    out = torch.empty_like(weight, dtype=current_platform.fp8_dtype())
    chunk_rows = max(1, _QUANT_CHUNK_ELEMS // weight.shape[-1])
    for start in range(0, weight.shape[0], chunk_rows):
        rows = slice(start, start + chunk_rows)
        out[rows] = (weight[rows] / scale[rows]).clamp_(fp8_min, fp8_max).to(out.dtype)
    return out


# Weight formats with power-of-two (E8M0) scales.
_POW2_SCALE_KEYS = (
    kMxfp4Static,
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
    kMxfp8Static,
    kFp8Static128BlockE8M0Sym,
)


def _per_block_cast_to_fp8_pow2(
    x: torch.Tensor,
    block_size: list[int],
    *,
    fp8_dtype: torch.dtype | None = None,
    fp8_max: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-quantize a 2D weight to FP8 with power-of-two scales.

    Values with power-of-two group scales, such as MXFP4, stay exact when the
    exponents within a block span no more than the FP8 format.
    Unlike `per_block_cast_to_fp8(use_ue8m0=True)`, it does not clamp the block
    maximum and it counts the values FP8 rounded.

    Args:
        x: The 2D weight.
        block_size: `[block_m, block_n]`.
        fp8_dtype: The FP8 dtype; the platform's by default.
        fp8_max: The largest FP8 magnitude used for scaling; the platform's by
            default.

    Returns:
        The FP8 weight, its block scales and the number of values FP8 rounded.

    """
    if fp8_dtype is None:
        fp8_dtype = current_platform.fp8_dtype()
    if fp8_max is None:
        _, fp8_max = get_fp8_min_max()
    m, n = x.shape
    block_m, block_n = block_size
    padded = x.new_zeros(
        round_up(m, block_m), round_up(n, block_n), dtype=torch.float32
    )
    padded[:m, :n] = x
    blocks = padded.view(padded.shape[0] // block_m, block_m, -1, block_n)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True)
    # amax / scale = mantissa * fp8_max with mantissa in [0.5, 1).
    _, exponent = torch.frexp(amax / fp8_max)
    scale = torch.where(amax > 0, torch.ldexp(torch.ones_like(amax), exponent), 1.0)
    scaled = blocks / scale
    quantized = scaled.to(fp8_dtype)
    rounded = (quantized.to(scaled.dtype) != scaled).sum()
    quantized = quantized.view_as(padded)[:m, :n]
    return (
        quantized.contiguous(),
        scale.view(blocks.shape[0], blocks.shape[2]),
        rounded,
    )


def _is_tp_sharded(layer: Module, *, reduces_output_dim: bool = True) -> bool:
    """Whether the weight is sharded along a dim its `amax` reduces over.

    Row parallel shards the input dim, column parallel the output dim.
    Per-output-channel scales only reduce the input dim, so they are already
    unsharded-equivalent on column-parallel layers.
    """
    if layer.tp_size == 1:
        return False
    is_row_parallel = layer.input_size != layer.input_size_per_partition
    is_column_parallel = layer.output_size != layer.output_size_per_partition
    return is_row_parallel or (reduces_output_dim and is_column_parallel)


class OnlineLinearBase(OnlineRequantizationMixin, LinearMethodBase):
    """Shared base for online FP8 linear methods. Loads fp16/bf16 checkpoint
    weights onto meta device and materializes them just-in-time."""

    uses_meta_device: bool = True
    activation_quant_key: QuantKey | None

    def __init__(self):
        super().__init__()
        self.out_dtype = torch.get_default_dtype()
        self.input_dtype = get_current_vllm_config().model_config.dtype

    def tie_weights(self, layer: torch.nn.Module, embed_tokens: torch.nn.Module):
        raise ValueError(
            "Online quantization of a tied lm_head is not supported; remove "
            "the lm_head from quantization_config.targets."
        )

    def get_weight_for_quantization(self, layer: torch.nn.Module) -> torch.Tensor:
        if self.requantization_source is None:
            return layer.weight
        weight = self.requantization_source.dequantize_weight(layer)
        if not isinstance(weight, torch.Tensor):
            raise TypeError("Linear requantization requires a single weight tensor.")
        return weight

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if self.create_requantization_source_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        ):
            return

        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                device="meta",  # materialized and processed during loading
                dtype=params_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        initialize_online_processing(layer)


class Fp8PerTensorOnlineLinearMethod(OnlineLinearBase):
    """Online tensorwise FP8 linear quantization.
    Loads fp16/bf16 weights and quantizes them per-tensor during loading."""

    activation_quant_key = (
        kFp8DynamicTokenSym
        if cutlass_fp8_supported() or current_platform.is_xpu()
        else kFp8DynamicTensorSym
    )

    def __init__(self):
        super().__init__()

        self.block_quant = False
        self.use_deep_gemm = False
        self.use_marlin = False
        self.weight_quant_key = kFp8StaticTensorSym

    @property
    def supports_pre_processed_weights(self) -> bool:  # type: ignore[override]
        return self.requantization_source is None and isinstance(
            getattr(self, "fp8_linear", None), CutlassFp8LinearKernel
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

        # TODO: init_fp8_linear_kernel should support activation_quant_key=None
        assert self.activation_quant_key is not None
        self.fp8_linear = init_fp8_linear_kernel(
            activation_quant_key=self.activation_quant_key,
            weight_quant_key=self.weight_quant_key,
            weight_shape=layer.weight.shape,
            input_dtype=self.input_dtype,
            out_dtype=self.out_dtype,
            module_name=self.__class__.__name__,
        )
        self.use_marlin = isinstance(self.fp8_linear, MarlinFp8LinearKernel)

    def process_weights_after_loading(self, layer: Module) -> None:
        if is_weights_pre_processed():
            if not self.supports_pre_processed_weights:
                raise RuntimeError(
                    "Online FP8 backend cannot use pre-processed weights"
                )
            layer.input_scale = None
            layer._already_called_process_weights_after_loading = True
            return

        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        layer.input_scale = None
        weight = self.get_weight_for_quantization(layer)
        amax = weight_amax(weight).reshape(1)
        amax = amax_for_tp_weight_quant(amax, _is_tp_sharded(layer))
        weight_scale = _fp8_scale(amax)
        qweight, _ = ops.scaled_fp8_quant(weight, scale=weight_scale)

        # Update layer with new values.
        replace_parameter(layer, "weight", qweight.t().data)
        # Transposed to (K, N); the param keeps its checkpoint dims.
        layer.processed_weight_dims = (0, 1)
        replace_parameter(layer, "weight_scale", weight_scale.data)

        self.fp8_linear.process_weights_after_loading(layer)
        self.release_requantization_source_weights(layer)

        # Prevent duplicate processing (e.g., during weight reload)
        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # if batch invariant mode is enabled, use BF16 dequant
        if envs.VLLM_BATCH_INVARIANT:
            if fp8_scaled_mm_is_batch_invariant(self.fp8_linear):
                return self.fp8_linear.apply_weights(layer, x, bias)

            weight_fp8 = layer.weight.to(torch.bfloat16)
            weight_scale = layer.weight_scale.to(torch.bfloat16)
            if weight_scale.numel() == 1:
                # Per-tensor: simple scalar multiplication
                weight_bf16 = weight_fp8 * weight_scale
            else:
                # Multiple scales (fused modules like QKV)
                if (
                    weight_scale.dim() == 1
                    and weight_scale.shape[0] == weight_fp8.shape[0]
                ):
                    # Per-row scaling
                    weight_bf16 = weight_fp8 * weight_scale.unsqueeze(1)
                else:
                    # Fallback
                    weight_bf16 = weight_fp8 * weight_scale
            return torch.nn.functional.linear(x, weight_bf16.t(), bias)

        return self.fp8_linear.apply_weights(layer, x, bias)


class Fp8PerBlockOnlineLinearMethod(OnlineLinearBase):
    """Online blockwise FP8 linear quantization.
    Loads fp16/bf16 weights and quantizes them per-block during loading."""

    activation_quant_key = kFp8Dynamic128Sym

    def __init__(self):
        super().__init__()
        self.weight_block_size = [128, 128]
        self.weight_quant_key = create_fp8_quant_key(
            static=True, group_shape=GroupShape(*self.weight_block_size)
        )

    @property
    def supports_pre_processed_weights(self) -> bool:  # type: ignore[override]
        return self.requantization_source is None and isinstance(
            getattr(self, "fp8_linear", None), CutlassFp8BlockLinearKernel
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        layer.weight_block_size = self.weight_block_size

        # TODO: init_fp8_linear_kernel should support activation_quant_key=None
        assert self.activation_quant_key is not None
        self.fp8_linear = init_fp8_linear_kernel(
            activation_quant_key=self.activation_quant_key,
            weight_quant_key=self.weight_quant_key,
            weight_shape=layer.weight.shape,
            input_dtype=self.input_dtype,
            out_dtype=self.out_dtype,
            module_name=self.__class__.__name__,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        if is_weights_pre_processed():
            if not self.supports_pre_processed_weights:
                raise RuntimeError(
                    "Online FP8 backend cannot use pre-processed weights"
                )
            layer.input_scale = None
            layer._already_called_process_weights_after_loading = True
            return

        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        layer.input_scale = None
        block_size = self.weight_block_size
        weight = self.get_weight_for_quantization(layer)

        qweight, weight_scale_inv = per_block_cast_to_fp8(
            weight, block_size=block_size, use_ue8m0=False
        )

        replace_parameter(layer, "weight", qweight.data)
        replace_parameter(layer, "weight_scale_inv", weight_scale_inv.data)

        if self.requantization_source is not None and hasattr(layer, "weight_scale"):
            del layer.weight_scale

        self.fp8_linear.process_weights_after_loading(layer)
        self.release_requantization_source_weights(layer)

        # Prevent duplicate processing (e.g., during weight reload)
        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.weight_block_size is not None

        # Note: batch invariance already handled in the function below
        return self.fp8_linear.apply_weights(
            layer,
            x,
            bias,
        )


class Fp8PtpcOnlineLinearMethod(OnlineLinearBase):
    """Online PTPC FP8 linear quantization.

    Per-output-channel weight scale + dynamic per-token activation scale. The
    layout matches the llmcompressor's FP8_DYNAMIC recipe, so accuracy
    is comparable but no pre-quantized checkpoint is required.

    `activation: null` requests weight-only (W8A16) instead: the weights are
    the same and the activations keep the model dtype.
    """

    weight_quant_key = kFp8StaticChannelSym
    activation_quant_key: QuantKey | None = kFp8DynamicTokenSym
    accepts_activation_override = True
    supports_lm_head = True

    def __init__(self, activation_quant_key: QuantKey | None = kFp8DynamicTokenSym):
        super().__init__()
        self.activation_quant_key = self.resolve_activation_quant_key(
            activation_quant_key, explicit=True
        )

    @classmethod
    def resolve_activation_quant_key(
        cls, activation_quant_key: QuantKey | None, explicit: bool
    ) -> QuantKey | None:
        key = super().resolve_activation_quant_key(activation_quant_key, explicit)
        if key not in (None, kFp8DynamicTokenSym):
            raise NotImplementedError(
                f"activation override for online {cls.__name__} supports only "
                f"{kFp8DynamicTokenSym} or null, got {key}"
            )
        return key

    @property
    def supports_pre_processed_weights(self) -> bool:  # type: ignore[override]
        return self.requantization_source is None and isinstance(
            getattr(self, "fp8_linear", None), CutlassFp8LinearKernel
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

        if self.activation_quant_key is not None:
            self.fp8_linear = init_fp8_linear_kernel(
                activation_quant_key=self.activation_quant_key,
                weight_quant_key=self.weight_quant_key,
                weight_shape=layer.weight.shape,
                input_dtype=self.input_dtype,
                out_dtype=self.out_dtype,
                module_name=self.__class__.__name__,
            )
            # PTPC requires per-token activation FP8; Marlin and Humming FP8
            # are W8A16 and would silently produce a weight-only fp8 model.
            if isinstance(
                self.fp8_linear,
                (MarlinFp8LinearKernel, HummingFp8LinearKernel),
            ):
                raise ValueError(
                    "FP8 PTPC online quant requires a kernel that honors "
                    "per-token activation quantization; "
                    f"{type(self.fp8_linear).__name__} is W8A16 weight-only. "
                    "Requires SM89+ for Cutlass FP8 or ROCm MI3xx "
                    "for rowwise scaled_mm."
                )
        else:
            # Weight-only (`activation: null`): the kernel table only holds
            # W8A16 kernels, so the activation key is a placeholder.
            self.fp8_linear = init_wfp8_a16_linear_kernel(
                weight_quant_key=self.weight_quant_key,
                activation_quant_key=kFp8DynamicTensorSym,
                weight_shape=layer.weight.shape,
                input_dtype=self.input_dtype,
                out_dtype=self.out_dtype,
                module_name=self.__class__.__name__,
            )
            # It would dequantize the fresh FP8 weight back to 16 bits.
            if isinstance(self.fp8_linear, TorchW8A16Fp8LinearKernel):
                raise ValueError(
                    "FP8 PTPC online weight-only quant is not supported on this "
                    "platform; use fp8_per_channel with FP8 activations (W8A8)."
                )

    def process_weights_after_loading(self, layer: Module) -> None:
        if is_weights_pre_processed():
            if not self.supports_pre_processed_weights:
                raise RuntimeError(
                    "Online FP8 backend cannot use pre-processed weights"
                )
            layer.input_scale = None
            expose_input_quant_key(layer, self.fp8_linear)
            layer._already_called_process_weights_after_loading = True
            return

        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        layer.input_scale = None
        weight = self.get_weight_for_quantization(layer)
        amax = weight_amax(weight, dim=-1, keepdim=True)
        amax = amax_for_tp_weight_quant(
            amax, _is_tp_sharded(layer, reduces_output_dim=False)
        )
        weight_scale = _fp8_channel_scale(amax)
        qweight = _fp8_quant_per_channel(weight, weight_scale)

        replace_parameter(layer, "weight", qweight.t())
        replace_parameter(layer, "weight_scale", weight_scale)

        self.fp8_linear.process_weights_after_loading(layer)
        expose_input_quant_key(layer, self.fp8_linear)
        self.release_requantization_source_weights(layer)

        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # if batch invariant mode is enabled dequant
        if (
            envs.VLLM_BATCH_INVARIANT
            and not fp8_scaled_mm_is_batch_invariant(self.fp8_linear)
            and not isinstance(x, QuantizedActivation)
        ):
            weight_dequant = (
                layer.weight.to(x.dtype) * layer.weight_scale.to(x.dtype).t()
            )
            return torch.nn.functional.linear(x, weight_dequant.t(), bias)

        return self.fp8_linear.apply_weights(layer, x, bias)


# ---------------------------------------------------------------------------
# Online FP8 MoE Methods
# ---------------------------------------------------------------------------


class _Fp8OnlineMoEBase(OnlineMoEMethodBase):
    """Shared base for online FP8 MoE methods. Loads fp16/bf16 checkpoint
    weights onto meta device and materializes them just-in-time."""

    # Declared here for mypy; actual values are set in __init__.
    fp8_backend: "Fp8MoeBackend"
    experts_cls: "type[mk.FusedMoEExperts] | None"
    weight_scale_name: str
    weight_block_size: list[int] | None
    per_act_token_quant: bool = False
    per_out_ch_quant: bool = False

    def __init__(
        self,
        *,
        weight_block_size: list[int] | None,
        moe: FusedMoEConfig,
        weight_key: "QuantKey | None" = None,
        activation_key: "QuantKey | None" = None,
        allow_vllm_cutlass: bool = False,
    ):
        super().__init__(moe)
        self.weight_block_size = weight_block_size
        self.block_quant: bool = self.weight_block_size is not None
        self.weight_scale_name = (
            "weight_scale_inv" if self.block_quant else "weight_scale"
        )

        # Subclasses may pass explicit kernel keys (PTPC needs channelwise +
        # per-token).
        if weight_key is None or activation_key is None:
            if self.block_quant:
                weight_key = kFp8Static128BlockSym
                activation_key = kFp8Dynamic128Sym
            else:
                weight_key = kFp8StaticTensorSym
                activation_key = kFp8DynamicTensorSym

        # Select Fp8 MoE backend
        self.fp8_backend, self.experts_cls = select_fp8_moe_backend(
            config=self.moe,
            weight_key=weight_key,
            activation_key=activation_key,
            allow_vllm_cutlass=allow_vllm_cutlass,
        )

    def _setup_kernel(
        self,
        layer: RoutedExperts,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> None:
        from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
            convert_to_fp8_moe_kernel_format,
            make_fp8_moe_kernel,
        )

        # Shuffle weights to runtime format.
        w13, w2, w13_scale, w2_scale = convert_to_fp8_moe_kernel_format(
            experts_cls=self.experts_cls,
            layer=layer,
            w13=w13,
            w2=w2,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
            w13_input_scale=w13_input_scale,
            w2_input_scale=w2_input_scale,
        )

        # Replace parameters with updated versions. Note that this helper
        # function ensures the replacement is compatible with RL weight reloads.
        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, f"w13_{self.weight_scale_name}", w13_scale)
        replace_parameter(layer, f"w2_{self.weight_scale_name}", w2_scale)

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        if self.moe_quant_config:
            assert self.experts_cls is not None
            self.moe_kernel = make_fp8_moe_kernel(
                moe_quant_config=self.moe_quant_config,
                moe_config=self.moe,
                fp8_backend=self.fp8_backend,
                experts_cls=self.experts_cls,
                routing_tables=layer._expert_routing_tables(),
            )
            self.moe_kernel.fused_experts.process_weights_after_loading(layer)
            self.moe_kernel.fused_experts.keep_constants(layer)

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> "FusedMoEQuantConfig":
        from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
            make_fp8_moe_quant_config,
        )

        w1_scale = getattr(layer, f"w13_{self.weight_scale_name}")
        w2_scale = getattr(layer, f"w2_{self.weight_scale_name}")
        a1_scale = layer.w13_input_scale
        a2_scale = layer.w2_input_scale

        return make_fp8_moe_quant_config(
            fp8_backend=self.fp8_backend,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            w1_bias=getattr(layer, "w13_bias", None),
            w2_bias=getattr(layer, "w2_bias", None),
            block_shape=self.weight_block_size,
            per_act_token_quant=self.per_act_token_quant,
            per_out_ch_quant=self.per_out_ch_quant,
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            layer=layer,
        )


class Fp8PerTensorOnlineMoEMethod(_Fp8OnlineMoEBase):
    """Online tensorwise FP8 MoE quantization.
    Loads fp16/bf16 weights and quantizes them per-tensor during loading."""

    def __init__(
        self,
        *,
        moe: FusedMoEConfig,
    ):
        # A per-tensor dynamic activation scale is the max over every token in
        # the batch, so a request's quantized expert inputs would depend on the
        # requests it is batched with.
        activation_key = (
            kFp8DynamicTokenSym if envs.VLLM_BATCH_INVARIANT else kFp8DynamicTensorSym
        )
        self.per_act_token_quant = activation_key == kFp8DynamicTokenSym
        super().__init__(
            weight_block_size=None,
            moe=moe,
            weight_key=kFp8StaticTensorSym,
            activation_key=activation_key,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        # TODO(@ksayers): inplace fp8 quant kernel, initialize scales with ones
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        w13_weight, w2_weight = self.get_weights_for_quantization(layer)

        # If checkpoint is fp16, quantize in place.
        fp8_dtype = current_platform.fp8_dtype()
        w13 = torch.empty_like(w13_weight, dtype=fp8_dtype)
        w2 = torch.empty_like(w2_weight, dtype=fp8_dtype)
        layer.w13_input_scale = None
        layer.w2_input_scale = None

        moe_tp_size = self.moe.tp_size
        w13_amax = weight_amax(w13_weight.flatten(1), dim=-1)
        w13_amax = amax_for_moe_weight_quant(w13_amax, moe_tp_size)
        w13_scale = _fp8_scale(w13_amax)
        w2_amax = weight_amax(w2_weight.flatten(1), dim=-1)
        w2_amax = amax_for_moe_weight_quant(w2_amax, moe_tp_size)
        w2_scale = _fp8_scale(w2_amax)

        for expert in range(layer.local_num_experts):
            w13[expert, :, :], _ = ops.scaled_fp8_quant(
                w13_weight[expert, :, :], scale=w13_scale[expert]
            )
            w2[expert, :, :], _ = ops.scaled_fp8_quant(
                w2_weight[expert, :, :], scale=w2_scale[expert]
            )

        # Shuffle weights to runtime format and setup kernel.
        self._setup_kernel(
            layer,
            w13,
            w2,
            w13_scale,
            w2_scale,
            w13_input_scale=layer.w13_input_scale,
            w2_input_scale=layer.w2_input_scale,
        )
        self.release_requantization_source_weights(layer)

        # Prevent duplicate processing (e.g., during weight reload)
        layer._already_called_process_weights_after_loading = True


class Fp8PerBlockOnlineMoEMethod(_Fp8OnlineMoEBase):
    """Online blockwise FP8 MoE quantization.
    Loads fp16/bf16 weights and quantizes them per-block during loading."""

    def __init__(
        self,
        *,
        moe: FusedMoEConfig,
    ):
        super().__init__(
            weight_block_size=[128, 128],
            moe=moe,
        )

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config,
    ) -> tuple[int, int]:
        hidden_size, intermediate_size_per_partition = super().maybe_roundup_sizes(
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            act_dtype=act_dtype,
            moe_parallel_config=moe_parallel_config,
        )
        assert self.weight_block_size is not None
        block_size = self.weight_block_size[0]
        return (
            round_up(hidden_size, block_size),
            round_up(intermediate_size_per_partition, block_size),
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        w13, w2, w13_scale, w2_scale = self._quantize_loaded_weights(layer)

        layer.weight_block_size = self.weight_block_size

        # Activation quantization is dynamic (including in re-quantization)
        layer.w13_input_scale = None
        layer.w2_input_scale = None

        # Shuffle weights to runtime format and setup kernel.
        self._setup_kernel(
            layer,
            w13,
            w2,
            w13_scale,
            w2_scale,
            w13_input_scale=None,
            w2_input_scale=None,
        )
        self.release_requantization_source_weights(layer)

        # Prevent duplicate processing (e.g., during weight reload)
        layer._already_called_process_weights_after_loading = True

    def _quantize_loaded_weights(
        self, layer: Module
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the block-FP8 `(w13, w2, w13_scale, w2_scale)` of the layer."""
        w13_weight, w2_weight = self.get_weights_for_quantization(layer)
        self._zero_padding(layer, w13_weight, w2_weight)

        fp8_dtype = current_platform.fp8_dtype()
        w13 = torch.empty_like(w13_weight, dtype=fp8_dtype)
        w2 = torch.empty_like(w2_weight, dtype=fp8_dtype)

        block_size = self.weight_block_size
        assert block_size is not None
        block_n, block_k = block_size

        # Create block-shaped scales (computed here rather than in
        # create_weights because online quant doesn't need them until now).
        num_experts = layer.local_num_experts
        _, w13_out, w13_in = w13_weight.shape
        _, w2_out, w2_in = w2_weight.shape

        w13_scale = torch.ones(
            num_experts,
            (w13_out + block_n - 1) // block_n,
            (w13_in + block_k - 1) // block_k,
            dtype=torch.float32,
            device=w13.device,
        )
        w2_scale = torch.ones(
            num_experts,
            (w2_out + block_n - 1) // block_n,
            (w2_in + block_k - 1) // block_k,
            dtype=torch.float32,
            device=w2.device,
        )

        # Weights stored with power-of-two (E8M0) scales keep their values with
        # power-of-two block scales. Fused shared experts come last and may be
        # stored in another format than the routed experts.
        shared_loader = getattr(layer, "shared_expert_online_loader", None)
        pow2_routed = (
            getattr(self.requantization_source, "weight_quant_key", None)
            in _POW2_SCALE_KEYS
        )
        pow2_shared = (
            shared_loader is not None and shared_loader.stored_key in _POW2_SCALE_KEYS
        )
        # Requantized layers with fused shared experts always have the loader.
        num_shared = shared_loader.num_fused_shared_experts if shared_loader else 0
        num_routed = num_experts - num_shared
        rounded = torch.zeros((), dtype=torch.int64, device=w13.device)
        num_pow2_experts = 0
        for expert in range(num_experts):
            if not (pow2_routed if expert < num_routed else pow2_shared):
                w13[expert], w13_scale[expert] = per_block_cast_to_fp8(
                    w13_weight[expert], block_size=block_size, use_ue8m0=False
                )
                w2[expert], w2_scale[expert] = per_block_cast_to_fp8(
                    w2_weight[expert], block_size=block_size, use_ue8m0=False
                )
                continue
            w13[expert], w13_scale[expert], w13_rounded = _per_block_cast_to_fp8_pow2(
                w13_weight[expert], block_size
            )
            w2[expert], w2_scale[expert], w2_rounded = _per_block_cast_to_fp8_pow2(
                w2_weight[expert], block_size
            )
            rounded += w13_rounded + w2_rounded
            num_pow2_experts += 1
        if num_rounded := int(rounded):
            logger.warning_once(
                "Block-FP8 requantization rounded %d of %d expert weights stored "
                "with power-of-two scales: within a %dx%d block, their scales span "
                "more than FP8 holds with one power-of-two scale. These weights "
                "lose precision as with any block-FP8 scale; the others are exact.",
                num_rounded,
                # Weights of these experts, without the zero padding of the shard.
                num_pow2_experts
                * (self.moe.w13_num_shards + 1)
                * layer.moe_config.hidden_dim_unpadded
                * layer.moe_config.intermediate_size_per_partition_unpadded,
                *block_size,
                scope="process",
            )
        return w13, w2, w13_scale, w2_scale


class Fp8PtpcOnlineMoEMethod(_Fp8OnlineMoEBase):
    """Online PTPC FP8 MoE quantization.

    Quantizes each expert's weights per output channel during loading.
    Activations are quantized dynamically per token at runtime.
    """

    per_act_token_quant: bool = True
    per_out_ch_quant: bool = True

    def __init__(
        self,
        *,
        moe: FusedMoEConfig,
    ):
        from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend

        super().__init__(
            weight_block_size=None,
            moe=moe,
            weight_key=kFp8StaticChannelSym,
            activation_key=kFp8DynamicTokenSym,
            allow_vllm_cutlass=True,
        )
        # Reject backends whose make_fp8_moe_quant_config branch silently
        # drops per_act_token_quant / per_out_ch_quant or collapses scales:
        # MARLIN / CPU route through fp8_w8a16_moe_quant_config, CPU_W8A8
        # ignores both flags, and FLASHINFER_* fold scales into a per-tensor
        # alpha (oracle/fp8.py).
        if self.fp8_backend in (
            Fp8MoeBackend.MARLIN,
            Fp8MoeBackend.CPU,
            Fp8MoeBackend.CPU_W8A8,
            Fp8MoeBackend.FLASHINFER_CUTLASS,
            Fp8MoeBackend.FLASHINFER_TRTLLM,
        ):
            raise ValueError(
                f"FP8 PTPC online MoE quant is not supported with the "
                f"{self.fp8_backend.value} backend, which does not implement "
                "per-output-channel weight scales."
            )

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        w13_weight, w2_weight = self.get_weights_for_quantization(layer)

        fp8_dtype = current_platform.fp8_dtype()
        w13 = torch.empty_like(w13_weight, dtype=fp8_dtype)
        w2 = torch.empty_like(w2_weight, dtype=fp8_dtype)
        layer.w13_input_scale = None
        layer.w2_input_scale = None

        use_torch_w13_quant = False
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx942

            use_torch_w13_quant = on_gfx942()

        if use_torch_w13_quant:
            # dynamic_per_token_scaled_fp8_quant can hard-crash on gfx942.
            w13_amax = weight_amax(w13_weight, dim=-1, keepdim=True)
            w13_scale = _fp8_channel_scale(w13_amax)
        else:
            # Scale's leading dim is taken from the fp8 weight tensor by
            # construction, so it cannot drift from the weight's expert count
            # under EP / padded MoE.
            n_w13 = w13_weight.shape[1]
            w13_scale = torch.ones(
                w13.shape[0], n_w13, 1, device=w13.device, dtype=torch.float32
            )

        w2_amax = weight_amax(w2_weight, dim=-1, keepdim=True)
        w2_amax = amax_for_moe_weight_quant(w2_amax, self.moe.tp_size)
        w2_scale = _fp8_channel_scale(w2_amax)

        for expert in range(layer.local_num_experts):
            if use_torch_w13_quant:
                w13[expert] = _fp8_quant_per_channel(
                    w13_weight[expert], w13_scale[expert]
                )
            else:
                w13[expert], w13_scale[expert] = ops.scaled_fp8_quant(
                    w13_weight[expert],
                    scale=None,
                    use_per_token_if_dynamic=True,
                )
            w2[expert] = _fp8_quant_per_channel(w2_weight[expert], w2_scale[expert])

        self._setup_kernel(
            layer,
            w13,
            w2,
            w13_scale,
            w2_scale,
            w13_input_scale=None,
            w2_input_scale=None,
        )
        self.release_requantization_source_weights(layer)

        layer._already_called_process_weights_after_loading = True
