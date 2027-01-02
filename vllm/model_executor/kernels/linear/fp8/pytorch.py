# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch

from vllm.config import CompilationMode, get_current_vllm_config
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

from .base import (
    Fp8LinearKernel,
    Fp8LinearLayerConfig,
)
from .block_base import Fp8BlockLinearKernel


def _get_num_tokens(output_shape: list) -> int:
    # torch._scaled_mm works with 2D tensors, so input tensors are
    # flattened if they are 3D. If output_shape is 3D, num_tokens is
    # the product of all dims except the last (hidden dim).
    return math.prod(output_shape[:-1])


def _rocm_torch_fp8_scaled_mm_supported() -> bool:
    from vllm.platforms.rocm import (
        on_gfx12x,
        on_gfx117x,
        on_gfx942,
        on_gfx950,
        on_gfx1250,
    )

    return on_gfx942() or on_gfx950() or on_gfx117x() or on_gfx12x() or on_gfx1250()


def _supports_torch_fp8_scaled_mm() -> bool:
    if current_platform.is_cpu():
        return True
    if current_platform.is_xpu():
        return True
    if not current_platform.is_cuda_alike():
        return False

    # TODO: Use torch.cuda.is_scaled_mm_supported once it is in the supported
    # PyTorch baseline.
    if current_platform.is_rocm():
        return _rocm_torch_fp8_scaled_mm_supported()
    return current_platform.supports_fp8()


class TorchFp8LinearKernel(Fp8LinearKernel):
    """Base class for FP8 linear kernels using Torch.
    Each subclass represents a kernel variant for
    specific device capabilities and torch versions.
    """

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if _supports_torch_fp8_scaled_mm():
            return True, None

        return False, "requires a platform with torch FP8 scaled-MM support."

    def get_output_padding(self) -> int | None:
        # Note: we pad the input because torch._scaled_mm is more performant
        # for matrices with batch dimension > 16.
        # This could change in the future.
        # We also don't pad when using torch.compile,
        # as it breaks with dynamic shapes.
        #
        # The perf gain is still relevant as of 16/1/2026
        # torch version == 2.9.0. More details in the link below:
        # https://github.com/vllm-project/vllm/issues/32269
        vllm_config = get_current_vllm_config().compilation_config
        pad_output = vllm_config.mode < CompilationMode.VLLM_COMPILE
        return 17 if pad_output else None


class PerTensorTorchFp8LinearKernel(TorchFp8LinearKernel):
    backend = "torch"

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        per_tensor_activation_scales = (
            c.activation_quant_key.scale.group_shape.is_per_tensor()
        )
        per_tensor_weight_scales = c.weight_quant_key.scale.group_shape.is_per_tensor()

        if not (per_tensor_activation_scales and per_tensor_weight_scales):
            return False, "requires per tensor activation and weight scales."
        return True, None

    def input_quant_key(self) -> QuantKey | None:
        if self.config.activation_quant_key == kFp8StaticTensorSym:
            return kFp8StaticTensorSym
        return None

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        # torch._scaled_mm under torch.compile does not support 0-D scales
        if As.dim() == 0:
            As = As.view(1)
        if Bs.dim() == 0:
            Bs = Bs.view(1)

        output = torch._scaled_mm(
            A, B, out_dtype=out_dtype, scale_a=As, scale_b=Bs, bias=bias
        )
        # A fix for discrepancy in scaled_mm which returns tuple
        # for torch < 2.5 and a single value in torch >= 2.5
        if type(output) is tuple and len(output) == 2:
            output = output[0]

        num_tokens = _get_num_tokens(output_shape)
        return torch.narrow(output, 0, 0, num_tokens).view(*output_shape)


class RowWiseTorchFp8LinearKernel(TorchFp8LinearKernel):
    backend = "torch"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (current_platform.is_rocm() or current_platform.is_xpu()):
            return False, "requires ROCm or XPU."

        if not _supports_torch_fp8_scaled_mm():
            return False, "requires platform with torch FP8 scaled-MM support."

        return True, None

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        per_tensor_activation_scales = (
            c.activation_quant_key.scale.group_shape.is_per_tensor()
        )
        per_tensor_weight_scales = c.weight_quant_key.scale.group_shape.is_per_tensor()

        if c.out_dtype == torch.float16 and current_platform.is_rocm():
            # hipblaslt rowwise _scaled_mm only supports BFloat16
            return False, "supports BFloat16 output data type only on ROCm."

        if per_tensor_activation_scales or per_tensor_weight_scales:
            return False, "cannot be used with per tensor activation and weight scales."

        return True, None

    def input_quant_key(self) -> QuantKey | None:
        if self.config.activation_quant_key == kFp8DynamicTokenSym:
            return kFp8DynamicTokenSym
        return None

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        #  Note:
        #  Validated on ROCm (hipBLASLt) and XPU (oneDNN).
        #  fp8 rowwise scaling in torch._scaled_mm is introduced in
        #  https://github.com/pytorch/pytorch/pull/144432 using
        #  hipBLASLt and ROCm 6.3, which only exists in torch 2.7 and above.
        #
        #  For CUDA platform please validate if the torch._scaled_mm supports
        #  rowwise scaled GEMM before using it

        # torch._scaled_mm rowwise requires scale_a = (m, 1), scale_b = (1, n).
        # CompressedTensors stores weight_scale as (n, 1), so `.t()` yields (1, n).
        # ModelOpt FP8_PER_CHANNEL_PER_TOKEN stores it as 1-D (n,); reshape to
        # (1, n) so both paths satisfy the rowwise contract.
        scale_b = Bs.view(1, -1) if Bs.dim() == 1 else Bs.t()
        if As.dim() == 1:
            As = As.view(-1, 1)

        # Fused GEMM_DQ Rowwise GEMM
        output = torch._scaled_mm(
            A,
            B,
            out_dtype=out_dtype,
            scale_a=As,
            scale_b=scale_b,
            bias=bias,
        )

        num_tokens = _get_num_tokens(output_shape)
        return torch.narrow(output, 0, 0, num_tokens).view(*output_shape)


class ChannelWiseTorchFp8LinearKernel(TorchFp8LinearKernel):
    backend = "torch"

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        per_tensor_activation_scales = (
            c.activation_quant_key.scale.group_shape.is_per_tensor()
        )
        per_tensor_weight_scales = c.weight_quant_key.scale.group_shape.is_per_tensor()

        if per_tensor_activation_scales and per_tensor_weight_scales:
            return False, "cannot be used with per tensor activation and weight scales."

        return True, None

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        # Use unfused DQ due to limitations with scaled_mm

        # Symmetric quantized GEMM by definition computes the following:
        #   C = (s_x * X) (s_w * W) + bias
        # This is equivalent to dequantizing the weights and activations
        # before applying a GEMM.
        #
        # In order to compute quantized operands, a quantized kernel
        # will rewrite the above like so:
        #   C = s_w * s_x * (X * W) + bias
        #
        # For the scaled_mm fallback case, we break this down, since it
        # does not support s_w being a vector.

        # Input scaling factors are no longer optional in _scaled_mm starting
        # from pytorch 2.5. Allocating a dummy tensor to pass as scales
        dummy_tensor = torch.ones(1, dtype=torch.float32, device=A.device)

        # GEMM
        # This computes C = (X * W).
        # Output in fp32 to allow subsequent ops to happen in-place
        output = torch._scaled_mm(
            A,
            B,
            scale_a=dummy_tensor,
            scale_b=dummy_tensor,
            out_dtype=torch.float32,
        )
        # A fix for discrepancy in scaled_mm which returns tuple
        # for torch < 2.5 and a single value in torch >= 2.5
        if type(output) is tuple and len(output) == 2:
            output = output[0]

        # Unpad (undo num_token_padding)
        num_tokens = _get_num_tokens(output_shape)
        output = torch.narrow(output, 0, 0, num_tokens)
        x_scale = torch.narrow(As, 0, 0, num_tokens)

        # DQ
        # C = sw * sx * (X * W) + bias
        output = output * x_scale * Bs.t()
        if bias is not None:
            output = output + bias
        return output.to(out_dtype).view(*output_shape)


_FP8_WEIGHT_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2)


class TorchW8A16Fp8LinearKernel(Fp8LinearKernel):
    """FP8 weight-only checkpoint fallback: dequantizes the weight once after
    loading and runs a plain GEMM in the activation dtype. It keeps the
    accuracy of the checkpoint, but the weight takes 16-bit memory."""

    backend = "torch"

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        key = config.weight_quant_key
        if key not in (kFp8StaticChannelSym, kFp8StaticTensorSym):
            return False, "supports only per-channel and per-tensor weight scales."
        if key.dtype not in _FP8_WEIGHT_DTYPES:
            return False, f"does not support {key.dtype} weights."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Callers pass the weight in (K, N) layout with per-output-channel
        # scales; per-tensor scales are expanded to channels beforehand.
        n, k = self.config.weight_shape
        weight = layer.weight
        assert weight.dtype in _FP8_WEIGHT_DTYPES, weight.dtype
        assert getattr(layer, "processed_weight_dims", None) == (0, 1)
        assert weight.shape == (k, n), (weight.shape, (k, n))
        assert layer.weight_scale.numel() == n, layer.weight_scale.shape
        weight = weight.to(torch.float32) * layer.weight_scale.view(1, n)
        replace_parameter(
            layer, "weight", weight.to(self.config.input_dtype).t().contiguous()
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.nn.functional.linear(x, layer.weight, bias)

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        raise NotImplementedError("apply_weights does not quantize activations.")


class BlockWiseTorchFp8LinearKernel(Fp8BlockLinearKernel):
    """FP8 block-scaled linear kernel using `torch._scaled_mm`.

    Implements the block-scaled path of `torch._scaled_mm`, which
    dispatches on the shapes of the scale tensors. For `A = [M, K]` and
    `B = [K, N]` (both fp8) the op's block path requires, with float32
    scales:
      * 1x128 activation: `scale_a = [M, ceil(K / 128)]`
      * 128x128 weight:   `scale_b = [ceil(K / 128), ceil(N / 128)]`
    """

    backend = "torch"

    def __init__(self, config: Fp8LinearLayerConfig) -> None:
        super().__init__(config)
        act_scale_descriptor = config.activation_quant_key.scale
        self.quant_fp8 = QuantFP8(
            static=act_scale_descriptor.static,
            group_shape=act_scale_descriptor.group_shape,
            num_token_padding=self.get_output_padding(),
            use_ue8m0=config.activation_scale_ue8m0,
            column_major_scales=current_platform.is_cuda_alike(),
        )

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
            return False, "requires CUDA, ROCm or XPU."
        # torch._scaled_mm DeepSeek-style (1x128, 128x128) block scaling is
        # only implemented for SM90 (Hopper) on NVIDIA CUDA. See PyTorch's
        # _check_deepseek_support():
        # https://github.com/pytorch/pytorch/blob/33812ece06e2b0d597f73fbe41de03a83f9109f9/aten/src/ATen/native/cuda/ScaledBlas.cpp#L804-L820
        if current_platform.is_cuda():
            is_sm90 = (
                compute_capability == 90
                if compute_capability is not None
                else current_platform.is_device_capability(90)
            )
            if not is_sm90:
                return (
                    False,
                    (
                        "DeepSeek-style (1x128, 128x128) block scaling on CUDA "
                        "requires compute capability 90 (Hopper)."
                    ),
                )
        return True, None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason

        act_group_shape = config.activation_quant_key.scale.group_shape
        if act_group_shape != GroupShape(1, 128):
            return (
                False,
                "requires 1x128 activation quantization.",
            )
        weight_group_shape = config.weight_quant_key.scale.group_shape
        if weight_group_shape != GroupShape(128, 128):
            return (
                False,
                "requires 128x128 block weight quantization.",
            )
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        if not current_platform.is_cuda():
            return
        # cuBLASLt needs 16-byte aligned columns in both scales, and
        # torch._scaled_mm only takes packed ones, so pad K to 4 blocks.
        params = self._get_layer_params(layer)
        weight, scale = params.weight.data, params.block_scale.data
        N, K = weight.shape
        K_padded = round_up(K, 4 * 128)
        if K_padded == K:
            return
        weight_padded = weight.new_zeros((N, K_padded))
        weight_padded[:, :K] = weight
        scale_padded = scale.new_ones((scale.shape[0], K_padded // 128))
        scale_padded[:, : scale.shape[1]] = scale
        replace_parameter(layer, params.WEIGHT, weight_padded)
        replace_parameter(layer, params.block_scale_attr, scale_padded)

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        M, K = A.shape
        if current_platform.is_cuda():
            # Likewise pad M to a multiple of 4, and K to the weight. Always add
            # rows: compiled at an aligned M, `[:M]` would be kept as a no-op.
            M_padded = (M // 4 + 1) * 4
            A_padded = A.new_zeros((M_padded, B.shape[1]))
            A_padded[:M, :K] = A
            As_padded = As.new_ones((Bs.shape[1], M_padded)).t()
            As_padded[:M, : As.shape[1]] = As
            A, As = A_padded, As_padded

        output = torch._scaled_mm(
            A,
            B.t(),
            scale_a=As,
            scale_b=Bs.t(),
            out_dtype=self.config.out_dtype,
        )
        if type(output) is tuple and len(output) == 2:
            output = output[0]
        return output[:M]
