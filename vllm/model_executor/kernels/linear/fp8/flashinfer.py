# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from typing import ClassVar

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_gemm import (
    can_use_skinny_fp8_gemm,
    shape_dynamic_skinny_fp8_gemm,
)
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
    SKINNY_FP8_MAX_TOKENS,
    get_skinny_fp8_gemm_plan,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    flashinfer_fp8_blockscale_gemm,
    flashinfer_gemm_fp8_nt_groupwise,
    flashinfer_scaled_fp8_mm,
    has_flashinfer,
    is_flashinfer_fp8_blockscale_gemm_supported,
    should_use_flashinfer_for_blockscale_fp8_gemm,
)
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from .base import (
    Fp8LinearKernel,
    Fp8LinearLayerConfig,
)
from .block_base import (
    Fp8BlockDynamicLinearKernel,
    Fp8BlockLinearKernel,
)
from .cutlass import CutlassFp8BlockLinearKernel
from .deep_gemm import DeepGemmFp8BlockLinearKernel, fp8_gemm_nt


class FlashInferFp8LinearKernel(Fp8LinearKernel):
    backend = "flashinfer_cutlass"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "requires CUDA."

        if not has_flashinfer():
            return False, "requires FlashInfer to be installed."

        if compute_capability is not None and compute_capability < 100:
            return False, "requires compute capability 100 and above."

        return True, None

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
        return flashinfer_scaled_fp8_mm(
            A, B, out_dtype=out_dtype, scale_a=As, scale_b=Bs, bias=bias
        )


class FlashInferFp8BlockLinearKernel(Fp8BlockLinearKernel):
    # FlashInfer accepts BF16 input and handles FP8 conversion internally.
    apply_input_quant: ClassVar[bool] = False

    def __init__(self, config: Fp8LinearLayerConfig) -> None:
        super().__init__(config)

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason

        act_quant_desc = config.activation_quant_key.scale
        if act_quant_desc.group_shape != GroupShape(1, 128):
            return (
                False,
                (
                    "Supports only dynamic per token group activation "
                    "quantization with group_shape=(1,128)."
                ),
            )

        if not should_use_flashinfer_for_blockscale_fp8_gemm(
            is_flashinfer_fp8_blockscale_gemm_supported(),
            config.out_dtype,
            config.input_dtype,
            config.weight_quant_key.dtype,
            config.weight_shape,
        ):
            return (
                False,
                "The provided metadata is not supported.",
            )

        return True, None

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_cuda():
            return False, "only cuda devices are supported."

        if not is_flashinfer_fp8_blockscale_gemm_supported():
            return False, "FlashInfer block-scale FP8 GEMM is not available."

        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        # A is BF16 — FlashInfer handles FP8 conversion internally.
        # As is a placeholder (apply_input_quant=False) and is not used here.
        return _flashinfer_fp8_blockscale_gemm_op(
            A,  # BF16 input
            B,  # FP8 weight
            Bs,  # Weight scales
        )


class FlashInferFp8DeepGemmDynamicBlockLinearKernel(Fp8BlockDynamicLinearKernel):
    """Conditional FlashInfer / DeepGEMM FP8 block-scaled GEMM.

    Dispatches between three kernels based on input batch size:
    - A few tokens with a measured plan for the weight shape
      (``SKINNY_FP8_GEMM_PLANS_BY_CAPABILITY``): the W8A16 skinny GEMM on the
      BF16 input, no activation quantization.
    - Other small batches (M < 32): FlashInfer's swapAB trick for better
      utilisation.
    - Large batches (M >= 32): DeepGEMM for peak throughput.

    apply_input_quant is False because FlashInfer accepts BF16 input and
    handles FP8 conversion internally.  The DeepGEMM branch therefore
    quantises BF16→FP8 inside apply_mm via a closure before dispatching to
    the DeepGEMM kernel — keeping both branches compatible with the single
    BF16 tensor operand list passed by torch.cond.
    """

    backend = "flashinfer_cutlass"

    base_type: ClassVar[type[FlashInferFp8BlockLinearKernel]] = (
        FlashInferFp8BlockLinearKernel
    )
    fallback_type: ClassVar[type[DeepGemmFp8BlockLinearKernel]] = (
        DeepGemmFp8BlockLinearKernel
    )
    apply_input_quant: ClassVar[bool] = False

    def __init__(self, config: Fp8LinearLayerConfig):
        super().__init__(config)
        self.base: FlashInferFp8BlockLinearKernel
        self.fallback: DeepGemmFp8BlockLinearKernel

    def process_weights_after_loading(self, layer: torch.nn.Module):
        # DeepGEMM need post-processing; both kernels share the same
        # parameter tensor layout so processing once is sufficient.
        self.fallback.process_weights_after_loading(layer)
        self._request_skinny_fp8_warmup(layer)

    def _request_skinny_fp8_warmup(self, layer: torch.nn.Module) -> None:
        # Compile the measured skinny GEMM configs for this weight shape
        # before CUDA graph capture (see _skinny_fp8_config).
        if envs.VLLM_BATCH_INVARIANT or self.weight_group_shape.col != 128:
            return
        weight = self.fallback._get_layer_params(layer).weight
        if weight.dim() != 2:
            return
        plan = get_skinny_fp8_gemm_plan(*weight.shape)
        if plan:
            shape_dynamic_skinny_fp8_gemm.request_warmup_configs(plan.values())

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        group_size = self.weight_group_shape.col
        use_deep_gemm_e8m0 = self.fallback.use_deep_gemm_e8m0

        return _dynamic_flashinfer_deepgemm_blockscale_gemm_op(
            A, B, Bs, group_size, use_deep_gemm_e8m0
        )


def _flashinfer_fp8_blockscale_gemm_impl(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    # The sm90 binding takes only a data pointer and assumes packed rows, so a
    # strided input (e.g. a column slice) misreads every row after the first.
    return flashinfer_fp8_blockscale_gemm(
        input=input.contiguous(),
        weight=weight,
        weight_scale=weight_scale,
        out_dtype=torch.bfloat16,
    )


def _flashinfer_fp8_blockscale_gemm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Required fake/meta implementation for torch.compile graph tracing."""
    return torch.empty(
        input.shape[0], weight.shape[0], dtype=torch.bfloat16, device=input.device
    )


direct_register_custom_op(
    "flashinfer_fp8_blockscale_gemm",
    _flashinfer_fp8_blockscale_gemm_impl,
    fake_impl=_flashinfer_fp8_blockscale_gemm_fake,
)
_flashinfer_fp8_blockscale_gemm_op = eager_bypass_custom_op(
    "flashinfer_fp8_blockscale_gemm", _flashinfer_fp8_blockscale_gemm_impl
)


def _skinny_fp8_config(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
):
    """The measured skinny GEMM config for this call, or None.

    Cheap rejection first: this runs on every call of the op, including
    prefills, where the token count alone rules the kernel out.
    """
    if (
        input.dim() != 2
        or input.shape[0] > SKINNY_FP8_MAX_TOKENS
        or group_size != 128
        or weight.dim() != 2
    ):
        return None
    plan = get_skinny_fp8_gemm_plan(*weight.shape)
    config = None if plan is None else plan.get(input.shape[0])
    if config is None or not can_use_skinny_fp8_gemm(
        input, weight, weight_scale, config
    ):
        return None
    return config


def _dynamic_flashinfer_deepgemm_blockscale_gemm_impl(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
    use_deep_gemm_e8m0: bool,
) -> torch.Tensor:
    """Conditional FlashInfer FP8 blockscale GEMM with batch-size-dependent selection.

    This function switches between optimized kernels based on the input batch size:
    - For a few tokens with a measured plan for the weight shape: the W8A16
      skinny GEMM (BF16 input, FP8 weight, no activation quantization).
    - For other small batches (M < 32): Uses FlashInfer's DeepGEMM swapAB optimization.
    - For larger batches (M >= 32): Uses the official DeepGEMM kernel.

    The conditional logic must use torch.cond() instead of a simple if-else statement
    to maintain compatibility with torch.compile graph compilation.

    This batch-size-dependent selection is essential for maintaining model accuracy.
    Benchmarks on GSM8K show a significant accuracy gap (88% vs 95%) for DeepSeek-V3.1
    when using FlashInfer's DeepGEMM on M>=32. The M < 32 strategy fixes the accuracy
    drop.

    Args:
        input: Input tensor of shape (batch_size, input_dim) in FP8 format
        weight: Weight tensor of shape (output_dim, input_dim) in FP8 format
        weight_scale: Scale factors for weight quantization (per-group)
        group_size: Quantization group size for the weight tensor
        use_deep_gemm_e8m0: Whether to use the E8M0 format in DeepGEMM quantization

    Returns:
        Output tensor of shape (batch_size, output_dim) in bfloat16 format

    """

    def run_flashinfer_deepgemm_swapAB(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        # Packed rows required, see _flashinfer_fp8_blockscale_gemm_impl.
        return flashinfer_fp8_blockscale_gemm(
            input=input.contiguous(),
            weight=weight,
            weight_scale=weight_scale,
            out_dtype=torch.bfloat16,
        )

    def run_deepgemm(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        q_input, input_scale = per_token_group_quant_fp8(
            input,
            group_size=group_size,
            column_major_scales=True,
            use_ue8m0=use_deep_gemm_e8m0,
        )
        output = torch.empty(
            (q_input.shape[0], weight.shape[0]),
            dtype=torch.bfloat16,
            device=q_input.device,
        )
        fp8_gemm_nt(
            (q_input, input_scale),
            (weight, weight_scale),
            output,
            is_deep_gemm_e8m0_used=use_deep_gemm_e8m0,
        )
        return output

    if envs.VLLM_BATCH_INVARIANT:
        return run_deepgemm(input, weight, weight_scale)

    # A few tokens: W8A16 skinny GEMM on the BF16 input where a measured plan
    # exists for this weight shape and token count. The op runs eagerly, so
    # the token count is the runtime value. This path skips the activation
    # quantization, so its output differs from the W8A8 kernels at the
    # rounding level (closer to the dequantized weights); VLLM_BATCH_INVARIANT
    # disables it above.
    skinny_config = _skinny_fp8_config(input, weight, weight_scale, group_size)
    if skinny_config is not None:
        return shape_dynamic_skinny_fp8_gemm(input, weight, weight_scale, skinny_config)

    condition = input.shape[0] < 32

    # PyTorch's torch.compile cannot handle input-dependent control flow in standard
    # Python conditionals. torch.cond() explicitly registers both code paths in the
    # computation graph, allowing torch.compile to capture both branches.
    # without torch.cond, the M < 32 condition won't be able to be captured by torch
    # compile
    return torch.cond(
        condition,
        run_flashinfer_deepgemm_swapAB,
        run_deepgemm,
        (input, weight, weight_scale),
    )


def _dynamic_flashinfer_deepgemm_blockscale_gemm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
    use_deep_gemm_e8m0: bool,
) -> torch.Tensor:
    """Required fake/meta implementation for torch.compile graph tracing."""
    return torch.empty(
        input.shape[0], weight.shape[0], dtype=torch.bfloat16, device=input.device
    )


direct_register_custom_op(
    "dynamic_flashinfer_deepgemm_blockscale_gemm",
    _dynamic_flashinfer_deepgemm_blockscale_gemm_impl,
    fake_impl=_dynamic_flashinfer_deepgemm_blockscale_gemm_fake,
)
_dynamic_flashinfer_deepgemm_blockscale_gemm_op = eager_bypass_custom_op(
    "dynamic_flashinfer_deepgemm_blockscale_gemm",
    _dynamic_flashinfer_deepgemm_blockscale_gemm_impl,
)


class FlashInferTrtllmFp8BlockLinearKernel(CutlassFp8BlockLinearKernel):
    """CUTLASS block-FP8 GEMM that runs a planned skinny or TRT-LLM GEMM for small M."""

    backend = "flashinfer_trtllm"

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not (
            current_platform.is_cuda()
            and (
                current_platform.is_device_capability(100)
                or current_platform.is_device_capability(103)
            )
        ):
            return False, "requires SM100 or SM103"
        if not has_flashinfer():
            return False, "requires FlashInfer"
        return super().is_supported(compute_capability)

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason
        if config.out_dtype != torch.bfloat16:
            return False, "Supports only BF16 output."
        if config.weight_quant_key.scale.group_shape != GroupShape(128, 128):
            return False, "Supports only 128x128 weight blocks."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module):
        super().process_weights_after_loading(layer)
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm import (
            get_skinny_fp8_block_gemm_plan,
            shape_dynamic_skinny_fp8_block_gemm,
        )

        if plan := get_skinny_fp8_block_gemm_plan(*self.config.weight_shape):
            # Compiled during JIT warm-up, before CUDA graph capture.
            shape_dynamic_skinny_fp8_block_gemm.register_warmup(tuple(plan.values()))

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        return _trtllm_cutlass_fp8_block_gemm_op(A, B, As, Bs)


def _trtllm_cutlass_fp8_block_gemm_impl(
    A: torch.Tensor, B: torch.Tensor, As: torch.Tensor, Bs: torch.Tensor
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm import (
        get_skinny_fp8_block_gemm_plan,
        shape_dynamic_skinny_fp8_block_gemm,
    )

    m, k = A.shape
    n = B.shape[0]
    config = (get_skinny_fp8_block_gemm_plan(n, k) or {}).get(m)
    if config and (m == 1 or As.stride(0) == 1) and Bs.is_contiguous():
        return shape_dynamic_skinny_fp8_block_gemm(A, As, B, Bs, config)
    # TRT-LLM has no config for K % 256 != 0. On SM100 it is 1.03-1.54x faster than
    # CUTLASS for m * n <= 2^18 and 1-4% slower at K >= 7168 with 6144 <= N <= 8192.
    if (
        m > 0
        and m * n <= 1 << 18
        and k % 256 == 0
        and not (k >= 7168 and 6144 <= n <= 8192)
        and (m == 1 or As.stride(0) == 1)
        and Bs.is_contiguous()
    ):
        return flashinfer_gemm_fp8_nt_groupwise(
            A, B, As, Bs.T, out_dtype=torch.bfloat16, backend="trtllm"
        )
    return ops.cutlass_scaled_mm(
        A, B.T, out_dtype=torch.bfloat16, scale_a=As, scale_b=Bs.T
    )


def _trtllm_cutlass_fp8_block_gemm_fake(
    A: torch.Tensor, B: torch.Tensor, As: torch.Tensor, Bs: torch.Tensor
) -> torch.Tensor:
    return A.new_empty((A.shape[0], B.shape[0]), dtype=torch.bfloat16)


direct_register_custom_op(
    "trtllm_cutlass_fp8_block_gemm",
    _trtllm_cutlass_fp8_block_gemm_impl,
    fake_impl=_trtllm_cutlass_fp8_block_gemm_fake,
)
_trtllm_cutlass_fp8_block_gemm_op = eager_bypass_custom_op(
    "trtllm_cutlass_fp8_block_gemm", _trtllm_cutlass_fp8_block_gemm_impl
)
