# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from typing import ClassVar

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm import (
    shape_dynamic_skinny_fp8_block_gemm,
)
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm_plans import (
    get_skinny_fp8_block_gemm_plan,
)
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    flashinfer_fp8_blockscale_gemm,
    flashinfer_gemm_fp8_nt_groupwise,
    flashinfer_scaled_fp8_mm,
    has_flashinfer,
    has_flashinfer_trtllm_fp8_groupwise_gemm,
    is_flashinfer_fp8_blockscale_gemm_supported,
    should_use_flashinfer_for_blockscale_fp8_gemm,
)
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from .BlockScaledMMLinearKernel import (
    Fp8BlockScaledDynamicMMLinearKernel,
    Fp8BlockScaledMMLinearKernel,
)
from .cutlass import CutlassFp8BlockScaledMMKernel
from .deep_gemm import DeepGemmFp8BlockScaledMMKernel, fp8_gemm_nt
from .ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)


class FlashInferFP8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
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
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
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


class FlashInferFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    # FlashInfer accepts BF16 input and handles FP8 conversion internally.
    apply_input_quant: ClassVar[bool] = False

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)

    @classmethod
    def can_implement(cls, config: FP8ScaledMMLinearLayerConfig):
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


class FlashInferFp8DeepGEMMDynamicBlockScaledKernel(
    Fp8BlockScaledDynamicMMLinearKernel
):
    """Conditional FlashInfer / DeepGEMM FP8 block-scaled GEMM.

    Dispatches between two kernels based on input batch size:
    - Small batches (M < 32): FlashInfer's swapAB trick for better utilisation.
    - Large batches (M >= 32): DeepGEMM for peak throughput.

    apply_input_quant is False because FlashInfer accepts BF16 input and
    handles FP8 conversion internally.  The DeepGEMM branch therefore
    quantises BF16→FP8 inside apply_mm via a closure before dispatching to
    the DeepGEMM kernel — keeping both branches compatible with the single
    BF16 tensor operand list passed by torch.cond.
    """

    base_type: ClassVar[type[FlashInferFp8BlockScaledMMKernel]] = (
        FlashInferFp8BlockScaledMMKernel
    )
    fallback_type: ClassVar[type[DeepGemmFp8BlockScaledMMKernel]] = (
        DeepGemmFp8BlockScaledMMKernel
    )
    apply_input_quant: ClassVar[bool] = False

    def __init__(self, config: FP8ScaledMMLinearLayerConfig):
        super().__init__(config)
        self.base: FlashInferFp8BlockScaledMMKernel
        self.fallback: DeepGemmFp8BlockScaledMMKernel

    def process_weights_after_loading(self, layer: torch.nn.Module):
        # DeepGEMM need post-processing; both kernels share the same
        # parameter tensor layout so processing once is sufficient.
        self.fallback.process_weights_after_loading(layer)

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


def _dynamic_flashinfer_deepgemm_blockscale_gemm_impl(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
    use_deep_gemm_e8m0: bool,
) -> torch.Tensor:
    """Conditional FlashInfer FP8 blockscale GEMM with batch-size-dependent selection.

    This function switches between two optimized kernels based on the input batch size:
    - For small batches (M < 32): Uses FlashInfer's DeepGEMM swapAB optimization.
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


class FlashInferTrtllmFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    """FlashInfer's TRT-LLM groupwise FP8 GEMM
    (`gemm_fp8_nt_groupwise(backend="trtllm")`) on SM100 and SM103.

    It takes the operands and scale layouts of `CutlassFp8BlockScaledMMKernel`
    and gives the same output bit for bit. It is the small-M branch of
    `FlashInferTrtllmFp8BlockScaledDynamicKernel`."""

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)
        act_scale_descriptor = config.activation_quant_key.scale
        self.quant_fp8 = QuantFP8(
            static=act_scale_descriptor.static,
            group_shape=act_scale_descriptor.group_shape,
            num_token_padding=self.get_output_padding(),
            use_ue8m0=False,
            column_major_scales=True,
        )

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_cuda():
            return False, "only cuda devices are supported."
        if not has_flashinfer_trtllm_fp8_groupwise_gemm():
            return (
                False,
                (
                    "FlashInfer's TRT-LLM groupwise FP8 GEMM is not available "
                    "(needs SM100 or SM103 and FlashInfer's TRT-LLM cubins)."
                ),
            )
        return True, None

    @classmethod
    def can_implement(cls, config: FP8ScaledMMLinearLayerConfig):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason
        if config.out_dtype != torch.bfloat16:
            return False, "Supports only BF16 output."
        if config.activation_quant_key.scale.group_shape != GroupShape(1, 128):
            return (
                False,
                (
                    "Supports only dynamic per token group activation "
                    "quantization with group_shape=(1,128)."
                ),
            )
        if config.weight_quant_key.scale.group_shape != GroupShape(128, 128):
            return False, "Supports only 128x128 weight blocks."
        k = config.weight_shape[1]
        if not _trtllm_fp8_block_gemm_supports_k(k):
            return False, f"Needs K to be a multiple of 256, got K={k}."
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        # As is (m, k // 128) with stride (1, m) and Bs.T is (k // 128,
        # n // 128) with stride (1, k // 128): the layouts the kernel expects.
        return flashinfer_gemm_fp8_nt_groupwise(
            A, B, As, Bs.T, out_dtype=torch.bfloat16, backend="trtllm"
        )


class FlashInferTrtllmFp8BlockScaledDynamicKernel(Fp8BlockScaledDynamicMMLinearKernel):
    """Block-FP8 GEMM on SM100 and SM103 that runs FlashInfer's TRT-LLM kernel
    for small M and the CUTLASS block kernel otherwise.

    Both branches take the same quantized input and give the same output bit
    for bit, so only speed depends on the branch. The TRT-LLM kernel is
    1.03-1.54x faster at decode sizes and slower for large M; see
    `_use_trtllm_fp8_block_gemm`. The branch is chosen per call inside a
    custom op, so each CUDA graph size gets the faster kernel.

    For weight shapes with a measured skinny plan (SM103 only so far), the
    token counts the plan lists run the CuTe DSL skinny GEMM instead. Its FP32
    summation order differs from CUTLASS's (about 1 BF16 ulp).
    """

    base_type: ClassVar[type[FlashInferTrtllmFp8BlockScaledMMKernel]] = (
        FlashInferTrtllmFp8BlockScaledMMKernel
    )
    fallback_type: ClassVar[type[CutlassFp8BlockScaledMMKernel]] = (
        CutlassFp8BlockScaledMMKernel
    )

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)
        self.base: FlashInferTrtllmFp8BlockScaledMMKernel
        self.fallback: CutlassFp8BlockScaledMMKernel
        # Both branches take column-major group-128 activation scales.
        self.quant_fp8 = self.fallback.quant_fp8
        skinny_plan = get_skinny_fp8_block_gemm_plan(*config.weight_shape)
        if skinny_plan:
            # Compiled before CUDA graph capture.
            shape_dynamic_skinny_fp8_block_gemm.request_warmup_configs(
                torch.bfloat16, list(skinny_plan.values())
            )

    def input_quant_key(self) -> QuantKey | None:
        """Same rule as `CutlassFp8BlockScaledMMKernel.input_quant_key`: both
        branches accept producer-quantized dynamic group-128 activations with
        column-major `(M, K // 128)` scales when no token padding is needed."""
        key = self.config.activation_quant_key
        if key == kFp8Dynamic128Sym and self.get_output_padding() is None:
            return key
        return None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        return _trtllm_cutlass_fp8_block_gemm_op(A, B, As, Bs)


def _trtllm_fp8_block_gemm_supports_k(k: int) -> bool:
    # The TRT-LLM kernel has no valid config for K % 256 != 0.
    return k >= 256 and k % 256 == 0


def _use_trtllm_fp8_block_gemm(m: int, n: int, k: int) -> bool:
    """Whether FlashInfer's TRT-LLM groupwise FP8 GEMM beats the CUTLASS block
    kernel for an (m, n, k) problem on SM100 and SM103. On SM100 it is
    1.03-1.54x faster when m * n <= 2^18 (decode batch sizes) and slower for
    larger m. It is 1-4% slower at k = 7168 with 6144 <= n <= 8192. The same
    rule was checked on SM103, where it is never slower."""
    if not _trtllm_fp8_block_gemm_supports_k(k) or m * n > 1 << 18:
        return False
    return not (k >= 7168 and 6144 <= n <= 8192)


def _trtllm_cutlass_fp8_block_gemm_impl(
    A: torch.Tensor, B: torch.Tensor, As: torch.Tensor, Bs: torch.Tensor
) -> torch.Tensor:
    m, k = A.shape
    n = B.shape[0]
    scales_ok = m > 0 and (m == 1 or As.stride(0) == 1) and Bs.is_contiguous()
    skinny_plan = get_skinny_fp8_block_gemm_plan(n, k)
    skinny_config = None if skinny_plan is None else skinny_plan.get(m)
    if (
        skinny_config is not None
        and scales_ok
        and A.is_contiguous()
        and B.is_contiguous()
    ):
        return shape_dynamic_skinny_fp8_block_gemm(
            A, As, B, Bs, skinny_config, torch.bfloat16
        )
    if scales_ok and _use_trtllm_fp8_block_gemm(m, n, k):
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
