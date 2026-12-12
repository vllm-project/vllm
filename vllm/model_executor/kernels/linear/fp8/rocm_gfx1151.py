# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
)
from vllm.platforms import current_platform

from .aiter import AiterFp8BlockLinearKernel
from .base import Fp8LinearLayerConfig
from .block_base import Fp8BlockLinearKernel, FP8BlockParams
from .triton import TritonFp8BlockLinearKernel

_MAX_M = 8
_DIRECT_M_VALUES = frozenset(range(1, 6))
_VALIDATED_N_VALUES = frozenset(
    {512, 1024, 1536, 2048, 2176, 3072, 4096, 6144, 8192, 12288, 16384}
)
_VALIDATED_K_VALUES = frozenset({1024, 2048, 4096, 6144, 8192, 12288, 16384})


def _select_native_launch_config(
    *,
    m: int,
    n: int,
    k: int,
    launch_budget: int,
    lds_capacity: int,
) -> dict[str, int | str]:
    if not (1 <= m <= _MAX_M):
        raise ValueError(
            f"gfx1151 skinny native launch supports only 1 <= M <= {_MAX_M}; got M={m}"
        )
    waves, y_tile, k_waves, grid_size, staging, pipeline = (
        torch.ops._rocm_C.wvSplitKQBlockScaleConfig(
            m, n, k, launch_budget, lds_capacity
        )
    )
    return {
        "waves": waves,
        "y_tile": y_tile,
        "k_waves": k_waves,
        "grid_size": grid_size,
        "staging": ("direct", "packed-fp8", "preconverted-bf16")[staging],
        "pipeline": pipeline,
    }


def _supports_blockscale_shape(n: int, k: int) -> bool:
    return n > 0 and k > 0 and n % 128 == 0 and k % 128 == 0


def _supports_validated_nk_shape(n: int, k: int) -> bool:
    return (
        _supports_blockscale_shape(n, k)
        and n in _VALIDATED_N_VALUES
        and k in _VALIDATED_K_VALUES
    )


def _is_validated_shape_family(m: int, n: int, k: int) -> bool:
    # Provider eligibility also depends on the original backend and AUTO staging.
    return 1 <= m <= _MAX_M and _supports_validated_nk_shape(n, k)


class RocmGfx1151SkinnyFp8BlockScaledMMKernel(Fp8BlockLinearKernel):
    """gfx1151 native skinny FP8 blockscale GEMM with original-backend fallback."""

    def __init__(
        self,
        config: Fp8LinearLayerConfig,
        *,
        fallback_type: type[Fp8BlockLinearKernel] | None = None,
    ) -> None:
        super().__init__(config)
        if fallback_type is None:
            fallback_type = AiterFp8BlockLinearKernel

        self._fallback = fallback_type(config)
        self.quant_fp8 = self._fallback.quant_fp8
        self.use_triton = self._fallback.use_triton
        self.use_bpreshuffle = getattr(self._fallback, "use_bpreshuffle", False)
        self._launch_budget: int | None = None
        self._native_m_values = _DIRECT_M_VALUES

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        supported, reason = AiterFp8BlockLinearKernel.is_supported(compute_capability)
        if not supported:
            return False, reason
        if not current_platform.is_rocm():
            return False, "requires ROCm."

        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151() or not rocm_aiter_ops.is_rdna_linear_enabled():
            return False, "requires gfx1151 RDNA AITER blockscale."
        return True, None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        supported, reason = Fp8BlockLinearKernel.can_implement(config)
        if not supported:
            return False, reason
        act_quant_desc = config.activation_quant_key.scale
        if act_quant_desc.group_shape != GroupShape(1, 128):
            return (
                False,
                (
                    "Supports only dynamic per token group activation "
                    "quantization with group_shape=(1,128)."
                ),
            )
        n, k = config.weight_shape
        if not _supports_blockscale_shape(n, k):
            return False, "requires N and K to be positive multiples of 128."
        if not _supports_validated_nk_shape(n, k):
            return False, "requires a validated gfx1151 skinny N/K region."
        if config.out_dtype != torch.bfloat16:
            return False, "requires bfloat16 output."
        if config.weight_quant_key.scale.group_shape != GroupShape(128, 128):
            return False, "requires 128x128 weight blocks."
        return True, None

    def input_quant_key(self) -> QuantKey | None:
        return self._fallback.input_quant_key()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Keep exactly the weight and scale prepared by the fallback. Skinny
        # is eligible only when it can consume those tensors directly.
        self._fallback.process_weights_after_loading(layer)
        self.quant_fp8 = self._fallback.quant_fp8
        self.use_triton = self._fallback.use_triton
        self.use_bpreshuffle = getattr(self._fallback, "use_bpreshuffle", False)
        self._initialize_launch_budget(FP8BlockParams.from_layer(layer).weight.device)

    def _initialize_launch_budget(self, device: torch.device | str) -> None:
        self._launch_budget = None
        self._native_m_values = _DIRECT_M_VALUES
        if torch.device(device).type == "cuda":
            props = torch.cuda.get_device_properties(device)
            self._launch_budget = props.multi_processor_count
            n, k = self.config.weight_shape
            if _supports_validated_nk_shape(n, k):
                generic_fallback = isinstance(
                    self._fallback, TritonFp8BlockLinearKernel
                )
                self._native_m_values |= frozenset(
                    m
                    for m in range(6, _MAX_M + 1)
                    if generic_fallback
                    or _select_native_launch_config(
                        m=m,
                        n=n,
                        k=k,
                        launch_budget=self._launch_budget,
                        lds_capacity=props.shared_memory_per_block,
                    )["staging"]
                    != "direct"
                )

    def _can_use_skinny_inputs(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> bool:
        n, k = self.config.weight_shape
        m = int(A.shape[0])
        return (
            m in self._native_m_values
            and A.is_cuda
            and not self.use_bpreshuffle
            and tuple(self.weight_group_shape) == (128, 128)
            and self.config.out_dtype == torch.bfloat16
            and _supports_validated_nk_shape(n, k)
            and A.ndim == B.ndim == As.ndim == Bs.ndim == 2
            and A.shape[1] == k
            and B.shape == (n, k)
            and As.shape == (m, k // 128)
            and Bs.shape == (n // 128, k // 128)
            and A.dtype == B.dtype == torch.float8_e4m3fn
            and As.dtype == Bs.dtype == torch.float32
            and A.is_contiguous()
            and B.stride(1) == 1
            and B.stride(0) >= k
            and B.stride(0) % 16 == 0
            and As.is_contiguous()
            and Bs.is_contiguous()
            and A.device == B.device == As.device == Bs.device
            and A.data_ptr() % 16 == 0
            and B.data_ptr() % 16 == 0
        )

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        # Tracing cannot validate storage-pointer alignment. Keep compiled
        # calls on the original backend so unaligned views still fall back.
        if torch.compiler.is_compiling():
            return self._fallback.apply_block_scaled_mm(A, B, As, Bs)

        m = int(A.shape[0])
        if not (1 <= m <= _MAX_M):
            return self._fallback.apply_block_scaled_mm(A, B, As, Bs)

        if self._launch_budget is None and A.is_cuda:
            self._initialize_launch_budget(A.device)

        if m not in self._native_m_values:
            return self._fallback.apply_block_scaled_mm(A, B, As, Bs)

        if self._can_use_skinny_inputs(A, B, As, Bs):
            assert self._launch_budget is not None
            return ops.wvSplitKQBlockScale(B, A, As, Bs, self._launch_budget)
        return self._fallback.apply_block_scaled_mm(A, B, As, Bs)
