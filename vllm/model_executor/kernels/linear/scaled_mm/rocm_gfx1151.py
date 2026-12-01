# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.platforms import current_platform

from .aiter import AiterFp8BlockScaledMMKernel
from .BlockScaledMMLinearKernel import Fp8BlockScaledMMLinearKernel
from .ScaledMMLinearKernel import FP8ScaledMMLinearLayerConfig

_MAX_VALIDATED_M = 5
_VALIDATED_N_RANGE = (512, 16384)
_VALIDATED_K_RANGE = (1024, 8192)
_BF16_PRECONVERT_BYTES = 2


def _activation_lds_bytes(staging: str, m: int, k: int) -> int:
    if staging == "direct":
        return 0
    if staging == "packed-fp8":
        return m * k
    if staging == "preconverted-bf16":
        return m * k * _BF16_PRECONVERT_BYTES
    raise ValueError(f"unexpected staging: {staging}")


def _partial_lds_bytes(waves: int, k_waves: int, m: int, y_tile: int) -> int:
    if k_waves <= 1:
        return 0
    return waves * m * y_tile * 4


def _total_lds_bytes(
    staging: str,
    *,
    waves: int,
    k_waves: int,
    m: int,
    k: int,
    y_tile: int,
) -> int:
    return _activation_lds_bytes(staging, m, k) + _partial_lds_bytes(
        waves, k_waves, m, y_tile
    )


def _select_native_launch_config(
    *,
    m: int,
    n: int,
    k: int,
    launch_budget: int,
    lds_capacity: int,
) -> dict[str, int | str]:
    config: dict[str, int | str] = {
        "waves": 8 if m >= 4 else 16,
        "y_tile": 2,
        "k_waves": 1,
        "grid_size": launch_budget,
        "staging": "direct",
        "pipeline": 0,
    }

    # Use the validated split-K configuration for the dominant M=5, K=4096
    # decode case and keep the conservative single-K-wave path elsewhere.
    if m == 5 and k == 4096:
        config["waves"] = 16
        config["k_waves"] = 2

    for staging in ("preconverted-bf16", "packed-fp8", "direct"):
        requested_lds = _total_lds_bytes(
            staging,
            waves=int(config["waves"]),
            k_waves=int(config["k_waves"]),
            m=m,
            k=k,
            y_tile=int(config["y_tile"]),
        )
        if requested_lds <= lds_capacity:
            config["staging"] = staging
            break

    requested_lds = _total_lds_bytes(
        str(config["staging"]),
        waves=int(config["waves"]),
        k_waves=int(config["k_waves"]),
        m=m,
        k=k,
        y_tile=int(config["y_tile"]),
    )
    if requested_lds > lds_capacity:
        raise ValueError(
            "requested skinny launch staging exceeds LDS capacity: "
            f"staging={config['staging']} m={m} k={k} waves={config['waves']} "
            f"y_tile={config['y_tile']} k_waves={config['k_waves']} "
            f"requested_bytes={requested_lds} lds_capacity={lds_capacity}"
        )
    return config


def _supports_blockscale_shape(n: int, k: int) -> bool:
    return n > 0 and k > 0 and n % 128 == 0 and k % 128 == 0


def _is_validated_shape_family(m: int, n: int, k: int) -> bool:
    return (
        1 <= m <= _MAX_VALIDATED_M
        and _supports_blockscale_shape(n, k)
        and _VALIDATED_N_RANGE[0] <= n <= _VALIDATED_N_RANGE[1]
        and _VALIDATED_K_RANGE[0] <= k <= _VALIDATED_K_RANGE[1]
    )


class RocmGfx1151SkinnyFp8BlockScaledMMKernel(AiterFp8BlockScaledMMKernel):
    """gfx1151 native skinny FP8 blockscale GEMM with AITER fallback."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        supported, reason = super().is_supported(compute_capability)
        if not supported:
            return False, reason
        if not current_platform.is_rocm():
            return False, "requires ROCm."

        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151() or not rocm_aiter_ops.is_rdna_linear_enabled():
            return False, "requires gfx1151 RDNA AITER blockscale."
        return True, None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        supported, reason = Fp8BlockScaledMMLinearKernel.can_implement(config)
        if not supported:
            return False, reason
        n, k = config.weight_shape
        if not _supports_blockscale_shape(n, k):
            return False, "requires N and K to be positive multiples of 128."
        if not (
            _VALIDATED_N_RANGE[0] <= n <= _VALIDATED_N_RANGE[1]
            and _VALIDATED_K_RANGE[0] <= k <= _VALIDATED_K_RANGE[1]
        ):
            return False, "requires a validated gfx1151 skinny N/K region."
        if config.out_dtype != torch.bfloat16:
            return False, "requires bfloat16 output."
        if config.weight_quant_key.scale.group_shape != GroupShape(128, 128):
            return False, "requires 128x128 weight blocks."
        return True, None

    def _can_use_skinny_inputs(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> bool:
        n, k = self.config.weight_shape
        m = int(A.shape[0])
        lds_capacity = torch.cuda.get_device_properties(
            A.device
        ).shared_memory_per_block
        try:
            _select_native_launch_config(
                m=m,
                n=n,
                k=k,
                launch_budget=torch.cuda.get_device_properties(
                    A.device
                ).multi_processor_count,
                lds_capacity=lds_capacity,
            )
        except ValueError:
            return False
        return (
            not self.use_bpreshuffle
            and tuple(self.weight_group_shape) == (128, 128)
            and self.config.out_dtype == torch.bfloat16
            and _is_validated_shape_family(m, n, k)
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
        if self._can_use_skinny_inputs(A, B, As, Bs):
            launch_budget = torch.cuda.get_device_properties(
                A.device
            ).multi_processor_count
            return ops.wvSplitKQBlockScale(B, A, As, Bs, launch_budget)
        return super().apply_block_scaled_mm(A, B, As, Bs)
