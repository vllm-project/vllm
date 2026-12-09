# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

from .aiter import AiterFp8BlockLinearKernel
from .base import Fp8LinearLayerConfig
from .block_base import Fp8BlockLinearKernel, FP8BlockParams
from .triton import TritonFp8BlockLinearKernel

_MAX_M = 5
_VALIDATED_N_VALUES = frozenset(
    {512, 1024, 1536, 2048, 2176, 3072, 4096, 6144, 8192, 12288, 16384}
)
_VALIDATED_K_VALUES = frozenset({1024, 2048, 4096, 6144, 8192, 12288, 16384})
_BF16_PRECONVERT_BYTES = 2


@dataclass(frozen=True, slots=True)
class _LaunchConfig:
    waves: int
    y_tile: int
    k_waves: int
    grid_size: int
    staging: str
    pipeline: bool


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


def _bf16_staging_fits(
    *,
    waves: int,
    k_waves: int,
    m: int,
    k: int,
    y_tile: int,
    lds_capacity: int,
) -> bool:
    return (
        _total_lds_bytes(
            "preconverted-bf16",
            waves=waves,
            k_waves=k_waves,
            m=m,
            k=k,
            y_tile=y_tile,
        )
        <= lds_capacity
    )


def _prefer_default_nonsplit_family(
    *,
    m: int,
    n: int,
    k: int,
    lds_capacity: int,
) -> bool:
    t4_bf16 = _bf16_staging_fits(
        waves=16,
        k_waves=1,
        m=m,
        k=k,
        y_tile=2,
        lds_capacity=lds_capacity,
    )
    if k == 1024:
        return n != 1536

    if k == 2048:
        if n == 1536:
            return False
        if n in (2048, 2176):
            return m == 5
        return True

    if k == 4096:
        if n in (1536, 2048, 2176):
            return False
        if n == 4096:
            return m >= 3
        return True

    if k == 6144:
        if n <= 1024 or n == 3072 or n >= 6144:
            return True
        if n in (1536, 2048, 2176):
            return False
        if n == 4096:
            return m in (3, 5)
        return t4_bf16

    if k == 8192:
        if n <= 1024:
            return m < 5
        if n in (1536, 2048, 2176):
            return m == 4
        if n == 3072:
            return m < 5
        if n == 4096:
            return m == 4
        if n >= 6144:
            return m < 5
        return t4_bf16

    if k == 12288:
        if n <= 1024:
            return t4_bf16
        if n in (1536, 2048, 2176):
            return False
        if n == 3072:
            return t4_bf16
        if n == 4096:
            return m == 1
        return t4_bf16

    if k >= 16384:
        if n <= 1024:
            return t4_bf16
        if n in (1536, 2048, 2176):
            return m == 2
        if n == 3072:
            return t4_bf16
        if n == 4096:
            return m == 2
        return t4_bf16

    return t4_bf16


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
            "gfx1151 skinny production launch supports only 1 <= M <= "
            f"{_MAX_M}; got M={m}"
        )

    # The default y_tile=2 long-K families lose to direct AITER on this exact
    # production row. A focused direct sweep showed the best stable rescue is a
    # wider Y tile with deeper split-K while keeping packed-FP8 staging.
    if (m, n, k) == (5, 4096, 12288):
        config: dict[str, int | str] = {
            "waves": 16,
            "y_tile": 8,
            "k_waves": 4,
            "grid_size": launch_budget,
            "staging": "packed-fp8",
            "pipeline": 0,
        }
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
                "requested skinny rescue launch exceeds LDS capacity: "
                f"m={m} n={n} k={k} waves={config['waves']} "
                f"y_tile={config['y_tile']} k_waves={config['k_waves']} "
                f"staging={config['staging']} requested_bytes={requested_lds} "
                f"lds_capacity={lds_capacity}"
            )
        return config

    use_default_nonsplit = _prefer_default_nonsplit_family(
        m=m,
        n=n,
        k=k,
        lds_capacity=lds_capacity,
    )
    config: dict[str, int | str] = {
        "waves": 16,
        "y_tile": 2,
        "k_waves": 1 if use_default_nonsplit else 2,
        "grid_size": launch_budget,
        "staging": "direct",
        "pipeline": 0,
    }

    if n % int(config["y_tile"]) != 0:
        raise ValueError(
            "validated skinny shapes require a uniform Y tile loop: "
            f"n={n} y_tile={config['y_tile']}"
        )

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


def _supports_validated_nk_shape(n: int, k: int) -> bool:
    return (
        _supports_blockscale_shape(n, k)
        and n in _VALIDATED_N_VALUES
        and k in _VALIDATED_K_VALUES
    )


def _is_validated_shape_family(m: int, n: int, k: int) -> bool:
    # Keep the native kernel validated more broadly for isolated benchmarking,
    # but restrict the runtime-enabled provider to the current M<=5 production
    # scope and to the measured winning runtime shapes inside that scope.
    return 1 <= m <= _MAX_M and _supports_validated_nk_shape(n, k)


def _freeze_launch_config(config: dict[str, int | str]) -> _LaunchConfig:
    return _LaunchConfig(
        waves=int(config["waves"]),
        y_tile=int(config["y_tile"]),
        k_waves=int(config["k_waves"]),
        grid_size=int(config["grid_size"]),
        staging=str(config["staging"]),
        pipeline=bool(config["pipeline"]),
    )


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
        self.apply_input_quant = self._fallback.apply_input_quant
        self.use_bpreshuffle = getattr(self._fallback, "use_bpreshuffle", False)
        self._launch_budget: int | None = None
        self._skinny_launches: tuple[_LaunchConfig | None, ...] | None = None
        if current_platform.is_rocm() and torch.cuda.is_available():
            self._initialize_skinny_launches("cuda")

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
        self._fallback.process_weights_after_loading(layer)

        params = FP8BlockParams.from_layer(layer)
        if (
            isinstance(
                self._fallback,
                (AiterFp8BlockLinearKernel, TritonFp8BlockLinearKernel),
            )
            and params.block_scale.dtype == torch.float8_e8m0fnu
        ):
            # The block-scale tensor is tiny (for 4096x12288 at 128x128 blocks,
            # 3 KiB in E8M0 or 12 KiB in FP32), so a one-time host-side upcast
            # is acceptable and avoids relying on a GPU E8M0 conversion kernel.
            block_scale = params.block_scale
            converted_scale = _upcast_e8m0_to_fp32(block_scale.cpu())
            if block_scale.device.type != "cpu":
                converted_scale = converted_scale.to(block_scale.device)
            replace_parameter(
                layer,
                params.block_scale_attr,
                converted_scale.contiguous(),
            )

        self.quant_fp8 = self._fallback.quant_fp8
        self.use_triton = self._fallback.use_triton
        self.apply_input_quant = self._fallback.apply_input_quant
        self.use_bpreshuffle = getattr(self._fallback, "use_bpreshuffle", False)
        self._initialize_skinny_launches(FP8BlockParams.from_layer(layer).weight.device)

    def _initialize_skinny_launches(self, device: torch.device | str) -> None:
        device = torch.device(device)
        if device.type != "cuda":
            self._launch_budget = None
            self._skinny_launches = None
            return

        props = torch.cuda.get_device_properties(device)
        launch_budget = props.multi_processor_count
        lds_capacity = props.shared_memory_per_block
        n, k = self.config.weight_shape
        launches: list[_LaunchConfig | None] = []
        for m in range(1, _MAX_M + 1):
            try:
                launches.append(
                    _freeze_launch_config(
                        _select_native_launch_config(
                            m=m,
                            n=n,
                            k=k,
                            launch_budget=launch_budget,
                            lds_capacity=lds_capacity,
                        )
                    )
                )
            except ValueError:
                launches.append(None)

        self._launch_budget = launch_budget
        self._skinny_launches = tuple(launches)

    def _skinny_launch_for_m(self, m: int) -> _LaunchConfig | None:
        if self._skinny_launches is None or not (1 <= m <= _MAX_M):
            return None
        return self._skinny_launches[m - 1]

    def _can_use_skinny_inputs(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> bool:
        n, k = self.config.weight_shape
        m = int(A.shape[0])
        launch = self._skinny_launch_for_m(m)
        return (
            launch is not None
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
        m = int(A.shape[0])
        if not (1 <= m <= _MAX_M):
            return self._fallback.apply_block_scaled_mm(A, B, As, Bs)

        if self._skinny_launches is None and A.is_cuda:
            self._initialize_skinny_launches(A.device)

        if self._can_use_skinny_inputs(A, B, As, Bs):
            launch = self._skinny_launch_for_m(m)
            assert launch is not None
            assert self._launch_budget is not None
            return ops.wvSplitKQBlockScaleConfigured(
                B,
                A,
                As,
                Bs,
                self._launch_budget,
                waves=launch.waves,
                y_tile=launch.y_tile,
                k_waves=launch.k_waves,
                grid_size=launch.grid_size,
                staging=launch.staging,
                pipeline=launch.pipeline,
            )
        return self._fallback.apply_block_scaled_mm(A, B, As, Bs)
