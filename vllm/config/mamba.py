# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from enum import Enum, EnumMeta
from typing import Any, Literal, get_args

from pydantic import field_validator

from vllm.config.cache import QUANTIZED_MAMBA_SSM_DTYPES
from vllm.config.utils import config


class _MambaBackendEnumMeta(EnumMeta):
    """Metaclass for MambaBackendEnum to provide better error messages."""

    def __getitem__(cls, name: str):
        try:
            return super().__getitem__(name)
        except KeyError:
            valid = ", ".join(cls.__members__.keys())
            raise ValueError(
                f"Unknown Mamba SSU backend: '{name}'. Valid options are: {valid}"
            ) from None


class MambaBackendEnum(Enum, metaclass=_MambaBackendEnumMeta):
    """Enumeration of supported Mamba SSU (selective state update) backends."""

    TRITON = "triton"
    FLASHINFER = "flashinfer"
    CPU = "cpu"


MambaSSUAlgorithm = Literal["auto", "simple", "vertical", "horizontal"]

_FLOAT_SSM_DTYPES = ("auto", "float32", "float16", "bfloat16")


def decode_backend_ssm_dtypes(
    backend: MambaBackendEnum, use_replayssm: bool
) -> tuple[str, ...]:
    """`--mamba-ssm-cache-dtype` values a Mamba decode backend can read and write.

    Scaled 8-bit state needs a kernel that applies the per-row scale on every
    read and write; only FlashInfer ReplaySSM has one.
    """
    if backend == MambaBackendEnum.FLASHINFER and use_replayssm:
        return _FLOAT_SSM_DTYPES + QUANTIZED_MAMBA_SSM_DTYPES
    return _FLOAT_SSM_DTYPES


def prefill_backend_ssm_dtypes(backend: MambaBackendEnum) -> tuple[str, ...]:
    """`--mamba-ssm-cache-dtype` values a Mamba2 prefill backend supports.

    The Triton SSD scan works in FP32 and vLLM converts scaled 8-bit state
    around it. FlashInfer's fused scan reads and writes the state itself.
    """
    if backend == MambaBackendEnum.TRITON:
        return _FLOAT_SSM_DTYPES + QUANTIZED_MAMBA_SSM_DTYPES
    return _FLOAT_SSM_DTYPES


KIMI_KDA_STOCHASTIC_ROUNDING_ARCHS = ("KimiLinearForCausalLM",)


def validate_mamba_stochastic_rounding(
    ssm_cache_dtype: str,
    backend: MambaBackendEnum,
    architectures: Sequence[str],
    *,
    is_cuda: bool,
    is_sm100: bool,
) -> None:
    """Check `--enable-mamba-cache-stochastic-rounding` against the model.

    Kimi-Linear's KDA layers round a bfloat16 state with integer ops, so they
    need neither `cvt.rs` (SM100) nor a float16 cache, but are CUDA-only.
    Every other model needs a float16, int8 or fp8 cache and, with the Triton
    backend on CUDA, compute capability 10.0.
    """
    if any(arch in KIMI_KDA_STOCHASTIC_ROUNDING_ARCHS for arch in architectures):
        if ssm_cache_dtype != "bfloat16" or not is_cuda:
            raise ValueError(
                "Stochastic rounding for Kimi-Linear rounds the bfloat16 KDA "
                "state and is only implemented for CUDA. Please set "
                "`--mamba-ssm-cache-dtype bfloat16`, or do not specify "
                "`--enable-mamba-cache-stochastic-rounding`."
            )
        return
    if ssm_cache_dtype not in ("float16", *QUANTIZED_MAMBA_SSM_DTYPES):
        raise ValueError(
            "Stochastic rounding for Mamba cache requires "
            "the SSM cache to be float16, int8 or fp8. Please set it "
            "explicitly, e.g. `--mamba-ssm-cache-dtype float16`, or disable "
            "stochastic rounding by not specifying "
            "`--enable-mamba-cache-stochastic-rounding`."
        )
    if backend == MambaBackendEnum.TRITON and is_cuda and not is_sm100:
        raise ValueError(
            "Stochastic rounding for Mamba cache with triton backend requires "
            "compute capability 10.0 (data center Blackwell). The `cvt.rs` "
            "PTX instruction is not supported on your GPU. Please do not "
            "specify `--enable-mamba-cache-stochastic-rounding`, "
            "or set `--mamba-backend flashinfer`."
        )


@config
class MambaConfig:
    """Configuration for Mamba SSM backends."""

    backend: MambaBackendEnum = MambaBackendEnum.TRITON
    """Mamba SSU backend to use."""

    enable_stochastic_rounding: bool = False
    """Enable stochastic rounding when writing SSM state to an FP16, INT8 or
    FP8 cache (BF16 for Kimi-Linear).
    Uses random bits to unbias the rounding error, which can improve
    numerical stability for long sequences. The Triton backend requires
    compute capability 10.0 on CUDA or gfx950 on ROCm, except for the
    Kimi-Linear KDA layers, which support it on any CUDA GPU."""
    stochastic_rounding_philox_rounds: int = 0
    """Number of Philox PRNG rounds for stochastic rounding random number
    generation. 0 uses the Triton default. Higher values improve randomness
    quality at the cost of compute."""

    ssu_algorithm: MambaSSUAlgorithm | None = None
    """Selective state update algorithm to use with the FlashInfer backend.
    None defaults to FlashInfer's "auto" algorithm. Forced algorithms must
    be supported by FlashInfer for the active GPU, state dtype, and decoding
    mode."""

    prefill_backend: MambaBackendEnum = MambaBackendEnum.TRITON
    """Kernel backend for the SSD scan of Mamba2 prefills. "flashinfer" runs
    FlashInfer's fused SSD scan (SM100/SM103 only); prefills that store Mamba
    checkpoints always use "triton"."""

    @field_validator("backend", "prefill_backend", mode="before")
    @classmethod
    def validate_backend_before(cls, value: Any) -> Any:
        """Enable parsing of the backend enum fields from strings."""
        if isinstance(value, str):
            return MambaBackendEnum[value.upper()]
        return value

    def validate_ssu_algorithm(self) -> None:
        if self.ssu_algorithm is None:
            return
        valid_algorithms = get_args(MambaSSUAlgorithm)
        if self.ssu_algorithm not in valid_algorithms:
            valid = ", ".join(valid_algorithms)
            raise ValueError(
                f"Unknown Mamba SSU algorithm: '{self.ssu_algorithm}'. "
                f"Valid options are: {valid}"
            )
        if self.backend != MambaBackendEnum.FLASHINFER:
            raise ValueError(
                "Mamba SSU algorithm selection is only supported with the "
                "FlashInfer backend. Please set `--mamba-backend flashinfer`, "
                "or omit `--mamba-ssu-algorithm`."
            )

    def validate_prefill_backend(self) -> None:
        if self.prefill_backend == MambaBackendEnum.CPU:
            raise ValueError(
                "Unknown Mamba prefill backend: 'cpu'. "
                "Valid options are: triton, flashinfer"
            )
        if self.prefill_backend == MambaBackendEnum.FLASHINFER:
            from vllm.platforms import current_platform

            if not current_platform.is_device_capability_family(100):
                raise ValueError(
                    "--mamba-prefill-backend flashinfer requires SM100/SM103."
                )

    def __post_init__(self):
        self.validate_ssu_algorithm()
        self.validate_prefill_backend()
        if self.enable_stochastic_rounding:
            from vllm.platforms import current_platform

            if current_platform.is_rocm():
                from vllm.platforms.rocm import on_gfx950

                if not on_gfx950():
                    raise ValueError(
                        "Stochastic rounding for Mamba cache on ROCm requires "
                        "gfx950 (MI350/MI355). Please do not specify "
                        "`--enable-mamba-cache-stochastic-rounding`."
                    )
            elif not current_platform.is_cuda():
                raise ValueError(
                    "Stochastic rounding for Mamba cache is only supported "
                    "on NVIDIA CUDA and AMD gfx950 platforms. Please do not specify "
                    "`--enable-mamba-cache-stochastic-rounding`."
                )
            # The SM100 (`cvt.rs`) rule for the Triton backend depends on the
            # model, so VllmConfig checks it with validate_mamba_stochastic_rounding.
