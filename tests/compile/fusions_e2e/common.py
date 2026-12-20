# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import pytest
import regex as re

from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum


class Matches(NamedTuple):
    # simple pointwise
    aiter_rms_quant_fusion: int = 0
    rms_quant_fusion: int = 0
    act_quant_fusion: int = 0
    norm_rope_fusion: int = 0
    attn_quant_fusion: int = 0
    # distributed
    ar_rms_fusion: int = 0
    aiter_ar_rms_fusion: int = 0


class ModelFusionInfo(NamedTuple):
    model_name: str
    matches: Callable[[int], Matches]
    """Given number of hidden layers, produces the matches object"""
    model_kwargs: dict[str, Any] = {}
    hf_overrides: Callable[[int], dict] = lambda n: {"num_hidden_layers": n}


class AttentionBackendCase(NamedTuple):
    backend: AttentionBackendEnum
    model_kwargs: dict[str, Any] = {}
    """Additional args required for attn+quant fusion"""


is_blackwell = lambda: current_platform.is_device_capability_family(100)
"""Are we running on Blackwell, a lot of tests depend on it"""


def nvfp4_kernel_exposes_input_quant_key() -> bool:
    """Whether the default CUDA NVFP4 linear kernel exposes `kNvfp4Dynamic`
    for manual fusion (`maybe_fused_act_quant` / `maybe_fused_attn_quant`)."""
    if not current_platform.is_cuda():
        return False

    from vllm.model_executor.kernels.linear import (
        _POSSIBLE_NVFP4_KERNELS,
        NvFp4LinearLayerConfig,
    )
    from vllm.platforms import PlatformEnum

    cfg = NvFp4LinearLayerConfig()
    for kernel_cls in _POSSIBLE_NVFP4_KERNELS.get(PlatformEnum.CUDA, ()):
        supported, _ = kernel_cls.is_supported()
        if not supported:
            continue
        can_impl, _ = kernel_cls.can_implement(cfg)
        if can_impl:
            probe = kernel_cls.__new__(kernel_cls)
            probe.config = cfg
            return probe.input_quant_key() is not None
    return False


def fp8_per_tensor_kernel_exposes_input_quant_key() -> bool:
    """Whether the default per-tensor static FP8 linear kernel exposes
    `kFp8StaticTensorSym` for manual fusion (`maybe_fused_attn_quant`)."""
    if current_platform.is_cuda():
        return True
    if current_platform.is_rocm():
        from vllm.model_executor.kernels.linear.fp8.rocm import (
            ROCmFp8LinearKernel,
        )

        # ROCm falls back to PerTensorTorchFp8LinearKernel (which exposes
        # kFp8StaticTensorSym) when ROCmFp8LinearKernel is unavailable.
        supported, _ = ROCmFp8LinearKernel.is_supported()
        return not supported
    return False


def custom_ops_combos(*custom_ops: str) -> Iterable[str]:
    """Generate all combinations of custom ops for parametrization."""
    custom_ops_lists = [[f"-{op}", f"+{op}"] for op in custom_ops]
    for op_list in itertools.product(*custom_ops_lists):
        yield ",".join(op_list)


# Quick inline validation
assert list(custom_ops_combos("silu_and_mul")) == ["-silu_and_mul", "+silu_and_mul"]
assert list(custom_ops_combos("quant_fp8", "rms_norm")) == [
    "-quant_fp8,-rms_norm",
    "-quant_fp8,+rms_norm",
    "+quant_fp8,-rms_norm",
    "+quant_fp8,+rms_norm",
]


def has_cuda_graph_wrapper_metadata() -> bool:
    from importlib import import_module

    try:
        module = import_module("torch._inductor.utils")
        module.CUDAGraphWrapperMetadata  # noqa B018
    except AttributeError:
        return False
    return True


INDUCTOR_GRAPH_PARTITION = [
    pytest.param(
        True,
        marks=pytest.mark.skipif(
            not has_cuda_graph_wrapper_metadata(),
            reason="torch version does not support Inductor partition",
        ),
        id="inductor_partition",
    ),
    pytest.param(False, id="dynamo_partition"),
]

FUSION_LOG_PATTERNS: dict[str, re.Pattern] = {
    "aiter_rms_quant_fusion": re.compile(
        r"RocmAiterRMSNormQuantFusionPass Replaced (\d+) patterns"
    ),
    "rms_quant_fusion": re.compile(r"rms_quant_fusion.py:\d+] Replaced (\d+) patterns"),
    "act_quant_fusion": re.compile(r"act_quant_fusion.py:\d+] Replaced (\d+) patterns"),
    # The combined pass can consume these sites before the standalone pass.
    "norm_rope_fusion": re.compile(
        r"(?:qk_norm_rope_fusion.py:\d+] Fused QK Norm\+RoPE on|"
        r"qk_norm_rope_kvcache_fusion.py:\d+] "
        r"QK-Norm\+RoPE(?:/MRoPE)?\+KVCache fusion: replaced) (\d+)"
    ),
    "attn_quant_fusion": re.compile(
        r"attn_quant_fusion.py:\d+] Fused quant onto (\d+) attention nodes"
    ),
    "ar_rms_fusion": re.compile(
        r"allreduce_rms_fusion.py:\d+] Replaced (\d+) patterns"
    ),
    "aiter_ar_rms_fusion": re.compile(
        r"RocmAiterAllReduceFusionPass Replaced (\d+) patterns"
    ),
}
