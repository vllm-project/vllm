# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which deployments and steps the specialized decode takes: the wide kernels
are built for the deployment's CUDA graph capture sizes of 1 to
`layout.MAX_TOKENS` rows, `SpecializedDecode.plan` runs every other width (and
every step without `--monokernel`) as vLLM's decode, and the refusals read
vLLM's own config classes."""

from types import SimpleNamespace

import torch

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    OffloadConfig,
    ParallelConfig,
)
from vllm.config.aux_output import AuxOutputConfig
from vllm.models.qwen3_5.amd.specialized_decode import layout as L
from vllm.models.qwen3_5.amd.specialized_decode import runtime
from vllm.models.qwen3_5.amd.specialized_decode.runtime import (
    decode_widths,
    specialized_decode_config,
    unsupported,
)


def _config(sizes, monokernel=True):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=sizes),
        kernel_config=SimpleNamespace(monokernel=monokernel),
    )


def test_widths_are_the_capture_sizes_up_to_max_tokens():
    sizes = [1, 2, 4, 8, 16, 24, 32, 48, 64, 65, 96, 128, 256, 512]
    widths = decode_widths(_config(sizes))
    assert widths == tuple(s for s in sizes if s <= L.MAX_TOKENS)
    assert L.MAX_TOKENS + 1 not in widths


def test_widths_are_sorted_and_unique():
    assert decode_widths(_config([64, 8, 8, 1, 300])) == (1, 8, 64)


def test_no_capture_size_in_range_builds_nothing():
    assert decode_widths(_config([128, 256])) == ()
    assert decode_widths(_config(None)) == ()


def test_without_monokernel_the_stock_decode_runs():
    assert specialized_decode_config(_config([1, 64], monokernel=False)) is None


def _deployment(**cache):
    # the served flags and the checkpoint's mamba_ssm_dtype
    cache = {"enable_prefix_caching": False, "mamba_ssm_cache_dtype": "float32"} | cache
    parallel = ParallelConfig()
    parallel.tensor_parallel_size = L.TP
    text = SimpleNamespace(**dict(zip(L.SHAPE_NAMES, L.SHAPES)))
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, enable_sleep_mode=False, hf_text_config=text
        ),
        parallel_config=parallel,
        cache_config=CacheConfig(**cache),
        offload_config=OffloadConfig(),
        compilation_config=CompilationConfig(),
        aux_output_config=AuxOutputConfig(),
        lora_config=None,
        kv_transfer_config=None,
        weight_transfer_config=None,
        speculative_config=None,
    )


def test_refusals_read_the_config_classes(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")
    monkeypatch.setattr(runtime, "platform_reasons", list)
    assert unsupported(_deployment()) == []
    assert unsupported(_deployment(enable_prefix_caching=True)) == [
        "GDN prefix caching (pass --no-enable-prefix-caching)"
    ]
    assert len(unsupported(_deployment(mamba_ssm_cache_dtype="auto"))) == 1
