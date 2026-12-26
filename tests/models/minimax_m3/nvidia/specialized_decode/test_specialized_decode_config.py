# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
from transformers import MiniMaxM3VLTextConfig

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.models.minimax_m3.nvidia import specialized_decode
from vllm.platforms import current_platform

pytestmark = pytest.mark.cpu_test


def _specialized_config(tmp_path) -> VllmConfig:
    MiniMaxM3VLTextConfig(architectures=["MiniMaxM3SparseForCausalLM"]).save_pretrained(
        tmp_path
    )
    model_config = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", max_model_len=128, seed=0
    )
    quant_config = ModelOptMxFp8Config(
        is_checkpoint_mxfp8_serialized=True,
        kv_cache_quant_algo="FP8",
        exclude_modules=[],
        moe_quant_algo="NVFP4",
    )
    config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(
            cache_dtype="fp8", block_size=128, enable_prefix_caching=False
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=4,
            distributed_executor_backend="external_launcher",
        ),
        scheduler_config=SchedulerConfig.default_factory(async_scheduling=True),
        device_config=DeviceConfig(device="cuda"),
        attention_config=AttentionConfig(indexer_kv_dtype="fp8"),
        quant_config=quant_config,
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1],
        ),
        additional_config={"decode_backend": "latency_specialized"},
    )
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config.compilation_config.cudagraph_capture_sizes = [1]
    return config


@pytest.mark.parametrize("value", [None, "0", "1"])
def test_warmup_once_tri_state(tmp_path, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", raising=False)
    else:
        monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", value)
    monkeypatch.setattr(
        "vllm._custom_ops.cutlass_scaled_mm_supports_fp8", lambda capability: False
    )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda capability: capability in (100, 103),
    )
    monkeypatch.setattr(
        specialized_decode,
        "get_tp_group",
        lambda: SimpleNamespace(cpu_group=None),
    )
    monkeypatch.setattr(
        specialized_decode.dist, "all_reduce", lambda tensor, **kwargs: None
    )
    config = _specialized_config(tmp_path)

    if value == "1":
        with pytest.raises(
            ValueError, match="an eager warm-up before every CUDA graph capture"
        ):
            specialized_decode.specialized_decode_config(config)
    else:
        decode_config = specialized_decode.specialized_decode_config(config)
        assert decode_config is not None
        assert decode_config.step_rows == (1,)
