# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (
    specialized_decode_config,
    unsupported,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.k3_dspark import K3DSparkConfig
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

pytestmark = pytest.mark.cpu_test

WARMUP_ONCE_DCP_REASON = (
    "DSpark with decode context parallelism without an eager warm-up before every "
    "CUDA graph capture (VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME unset)"
)


@pytest.fixture(autouse=True)
def _disable_cuda_only_fp8_probe(monkeypatch):
    monkeypatch.setattr(
        "vllm._custom_ops.cutlass_scaled_mm_supports_fp8", lambda capability: False
    )


def _dspark_config(tmp_path, dcp: int) -> VllmConfig:
    target_path = tmp_path / "target"
    draft_path = tmp_path / "draft"
    target_path.mkdir()
    draft_path.mkdir()
    KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        hidden_size=7168,
        num_hidden_layers=2,
        hidden_act="situ",
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        num_experts=896,
        num_experts_per_token=16,
        num_expert_group=1,
        topk_group=1,
        moe_router_activation_func="sigmoid",
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        linear_attn_config={"kda_layers": [1], "full_attn_layers": [2]},
    ).save_pretrained(target_path)
    K3DSparkConfig(
        architectures=["K3DSparkModel"],
        vocab_size=163840,
        num_target_layers=1,
        target_layer_ids=[0],
    ).save_pretrained(draft_path)

    model_config = ModelConfig(
        model=str(target_path),
        tokenizer_mode="skip",
        dtype=torch.bfloat16,
        max_model_len=1024,
        seed=0,
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=8,
        decode_context_parallel_size=dcp,
        distributed_executor_backend="external_launcher",
    )
    speculative_config = SpeculativeConfig(
        model=str(draft_path),
        method="dspark",
        num_speculative_tokens=1,
        target_model_config=model_config,
        target_parallel_config=parallel_config,
    )
    config = VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        speculative_config=speculative_config,
        device_config=DeviceConfig(device="cuda"),
        cache_config=CacheConfig(cache_dtype="fp8", enable_prefix_caching=False),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    # CPU config resolution disables CUDA graphs; restore the mode being checked.
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    return config


@pytest.mark.parametrize(
    ("dcp", "warmup_once", "expected"),
    [
        (8, True, WARMUP_ONCE_DCP_REASON),
        (1, True, None),
        (8, False, None),
    ],
)
def test_dspark_dcp_requires_eager_warmup_before_every_capture(
    tmp_path, monkeypatch, dcp: int, warmup_once: bool, expected: str | None
):
    """DraftDcp's exact-shape compilation requires every capture's eager warmup."""
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", str(int(warmup_once)))
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: family == 100
    )

    assert unsupported(_dspark_config(tmp_path, dcp)) == expected


@pytest.mark.parametrize("value", [None, "0", "1"])
def test_dspark_dcp_warmup_once_tri_state(tmp_path, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", raising=False)
    else:
        monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", value)
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: family == 100
    )
    config = _dspark_config(tmp_path, dcp=8)
    config.additional_config = {"decode_backend": "latency_specialized"}

    if value == "1":
        with pytest.raises(ValueError, match="VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME"):
            specialized_decode_config(config)
    else:
        assert specialized_decode_config(config).dcp == 8
