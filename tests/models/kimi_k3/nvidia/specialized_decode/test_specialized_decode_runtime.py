# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import unsupported
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.k3_dspark import K3DSparkConfig
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

pytestmark = pytest.mark.cpu_test

WARMUP_ONCE_DCP_REASON = (
    "DSpark with decode context parallelism without an eager warm-up before every "
    "CUDA graph capture (VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME unset)"
)
SLEEP_REASON = (
    "sleep mode outside K3.1 at TP8 + DCP8 on a per-tensor fp8 KV cache without "
    "expert parallelism"
)


def _dspark_config(
    tmp_path,
    dcp: int,
    *,
    tp: int = 8,
    ep: bool = False,
    dsa: bool = False,
    kv: str = "fp8",
) -> VllmConfig:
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
        dsa_config=(
            {"dsa_layers": [2], "index_k_norm_type": "layernorm"} if dsa else None
        ),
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
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        enable_expert_parallel=ep,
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
        kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe" if ep else "auto"),
        cache_config=CacheConfig(cache_dtype=kv, enable_prefix_caching=False),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    # CPU config resolution disables CUDA graphs; restore the mode being checked.
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config.model_config.quantization = "mxfp4"  # the native checkpoint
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


@pytest.mark.parametrize(
    ("dsa", "tp", "dcp", "ep", "kv", "admitted"),
    [
        (True, 8, 8, False, "fp8", True),
        (True, 8, 1, False, "fp8", False),
        (True, 8, 8, True, "fp8", False),
        (True, 16, 16, False, "fp8", False),
        (True, 8, 8, False, "nvfp4_ds_mla", False),
        (False, 8, 8, False, "fp8", False),
    ],
    ids=["k31-tp8-dcp8", "dcp1", "ep", "tp16-dcp16", "nvfp4_ds_mla", "k3-mla"],
)
def test_sleep_mode_only_on_k31_tp8_dcp8_fp8_without_ep(
    tmp_path,
    monkeypatch,
    dsa: bool,
    tp: int,
    dcp: int,
    ep: bool,
    kv: str,
    admitted: bool,
):
    """Sleep mode is refused outside K3.1 at TP8 + DCP8 on a per-tensor fp8 KV cache
    without expert parallelism."""
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "0")
    monkeypatch.setenv("VLLM_ENABLE_GEMM_RS", "0")
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: family == 100
    )
    config = _dspark_config(tmp_path, dcp, tp=tp, ep=ep, dsa=dsa, kv=kv)
    awake = unsupported(config)
    # Only the DSA kernel probe, which runs after every other check, may refuse.
    assert awake is None or awake.startswith(f"DSA layers on a {kv} cache")
    # Sleep mode is refused on CPU platforms at config time; set it as on a GPU.
    config.model_config.enable_sleep_mode = True
    assert unsupported(config) == (awake if admitted else SLEEP_REASON)
