# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.config_utils import create_test_model_config
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.quantization import (
    QuantizationConfigArgs,
    resolve_quantization_config,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (
    online_weight_quantization,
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
QUANT_REASON = "online weight quantization (quantization_config)"


def _dspark_config(
    tmp_path,
    dcp: int,
    *,
    quantization=None,
    quantization_config: dict | QuantizationConfigArgs | None = None,
    speculative: bool = True,
    native_mxfp4: bool = True,
) -> VllmConfig:
    """A DSpark deployment's native checkpoint config; `quantization_config`
    takes the CLI form and composes into the checkpoint's online overlay.
    `speculative` drops the DSpark draft for checks that do not read it."""
    draft_path = tmp_path / "draft"
    draft_path.mkdir()
    target_config = KimiLinearConfig(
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
    )
    if native_mxfp4:
        target_config.quantization_config = {"quant_method": "mxfp4"}
    K3DSparkConfig(
        architectures=["K3DSparkModel"],
        vocab_size=163840,
        num_target_layers=1,
        target_layer_ids=[0],
    ).save_pretrained(draft_path)

    model_config = create_test_model_config(
        target_config,
        tokenizer_mode="skip",
        dtype=torch.bfloat16,
        max_model_len=1024,
        seed=0,
        quantization=quantization,
        quantization_config=resolve_quantization_config(
            quantization, quantization_config
        ),
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=8,
        decode_context_parallel_size=dcp,
        distributed_executor_backend="external_launcher",
    )
    speculative_config = (
        SpeculativeConfig(
            model=str(draft_path),
            method="dspark",
            num_speculative_tokens=1,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
        if speculative
        else None
    )
    config = VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        speculative_config=speculative_config,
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


@pytest.mark.parametrize(
    ("overlay", "expected"),
    [
        (None, None),
        (QuantizationConfigArgs(moe="fp8_per_tensor"), QUANT_REASON),
        ({"linear": "mxfp4"}, QUANT_REASON),
        ({"targets": {"re:.*shared_experts.*": "mxfp4"}}, QUANT_REASON),
        ({"targets": {"*.o_proj": "mxfp8"}}, QUANT_REASON),
        # An lm_head-only config quantizes no weight the executor reads.
        ({"lm_head": "mxfp4"}, None),
    ],
    ids=[
        "native-mxfp4",
        "fp8-moe-overlay",
        "linear-overlay",
        "targets-regex-overlay",
        "targets-glob-overlay",
        "lm-head-only-overlay",
    ],
)
def test_native_mxfp4_online_weight_overlay_is_refused(
    tmp_path, monkeypatch, overlay, expected
):
    """A native checkpoint remains eligible, but requantizing its weights
    online replaces them with layouts the specialized kernels do not read."""
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: family == 100
    )
    config = _dspark_config(
        tmp_path,
        1,
        quantization_config=overlay,
        speculative=False,
    )
    assert unsupported(config) == expected


def test_online_mxfp4_shorthand_is_weight_quantization(tmp_path, monkeypatch):
    """An unquantized checkpoint's MXFP4 shorthand declares online weights."""
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: family == 100
    )
    config = _dspark_config(
        tmp_path, 1, quantization="mxfp4", speculative=False, native_mxfp4=False
    )
    assert online_weight_quantization(config)
    assert unsupported(config) == QUANT_REASON
