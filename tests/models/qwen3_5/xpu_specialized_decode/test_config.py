# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Host-side deployment checks for Qwen3.5 XPU specialized decode."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.models.qwen3_5.xpu.specialized_decode import config as specialized_config

pytestmark = pytest.mark.cpu_test

CPU_OFFLOAD_CONNECTORS = ("SimpleCPUOffloadConnector", "OffloadingConnector")


def _deployment_config(
    kv_connector: str | None = None,
    kv_connector_extra_config: dict | None = None,
    *,
    enable_prefix_caching: bool = False,
):
    kv_transfer_config = (
        KVTransferConfig(
            kv_connector=kv_connector,
            kv_role="kv_both",
            kv_connector_extra_config=kv_connector_extra_config or {},
        )
        if kv_connector is not None
        else None
    )
    return SimpleNamespace(
        additional_config={"decode_backend": "latency_specialized"},
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=2048,
                moe_intermediate_size=512,
                shared_expert_intermediate_size=512,
                num_experts=256,
                num_experts_per_tok=8,
                num_hidden_layers=40,
            ),
            dtype=torch.float16,
            quantization="fp8_per_tensor",
            multimodal_config=None,
            enable_sleep_mode=False,
            enable_prompt_embeds=False,
            max_model_len=40960,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            use_sequence_parallel_moe=False,
            enable_dbo=False,
            ubatch_size=1,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            cache_dtype="auto",
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            use_replayssm=False,
            kv_sharing_fast_prefill=False,
            enable_extensible_kv_cache=False,
        ),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        lora_config=None,
        speculative_config=None,
        weight_transfer_config=None,
        kernel_config=SimpleNamespace(linear_backend="auto"),
        compilation_config=SimpleNamespace(mode=0, cudagraph_mode=CUDAGraphMode.NONE),
        kv_transfer_config=kv_transfer_config,
    )


@pytest.fixture(autouse=True)
def deployment_failure(monkeypatch):
    """Keep device checks out of the host tests and expose TP-agreed failures."""
    monkeypatch.setattr(specialized_config.current_platform, "is_xpu", lambda: False)

    def fail(reasons):
        raise ValueError("\n".join(reasons))

    monkeypatch.setattr(specialized_config, "agree", fail)


def _deployment_error(config) -> str:
    with pytest.raises(ValueError) as error:
        specialized_config.validate_deployment(config)
    return str(error.value)


@pytest.mark.parametrize("connector", CPU_OFFLOAD_CONNECTORS)
def test_rejects_direct_cpu_offload_connector(connector):
    config = _deployment_config(connector)
    assert _deployment_error(config) == (
        "requires XPU\n"
        f"KV connector {connector} is unqualified on Qwen3.5 XPU specialized "
        "decode: cannot restore CPU KV in this path's cache configuration"
    )


@pytest.mark.parametrize("connector", CPU_OFFLOAD_CONNECTORS)
@pytest.mark.parametrize("nested", [False, True])
def test_rejects_cpu_offload_connector_in_multi_connector(connector, nested):
    child = {"kv_connector": connector, "kv_role": "kv_both"}
    if nested:
        child = {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": [child]},
        }
    config = _deployment_config(
        "MultiConnector",
        {
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                child,
            ]
        },
    )
    assert _deployment_error(config) == (
        "requires XPU\n"
        f"KV connector {connector} is unqualified on Qwen3.5 XPU specialized "
        "decode: cannot restore CPU KV in this path's cache configuration"
    )


@pytest.mark.parametrize(
    ("connector", "extra_config"),
    [
        ("NixlConnector", None),
        ("UMBPStoreConnector", None),
        (
            "MultiConnector",
            {
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                    {"kv_connector": "UMBPStoreConnector", "kv_role": "kv_both"},
                ]
            },
        ),
    ],
)
def test_admits_other_qualified_connectors(connector, extra_config):
    config = _deployment_config(connector, extra_config)
    assert _deployment_error(config) == "requires XPU"


def test_preserves_layerwise_hook_rejection():
    config = _deployment_config("ExampleConnector")
    assert _deployment_error(config) == (
        "requires XPU\n"
        "KV connector ExampleConnector requires wait_for_layer_load and "
        "save_kv_layer, which fused decode paths do not call"
    )


def test_preserves_prefix_caching_restriction():
    config = _deployment_config(enable_prefix_caching=True)
    assert _deployment_error(config) == "requires XPU\nprefix caching is unqualified"
