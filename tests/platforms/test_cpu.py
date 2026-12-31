# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.platforms.cpu import CpuPlatform
from vllm.v1.attention.backend import AttentionBackend


class _FakeModel:
    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        state_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }.get(vllm_config.cache_config.mamba_ssm_cache_dtype, torch.float32)
        return torch.float32, state_dtype


class _FakeRegistry:
    @staticmethod
    def resolve_model_cls(
        architecture: str,
        model_config: SimpleNamespace,
    ) -> tuple[type[_FakeModel], str]:
        return _FakeModel, architecture


def _cpu_config(
    cache_config: CacheConfig,
    *,
    model_type: str,
    resolved_dtype: str,
    architecture: str | None = None,
    layer_types: tuple[str, ...] = ("linear_attention",),
) -> VllmConfig:
    model_config = SimpleNamespace(
        architecture=architecture or model_type,
        has_inner_state=True,
        use_mla=False,
        hf_config=SimpleNamespace(model_type=model_type),
        hf_text_config=SimpleNamespace(
            model_type=model_type,
            layer_types=layer_types,
        ),
        registry=_FakeRegistry,
    )
    config = VllmConfig(cache_config=cache_config)
    config.model_config = model_config
    cache_config.mamba_ssm_cache_dtype = resolved_dtype
    return config


@pytest.mark.parametrize(
    (
        "model_type",
        "requested_dtype",
        "resolved_dtype",
        "layer_types",
        "expected_dtype",
    ),
    [
        pytest.param(
            "qwen3_5",
            "bfloat16",
            "bfloat16",
            ("linear_attention",),
            "bfloat16",
            id="gdn-explicit-bf16",
        ),
        pytest.param(
            "qwen3_5",
            "float16",
            "float16",
            ("linear_attention",),
            "float16",
            id="gdn-explicit-fp16",
        ),
        pytest.param(
            "qwen3_5",
            "auto",
            "bfloat16",
            ("linear_attention",),
            "bfloat16",
            id="gdn-model-bf16",
        ),
        pytest.param(
            "qwen3_5",
            "auto",
            "float16",
            ("linear_attention",),
            "float16",
            id="gdn-model-fp16",
        ),
        pytest.param(
            "nemotron_h",
            "auto",
            "bfloat16",
            ("mamba",),
            "float32",
            id="unsupported-model-bf16",
        ),
        pytest.param(
            "nemotron_h",
            "auto",
            "float16",
            ("mamba",),
            "float32",
            id="unsupported-model-fp16",
        ),
        pytest.param(
            "nemotron_h",
            "bfloat16",
            "bfloat16",
            ("mamba",),
            "float32",
            id="unsupported-explicit-bf16",
        ),
        pytest.param(
            "nemotron_h",
            "float16",
            "float16",
            ("mamba",),
            "float32",
            id="unsupported-explicit-fp16",
        ),
    ],
)
def test_cpu_accelerated_gdn_dtype_policy(
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
    requested_dtype: str,
    resolved_dtype: str,
    layer_types: tuple[str, ...],
    expected_dtype: str,
) -> None:
    monkeypatch.setattr("torch.cpu._is_avx512_bf16_supported", lambda: True)
    cache_config = CacheConfig(mamba_ssm_cache_dtype=requested_dtype)
    config = _cpu_config(
        cache_config,
        model_type=model_type,
        resolved_dtype=resolved_dtype,
        layer_types=layer_types,
    )

    CpuPlatform.check_and_update_config(config)
    assert cache_config.mamba_ssm_cache_dtype == expected_dtype


@pytest.mark.parametrize(
    (
        "connector",
        "extra_config",
        "explicit_layout",
        "avx512_bf16_supported",
        "expected_layout",
    ),
    [
        pytest.param("NixlConnector", None, None, True, "DS", id="nixl"),
        pytest.param("NixlPullConnector", None, None, True, "DS", id="nixl-pull"),
        pytest.param("NixlPushConnector", None, None, True, "DS", id="nixl-push"),
        pytest.param(
            "MultiConnector",
            {
                "connectors": [
                    {
                        "kv_connector": "ExampleConnector",
                        "kv_connector_extra_config": {},
                    },
                    {
                        "kv_connector": "NixlConnector",
                        "kv_connector_extra_config": {},
                    },
                ]
            },
            None,
            True,
            "DS",
            id="multi-nixl",
        ),
        pytest.param("NixlConnector", None, "SD", True, "SD", id="explicit-override"),
        pytest.param("OffloadingConnector", None, None, True, "SD", id="non-nixl"),
        pytest.param(
            "OffloadingConnector", None, None, False, None, id="non-nixl-no-avx"
        ),
    ],
)
def test_cpu_conv_state_layout_selection(
    monkeypatch: pytest.MonkeyPatch,
    connector: str,
    extra_config: dict | None,
    explicit_layout: str | None,
    avx512_bf16_supported: bool,
    expected_layout: str | None,
) -> None:
    layout_env = "VLLM_SSM_CONV_STATE_LAYOUT"
    monkeypatch.setattr(
        "torch.cpu._is_avx512_bf16_supported",
        lambda: avx512_bf16_supported,
    )

    kv_transfer_config = KVTransferConfig(
        kv_connector=connector,
        kv_connector_extra_config=extra_config or {},
        kv_role="kv_both",
    )
    config = _cpu_config(
        CacheConfig(mamba_ssm_cache_dtype="float32"),
        model_type="qwen3_5",
        resolved_dtype="float32",
    )
    config.kv_transfer_config = kv_transfer_config
    monkeypatch.delenv(layout_env, raising=False)
    if explicit_layout is not None:
        monkeypatch.setenv(layout_env, explicit_layout)

    CpuPlatform.check_and_update_config(config)
    assert os.environ.get(layout_env) == expected_layout


@pytest.mark.parametrize(
    ("backend_names", "extra_kwargs", "env_layout", "expected"),
    [
        pytest.param(("cpu", "gdn"), {}, None, 256, id="cpu-gdn"),
        pytest.param(
            ("cpu", "gdn", "ple_short_conv"), {}, None, 256, id="cpu-gdn-ple-short-conv"
        ),
        pytest.param(
            ("cpu", "gdn"),
            {"mamba_page_size": 6144},
            None,
            128,
            id="small-state-no-256-floor",
        ),
        pytest.param(("cpu", "mamba2"), {}, None, None, id="cpu-mamba2"),
        pytest.param(("cpu", "gdn", "mamba2"), {}, None, None, id="cpu-gdn-mamba2"),
        pytest.param(("cpu", "amx_mla"), {}, None, None, id="cpu-amx-mla"),
        pytest.param(("cpu", "gdn"), {}, "LBHNC", None, id="explicit-lbhnc-override"),
        pytest.param(
            ("cpu", "gdn"),
            {
                "kv_transfer_config": KVTransferConfig(
                    kv_connector="NixlConnector", kv_role="kv_both"
                )
            },
            None,
            None,
            id="nixl-connector",
        ),
        pytest.param(
            ("cpu", "gdn"), {"pipeline_parallel_size": 2}, None, None, id="pp2"
        ),
        pytest.param(
            ("cpu", "gdn"),
            {"disable_hybrid_kv_cache_manager": True},
            None,
            None,
            id="disable-hma",
        ),
        pytest.param(
            ("cpu", "gdn"),
            {"block_size": 96, "user_specified_block_size": True},
            None,
            128,
            id="user-block-96-rounds-to-128",
        ),
    ],
)
def test_cpu_packed_hybrid_block_size(
    monkeypatch: pytest.MonkeyPatch,
    backend_names: tuple[str, ...],
    extra_kwargs: dict,
    env_layout: str | None,
    expected: int | None,
) -> None:
    import vllm.v1.attention.backends.mamba2_attn as mamba2_attn
    from vllm.config import ParallelConfig, SchedulerConfig
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
    from vllm.v1.attention.backends.mla.amx_mla import AMXMLABackend
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend

    class _BackendLayer(AttentionLayerBase):
        def __init__(self, backend_cls: type[AttentionBackend]) -> None:
            self._backend_cls = backend_cls

        def get_attn_backend(self) -> type[AttentionBackend]:
            return self._backend_cls

        def get_kv_cache_config(self, vllm_config: VllmConfig):
            return None

    monkeypatch.setattr(mamba2_attn, "current_platform", CpuPlatform())
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    if env_layout is not None:
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", env_layout)

    registry: dict[str, type[AttentionBackend]] = {
        "cpu": CPUAttentionBackend,
        "gdn": GDNAttentionBackend,
        "ple_short_conv": PleShortConvAttentionBackend,
        "mamba2": mamba2_attn.Mamba2AttentionBackend,
        "amx_mla": AMXMLABackend,
    }
    cache_config = CacheConfig(block_size=extra_kwargs.get("block_size", 128))
    cache_config.user_specified_block_size = extra_kwargs.get(
        "user_specified_block_size", False
    )
    config = VllmConfig(
        cache_config=cache_config,
        parallel_config=ParallelConfig(
            pipeline_parallel_size=extra_kwargs.get("pipeline_parallel_size", 1)
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
            disable_hybrid_kv_cache_manager=extra_kwargs.get(
                "disable_hybrid_kv_cache_manager", False
            ),
        ),
        kv_transfer_config=extra_kwargs.get("kv_transfer_config"),
    )
    config.model_config = SimpleNamespace(is_hybrid=True, use_mla=False)
    for idx, name in enumerate(backend_names):
        config.compilation_config.static_forward_context[f"layer.{idx}"] = (
            _BackendLayer(registry[name])
        )
    assert (
        CpuPlatform._packed_hybrid_block_size(
            config,
            extra_kwargs.get("attn_page_size_1_token", 2048),
            extra_kwargs.get("mamba_page_size", 1_085_440),
            64,
        )
        == expected
    )
