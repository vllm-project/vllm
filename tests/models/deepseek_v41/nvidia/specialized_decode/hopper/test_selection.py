# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 attention selection, query padding and Hopper tile scheduling."""

from types import SimpleNamespace

import pytest

from vllm.models.deepseek_v41.nvidia import model
from vllm.models.deepseek_v41.nvidia.flashmla import (
    DeepseekSparseSWAFlashMLAMetadataBuilder,
    DeepseekV4FlashMLAAttention,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.attention import (
    HopperSWAMetadataBuilder,
)
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def _config(backend=None, pcp=1):
    return SimpleNamespace(
        attention_config=SimpleNamespace(backend=backend),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        lora_config=None,
    )


@pytest.fixture
def sm90(monkeypatch):
    monkeypatch.setattr(model, "is_ampere", lambda: False)
    monkeypatch.setattr(
        model.current_platform,
        "get_device_capability",
        lambda *args, **kwargs: DeviceCapability(9, 0),
    )
    monkeypatch.setattr(
        model.DeepseekV4MegaAttnAttention,
        "is_available_for",
        classmethod(lambda cls, vllm_config: False),
    )


@pytest.mark.parametrize(
    "config",
    [
        _config(),
        _config(backend=AttentionBackendEnum.FLASHMLA_SPARSE_DSV41),
        # Prefill context parallelism keeps the stock layer.
        _config(pcp=2),
    ],
)
def test_sm90_keeps_the_flashmla_layer(sm90, config):
    assert model._select_dsv4_attn_cls(config) is DeepseekV4FlashMLAAttention


@pytest.mark.parametrize(
    ("arch", "heads", "expected"),
    [
        (90, 1, 8),
        (90, 4, 8),
        (90, 8, 8),
        (90, 12, 16),
        (90, 16, 16),
        (90, 20, 32),
        (90, 24, 32),
        (90, 32, 32),
        (90, 33, 64),
        (90, 64, 64),
        (90, 65, 128),
        (90, 128, 128),
        (100, 8, 64),
        (100, 16, 64),
        (100, 32, 64),
        (100, 64, 64),
        (100, 128, 128),
    ],
)
def test_query_padding(monkeypatch, arch, heads, expected):
    monkeypatch.setattr(
        model.current_platform,
        "is_device_capability",
        lambda capability: capability == arch,
    )
    assert DeepseekV4FlashMLAAttention.get_padded_num_q_heads(heads) == expected


def test_no_decode_tile_scheduler(monkeypatch):
    planned = []

    def build_tile_scheduler(self, num_decode_tokens):
        planned.append(num_decode_tokens)
        return {}

    monkeypatch.setattr(
        DeepseekSparseSWAFlashMLAMetadataBuilder,
        "build_tile_scheduler",
        build_tile_scheduler,
    )
    builder = object.__new__(HopperSWAMetadataBuilder)
    assert builder.build_tile_scheduler(48) == {}
    assert planned == [0]
