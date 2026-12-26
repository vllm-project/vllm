# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for bidirectional sliding window sizing in the Transformers backend."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import transformers
from packaging.version import Version

from vllm.model_executor.layers.attention import attention as attn_mod
from vllm.model_executor.layers.attention import encoder_only_attention as eo_attn_mod
from vllm.model_executor.models.config import Gemma3TextModelConfig
from vllm.model_executor.models.transformers.base import Base


def _capture_attn_kwargs(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    recorded: list[dict] = []

    def record_init(self, *args, **kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(attn_mod.Attention, "__init__", record_init)
    monkeypatch.setattr(eo_attn_mod.EncoderOnlyAttention, "__init__", record_init)
    return recorded


def _make_backend_stub(text_config: SimpleNamespace, attn_cls: type) -> MagicMock:
    num_layers = text_config.num_hidden_layers
    fusers = {i: (f"layers.{i}.self_attn", MagicMock()) for i in range(num_layers)}
    for _, (_, fuser) in fusers.items():
        fuser.scale.return_value = 0.125
        fuser.sinks.return_value = None

    model = MagicMock(
        text_config=text_config,
        attention_fusers=fusers,
        fusers={f"layers.{i}.self_attn": [] for i in range(num_layers)},
    )
    model._pp_indices.return_value = (0, num_layers)
    model._get_attn_cls.return_value = attn_cls
    model.model_config.get_head_size.return_value = 64
    model.model_config.get_num_kv_heads.return_value = 4
    model.model_config.get_num_attention_heads.return_value = 4
    return model


def test_encoder_only_sliding_window_adds_query_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _capture_attn_kwargs(monkeypatch)
    text_config = SimpleNamespace(
        num_hidden_layers=2,
        layer_types=["full_attention", "sliding_attention"],
        sliding_window=128,
        is_causal=False,
    )
    model = _make_backend_stub(text_config, eo_attn_mod.EncoderOnlyAttention)

    Base._create_attention_instances(model)

    assert len(recorded) == 2
    assert "per_layer_sliding_window" not in recorded[0]
    assert recorded[1]["per_layer_sliding_window"] == 129


def test_decoder_sliding_window_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _capture_attn_kwargs(monkeypatch)
    text_config = SimpleNamespace(
        num_hidden_layers=2,
        layer_types=["full_attention", "sliding_attention"],
        sliding_window=128,
        is_causal=True,
    )
    model = _make_backend_stub(text_config, attn_mod.Attention)

    Base._create_attention_instances(model)

    assert len(recorded) == 2
    assert "per_layer_sliding_window" not in recorded[0]
    assert recorded[1]["per_layer_sliding_window"] == 128


@pytest.mark.parametrize(
    "attn_cls", [eo_attn_mod.EncoderOnlyAttention, attn_mod.Attention]
)
def test_sliding_window_none_is_preserved(
    monkeypatch: pytest.MonkeyPatch, attn_cls: type
) -> None:
    recorded = _capture_attn_kwargs(monkeypatch)
    text_config = SimpleNamespace(
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        sliding_window=None,
    )
    model = _make_backend_stub(text_config, attn_cls)

    Base._create_attention_instances(model)

    assert len(recorded) == 1
    assert recorded[0]["per_layer_sliding_window"] is None


def test_gemma3_bidirectional_sliding_window_not_double_incremented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _capture_attn_kwargs(monkeypatch)
    hf_config = SimpleNamespace(
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        sliding_window=128,
        use_bidirectional_attention=True,
    )
    model_config = SimpleNamespace(hf_config=hf_config)

    Gemma3TextModelConfig.verify_and_update_model_config(model_config)
    expected = 129 if Version(transformers.__version__).release >= (5, 27) else 128
    assert hf_config.sliding_window == expected
    assert hf_config.is_causal is False

    model = _make_backend_stub(hf_config, eo_attn_mod.EncoderOnlyAttention)
    Base._create_attention_instances(model)

    assert len(recorded) == 1
    assert recorded[0]["per_layer_sliding_window"] == expected


def test_gemma3_config_update_handles_none_sliding_window() -> None:
    hf_config = SimpleNamespace(
        sliding_window=None,
        use_bidirectional_attention=True,
    )
    model_config = SimpleNamespace(hf_config=hf_config)

    Gemma3TextModelConfig.verify_and_update_model_config(model_config)

    assert hf_config.sliding_window is None
    assert hf_config.is_causal is False
