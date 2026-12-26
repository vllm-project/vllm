# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Zamba2 layer naming across target and draft model instances."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch.nn as nn
from transformers import Zamba2Config

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.models import zamba2 as zamba2_mod


class _DummyModule(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.prefix = kwargs.get("prefix", "")

    def tie_weights(self, *args, **kwargs):
        return self


def _install_zamba2_stubs(
    monkeypatch: pytest.MonkeyPatch, static_ctx: dict[str, object]
) -> None:
    def register(prefix: str) -> None:
        if prefix in static_ctx:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_ctx[prefix] = True

    class _FakeAttention(_DummyModule):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            register(kwargs["prefix"])

    class _FakeMambaMixer2(_DummyModule):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            register(kwargs["prefix"])

    monkeypatch.setattr(zamba2_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(zamba2_mod, "Attention", _FakeAttention)
    monkeypatch.setattr(zamba2_mod, "MambaMixer2", _FakeMambaMixer2)
    for attr in (
        "VocabParallelEmbedding",
        "ParallelLMHead",
        "ColumnParallelLinear",
        "MergedColumnParallelLinear",
        "QKVParallelLinear",
        "RowParallelLinear",
        "ReplicatedLinear",
        "RMSNorm",
        "LogitsProcessor",
    ):
        monkeypatch.setattr(zamba2_mod, attr, _DummyModule)
    monkeypatch.setattr(zamba2_mod, "get_rope", lambda *a, **kw: _DummyModule())


def test_zamba2_target_and_draft_use_distinct_layer_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_ctx: dict[str, object] = {}
    _install_zamba2_stubs(monkeypatch, static_ctx)

    cfg = Zamba2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        max_position_embeddings=64,
        layers_block_type=["mamba", "hybrid", "mamba", "hybrid"],
        num_mem_blocks=1,
        mamba_d_state=8,
        mamba_expand=2,
        mamba_ngroups=1,
        n_mamba_heads=4,
        adapter_rank=4,
    )
    current_vllm_config = VllmConfig()
    vllm_config = MagicMock(
        model_config=SimpleNamespace(hf_config=cfg),
        cache_config=current_vllm_config.cache_config,
        quant_config=None,
        scheduler_config=current_vllm_config.scheduler_config,
        compilation_config=current_vllm_config.compilation_config,
    )

    with set_current_vllm_config(current_vllm_config):
        zamba2_mod.Zamba2ForCausalLM(vllm_config=vllm_config, prefix="")
        zamba2_mod.Zamba2ForCausalLM(vllm_config=vllm_config, prefix="draft_model")

    assert {f"model.layers.{i}.mixer" for i in range(4)}.issubset(static_ctx)
    assert {f"draft_model.model.layers.{i}.mixer" for i in range(4)}.issubset(
        static_ctx
    )
    assert {"model.attn.0", "model.attn.1"}.issubset(static_ctx)
    assert {"draft_model.model.attn.0", "draft_model.model.attn.1"}.issubset(static_ctx)


def test_zamba2_model_empty_prefix_avoids_leading_dot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_ctx: dict[str, object] = {}
    _install_zamba2_stubs(monkeypatch, static_ctx)

    cfg = Zamba2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        layers_block_type=["mamba", "hybrid"],
        num_mem_blocks=1,
        mamba_d_state=8,
        mamba_expand=2,
        mamba_ngroups=1,
        n_mamba_heads=4,
        adapter_rank=4,
    )
    current_vllm_config = VllmConfig()
    vllm_config = MagicMock(
        model_config=SimpleNamespace(hf_config=cfg),
        cache_config=current_vllm_config.cache_config,
        quant_config=None,
        scheduler_config=current_vllm_config.scheduler_config,
        compilation_config=current_vllm_config.compilation_config,
    )

    with set_current_vllm_config(current_vllm_config):
        zamba2_mod.Zamba2Model(vllm_config=vllm_config, prefix="")

    assert static_ctx.keys() == {"layers.0.mixer", "layers.1.mixer", "attn.0"}
