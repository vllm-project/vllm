# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch

from vllm.config import CompilationConfig, VllmConfig
from vllm.config.compilation import CompilationMode
from vllm.model_executor.models.gemma3n import (
    Gemma3nTextModel,
    _kv_sharing_weights_mapper,
)
from vllm.model_executor.models.gemma4 import (
    Gemma4ForCausalLM,
    _gemma4_layer_weights_mapper,
)
from vllm.model_executor.models.gemma4_dspark import (
    Gemma4DSparkForCausalLM,
    Gemma4DSparkModel,
)

from ....utils import multi_gpu_test
from ...utils import check_logprobs_close

MODELS = ["google/gemma-2-2b", "google/gemma-3-4b-it"]


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize(
    "enabled,has_weights,with_markov",
    [
        pytest.param(True, True, False, id="hidden-only"),
        pytest.param(True, True, True, id="with-markov"),
        pytest.param(True, False, True, id="missing-weights"),
        pytest.param(False, True, True, id="disabled-head"),
    ],
)
def test_gemma4_dspark_loads_confidence_head(
    monkeypatch, enabled, has_weights, with_markov
) -> None:
    """Use checkpoint confidence parameters, or disable an unavailable head."""
    config = SimpleNamespace(
        vocab_size=64,
        hidden_size=8,
        target_layer_ids=[0, 1],
        num_hidden_layers=0,
        rms_norm_eps=1e-6,
        markov_rank=4,
        enable_confidence_head=enabled,
        confidence_head_with_markov=with_markov,
    )
    vllm_config = SimpleNamespace(
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=config),
        ),
    )
    monkeypatch.setattr(Gemma4DSparkModel, "_build_fused_kv_buffers", lambda _: None)
    model = Gemma4DSparkForCausalLM(vllm_config=cast(VllmConfig, vllm_config))
    width = config.hidden_size + (config.markov_rank if with_markov else 0)
    weight = torch.arange(width, dtype=torch.bfloat16).reshape(1, -1) / 16
    bias = torch.tensor([-0.5], dtype=torch.bfloat16)
    loaded = model.load_weights(
        [("confidence_head.proj.weight", weight), ("confidence_head.proj.bias", bias)]
        if has_weights
        else []
    )
    if not (enabled and has_weights):
        assert (model.model.confidence_head is None) is not enabled
        assert not loaded
        return

    assert loaded == {
        "model.confidence_head.proj.weight",
        "model.confidence_head.proj.bias",
    }
    assert model.model.confidence_head.proj.weight.dtype == torch.float32
    hidden = torch.full((3, config.hidden_size), 0.25, dtype=torch.bfloat16)
    markov = torch.full((3, config.markov_rank), -0.5, dtype=torch.bfloat16)
    inputs = torch.cat([hidden, markov], dim=-1) if with_markov else hidden
    expected = (inputs.float() @ weight.float().T + bias.float()).sigmoid().squeeze(-1)
    torch.testing.assert_close(model.compute_confidence(hidden, markov), expected)


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("explicit_target_hidden", [True, False])
def test_gemma4_dspark_narrow_hidden_and_draft_vocab(
    monkeypatch, explicit_target_hidden: bool
) -> None:
    """Narrow hidden_size projects from target_hidden_size, and draft_vocab_size
    sizes lm_head/markov_w2 and loads d2t for draft->target ID remapping."""
    config = SimpleNamespace(
        vocab_size=128,
        draft_vocab_size=64,
        hidden_size=8,
        target_layer_ids=[0, 1, 2],
        num_hidden_layers=0,
        rms_norm_eps=1e-6,
        markov_rank=4,
    )
    if explicit_target_hidden:
        config.target_hidden_size = 16
    vllm_config = SimpleNamespace(
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            get_hidden_size=lambda: 16,
            get_vocab_size=lambda: 128,
        ),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=config),
        ),
    )
    monkeypatch.setattr(Gemma4DSparkModel, "_build_fused_kv_buffers", lambda _: None)
    model = Gemma4DSparkForCausalLM(vllm_config=cast(VllmConfig, vllm_config))

    assert model.model.fc.weight.shape == (8, 16 * 3)
    assert model.lm_head.org_vocab_size == 64
    assert model.lm_head.weight.shape == (64, 8)
    assert model.logits_processor.org_vocab_size == 64
    assert model.model.markov_head.markov_w2.org_vocab_size == 64
    assert model.model.markov_head.markov_w2.weight.shape == (64, 4)
    assert model.draft_id_to_target_id is not None
    assert model.draft_id_to_target_id.shape == (64,)

    target_ids = torch.arange(64) * 2
    d2t = target_ids - torch.arange(64)
    loaded = model.load_weights(
        [
            ("d2t", d2t),
            ("t2d", torch.zeros(128, dtype=torch.bool)),
            ("embed_tokens.weight", torch.zeros(128, 8, dtype=torch.bfloat16)),
            ("lm_head.weight", torch.zeros(64, 8, dtype=torch.bfloat16)),
        ]
    )
    assert loaded == {
        "draft_id_to_target_id",
        "model.embed_tokens.weight",
        "lm_head.weight",
    }
    assert getattr(model, "has_own_lm_head", False) is True
    assert getattr(model, "has_own_embed_tokens", False) is True
    assert torch.equal(model.map_draft_to_target(torch.arange(64)), target_ids)


@pytest.mark.cpu_test
def test_gemma4_attention_mapper() -> None:
    """Layers with a qkv_proj pack q/k/v; `attention_k_eq_v` full-attention
    layers also load K as the V shard, and leave any v_proj such a checkpoint
    ships unmapped so it fails the load rather than silently overwriting V;
    KV-shared layers keep q_proj and drop the K/V tensors original checkpoints
    still ship for them."""
    config = SimpleNamespace(
        num_hidden_layers=3,
        num_kv_shared_layers=1,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
    )
    weights = [
        (f"model.layers.{i}.self_attn.{tensor}.weight", torch.full((2, 2), i + 1.0))
        for i in range(3)
        for tensor in ("q_proj", "k_proj", "k_norm")
    ] + [
        ("model.layers.0.mlp.up_proj.weight", torch.empty(0)),
        ("model.layers.1.self_attn.v_proj.weight", torch.empty(0)),
    ]

    mapper = _gemma4_layer_weights_mapper(config)
    mapped = list(mapper.apply(weights))

    assert [(name, getattr(w, "shard_id", None)) for name, w in mapped] == [
        ("model.layers.0.self_attn.qkv_proj.weight", "q"),
        ("model.layers.0.self_attn.qkv_proj.weight", "k"),
        ("model.layers.0.self_attn.k_norm.weight", None),
        ("model.layers.1.self_attn.qkv_proj.weight", "q"),
        ("model.layers.1.self_attn.qkv_proj.weight", "k"),
        ("model.layers.1.self_attn.qkv_proj.weight", "v"),
        ("model.layers.1.self_attn.k_norm.weight", None),
        ("model.layers.2.self_attn.q_proj.weight", None),
        ("model.layers.0.mlp.gate_up_proj.weight", 1),
        ("model.layers.1.self_attn.v_proj.weight", None),
    ]
    k_weight, v_weight = weights[4][1], mapped[5][1]
    assert torch.equal(v_weight, k_weight) and v_weight is not k_weight


@pytest.mark.cpu_test
def test_gemma4_expert_names_strip_language_model_prefix() -> None:
    """The text-only path reuses the conditional wrapper's checkpoint naming,
    so fused and per-expert tensors reach the experts under `model.*`."""
    prefix = "model.language_model.layers.0."
    weights = [
        (prefix + name, torch.empty(0))
        for name in (
            "experts.gate_up_proj",
            "experts.3.down_proj.weight_packed",
            "router.per_expert_scale",
        )
    ]

    mapped = [
        (name, getattr(w, "shard_id", None))
        for name, w in Gemma4ForCausalLM.hf_to_vllm_mapper.apply(weights)
    ]

    assert mapped == [
        ("model.layers.0.experts.gate_up_proj", None),
        ("model.layers.0.experts.3.down_proj.weight_packed", None),
        ("model.layers.0.router.per_expert_scale", None),
    ]


@pytest.mark.cpu_test
def test_gemma3n_kv_shared_layer_mapper() -> None:
    """Only non-shared layers pack q/k/v into qkv_proj; KV-shared layers keep
    q_proj and drop the redundant K/V tensors original checkpoints ship."""
    config = SimpleNamespace(num_hidden_layers=4, num_kv_shared_layers=2)
    mapper = Gemma3nTextModel.hf_to_vllm_mapper | _kv_sharing_weights_mapper(config)
    weights = [
        (f"layers.{i}.self_attn.{tensor}.weight", torch.empty(0))
        for i in (1, 3)
        for tensor in ("q_proj", "k_proj", "v_proj", "k_norm", "o_proj")
    ]

    mapped = [
        (name, getattr(weight, "shard_id", None))
        for name, weight in mapper.apply(weights)
    ]

    assert mapped == [
        ("layers.1.self_attn.qkv_proj.weight", "q"),
        ("layers.1.self_attn.qkv_proj.weight", "k"),
        ("layers.1.self_attn.qkv_proj.weight", "v"),
        ("layers.1.self_attn.k_norm.weight", None),
        ("layers.1.self_attn.o_proj.weight", None),
        ("layers.3.self_attn.q_proj.weight", None),
        ("layers.3.self_attn.o_proj.weight", None),
    ]


@pytest.mark.parametrize("model", MODELS)
def test_dummy_loader(vllm_runner, monkeypatch, model: str) -> None:
    with monkeypatch.context() as m:
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        with vllm_runner(
            model,
            load_format="dummy",
        ) as llm:
            if model == "google/gemma-3-4b-it":
                normalizers = llm.llm.collective_rpc(
                    lambda self: (
                        self.model_runner.model.language_model.model.normalizer.cpu().item()
                    )  # noqa: E501
                )
                config = llm.llm.llm_engine.model_config.hf_config.text_config
            else:
                normalizers = llm.llm.collective_rpc(
                    lambda self: self.model_runner.model.model.normalizer.cpu().item()
                )
                config = llm.llm.llm_engine.model_config.hf_config
            assert np.allclose(normalizers, config.hidden_size**0.5, rtol=2e-3)


@multi_gpu_test(num_gpus=2)
def test_gemma4_per_layer_embeddings_pipeline_parallel(
    vllm_runner, example_prompts, monkeypatch
) -> None:
    """Stages after the first must use the per-layer embeddings they receive
    from the previous stage, so PP=2 matches PP=1."""
    # The base model continues raw prompts; the -it model ends the turn at once.
    model = "google/gemma-4-E2B"
    text_only = {"image": 0, "audio": 0, "video": 0}
    with vllm_runner(model, limit_mm_per_prompt=text_only) as vllm_model:
        pp1_outputs = vllm_model.generate_greedy_logprobs(example_prompts, 32, 5)

    # KV-shared layers must sit on the same stage as the layers whose KV they
    # read, which the default split breaks. Put layers 13-34 (the two KV
    # source layers 13 and 14 and all 20 KV-shared layers) on stage 2.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "13,22")
    with vllm_runner(
        model, pipeline_parallel_size=2, limit_mm_per_prompt=text_only
    ) as vllm_model:
        pp2_outputs = vllm_model.generate_greedy_logprobs(example_prompts, 32, 5)

    check_logprobs_close(
        outputs_0_lst=pp1_outputs,
        outputs_1_lst=pp2_outputs,
        name_0="pp1",
        name_1="pp2",
    )
