# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from transformers import Gemma3nForCausalLM, Gemma3nTextConfig

from vllm import SamplingParams
from vllm.config import (
    CompilationConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CompilationMode
from vllm.inputs import TokensPrompt
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.gemma3n import (
    Gemma3nSelfDecoder,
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


def _tiny_gemma3n_text_config() -> Gemma3nTextConfig:
    return Gemma3nTextConfig(
        architectures=["Gemma3nForCausalLM"],
        vocab_size=128,
        vocab_size_per_layer_input=96,
        hidden_size=64,
        hidden_size_per_layer_input=16,
        intermediate_size=128,
        num_hidden_layers=2,
        num_kv_shared_layers=0,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=["sliding_attention", "full_attention"],
        laurel_rank=16,
        activation_sparsity_pattern=[0.0, 0.0],
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=1,
    )


def _randomize_module(module: torch.nn.Module) -> None:
    with torch.no_grad():
        for param in module.parameters():
            if param.dim() > 1:
                param.normal_(0, 0.3)
            else:
                param.uniform_(0.5, 1.5)


@pytest.mark.cpu_test
def test_gemma3n_self_decoder_computes_per_layer_embeddings(
    dist_init, tmp_path
) -> None:
    """Text-only callers omit `per_layer_inputs`; the decoder must look up
    `embed_tokens_per_layer` from `input_ids`. Explicit PLE tensors, as the
    multimodal wrapper supplies, must still be honored. Profiling runs with
    neither `input_ids` nor `per_layer_inputs` keep the projection-only path."""
    torch.manual_seed(0)
    hf_config = _tiny_gemma3n_text_config()
    hf_config.save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="float32",
            max_model_len=64,
            skip_tokenizer_init=True,
            enforce_eager=True,
        )
    )
    with set_current_vllm_config(vllm_config):
        decoder = Gemma3nSelfDecoder(
            vllm_config=vllm_config,
            decoder_layers=[],
            layer_idx_start=0,
        )
    _randomize_module(decoder)
    process_weights_after_loading(
        decoder, vllm_config.model_config, torch.device("cpu")
    )

    # Token 100 is in the main vocab but outside vocab_size_per_layer_input.
    input_ids = torch.tensor([5, 17, 42, 8, 100], dtype=torch.long)
    positions = torch.arange(input_ids.numel(), dtype=torch.long)
    hidden_states_0 = decoder.embed_input_ids(input_ids)
    per_layer_embeds = decoder.get_per_layer_input_embeddings(input_ids).reshape(
        -1,
        hf_config.num_hidden_layers,
        hf_config.hidden_size_per_layer_input,
    )
    expected = decoder.get_per_layer_inputs(hidden_states_0, per_layer_embeds)

    _, from_input_ids = decoder(input_ids, positions)
    torch.testing.assert_close(from_input_ids, expected)

    _, from_embeds_and_ids = decoder(
        input_ids, positions, inputs_embeds=hidden_states_0
    )
    torch.testing.assert_close(from_embeds_and_ids, expected)

    _, from_explicit = decoder(input_ids, positions, per_layer_inputs=per_layer_embeds)
    torch.testing.assert_close(from_explicit, expected)

    _, profiling = decoder(None, positions, inputs_embeds=hidden_states_0)
    projection_only = decoder.get_per_layer_inputs(hidden_states_0, None)
    torch.testing.assert_close(profiling, projection_only)
    assert not torch.allclose(profiling, expected)


@pytest.mark.cpu_test
def test_gemma3n_for_causal_lm_logprobs_match_hf(vllm_runner, tmp_path) -> None:
    """Serving `Gemma3nForCausalLM` must include per-layer embeddings; omitting
    them produces logprobs far from the HuggingFace reference."""
    torch.manual_seed(0)
    hf_config = _tiny_gemma3n_text_config()
    hf_model = Gemma3nForCausalLM(hf_config).eval()
    with torch.no_grad():
        for param in hf_model.parameters():
            if param.dim() > 1:
                param.normal_(0, 0.3)
            else:
                param.uniform_(0.5, 1.5)
    hf_model.save_pretrained(tmp_path)

    prompt = [5, 17, 42, 8, 63, 30, 11, 77]
    with torch.no_grad():
        expected = (
            hf_model(torch.tensor([prompt])).logits[0, -1].float().log_softmax(-1)
        )

    with vllm_runner(
        str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
        enforce_eager=True,
        max_model_len=64,
        max_logprobs=hf_config.vocab_size,
        kv_cache_memory_bytes=64 * 1024 * 1024,
    ) as llm:
        outputs = llm.llm.generate(
            TokensPrompt(prompt_token_ids=prompt),
            SamplingParams(
                max_tokens=1,
                logprobs=hf_config.vocab_size,
                detokenize=False,
            ),
        )
    logprobs = outputs[0].outputs[0].logprobs[0]
    max_diff = max(
        abs(expected[tok].item() - lp.logprob) for tok, lp in logprobs.items()
    )
    assert max_diff < 1e-4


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
        # Fork fails here when no earlier file switched the process to spawn.
        m.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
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
