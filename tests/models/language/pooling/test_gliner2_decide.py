# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Padded DeBERTa encoders and GLiNER2.5 Decide's trained classification head."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import requests
import torch
from transformers import (
    AutoTokenizer,
    DebertaConfig,
    DebertaModel,
    DebertaV2Config,
    DebertaV2Model,
)

from tests.models.test_utils import raise_if_cuda_sync
from tests.utils import RemoteOpenAIServer
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.gliner2 import Gliner2ForSchemaExtraction
from vllm.model_executor.models.transformers import TransformersPaddedEmbeddingModel
from vllm.pooling_params import PoolingParams
from vllm.transformers_utils.configs.gliner2 import GLiNER2Config
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

pytestmark = pytest.mark.core_model


def _tiny_encoder(
    config_cls=DebertaV2Config, hidden_size=16, num_hidden_layers=1, **kwargs
):
    return config_cls(
        vocab_size=64,
        hidden_size=hidden_size,
        num_attention_heads=4,
        num_hidden_layers=num_hidden_layers,
        intermediate_size=2 * hidden_size,
        max_position_embeddings=32,
        position_biased_input=config_cls is DebertaConfig,
        type_vocab_size=0,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        **kwargs,
    )


def _load_encoder(tmp_path, reference, *, decide=False, budget=None, classifier=None):
    if decide:
        GLiNER2Config(
            encoder_config=reference.config.to_dict(),
            architectures=["Gliner2ForSchemaExtraction"],
            architecture="span",
            counting_layer="count_lstm",
        ).save_pretrained(tmp_path)
    else:
        reference.save_pretrained(tmp_path)
    config = ModelConfig(str(tmp_path), dtype=reference.dtype, runner="pooling")
    model_cls = (
        Gliner2ForSchemaExtraction if decide else TransformersPaddedEmbeddingModel
    )
    assert config.architecture == model_cls.__name__
    assert config.pooler_config and config.pooler_config.seq_pooling_type == "CLS"
    vllm_config = VllmConfig(model_config=config)
    if budget is not None:
        vllm_config.scheduler_config.max_num_batched_tokens = budget
    with set_current_vllm_config(vllm_config):
        model = (
            model_cls(vllm_config=vllm_config)
            .to(reference.device, reference.dtype)
            .eval()
        )
    prefix = "encoder." if decide else ""
    model.load_weights((prefix + k, v) for k, v in reference.state_dict().items())
    if classifier is not None:
        model.load_weights(
            (f"classifier.{k}", v) for k, v in classifier.state_dict().items()
        )
    process_weights_after_loading(model, config, reference.device)
    return model


@pytest.mark.parametrize("decide", [False, True], ids=["deberta-v1", "decide"])
@torch.inference_mode()
def test_bounded_padded_encoder_keeps_requests_independent(tmp_path, dist_init, decide):
    torch.manual_seed(731)
    if decide:
        reference = DebertaV2Model(_tiny_encoder(relative_attention=False))
        lengths = [5, 4, 1]
    else:
        config = _tiny_encoder(
            DebertaConfig, 32, 2, relative_attention=True, pos_att_type=["p2c", "c2p"]
        )
        reference = DebertaModel(config)
        lengths = [32, 3, 1]
    # The scheduled tokens fit the budget but a single right-padded batch does not.
    model = _load_encoder(
        tmp_path, reference.eval(), decide=decide, budget=sum(lengths)
    )
    if not decide:
        assert isinstance(model.model, DebertaModel)
        assert model.model.encoder.relative_attention
        assert model.model.embeddings.position_embeddings is not None
    ids = torch.arange(1, sum(lengths) + 1)
    rows = ids.split(lengths)
    positions = torch.cat([torch.arange(n) for n in lengths])
    padded = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    mask = torch.arange(max(lengths)) < torch.tensor(lengths)[:, None]
    solo = torch.cat([reference(row[None]).last_hidden_state[0] for row in rows])
    batched = reference(padded, attention_mask=mask).last_hidden_state[mask]
    reconstructed = model(input_ids=ids, positions=positions)
    actual = model(
        input_ids=torch.nn.functional.pad(ids, (0, 2)),
        positions=torch.nn.functional.pad(positions, (0, 2)),
        sequence_lengths_cpu=torch.tensor(lengths),
    )
    for expected in (solo, batched):
        torch.testing.assert_close(reconstructed, expected)
        torch.testing.assert_close(actual[:-2], expected)
    assert torch.count_nonzero(actual[-2:]) == 0


def test_decide_scores_only_the_requested_labels(tmp_path, dist_init):
    torch.manual_seed(17)
    classifier = torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)
    )
    model = _load_encoder(
        tmp_path, DebertaV2Model(_tiny_encoder()), decide=True, classifier=classifier
    )
    assert model.pooler.get_supported_tasks() == {"classify"}
    hidden = torch.randn(9, 16)
    metadata = PoolingMetadata(
        prompt_lens=torch.tensor([5, 4]),
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=[
            PoolingParams(task="classify", extra_kwargs={"label_positions": [3, 1, 4]}),
            PoolingParams(task="classify", extra_kwargs={"label_positions": [0, 2]}),
        ],
        pooling_states=[PoolingStates(), PoolingStates()],
    )
    metadata.build_pooling_cursor(
        metadata.prompt_lens.numpy(), metadata.prompt_lens, device=hidden.device
    )
    outputs = model.pooler(hidden, metadata)
    for output, rows in zip(outputs, (hidden[[3, 1, 4]], hidden[[5, 7]]), strict=True):
        torch.testing.assert_close(output, classifier(rows).flatten())

    # Position 5 exists in the packed tensor, but belongs to the second request.
    invalid = PoolingParams(task="classify", extra_kwargs={"label_positions": [5]})
    with pytest.raises(ValueError, match="label_positions"):
        model.pooler(hidden, replace(metadata, pooling_params=[invalid, invalid]))

    warmup = PoolingParams(task="classify")
    outputs = model.pooler(hidden, replace(metadata, pooling_params=[warmup, warmup]))
    assert [out.tolist() for out in outputs] == [[0.0], [0.0]]
    mixed = replace(metadata, pooling_params=[warmup, metadata.pooling_params[1]])
    empty, scored = model.pooler(hidden, mixed)
    assert empty.tolist() == [0.0]
    torch.testing.assert_close(scored, classifier(hidden[[5, 7]]).flatten())


@pytest.mark.parametrize(
    "architecture,device,dtype,conv_kernel_size,modes,share_att_key,relative_attention",
    [
        ("wrapped", "cpu", torch.float32, 0, ["p2c", "c2p"], True, True),
        ("wrapped", "cpu", torch.float32, 3, ["p2c", "c2p"], True, True),
        ("wrapped", "cuda", torch.float32, 0, ["p2c", "c2p"], True, True),
        ("wrapped", "cuda", torch.float16, 0, ["p2c", "c2p"], True, True),
        ("wrapped", "cuda", torch.bfloat16, 0, ["p2c", "c2p"], True, True),
        ("standalone", "cpu", torch.float32, 0, ["c2p", "p2c"], False, True),
        ("standalone", "cpu", torch.float32, 0, ["c2p"], False, True),
        ("standalone", "cpu", torch.float32, 0, ["p2c"], True, True),
        ("standalone", "cpu", torch.float32, 0, [], False, True),
        ("standalone", "cpu", torch.float32, 0, [], False, False),
    ],
)
def test_padded_deberta_matches_transformers_with_ids_and_embeds(
    tmp_path,
    dist_init,
    architecture,
    device,
    dtype,
    conv_kernel_size,
    modes,
    share_att_key,
    relative_attention,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bfloat16 requires Ampere or newer")
    wrapped = architecture == "wrapped"
    torch.manual_seed(42)
    config = _tiny_encoder(
        hidden_size=32 if wrapped else 16,
        num_hidden_layers=2 if wrapped else 1,
        relative_attention=relative_attention,
        pos_att_type=modes,
        share_att_key=share_att_key,
        position_buckets=8 if wrapped else -1,
        norm_rel_ebd="layer_norm" if wrapped else "none",
        conv_kernel_size=conv_kernel_size,
    )
    reference = DebertaV2Model(config).to(device=device, dtype=dtype).eval()
    model = _load_encoder(tmp_path, reference, decide=wrapped)

    # Cover both signs of every bucket transition up to the maximum prompt length.
    width = config.max_position_embeddings
    ids = torch.randint(config.vocab_size, (2, width), device=device)
    lengths = torch.tensor([width, 3])
    valid = torch.arange(width, device=device) < lengths.to(device)[:, None]
    positions = valid.cumsum(1)[valid] - 1
    atol = 1e-5 if device == "cpu" else 3e-2 if dtype == torch.bfloat16 else 3e-3
    with torch.inference_mode():
        embeds = reference.get_input_embeddings()(ids)
        embeds[0, 0, 0] = -1
        for name, tensor in (("input_ids", ids), ("inputs_embeds", embeds)):
            expected = reference(**{name: tensor}, attention_mask=valid.long())
            packed = tensor[valid]
            with raise_if_cuda_sync() if device == "cuda" else nullcontext():
                actual = model(
                    input_ids=packed if name == "input_ids" else None,
                    inputs_embeds=packed if name == "inputs_embeds" else None,
                    positions=positions,
                    sequence_lengths_cpu=lengths,
                )
            torch.testing.assert_close(
                actual, expected.last_hidden_state[valid], atol=atol, rtol=atol
            )


def test_standalone_deberta_public_embed_keeps_prompts_independent(vllm_runner):
    model = "microsoft/deberta-v3-xsmall"
    reference = DebertaV2Model.from_pretrained(model, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts = ["Barack Obama was born in Hawaii.", "Hello!"]
    with torch.inference_mode():
        expected = [
            reference(**tokenizer(text, return_tensors="pt")).last_hidden_state[0, 0]
            for text in prompts
        ]
    del reference
    with vllm_runner(
        model,
        dtype="float32",
        max_model_len=32,
    ) as runner:
        assert (
            runner.llm.llm_engine.model_config.architecture
            == "TransformersPaddedEmbeddingModel"
        )
        outputs = runner.llm.embed(prompts, use_tqdm=False)
    for output, embedding in zip(outputs, expected, strict=True):
        # The default embedding pooler L2-normalizes the first token.
        torch.testing.assert_close(
            torch.tensor(output.outputs.embedding),
            torch.nn.functional.normalize(embedding, dim=0),
            atol=1e-4,
            rtol=1e-4,
        )


def test_decide_scores_a_real_checkpoint(vllm_runner):
    model = "fastino/GLiNER2.5-Decide"
    with vllm_runner(model, max_model_len=128, dtype="float32") as vllm_model:
        tokenizer = vllm_model.llm.get_tokenizer()
        pieces = ["(", "[P]", "route: Which action?", "("]
        pieces += ["[L]", "cancel", "[L]", "refund", ")", ")", "[SEP_TEXT]"]
        pieces += ["please", "cancel", "the", "order", "."]
        encoded = tokenizer(pieces, add_special_tokens=False)["input_ids"]
        positions = [sum(map(len, encoded[:index])) for index in (4, 6)]
        ids = [token_id for chunk in encoded for token_id in chunk]
        output = vllm_model.llm.classify(
            [{"prompt_token_ids": ids}],
            pooling_params=PoolingParams(
                task="classify",
                use_activation=False,
                extra_kwargs={"label_positions": positions},
            ),
            use_tqdm=False,
        )[0]
    logits = torch.tensor(output.outputs.probs)
    assert logits.shape == (2,)
    assert logits[0] > logits[1]


def test_decide_serves_both_endpoints_with_default_flags():
    """Default serving must load the checkpoint and score request-specific labels."""
    model = "fastino/GLiNER2.5-Decide"
    state = "Please cancel my subscription."
    question = {"type": "choice", "instructions": "What does the customer want?"}
    choices = ("cancel", "refund")
    decision = dict(question, name="intent", choices=[{"value": x} for x in choices])
    systemone = dict(question, criteria=dict.fromkeys(choices))
    payloads = {
        "decisions": {"model": model, "input": state, "questions": [decision]},
        "systemone": {
            "model": model,
            "state": state,
            "questions": {"intent": systemone},
        },
    }
    with RemoteOpenAIServer(
        model, [], env_dict={"VLLM_GPU_SYNC_CHECK": "error"}
    ) as server:
        for endpoint, payload in payloads.items():
            response = requests.post(
                server.url_for(f"v1/{endpoint}"),
                json=payload,
                timeout=120,
            )
            assert response.status_code == 200, response.text
            body = response.json()
            answer = body["answers"][0 if endpoint == "decisions" else "intent"]
            assert answer["choice"] == "cancel"
            assert 0 <= answer["confidence"] <= 1
            assert body["usage"]["input_tokens"] > 0
            assert body["usage"]["output_tokens"] == 0
