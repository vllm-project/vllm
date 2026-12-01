# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from transformers import AutoModelForSequenceClassification

from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(
            "vllm/Qwen2.5-1.5B-apeach",
            marks=[
                pytest.mark.core_model,
                pytest.mark.cpu_model,
                pytest.mark.slow_test,
            ],
        ),
    ],
)
@pytest.mark.parametrize("dtype", ["half"] if current_platform.is_rocm() else ["float"])
def test_models(
    hf_runner,
    vllm_runner,
    example_prompts,
    model: str,
    dtype: str,
) -> None:
    with vllm_runner(model, max_model_len=512, dtype=dtype) as vllm_model:
        vllm_outputs = vllm_model.classify(example_prompts)

    with hf_runner(
        model, dtype=dtype, auto_cls=AutoModelForSequenceClassification
    ) as hf_model:
        hf_outputs = hf_model.classify(example_prompts)

    # check logits difference
    for hf_output, vllm_output in zip(hf_outputs, vllm_outputs):
        hf_output = torch.tensor(hf_output)
        vllm_output = torch.tensor(vllm_output)

        # the tolerance value of 1e-2 is selected based on the
        # half datatype tests in
        # tests/models/language/pooling/test_embedding.py
        assert torch.allclose(
            hf_output,
            vllm_output,
            rtol=2e-3 if dtype == "float" else 1e-2,
        )


@pytest.mark.core_model
def test_gliner2_decide_classifies_requested_labels(vllm_runner):
    from vllm import PoolingParams

    with vllm_runner(
        "fastino/GLiNER2.5-Decide", max_model_len=128, dtype="float32"
    ) as runner:
        tokenizer = runner.llm.get_tokenizer()
        schema = ["(", "[P]", "route: Which action?", "("]
        schema += ["[L]", "cancel", "[L]", "refund", ")", ")", "[SEP_TEXT]"]
        pieces = schema + ["please", "cancel", "the", "order", "."]
        encoded = tokenizer(pieces, add_special_tokens=False)["input_ids"]
        ids = [token for piece in encoded for token in piece]
        label_id = tokenizer.convert_tokens_to_ids("[L]")
        labels = [i for i, token in enumerate(ids) if token == label_id]
        assert len(labels) == 2
        outputs = runner.llm.classify(
            [{"prompt_token_ids": ids}] * 2,
            pooling_params=[
                PoolingParams(
                    task="classify",
                    use_activation=False,
                    extra_kwargs={"label_positions": rows},
                )
                for rows in (labels, labels[1:])
            ],
            use_tqdm=False,
        )
    cancel, refund = outputs[0].outputs.probs
    assert cancel > refund
    assert outputs[1].outputs.probs == pytest.approx([refund], abs=1e-5)


@pytest.mark.core_model
def test_selected_token_scores_respect_request_boundaries():
    from dataclasses import replace

    from vllm.model_executor.models.transformers.pooling import SelectedTokenScores
    from vllm.pooling_params import PoolingParams
    from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

    classifier = torch.nn.Linear(2, 1)
    pooler = SelectedTokenScores(classifier, "label_positions")
    hidden = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    warmup = PoolingParams(task="classify")
    scored = PoolingParams(task="classify", extra_kwargs={"label_positions": [1, 0]})
    metadata = PoolingMetadata(
        prompt_lens=torch.tensor([3, 2]),
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=[warmup, scored],
        pooling_states=[PoolingStates(), PoolingStates()],
    )
    metadata.build_pooling_cursor(
        metadata.prompt_lens.numpy(), metadata.prompt_lens, device=hidden.device
    )
    empty, scores = pooler(hidden, metadata)
    assert empty.tolist() == [0.0]
    torch.testing.assert_close(scores, classifier(hidden[[4, 3]]).flatten())
    placeholders = pooler(hidden, replace(metadata, pooling_params=[warmup, warmup]))
    assert [s.tolist() for s in placeholders] == [[0.0], [0.0]]
    # Packed position 3 exists but belongs to the next request.
    invalid = PoolingParams(task="classify", extra_kwargs={"label_positions": [3]})
    with pytest.raises(ValueError, match="label_positions"):
        pooler(hidden, replace(metadata, pooling_params=[invalid, scored]))


@pytest.mark.core_model
def test_bert_model_runner_v2(hf_runner, vllm_runner) -> None:
    model = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    score_inputs = (
        "What is the capital of France?",
        [
            "Paris.",
            "Paris is the capital and largest city of France.",
            "William Shakespeare wrote Hamlet in the early seventeenth century.",
        ],
    )
    prompt_batches = [
        ["short input"],
        [
            "short input",
            "a longer input that exercises mixed sequence lengths",
        ],
    ]

    with hf_runner(
        model, dtype="half", auto_cls=AutoModelForSequenceClassification
    ) as hf_model:
        # HfRunner uses problem_type to preserve the model's
        # sbert_ce_default_activation_function=Identity raw logits.
        hf_model.config.problem_type = "regression"
        hf_outputs = [hf_model.classify(prompts) for prompts in prompt_batches]

    text_1, text_2 = score_inputs
    text_pairs = [[text_1, document] for document in text_2]
    with hf_runner(model, dtype="half", is_cross_encoder=True) as hf_model:
        hf_scores = hf_model.predict(text_pairs).tolist()

    with vllm_runner(
        model,
        runner="pooling",
        dtype="half",
        max_model_len=64,
    ) as vllm_model:
        vllm_outputs = [vllm_model.classify(prompts) for prompts in prompt_batches]
        vllm_scores = vllm_model.score(*score_inputs)

    for hf_batch, vllm_batch in zip(hf_outputs, vllm_outputs):
        hf_tensor = torch.tensor(hf_batch)
        vllm_tensor = torch.tensor(vllm_batch)
        assert vllm_tensor.shape == hf_tensor.shape
        assert torch.allclose(vllm_tensor, hf_tensor, rtol=1e-2, atol=1e-4)

    assert torch.allclose(
        torch.tensor(vllm_scores),
        torch.tensor(hf_scores),
        rtol=1e-2,
        atol=1e-4,
    )


def _save_tiny_cross_encoder(arch: str, path) -> None:
    from transformers import (
        BertTokenizer,
        ElectraConfig,
        ElectraForSequenceClassification,
        GteConfig,
        GteForSequenceClassification,
    )

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", "c", "d"]
    BertTokenizer(vocab={s: i for i, s in enumerate(vocab)}).save_pretrained(path)
    common = dict(
        vocab_size=len(vocab),
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=256,
        max_position_embeddings=64,
        type_vocab_size=2,
        num_labels=1,
        initializer_range=0.12,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        if arch == "electra":
            ElectraForSequenceClassification(ElectraConfig(**common)).save_pretrained(
                path
            )
            return

        assert arch == "gte"
        model = GteForSequenceClassification(GteConfig(**common))

    # GteNew uses the original fused checkpoint format with a "new." prefix.
    weights = {k.replace("gte.", "new."): v for k, v in model.state_dict().items()}
    model.save_pretrained(path, state_dict=weights, save_original_format=True)
    model.config.architectures = ["GteNewForSequenceClassification"]
    model.config.save_pretrained(path)


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA graph replay"
)
@pytest.mark.parametrize("arch", ["electra", "gte"])
def test_cross_encoder_token_type_ids_cudagraph(
    vllm_runner, tmp_path, arch: str
) -> None:
    _save_tiny_cross_encoder(arch, tmp_path)

    def run_scores(enforce_eager: bool) -> tuple[float, ...]:
        with vllm_runner(
            str(tmp_path),
            runner="pooling",
            dtype="half",
            enforce_eager=enforce_eager,
            max_model_len=32,
            max_num_seqs=4,
            max_num_batched_tokens=64,
            compilation_config={
                "prefill_cudagraph_capture_token_sizes": [8, 16],
            },
        ) as model:
            # First two pairs and classify share identical token IDs
            # (`[CLS] a [SEP] b [SEP] c [SEP]`); only `token_type_ids` differ.
            return (
                model.score("a", "b [SEP] c")[0],
                model.score("a [SEP] b", "c")[0],
                model.score("a b c", "d c b a d")[0],
                model.classify(["a [SEP] b [SEP] c"])[0][0],
            )

    eager = run_scores(True)
    assert eager[0] != pytest.approx(eager[1], abs=1e-3)
    assert eager[0] != pytest.approx(eager[3], abs=1e-3)
    assert run_scores(False) == pytest.approx(eager, abs=1e-3)
