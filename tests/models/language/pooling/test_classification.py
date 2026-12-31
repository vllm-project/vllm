# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForSequenceClassification, ModernBertConfig
from transformers import ModernBertForSequenceClassification as HFModernBertSeqCls

from vllm.config import LoadConfig, ModelConfig, PoolerConfig, VllmConfig
from vllm.config.vllm import set_current_vllm_config
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.modernbert import ModernBertForSequenceClassification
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


def _make_modernbert_seq_cls(
    ckpt_dir: Path, *, with_bias: bool = False, drop_key: str | None = None
) -> tuple[ModernBertForSequenceClassification, VllmConfig, dict[str, torch.Tensor]]:
    cfg = ModernBertConfig(
        architectures=["ModernBertForSequenceClassification"],
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_labels=3,
        classifier_bias=with_bias,
        norm_bias=with_bias,
    )
    cfg.save_pretrained(ckpt_dir)
    state_dict = HFModernBertSeqCls(cfg).state_dict()
    if drop_key is not None:
        del state_dict[drop_key]
    save_file(state_dict, ckpt_dir / "model.safetensors")
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(ckpt_dir),
            runner="pooling",
            convert="none",
            dtype=torch.float32,
            skip_tokenizer_init=True,
            pooler_config=PoolerConfig(),
        )
    )
    with set_current_vllm_config(vllm_config):
        model = ModernBertForSequenceClassification(vllm_config=vllm_config)
    return model, vllm_config, state_dict


@pytest.mark.core_model
@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("with_bias", [False, True])
def test_modernbert_seq_cls_load_weights_tracks_all_params(
    tmp_path: Path, with_bias: bool
) -> None:
    model, vllm_config, state_dict = _make_modernbert_seq_cls(
        tmp_path, with_bias=with_bias
    )
    DefaultModelLoader(LoadConfig()).load_weights(model, vllm_config.model_config)
    assert model.load_weights(state_dict.items()) == {
        name for name, _ in model.named_parameters()
    }
    torch.testing.assert_close(
        model.pooling.dense.weight, state_dict["head.dense.weight"]
    )
    torch.testing.assert_close(model.classifier.weight, state_dict["classifier.weight"])


@pytest.mark.core_model
@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize(
    ("dropped_key", "expected_missing"),
    [
        ("classifier.weight", "classifier.weight"),
        ("head.dense.weight", "pooling.dense.weight"),
        ("model.final_norm.weight", "model.final_norm.weight"),
    ],
)
def test_modernbert_seq_cls_load_weights_rejects_missing_weight(
    tmp_path: Path, dropped_key: str, expected_missing: str
) -> None:
    model, vllm_config, _ = _make_modernbert_seq_cls(tmp_path, drop_key=dropped_key)
    with pytest.raises(ValueError, match="not initialized from checkpoint") as exc:
        DefaultModelLoader(LoadConfig()).load_weights(model, vllm_config.model_config)
    assert f"'{expected_missing}'" in str(exc.value)
