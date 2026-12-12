# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import BertConfig, BertModel, BertTokenizerFast

from tests.models.utils import EmbedModelInfo
from vllm import PoolingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

from .mteb_embed_utils import mteb_test_embed_models

# ST models with projector (Dense) layers
ST_PROJECTOR_MODELS = [
    EmbedModelInfo(
        "TencentBAC/Conan-embedding-v1",
        architecture="BertModel",
        mteb_score=0.688611955,
        mteb_tol=2e-3,
        seq_pooling_type="MEAN",
        attn_type="encoder_only",
        is_prefix_caching_supported=False,
        is_chunked_prefill_supported=False,
        enable_test=True,
    ),
    EmbedModelInfo(
        "google/embeddinggemma-300m",
        architecture="Gemma3TextModel",
        mteb_score=0.7473819294684156,
        mteb_tol=2e-3,
        seq_pooling_type="MEAN",
        attn_type="encoder_only",
        is_prefix_caching_supported=False,
        is_chunked_prefill_supported=False,
        enable_test=True,
    ),
]


@pytest.mark.flaky(reruns=2)
@pytest.mark.parametrize("model_info", ST_PROJECTOR_MODELS)
def test_embed_models_mteb(hf_runner, vllm_runner, model_info: EmbedModelInfo) -> None:
    mteb_test_embed_models(hf_runner, vllm_runner, model_info)


@pytest.fixture
def tiny_bert_checkpoint(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello"]
    tokenizer = BertTokenizerFast(vocab={token: i for i, token in enumerate(vocab)})
    tokenizer.save_pretrained(tmp_path)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        intermediate_size=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = BertModel(config, add_pooling_layer=False).eval()
    model.save_pretrained(tmp_path)
    return model, tokenizer


def test_embed_requires_declared_projector_weights(
    tmp_path, tiny_bert_checkpoint, vllm_runner, monkeypatch
):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    (tmp_path / "modules.json").write_text(
        json.dumps(
            [
                {"type": "sentence_transformers.models.Dense", "path": folder}
                for folder in ("2_Dense", "3_Dense")
            ]
        )
    )
    for folder, in_features, out_features in (("2_Dense", 32, 4), ("3_Dense", 4, 3)):
        module_path = tmp_path / folder
        module_path.mkdir()
        (module_path / "config.json").write_text(
            json.dumps(
                {
                    "in_features": in_features,
                    "out_features": out_features,
                    "bias": folder == "3_Dense",
                }
            )
        )
    save_file(
        {"linear.weight": torch.eye(4, 32)}, tmp_path / "2_Dense/model.safetensors"
    )
    weight = torch.eye(3, 4).roll(1, dims=1)
    weight_path = tmp_path / "3_Dense/model.safetensors"
    save_file({"linear.weight": weight}, weight_path)

    runner_kwargs = dict(
        runner="pooling",
        dtype="float32",
        enforce_eager=True,
        max_model_len=16,
    )
    try:
        with (
            pytest.raises(
                ValueError, match=r"3_Dense.*Missing required bias 'linear\.bias'"
            ),
            vllm_runner(str(tmp_path), **runner_kwargs),
        ):
            pass
    finally:
        cleanup_dist_env_and_memory()

    bias = torch.tensor([1.0, -2.0, 3.0])
    save_file({"linear.weight": weight, "linear.bias": bias}, weight_path)
    prompt = "hello"
    with vllm_runner(str(tmp_path), **runner_kwargs) as model:
        embeddings = model.embed(
            [prompt], pooling_params=PoolingParams(use_activation=False)
        )
    hf_model, tokenizer = tiny_bert_checkpoint
    with torch.inference_mode():
        expected = hf_model(**tokenizer(prompt, return_tensors="pt")).last_hidden_state
    expected = expected[:, 0, 1:4] + bias
    torch.testing.assert_close(torch.tensor(embeddings), expected)
