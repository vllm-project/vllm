# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import BertConfig, BertModel, BertTokenizerFast

from tests.models.test_adapters import save_st_dense
from tests.models.utils import EmbedModelInfo
from vllm import PoolingParams
from vllm.config import PoolerConfig
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from vllm.inputs import TokensPrompt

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
    from .mteb_embed_utils import mteb_test_embed_models

    mteb_test_embed_models(hf_runner, vllm_runner, model_info)


@pytest.fixture
def residual_dense_checkpoint(tmp_path):
    from sentence_transformers.sentence_transformer.modules import Pooling

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue", "green"]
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
        backbone = BertModel(config, add_pooling_layer=False).eval()
    backbone.save_pretrained(tmp_path)

    pooling = Pooling(word_embedding_dimension=config.hidden_size, pooling_mode="mean")
    pooling_path = tmp_path / "1_Pooling"
    pooling_path.mkdir()
    pooling.save(str(pooling_path))
    rng = torch.Generator().manual_seed(47)
    dense = save_st_dense(
        tmp_path / "2_Dense",
        0.2 * torch.randn(3, config.hidden_size, generator=rng),
        residual_weight=0.3 * torch.randn(3, config.hidden_size, generator=rng),
    )
    modules = [
        ("", "Transformer"),
        ("1_Pooling", "Pooling"),
        ("2_Dense", "Dense"),
        ("3_Normalize", "Normalize"),
    ]
    (tmp_path / "modules.json").write_text(
        json.dumps(
            [
                {"path": path, "type": f"sentence_transformers.models.{kind}"}
                for path, kind in modules
            ]
        )
    )
    return backbone, tokenizer, pooling, dense


@pytest.mark.parametrize("task", ["embed", "token_embed"])
def test_residual_dense_pooling(tmp_path, vllm_runner, residual_dense_checkpoint, task):
    from sentence_transformers.sentence_transformer.modules import Normalize

    backbone, tokenizer, pooling, dense = residual_dense_checkpoint
    batch = tokenizer(["red blue", "green"], padding=True, return_tensors="pt")
    mask = batch.attention_mask.bool()
    prompts = [
        TokensPrompt(prompt_token_ids=ids[keep].tolist())
        for ids, keep in zip(batch.input_ids, mask, strict=True)
    ]
    with torch.inference_mode():
        hidden = backbone(**batch).last_hidden_state
        if task == "embed":
            pooled = pooling({"token_embeddings": hidden, "attention_mask": mask})
            pooled["sentence_embedding"] = dense(pooled["sentence_embedding"])
            expected = list(Normalize()(pooled)["sentence_embedding"])
        else:
            expected = [
                F.normalize(dense(tokens[keep]), dim=-1)
                for tokens, keep in zip(hidden, mask, strict=True)
            ]

    with vllm_runner(
        str(tmp_path),
        runner="pooling",
        dtype="float32",
        enforce_eager=True,
        max_model_len=16,
        max_num_seqs=2,
        pooler_config=PoolerConfig(task=task),
    ) as model:
        outputs = model.llm.encode(
            prompts,
            pooling_task=task,
            pooling_params=PoolingParams(use_activation=True),
        )

    actual = [output.outputs.data for output in outputs]
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference)
    if task == "embed":
        torch.testing.assert_close(actual[0] @ actual[1], expected[0] @ expected[1])
    else:
        torch.testing.assert_close(
            (actual[0] @ actual[1].T).amax(dim=-1).sum(),
            (expected[0] @ expected[1].T).amax(dim=-1).sum(),
        )


@pytest.mark.usefixtures("residual_dense_checkpoint")
def test_residual_dense_pooling_rejects_missing_weight(
    tmp_path, vllm_runner, monkeypatch
):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    folder = tmp_path / "2_Dense"
    path = folder / "model.safetensors"
    incomplete = {"linear.weight": load_file(path)["linear.weight"].clone()}
    save_file(incomplete, path)
    torch.save(incomplete, folder / "pytorch_model.bin")

    try:
        with (
            pytest.raises(
                ValueError,
                match=(
                    r"2_Dense.*model\.safetensors.*residual\.weight"
                    r".*pytorch_model\.bin.*residual\.weight"
                ),
            ),
            vllm_runner(
                str(tmp_path),
                runner="pooling",
                dtype="float32",
                enforce_eager=True,
                max_model_len=16,
            ),
        ):
            pass
    finally:
        cleanup_dist_env_and_memory()
