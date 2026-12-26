# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest
import torch
from runai_model_streamer.safetensors_streamer.streamer_mock import StreamerPatcher
from safetensors.torch import load_file, save_file

from vllm.engine.arg_utils import EngineArgs
from vllm.transformers_utils.repo_utils import hf_api

from .conftest import RunaiDummyExecutor

load_format = "runai_streamer"
test_model = "openai-community/gpt2"


def test_runai_model_loader_download_files_s3_mocked_with_patch(
    vllm_runner,
    tmp_path: Path,
    monkeypatch,
):
    patcher = StreamerPatcher(str(tmp_path))

    test_mock_s3_model = "s3://my-mock-bucket/gpt2/"

    # Download model from HF
    mock_model_dir = f"{tmp_path}/gpt2"
    hf_api().snapshot_download(repo_id=test_model, local_dir=mock_model_dir)

    monkeypatch.setattr(
        "vllm.transformers_utils.runai_utils.runai_list_safetensors",
        patcher.shim_list_safetensors,
    )
    monkeypatch.setattr(
        "vllm.transformers_utils.runai_utils.runai_pull_files",
        patcher.shim_pull_files,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.weight_utils.SafetensorsStreamer",
        patcher.create_mock_streamer,
    )

    engine_args = EngineArgs(
        model=test_mock_s3_model,
        load_format=load_format,
        tensor_parallel_size=1,
    )

    vllm_config = engine_args.create_engine_config()

    executor = RunaiDummyExecutor(vllm_config)
    executor.driver_worker.load_model()


def test_runai_reload_weights_path_from_mocked_s3(tmp_path: Path, monkeypatch):
    # An engine started from object storage keeps the bucket URI in
    # model_config.model_weights. A reload with weights_path must stream the
    # new checkpoint, not re-stream the one the engine started from.
    patcher = StreamerPatcher(str(tmp_path))
    monkeypatch.setattr(
        "vllm.transformers_utils.runai_utils.runai_list_safetensors",
        patcher.shim_list_safetensors,
    )
    monkeypatch.setattr(
        "vllm.transformers_utils.runai_utils.runai_pull_files",
        patcher.shim_pull_files,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.weight_utils.SafetensorsStreamer",
        patcher.create_mock_streamer,
    )

    base_dir = tmp_path / "gpt2"
    hf_api().snapshot_download(
        repo_id=test_model,
        local_dir=str(base_dir),
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
    )
    # Second checkpoint under another prefix: the final layer norm scaled, so a
    # reload that silently re-streams the original bucket is distinguishable.
    tensors = load_file(base_dir / "model.safetensors")
    original = tensors["ln_f.weight"].clone()
    modified = original * 2
    tensors["ln_f.weight"] = modified
    mod_dir = tmp_path / "gpt2-mod"
    mod_dir.mkdir()
    save_file(tensors, mod_dir / "model.safetensors", metadata={"format": "pt"})

    vllm_config = EngineArgs(
        model="s3://my-mock-bucket/gpt2/",
        load_format=load_format,
        tensor_parallel_size=1,
    ).create_engine_config()
    assert vllm_config.model_config.model_weights == "s3://my-mock-bucket/gpt2/"

    executor = RunaiDummyExecutor(vllm_config)
    executor.driver_worker.load_model()
    model = executor.driver_worker.model_runner.get_model()
    (param,) = [p for n, p in model.named_parameters() if n.endswith("ln_f.weight")]

    def current() -> torch.Tensor:
        return param.detach().float().cpu()

    torch.testing.assert_close(current(), original, rtol=1e-2, atol=1e-2)

    # No weights_path: re-stream the checkpoint the engine started from, i.e.
    # the bucket kept in model_weights. Zero the live tensor first so a reload
    # that did nothing is distinguishable from one that streamed the bucket.
    param.data.zero_()
    executor.driver_worker.reload_weights()
    torch.testing.assert_close(current(), original, rtol=1e-2, atol=1e-2)

    # weights_path: the new prefix must win over the stale model_weights.
    executor.driver_worker.reload_weights(weights_path="s3://my-mock-bucket/gpt2-mod/")
    torch.testing.assert_close(current(), modified, rtol=1e-2, atol=1e-2)

    # After the override, a bare reload means the new checkpoint, not the
    # one the engine was started with.
    param.data.zero_()
    executor.driver_worker.reload_weights()
    torch.testing.assert_close(current(), modified, rtol=1e-2, atol=1e-2)


@pytest.fixture
def dense_checkpoint(tmp_path, monkeypatch):
    from transformers import BertConfig, BertModel, BertTokenizer

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(
        "vllm.transformers_utils.runai_utils.get_cache_dir", lambda: tmp_path / "cache"
    )
    patcher = StreamerPatcher(str(tmp_path))
    monkeypatch.setattr(
        "vllm.transformers_utils.runai_utils.runai_pull_files", patcher.shim_pull_files
    )
    monkeypatch.setattr(
        "vllm.transformers_utils.runai_utils.runai_list_safetensors",
        patcher.shim_list_safetensors,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.weight_utils.SafetensorsStreamer",
        patcher.create_mock_streamer,
    )
    root = tmp_path / "embed"
    config = BertConfig(
        hidden_size=64,
        num_attention_heads=1,
        num_hidden_layers=1,
        intermediate_size=128,
        vocab_size=6,
    )
    BertModel(config).save_pretrained(root)
    BertTokenizer(
        vocab={
            token: i
            for i, token in enumerate(
                ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello"]
            )
        }
    ).save_pretrained(root)
    modules = [{"type": "sentence_transformers.models.Dense", "path": "2_Dense"}]
    (root / "modules.json").write_text(json.dumps(modules))
    folder = root / "2_Dense"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"in_features": 64, "out_features": 2, "bias": True})
    )
    save_file(
        {"linear.weight": torch.zeros(2, 64), "linear.bias": torch.tensor([1.0, 0.0])},
        folder / "model.safetensors",
    )
    return "s3://my-mock-bucket/embed/"


def test_runai_dense_embedding(dense_checkpoint, vllm_runner):
    with vllm_runner(
        dense_checkpoint,
        runner="pooling",
        convert="embed",
        load_format=load_format,
        enforce_eager=True,
        dtype="float32",
        max_model_len=128,
    ) as model:
        assert model.embed(["hello"]) == [[1.0, 0.0]]


def test_runai_dense_files(dense_checkpoint):
    config = EngineArgs(
        model=dense_checkpoint,
        runner="pooling",
        convert="embed",
        load_format=load_format,
    ).create_model_config()
    root = Path(config.model)
    assert (root / "2_Dense/model.safetensors").is_file()
    assert not (root / "model.safetensors").exists()
