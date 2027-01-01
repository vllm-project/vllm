# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.model_loader import tensorizer

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_serialize_vllm_model_forwards_model_revision(
    monkeypatch: pytest.MonkeyPatch,
):
    @contextlib.contextmanager
    def fake_open_stream(*args, **kwargs):
        yield io.BytesIO()

    snapshot_download = Mock()
    monkeypatch.setattr(tensorizer, "open_stream", fake_open_stream)
    monkeypatch.setattr(tensorizer, "TensorSerializer", Mock())
    monkeypatch.setattr(
        tensorizer,
        "hf_api",
        lambda: SimpleNamespace(snapshot_download=snapshot_download),
    )

    model = torch.nn.Module()
    tensorizer_config = SimpleNamespace(
        _construct_tensorizer_args=lambda: SimpleNamespace(
            tensorizer_uri="/tmp/model.tensors",
            tensorizer_dir="/tmp/out",
            stream_kwargs={},
        ),
        encryption_keyfile=None,
        _is_sharded=False,
        serialization_kwargs=None,
    )
    model_config = SimpleNamespace(
        served_model_name="repo/model",
        revision="pinned-revision",
    )

    tensorizer.serialize_vllm_model(model, tensorizer_config, model_config)

    assert snapshot_download.call_args.args == ("repo/model",)
    assert snapshot_download.call_args.kwargs["revision"] == "pinned-revision"


def test_serialize_extra_artifacts_skips_every_weight_format(
    monkeypatch: pytest.MonkeyPatch,
):
    from huggingface_hub.utils import filter_repo_objects

    snapshot_download = Mock()
    monkeypatch.setattr(
        tensorizer,
        "hf_api",
        lambda: SimpleNamespace(snapshot_download=snapshot_download),
    )
    tensorizer_args = SimpleNamespace(tensorizer_dir="/tmp/out", stream_kwargs={})

    tensorizer.serialize_extra_artifacts(tensorizer_args, "facebook/opt-125m")

    # facebook/opt-125m's files, plus weight formats other repos ship
    # (gpt2 has all three) and tokenizer files that must be kept.
    repo_files = [
        "tf_model.h5",
        "pytorch_model.bin",
        "flax_model.msgpack",
        "onnx/decoder_model.onnx",
        "rust_model.ot",
        "model-q4.gguf",
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "LICENSE.md",
        "README.md",
        ".gitattributes",
        "tokenizer_config.json",
        "config.json",
        "special_tokens_map.json",
        "generation_config.json",
    ]
    downloaded = filter_repo_objects(
        repo_files,
        ignore_patterns=snapshot_download.call_args.kwargs["ignore_patterns"],
    )
    assert sorted(downloaded) == [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
    ]
