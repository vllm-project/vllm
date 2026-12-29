# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch

from tests.config_utils import create_test_model_config
from vllm.model_executor.model_loader import tensorizer
from vllm.model_executor.model_loader.tensorizer_loader import TensorizerLoader

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.mark.parametrize("alias", ["local-alias", ["first", "second"]])
def test_export_local_model_with_serving_alias(tmp_path, monkeypatch, alias):
    source = tmp_path / "model"
    source.mkdir()
    output = tmp_path / "export"
    artifacts = {"config.json": b'{"model_type":"llama"}', "tokenizer.json": b"{}"}
    for name, data in artifacts.items():
        (source / name).write_bytes(data)
    for name in (
        "weights.pt",
        "model.safetensors",
        "pytorch_model.bin",
        "model.tensors",
        "old.tensors",
        "data.cache",
        ".gitattributes",
        "README.md",
    ):
        (source / name).write_bytes(b"stale")
    (source / "nested").mkdir()
    (source / "nested" / "extra.json").write_bytes(b"{}")

    model_config = create_test_model_config()
    model_config.model = str(source)
    model_config.served_model_name = alias
    hf_api = Mock()
    monkeypatch.setattr(tensorizer, "hf_api", hf_api)
    TensorizerLoader.save_model(
        torch.nn.Linear(2, 2),
        tensorizer.TensorizerConfig(tensorizer_dir=str(output)),
        model_config,
    )

    hf_api.assert_not_called()
    assert {p.name for p in output.iterdir()} == {*artifacts, "model.tensors"}
    for name, data in artifacts.items():
        assert (output / name).read_bytes() == data
    assert (output / "model.tensors").stat().st_size > len(b"stale")


def test_export_extra_artifacts_in_place_preserves_files(tmp_path, monkeypatch):
    files = {"config.json": b'{"model_type":"llama"}', "model.tensors": b"weights"}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    output = tmp_path / "alias"
    output.symlink_to(tmp_path, target_is_directory=True)
    config = tensorizer.TensorizerConfig(tensorizer_uri=str(output / "model.tensors"))
    hf_api = Mock()
    monkeypatch.setattr(tensorizer, "hf_api", hf_api)

    tensorizer.serialize_extra_artifacts(
        tensorizer.TensorizerArgs(config), str(tmp_path)
    )

    hf_api.assert_not_called()
    for name, data in files.items():
        assert (tmp_path / name).read_bytes() == data
