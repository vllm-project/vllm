# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import glob
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

from vllm.config import EngramConfig, LoadConfig
from vllm.model_executor.model_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_utils import (
    download_weights_from_hf,
    instanttensor_weights_iterator,
    safetensors_weights_iterator,
)
from vllm.platforms import current_platform

_ENGRAM_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


@pytest.fixture
def mock_instanttensor(monkeypatch):
    from vllm.model_executor.model_loader import weight_utils

    native_open = MagicMock()
    reader = native_open.return_value.__enter__.return_value
    reader.total_tensor_size = 0
    reader.tensors.return_value = ()
    monkeypatch.setitem(
        sys.modules, "instanttensor", SimpleNamespace(safe_open=native_open)
    )
    group = SimpleNamespace(world_size=2, device_group=object())
    monkeypatch.setattr(weight_utils, "get_world_group", lambda: group)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "current_device", lambda: 0)
    return native_open, group


@pytest.mark.parametrize(
    ("weight_name", "local_ids", "ep_filter_enabled", "collective"),
    [
        ("mlp.experts.gate_proj.weight", {0}, True, True),
        ("model.embed_tokens.weight", set(), True, True),
        ("mlp.experts.1.gate_proj.weight_scale", {0}, True, True),
        ("mlp.experts.0.gate_proj.weight", {0}, True, False),
        ("mlp.experts.0.gate_proj.weight", set(), True, False),
        # A rank without an expert set, e.g. on a stage without MoE layers,
        # must not load collectively while the filter is on.
        ("mlp.experts.0.gate_proj.weight", None, True, False),
        # With the filter off, every rank loads collectively.
        ("mlp.experts.0.gate_proj.weight", None, False, True),
    ],
)
def test_instanttensor_ep_collective_loading(
    mock_instanttensor,
    tmp_path,
    weight_name,
    local_ids,
    ep_filter_enabled,
    collective,
):
    """Keep fused checkpoints collective and expert decisions rank-independent."""
    native_open, group = mock_instanttensor
    path = tmp_path / "model.safetensors"
    save_file({weight_name: torch.ones(1)}, str(path))

    list(
        instanttensor_weights_iterator(
            [str(path)],
            False,
            local_expert_ids=local_ids,
            ep_filter_enabled=ep_filter_enabled,
        )
    )
    kwargs = native_open.call_args.kwargs
    assert kwargs["process_group"] is (group.device_group if collective else None)


@pytest.mark.parametrize("local_ids", [None, {0}])
@pytest.mark.parametrize("separate_shard", [False, True])
@pytest.mark.parametrize("embedding", ["engram", "ple"])
@pytest.mark.parametrize("cpu_offload", [False, True])
def test_instanttensor_embedding_table_routing(
    mock_instanttensor,
    tmp_path,
    default_vllm_config,
    local_ids,
    separate_shard,
    embedding,
    cpu_offload,
):
    """Route both embedding formats according to CPU offload before GPU sizing."""
    native_open, group = mock_instanttensor
    table_weights = {
        "layers.1.engram.embed.weight": torch.arange(16)
        .reshape(4, 4)
        .to(torch.float8_e4m3fn),
        "layers.1.engram.embed.scale": torch.tensor(
            [0, 127, 128, 254], dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
    }
    gpu_weights = {
        "layers.1.engram.wkv.weight": torch.ones(2),
        "mlp.experts.0.gate_proj.weight": torch.ones(2),
        "mlp.experts.1.gate_proj.weight": torch.full((2,), 2.0),
        "mlp.experts.1.gate_proj.weight_scale": torch.ones(1),
    }
    if embedding == "ple":
        table_weights = {
            f"{_ENGRAM_PREFIX}.shard_{i}.weight": torch.arange(i * 8, (i + 1) * 8)
            .reshape(4, 2)
            .to(torch.float8_e4m3fn)
            for i in range(2)
        }
        gpu_weights.update(
            {
                f"{_ENGRAM_PREFIX}.weight_scale": torch.tensor([0.25]),
                "model.language_model.layers.1.ple.key_proj.weight": torch.ones(2),
                "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": (
                    torch.tensor([3], dtype=torch.int64)
                ),
                "model.other.ngram_embedding.shard_0.weight": torch.ones(2),
            }
        )
    path = tmp_path / "model.safetensors"
    save_file(gpu_weights if separate_shard else gpu_weights | table_weights, path)
    if separate_shard:
        save_file(table_weights, tmp_path / "embedding.safetensors")

    cpu_weights = table_weights if cpu_offload else {}
    expected_gpu = gpu_weights.copy()
    if not cpu_weights:
        expected_gpu.update(table_weights)
    if local_ids is not None:
        del expected_gpu["mlp.experts.1.gate_proj.weight"]

    reader = native_open.return_value.__enter__.return_value
    reader.tensors.return_value = iter(expected_gpu.items())

    default_vllm_config.engram_config = EngramConfig(cpu_offload=cpu_offload)
    loader = DefaultModelLoader(
        LoadConfig(load_format="instanttensor", use_tqdm_on_load=False)
    )
    loader.local_expert_ids = local_ids
    loader.ep_filter_enabled = local_ids is not None
    model_config = SimpleNamespace(model=str(tmp_path), revision=None)
    loaded = list(loader.get_all_weights(model_config, torch.nn.Module()))
    kwargs = native_open.call_args.kwargs
    filtered = bool(cpu_weights) or local_ids is not None
    assert kwargs["process_group"] is (None if filtered else group.device_group)
    assert kwargs["tensor_name_match_mode"] == "exact"
    if filtered:
        assert set(kwargs["tensor_filter"]) == expected_gpu.keys()
    else:
        assert kwargs["tensor_filter"] is None
    expected = expected_gpu | cpu_weights
    assert len(loaded) == len(expected)
    assert dict(loaded).keys() == expected.keys()
    for name, tensor in loaded:
        assert tensor.dtype == expected[name].dtype
        assert tensor.shape == expected[name].shape
        assert torch.equal(tensor.view(torch.uint8), expected[name].view(torch.uint8))
        if name in cpu_weights:
            assert tensor.device.type == "cpu"


@pytest.mark.parametrize(
    "weight_name", ["layers.1.engram.embed.weight", f"{_ENGRAM_PREFIX}.shard_0.weight"]
)
def test_instanttensor_cpu_table_only_checkpoint(
    mock_instanttensor, tmp_path, weight_name
):
    """A source containing only CPU tables needs no GPU buffer."""
    native_open, _ = mock_instanttensor
    path = tmp_path / "engram.safetensors"
    weights = {weight_name: torch.arange(4).reshape(2, 2)}
    save_file(weights, path)

    loaded = dict(
        instanttensor_weights_iterator([str(path)], False, load_engram_on_cpu=True)
    )
    native_open.assert_not_called()
    assert loaded.keys() == weights.keys()
    torch.testing.assert_close(loaded[weight_name], weights[weight_name])


def test_instanttensor_model_and_ep_filters_leave_only_cpu_table(
    mock_instanttensor, tmp_path
):
    native_open, _ = mock_instanttensor
    table = "layers.1.engram.embed.weight"
    weights = {
        table: torch.arange(4).reshape(2, 2),
        "layers.0.engram.embed.weight": torch.zeros(2, 2),
        "mlp.experts.1.gate_proj.weight": torch.ones(2),
    }
    path = tmp_path / "model.safetensors"
    save_file(weights, path)

    loaded = dict(
        instanttensor_weights_iterator(
            [str(path)],
            False,
            local_expert_ids={0},
            ep_filter_enabled=True,
            load_engram_on_cpu=True,
            is_unused_weight=lambda name: name.startswith("layers.0."),
        )
    )
    assert loaded.keys() == {table}
    torch.testing.assert_close(loaded[table], weights[table])
    native_open.assert_not_called()


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="InstantTensor requires NVIDIA GPUs",
)
@pytest.mark.parametrize("load_engram_on_cpu", [False, True])
def test_instanttensor_ep_filter_cuda(tmp_path, load_engram_on_cpu):
    weights = {
        "mlp.experts.0.gate_proj.weight": torch.ones(2),
        "mlp.experts.1.gate_proj.weight": torch.ones(2),
        "mlp.experts.1.gate_proj.weight_scale": torch.ones(1),
        "model.layers[0].attn.weight": torch.ones(2),
        "layers.1.engram.embed.weight": torch.ones(4, 2).to(torch.float8_e4m3fn),
        "layers.1.engram.embed.scale": torch.tensor(
            [0, 127, 128, 254], dtype=torch.uint8
        )
        .view(torch.float8_e8m0fnu)
        .reshape(4, 1),
        f"{_ENGRAM_PREFIX}.shard_0.weight": torch.arange(8)
        .reshape(4, 2)
        .to(torch.float8_e4m3fn),
        f"{_ENGRAM_PREFIX}.weight_scale": torch.tensor([0.25]),
    }
    path = tmp_path / "model.safetensors"
    save_file(weights, str(path))
    loaded = dict(
        instanttensor_weights_iterator(
            [str(path)],
            False,
            local_expert_ids={0},
            ep_filter_enabled=True,
            load_engram_on_cpu=load_engram_on_cpu,
        )
    )
    del weights["mlp.experts.1.gate_proj.weight"]
    cpu_names = set()
    if load_engram_on_cpu:
        cpu_names = {
            "layers.1.engram.embed.weight",
            "layers.1.engram.embed.scale",
            f"{_ENGRAM_PREFIX}.shard_0.weight",
        }
    assert loaded.keys() == weights.keys()
    for name, tensor in loaded.items():
        assert tensor.dtype == weights[name].dtype
        assert torch.equal(
            tensor.cpu().view(torch.uint8), weights[name].view(torch.uint8)
        )
        assert tensor.device.type == ("cpu" if name in cpu_names else "cuda")


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="InstantTensor requires NVIDIA GPUs",
)
def test_instanttensor_model_loader():
    model_dir = download_weights_from_hf(
        "openai-community/gpt2", cache_dir=None, allow_patterns=["*.safetensors"]
    )
    safetensors = glob.glob(f"{model_dir}/*.safetensors")
    assert len(safetensors) > 0

    instanttensor_tensors = {}
    hf_safetensors_tensors = {}

    for name, tensor in instanttensor_weights_iterator(safetensors, True):
        instanttensor_tensors[name] = tensor.to("cpu")

    for name, tensor in safetensors_weights_iterator(safetensors, True):
        hf_safetensors_tensors[name] = tensor

    assert len(instanttensor_tensors) == len(hf_safetensors_tensors)

    for name, instanttensor_tensor in instanttensor_tensors.items():
        assert instanttensor_tensor.dtype == hf_safetensors_tensors[name].dtype
        assert instanttensor_tensor.shape == hf_safetensors_tensors[name].shape
        assert torch.all(instanttensor_tensor.eq(hf_safetensors_tensors[name]))


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="InstantTensor requires NVIDIA GPUs",
)
@pytest.mark.parametrize("selected", [None, {"mtp.layers[0].weight"}, set()])
def test_instanttensor_selected_tensors(tmp_path, selected):
    weights = {
        name: torch.arange(1024, dtype=torch.float32) + index
        for index, name in enumerate(
            ("model.layers.0.weight", "mtp.layers[0].weight", "mtp.layers0.weight")
        )
    }
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    is_unused = None if selected is None else lambda name: name not in selected
    result = dict(
        instanttensor_weights_iterator([str(path)], False, is_unused_weight=is_unused)
    )
    assert result.keys() == (weights.keys() if selected is None else selected)
    for name, tensor in result.items():
        torch.testing.assert_close(tensor.cpu(), weights[name])


if __name__ == "__main__":
    test_instanttensor_model_loader()
