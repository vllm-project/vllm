# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import glob
import sys
import tempfile
import types
from datetime import timedelta
from pathlib import Path

import huggingface_hub.constants
import pytest
import torch
from safetensors.torch import load_file, save_file

from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.weight_utils import (
    download_weights_from_hf,
    fastsafetensors_weights_iterator,
    safetensors_weights_iterator,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize("early_close", [False, True])
def test_fastsafetensors_releases_distributed_group(monkeypatch, early_close):
    events = []
    loaders = []
    loader_group = object()
    configured_timeout = timedelta(seconds=17)

    class FakeParallelLoader:
        def __init__(self, pg, **kwargs):
            self.pg = pg
            loaders.append(self)

        def iterate_weights(self):
            yield "weight", torch.tensor(0)

        def close(self):
            events.append("close")

    monkeypatch.setattr(
        "fastsafetensors.parallel_loader.ParallelLoader", FakeParallelLoader
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(weight_utils, "in_single_pp_stage", lambda: False)
    monkeypatch.setattr(current_platform, "current_device", lambda: 0)
    monkeypatch.setattr(
        weight_utils, "get_distributed_timeout_or_none", lambda: configured_timeout
    )

    def new_group(ranks, timeout, group_desc):
        assert ranks == [0, 1]
        assert timeout is configured_timeout
        assert group_desc == "fastsafetensors_load"
        events.append("create")
        return loader_group

    def destroy_process_group(group):
        assert group is loader_group
        events.append("destroy")

    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(
        torch.distributed, "destroy_process_group", destroy_process_group
    )

    weights = fastsafetensors_weights_iterator(["model.safetensors"], False)
    if early_close:
        next(weights)
        weights.close()
    else:
        list(weights)

    assert loaders[0].pg is loader_group
    assert events == ["create", "close", "destroy"]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)
@pytest.mark.parametrize("queue_size", [0, 1])
def test_fastsafetensors_model_loader(monkeypatch, queue_size):
    monkeypatch.setenv("VLLM_FASTSAFETENSORS_QUEUE_SIZE", str(queue_size))
    with tempfile.TemporaryDirectory() as tmpdir:
        huggingface_hub.constants.HF_HUB_OFFLINE = False
        download_weights_from_hf(
            "openai-community/gpt2", allow_patterns=["*.safetensors"], cache_dir=tmpdir
        )
        safetensors = glob.glob(f"{tmpdir}/**/*.safetensors", recursive=True)
        assert len(safetensors) > 0

        fastsafetensors_tensors = {}
        hf_safetensors_tensors = {}

        for name, tensor in fastsafetensors_weights_iterator(safetensors, True):
            fastsafetensors_tensors[name] = tensor

        for name, tensor in safetensors_weights_iterator(safetensors, True):
            hf_safetensors_tensors[name] = tensor

        assert len(fastsafetensors_tensors) == len(hf_safetensors_tensors)

        for name, fastsafetensors_tensor in fastsafetensors_tensors.items():
            fastsafetensors_tensor = fastsafetensors_tensor.to("cpu")
            assert fastsafetensors_tensor.dtype == hf_safetensors_tensors[name].dtype
            assert fastsafetensors_tensor.shape == hf_safetensors_tensors[name].shape
            assert torch.all(fastsafetensors_tensor.eq(hf_safetensors_tensors[name]))


def _install_fake_parallel_loader(monkeypatch, recorded_files: list[list[str]]):
    """Install a lightweight fake fastsafetensors.parallel_loader.ParallelLoader."""

    class _FakeParallelLoader:
        def __init__(self, *, hf_weights_files, **_kwargs):
            self.hf_weights_files = list(hf_weights_files)
            recorded_files.append(list(hf_weights_files))

        def iterate_weights(self):
            for path in self.hf_weights_files:
                yield from load_file(path, device="cpu").items()

        def close(self):
            pass

    fake_pkg = types.ModuleType("fastsafetensors")
    fake_mod = types.ModuleType("fastsafetensors.parallel_loader")
    monkeypatch.setattr(fake_mod, "ParallelLoader", _FakeParallelLoader, raising=False)
    monkeypatch.setattr(fake_pkg, "parallel_loader", fake_mod, raising=False)
    monkeypatch.setitem(sys.modules, "fastsafetensors", fake_pkg)
    monkeypatch.setitem(sys.modules, "fastsafetensors.parallel_loader", fake_mod)


def _write_engram_test_shards(
    tmp_path: Path,
    family: str,
) -> tuple[list[str], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    gpu_1 = tmp_path / "model-00001-of-00004.safetensors"
    gpu_2 = tmp_path / "model-00002-of-00004.safetensors"
    engram_only = tmp_path / "model-00003-of-00004.safetensors"
    mixed = tmp_path / "model-00004-of-00004.safetensors"

    shards = {
        gpu_1: {"model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16)},
        gpu_2: {"model.layers.1.mlp.gate_proj.weight": torch.randn(16, 16)},
        engram_only: {
            "model.layers.1.engram.embed.weight": torch.randint(
                0, 127, (32, 16), dtype=torch.uint8
            ),
            "model.layers.1.engram.embed.scale": torch.randint(
                0, 127, (32, 2), dtype=torch.uint8
            ),
        },
        mixed: {
            "model.layers.2.engram.embed.weight": torch.randint(
                0, 127, (16, 16), dtype=torch.uint8
            ),
            "model.layers.2.post_attention_layernorm.weight": torch.randn(16),
        },
    }
    if family == "qwen4":
        prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        shards[engram_only] = {
            f"{prefix}.shard_0.weight": torch.randn(32, 16, dtype=torch.bfloat16),
            f"{prefix}.shard_1.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        }
        shards[mixed] = {
            f"{prefix}.shard_127.weight": torch.randn(16, 16, dtype=torch.bfloat16),
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": (
                torch.randn(16, dtype=torch.bfloat16)
            ),
        }

    expected: dict[str, torch.Tensor] = {}
    for path, tensors in shards.items():
        save_file(tensors, str(path))
        expected.update(tensors)
    return [str(p) for p in shards], expected, shards[engram_only]


@pytest.mark.parametrize("family", ["deepseek", "qwen4"])
def test_fastsafetensors_routes_engram_shards_to_cpu(
    tmp_path: Path, monkeypatch, family: str
):
    files, expected, _ = _write_engram_test_shards(tmp_path, family)
    recorded_files: list[list[str]] = []
    _install_fake_parallel_loader(monkeypatch, recorded_files)
    monkeypatch.setattr(weight_utils.current_platform, "current_device", lambda: 0)

    loaded = dict(
        fastsafetensors_weights_iterator(
            files, use_tqdm_on_load=False, load_engram_on_cpu=True
        )
    )

    assert recorded_files == [files[:2]]
    assert set(loaded.keys()) == set(expected.keys())
    for name, ref in expected.items():
        assert torch.equal(loaded[name], ref)


@pytest.mark.parametrize("family", ["deepseek", "qwen4"])
def test_fastsafetensors_all_engram_shards_skips_parallel_loader(
    tmp_path: Path, monkeypatch, family: str
):
    files, _, engram_only_expected = _write_engram_test_shards(tmp_path, family)
    recorded_files: list[list[str]] = []
    _install_fake_parallel_loader(monkeypatch, recorded_files)
    monkeypatch.setattr(weight_utils.current_platform, "current_device", lambda: 0)

    loaded = dict(
        fastsafetensors_weights_iterator(
            [files[2]], use_tqdm_on_load=False, load_engram_on_cpu=True
        )
    )

    assert recorded_files == []
    assert set(loaded.keys()) == set(engram_only_expected.keys())
    for name, tensor in loaded.items():
        assert torch.equal(tensor, engram_only_expected[name])


@pytest.mark.parametrize("family", ["deepseek", "qwen4"])
def test_fastsafetensors_default_flag_keeps_all_shards(
    tmp_path: Path, monkeypatch, family: str
):
    files, expected, _ = _write_engram_test_shards(tmp_path, family)
    recorded_files: list[list[str]] = []
    _install_fake_parallel_loader(monkeypatch, recorded_files)
    monkeypatch.setattr(weight_utils.current_platform, "current_device", lambda: 0)

    loaded = dict(
        fastsafetensors_weights_iterator(
            files, use_tqdm_on_load=False, load_engram_on_cpu=False
        )
    )

    assert recorded_files == [files]
    assert set(loaded.keys()) == set(expected.keys())
