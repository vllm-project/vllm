# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import glob
import os
import tempfile
from datetime import timedelta

import huggingface_hub.constants
import pytest
import torch
from safetensors.torch import save_file

from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.weight_utils import (
    download_weights_from_hf,
    fastsafetensors_weights_iterator,
    safetensors_weights_iterator,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize("early_close", [False, True])
def test_fastsafetensors_releases_distributed_group(monkeypatch, tmp_path, early_close):
    events = []
    loaders = []
    loader_group = object()
    configured_timeout = timedelta(seconds=17)

    class FakeParallelLoader:
        def __init__(self, pg, tensor_filter, **kwargs):
            self.pg = pg
            self.tensor_filter = tensor_filter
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

    path = str(tmp_path / "model.safetensors")
    save_file({"weight": torch.tensor(0)}, path)
    weights = fastsafetensors_weights_iterator(
        [path], False, is_unused_weight=lambda name: True
    )
    if early_close:
        next(weights)
        weights.close()
    else:
        list(weights)

    assert loaders[0].pg is loader_group
    # Ranks broadcast what they read, so every rank must read every tensor.
    assert loaders[0].tensor_filter is None
    assert events == ["create", "close", "destroy"]


def test_fastsafetensors_skips_unused_weights_on_single_rank(monkeypatch, tmp_path):
    filters = []

    class FakeParallelLoader:
        def __init__(self, tensor_filter, **kwargs):
            filters.append(tensor_filter)

        def iterate_weights(self):
            yield "weight", torch.tensor(0)

        def close(self):
            pass

    monkeypatch.setattr(
        "fastsafetensors.parallel_loader.ParallelLoader", FakeParallelLoader
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(current_platform, "current_device", lambda: 0)

    path = str(tmp_path / "model.safetensors")
    save_file({"weight": torch.tensor(0)}, path)
    list(
        fastsafetensors_weights_iterator(
            [path], False, is_unused_weight=lambda name: name.startswith("mtp.")
        )
    )

    assert filters[0]("model.embed_tokens.weight")
    assert not filters[0]("mtp.fc.weight")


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


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)
def test_fastsafetensors_bounds_staging_memory(monkeypatch, tmp_path):
    """Large shards load in chunks, and tensors over the chunk size stay on CPU."""
    monkeypatch.setattr(weight_utils, "_FASTSAFETENSORS_CHUNK_BYTES", 8 << 20)
    shards = {
        str(tmp_path / "large_shard.safetensors"): {
            f"small.{i}": torch.full((1 << 20,), i) for i in range(16)
        },
        str(tmp_path / "large_tensor.safetensors"): {"large": torch.arange(32 << 20)},
    }
    for path, tensors in shards.items():
        save_file(tensors, path)
    expected = {name: t for tensors in shards.values() for name, t in tensors.items()}

    torch.accelerator.reset_peak_memory_stats()
    before = torch.accelerator.memory_allocated()
    loaded = {
        name: tensor.cpu()
        for name, tensor in fastsafetensors_weights_iterator(list(shards), False)
    }

    # Neither file was staged whole.
    peak = torch.accelerator.max_memory_allocated() - before
    assert peak < min(map(os.path.getsize, shards))
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[name], expected[name]) for name in expected)
