# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import glob
import tempfile
from datetime import timedelta

import huggingface_hub.constants
import pytest
import torch

from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.weight_utils import (
    download_weights_from_hf,
    fastsafetensors_weights_iterator,
    safetensors_weights_iterator,
)
from vllm.platforms import current_platform


def _patch_parallel_loader(monkeypatch, loaders, events, close_error=False):
    parallel_loader = pytest.importorskip("fastsafetensors.parallel_loader")

    class FakeParallelLoader:
        def __init__(self, pg, hf_weights_files, **kwargs):
            self.pg = pg
            self.hf_weights_files = hf_weights_files
            loaders.append(self)

        def iterate_weights(self):
            for index, _ in enumerate(self.hf_weights_files):
                yield f"weight-{index}", torch.tensor([index])

        def close(self):
            events.append("close")
            if close_error:
                raise RuntimeError("close failed")

    monkeypatch.setattr(parallel_loader, "ParallelLoader", FakeParallelLoader)


def _patch_common_loader_state(monkeypatch, distributed, world_size, single_pp_stage):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: distributed)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(weight_utils, "in_single_pp_stage", lambda: single_pp_stage)
    monkeypatch.setattr(current_platform, "current_device", lambda: 0)


@pytest.mark.parametrize("early_close", [False, True])
def test_fastsafetensors_releases_distributed_group(monkeypatch, early_close):
    events = []
    loaders = []
    loader_group = object()
    configured_timeout = timedelta(seconds=17)
    _patch_parallel_loader(monkeypatch, loaders, events)
    _patch_common_loader_state(monkeypatch, True, 2, False)
    monkeypatch.setattr(
        weight_utils,
        "get_distributed_timeout_or_none",
        lambda: configured_timeout,
        raising=False,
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

    weights = fastsafetensors_weights_iterator(
        ["model-10.safetensors", "model-2.safetensors"], False
    )
    if early_close:
        name, tensor = next(weights)
        assert (name, tensor.item()) == ("weight-0", 0)
        weights.close()
    else:
        assert [(name, tensor.item()) for name, tensor in weights] == [
            ("weight-0", 0),
            ("weight-1", 1),
        ]

    assert loaders[0].pg is loader_group
    assert loaders[0].hf_weights_files == [
        "model-2.safetensors",
        "model-10.safetensors",
    ]
    assert events == ["create", "close", "destroy"]


def test_fastsafetensors_destroys_group_when_close_raises(monkeypatch):
    events = []
    loaders = []
    loader_group = object()
    _patch_parallel_loader(monkeypatch, loaders, events, close_error=True)
    _patch_common_loader_state(monkeypatch, True, 2, False)
    monkeypatch.setattr(
        weight_utils,
        "get_distributed_timeout_or_none",
        lambda: None,
        raising=False,
    )
    monkeypatch.setattr(
        torch.distributed,
        "new_group",
        lambda **kwargs: events.append("create") or loader_group,
    )
    monkeypatch.setattr(
        torch.distributed,
        "destroy_process_group",
        lambda group: events.append("destroy"),
    )

    weights = fastsafetensors_weights_iterator(["model.safetensors"], False)
    with pytest.raises(RuntimeError, match="close failed"):
        list(weights)

    assert loaders[0].pg is loader_group
    assert events == ["create", "close", "destroy"]


def test_fastsafetensors_single_rank_uses_world_group(monkeypatch):
    events = []
    loaders = []
    _patch_parallel_loader(monkeypatch, loaders, events)
    _patch_common_loader_state(monkeypatch, True, 1, False)

    def unexpected_group_operation(*args, **kwargs):
        raise AssertionError("single-rank loading must keep WORLD")

    monkeypatch.setattr(torch.distributed, "new_group", unexpected_group_operation)
    monkeypatch.setattr(
        torch.distributed, "destroy_process_group", unexpected_group_operation
    )

    weights = fastsafetensors_weights_iterator(["model.safetensors"], False)
    assert [(name, tensor.item()) for name, tensor in weights] == [("weight-0", 0)]
    assert loaders[0].pg is torch.distributed.group.WORLD
    assert events == ["close"]


@pytest.mark.parametrize(
    ("distributed", "single_pp_stage"), [(False, False), (True, True)]
)
def test_fastsafetensors_uses_single_group_without_world_broadcast(
    monkeypatch, distributed, single_pp_stage
):
    events = []
    loaders = []
    _patch_parallel_loader(monkeypatch, loaders, events)
    _patch_common_loader_state(monkeypatch, distributed, 2, single_pp_stage)

    def unexpected_group_operation(*args, **kwargs):
        raise AssertionError("non-broadcast loading must not create or destroy groups")

    monkeypatch.setattr(torch.distributed, "new_group", unexpected_group_operation)
    monkeypatch.setattr(
        torch.distributed, "destroy_process_group", unexpected_group_operation
    )

    weights = fastsafetensors_weights_iterator(["model.safetensors"], False)
    assert [(name, tensor.item()) for name, tensor in weights] == [("weight-0", 0)]
    fastsafetensors = pytest.importorskip("fastsafetensors")
    assert isinstance(loaders[0].pg, fastsafetensors.SingleGroup)
    assert events == ["close"]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)
@pytest.mark.parametrize("queue_size", [0, 1])
def test_fastsafetensors_model_loader(monkeypatch, queue_size):
    pytest.importorskip("fastsafetensors")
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
