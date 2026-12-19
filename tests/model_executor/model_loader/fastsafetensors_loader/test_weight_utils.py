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

# Twice GPT-2's largest tensor (147 MiB) plus the device memory a copier
# reserves up front: 128 MiB on unified memory, cuFile's 384 MiB cache with GDS.
_PLANNED_BUDGET = 1 << 30


def _download_gpt2(tmpdir):
    huggingface_hub.constants.HF_HUB_OFFLINE = False
    download_weights_from_hf(
        "openai-community/gpt2", allow_patterns=["*.safetensors"], cache_dir=tmpdir
    )
    safetensors = glob.glob(f"{tmpdir}/**/*.safetensors", recursive=True)
    assert len(safetensors) > 0
    return safetensors


def _assert_matches_safetensors(tmpdir):
    safetensors = _download_gpt2(tmpdir)

    fastsafetensors_tensors = {
        name: tensor
        for name, tensor in fastsafetensors_weights_iterator(safetensors, True)
    }
    hf_safetensors_tensors = {
        name: tensor for name, tensor in safetensors_weights_iterator(safetensors, True)
    }

    assert len(fastsafetensors_tensors) == len(hf_safetensors_tensors)
    for name, fastsafetensors_tensor in fastsafetensors_tensors.items():
        fastsafetensors_tensor = fastsafetensors_tensor.to("cpu")
        assert fastsafetensors_tensor.dtype == hf_safetensors_tensors[name].dtype
        assert fastsafetensors_tensor.shape == hf_safetensors_tensors[name].shape
        assert torch.all(fastsafetensors_tensor.eq(hf_safetensors_tensors[name]))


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
    # The stand-in group cannot all-reduce a budget.
    monkeypatch.setattr(
        weight_utils, "_fastsafetensors_memory_budget", lambda *a, **k: (None, "")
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
        _assert_matches_safetensors(tmpdir)


def _spy_parallel_loader(monkeypatch):
    """Record each ParallelLoader and the keyword arguments it is built with."""
    from fastsafetensors import parallel_loader

    calls = []
    real = parallel_loader.ParallelLoader

    def spy(**kwargs):
        calls.append(kwargs)
        kwargs["loader"] = real(**kwargs)
        return kwargs["loader"]

    monkeypatch.setattr(parallel_loader, "ParallelLoader", spy)
    return calls


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)
def test_fastsafetensors_sub_shard_chunking(monkeypatch):
    """A planned load splits a shard, keeps GDS, and yields identical tensors.

    GPT-2 is one 522 MiB shard whose largest tensor (wte.weight) is 147 MiB.
    The budget exceeds the shard, so the split comes from the chunk cap of
    twice the largest tensor.
    """
    calls = _spy_parallel_loader(monkeypatch)
    monkeypatch.setenv(
        "VLLM_FASTSAFETENSORS_DEVICE_MEMORY_BUDGET", str(_PLANNED_BUDGET)
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        _assert_matches_safetensors(tmpdir)
    assert calls[0]["nogds"] is False
    assert len(calls[0]["loader"].weight_files_batches) > 1


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)
def test_fastsafetensors_budget_infeasible(monkeypatch):
    """A budget no plan can satisfy must raise, not fall back to whole shards.

    A shard can be split but a tensor cannot, so 1 MiB cannot hold GPT-2's
    147 MiB wte.weight. The iterator is a generator, so the plan is only built
    once iteration starts.
    """
    from fastsafetensors import BudgetInfeasibleError

    monkeypatch.setenv("VLLM_FASTSAFETENSORS_DEVICE_MEMORY_BUDGET", str(1024 * 1024))
    with tempfile.TemporaryDirectory() as tmpdir:
        safetensors = _download_gpt2(tmpdir)
        with pytest.raises(BudgetInfeasibleError) as excinfo:
            next(iter(fastsafetensors_weights_iterator(safetensors, True)))

    message = str(excinfo.value)
    assert "VLLM_FASTSAFETENSORS_DEVICE_MEMORY_BUDGET" in message
    assert "does not fit in the device memory" in message


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)
@pytest.mark.parametrize("accumulate_resident", [True, None])
def test_fastsafetensors_unmodelled_consumer_is_not_planned(
    monkeypatch, accumulate_resident
):
    """No budget is derived for a consumer whose residency is not modelled.

    True is online quantization, which keeps less than it reads and would be
    over-charged. None is a reload, where the consumer was never inspected; an
    explicit budget still bounds its staging without charging what it reads.
    """
    calls = _spy_parallel_loader(monkeypatch)
    with tempfile.TemporaryDirectory() as tmpdir:
        safetensors = _download_gpt2(tmpdir)

        monkeypatch.delenv("VLLM_FASTSAFETENSORS_DEVICE_MEMORY_BUDGET", raising=False)
        assert list(
            fastsafetensors_weights_iterator(
                safetensors, True, accumulate_resident=accumulate_resident
            )
        )
        assert "device_memory_budget" not in calls[-1]

        if accumulate_resident is None:
            monkeypatch.setenv(
                "VLLM_FASTSAFETENSORS_DEVICE_MEMORY_BUDGET", str(_PLANNED_BUDGET)
            )
            assert list(
                fastsafetensors_weights_iterator(
                    safetensors, True, accumulate_resident=None
                )
            )
            assert calls[-1]["device_memory_budget"] == _PLANNED_BUDGET
            assert calls[-1]["accumulate_resident"] is False


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)
def test_fastsafetensors_expert_filter_needs_per_expert_names(monkeypatch):
    """The expert filter applies only to checkpoints with per-expert names.

    Filtering gives up broadcast loading, so GPT-2, which has no expert
    tensors, must keep it. A checkpoint that names its experts drops the
    weights of the ones this rank does not own.
    """
    from safetensors.torch import save_file

    monkeypatch.delenv("VLLM_FASTSAFETENSORS_DEVICE_MEMORY_BUDGET", raising=False)
    monkeypatch.setenv("VLLM_FASTSAFETENSORS_ALL_LOCAL", "0")
    calls = _spy_parallel_loader(monkeypatch)
    with tempfile.TemporaryDirectory() as tmpdir:
        safetensors = _download_gpt2(tmpdir)
        unfiltered = {
            name
            for name, _ in fastsafetensors_weights_iterator(
                safetensors, True, local_expert_ids={0}
            )
        }
        expected = {name for name, _ in safetensors_weights_iterator(safetensors, True)}
        assert unfiltered == expected
        assert calls[-1]["tensor_filter"] is None
        assert calls[-1]["all_local"] is False

        per_expert = f"{tmpdir}/per_expert.safetensors"
        save_file(
            {
                "layers.0.mlp.experts.0.w1.weight": torch.ones(4, 4),
                "layers.0.mlp.experts.1.w1.weight": torch.ones(4, 4),
                "layers.0.attn.weight": torch.ones(4, 4),
            },
            per_expert,
        )
        filtered = {
            name
            for name, _ in fastsafetensors_weights_iterator(
                [per_expert], True, local_expert_ids={0}
            )
        }
    assert filtered == {"layers.0.mlp.experts.0.w1.weight", "layers.0.attn.weight"}
    assert calls[-1]["all_local"] is True
