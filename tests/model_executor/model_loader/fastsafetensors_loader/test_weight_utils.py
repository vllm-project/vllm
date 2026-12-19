# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import glob
from datetime import timedelta
from types import SimpleNamespace

import huggingface_hub.constants
import pytest
import torch

from vllm.config import LoadConfig
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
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
        # vLLM logs the copier fastsafetensors picked; not GDS here
        loader = SimpleNamespace(copier_class=object)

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


requires_gpu = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)


@pytest.fixture(scope="module")
def gpt2_safetensors() -> list[str]:
    huggingface_hub.constants.HF_HUB_OFFLINE = False
    folder = download_weights_from_hf(
        "openai-community/gpt2", cache_dir=None, allow_patterns=["*.safetensors"]
    )
    safetensors = glob.glob(f"{folder}/*.safetensors")
    assert len(safetensors) > 0
    return safetensors


@requires_gpu
@pytest.mark.parametrize("queue_size", [0, 1])
@pytest.mark.parametrize("transfer", ["auto", "buffered"])
def test_fastsafetensors_model_loader(
    monkeypatch, gpt2_safetensors, queue_size, transfer
):
    """The real loader must preserve every tensor in each mode and depth."""
    monkeypatch.setenv("VLLM_FASTSAFETENSORS_QUEUE_SIZE", str(queue_size))
    fastsafetensors_tensors = {}
    hf_safetensors_tensors = {}

    for name, tensor in fastsafetensors_weights_iterator(
        gpt2_safetensors, True, transfer=transfer
    ):
        fastsafetensors_tensors[name] = tensor

    for name, tensor in safetensors_weights_iterator(gpt2_safetensors, True):
        hf_safetensors_tensors[name] = tensor

    assert len(fastsafetensors_tensors) == len(hf_safetensors_tensors)

    for name, fastsafetensors_tensor in fastsafetensors_tensors.items():
        fastsafetensors_tensor = fastsafetensors_tensor.to("cpu")
        assert fastsafetensors_tensor.dtype == hf_safetensors_tensors[name].dtype
        assert fastsafetensors_tensor.shape == hf_safetensors_tensors[name].shape
        assert torch.all(fastsafetensors_tensor.eq(hf_safetensors_tensors[name]))


@requires_gpu
@pytest.mark.parametrize("transfer", ["auto", "buffered"])
def test_fastsafetensors_logs_the_selected_transfer(
    caplog_vllm, disable_log_dedup, gpt2_safetensors, transfer
):
    """The first line names the mode used, the requested and selected modes,
    the visible GPUs and the copier. A GDS failure before the first tensor
    adds a second line, for the buffered retry; a buffered load logs one
    line."""
    for _ in fastsafetensors_weights_iterator(
        gpt2_safetensors, True, transfer=transfer
    ):
        pass

    lines = [
        record.getMessage()
        for record in caplog_vllm.records
        if record.getMessage().startswith("fastsafetensors used ")
    ]
    assert lines
    selected = "buffered" if transfer == "buffered" else "gds"
    assert (
        f"(requested {transfer}, selected {selected}; world size 1, "
        f"visible GPUs {current_platform.device_count()}; copier " in lines[0]
    )
    if transfer == "buffered":
        assert len(lines) == 1
        assert lines[0].startswith("fastsafetensors used buffered transfer ")


@pytest.mark.parametrize("transfer", ["gds", None])
def test_transfer_config_rejects_unknown_modes(transfer):
    with pytest.raises(ValueError, match="fastsafetensors_transfer must be one of"):
        DefaultModelLoader(
            LoadConfig(
                load_format="fastsafetensors",
                model_loader_extra_config={"fastsafetensors_transfer": transfer},
            )
        )


def test_transfer_config_requires_fastsafetensors():
    with pytest.raises(ValueError, match="requires load_format=fastsafetensors"):
        DefaultModelLoader(
            LoadConfig(
                load_format="auto",
                model_loader_extra_config={"fastsafetensors_transfer": "buffered"},
            )
        )
