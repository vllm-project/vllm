# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash specialized decode falls back to the stock decode on every rank
when a TP rank has no NVLink multicast."""

from types import SimpleNamespace

import pytest
import torch

from vllm.utils.import_utils import has_cutedsl

pytestmark = pytest.mark.skipif(not has_cutedsl(), reason="requires CuTe DSL")


def _vllm_config(backend):
    return SimpleNamespace(
        additional_config={"decode_backend": backend},
        model_config=SimpleNamespace(max_model_len=4096),
        speculative_config=None,
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4]),
    )


@pytest.fixture
def runtime(monkeypatch):
    from vllm.models.glm5next.nvidia.specialized_decode import policy, runtime

    # Everything but multicast is supported.
    monkeypatch.setattr(runtime, "_unsupported_deployment", lambda config: [])
    monkeypatch.setattr(policy, "unsupported_platform", lambda config, p: [])
    monkeypatch.setattr(policy, "platform_policy", lambda config, p, strict: {})
    return runtime


def _multicast(monkeypatch, runtime, available):
    monkeypatch.setattr(
        runtime, "_tp_group_has_multicast_support", lambda: available, raising=False
    )


@pytest.mark.parametrize("multicast", [True, False])
def test_auto_falls_back_to_stock_without_multicast(runtime, monkeypatch, multicast):
    _multicast(monkeypatch, runtime, multicast)
    config = runtime.specialized_decode_config(_vllm_config("auto"))
    assert (config is not None) is multicast


def test_latency_specialized_requires_multicast(runtime, monkeypatch):
    _multicast(monkeypatch, runtime, False)
    with pytest.raises(ValueError, match="NVLink multicast"):
        runtime.specialized_decode_config(_vllm_config("latency_specialized"))


@pytest.mark.parametrize(
    ("local", "others", "expected"),
    [
        (True, True, True),  # every rank has multicast
        (False, False, False),  # this rank has none
        (True, False, False),  # another rank has none: this rank agrees
    ],
)
def test_multicast_must_hold_on_every_tp_rank(
    runtime, monkeypatch, local, others, expected
):
    from vllm import distributed
    from vllm.distributed.device_communicators import custom_all_reduce

    monkeypatch.setattr(
        custom_all_reduce, "_has_local_multicast_support", lambda device: local
    )
    # The MIN all-reduce over the TP group, with the other ranks' answer fixed.
    monkeypatch.setattr(
        custom_all_reduce, "_all_ranks_true", lambda group, value: value and others
    )
    monkeypatch.setattr(
        distributed, "get_tp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    assert runtime._tp_group_has_multicast_support() is expected
