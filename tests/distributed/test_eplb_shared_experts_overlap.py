# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts


def _make_shared_experts(
    *,
    all2all_backend: str = "naive",
    enable_eplb: bool = True,
    use_fi_nvl_two_sided_kernels: bool = False,
    lora_fully_sharded: bool = False,
    shard_sequence_parallel: bool = False,
) -> SharedExperts:
    shared_experts = SharedExperts.__new__(SharedExperts)
    shared_experts._lora_fully_sharded = lora_fully_sharded
    shared_experts._layer = SimpleNamespace(
        shard_sequence_parallel=shard_sequence_parallel
    )
    shared_experts._moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            enable_eplb=enable_eplb,
            all2all_backend=all2all_backend,
            use_fi_nvl_two_sided_kernels=use_fi_nvl_two_sided_kernels,
        )
    )
    return shared_experts


@pytest.mark.parametrize(
    "all2all_backend",
    [
        "allgather_reducescatter",
        "alltoall_batched",
        "deepep_high_throughput",
        "deepep_low_latency",
        "deepep_v2",
        "flashinfer_nvlink_one_sided",
        "moonep",
        "mooncake_ep",
        "mori",
        "mori_high_throughput",
        "mori_low_latency",
        "nixl_ep",
        "passthrough",
    ],
)
def test_eplb_allows_shared_experts_overlap_for_all_backends(all2all_backend: str):
    shared_experts = _make_shared_experts(
        all2all_backend=all2all_backend,
        enable_eplb=True,
        use_fi_nvl_two_sided_kernels=False,
    )
    assert not shared_experts._disable_shared_experts_overlap


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lora_fully_sharded": True},
        {"shard_sequence_parallel": True},
        {"use_fi_nvl_two_sided_kernels": True},
    ],
    ids=["fully_sharded_lora", "shard_sequence_parallel", "fi_nvl_two_sided"],
)
def test_shared_experts_overlap_keeps_existing_guards(kwargs: dict[str, bool]):
    shared_experts = _make_shared_experts(enable_eplb=True, **kwargs)
    assert shared_experts._disable_shared_experts_overlap


class _DummySharedLayer(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, buffer: torch.Tensor | None = None):
        super().__init__()
        self.weight = torch.nn.Parameter(weight)
        if buffer is not None:
            self.register_buffer("buf", buffer)


def _make_runner_for_eplb(
    expert_weights: list[torch.Tensor],
    shared_layer: torch.nn.Module | None,
) -> tuple[MoERunner, list[tuple]]:
    calls: list[tuple] = []

    class _FakeEplbState:
        def set_layer_state(self, *args) -> None:
            calls.append(args)

    runner = MoERunner.__new__(MoERunner)
    runner.layer_name = "model.layers.0.mlp.experts"
    runner.router = SimpleNamespace(eplb_state=_FakeEplbState())
    runner.routed_experts = SimpleNamespace(get_expert_weights=lambda: expert_weights)
    runner._shared_experts = (
        None if shared_layer is None else SimpleNamespace(_layer=shared_layer)
    )
    return runner, calls


def test_set_eplb_state_allows_disjoint_shared_expert_weights():
    routed_weight = torch.zeros(4, 8)
    shared_weight = torch.zeros(4, 8)
    runner, calls = _make_runner_for_eplb(
        [routed_weight],
        _DummySharedLayer(shared_weight),
    )
    empty = torch.empty(0)
    runner.set_eplb_state(0, empty, empty, empty)
    assert len(calls) == 1


def test_set_eplb_state_allows_disjoint_slices_of_same_storage():
    backing = torch.zeros(8, 8)
    routed_slice = backing[:4]
    shared_slice = backing[4:]
    runner, calls = _make_runner_for_eplb(
        [routed_slice],
        _DummySharedLayer(shared_slice),
    )
    empty = torch.empty(0)
    runner.set_eplb_state(0, empty, empty, empty)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "kind", ["same_param", "slice_view", "transposed_view", "buffer"]
)
def test_set_eplb_state_rejects_overlapping_shared_expert_storage(kind: str):
    if kind == "same_param":
        shared_tensor = torch.zeros(4, 8)
        shared_layer = _DummySharedLayer(shared_tensor)
        expert_weight = shared_layer.weight
    elif kind == "slice_view":
        shared_tensor = torch.zeros(4, 8)
        shared_layer = _DummySharedLayer(shared_tensor)
        expert_weight = shared_layer.weight[1:3, 2:6]
    elif kind == "transposed_view":
        shared_tensor = torch.zeros(4, 8)
        shared_layer = _DummySharedLayer(shared_tensor)
        expert_weight = shared_layer.weight.t()
    else:
        shared_buffer = torch.zeros(4, 8)
        shared_layer = _DummySharedLayer(torch.zeros(2, 2), buffer=shared_buffer)
        expert_weight = shared_buffer[:2]

    runner, calls = _make_runner_for_eplb([expert_weight], shared_layer)
    empty = torch.empty(0)
    with pytest.raises(RuntimeError, match="overlaps with shared-expert tensor"):
        runner.set_eplb_state(0, empty, empty, empty)
    assert calls == []


def test_set_eplb_state_skips_meta_and_empty_tensors():
    meta_weight = torch.empty(4, 8, device="meta")
    empty_weight = torch.empty(0)
    meta_shared = torch.empty(4, 8, device="meta")
    runner, calls = _make_runner_for_eplb(
        [meta_weight, empty_weight],
        _DummySharedLayer(meta_shared),
    )
    empty = torch.empty(0)
    runner.set_eplb_state(0, empty, empty, empty)
    assert len(calls) == 1


def test_set_eplb_state_without_shared_experts():
    runner, calls = _make_runner_for_eplb([torch.zeros(4, 8)], None)
    empty = torch.empty(0)
    runner.set_eplb_state(0, empty, empty, empty)
    assert len(calls) == 1
