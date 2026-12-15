# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.testing._internal.two_tensor import TwoTensor

from vllm.config import ParallelConfig
from vllm.model_executor import parameter
from vllm.model_executor.model_loader import weight_checksum
from vllm.model_executor.model_loader.weight_checksum import (
    compute_tensor_digests,
    perturb_weights,
    zero_weights,
)
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu_worker import Worker

pytestmark = pytest.mark.cpu_test


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        nn.init.ones_(self.linear.weight)
        nn.init.ones_(self.linear.bias)
        # A strided view, which cannot be reinterpreted as bytes in place.
        self.strided = nn.Parameter(torch.arange(1.0, 7.0)[::2])
        self.scalar = nn.Parameter(torch.tensor(2.0))
        # Loading never restores buffers, so reset must leave them alone.
        self.register_buffer("k_scale", torch.tensor(2.0))


def test_digests_cover_every_parameter():
    assert set(compute_tensor_digests(_Model())) == {
        "linear.weight",
        "linear.bias",
        "strided",
        "scalar",
    }


def test_zero_weights_changes_every_parameter_and_no_buffer():
    model = _Model()
    before = compute_tensor_digests(model)
    zero_weights(model)
    after = compute_tensor_digests(model)
    assert all(before[name] != after[name] for name in before)
    assert model.k_scale.item() == 2.0


def test_shared_weight_partitions_are_hashed_and_reset(monkeypatch):
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    model = nn.Module()
    model.transform = parameter.SharedWeightParameter(weight_loader=None)
    model.transform.add_partition(0, object(), 2, 2)
    model.transform.partitions[0].data.fill_(3.0)

    before = compute_tensor_digests(model)
    zero_weights(model)
    assert set(before) == {"transform.0"}
    assert compute_tensor_digests(model) != before


def test_tensor_subclass_inner_tensors_are_hashed_and_reset():
    model = nn.Module()
    model.weight = nn.Parameter(
        TwoTensor(torch.ones(2, 2), torch.full((2, 2), 2.0)), requires_grad=False
    )

    before = compute_tensor_digests(model)
    zero_weights(model)
    assert set(before) == {"weight.a", "weight.b"}
    assert all(
        before[name] != digest for name, digest in compute_tensor_digests(model).items()
    )


def test_dense_dp_replicas_get_distinct_key_prefixes(monkeypatch):
    for name in ("get_tp_group", "get_pp_group", "get_pcp_group"):
        monkeypatch.setattr(gpu_worker, name, lambda: SimpleNamespace(rank_in_group=0))
    prefixes = []
    for dp_rank in (0, 1):
        worker = object.__new__(Worker)
        worker.parallel_config = ParallelConfig(
            data_parallel_size=2, data_parallel_rank=dp_rank
        )
        # Dense DP resets data_parallel_rank to 0 in each engine.
        worker.parallel_config.reconfigure_for_independent_dp_rank()
        prefixes.append(worker._weight_checksum_prefix())
    assert prefixes == ["dp0:pp0:pcp0:tp0:", "dp1:pp0:pcp0:tp0:"]


_ACCEL_TYPE = (
    accel.type
    if torch.accelerator.is_available()
    and (accel := torch.accelerator.current_accelerator()) is not None
    else None
)
_ACCEL_COUNT = torch.accelerator.device_count() if _ACCEL_TYPE is not None else 0


def _serial_digests(model: nn.Module) -> dict[str, str]:
    expected = {}
    for name, param in model.named_parameters():
        parts = [(name, param)]
        if isinstance(param, TwoTensor):
            parts = [(f"{name}.{a}", getattr(param, a)) for a in ("a", "b")]
        for key, t in parts:
            data = t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
            expected[key] = hashlib.sha256(data).hexdigest()
    return expected


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            _ACCEL_TYPE or "cuda",
            marks=pytest.mark.skipif(_ACCEL_TYPE is None, reason="no accelerator"),
        ),
    ],
)
def test_digests_match_serial_sha256_per_tensor(device, monkeypatch):
    # An odd chunk size so tensors span several chunks and end in a partial one.
    monkeypatch.setattr(weight_checksum, "_CHUNK_BYTES", 96)
    model = _Model()
    model.big = nn.Parameter(torch.randn(1000, dtype=torch.bfloat16))
    # Many distinct contiguous parameters to stress threaded pinned copies.
    model.many = nn.ParameterList(
        nn.Parameter(torch.full((64, 2), float(i), dtype=torch.bfloat16))
        for i in range(32)
    )
    model.sub = nn.Parameter(
        TwoTensor(torch.ones(2, 2), torch.full((2, 2), 2.0)), requires_grad=False
    )
    model.empty = nn.Parameter(torch.empty((0, 4), dtype=torch.bfloat16))
    model.to(device)
    # Slice after .to(device) since cross-device copies make views contiguous.
    model.noncontig = nn.Parameter(torch.arange(12.0, device=device).view(4, 3)[:, ::2])
    assert not model.noncontig.is_contiguous()
    expected = _serial_digests(model)
    assert compute_tensor_digests(model) == expected
    assert compute_tensor_digests(model) == expected


@pytest.mark.skipif(_ACCEL_TYPE is None, reason="no accelerator")
def test_accelerator_pinned_fallback_matches_serial(monkeypatch):
    model = nn.Module()
    model.w = nn.Parameter(torch.randn(512, dtype=torch.bfloat16, device=_ACCEL_TYPE))
    expected = _serial_digests(model)

    monkeypatch.setattr(weight_checksum, "is_pin_memory_available", lambda: False)
    assert compute_tensor_digests(model) == expected

    monkeypatch.setattr(weight_checksum, "is_pin_memory_available", lambda: True)
    real_empty = torch.empty

    def fail_pinned(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("pinned memory unavailable")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_pinned)
    assert compute_tensor_digests(model) == expected


@pytest.mark.skipif(_ACCEL_COUNT < 2, reason="requires >= 2 accelerators")
def test_digests_multi_device_and_non_default_device(monkeypatch):
    monkeypatch.setattr(weight_checksum, "_CHUNK_BYTES", 96)
    dev0 = torch.device(f"{_ACCEL_TYPE}:0")
    dev1 = torch.device(f"{_ACCEL_TYPE}:1")
    model = nn.Module()
    model.w0 = nn.Parameter(torch.randn(256, dtype=torch.bfloat16, device=dev0))
    model.w1 = nn.Parameter(torch.ones(256, dtype=torch.bfloat16, device=dev1))
    model.nc1 = nn.Parameter(torch.arange(12.0, device=dev1).view(4, 3)[:, ::2])
    assert not model.nc1.is_contiguous()

    synced: set[torch.device] = set()
    bound: set[torch.device] = set()
    real_sync = torch.accelerator.synchronize
    real_set_dev = torch.accelerator.set_device_index

    def track_sync(device_index=None):
        if isinstance(device_index, torch.device):
            synced.add(device_index)
        return real_sync(device_index)

    def track_set_dev(device_index):
        if isinstance(device_index, torch.device):
            bound.add(device_index)
        return real_set_dev(device_index)

    monkeypatch.setattr(torch.accelerator, "synchronize", track_sync)
    monkeypatch.setattr(torch.accelerator, "set_device_index", track_set_dev)

    # Queue an unsynchronized write on dev1 while current device stays dev0.
    torch.accelerator.set_device_index(dev0)
    a = torch.randn(512, 512, device=dev1)
    _ = a @ a
    model.w1.data.add_(2.0)

    got = compute_tensor_digests(model)
    assert synced >= {dev0, dev1}
    assert dev1 in bound
    assert got == _serial_digests(model)


def test_perturb_weights_moves_all_dtypes_layouts_and_preserves_rng(monkeypatch):
    monkeypatch.setattr(weight_checksum, "_CHUNK_BYTES", 32)
    base = torch.zeros(6)
    bool_base = torch.tensor([True, False, True, False])
    model = nn.Module()
    model.zeros = nn.Parameter(torch.zeros(4))
    model.scalar = nn.Parameter(torch.tensor(0.0))
    model.bf16_large = nn.Parameter(
        torch.full((4,), 4096.0, dtype=torch.bfloat16), requires_grad=False
    )
    model.fp16 = nn.Parameter(torch.ones(4, dtype=torch.float16), requires_grad=False)
    model.int8 = nn.Parameter(torch.zeros(4, dtype=torch.int8), requires_grad=False)
    model.fp8 = nn.Parameter(
        torch.zeros(4, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    model.flag = nn.Parameter(torch.tensor([True, False]), requires_grad=False)
    model.flag_strided = nn.Parameter(bool_base[::2], requires_grad=False)
    model.strided = nn.Parameter(base[::2], requires_grad=False)
    model.transposed = nn.Parameter(
        torch.zeros((8, 6), dtype=torch.float32).t(), requires_grad=False
    )
    model.empty = nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
    model.register_buffer("k_scale", torch.tensor(2.0))

    before = compute_tensor_digests(model)
    rng_before = torch.get_rng_state()
    perturb_weights(model)
    after = compute_tensor_digests(model)

    assert torch.equal(torch.get_rng_state(), rng_before)
    assert set(after) == set(before)
    for name in before:
        if name == "empty":
            assert after[name] == before[name]
        else:
            assert after[name] != before[name], name
    assert model.k_scale.item() == 2.0
    assert torch.equal(base[1::2], torch.zeros(3))
    assert torch.equal(bool_base[1::2], torch.tensor([False, False]))
    assert model.flag.tolist() == [False, True]
    assert model.flag_strided.tolist() == [False, False]


def test_perturb_weights_catches_omitted_all_zero_parameter():
    model = nn.Module()
    model.zeros = nn.Parameter(torch.zeros(4))
    model.signal = nn.Parameter(torch.ones(4))
    baseline = compute_tensor_digests(model)
    saved = {name: p.detach().clone() for name, p in model.named_parameters()}

    perturb_weights(model)
    # Restore only the nonzero parameter, omitting the all-zero one.
    model.signal.data.copy_(saved["signal"])
    current = compute_tensor_digests(model)
    assert current["signal"] == baseline["signal"]
    assert current["zeros"] != baseline["zeros"]

    model.zeros.data.copy_(saved["zeros"])
    assert compute_tensor_digests(model) == baseline
