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
    WeightSnapshot,
    compute_tensor_digests,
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


def _make_fp8_block_model(
    q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None
) -> nn.Module:
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

    method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    method.block_quant = True
    method.use_marlin = False
    method.weight_block_size = [128, 128]

    model = nn.Module()
    model.proj = nn.Module()
    model.proj.quant_method = method
    model.proj.register_parameter(
        "weight", nn.Parameter(q.clone(), requires_grad=False)
    )
    model.proj.register_parameter(
        "weight_scale_inv", nn.Parameter(scale.clone(), requires_grad=False)
    )
    if bias is not None:
        model.proj.register_parameter(
            "bias", nn.Parameter(bias.clone(), requires_grad=False)
        )
    return model


def test_canonical_digests_match_across_fp8_scale_encodings():
    torch.manual_seed(0)
    w_q = torch.randn(128, 128).to(torch.float8_e4m3fn)
    biased = torch.tensor([[127]], dtype=torch.uint8)
    s_fp32 = (biased.to(torch.int32) << 23).view(torch.float32)
    s_e8m0 = biased.view(torch.float8_e8m0fnu)
    s_packed = torch.cat([biased, torch.zeros(1, 3, dtype=torch.uint8)], dim=-1).view(
        torch.int32
    )
    bias = torch.ones(128, dtype=torch.bfloat16)

    m_fp32 = _make_fp8_block_model(w_q, s_fp32, bias)
    m_e8m0 = _make_fp8_block_model(w_q, s_e8m0, bias)
    m_packed = _make_fp8_block_model(w_q, s_packed, bias)

    d_fp32 = compute_tensor_digests(m_fp32, canonical=True)
    d_e8m0 = compute_tensor_digests(m_e8m0, canonical=True)
    d_packed = compute_tensor_digests(m_packed, canonical=True)

    assert set(d_fp32) == {"proj.weight", "proj.bias"}
    assert d_fp32 == d_e8m0 == d_packed
    # Raw digests still see distinct scale encodings.
    assert compute_tensor_digests(m_fp32) != compute_tensor_digests(m_packed)


def test_weight_snapshot_ulp_tolerance_and_auto_release():
    torch.manual_seed(0)
    ref_w = torch.randn(128, 128) * 0.02
    s1 = (ref_w.abs().amax() / 448.0).reshape(1, 1)
    s2 = s1 * 1.001
    q1 = (ref_w / s1).to(torch.float8_e4m3fn)
    q2 = (ref_w / s2).to(torch.float8_e4m3fn)
    bias = torch.ones(128, dtype=torch.bfloat16)

    model = _make_fp8_block_model(q1, s1, bias)
    snap = WeightSnapshot()
    with pytest.raises(RuntimeError, match="No weight snapshot captured"):
        snap.compare(model)

    snap.capture(model)
    assert snap.active

    # Re-quantized weight differs bitwise, so strict compare fails and keeps snapshot.
    model.proj.weight.data.copy_(q2)
    model.proj.weight_scale_inv.data.copy_(s2)
    strict_diff = snap.compare(model, allow_quant_error=False)
    assert set(strict_diff) == {"proj.weight"}
    assert strict_diff["proj.weight"]["num_exceed"] == 0
    assert snap.active

    # With allow_quant_error=True, ULP-bounded diff passes and releases snapshot.
    assert snap.compare(model, allow_quant_error=True) == {}
    assert not snap.active

    # Unquantized tensors are never relaxed even when allow_quant_error=True.
    snap.capture(model)
    model.proj.bias.data.add_(1.0)
    bias_diff = snap.compare(model, allow_quant_error=True)
    assert set(bias_diff) == {"proj.bias"}
    assert bias_diff["proj.bias"]["num_exceed"] == 128

    # FP8 NaN corruption exceeds tolerance and stays JSON-safe (None for non-finite).
    model.proj.bias.data.copy_(bias)
    bad_q = q2.clone().view(torch.uint8)
    bad_q[0, 0] = 0x7F  # float8_e4m3fn NaN
    model.proj.weight.data.copy_(bad_q.view(torch.float8_e4m3fn))
    nan_diff = snap.compare(model, allow_quant_error=True)
    assert set(nan_diff) == {"proj.weight"}
    assert nan_diff["proj.weight"]["num_exceed"] >= 1
    assert nan_diff["proj.weight"]["max_abs_err"] is None
    snap.clear()
