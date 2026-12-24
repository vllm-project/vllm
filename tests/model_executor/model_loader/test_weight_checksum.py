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
    zero_weights,
)
from vllm.v1.worker import weight_checker as worker_weight_checker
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


def test_blake3_weight_metadata_and_legacy_sha256():
    model = nn.Module()
    model.w = nn.Parameter(torch.arange(8, dtype=torch.int32), requires_grad=False)
    sha = compute_tensor_digests(model)
    before = compute_tensor_digests(model, "blake3")
    assert sha == compute_tensor_digests(model, "sha256")
    assert before != sha
    model.w = nn.Parameter(model.w.reshape(2, 4), requires_grad=False)
    assert before != compute_tensor_digests(model, "blake3")
    model.w = nn.Parameter(model.w.view(torch.float32), requires_grad=False)
    shape_digest = compute_tensor_digests(model, "blake3")
    model.w = nn.Parameter(model.w.view(torch.int32), requires_grad=False)
    assert shape_digest != compute_tensor_digests(model, "blake3")
    with pytest.raises(ValueError, match="Unsupported weight checksum algorithm"):
        compute_tensor_digests(model, "invalid")


@pytest.mark.parametrize("algorithm", ["sha256", "blake3"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="GPU required"
            ),
        ),
    ],
)
def test_digest_singleton_with_nonunit_stride(algorithm, dtype, device):
    model = nn.Module()
    model.w = nn.Parameter(torch.arange(10, dtype=dtype, device=device)[::2][1:2])
    assert model.w.is_contiguous() and model.w.stride() == (2,)
    expected = nn.Module()
    expected.w = nn.Parameter(torch.tensor([2], dtype=dtype))
    assert compute_tensor_digests(model, algorithm) == compute_tensor_digests(
        expected, algorithm
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU weight checksum kernel required"
)
@pytest.mark.parametrize("size", [0, 63, 1024, 1025, (128 << 20) - 64, (256 << 20) + 3])
def test_blake3_cuda_matches_cpu(size):
    model = nn.Module()
    model.w = nn.Parameter(
        torch.randint(0, 256, (size,), device="cuda", dtype=torch.uint8),
        requires_grad=False,
    )
    model.noncontiguous = nn.Parameter(
        torch.arange(24.0, device="cuda").view(4, 6)[:, ::2]
    )
    gpu = compute_tensor_digests(model, "blake3")
    assert gpu == compute_tensor_digests(model.cpu(), "blake3")
    if size:
        model.w.view(-1)[-1] ^= 1
        assert gpu["w"] != compute_tensor_digests(model.cuda(), "blake3")["w"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize(
    "size, expected",
    [
        (0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
        (64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"),
        (1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"),
        (1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"),
        (3073, "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3"),
    ],
)
def test_blake3_known_answer(size, expected):
    # Official BLAKE3 test vectors use input[i] = i % 251.
    from vllm import _custom_ops as ops
    from vllm.model_executor.model_loader.weight_checksum_blake3 import _workspace_bytes

    data = torch.tensor(
        [i % 251 for i in range(size)], dtype=torch.uint8, device="cuda"
    )
    metadata = torch.empty(0, dtype=torch.uint8, device="cpu")
    workspace = torch.empty(_workspace_bytes(size), dtype=torch.uint8, device="cuda")
    output = torch.empty(32, dtype=torch.uint8, device="cuda")
    ops.blake3_weight_checksum(data, metadata, workspace, output)
    assert output.cpu().numpy().tobytes().hex() == expected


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


def test_zero_weights_preserves_shared_parameters():
    target, draft = nn.Linear(2, 2), nn.Linear(2, 2)
    draft.weight = shared = target.weight
    for p in (shared, target.bias, draft.bias):
        nn.init.ones_(p)
    address = shared.untyped_storage().data_ptr()

    zero_weights(draft)
    torch.testing.assert_close(target.weight, torch.zeros_like(shared))
    torch.testing.assert_close(target.bias, torch.ones_like(target.bias))
    draft_digests = compute_tensor_digests(draft)

    zero_weights(target)
    assert draft.weight is target.weight is shared
    assert shared.untyped_storage().data_ptr() == address
    assert compute_tensor_digests(draft) == draft_digests


def _make_worker(
    target: nn.Module,
    draft: nn.Module | None = None,
    *,
    spec: str = "resident",
    pp_size: int = 1,
    draft_updates: bool = True,
    parallel_config: ParallelConfig | None = None,
) -> Worker:
    worker = object.__new__(Worker)
    worker.parallel_config = parallel_config or ParallelConfig(
        pipeline_parallel_size=pp_size, nnodes=pp_size
    )
    worker.speculative_config = (
        None
        if spec == "none"
        else SimpleNamespace(
            draft_model_config=object(), prefill_context_kv_only=spec == "kv_only"
        )
    )
    worker.model_runner = SimpleNamespace(
        get_model=lambda: target, get_draft_model=lambda: draft
    )
    worker.weight_transfer_engine = SimpleNamespace(
        supports_draft_weight_update=draft_updates
    )
    worker.synchronize_device = lambda: None
    return worker


_RESIDENT = "resident speculative draft model"


@pytest.mark.parametrize(
    "model,reset,kwargs,expected",
    [
        ("target", True, {"spec": "none"}, None),
        ("draft", False, {}, None),
        ("both", True, {}, None),
        ("draft", False, {"spec": "none"}, _RESIDENT),
        ("both", True, {"spec": "kv_only"}, _RESIDENT),
        ("draft", False, {"pp_size": 2}, None),
        ("draft", True, {"pp_size": 2}, "pipeline parallelism"),
        ("both", True, {"draft_updates": False}, "supports draft weight updates"),
        ("draft", True, {"derived": True}, "derived weights"),
    ],
    ids=[
        "target-always-ok",
        "draft-checksum-ok",
        "both-reset-ok",
        "no-draft",
        "kv-only-draft",
        "pp-checksum-ok",
        "pp-reset",
        "no-draft-updates",
        "derived-weights",
    ],
)
def test_weight_checker_conflict(model, reset, kwargs, expected):
    draft = nn.Linear(1, 1)
    if kwargs.pop("derived", False):
        draft.refresh_derived_weights = lambda: None
    worker = _make_worker(nn.Linear(1, 1), draft, **kwargs)
    conflict = worker.weight_checker_conflict(model, reset)
    if expected is None:
        assert conflict is None
    else:
        assert conflict is not None and expected in conflict


@pytest.mark.parametrize("algorithm", ["sha256", "blake3"])
def test_checksums_and_reset_select_models(monkeypatch, algorithm):
    group = SimpleNamespace(rank_in_group=0)
    for name in ("get_tp_group", "get_pp_group", "get_pcp_group"):
        monkeypatch.setattr(worker_weight_checker, name, lambda: group)
    target, draft = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    nn.init.ones_(target.weight)
    nn.init.ones_(draft.weight)

    keys = []
    for dp_rank in (0, 1):
        pc = ParallelConfig(data_parallel_size=2, data_parallel_rank=dp_rank)
        # Dense DP resets data_parallel_rank to 0 in each engine.
        pc.reconfigure_for_independent_dp_rank()
        worker = _make_worker(target, draft, parallel_config=pc)
        both = worker.compute_weight_checksums("both", algorithm)
        target_digests = worker.compute_weight_checksums("target", algorithm)
        draft_digests = worker.compute_weight_checksums("draft", algorithm)
        assert both == target_digests | draft_digests
        assert set(target_digests.values()) == set(
            compute_tensor_digests(target, algorithm).values()
        )
        assert set(draft_digests.values()) == set(
            compute_tensor_digests(draft, algorithm).values()
        )
        keys.append(sorted(both))
    assert keys == [
        [f"dp{r}:pp0:pcp0:tp0:weight", f"draft:dp{r}:pp0:pcp0:tp0:weight"]
        for r in (0, 1)
    ]

    # A non-last PP stage holds no draft.
    stage = _make_worker(target, None)
    assert stage.compute_weight_checksums(
        "both", algorithm
    ) == stage.compute_weight_checksums("target", algorithm)

    _make_worker(target, draft).reset_weights("draft")
    assert draft.weight.eq(0).all() and target.weight.eq(1).all()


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
