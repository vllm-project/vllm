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
from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
    TrtLlmMxfp4LoRAExperts,
)
from vllm.model_executor.model_loader import weight_checksum
from vllm.model_executor.model_loader.weight_checksum import (
    compute_tensor_digests,
    zero_weights,
)
from vllm.model_executor.utils import derived_tensors, refill_derived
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
        # Persistent buffers (float, int, singleton strided) are hashed, not zeroed.
        self.register_buffer("k_scale", torch.tensor(2.0))
        self.register_buffer("summary_idxs", torch.tensor([1, 3, 5], dtype=torch.int64))
        self.register_buffer("singleton_strided", torch.tensor([2.0, 3.0])[::2])
        # Non-persistent scratch buffers are excluded unless tracked via refill_derived.
        self.register_buffer("scratch", torch.tensor(3.0), persistent=False)


def test_digests_cover_parameters_and_persistent_buffers():
    assert set(compute_tensor_digests(_Model())) == {
        "linear.weight",
        "linear.bias",
        "strided",
        "scalar",
        "k_scale",
        "summary_idxs",
        "singleton_strided",
    }


def test_zero_weights_changes_every_parameter_and_no_buffer():
    model = _Model()
    before = compute_tensor_digests(model)
    zero_weights(model)
    after = compute_tensor_digests(model)
    for name in ("linear.weight", "linear.bias", "strided", "scalar"):
        assert before[name] != after[name]
    for name in ("k_scale", "summary_idxs", "singleton_strided"):
        assert after[name] == before[name]
    assert model.k_scale.item() == 2.0
    assert torch.equal(model.summary_idxs, torch.tensor([1, 3, 5], dtype=torch.int64))
    assert model.singleton_strided.item() == 2.0
    assert model.scratch.item() == 3.0


def test_derived_tensors_and_keep_constants_checksum_and_reset():
    model = nn.Module()
    model.layer = nn.Linear(2, 2, bias=False)
    nn.init.ones_(model.layer.weight)
    refill_derived(model.layer, "_a1_gscale", torch.full((2,), 3.0))
    refill_derived(model.layer, "_mask", torch.tensor([True, False]))
    # Mirror gate_linear.py: a persistent=False buffer populated via refill_derived.
    model.layer.register_buffer("_bf16x3_weight", None, persistent=False)
    refill_derived(model.layer, "_bf16x3_weight", torch.full((2,), 4.0))
    refill_derived(model.layer, "_opt", torch.ones(2))
    refill_derived(model.layer, "_opt", None)
    refill_derived(model.layer, "_handle", torch.ones(2))
    refill_derived(model.layer, "_handle", SimpleNamespace(w=torch.ones(2)))
    assert "_handle" not in derived_tensors(model.layer)

    experts = object.__new__(TrtLlmMxfp4LoRAExperts)
    experts.gemm1_alpha = torch.tensor([5.0])
    experts.keep_constants(model.layer)

    before = compute_tensor_digests(model)
    assert set(before) == {
        "layer.weight",
        "layer._a1_gscale",
        "layer._mask",
        "layer._bf16x3_weight",
        "layer._experts_gemm1_alpha",
    }

    zero_weights(model)
    after = compute_tensor_digests(model)
    for name in (
        "layer.weight",
        "layer._a1_gscale",
        "layer._mask",
        "layer._bf16x3_weight",
    ):
        assert after[name] != before[name]
    assert after["layer._experts_gemm1_alpha"] == before["layer._experts_gemm1_alpha"]
    assert experts.gemm1_alpha.item() == 5.0

    model.layer.weight.data.fill_(1.0)
    refill_derived(model.layer, "_a1_gscale", torch.full((2,), 3.0))
    refill_derived(model.layer, "_mask", torch.tensor([True, False]))
    refill_derived(model.layer, "_bf16x3_weight", torch.full((2,), 4.0))
    assert compute_tensor_digests(model) == before


def test_reset_protects_aliases_of_protected_storage():
    model = nn.Module()
    model.register_buffer("buf", torch.tensor([2.0, 3.0]))
    model.param_alias = nn.Parameter(model.buf)
    # Non-zero storage offset guards against comparing tensor.data_ptr().
    derived_alias = refill_derived(model, "_derived_alias", model.buf[1:])

    const = refill_derived(model, "_const", torch.tensor([4.0, 5.0]), is_constant=True)
    const_alias = refill_derived(model, "_const_alias", const.view(2, 1))

    # Parameter-to-parameter aliases (tied/shared views) must still reset.
    p = nn.Parameter(torch.tensor([6.0, 7.0]))
    model.p1 = model.p2 = p
    model.p_view = nn.Parameter(p.data[:1])

    zero_weights(model)
    torch.testing.assert_close(model.buf, torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(derived_alias, torch.tensor([3.0]))
    torch.testing.assert_close(const, torch.tensor([4.0, 5.0]))
    torch.testing.assert_close(const_alias, torch.tensor([[4.0], [5.0]]))
    torch.testing.assert_close(model.p1, torch.zeros(2))
    torch.testing.assert_close(model.p_view, torch.zeros(1))


def test_skip_weight_check_excludes_storage_from_checksum_and_reset():
    model = nn.Module()
    model.kept = nn.Parameter(torch.ones(2))
    skipped_data = torch.full((2,), 2.0)
    # Non-zero-offset alias registered before the flagged tensor is still excluded.
    model.alias_of_skipped = nn.Parameter(skipped_data[1:])
    model.skipped_param = nn.Parameter(skipped_data)
    model.skipped_param._skip_weight_check = True
    # An empty view still shares storage with its base tensor.
    model.empty_view_base = nn.Parameter(torch.full((2,), 2.5))
    empty_view = refill_derived(model, "_empty_view", model.empty_view_base.data[1:1])
    empty_view._skip_weight_check = True
    model.register_buffer("skipped_buf", torch.full((2,), 3.0))
    model.skipped_buf._skip_weight_check = True
    skipped_derived = refill_derived(model, "_skipped_derived", torch.full((2,), 4.0))
    skipped_derived._skip_weight_check = True

    assert set(compute_tensor_digests(model)) == {"kept"}

    zero_weights(model)
    torch.testing.assert_close(model.kept, torch.zeros(2))
    torch.testing.assert_close(model.skipped_param, torch.full((2,), 2.0))
    torch.testing.assert_close(model.empty_view_base, torch.full((2,), 2.5))
    torch.testing.assert_close(model.skipped_buf, torch.full((2,), 3.0))
    torch.testing.assert_close(skipped_derived, torch.full((2,), 4.0))


def test_skip_weight_check_on_wrapper_subclass():
    model = nn.Module()
    outer = nn.Parameter(
        TwoTensor(torch.full((2,), 5.0), torch.full((2,), 6.0)), requires_grad=False
    )
    outer._skip_weight_check = True
    model.outer = outer

    model.partial = nn.Parameter(
        TwoTensor(torch.full((2,), 7.0), torch.full((2,), 8.0)), requires_grad=False
    )
    model.partial.a._skip_weight_check = True

    assert set(compute_tensor_digests(model)) == {"partial.b"}

    zero_weights(model)
    torch.testing.assert_close(outer.a, torch.full((2,), 5.0))
    torch.testing.assert_close(outer.b, torch.full((2,), 6.0))
    torch.testing.assert_close(model.partial.a, torch.full((2,), 7.0))
    torch.testing.assert_close(model.partial.b, torch.zeros(2))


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


def test_checksums_and_reset_select_models(monkeypatch):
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
        keys.append(sorted(worker.compute_weight_checksums("both")))
    assert keys == [
        [f"dp{r}:pp0:pcp0:tp0:weight", f"draft:dp{r}:pp0:pcp0:tp0:weight"]
        for r in (0, 1)
    ]

    # A non-last PP stage holds no draft.
    stage = _make_worker(target, None)
    assert stage.compute_weight_checksums("both") == stage.compute_weight_checksums(
        "target"
    )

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
    for name, tensor in model.state_dict(keep_vars=True).items():
        parts = [(name, tensor)]
        if isinstance(tensor, TwoTensor):
            parts = [(f"{name}.{a}", getattr(tensor, a)) for a in ("a", "b")]
        for key, t in parts:
            data = (
                t.detach()
                .cpu()
                .contiguous()
                .unsqueeze(-1)
                .view(torch.uint8)
                .flatten()
                .numpy()
            )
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
