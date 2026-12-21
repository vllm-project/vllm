# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.testing._internal.two_tensor import TwoTensor
from transformers import LlamaConfig

from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.model_executor import parameter
from vllm.model_executor.model_loader import weight_checksum
from vllm.model_executor.model_loader.weight_checksum import (
    WeightCheckerConflictError,
    compute_tensor_digests,
    extract_weight_checker_conflict,
    has_weight_data,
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

    assert has_weight_data(model)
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


def _patch_dist_groups(monkeypatch, *, is_last_rank: bool = True) -> None:
    group = SimpleNamespace(rank_in_group=0, is_last_rank=is_last_rank)
    for name in ("get_tp_group", "get_pp_group", "get_pcp_group"):
        monkeypatch.setattr(worker_weight_checker, name, lambda: group)


def _make_worker(
    parallel_config: ParallelConfig,
    speculative_config: SpeculativeConfig | None,
    target_model: nn.Module,
    draft_model: nn.Module | None = None,
    *,
    supports_draft_weight_update: bool = False,
    weight_update_active: bool = False,
    incomplete_weight_update: bool = False,
    weights_asleep: bool = False,
) -> Worker:
    worker = object.__new__(Worker)
    worker.parallel_config = parallel_config
    worker.speculative_config = speculative_config
    worker.model_runner = SimpleNamespace(
        get_model=lambda: target_model,
        get_draft_model=lambda: draft_model,
    )
    worker.weight_transfer_engine = (
        SimpleNamespace(supports_draft_weight_update=True)
        if supports_draft_weight_update
        else None
    )
    worker._weight_update_active = weight_update_active
    worker._incomplete_weight_updates = {False} if incomplete_weight_update else set()
    worker._weights_asleep = weights_asleep
    worker.synchronize_device = lambda: None
    return worker


def _draft_spec_config(tmp_path, *, prefill_context_kv_only: bool = False):
    model_dir = tmp_path / "tiny-llama"
    if not model_dir.exists():
        LlamaConfig(
            architectures=["LlamaForCausalLM"],
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        ).save_pretrained(model_dir)
    model_config = ModelConfig(model=str(model_dir), skip_tokenizer_init=True)
    spec = SpeculativeConfig(
        method="draft_model",
        model=str(model_dir),
        num_speculative_tokens=1,
        target_model_config=model_config,
        target_parallel_config=ParallelConfig(),
    )
    if prefill_context_kv_only:
        spec.prefill_context_kv_only = True
    return spec


def test_dense_dp_replicas_get_distinct_key_prefixes(tmp_path, monkeypatch):
    _patch_dist_groups(monkeypatch)
    model, draft = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    spec = _draft_spec_config(tmp_path)
    keys = []
    for dp_rank in (0, 1):
        pc = ParallelConfig(data_parallel_size=2, data_parallel_rank=dp_rank)
        # Dense DP resets data_parallel_rank to 0 in each engine.
        pc.reconfigure_for_independent_dp_rank()
        worker = _make_worker(pc, spec, model, draft)
        t = worker.compute_weight_checksums("target")
        d = worker.compute_weight_checksums("draft")
        b = worker.compute_weight_checksums("both")
        assert b == {**t, **d}
        keys.extend(t)
    assert keys == ["dp0:pp0:pcp0:tp0:weight", "dp1:pp0:pcp0:tp0:weight"]

    # Non-last PP stages carry no draft model and skip draft digests without conflict.
    _patch_dist_groups(monkeypatch, is_last_rank=False)
    pp2 = ParallelConfig(pipeline_parallel_size=2, nnodes=2)
    worker = _make_worker(pp2, spec, model, None)
    assert worker.compute_weight_checksums("draft") == {}
    assert worker.compute_weight_checksums("both") == worker.compute_weight_checksums(
        "target"
    )


def test_weight_checker_conflict_guards_preserve_weights(tmp_path, monkeypatch):
    _patch_dist_groups(monkeypatch)
    target, draft = nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)
    nn.init.ones_(target.weight)
    nn.init.ones_(draft.weight)
    before = (compute_tensor_digests(target), compute_tensor_digests(draft))
    pc = ParallelConfig()
    pp2 = ParallelConfig(pipeline_parallel_size=2, nnodes=2)
    spec = _draft_spec_config(tmp_path)
    kv_only = _draft_spec_config(tmp_path, prefill_context_kv_only=True)
    ngram = SpeculativeConfig(method="ngram", num_speculative_tokens=1)
    empty = nn.Module()
    empty.weight = nn.Parameter(torch.empty(0))
    assert not has_weight_data(empty)

    asleep = _make_worker(pc, spec, target, draft, weights_asleep=True)
    with pytest.raises(WeightCheckerConflictError, match="asleep"):
        asleep.compute_weight_checksums("both")
    with pytest.raises(WeightCheckerConflictError, match="asleep"):
        asleep.reset_weights("both")

    for kw in ({"weight_update_active": True}, {"incomplete_weight_update": True}):
        busy = _make_worker(pc, None, target, **kw)
        with pytest.raises(
            WeightCheckerConflictError, match="active or incomplete weight update"
        ):
            busy.compute_weight_checksums("target")
        with pytest.raises(
            WeightCheckerConflictError, match="active or incomplete weight update"
        ):
            busy.reset_weights("target")

    for invalid_spec in (None, ngram, kv_only):
        worker = _make_worker(
            pc, invalid_spec, target, draft, supports_draft_weight_update=True
        )
        for sel in ("draft", "both"):
            with pytest.raises(
                WeightCheckerConflictError, match="resident speculative draft model"
            ):
                worker.compute_weight_checksums(sel)
            with pytest.raises(
                WeightCheckerConflictError, match="resident speculative draft model"
            ):
                worker.reset_weights(sel)

    missing = _make_worker(pc, spec, target, None, supports_draft_weight_update=True)
    with pytest.raises(
        WeightCheckerConflictError, match="Missing resident draft model"
    ):
        missing.compute_weight_checksums("draft")
    with pytest.raises(
        WeightCheckerConflictError, match="Missing resident draft model"
    ):
        missing.reset_weights("draft")

    empty_worker = _make_worker(pc, spec, target, empty)
    with pytest.raises(WeightCheckerConflictError, match="nonempty weights"):
        empty_worker.compute_weight_checksums("draft")

    no_backend = _make_worker(
        pc, spec, target, draft, supports_draft_weight_update=False
    )
    with pytest.raises(
        WeightCheckerConflictError, match="supports draft weight updates"
    ):
        no_backend.reset_weights("draft")

    pp_worker = _make_worker(pc, spec, target, draft, supports_draft_weight_update=True)
    pp_worker.parallel_config = pp2
    for sel in ("draft", "both"):
        with pytest.raises(WeightCheckerConflictError, match="pipeline parallelism"):
            pp_worker.reset_weights(sel)

    draft.refresh_derived_weights = lambda: None
    derived_worker = _make_worker(
        pc, spec, target, draft, supports_draft_weight_update=True
    )
    for sel in ("draft", "both"):
        with pytest.raises(WeightCheckerConflictError, match="derived weights"):
            derived_worker.reset_weights(sel)

    assert (compute_tensor_digests(target), compute_tensor_digests(draft)) == before


def test_extract_weight_checker_conflict_survives_rpc_wrapping():
    reason = "Cannot reset weights while weight memory is asleep."
    direct = WeightCheckerConflictError(reason)
    assert extract_weight_checker_conflict(direct) == reason
    assert (
        extract_weight_checker_conflict(
            Exception(f"Call to collective_rpc method failed: {direct}")
        )
        == reason
    )
    assert (
        extract_weight_checker_conflict(
            Exception(
                "Call to collective_rpc method failed: "
                f"Worker failed with error '{direct}', "
                "please check the stack trace above for the root cause"
            )
        )
        == reason
    )
    assert extract_weight_checker_conflict(RuntimeError("CUDA out of memory")) is None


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
