# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.testing._internal.two_tensor import TwoTensor

from vllm.config import ParallelConfig
from vllm.model_executor import parameter
from vllm.model_executor.model_loader.weight_checksum import (
    compute_tensor_digests,
    has_weight_data,
    zero_weights,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.worker import weight_checker as worker_weight_checker
from vllm.v1.worker.weight_checker import (
    compute_worker_weight_checksums,
    reset_worker_weights,
)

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


def _patch_dist_groups(monkeypatch) -> None:
    group = SimpleNamespace(rank_in_group=0, is_last_rank=True)
    for name in ("get_tp_group", "get_pp_group", "get_pcp_group"):
        monkeypatch.setattr(worker_weight_checker, name, lambda: group)


def test_dense_dp_replicas_get_distinct_key_prefixes(monkeypatch):
    _patch_dist_groups(monkeypatch)
    model, draft = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    spec = SimpleNamespace(draft_model_config=object(), prefill_context_kv_only=False)
    keys = []
    for dp_rank in (0, 1):
        pc = ParallelConfig(data_parallel_size=2, data_parallel_rank=dp_rank)
        # Dense DP resets data_parallel_rank to 0 in each engine.
        pc.reconfigure_for_independent_dp_rank()
        t = compute_worker_weight_checksums(
            "target", pc, spec, lambda: model, lambda: draft
        )
        d = compute_worker_weight_checksums(
            "draft", pc, spec, lambda: model, lambda: draft
        )
        b = compute_worker_weight_checksums(
            "both", pc, spec, lambda: model, lambda: draft
        )
        assert t["status"] == d["status"] == b["status"] == "ok"
        assert b["checksums"] == {**t["checksums"], **d["checksums"]}
        keys.extend(t["checksums"])
    assert keys == ["dp0:pp0:pcp0:tp0:weight", "dp1:pp0:pcp0:tp0:weight"]


def test_weight_checker_conflict_guards_preserve_weights(monkeypatch):
    _patch_dist_groups(monkeypatch)
    target, draft = nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)
    nn.init.ones_(target.weight)
    nn.init.ones_(draft.weight)
    before = (compute_tensor_digests(target), compute_tensor_digests(draft))
    pc = ParallelConfig()
    spec = SimpleNamespace(draft_model_config=object(), prefill_context_kv_only=False)
    kv_only = SimpleNamespace(draft_model_config=object(), prefill_context_kv_only=True)
    empty = nn.Module()
    empty.weight = nn.Parameter(torch.empty(0))
    assert not has_weight_data(empty)

    for kw in ({"weight_update_active": True}, {"has_incomplete_weight_update": True}):
        c = compute_worker_weight_checksums(
            "target", pc, None, lambda: target, lambda: None, **kw
        )
        r = reset_worker_weights(
            "target", pc, None, lambda: target, lambda: None, lambda: False, **kw
        )
        assert c["status"] == r["status"] == "conflict"
        assert (
            "active or incomplete weight update" in c["error"]
            and "active or incomplete weight update" in r["error"]
        )

    for sel in ("draft", "both"):
        c = compute_worker_weight_checksums(
            sel, pc, kv_only, lambda: target, lambda: draft
        )
        r = reset_worker_weights(
            sel, pc, kv_only, lambda: target, lambda: draft, lambda: True
        )
        assert c["status"] == r["status"] == "conflict"
        assert "resident speculative draft model" in c["error"]

    c = compute_worker_weight_checksums(
        "draft", pc, spec, lambda: target, lambda: empty
    )
    assert c["status"] == "conflict" and "nonempty weights" in c["error"]
    r = reset_worker_weights(
        "draft", pc, spec, lambda: target, lambda: draft, lambda: False
    )
    assert r["status"] == "conflict" and "supports draft weight updates" in r["error"]

    draft.refresh_derived_weights = lambda: None
    for sel in ("draft", "both"):
        r = reset_worker_weights(
            sel, pc, spec, lambda: target, lambda: draft, lambda: True
        )
        assert r["status"] == "conflict" and "derived weights" in r["error"]

    assert (compute_tensor_digests(target), compute_tensor_digests(draft)) == before


def test_engine_core_rejects_weight_checker_while_weights_are_asleep():
    core = object.__new__(EngineCore)
    core.model_executor = SimpleNamespace(
        sleeping_tags={"weights"},
        collective_rpc=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("collective_rpc must not run while weights are asleep")
        ),
    )
    c = core.compute_weight_checksums("both")
    assert len(c) == 1 and c[0]["status"] == "conflict" and "asleep" in c[0]["error"]
    r = core.reset_weights("both")
    assert r["status"] == "conflict" and "asleep" in r["error"]
