# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import pytest

from vllm.exceptions import VLLMValidationError
from vllm.v1.request_groups import RequestGroup, RequestGroupTable

pytestmark = pytest.mark.cpu_test


def test_rejected_replacement_preserves_epoch_and_live_requests():
    table = RequestGroupTable()
    ref, _ = table.advance(1, max_inflight=2)
    table.admit(ref, "a", lambda: None)
    newer = RequestGroup(ref.id, 2)

    def reject():
        raise ValueError("queue full")

    with pytest.raises(ValueError, match="queue full"):
        table.admit(newer, "b", reject)
    assert table.admit(ref, "c", lambda: None)[1] == []
    queued = []
    assert table.admit(newer, "d", lambda: queued.append("d"))[1] == ["a", "c"]
    assert queued == ["d"]
    with pytest.raises(VLLMValidationError, match="stale"):
        table.admit(ref, "late", pytest.fail)


def test_same_epoch_evicts_oldest_live_request():
    table = RequestGroupTable()
    ref, _ = table.advance(0, max_inflight=2)
    state, _ = table.admit(ref, "z", lambda: None)
    table.admit(ref, "a", lambda: None)
    state.finish("a")
    assert table.admit(ref, "b", lambda: None)[1] == []
    with pytest.raises(VLLMValidationError, match="duplicate"):
        table.admit(ref, "b", pytest.fail)
    assert table.admit(ref, "c", lambda: None)[1] == ["z"]
    assert table.advance(1, ref.id)[1] == ["b", "c"]


def test_advance_past_a_completed_request():
    table = RequestGroupTable()
    submitted, _ = table.advance(0, max_inflight=2)
    state, _ = table.admit(submitted, "done", lambda: None)
    table.admit(submitted, "running", lambda: None)
    state.finish("done")

    current, victims = table.advance(1, submitted.id)
    assert victims == ["running"]
    assert submitted == RequestGroup(current.id, 0)
    assert current.epoch == 1

    # Cleanup of the retired request can follow admission in the new epoch.
    table.admit(current, "fresh", lambda: None)
    state.finish("running")
    assert table.advance(2, current.id)[1] == ["fresh"]


def test_advance_leaves_other_groups_live():
    table = RequestGroupTable()
    first, _ = table.advance(0)
    second, _ = table.advance(0)
    table.admit(first, "a", lambda: None)
    table.admit(second, "b", lambda: None)
    assert table.advance(1, first.id)[1] == ["a"]
    assert table.admit(second, "c", lambda: None)[1] == ["b"]


def test_advance_is_monotonic_and_close_prevents_reuse():
    table = RequestGroupTable()
    ref, _ = table.advance(2)
    table.admit(ref, "a", lambda: None)
    assert table.advance(2, ref.id) == (ref, [])
    assert table.advance(1, ref.id) == (ref, [])
    with pytest.raises(VLLMValidationError, match="max_inflight"):
        table.advance(3, ref.id, max_inflight=2)
    assert table.advance(2, ref.id, close=True) == (ref, ["a"])
    with pytest.raises(VLLMValidationError, match="unknown"):
        table.admit(ref, "late", pytest.fail)
    with pytest.raises(VLLMValidationError, match="unknown"):
        table.advance(3, ref.id)


def test_capacity_only_reclaims_expired_idle_groups():
    table = RequestGroupTable(max_groups=1)
    ref, _ = table.advance(1)
    state, _ = table.admit(ref, "a", lambda: None)
    table.idle_ttl_s = 0
    with pytest.raises(VLLMValidationError, match="capacity"):
        table.advance(2)
    state.finish("a")
    replacement, _ = table.advance(2)
    assert replacement.id != ref.id
    with pytest.raises(VLLMValidationError, match="expired"):
        table.admit(replacement, "late", pytest.fail)


@pytest.mark.parametrize("epoch", [-1, 2**63, True])
def test_invalid_epoch(epoch):
    with pytest.raises(VLLMValidationError, match="epoch"):
        RequestGroup("group", epoch)


@pytest.mark.parametrize("limit", [0, 17, True])
def test_invalid_limit(limit):
    with pytest.raises(VLLMValidationError, match="max_inflight"):
        RequestGroupTable().advance(0, max_inflight=limit)


def test_group_msgpack_round_trip():
    ref, _ = RequestGroupTable().advance(2**63 - 1, max_inflight=16)
    payload = msgspec.msgpack.encode(ref)
    assert msgspec.msgpack.decode(payload, type=RequestGroup) == ref


def test_malformed_close_does_not_cancel_live_requests():
    table = RequestGroupTable()
    ref, _ = table.advance(0)
    table.admit(ref, "live", lambda: None)
    with pytest.raises(VLLMValidationError, match="boolean"):
        table.advance(1, ref.id, close="false")  # type: ignore[arg-type]
    assert table.advance(1, ref.id)[1] == ["live"]
