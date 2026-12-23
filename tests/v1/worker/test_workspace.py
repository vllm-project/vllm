# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import cast
from unittest.mock import Mock

import pytest
import torch

import vllm.v1.worker.workspace as workspace
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_worker import _num_workspace_lanes


class _SpecConfig:
    def __init__(self, dspark: bool) -> None:
        self._dspark = dspark

    def use_dspark(self) -> bool:
        return self._dspark

    @property
    def uses_separate_workspace_lane(self) -> bool:
        # Only DSpark drafts in a separate workspace lane.
        return self._dspark


class _VllmConfig:
    def __init__(self, spec_config: _SpecConfig | None) -> None:
        self.speculative_config = spec_config


@pytest.mark.parametrize(
    ("spec_config", "expected"),
    [
        (_SpecConfig(True), 2),
        (_SpecConfig(False), 1),
        (None, 1),
    ],
)
def test_workspace_lane_count_is_dspark_only(
    spec_config: _SpecConfig | None,
    expected: int,
) -> None:
    config = cast(VllmConfig, _VllmConfig(spec_config))
    assert _num_workspace_lanes(config) == expected


def test_workspace_lanes_do_not_alias_and_restore_context(monkeypatch) -> None:
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )

    assert manager._current_workspaces == [None, None, None, None]

    (target,) = manager.get_simultaneous(((512,), torch.uint8))
    with workspace.use_workspace_lane(1):
        (draft,) = manager.get_simultaneous(((256,), torch.uint8))
        (draft_reused,) = manager.get_simultaneous(((8,), torch.uint8))
    (target_reused,) = manager.get_simultaneous(((8,), torch.uint8))

    assert manager._current_workspaces[0].numel() == 512
    assert manager._current_workspaces[1].numel() == 256
    assert manager._current_workspaces[2:] == [None, None]
    assert target.data_ptr() != draft.data_ptr()
    assert draft.data_ptr() == draft_reused.data_ptr()
    assert target.data_ptr() == target_reused.data_ptr()


def test_workspace_lanes_compose_with_ubatches(monkeypatch) -> None:
    active_ubatch = [0]
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: active_ubatch[0])
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )

    pointers = set()
    for ubatch_id in range(2):
        active_ubatch[0] = ubatch_id
        for lane in range(2):
            with workspace.use_workspace_lane(lane):
                (buffer,) = manager.get_simultaneous(((16,), torch.uint8))
                pointers.add(buffer.data_ptr())

    assert len(pointers) == 4


def test_workspace_lock_blocks_growth_and_unlock_restores(monkeypatch) -> None:
    """Once locked, oversized requests fail loudly instead of reallocating the
    buffer that captured CUDA graphs point at; unlock restores growth."""
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=1)

    (buf,) = manager.get_simultaneous(((256,), torch.uint8))
    manager.lock()
    assert manager.is_locked()

    # Requests within the reserved size still reuse the same buffer.
    (same,) = manager.get_simultaneous(((256,), torch.uint8))
    (smaller,) = manager.get_simultaneous(((8,), torch.uint8))
    assert same.data_ptr() == buf.data_ptr()
    assert smaller.data_ptr() == buf.data_ptr()

    with pytest.raises(AssertionError, match="Workspace is locked"):
        manager.get_simultaneous(((512,), torch.uint8))

    manager.unlock()
    (grown,) = manager.get_simultaneous(((512,), torch.uint8))
    assert grown.numel() == 512


def test_workspace_lane_validation(monkeypatch) -> None:
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=1)

    with (
        pytest.raises(ValueError, match="non-negative"),
        workspace.use_workspace_lane(-1),
    ):
        pass

    with (
        workspace.use_workspace_lane(1),
        pytest.raises(RuntimeError, match="is not configured"),
    ):
        manager.get_simultaneous(((1,), torch.uint8))

    with pytest.raises(ValueError, match="at least one"):
        workspace.WorkspaceManager(torch.device("cpu"), num_lanes=0)


def test_persistent_resources_are_lazy_and_isolated(monkeypatch) -> None:
    """Only the requesting slot allocates; each ubatch/lane owns its resource."""
    active_ubatch = 0
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: active_ubatch)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )
    factory = Mock(side_effect=lambda: {"buffer": torch.zeros(8)})
    resources = []
    for ubatch in range(2):
        active_ubatch = ubatch
        for lane in range(2):
            with workspace.use_workspace_lane(lane):
                resource = manager.get_persistent_resource("scratch", factory)
                resources.append(resource)
                resource["buffer"].fill_(len(resources))
                assert manager.get_persistent_resource("scratch", factory) is resource
                assert factory.call_count == len(resources)

    assert len({r["buffer"].data_ptr() for r in resources}) == 4
    for i, resource in enumerate(resources, 1):
        assert torch.all(resource["buffer"] == i)


def test_persistent_resource_lock_applies_to_each_slot(monkeypatch) -> None:
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=2)
    factory = Mock(side_effect=object)
    first = manager.get_persistent_resource("scratch", factory)
    manager.lock()
    assert manager.get_persistent_resource("scratch", factory) is first
    with pytest.raises(AssertionError, match="was not allocated during warmup"):
        manager.get_persistent_resource("new", factory)
    with workspace.use_workspace_lane(1):
        with pytest.raises(AssertionError, match="was not allocated during warmup"):
            manager.get_persistent_resource("scratch", factory)
        assert factory.call_count == 1
        manager.unlock()
        assert manager.get_persistent_resource("scratch", factory) is not first
    assert manager.get_persistent_resource("scratch", factory) is first


def test_persistent_tensor_preserves_contents_and_rejects_changes() -> None:
    """Initialization happens once and transient scratch cannot overwrite locks."""
    manager = workspace.WorkspaceManager(torch.device("cpu"))
    first = manager.get_persistent("locks", (8,), torch.int32, zero_init=True)
    assert torch.count_nonzero(first) == 0
    first.fill_(1)
    (scratch,) = manager.get_simultaneous(((1024,), torch.uint8))
    scratch.zero_()
    assert manager.get_persistent("locks", (8,), torch.int32, zero_init=True) is first
    assert torch.all(first == 1)
    with pytest.raises(ValueError, match="requested shape"):
        manager.get_persistent("locks", (16,), torch.int32)
    with pytest.raises(ValueError, match="requested shape"):
        manager.get_persistent("locks", (8,), torch.int64)
    manager.lock()
    assert manager.get_persistent("locks", (8,), torch.int32) is first
    with pytest.raises(AssertionError, match="was not allocated during warmup"):
        manager.get_persistent("new", (8,), torch.int32)


def test_retained_span_survives_small_scratch_at_the_tail(monkeypatch) -> None:
    """The retained span sits at the workspace end, so head-sized scratch
    requests leave its bytes intact and the next same-key call reports so."""
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cpu"))
    (full,) = manager.get_simultaneous(((4096,), torch.uint8))

    span, intact = manager.get_retained("kv", (256,), torch.int32)
    assert not intact
    assert span.data_ptr() == full.data_ptr() + 4096 - 1024
    span.copy_(torch.arange(256, dtype=torch.int32))

    (head,) = manager.get_simultaneous(((3072,), torch.uint8))
    head.fill_(7)
    again, intact = manager.get_retained("kv", (256,), torch.int32)
    assert intact
    assert again.data_ptr() == span.data_ptr()
    assert torch.equal(again, torch.arange(256, dtype=torch.int32))


@pytest.mark.parametrize(
    "disturb",
    ["scratch_overlap", "other_key", "other_size", "reallocation"],
)
def test_retained_span_reports_disturbance(monkeypatch, disturb: str) -> None:
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cpu"))
    manager.get_simultaneous(((4096,), torch.uint8))
    manager.get_retained("kv", (256,), torch.int32)

    if disturb == "scratch_overlap":
        # One byte past the head of the span is enough.
        manager.get_simultaneous(((3073,), torch.uint8))
    elif disturb == "other_key":
        manager.get_retained("other", (256,), torch.int32)
    elif disturb == "other_size":
        manager.get_retained("kv", (128,), torch.int32)
    else:
        manager.get_simultaneous(((8192,), torch.uint8))

    _, intact = manager.get_retained("kv", (256,), torch.int32)
    assert not intact
    # The call itself re-arms the span.
    _, intact = manager.get_retained("kv", (256,), torch.int32)
    assert intact


def test_retained_span_is_per_slot(monkeypatch) -> None:
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=2)
    manager.get_simultaneous(((4096,), torch.uint8))
    manager.get_retained("kv", (256,), torch.int32)
    with workspace.use_workspace_lane(1):
        # Another lane's scratch and span requests do not touch lane 0.
        manager.get_simultaneous(((4096,), torch.uint8))
        _, intact = manager.get_retained("kv", (256,), torch.int32)
        assert not intact
    _, intact = manager.get_retained("kv", (256,), torch.int32)
    assert intact


def test_profile_reservation_covers_microbatches_per_lane(monkeypatch):
    """Every slot fits after locking without growing lanes or shrinking peers."""
    active_ubatch = 0
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: active_ubatch)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )
    manager.get_simultaneous(((512,), torch.uint8))
    with workspace.use_workspace_lane(1):
        manager.get_simultaneous(((256,), torch.uint8))
    active_ubatch = 1
    (larger_peer,) = manager.get_simultaneous(((1024,), torch.uint8))
    larger_peer.fill_(17)

    manager.reserve_ubatch_workspaces(lane=0)
    manager.reserve_ubatch_workspaces(lane=1)
    manager.lock()

    for ubatch, lane_sizes in enumerate(((512, 256), (1024, 256))):
        active_ubatch = ubatch
        for lane, capacity in enumerate(lane_sizes):
            with workspace.use_workspace_lane(lane):
                (buffer,) = manager.get_simultaneous(((capacity,), torch.uint8))
                if ubatch == 1 and lane == 0:
                    assert buffer.data_ptr() == larger_peer.data_ptr()
                    assert torch.all(buffer == 17)
                with pytest.raises(AssertionError, match="Workspace is locked"):
                    manager.get_simultaneous(((capacity + 1,), torch.uint8))


def test_reserve_persistent_covers_slots_and_respects_lock(monkeypatch) -> None:
    """reserve_persistent pre-allocates fixed tensors across ubatches/lanes."""
    active_ubatch = 0
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: active_ubatch)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )

    manager.reserve_persistent(
        "locks", (8,), torch.int32, zero_init=True, all_ubatches=True
    )
    with workspace.use_workspace_lane(1):
        manager.reserve_persistent("locks", (8,), torch.int32, zero_init=True)
    # Idempotent re-reservation preserves existing storage; mismatch fails.
    manager.reserve_persistent(
        "locks", (8,), torch.int32, zero_init=True, all_ubatches=True
    )
    with pytest.raises(ValueError, match="requested shape"):
        manager.reserve_persistent("locks", (16,), torch.int32, all_ubatches=True)
    with pytest.raises(RuntimeError, match="is not configured"):
        manager.reserve_persistent("locks", (8,), torch.int32, lane=2)

    manager.lock()
    ptrs: list[int] = []
    for ubatch in (0, 1):
        active_ubatch = ubatch
        t = manager.get_persistent("locks", (8,), torch.int32, zero_init=True)
        assert torch.count_nonzero(t) == 0
        ptrs.append(t.data_ptr())
    assert ptrs[0] != ptrs[1]

    active_ubatch = 0
    with workspace.use_workspace_lane(1):
        lane1_t = manager.get_persistent("locks", (8,), torch.int32, zero_init=True)
        assert lane1_t.data_ptr() not in ptrs
        with pytest.raises(AssertionError, match="Workspace is locked"):
            manager.reserve_persistent("new_locks", (8,), torch.int32)
    active_ubatch = 1
    with (
        workspace.use_workspace_lane(1),
        pytest.raises(AssertionError, match="was not allocated during warmup"),
    ):
        manager.get_persistent("locks", (8,), torch.int32, zero_init=True)
