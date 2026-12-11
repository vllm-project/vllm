# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RecoverSSM commit deferred to the PP postprocess on non-last ranks.

A non-last pipeline-parallel rank commits a step ``pp_size`` steps later, after
the other micro-batch has recorded its own step. ``detach_step`` hands the step
over with its commit index tensors cloned, and ``commit_step(step=...)`` commits
that step, skipping rows whose request was freed in between.

``PPHandler.attach_recoverssm_step`` hands the step to the PP slot that
``receive`` just filled. That slot can still be an unposted ``DeferredRecv``;
the step must reach the ``PendingRecv`` that ``_post_recv`` makes from it.
"""

import contextlib
from collections import deque
from dataclasses import dataclass, field
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.distributed.pp_transport import NcclBroadcast, PPBroadcast
from vllm.v1.worker.gpu import pp_utils
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState


@dataclass
class _Commit:
    state_indices: torch.Tensor
    query_start_loc: torch.Tensor


@dataclass
class _Metadata:
    num_spec_decodes: int
    recoverssm_commit: _Commit | None
    seen: list = field(default_factory=list)

    def commit_recoverssm_state(self, num_accepted_tokens):
        self.seen.append((num_accepted_tokens.clone(), self.recoverssm_commit))
        return None


def _state_with_step(md):
    state = RecoverSSMState()
    state._step = (md,)
    return state


def test_detach_clones_commit_tensors_and_clears_the_record():
    commit = _Commit(torch.tensor([[3], [5]]), torch.tensor([0, 2, 4]))
    state = _state_with_step(_Metadata(2, commit))
    step = state.detach_step()
    assert state._step is None
    # A later step rebuilding the persistent buffers must not change the record.
    commit.state_indices.fill_(-7)
    commit.query_start_loc.fill_(-7)
    assert step[0].recoverssm_commit.state_indices.tolist() == [[3], [5]]
    assert step[0].recoverssm_commit.query_start_loc.tolist() == [0, 2, 4]


def test_detach_without_a_recorded_step_returns_none():
    assert RecoverSSMState().detach_step() is None


def test_deferred_commit_uses_the_given_step_not_the_current_one():
    deferred = _Metadata(2, _Commit(torch.tensor([[1], [2]]), torch.tensor([0, 2, 4])))
    current = _Metadata(1, _Commit(torch.tensor([[9]]), torch.tensor([0, 2])))
    state = _state_with_step(current)
    num_sampled = torch.tensor([2, 1, 0, 0], dtype=torch.int32)  # padded past 2 rows
    state.commit_step(
        num_sampled,
        torch.tensor([4, 6]),
        state_indices=None,
        num_accepted_tokens=torch.ones(8, dtype=torch.int32),
        step=(deferred,),
    )
    assert len(deferred.seen) == 1 and not current.seen
    assert state._step == (current,)  # the current record stays for its own commit
    assert deferred.seen[0][0].tolist() == [2, 1, 0, 0]


def test_deferred_commit_skips_rows_freed_in_between():
    md = _Metadata(
        3, _Commit(torch.tensor([[1], [2], [3]]), torch.tensor([0, 2, 4, 6]))
    )
    num_sampled = torch.tensor([2, 2, 1, 0], dtype=torch.int32)  # 3 rows + padding
    RecoverSSMState().commit_step(
        num_sampled,
        torch.tensor([4, -1, 6]),  # the second request was freed
        state_indices=None,
        num_accepted_tokens=torch.ones(8, dtype=torch.int32),
        step=(md,),
    )
    assert md.seen[0][0].tolist() == [2, 0, 1, 0]
    assert num_sampled.tolist() == [2, 2, 1, 0]  # the broadcast buffer is not modified


def _decode_batch(num_reqs):
    return Mock(
        num_reqs=num_reqs,
        num_computed_tokens_np=np.full(num_reqs, 100, dtype=np.int32),
        prefill_len_np=np.full(num_reqs, 50, dtype=np.int32),
        num_scheduled_tokens=np.ones(num_reqs, dtype=np.int32),
        is_prefilling_np=None,
        max_seq_len_np=None,
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        num_draft_tokens=2,
    )


def _prefill_batch():
    return Mock(
        num_reqs=2,
        num_computed_tokens_np=np.array([0, 512], dtype=np.int32),
        prefill_len_np=np.array([4096, 4096], dtype=np.int32),
        num_scheduled_tokens=np.array([448, 448], dtype=np.int32),
        is_prefilling_np=None,
        max_seq_len_np=None,
        idx_mapping_np=np.arange(2, dtype=np.int32),
        num_draft_tokens=2,
    )


def _received(spec):
    """What a broadcast receive returns: one mock tensor per requested name."""
    out = {}
    for name in spec:
        tensor = Mock()
        tensor.unbind.return_value = (Mock(), Mock())
        out[name] = tensor
    return out


def _non_last_rank(monkeypatch, pp_size, broadcast_spec=NcclBroadcast):
    """A non-last rank's PPHandler that runs the real queue code, including
    `_post_recv`, with only the broadcasts and streams mocked. Built without
    `__init__` (which sets up the process groups); an attribute the code
    reads but this does not set raises instead of passing silently."""
    monkeypatch.setattr(
        pp_utils.torch.cuda, "stream", lambda stream: contextlib.nullcontext()
    )
    handler = object.__new__(pp_utils.PPHandler)
    handler.is_last_rank = False
    handler._broadcast_ready = True
    handler.broadcasts = {}
    for name in ("sampled", "drafts"):
        broadcast = Mock(spec=broadcast_spec)
        broadcast.recv.side_effect = _received
        handler.broadcasts[name] = broadcast
    handler.queue = deque([None] * pp_size)
    handler.req_idx_gen_np = np.zeros(16, dtype=np.int32)
    handler.max_sample_len = 3
    handler.num_speculative_steps = 2
    handler.main_stream = Mock()
    handler.broadcast_stream = Mock()
    handler.device = torch.device("cpu")
    return handler


def _step(handler, batch, recoverssm_step):
    """One step of a non-last rank, in the model runner's order: consume the
    slot from pp_size steps ago, receive, then attach this step's record."""
    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    pp_utils.PPHandler.receive(handler, batch, recv_drafts=True)
    pp_utils.PPHandler.attach_recoverssm_step(handler, recoverssm_step)
    return outputs


@pytest.mark.parametrize("pp_size", [2, 4])
def test_deferred_receive_carries_its_own_step(monkeypatch, pp_size):
    """Each step's record comes back with that step's outputs, pp_size steps
    later, also when the slot was a DeferredRecv when the record was attached.
    """
    handler = _non_last_rank(monkeypatch, pp_size)
    steps = [(f"step{i}",) for i in range(3 * pp_size)]

    returned = []
    for i, step in enumerate(steps):
        outputs = _step(handler, _decode_batch(2 + i % 3), step)
        if i == 0:
            assert isinstance(handler.queue[-1], pp_utils.DeferredRecv)
            assert handler.queue[-1].recoverssm_step is step
        if outputs is not None:
            returned.append(outputs["recoverssm_step"])

    assert returned == steps[: len(steps) - pp_size]


def test_immediately_posted_receive_carries_its_step(monkeypatch):
    """A copy-engine receive is posted at once: the record is attached to the
    PendingRecv directly."""
    handler = _non_last_rank(monkeypatch, 2, broadcast_spec=PPBroadcast)

    _step(handler, _decode_batch(3), ("a",))
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)
    _step(handler, _decode_batch(3), ("b",))
    outputs = _step(handler, _decode_batch(3), ("c",))

    assert outputs is not None
    assert outputs["recoverssm_step"] == ("a",)


def test_step_without_a_slot_drops_its_record(monkeypatch):
    """A step that samples nothing leaves its slot empty; its record is not
    moved to a neighbouring slot."""
    handler = _non_last_rank(monkeypatch, 2)

    _step(handler, _decode_batch(2), ("a",))
    _step(handler, _prefill_batch(), ("b",))
    first = _step(handler, _decode_batch(2), ("c",))
    second = _step(handler, _decode_batch(2), ("d",))
    third = _step(handler, _decode_batch(2), ("e",))

    assert first["recoverssm_step"] == ("a",)
    assert second is None
    assert third["recoverssm_step"] == ("c",)
