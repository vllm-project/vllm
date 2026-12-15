# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which rows the PP sampled-token broadcast must carry, and when non-last
ranks post its receive."""

from collections import deque
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.distributed import parallel_state
from vllm.distributed.pp_transport import NcclBroadcast, PPBroadcast
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu import pp_utils


def _batch(
    num_computed,
    prefill_len,
    num_scheduled,
    is_prefilling=None,
    max_seq_len=None,
):
    return Mock(
        num_reqs=len(num_computed),
        num_computed_tokens_np=np.array(num_computed, dtype=np.int32),
        prefill_len_np=np.array(prefill_len, dtype=np.int32),
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        is_prefilling_np=(
            np.array(is_prefilling, dtype=np.bool_)
            if is_prefilling is not None
            else None
        ),
        max_seq_len_np=(
            np.array(max_seq_len, dtype=np.int32) if max_seq_len is not None else None
        ),
    )


def test_activation_transport_rejects_non_bf16_schema() -> None:
    schema = IntermediateTensors({"hidden_states": torch.empty(8, 16)})
    with pytest.raises(ValueError, match="Expected BF16"):
        pp_utils.PPActivationTransport(
            schema,
            chunk_tokens=8,
            ring_size=2,
            device=torch.device("cpu"),
        )


def test_activation_transport_full_chunk_and_override_gate() -> None:
    transport = pp_utils.PPActivationTransport.__new__(pp_utils.PPActivationTransport)
    transport.chunk_tokens = 8
    transport.keys = ("hidden_states", "residual")

    assert transport.can_transfer(8, {})
    assert not transport.can_transfer(7, {})
    assert not transport.can_transfer(8, {"residual": False})


def test_activation_transport_falls_back_on_cross_rank_schema_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = Mock(world_size=2, cpu_group=object())
    monkeypatch.setattr(pp_utils, "get_pp_group", lambda: group)

    def all_gather_object(descriptors, descriptor, group):
        descriptors[:] = [descriptor, (("residual", (8, 16), torch.bfloat16, True),)]

    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        all_gather_object,
    )
    handler = pp_utils.PPHandler.__new__(pp_utils.PPHandler)
    handler.device = torch.device("cpu")
    handler.activation_transport = None
    schema = IntermediateTensors(
        {
            "hidden_states": torch.empty(8, 16, dtype=torch.bfloat16),
        }
    )

    assert not handler.init_activation_transport(schema, chunk_tokens=8)
    assert handler.activation_transport is None


def test_activation_transport_drain_and_reap() -> None:
    transport = pp_utils.PPActivationTransport.__new__(pp_utils.PPActivationTransport)
    ring_work = Mock()
    metadata_work = Mock()
    generic_work = Mock()
    generic_work.is_completed.return_value = True
    transport.send_work = [[ring_work], None]
    transport.generic_send_work = [[metadata_work, generic_work]]
    transport.group = Mock()

    transport._reap_generic_send_work()
    ring_work.wait.assert_not_called()
    metadata_work.wait.assert_called_once_with()
    generic_work.wait.assert_called_once_with()

    transport.drain()
    ring_work.wait.assert_called_once_with()
    transport.group.drain_pending_isends.assert_called_once_with()
    assert transport.send_work == [None, None]
    assert transport.generic_send_work == []


def test_excludes_non_final_prefill_chunks():
    """Unchanged behaviour: a chunk that does not finish its prefill is skipped."""
    # Row 0 is a middle prefill chunk and produces no sample; row 1 finishes its
    # prefill this step and therefore does.
    batch = _batch(
        num_computed=[512, 1000],
        prefill_len=[4096, 1004],
        num_scheduled=[448, 4],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [False, True]


def test_none_when_no_row_samples():
    """Unchanged behaviour: an all-prefill batch needs no broadcast at all."""
    batch = _batch(
        num_computed=[0, 512],
        prefill_len=[4096, 4096],
        num_scheduled=[448, 448],
    )

    assert pp_utils.compute_need_sampled_mask(batch) is None


def test_keeps_decoding_request_past_its_length_cap():
    """A decoding request must never be dropped from the broadcast.

    Speculative decoding advances `num_computed_tokens` several tokens per step,
    so it can overrun `prompt_len + max_tokens` while the scheduler is still
    running the request. Predicting "this one is finishing" and skipping its
    broadcast freezes the earlier pipeline stages' `last_sampled_tokens` and
    `draft_tokens` while the last rank keeps advancing its own, and the stages
    then diverge permanently.
    """
    batch = _batch(
        # 14176 computed tokens is already past this request's own
        # prompt_len + max_tokens; the scheduler is still running it.
        num_computed=[14176],
        prefill_len=[12175],
        num_scheduled=[8],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [True]


def test_decode_row_ahead_of_a_prefill_chunk():
    """Row order does not matter: only whether the row finishes its prefill."""
    batch = _batch(
        num_computed=[10, 512],
        prefill_len=[8, 4096],
        num_scheduled=[1, 448],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [True, False]


def test_excludes_final_prefill_chunk_reaching_its_length_cap():
    """A max_tokens=1 final chunk hands its token off and leaves the engine.

    Disaggregated prefill submits max_tokens=1, so the request finishes with
    the final chunk's single sample and no follow-up step on this engine
    reads the broadcast payload.
    """
    batch = _batch(
        num_computed=[1000],
        prefill_len=[1004],
        num_scheduled=[4],
        is_prefilling=[True],
        max_seq_len=[1005],
    )

    assert pp_utils.compute_need_sampled_mask(batch) is None


def test_keeps_final_prefill_chunk_with_generation_budget_left():
    """The same final chunk, but the request keeps decoding here."""
    batch = _batch(
        num_computed=[1000],
        prefill_len=[1004],
        num_scheduled=[4],
        is_prefilling=[True],
        max_seq_len=[1004 + 256],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [True]


def test_length_cap_overrun_decode_row_is_kept():
    """Decoding rows are never excluded, even past their length cap.

    Speculative decoding can transiently overrun prompt_len + max_tokens
    while the scheduler still runs the request; dropping the row would
    desynchronize the PP stages.
    """
    batch = _batch(
        num_computed=[14176],
        prefill_len=[12175],
        num_scheduled=[8],
        is_prefilling=[False],
        max_seq_len=[12176],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [True]


def test_finishing_prefill_row_does_not_drop_a_sibling_row():
    """Only finishing rows are excluded; a decoding sibling keeps its row."""
    batch = _batch(
        num_computed=[1000, 10],
        prefill_len=[1004, 8],
        num_scheduled=[4, 1],
        is_prefilling=[True, False],
        max_seq_len=[1005, 1024],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [False, True]


def _decode_batch(num_reqs):
    batch = _batch(
        num_computed=[100] * num_reqs,
        prefill_len=[50] * num_reqs,
        num_scheduled=[1] * num_reqs,
    )
    batch.idx_mapping_np = np.arange(num_reqs, dtype=np.int32)
    return batch


def _handler(posted, pp_size=2):
    """A non-last rank's PPHandler whose `_post_recv` records the posts, on a
    broadcast whose receives may be deferred."""
    handler = Mock(
        is_last_rank=False,
        broadcasts={
            "sampled": Mock(spec=PPBroadcast, **{"can_defer_recv.return_value": True})
        },
        queue=deque([None] * pp_size),
        req_idx_gen_np=np.zeros(16, dtype=np.int32),
    )
    handler._sample_len.return_value = 1

    def post(recv):
        posted.append(recv.num_reqs)
        return pp_utils.PendingRecv(
            Mock(),
            Mock(),
            Mock(),
            Mock(),
            recv.idx_mapping,
            recv.idx_mapping_np,
            recv.need_sampled_mask,
            recv.gen_at_receive_np,
        )

    handler._post_recv.side_effect = post
    handler._post_recvs.side_effect = lambda n: pp_utils.PPHandler._post_recvs(
        handler, n
    )
    return handler


def _step(handler, batch):
    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    pp_utils.PPHandler.receive(handler, batch, recv_drafts=False)
    return outputs


def test_receive_the_broadcast_cannot_defer_is_posted_immediately():
    """A receive the broadcast cannot defer is posted at once, after the
    deferred ones."""
    posted: list[int] = []
    handler = _handler(posted)

    _step(handler, _decode_batch(3))
    assert posted == []

    handler.broadcasts["sampled"].can_defer_recv.return_value = False
    _step(handler, _decode_batch(4))
    assert posted == [3, 4]
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)


def test_nccl_receive_is_deferred_only_after_one_on_the_device_group(monkeypatch):
    """The first receive on a PP broadcast device group, also on one a platform
    re-creates (e.g. after sleep), initializes its communicator."""
    group = Mock(world_size=2)
    monkeypatch.setattr(parallel_state, "get_pp_broadcast_group", lambda: group)
    broadcast = NcclBroadcast({"tokens": (torch.int64, 4)}, torch.device("meta"))

    assert not broadcast.can_defer_recv()
    broadcast.recv({"tokens": (4,)})
    assert broadcast.can_defer_recv()

    group.device_group = Mock()
    assert not broadcast.can_defer_recv()


@pytest.mark.parametrize("pp_size", [2, 4])
def test_receive_is_posted_at_end_of_step_before_consume(pp_size):
    """Step T's receive is posted at the end of step T+pp_size-1, before step
    T+pp_size receives its activations."""
    posted: list[int] = []
    handler = _handler(posted, pp_size=pp_size)

    _step(handler, _decode_batch(3))
    assert isinstance(handler.queue[-1], pp_utils.DeferredRecv)
    for num_reqs in range(4, 4 + pp_size - 2):
        _step(handler, _decode_batch(num_reqs))
        assert posted == []

    _step(handler, _decode_batch(9))
    assert posted == [3]

    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    assert posted == [3]
    assert outputs is not None
    handler.main_stream.wait_event.assert_called_once()


def test_receives_are_posted_in_step_order():
    """Receives are posted in step order, also by steps that receive no sampled
    tokens or run no forward, so the collectives match the last rank's."""
    posted: list[int] = []
    handler = _handler(posted)
    all_prefill = _batch(
        num_computed=[0, 512],
        prefill_len=[4096, 4096],
        num_scheduled=[448, 448],
    )

    for batch in (_decode_batch(5), _decode_batch(3), all_prefill, _decode_batch(4)):
        _step(handler, batch)
    pp_utils.PPHandler.get_prev_sampled_outputs(handler, has_forward=False)

    assert posted == [5, 3, 4]


def test_receive_of_freed_requests_is_still_posted():
    """A step whose requests all finished still posts its receive."""
    posted: list[int] = []
    handler = _handler(posted)

    _step(handler, _decode_batch(2))
    handler.req_idx_gen_np[:2] += 1
    pp_utils.PPHandler.get_prev_sampled_outputs(handler, has_forward=False)
    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)

    assert posted == [2]
    assert outputs is None
