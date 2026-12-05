# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which rows the PP sampled-token broadcast must carry, and when non-last
ranks post its receive."""

from collections import deque
from unittest.mock import Mock

import numpy as np
import pytest
import torch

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
    """A non-last rank's PPHandler whose `_post_recv` records the posts."""
    handler = Mock(
        is_last_rank=False,
        _broadcast_ready=True,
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
    return handler


def _step(handler, batch):
    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    pp_utils.PPHandler.receive(handler, batch, recv_drafts=False)
    return outputs


def test_first_receive_initializes_broadcast_immediately():
    """Only the first receive is posted before its outputs are consumed."""
    posted: list[int] = []
    handler = _handler(posted)
    handler._broadcast_ready = False

    _step(handler, _decode_batch(3))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)

    _step(handler, _decode_batch(4))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.DeferredRecv)


def test_receive_is_posted_when_consumed():
    """Step T's receive is posted by step T+pp_size, not by step T."""
    posted: list[int] = []
    handler = _handler(posted)

    _step(handler, _decode_batch(3))
    assert isinstance(handler.queue[-1], pp_utils.DeferredRecv)
    assert posted == []

    _step(handler, _decode_batch(4))
    assert posted == []

    outputs = _step(handler, _decode_batch(5))
    assert posted == [3]
    assert outputs is not None
    handler.main_stream.wait_event.assert_called_once()


def test_receives_are_posted_in_step_order():
    """Every recorded receive is posted, in step order, so the collectives
    match the last rank's broadcasts; a step without one posts nothing."""
    posted: list[int] = []
    handler = _handler(posted)
    all_prefill = _batch(
        num_computed=[0, 512],
        prefill_len=[4096, 4096],
        num_scheduled=[448, 448],
    )

    for batch in (_decode_batch(5), _decode_batch(3), all_prefill, _decode_batch(4)):
        _step(handler, batch)
    pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    pp_utils.PPHandler.get_prev_sampled_outputs(handler)

    assert posted == [5, 3, 4]


def test_receive_of_freed_requests_is_still_posted():
    """A step whose requests all finished still posts its receive."""
    posted: list[int] = []
    handler = _handler(posted)

    _step(handler, _decode_batch(2))
    handler.req_idx_gen_np[:2] += 1
    pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)

    assert posted == [2]
    assert outputs is None


@pytest.mark.parametrize(
    ("num_tokens", "sender_padded", "receiver_padded", "lines_up"),
    [
        (5, 8, 8, True),
        # TP rank 0 holds every token on both stages.
        (2, 8, 16, True),
        (5, 8, 16, False),
        (9, 12, 16, False),
        (3, 16, 8, False),
    ],
)
def test_sequence_shard_check_compares_both_stages_tp_split(
    monkeypatch, num_tokens, sender_padded, receiver_padded, lines_up
):
    """A sequence-sharded stage reads the previous stage's TP rows as its own,
    which is right only if both stages split the batch over TP alike."""
    tp_size = 4
    monkeypatch.setattr(
        pp_utils, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    handler = object.__new__(pp_utils.PPHandler)
    handler.sequence_sharded = True
    # What the previous stage sends: its rows, cut to the real tokens.
    sent_rows = min(-(-sender_padded // tp_size), num_tokens)
    received = IntermediateTensors({"hidden_states": torch.empty(sent_rows, 2)})

    if lines_up:
        handler.check_sequence_shard(received, num_tokens, receiver_padded)
    else:
        with pytest.raises(RuntimeError, match="pad every batch alike"):
            handler.check_sequence_shard(received, num_tokens, receiver_padded)
