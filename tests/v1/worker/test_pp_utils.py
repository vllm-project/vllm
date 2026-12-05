# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which rows the PP sampled-token broadcast must carry."""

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


def _pp_handler(monkeypatch, world_size: int, is_last_rank: bool):
    """Build a PPHandler with the device/collective plumbing mocked out."""
    group = Mock(
        world_size=world_size,
        is_last_rank=is_last_rank,
        last_rank=world_size - 1,
    )
    group.make_sibling_device_group.return_value = Mock()
    monkeypatch.setattr(pp_utils, "get_pp_group", lambda: group)
    monkeypatch.setattr(pp_utils.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(pp_utils.torch.cuda, "current_stream", lambda device: Mock())
    monkeypatch.setattr(pp_utils.torch.cuda, "Stream", lambda device: Mock())
    return pp_utils.PPHandler(
        max_num_reqs=4,
        num_speculative_steps=0,
        device=pp_utils.torch.device("cpu"),
    )


def _pending_recv() -> "pp_utils.PendingRecv":
    return pp_utils.PendingRecv(
        event=Mock(),
        sampled_tokens=torch.zeros(1, 1, dtype=torch.int64),
        num_sampled=torch.zeros(1, dtype=torch.int32),
        num_rejected=torch.zeros(1, dtype=torch.int32),
        idx_mapping=torch.zeros(1, dtype=torch.int64),
        idx_mapping_np=np.zeros(1, dtype=np.int64),
        need_sampled_mask=np.array([True]),
        gen_at_receive_np=np.zeros(1, dtype=np.int64),
    )


@pytest.mark.parametrize("world_size", [2, 4])
def test_recv_ring_surfaces_a_batch_after_ring_depth_steps(monkeypatch, world_size):
    """A received batch is consumed exactly `ring_depth` consumes after it.

    `ring_depth` is the number of batches in flight, which is the pipeline depth
    under pipelined PP - layered prefill included.
    """
    ring_depth = world_size
    handler = _pp_handler(monkeypatch, world_size, is_last_rank=False)
    # `receive` writes this step's slot; the ring is consumed from the left.
    handler.queue[-1] = _pending_recv()
    consumed = [
        handler.get_prev_sampled_outputs() is not None for _ in range(ring_depth)
    ]
    assert consumed == [False] * (ring_depth - 1) + [True]


def test_last_rank_never_consumes_a_batch(monkeypatch):
    handler = _pp_handler(monkeypatch, 2, is_last_rank=True)
    assert handler.get_prev_sampled_outputs() is None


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
