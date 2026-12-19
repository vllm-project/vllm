# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-row state of the stateful example processor under speculative decoding.

Request state is populated and advanced through the model runner's own paths
(`RequestState.add_request`, `apply_staged_writes`, `post_update`); the logits
rows are laid out as the rejection sampler passes them to `apply()`.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA or XPU required for Model Runner V2 request state",
        allow_module_level=True,
    )

from examples.features.logits_processor.ban_after_trigger import (
    BanAfterTriggerLogitsProcessor,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import post_update
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 32
NUM_SPEC = 2
TRIGGER = 7
BANNED = [3, 4]
ENABLED = {"trigger_token": TRIGGER, "banned_token_ids": BANNED}


def _setup() -> tuple[RequestState, BanAfterTriggerLogitsProcessor]:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=NUM_SPEC,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    vllm_config = SimpleNamespace(
        num_speculative_tokens=NUM_SPEC,
        parallel_config=SimpleNamespace(enable_batch_sharded_sampling=False),
    )
    proc = BanAfterTriggerLogitsProcessor(
        vllm_config, LogitsProcRequestState.from_request_state(req_states)
    )
    return req_states, proc


def _admit(req_states, proc, req_id, prompt, output=(), extra_args=None) -> int:
    """Admit a request; a non-empty `output` makes it a resumed request."""
    req_states.add_request(
        req_id=req_id,
        prompt_len=len(prompt),
        all_token_ids=[*prompt, *output],
        num_computed_tokens=0,
        max_tokens=16,
    )
    slot = req_states.req_id_to_index[req_id]
    proc.add_request(slot, SamplingParams(extra_args=extra_args))
    req_states.apply_staged_writes()
    proc.apply_staged_writes()
    return slot


def _commit(req_states, slot, tokens) -> None:
    """Commit `tokens` (accepted drafts plus the bonus token) in one step."""
    sampled = tokens + [0] * (NUM_SPEC + 1 - len(tokens))
    post_update(
        torch.tensor([slot], dtype=torch.int32, device=DEVICE),
        req_states.num_computed_tokens.gpu,
        req_states.last_sampled_tokens,
        None,
        torch.tensor([sampled], dtype=torch.int64, device=DEVICE),
        torch.tensor([len(tokens)], dtype=torch.int32, device=DEVICE),
        torch.zeros(1, dtype=torch.int32, device=DEVICE),
        None,
        req_states.all_token_ids.gpu,
        req_states.total_len.gpu,
    )


def _banned_rows(proc, rows) -> list[bool]:
    """Apply to `rows` of `(slot, local_pos, input_id)`; report banned rows."""
    slots = list(dict.fromkeys(slot for slot, _, _ in rows))

    def col(i):
        return torch.tensor([r[i] for r in rows], dtype=torch.int32, device=DEVICE)

    ctx = LogitsContext(
        expanded_idx_mapping=col(0),
        idx_mapping=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        idx_mapping_np=np.array(slots, dtype=np.intp),
        expanded_local_pos=col(1),
        input_ids=col(2),
        pos=torch.zeros(len(rows), dtype=torch.int32, device=DEVICE),
        seq_lens_upper_bound_np=np.ones(len(slots), dtype=np.int64),
    )
    out = proc.apply(torch.zeros(len(rows), VOCAB_SIZE, device=DEVICE), ctx)
    banned = torch.isinf(out[:, BANNED]).all(dim=1)
    assert torch.isinf(out).sum().item() == len(BANNED) * banned.sum().item()
    return banned.tolist()


def test_drafted_trigger_bans_its_own_row_and_later_rows_only():
    """A drafted trigger bans the rows conditioned on it; once it is rejected,
    the next step is unbanned. A declined request's -1 placeholder drafts stay
    untouched."""
    req_states, proc = _setup()
    on = _admit(req_states, proc, "on", [1, 2], extra_args=ENABLED)
    off = _admit(req_states, proc, "off", [1, 2])
    _commit(req_states, on, [5])
    _commit(req_states, off, [5])

    rows = [(on, 0, 5), (on, 1, 6), (on, 2, TRIGGER)]
    rows += [(off, 0, 5), (off, 1, -1), (off, 2, -1)]
    assert _banned_rows(proc, rows) == [False, False, True, False, False, False]

    # The drafted trigger is rejected: draft 6 and a bonus token are committed.
    _commit(req_states, on, [6, 9])
    assert _banned_rows(proc, [(on, 0, 9), (on, 1, 1)]) == [False, False]


def test_committed_trigger_counts_only_outside_the_prompt():
    """A trigger in the prompt is ignored; one committed as the first of the
    `NUM_SPEC + 1` tokens accepted in one step, the oldest position the scan
    window must reach, bans every later row."""
    req_states, proc = _setup()
    slot = _admit(req_states, proc, "req", [TRIGGER, 1], extra_args=ENABLED)
    assert _banned_rows(proc, [(slot, 0, 1)]) == [False]

    _commit(req_states, slot, [TRIGGER, 2, 2])
    assert _banned_rows(proc, [(slot, 0, 2), (slot, 1, 1)]) == [True, True]


def test_resumed_request_and_recycled_slot():
    """A request resumed after preemption keeps a trigger generated before it;
    the next occupant of its slot starts clean."""
    req_states, proc = _setup()
    resumed = [4, TRIGGER, 5]
    slot = _admit(req_states, proc, "a", [1, 2], output=resumed, extra_args=ENABLED)
    assert _banned_rows(proc, [(slot, 0, 5)]) == [True]

    req_states.remove_request("a")
    assert _admit(req_states, proc, "b", [TRIGGER], extra_args=ENABLED) == slot
    assert _banned_rows(proc, [(slot, 0, TRIGGER)]) == [False]
