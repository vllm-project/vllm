# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for Model Runner V2 penalties tests",
        allow_module_level=True,
    )

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import post_update
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.sample.penalties import _MAX_CHUNK_REQS, PenaltiesState
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 256


def _reference_penalties(
    logits: torch.Tensor,
    prompt: list[int],
    output: list[int],
    repetition: float,
    frequency: float,
    presence: float,
) -> None:
    if repetition != 1.0:
        for tok in set(prompt + output):
            val = logits[tok]
            logits[tok] = val / repetition if val > 0 else val * repetition
    for tok, count in Counter(output).items():
        logits[tok] -= frequency * count + presence


def _make_state(
    max_num_reqs: int = 8,
    max_model_len: int = 128,
    vocab_size: int = VOCAB_SIZE,
) -> tuple[RequestState, PenaltiesState]:
    req_states = RequestState(
        max_num_reqs=max_num_reqs,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_reqs * 4,
        num_speculative_steps=4,
        vocab_size=vocab_size,
        device=DEVICE,
    )
    state = PenaltiesState(None, LogitsProcRequestState.from_request_state(req_states))
    return req_states, state


def _make_ctx(
    idx_mapping_list: list[int],
    expanded_idx_mapping_list: list[int],
    expanded_local_pos_list: list[int],
    input_ids_list: list[int],
    seq_lens_upper_bound: list[int],
) -> LogitsContext:
    num_logits = len(expanded_idx_mapping_list)
    return LogitsContext(
        expanded_idx_mapping=torch.tensor(
            expanded_idx_mapping_list, dtype=torch.int64, device=DEVICE
        ),
        idx_mapping=torch.tensor(idx_mapping_list, dtype=torch.int64, device=DEVICE),
        idx_mapping_np=np.array(idx_mapping_list, dtype=np.int32),
        expanded_local_pos=torch.tensor(
            expanded_local_pos_list, dtype=torch.int32, device=DEVICE
        ),
        input_ids=torch.tensor(input_ids_list, dtype=torch.int32, device=DEVICE),
        pos=torch.zeros(num_logits, dtype=torch.int32, device=DEVICE),
        seq_lens_upper_bound_np=np.array(seq_lens_upper_bound, dtype=np.int32),
    )


def test_v2_penalties_match_reference_with_spec_decode():
    """Committed prompt/output plus spec-decode draft tokens match reference."""
    req_states, state = _make_state()
    prompt = [5, 6, 5, 42]
    committed_out = [7, 7, 8, 6]
    # Position 0 sees committed output; positions 1 and 2 accumulate draft
    # tokens [7, 9] from input_ids[1:] in order.
    input_ids = [6, 7, 9]
    draft_prefixes = [[], [7], [7, 9]]

    req_states.add_request(
        req_id="req",
        prompt_len=len(prompt),
        all_token_ids=prompt + committed_out,
        num_computed_tokens=len(prompt) + len(committed_out),
        max_tokens=32,
    )
    req_states.apply_staged_writes()

    req_idx = req_states.req_id_to_index["req"]
    params = SamplingParams(
        repetition_penalty=1.4, frequency_penalty=0.35, presence_penalty=0.25
    )
    assert state.add_request(req_idx, params)
    state.apply_staged_writes()

    logits = torch.linspace(-3.0, 3.0, VOCAB_SIZE, device=DEVICE).repeat(3, 1)
    expected = logits.cpu().clone()
    for row, drafts in enumerate(draft_prefixes):
        _reference_penalties(
            expected[row],
            prompt,
            committed_out + drafts,
            params.repetition_penalty,
            params.frequency_penalty,
            params.presence_penalty,
        )

    # Pad seq_lens_upper_bound_np with trailing zeros like CUDA-graph padded
    # batches (num_reqs_padded > num_reqs).
    ctx = _make_ctx(
        idx_mapping_list=[req_idx],
        expanded_idx_mapping_list=[req_idx] * 3,
        expanded_local_pos_list=[0, 1, 2],
        input_ids_list=input_ids,
        seq_lens_upper_bound=[len(prompt) + len(committed_out) + 2, 0, 0, 0],
    )
    state.apply(logits, ctx)
    torch.testing.assert_close(logits.cpu(), expected, atol=1e-5, rtol=1e-5)


def test_v2_penalties_prefill_only_and_post_update_progression():
    """Prefill (0 output tokens) applies only prompt repetition penalty, and
    tokens appended by post_update take effect on the next decode step."""
    req_states, state = _make_state()
    prompt = [3, 10, 10, 20]
    req_states.add_request(
        req_id="req",
        prompt_len=len(prompt),
        all_token_ids=prompt,
        num_computed_tokens=len(prompt),
        max_tokens=32,
    )
    req_states.apply_staged_writes()

    req_idx = req_states.req_id_to_index["req"]
    params = SamplingParams(
        repetition_penalty=1.5, frequency_penalty=0.5, presence_penalty=0.3
    )
    state.add_request(req_idx, params)
    state.apply_staged_writes()

    # Step 1: prefill (max_output_len == 0 fast path).
    logits1 = torch.linspace(-2.0, 2.0, VOCAB_SIZE, device=DEVICE).unsqueeze(0)
    expected1 = logits1.cpu().clone()
    _reference_penalties(
        expected1[0],
        prompt,
        [],
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )
    ctx1 = _make_ctx([req_idx], [req_idx], [0], [prompt[-1]], [len(prompt)])
    state.apply(logits1, ctx1)
    torch.testing.assert_close(logits1.cpu(), expected1, atol=1e-5, rtol=1e-5)

    # Append 2 sampled tokens via post_update (simulating spec-decode accept).
    sampled = torch.tensor([[15, 15]], dtype=torch.int64, device=DEVICE)
    post_update(
        idx_mapping=torch.tensor([req_idx], dtype=torch.int64, device=DEVICE),
        num_computed_tokens=req_states.num_computed_tokens.gpu,
        last_sampled_tokens=req_states.last_sampled_tokens,
        sampled_tokens=sampled,
        num_sampled=torch.tensor([2], dtype=torch.int32, device=DEVICE),
        num_rejected=torch.tensor([0], dtype=torch.int32, device=DEVICE),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device=DEVICE),
        all_token_ids=req_states.all_token_ids.gpu,
        total_len=req_states.total_len.gpu,
    )

    # Step 2: decode must see both newly committed output tokens [15, 15].
    logits2 = torch.linspace(-2.0, 2.0, VOCAB_SIZE, device=DEVICE).unsqueeze(0)
    expected2 = logits2.cpu().clone()
    _reference_penalties(
        expected2[0],
        prompt,
        [15, 15],
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )
    ctx2 = _make_ctx([req_idx], [req_idx], [0], [15], [len(prompt) + 2])
    state.apply(logits2, ctx2)
    torch.testing.assert_close(logits2.cpu(), expected2, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mixed_spec", [False, True])
def test_v2_penalties_multi_chunk_batch(mixed_spec: bool):
    """Batches with more active penalty requests than _MAX_CHUNK_REQS split
    across chunks on both direct-slice and mixed/spec-decode paths."""
    num_active = _MAX_CHUNK_REQS * 2 + 5
    num_inactive = 7 if mixed_spec else 0
    total_reqs = num_active + num_inactive
    req_states, state = _make_state(max_num_reqs=total_reqs + 4)

    rng = np.random.default_rng(0)
    req_meta: list[tuple[int, list[int], list[int], SamplingParams]] = []
    idx_mapping_list: list[int] = []
    expanded_idx: list[int] = []
    expanded_pos: list[int] = []
    input_ids: list[int] = []
    seq_lens: list[int] = []

    for i in range(total_reqs):
        prompt = rng.integers(0, VOCAB_SIZE, size=6).tolist()
        output = rng.integers(0, VOCAB_SIZE, size=10 + (i % 7)).tolist()
        req_states.add_request(
            req_id=f"r{i}",
            prompt_len=len(prompt),
            all_token_ids=prompt + output,
            num_computed_tokens=len(prompt) + len(output),
            max_tokens=32,
        )
        req_idx = req_states.req_id_to_index[f"r{i}"]
        is_active = i < num_active
        if is_active:
            params = SamplingParams(
                repetition_penalty=1.0 + 0.1 * (1 + i % 4),
                frequency_penalty=0.2 * (i % 3),
                presence_penalty=0.15 * ((i + 1) % 3),
            )
        else:
            params = SamplingParams()
        state.add_request(req_idx, params)
        req_meta.append((req_idx, prompt, output, params))

        idx_mapping_list.append(req_idx)
        num_rows = 2 if (mixed_spec and i % 3 == 0) else 1
        for p in range(num_rows):
            expanded_idx.append(req_idx)
            expanded_pos.append(p)
            input_ids.append((i * 7 + p) % VOCAB_SIZE)
        seq_lens.append(len(prompt) + len(output) + num_rows - 1)

    req_states.apply_staged_writes()
    state.apply_staged_writes()

    gen = torch.Generator(device=DEVICE).manual_seed(42)
    logits = torch.randn((len(expanded_idx), VOCAB_SIZE), device=DEVICE, generator=gen)
    expected = logits.cpu().clone()

    row = 0
    for i, (_, prompt, output, params) in enumerate(req_meta):
        num_rows = 2 if (mixed_spec and i % 3 == 0) else 1
        for p in range(num_rows):
            drafts = [input_ids[row]] if p == 1 else []
            _reference_penalties(
                expected[row],
                prompt,
                output + drafts,
                params.repetition_penalty,
                params.frequency_penalty,
                params.presence_penalty,
            )
            row += 1

    ctx = _make_ctx(idx_mapping_list, expanded_idx, expanded_pos, input_ids, seq_lens)
    state.apply(logits, ctx)
    torch.testing.assert_close(logits.cpu(), expected, atol=1e-5, rtol=1e-5)


def test_v2_penalties_preempted_chunked_prefill():
    """Resuming a preempted request with chunked prefill (seq_lens_upper_bound
    < prefill_len) must still count partial output tokens [prompt_len:prefill_len]."""
    req_states, state = _make_state()
    prompt = [1, 2, 3, 4]
    partial_out = [50, 50, 60]
    req_states.add_request(
        req_id="req",
        prompt_len=len(prompt),
        all_token_ids=prompt + partial_out,
        num_computed_tokens=2,
        max_tokens=32,
    )
    req_states.apply_staged_writes()

    req_idx = req_states.req_id_to_index["req"]
    params = SamplingParams(
        repetition_penalty=1.2, frequency_penalty=0.4, presence_penalty=0.1
    )
    state.add_request(req_idx, params)
    state.apply_staged_writes()

    logits = torch.ones((1, VOCAB_SIZE), device=DEVICE)
    expected = logits.cpu().clone()
    _reference_penalties(
        expected[0],
        prompt,
        partial_out,
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )

    # First chunk only covers 3 tokens (< prefill_len == 7).
    ctx = _make_ctx([req_idx], [req_idx], [0], [3], [3])
    state.apply(logits, ctx)
    torch.testing.assert_close(logits.cpu(), expected, atol=1e-5, rtol=1e-5)


def test_v2_penalties_slot_reuse_and_no_gpu_sync():
    """Recycled request slots clear old prompt masks, and steady-state apply()
    triggers zero GPU-CPU synchronizations."""
    req_states, state = _make_state(max_num_reqs=4)
    req_states.add_request(
        req_id="old",
        prompt_len=2,
        all_token_ids=[11, 12, 13],
        num_computed_tokens=3,
        max_tokens=16,
    )
    req_states.apply_staged_writes()
    req_idx = req_states.req_id_to_index["old"]
    state.add_request(req_idx, SamplingParams(repetition_penalty=2.0))
    state.apply_staged_writes()

    # Reuse slot for a new request with a disjoint prompt/output.
    req_states.remove_request("old")
    req_states.add_request(
        req_id="new",
        prompt_len=2,
        all_token_ids=[21, 22, 23],
        num_computed_tokens=3,
        max_tokens=16,
    )
    req_states.apply_staged_writes()
    assert req_states.req_id_to_index["new"] == req_idx
    params = SamplingParams(
        repetition_penalty=1.5, frequency_penalty=0.25, presence_penalty=0.1
    )
    state.add_request(req_idx, params)
    state.apply_staged_writes()

    # Warm up Triton kernels before enabling strict sync checks.
    ctx = _make_ctx([req_idx], [req_idx], [0], [23], [3])
    logits = torch.ones((1, VOCAB_SIZE), device=DEVICE)
    state.apply(logits, ctx)
    torch.accelerator.synchronize()

    expected = torch.ones((1, VOCAB_SIZE))
    _reference_penalties(
        expected[0],
        [21, 22],
        [23],
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )
    torch.testing.assert_close(logits.cpu(), expected, atol=1e-5, rtol=1e-5)
    # Old prompt tokens 11, 12 must not be penalized after slot reuse.
    assert logits.cpu()[0, 11].item() == pytest.approx(1.0)
    assert logits.cpu()[0, 12].item() == pytest.approx(1.0)

    if current_platform.is_cuda():
        logits_check = torch.ones((1, VOCAB_SIZE), device=DEVICE)
        torch.cuda.set_sync_debug_mode("error")
        try:
            state.apply(logits_check, ctx)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.accelerator.synchronize()
        torch.testing.assert_close(logits_check.cpu(), expected, atol=1e-5, rtol=1e-5)
