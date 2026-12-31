# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip("Requires CUDA, ROCm or XPU", allow_module_level=True)

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import post_update
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB = 257


def _context(slots, length):
    indices = torch.tensor(slots, dtype=torch.int64, device=DEVICE)
    return LogitsContext(
        idx_mapping=indices,
        idx_mapping_np=np.array(slots),
        expanded_idx_mapping=indices,
        expanded_local_pos=torch.zeros_like(indices, dtype=torch.int32),
        input_ids=torch.full_like(indices, 43, dtype=torch.int32),
        pos=torch.full_like(indices, length - 1),
        seq_lens_upper_bound_np=np.full(len(slots), length, dtype=np.int32),
    )


@pytest.mark.parametrize(
    ("capacity", "count", "dtype"),
    [
        (65535, 65529, torch.uint16),
        (65536, 32768, torch.int64),
        (131072, 65536, torch.int64),
        (2**21 - 1, 131072, torch.int64),
        (2**21, 65536, torch.int32),
    ],
)
def test_incremental_counts_after_resume(capacity, count, dtype):
    """Adjacent bins, the last odd-vocab bin and accepted tokens count separately."""
    requests = RequestState(2, capacity, 4, 2, VOCAB, DEVICE)
    state = PenaltiesState(None, LogitsProcRequestState.from_request_state(requests))
    assert state.output_bin_counts.dtype == dtype
    tokens = [1, 256, 42, 44] + [43] * count
    requests.add_request("r", 1, tokens, 1, max_tokens=capacity - 1)
    requests.apply_staged_writes()
    slot = requests.req_id_to_index["r"]
    state.add_request(slot, SamplingParams(frequency_penalty=1))
    state.apply_staged_writes()
    ctx = _context([slot], len(tokens) + 2)
    post_update(
        ctx.idx_mapping,
        requests.num_computed_tokens.gpu,
        requests.last_sampled_tokens,
        state.output_bin_counts,
        torch.tensor([[43, 44, 42]], device=DEVICE),
        torch.tensor([2], dtype=torch.int32, device=DEVICE),
        torch.tensor([1], dtype=torch.int32, device=DEVICE),
        torch.tensor([0, 3], dtype=torch.int32, device=DEVICE),
        requests.all_token_ids.gpu,
        requests.total_len.gpu,
    )
    history = requests.all_token_ids.gpu[slot]
    assert history[len(tokens) : len(tokens) + 2].tolist() == [43, 44]
    logits = torch.zeros(1, VOCAB, device=DEVICE)
    state.apply(logits, ctx)
    expected = torch.zeros(1, VOCAB)
    expected[0, 256] = expected[0, 42] = -1
    expected[0, 43] = -(count + 1)
    expected[0, 44] = -2
    assert torch.equal(logits.cpu(), expected)


def test_disabling_penalties_on_reused_slot():
    requests = RequestState(2, 16, 2, 0, VOCAB, DEVICE)
    state = PenaltiesState(None, LogitsProcRequestState.from_request_state(requests))
    for name in ("a", "b"):
        requests.add_request(name, 1, [1, 43], 2, max_tokens=8)
        state.add_request(
            requests.req_id_to_index[name], SamplingParams(repetition_penalty=2)
        )
    requests.apply_staged_writes()
    state.apply_staged_writes()
    requests.remove_request("a")
    requests.add_request("c", 1, [1, 43], 2, max_tokens=8)
    slot = requests.req_id_to_index["c"]
    state.add_request(slot, SamplingParams())
    requests.apply_staged_writes()
    state.apply_staged_writes()
    logits = torch.ones(2, VOCAB, device=DEVICE)
    state.apply(logits, _context([slot, requests.req_id_to_index["b"]], 2))
    expected = torch.ones(2, VOCAB)
    expected[1, [1, 43]] = 0.5
    assert torch.equal(logits.cpu(), expected)
