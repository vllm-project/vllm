# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for Model Runner V2 logit bias tests",
        allow_module_level=True,
    )

from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 128
STOP_TOKEN = 3
OTHER_TOKEN = 4
PROMPT_LEN = 2
MIN_TOKENS = 10
# min_len is PROMPT_LEN + MIN_TOKENS, so this position is below the minimum
# and the kernel masks stop tokens.
POS = 5


def _params(structured: bool) -> SamplingParams:
    return SamplingParams(
        min_tokens=MIN_TOKENS,
        stop_token_ids=[STOP_TOKEN],
        structured_outputs=(
            StructuredOutputsParams(json={"type": "boolean"}) if structured else None
        ),
    )


def _params_with_allowed(allowed_token_ids: list[int] | None) -> SamplingParams:
    """min_tokens + allowed_token_ids, no structured output."""
    return SamplingParams(
        min_tokens=MIN_TOKENS,
        stop_token_ids=[STOP_TOKEN],
        allowed_token_ids=allowed_token_ids,
    )


def _only_stop_token_left(num_rows: int) -> torch.Tensor:
    """Logits as a terminal grammar leaves them: every token masked but one."""
    logits = torch.full((num_rows, VOCAB_SIZE), -float("inf"), device=DEVICE)
    logits[:, STOP_TOKEN] = 1.0
    return logits


def _apply_params(logits: torch.Tensor, params: list[SamplingParams]) -> torch.Tensor:
    """Run the fused bias kernel with one logits row per request."""
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    # add_request() reads prompt_len per slot; every slot here uses the same one.
    req_states.prompt_len.np[:] = PROMPT_LEN

    state = LogitBiasState(None, LogitsProcRequestState.from_request_state(req_states))
    for req_idx, sp in enumerate(params):
        state.add_request(req_idx, sp)
    state.apply_staged_writes()

    num_reqs = len(params)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    state.apply(
        logits,
        LogitsContext(
            expanded_idx_mapping=idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=np.arange(num_reqs, dtype=np.intp),
            expanded_local_pos=torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE),
            input_ids=torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE),
            pos=torch.full((num_reqs,), POS, dtype=torch.int32, device=DEVICE),
            seq_lens_upper_bound_np=np.full(num_reqs, POS + 1, dtype=np.int64),
        ),
    )
    return logits.cpu()


def _apply(logits: torch.Tensor, structured: list[bool]) -> torch.Tensor:
    return _apply_params(logits, [_params(is_structured) for is_structured in structured])


def test_v2_min_tokens_restores_stop_token_when_row_would_be_empty():
    """Structured output plus min_tokens must not leave an all -inf row."""
    out = _apply(_only_stop_token_left(1), structured=[True])
    assert out[0, STOP_TOKEN] == 1.0


def test_v2_min_tokens_keeps_empty_row_without_structured_output():
    """Plain min_tokens requests keep the pre-existing masking behavior."""
    out = _apply(_only_stop_token_left(1), structured=[False])
    assert torch.isneginf(out).all()


def test_v2_min_tokens_keeps_masking_when_other_candidates_remain():
    """The fallback must not weaken min_tokens while a non-stop token is legal."""
    logits = _only_stop_token_left(1)
    logits[0, OTHER_TOKEN] = 2.0

    out = _apply(logits, structured=[True])

    assert torch.isneginf(out[0, STOP_TOKEN])
    assert out[0, OTHER_TOKEN] == 2.0


def test_v2_min_tokens_mixed_batch_gates_restore_per_request():
    """CHECK_ALL_MASKED_ROWS is a batch-wide constexpr, so a mixed batch must
    still consult the per-request flag."""
    out = _apply(_only_stop_token_left(2), structured=[True, False])

    assert out[0, STOP_TOKEN] == 1.0
    assert torch.isneginf(out[1]).all()


def test_v2_min_tokens_restores_allowed_stop_token():
    """#73238: when the only allowed token is also a stop token that
    min_tokens suppresses, the row would be all -inf and argmax would emit
    token 0. The allowed stop token must be restored instead."""
    out = _apply_params(
        _only_stop_token_left(1), [_params_with_allowed([STOP_TOKEN])]
    )
    assert out[0, STOP_TOKEN] == 1.0


def test_v2_min_tokens_keeps_masking_when_allowlist_has_no_stop_token():
    """The restore trigger is precise: if the allowlist does not overlap a
    stop token, min_tokens keeps suppressing and the row stays all -inf
    rather than weakening the min_tokens constraint."""
    out = _apply_params(
        _only_stop_token_left(1), [_params_with_allowed([OTHER_TOKEN])]
    )
    assert torch.isneginf(out).all()


def test_v2_min_tokens_allowed_restore_gated_per_request_in_mixed_batch():
    """A mixed batch: one request's allowlist overlaps a stop token (restore),
    the other's does not (keep masking). The batch-wide constexpr must still
    consult the per-request flag."""
    out = _apply_params(
        _only_stop_token_left(2),
        [
            _params_with_allowed([STOP_TOKEN]),
            _params_with_allowed([OTHER_TOKEN]),
        ],
    )

    assert out[0, STOP_TOKEN] == 1.0
    assert torch.isneginf(out[1]).all()
