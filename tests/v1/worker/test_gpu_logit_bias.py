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
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState, apply_logit_bias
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


def _only_stop_token_left(num_rows: int) -> torch.Tensor:
    """Logits as a terminal grammar leaves them: every token masked but one."""
    logits = torch.full((num_rows, VOCAB_SIZE), -float("inf"), device=DEVICE)
    logits[:, STOP_TOKEN] = 1.0
    return logits


def _make_state() -> LogitBiasState:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    # add_request() reads prompt_len per slot; every slot uses the same one.
    req_states.prompt_len.np[:] = PROMPT_LEN
    return LogitBiasState(None, LogitsProcRequestState.from_request_state(req_states))


def _apply(logits: torch.Tensor, structured: list[bool]) -> torch.Tensor:
    """Run the fused bias kernel with one logits row per request."""
    state = _make_state()
    for req_idx, is_structured in enumerate(structured):
        state.add_request(req_idx, _params(is_structured))
    state.apply_staged_writes()

    num_reqs = len(structured)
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


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(logit_bias={VOCAB_SIZE: 1.0}),
        SamplingParams(logit_bias={-1: 1.0}),
        SamplingParams(allowed_token_ids=[0, VOCAB_SIZE]),
        SamplingParams(allowed_token_ids=[-1]),
        SamplingParams(min_tokens=MIN_TOKENS, stop_token_ids=[VOCAB_SIZE]),
        SamplingParams(min_tokens=MIN_TOKENS, stop_token_ids=[-1]),
    ],
    ids=[
        "logit_bias_high",
        "logit_bias_negative",
        "allowed_high",
        "allowed_negative",
        "stop_high",
        "stop_negative",
    ],
)
def test_v2_rejects_out_of_range_token_ids(params: SamplingParams):
    state = _make_state()
    with pytest.raises(ValueError, match="outside"):
        state.add_request(0, params)


def test_v2_accepts_in_range_token_ids():
    state = _make_state()
    state.add_request(
        0,
        SamplingParams(
            min_tokens=MIN_TOKENS,
            stop_token_ids=[0, VOCAB_SIZE - 1],
            allowed_token_ids=[0, VOCAB_SIZE - 1],
            logit_bias={0: 1.0, VOCAB_SIZE - 1: -1.0},
        ),
    )


@pytest.mark.parametrize("field", ["allowed_token_ids", "logit_bias", "stop_token_ids"])
def test_v2_out_of_range_ids_do_not_touch_next_row(field: str):
    num_rows, width = 2, 4
    oob_id = VOCAB_SIZE + 4  # row 0 + oob_id == row 1, column 4
    logits = torch.zeros((num_rows, VOCAB_SIZE), device=DEVICE)
    logits[0, 1] = 1.0
    logits[1, 4] = 2.0
    row1_before = logits[1].clone()

    def zeros(shape, dtype=torch.int32):
        return torch.zeros(shape, dtype=dtype, device=DEVICE)

    num_allowed = zeros(num_rows)
    allowed_ids = zeros((num_rows, width))
    num_bias = zeros(num_rows)
    bias_ids = zeros((num_rows, width))
    bias_vals = zeros((num_rows, width), torch.float32)
    min_lens = zeros(num_rows)
    num_stop = zeros(num_rows)
    restore = zeros(num_rows)
    stop_ids = zeros((num_rows, width))

    ids = torch.tensor([1, oob_id], dtype=torch.int32, device=DEVICE)
    if field == "allowed_token_ids":
        num_allowed[0] = 2
        allowed_ids[0, :2] = ids
    elif field == "logit_bias":
        num_bias[0] = 2
        bias_ids[0, :2] = ids
        bias_vals[0, :2] = torch.tensor([3.0, 5.0], device=DEVICE)
    else:
        num_stop[0] = 2
        stop_ids[0, :2] = ids
        min_lens[0] = 5

    apply_logit_bias(
        logits,
        torch.tensor([0, 1], dtype=torch.int64, device=DEVICE),
        torch.zeros(num_rows, dtype=torch.int64, device=DEVICE),
        num_allowed,
        allowed_ids,
        num_bias,
        bias_ids,
        bias_vals,
        min_lens,
        num_stop,
        restore,
        stop_ids,
    )

    torch.testing.assert_close(logits[1], row1_before)
    if field == "allowed_token_ids":
        assert logits[0, 1] == 1.0
        assert torch.isneginf(logits[0, 0])
    elif field == "logit_bias":
        assert logits[0, 1] == 4.0
        assert logits[0, 0] == 0.0
    else:
        assert torch.isneginf(logits[0, 1])
        assert logits[0, 0] == 0.0
