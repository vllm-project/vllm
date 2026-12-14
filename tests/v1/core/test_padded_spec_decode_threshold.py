# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: The vLLM Authors
"""A padded spec-decode step keeps its padded width.

``long_prefill_token_threshold`` caps the size of a prefill chunk so that one
long prefill does not starve the other requests of the token budget. A padded
spec-decode step is not a prefill chunk: it schedules ``1 + num_spec_tokens``
rows for a request that has a single token to compute, because the drafter
needs a uniform width for the captured graph. Capping it shortened the padded
step and failed the ``assert num_new_tokens == 1 + num_spec_tokens`` further
down in ``Scheduler.schedule``.
"""

from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from tests.v1.core.utils import create_scheduler


def _request(request_id: str, prompt_token_ids: list[int]) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=SamplingParams(max_tokens=8, ignore_eos=True),
        pooling_params=None,
    )


def test_long_prefill_threshold_does_not_clip_a_padded_spec_decode_step():
    num_spec_tokens = 3
    scheduler = create_scheduler(
        model="facebook/opt-125m",
        num_speculative_tokens=num_spec_tokens,
        max_num_batched_tokens=32,
        long_prefill_token_threshold=2,
    )

    # A running request keeps the step non-empty, so the waiting request below
    # takes the padded spec-decode path.
    running = _request("running", [1, 2])
    scheduler.add_request(running)
    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[running.request_id],
            sampled_token_ids=[[1000]],
        ),
    )

    # One token to compute: the step is padded to 1 + num_spec_tokens.
    waiting = _request("waiting", [7])
    scheduler.add_request(waiting)
    scheduler_output = scheduler.schedule()

    assert (
        scheduler_output.num_scheduled_tokens[waiting.request_id]
        == 1 + num_spec_tokens
    )
    assert scheduler_output.scheduled_spec_decode_tokens[waiting.request_id] == [
        -1
    ] * num_spec_tokens
