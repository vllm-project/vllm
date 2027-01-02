# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduling of NemotronForDecision block-causal reads: prefill chunks end on
block ends, and prefix-cache hits keep whole blocks."""

from types import SimpleNamespace

import pytest

from vllm.model_executor.models.nemotron_block_causal import BlockCausalSpec
from vllm.model_executor.models.nemotron_packed_layout import (
    BLOCK_CAUSAL,
    STATE_END_TOKEN_ID,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched import block_causal_scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.block_causal_scheduler import (
    BlockCausalAsyncScheduler,
    BlockCausalScheduler,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .utils import EOS_TOKEN_ID, create_scheduler

pytestmark = pytest.mark.cpu_test

STATE_END = 9
READ = 100
#: Blocks of exactly 10 tokens (the delimiter 7 never occurs) through the
#: state-end token.
SPEC = {
    "min_block_len": 10,
    "max_block_len": 10,
    "max_blocks": 64,
    "delimiter_token_ids": [7],
}
#: Closed blocks [0, 10) [10, 20) [20, 30) of the state, which ends at 30, and
#: the final block [30, 41): the question and the read token.
PROMPT = [*range(1000, 1029), STATE_END, *range(10, 20), READ]


@pytest.fixture(autouse=True)
def block_causal_model(monkeypatch):
    """The test model's config reads `SPEC`, as the NemotronForDecision hook
    leaves it."""
    spec = BlockCausalSpec.from_config(
        SimpleNamespace(**{BLOCK_CAUSAL: SPEC, STATE_END_TOKEN_ID: STATE_END})
    )
    monkeypatch.setattr(
        block_causal_scheduler.BlockCausalSpec,
        "from_config",
        classmethod(lambda cls, hf_config: spec),
    )


def make_scheduler(
    async_scheduling: bool = False,
    budget: int = 16,
    pipeline_parallel_size: int = 1,
    long_prefill_token_threshold: int = 0,
    long_prefill_token_threshold_adaptive: bool = False,
) -> Scheduler:
    return create_scheduler(
        max_num_batched_tokens=budget,
        max_model_len=64,
        enable_prefix_caching=True,
        block_size=4,
        skip_tokenizer_init=True,
        async_scheduling=async_scheduling,
        pipeline_parallel_size=pipeline_parallel_size,
        long_prefill_token_threshold=long_prefill_token_threshold,
        long_prefill_token_threshold_adaptive=long_prefill_token_threshold_adaptive,
        scheduler_cls=BlockCausalScheduler,
    )


def make_request(req_id: str, prompt: list[int]) -> Request:
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    init_none_hash(sha256)
    return Request(
        request_id=req_id,
        prompt_token_ids=prompt,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )


def run(scheduler: Scheduler, request: Request) -> list[tuple[int, int]]:
    """Prefill `request` alone: the computed and scheduled tokens of each step."""
    scheduler.add_request(request)
    steps = []
    while not request.is_finished():
        output = scheduler.schedule()
        scheduled = output.num_scheduled_tokens[request.request_id]
        # The scheduler has counted the step's tokens, and any cache hit.
        computed = request.num_computed_tokens - scheduled
        steps.append((computed, scheduled))
        # A prefill chunk samples a token only at the end of the prompt.
        done = computed + scheduled == request.num_prompt_tokens
        scheduler.update_from_output(
            output, ModelRunnerOutput([request.request_id], [[0] if done else []])
        )
    return steps


def test_scheduler_builds_its_async_twin():
    assert type(make_scheduler()) is BlockCausalScheduler
    scheduler = make_scheduler(async_scheduling=True)
    assert isinstance(scheduler, BlockCausalAsyncScheduler)
    assert isinstance(scheduler, AsyncScheduler)


def test_prefill_chunks_end_on_block_ends():
    """A 16-token step computes one 10-token block at a time; the final block
    runs whole."""
    assert run(make_scheduler(), make_request("a", PROMPT)) == [
        (0, 10),
        (10, 10),
        (20, 10),
        (30, 11),
    ]


def test_prefix_cache_hits_keep_whole_blocks():
    """A page is shared only with the whole block that holds it: a prompt that
    differs at 15 shares the pages [0, 8), and prefills from there to the end
    of block [10, 20). Token-only keys would also share [8, 12)."""
    scheduler = make_scheduler()
    run(scheduler, make_request("a", PROMPT))
    other = [*PROMPT[:15], 5, *PROMPT[16:]]
    assert run(scheduler, make_request("b", other))[0] == (8, 12)
    # The same prompt shares every closed block, and recomputes the pages of
    # the final block that are not full.
    assert run(scheduler, make_request("c", list(PROMPT)))[0] == (40, 1)


def test_questions_of_a_state_share_its_blocks():
    """Another question of the same state shares the pages of the state's
    blocks, [0, 28): the page [28, 32) also holds question tokens."""
    scheduler = make_scheduler()
    run(scheduler, make_request("a", PROMPT))
    other = [*PROMPT[:30], *range(50, 60), READ]
    assert run(scheduler, make_request("b", other)) == [(28, 13)]


def test_one_block_reads_the_whole_state_bidirectionally(monkeypatch):
    """`max_blocks=1`: the whole state, [0, 30), is one closed block that is
    computed in one step, and another question of the state shares its pages
    [0, 28)."""
    spec = BlockCausalSpec.from_config(
        SimpleNamespace(
            **{BLOCK_CAUSAL: {**SPEC, "max_blocks": 1}, STATE_END_TOKEN_ID: STATE_END}
        )
    )
    monkeypatch.setattr(
        block_causal_scheduler.BlockCausalSpec,
        "from_config",
        classmethod(lambda cls, hf_config: spec),
    )
    scheduler = make_scheduler(budget=32)
    assert run(scheduler, make_request("a", PROMPT)) == [(0, 30), (30, 11)]
    other = [*PROMPT[:30], *range(50, 60), READ]
    assert run(scheduler, make_request("b", other)) == [(28, 13)]


def test_a_block_larger_than_a_step_is_refused():
    scheduler = make_scheduler()
    # Without the state-end token the whole prompt is the final block: 41
    # tokens.
    request = make_request("big", [t for t in PROMPT if t != STATE_END] + [READ])
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert not output.num_scheduled_tokens
    outputs = scheduler.update_from_output(output, ModelRunnerOutput([], []))
    (result,) = outputs[0].outputs
    assert result.request_id == "big"
    assert result.error is not None
    assert "has 41 tokens, more than one step computes (16)" in result.error.message
    assert request.is_finished()


def test_pp_microbatch_cap_fits_active_block_and_restores_min():
    """With PP>1, the microbatch cap rises to fit the largest active block so
    an indivisible prompt is not deferred, and restores the configured minimum
    once that request finishes."""
    scheduler = make_scheduler(budget=48, pipeline_parallel_size=2)
    assert scheduler.pp_microbatch_cap is not None
    scheduler.scheduler_config.pp_microbatch_min_tokens = 16
    scheduler.pp_microbatch_cap.min_tokens = 16

    indivisible = [*range(2000, 2039), READ]
    assert len(indivisible) == 40
    assert run(scheduler, make_request("big", indivisible)) == [(0, 40)]
    assert scheduler.pp_microbatch_cap.min_tokens == 16

    assert run(scheduler, make_request("split", PROMPT)) == [
        (0, 20),
        (20, 10),
        (30, 11),
    ]


@pytest.mark.parametrize("adaptive,first_chunk", [(False, 10), (True, 20)])
def test_long_prefill_threshold_allows_next_whole_block(
    adaptive: bool, first_chunk: int
):
    """Admission checks the step budget, not long_prefill_token_threshold; the
    threshold still caps splittable requests (fixed or adaptive) while allowing
    at least the next whole block within the remaining budget."""
    scheduler = make_scheduler(
        budget=45,
        long_prefill_token_threshold=15,
        long_prefill_token_threshold_adaptive=adaptive,
    )
    splittable = make_request("split", PROMPT)
    indivisible = make_request("whole", [*range(2000, 2024), READ])
    assert len(indivisible.prompt_token_ids) == 25
    scheduler.add_request(splittable)
    scheduler.add_request(indivisible)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens["split"] == first_chunk
    assert output.num_scheduled_tokens["whole"] == 25

    scheduler.update_from_output(
        output,
        ModelRunnerOutput(["split", "whole"], [[], [0]]),
    )
    assert indivisible.is_finished()
    assert not splittable.is_finished()

    while not splittable.is_finished():
        step_out = scheduler.schedule()
        assert step_out.num_scheduled_tokens["split"] > 0
        done = splittable.num_computed_tokens == splittable.num_prompt_tokens
        scheduler.update_from_output(
            step_out, ModelRunnerOutput(["split"], [[0] if done else []])
        )
    assert splittable.is_finished()
