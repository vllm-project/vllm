# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A request that is scheduled and then preempted in the same step must not
leave blocks in the prefix cache whose KV was never computed."""

import pytest

from tests.v1.core.utils import create_scheduler
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

BLOCK_SIZE = 32
EOS_TOKEN_ID = 50256


def _request(request_id, prompt_len, max_tokens, priority, arrival_time, seed):
    sampling_params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    prompt = [1000 + (seed * 7919 + i * 104729) % 39000 for i in range(prompt_len)]
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt,
        sampling_params=sampling_params,
        pooling_params=None,
        priority=priority,
        arrival_time=arrival_time,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def _model_output(scheduler_output):
    req_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[100] for _ in req_ids],
    )


@pytest.mark.parametrize(
    ("low_prompt_len", "high_prompt_len", "budget", "threshold"),
    [(320, 160, 128, 64), (384, 160, 128, 64), (320, 128, 192, 96)],
)
def test_same_step_preemption_does_not_cache_uncomputed_blocks(
    low_prompt_len, high_prompt_len, budget, threshold
):
    """A low-priority request in chunked prefill allocates (and caches) its
    next chunk, then is preempted in the same step by a higher-priority
    request that runs out of blocks. Every block the prefix cache returns
    afterwards must belong to tokens that were actually computed."""
    init_none_hash(sha256)
    scheduler = create_scheduler(
        max_num_seqs=4,
        max_num_batched_tokens=budget,
        enable_prefix_caching=True,
        long_prefill_token_threshold=threshold,
        num_blocks=16,
        block_size=BLOCK_SIZE,
        max_model_len=448,
        scheduling_policy="priority",
        skip_tokenizer_init=True,
    )
    kv_cache_manager = scheduler.kv_cache_manager

    # Hashes of blocks observed holding computed tokens, by block id.
    computed: dict[int, object] = {}
    stale_hits: list[int] = []

    original_get_computed_blocks = kv_cache_manager.get_computed_blocks

    def get_computed_blocks(request, *args, **kwargs):
        result = original_get_computed_blocks(request, *args, **kwargs)
        for group in result[0].blocks:
            for block in group:
                if computed.get(block.block_id) != block.block_hash:
                    stale_hits.append(block.block_id)
        return result

    kv_cache_manager.get_computed_blocks = get_computed_blocks

    scheduler.add_request(_request("low", low_prompt_len, 8, 10, 0.0, seed=1))
    for step in range(500):
        if step == 1:
            # Arrives while "low" is mid-prefill: it is scheduled after "low"
            # in the same step and preempts it when blocks run out.
            scheduler.add_request(_request("high", high_prompt_len, 32, 0, 1.0, 2))
        output = scheduler.schedule()
        scheduler.update_from_output(output, _model_output(output))
        for request in scheduler.running:
            groups = kv_cache_manager.get_blocks(request.request_id).blocks
            for group in groups:
                for i, block in enumerate(group):
                    if (
                        block.block_hash is not None
                        and (i + 1) * BLOCK_SIZE <= request.num_computed_tokens
                    ):
                        computed[block.block_id] = block.block_hash
        if step >= 1 and not scheduler.has_unfinished_requests():
            break

    assert not scheduler.has_unfinished_requests()
    assert stale_hits == []
