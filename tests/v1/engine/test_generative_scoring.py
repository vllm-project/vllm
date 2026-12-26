# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-prefix scoring at the EngineCore input and output boundaries."""

import numpy as np
import pytest
from msgspec.structs import replace

from vllm.exceptions import GenerationError
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.generative_scoring import (
    ScoringOutputCollector,
    expand_shared_prefix_request,
)
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.outputs import LogprobsLists


@pytest.fixture
def scoring_request():
    return EngineCoreRequest(
        request_id="g",
        external_req_id="external",
        prompt_token_ids=[1, 2, 3, 4, 5],
        prompt_suffix_token_ids=[[6, 7, 8], [9, 10, 11, 12]],
        cache_salt="tenant",
        priority=3,
        client_index=2,
        arrival_time=1,
        mm_features=None,
        pooling_params=None,
        sampling_params=SamplingParams(
            max_tokens=1, logprob_token_ids=[7, 8], detokenize=False
        ),
        lora_request=None,
        data_parallel_rank=None,
    )


def test_expand_shared_prefix_request(scoring_request):
    first, second = expand_shared_prefix_request(scoring_request)

    assert first.request_id == "g"
    assert second.request_id == "g/1"
    assert first.prompt_token_ids == [1, 2, 3, 4, 5, 6, 7, 8]
    assert second.prompt_token_ids == [1, 2, 3, 4, 5, 9, 10, 11, 12]
    assert scoring_request.prompt_token_ids == [1, 2, 3, 4, 5]
    for item in (first, second):
        assert item.prompt_suffix_token_ids is None
        assert item.cache_salt == "tenant"
        assert item.priority == 3
        assert item.client_index == 2
        assert item.sampling_params == scoring_request.sampling_params


@pytest.mark.asyncio
async def test_scoring_mixed_batch_uses_absolute_packed_indices(scoring_request):
    processor = OutputProcessor(None, collect_stats=False)
    collector = ScoringOutputCollector([7, 8], 2)
    for item_idx, request_id in enumerate(["g", "g/1"]):
        processor.add_request(
            replace(scoring_request, request_id=request_id),
            None,
            request_index=item_idx,
            queue=collector,
        )
    assert processor.get_num_queued_tokens() == 17

    ordinary_request = replace(
        scoring_request, request_id="ordinary_request", prompt_suffix_token_ids=None
    )
    queue = RequestOutputCollector(
        ordinary_request.params.output_kind, ordinary_request.request_id
    )
    processor.add_request(ordinary_request, None, queue=queue)
    packed_logprobs = LogprobsLists(
        np.array([[8, 7, 8]] * 4, dtype=np.int32),
        np.array(
            [[-9, -8, -9], [-7, -6, -7], [-5, -4, -5], [-3, -2, -3]], dtype=np.float32
        ),
        np.ones(4, dtype=np.int32),
        [0, 1, 2, 3],
    )
    outputs = [
        EngineCoreOutput(request_id, [8], finish_reason=FinishReason.LENGTH)
        for request_id in ["g/1", "ordinary_request", "g"]
    ]
    processor.process_outputs(
        outputs, packed_logprobs=packed_logprobs, first_output_idx=1
    )
    assert collector.future.result() == [[-2, -3], [-6, -7]]
    ordinary_output = queue.get_nowait()
    assert isinstance(ordinary_output, RequestOutput)
    ordinary_logprobs = ordinary_output.outputs[0].logprobs
    assert ordinary_logprobs is not None
    assert ordinary_logprobs[0][7].logprob == -4
    # Compare both collectors on the very same packed row.
    reference = ScoringOutputCollector([7, 8], 1)
    reference.collect_item(0, outputs[1], packed_logprobs, 2)
    assert reference.future.result()[0] == [
        ordinary_logprobs[0][token].logprob for token in (7, 8)
    ]
    assert not processor.has_unfinished_requests()


@pytest.mark.asyncio
async def test_scoring_abort_after_partial_completion(scoring_request):
    processor = OutputProcessor(None, collect_stats=False)
    collector = ScoringOutputCollector([7, 8], 2)
    processor.add_request(scoring_request, None, queue=collector)
    processor.add_request(
        replace(scoring_request, request_id="g/1"),
        None,
        request_index=1,
        queue=collector,
    )
    processor.process_outputs(
        [EngineCoreOutput("g/1", [8], finish_reason=FinishReason.LENGTH)],
        packed_logprobs=LogprobsLists(
            np.array([[8, 7, 8]], dtype=np.int32),
            np.array([[-3, -2, -3]], dtype=np.float32),
            np.ones(1, dtype=np.int32),
            [0],
        ),
    )
    assert not collector.future.done()
    assert processor.abort_requests(["external"], internal=False) == ["g"]
    with pytest.raises(GenerationError, match="aborted"):
        collector.future.result()
    assert not processor.has_unfinished_requests()


@pytest.mark.asyncio
async def test_scoring_missing_label_fails_collector():
    collector = ScoringOutputCollector([7, 8], 1)
    output = EngineCoreOutput("g", [7], finish_reason=FinishReason.LENGTH)
    packed_logprobs = LogprobsLists(
        np.array([[7]], dtype=np.int32),
        np.array([[-1]], dtype=np.float32),
        np.ones(1, dtype=np.int32),
        [0],
    )
    collector.collect_item(0, output, packed_logprobs, 0)
    with pytest.raises(GenerationError, match="Missing label"):
        collector.future.result()
