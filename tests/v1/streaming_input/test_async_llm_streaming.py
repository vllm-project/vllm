# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from collections.abc import AsyncGenerator
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import pytest
from msgspec.structs import replace

from vllm.engine.protocol import StreamingInput
from vllm.exceptions import VLLMValidationError
from vllm.lora.dp_manager import DPLoRAManager
from vllm.outputs import STREAM_FINISHED, RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    RequestOutputCollector,
    StreamingInputOutputCollector,
)


@pytest.fixture
def mock_async_llm():
    """Create a mock AsyncLLM with mocked dependencies."""
    # Create a minimal mock without initializing the full engine
    llm = MagicMock(spec=AsyncLLM)

    # Mock the essential attributes
    llm.vllm_config = MagicMock()
    llm.vllm_config.cache_config.kv_sharing_fast_prefill = False
    llm.model_config = MagicMock()
    llm.model_config.max_model_len = 2048
    llm.log_requests = False
    llm.errored = False
    llm._pause_cond = asyncio.Condition()
    llm._paused = False

    # Mock methods
    llm._run_output_handler = MagicMock()
    llm.abort = AsyncMock()

    # Use the real generate method from AsyncLLM
    llm.generate = AsyncLLM.generate.__get__(llm, AsyncLLM)

    return llm


@pytest.mark.asyncio
async def test_generate_normal_flow(mock_async_llm):
    """Test normal generation flow with streaming requests."""
    request_id = "test_request"
    prompt = "Tell me about Paris"
    sampling_params = SamplingParams(max_tokens=10)

    # Create a mock queue with outputs
    queue = RequestOutputCollector(RequestOutputKind.FINAL_ONLY, request_id)
    output1 = RequestOutput(
        request_id=request_id,
        prompt="Tell me about Paris",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[],
        finished=False,
    )
    output2 = RequestOutput(
        request_id=request_id,
        prompt="Tell me about Paris",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[],
        finished=True,
    )

    # Feed outputs to queue as they're consumed to avoid aggregation
    async def feed_outputs():
        queue.put(output1)
        await asyncio.sleep(1)  # Let first output be consumed
        queue.put(output2)

    asyncio.create_task(feed_outputs())  # noqa

    # Mock add_request to return the queue
    async def mock_add_request(*args, **kwargs):
        return queue

    mock_async_llm.add_request = mock_add_request

    # Collect outputs from generate
    outputs = []
    async for output in mock_async_llm.generate(
        prompt=prompt,
        sampling_params=sampling_params,
        request_id=request_id,
    ):
        outputs.append(output)

    assert len(outputs) == 2
    assert outputs[0].finished is False
    assert outputs[1].finished is True


@pytest.mark.asyncio
async def test_generate_yields_finished_output_when_input_stream_closes_late(
    mock_async_llm,
):
    request = EngineCoreRequest(
        request_id="internal",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(
            detokenize=False, output_kind=RequestOutputKind.DELTA
        ),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=True,
        external_req_id="external",
    )
    queue = StreamingInputOutputCollector(RequestOutputKind.DELTA, "internal")
    processor = OutputProcessor(None, collect_stats=False)

    async def mock_add_request(*args, **kwargs):
        processor.add_request(request, None, queue=queue)
        processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id="internal",
                    new_token_ids=[4],
                    finish_reason=FinishReason.LENGTH,
                )
            ]
        )
        processor.add_request(
            replace(request, resumable=False, prompt_token_ids=[0]), None
        )
        return queue

    mock_async_llm.add_request = mock_add_request
    outputs = [
        output
        async for output in mock_async_llm.generate(
            prompt="unused",
            sampling_params=SamplingParams(max_tokens=1),
            request_id="external",
        )
    ]
    assert outputs[-1].finished is True
    assert outputs[-1].outputs[0].finish_reason == "length"


def make_output(request_id: str, finished: bool) -> RequestOutput:
    """Helper to create a RequestOutput."""
    return RequestOutput(
        request_id=request_id,
        prompt="test",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[],
        finished=finished,
    )


@pytest.mark.parametrize(
    ("is_mm_encoder_only", "is_diffusion"),
    [(True, False), (False, True)],
    ids=["encoder-only", "diffusion"],
)
def test_resumable_requests_rejected_for_non_decoder_models(
    is_mm_encoder_only: bool, is_diffusion: bool
):
    llm = MagicMock()
    llm.vllm_config.is_mm_encoder_only = is_mm_encoder_only
    llm.model_config.is_diffusion = is_diffusion

    with pytest.raises(
        VLLMValidationError,
        match="Resumable requests are not supported",
    ):
        AsyncLLM._validate_resumable_request(llm)


@pytest.mark.asyncio
async def test_generate_with_async_generator():
    """Test generate with an async input generator.

    With the new streaming input API, completion is signaled by finishing
    the input generator (not via a resumable flag). Each input chunk
    produces intermediate outputs, and the final output has finished=True.
    """
    request_id = "test"
    sampling_params = SamplingParams(max_tokens=10)

    llm = MagicMock(spec=AsyncLLM)
    llm.vllm_config = MagicMock()
    llm.vllm_config.cache_config.kv_sharing_fast_prefill = False
    llm.model_config = MagicMock()
    llm.model_config.max_model_len = 2048
    llm.log_requests = False
    llm.errored = False
    llm._pause_cond = asyncio.Condition()
    llm._paused = False
    llm._run_output_handler = MagicMock()
    llm.abort = AsyncMock()

    # Bind the real generate method
    llm.generate = AsyncLLM.generate.__get__(llm, AsyncLLM)

    # Track inputs processed
    inputs_received = []
    queue = RequestOutputCollector(RequestOutputKind.DELTA, request_id)

    async def mock_add_request(req_id, prompt, params, *args, **kwargs):
        # When prompt is an AsyncGenerator, process streaming inputs
        if isinstance(prompt, AsyncGenerator):
            # Process inputs in background, produce outputs
            async def handle_stream():
                async for input_chunk in prompt:
                    inputs_received.append(input_chunk.prompt)
                    # Each input produces an intermediate output
                    queue.put(make_output(req_id, finished=False))
                    await asyncio.sleep(0.01)
                # Final output when stream ends
                queue.put(make_output(req_id, finished=True))

            asyncio.create_task(handle_stream())
            return queue
        return queue

    llm.add_request = mock_add_request

    async def input_generator() -> AsyncGenerator[StreamingInput, None]:
        yield StreamingInput(prompt="Hello", sampling_params=sampling_params)
        yield StreamingInput(prompt=" world", sampling_params=sampling_params)

    outputs = []
    async for output in llm.generate(input_generator(), sampling_params, request_id):
        outputs.append(output)

    # Two intermediate outputs + one final output
    assert len(outputs) == 3
    assert outputs[0].finished is False
    assert outputs[1].finished is False
    assert outputs[2].finished is True
    # Both inputs were processed
    assert inputs_received == ["Hello", " world"]


@pytest.mark.asyncio
async def test_empty_input_stream_finishes_without_engine_request(monkeypatch):
    llm = AsyncLLM.__new__(AsyncLLM)
    llm._dp_lora_manager = DPLoRAManager(MagicMock())
    monkeypatch.setattr(llm, "_validate_streaming_input_sampling_params", MagicMock())
    monkeypatch.setattr(
        llm, "get_supported_tasks", AsyncMock(return_value=("generate",))
    )
    monkeypatch.setattr(llm, "_run_output_handler", MagicMock())
    add_request = AsyncMock()
    monkeypatch.setattr(llm, "_add_request", add_request)
    llm.vllm_config = MagicMock(is_mm_encoder_only=False)
    llm.model_config = MagicMock(is_diffusion=False)

    final_req = MagicMock()
    final_req.request_id = "request-int"
    llm.input_processor = MagicMock()
    llm.input_processor.process_inputs.return_value = final_req

    async def empty_stream():
        return
        yield  # pragma: no cover

    queue = await llm._add_streaming_input_request(
        "request", empty_stream(), SamplingParams(max_tokens=4)
    )
    task = queue._input_stream_task
    assert task is not None
    await task

    assert queue.get_nowait() is STREAM_FINISHED
    add_request.assert_not_awaited()


def _make_streaming_llm(
    monkeypatch: pytest.MonkeyPatch, num_chunks: int, has_request: bool = True
):
    llm = AsyncLLM.__new__(AsyncLLM)
    llm._dp_lora_manager = DPLoRAManager(MagicMock())
    monkeypatch.setattr(llm, "_validate_streaming_input_sampling_params", MagicMock())
    monkeypatch.setattr(llm, "_validate_resumable_request", MagicMock())
    monkeypatch.setattr(
        llm, "get_supported_tasks", AsyncMock(return_value=("generate",))
    )
    monkeypatch.setattr(llm, "_run_output_handler", MagicMock())
    monkeypatch.setattr(llm, "_add_request", AsyncMock())
    llm.model_config = MagicMock()
    llm.output_processor = MagicMock()
    llm.output_processor.has_request.return_value = has_request

    # The first processed request is the final (end-of-stream) request.
    reqs = [MagicMock(prompt_embeds=None) for _ in range(num_chunks + 1)]
    reqs[0].request_id = "r1-int"
    llm.input_processor = MagicMock()
    llm.input_processor.process_inputs.side_effect = reqs
    return llm, reqs


async def _stream_chunks(llm: AsyncLLM, num_chunks: int) -> None:
    async def chunks():
        for i in range(num_chunks):
            yield StreamingInput(prompt=f"frame-{i}")

    with mock.patch(
        "vllm.v1.engine.async_llm.extract_prompt_components",
        return_value=("", None, None),
    ):
        queue = await llm._add_streaming_input_request(
            "r1", chunks(), SamplingParams(max_tokens=4)
        )
        task = queue._input_stream_task
        assert task is not None
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("session_live", [True, False])
async def test_handle_inputs_stops_after_session_finished(
    session_live: bool, monkeypatch: pytest.MonkeyPatch
):
    """Once the session's request state is gone (aborted or errored), no
    further chunks or final request are sent: they would recreate a request
    state that is never cleaned up."""
    llm, reqs = _make_streaming_llm(monkeypatch, num_chunks=2, has_request=session_live)
    await _stream_chunks(llm, num_chunks=2)

    sent = [call.args[0] for call in llm._add_request.await_args_list]
    # Both chunks then the final request, or only the first chunk.
    assert sent == ([reqs[1], reqs[2], reqs[0]] if session_live else [reqs[1]])
