# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent state in the output processor, detokenizer and output collector.

A state request's history is replaced, not appended, on each update; a state
stream ends only on a core output marked terminal; and the output processor sets
no bound of its own on pending inputs or undelivered turns. An input-driven
stream's completion reports end its inputs as turn ends do, and its collector
delivers them before the stream's end.
"""

import asyncio

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.outputs import (
    STREAM_FINISHED,
    CompletionOutput,
    PoolingRequestOutput,
    RequestError,
    RequestOutput,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import get_tokenizer
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.detokenizer import (
    IncrementalDetokenizer,
)
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    RequestOutputCollector,
    StreamingInputOutputCollector,
)
from vllm.v1.metrics.stats import IterationStats

MAX_PENDING = 8
"""The default `max_pending_stream_inputs`."""


STREAM_MODES = ["turn", "input_driven"]
"""The values of `ModelConfig.persistent_state_stream_mode`."""


def _mode(stream_mode: str) -> dict[str, str]:
    """The keyword through which `AsyncLLM` passes the model's
    `persistent_state_stream_mode` to the output processor and to each
    stream's collector; both default to the turn mode."""
    if stream_mode == "turn":
        return {}
    return {"persistent_state_stream_mode": stream_mode}


def _first(output: RequestOutput | PoolingRequestOutput | None) -> CompletionOutput:
    """The first completion of a generation output."""
    assert isinstance(output, RequestOutput)
    return output.outputs[0]


def _processor(
    tokenizer=None,
    persistent_state: bool = True,
    stream_mode: str = "turn",
    collect_stats: bool = False,
) -> OutputProcessor:
    return OutputProcessor(
        tokenizer,
        collect_stats=collect_stats,
        persistent_state=persistent_state,
        **_mode(stream_mode),
    )


def _input(
    request_id: str,
    prompt_token_ids: list[int],
    *,
    resumable: bool = True,
    arrival_time: float = 0,
    **sampling_kwargs,
) -> EngineCoreRequest:
    sampling_kwargs.setdefault("detokenize", False)
    return EngineCoreRequest(
        request_id=request_id,
        external_req_id=f"{request_id}-ext",
        prompt_token_ids=prompt_token_ids,
        mm_features=None,
        sampling_params=SamplingParams(
            output_kind=RequestOutputKind.DELTA, **sampling_kwargs
        ),
        pooling_params=None,
        arrival_time=arrival_time,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
    )


def _open(
    processor: OutputProcessor,
    request_id: str = "s",
    prompt_token_ids: list[int] | None = None,
    prompt: str | None = None,
    *,
    stream_mode: str = "turn",
    **sampling_kwargs,
) -> StreamingInputOutputCollector:
    queue = StreamingInputOutputCollector(
        RequestOutputKind.DELTA, request_id, **_mode(stream_mode)
    )
    request = _input(request_id, prompt_token_ids or [1, 2, 3], **sampling_kwargs)
    processor.add_request(request, prompt, queue=queue)
    return queue


def _queue_input(
    processor: OutputProcessor,
    token_ids: list[int],
    prompt=None,
    arrival_time: float = 0,
):
    processor.add_request(_input("s", token_ids, arrival_time=arrival_time), prompt)


def _turn_end(
    processor: OutputProcessor,
    token: int | None = 4,
    finish_reason: FinishReason = FinishReason.STOP,
    **fields,
):
    return processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="s",
                new_token_ids=[] if token is None else [token],
                finish_reason=finish_reason,
                **fields,
            )
        ]
    )


def test_terminal_finish_ends_the_stream_instead_of_starting_the_next_turn():
    processor = _processor()
    queue = _open(processor)
    _queue_input(processor, [7, 8])

    _turn_end(processor, terminal=True)

    assert processor.get_num_unfinished_requests() == 0
    output = queue.get_nowait()
    assert output is not None and output.finished is True


def _close(processor: OutputProcessor) -> None:
    processor.add_request(_input("s", [0], resumable=False), None)


def _admit(
    processor: OutputProcessor, stream_mode: str = "turn"
) -> StreamingInputOutputCollector:
    """An admitted stream: its opening request carries no prompt."""
    queue = StreamingInputOutputCollector(
        RequestOutputKind.DELTA, "s", **_mode(stream_mode)
    )
    processor.add_request(_input("s", []), None, queue=queue)
    return queue


def _report(processor: OutputProcessor, token_ids: list[int], **process_kwargs):
    """Process one completion report of the input-driven stream "s"."""
    return processor.process_outputs(
        [EngineCoreOutput("s", token_ids, finish_reason=FinishReason.INPUT_COMPLETE)],
        **process_kwargs,
    )


def _end_input(processor: OutputProcessor, stream_mode: str, token: int = 4):
    """The output that ends the current input: a turn's end, or an
    input-driven stream's completion report."""
    if stream_mode == "input_driven":
        return _report(processor, [token])
    return _turn_end(processor, token)


@pytest.mark.parametrize("opening", ["parked", "admitted"])
def test_close_of_a_parked_stream_waits_for_the_terminal_output(opening):
    """The output processor synthesizes no completion for a state stream; the
    core's terminal output ends it."""
    processor = _processor()
    if opening == "admitted":
        queue = _admit(processor)
    else:
        queue = _open(processor)
        _turn_end(processor)
        assert queue.get_nowait().finished is False

    _close(processor)

    assert processor.has_request("s")
    assert queue.get_nowait() is None

    _turn_end(processor, token=None, terminal=True)

    assert not processor.has_request("s")
    output = queue.get_nowait()
    assert output is not STREAM_FINISHED and output.finished is True


@pytest.mark.parametrize("stream_mode", STREAM_MODES)
def test_update_replaces_the_prompt_text_and_ids(stream_mode):
    processor = _processor(stream_mode=stream_mode)
    _open(processor, prompt_token_ids=[1, 2, 3], prompt="abc", stream_mode=stream_mode)
    _queue_input(processor, [7, 8], prompt="de")

    _end_input(processor, stream_mode)

    state = processor.request_states["s"]
    assert state.prompt == "de"
    assert state.prompt_token_ids == [7, 8]
    assert state.prompt_len == 2


_TURN_TEXT = (
    "The quick brown fox jumps over the lazy dog, and then it runs into the "
    "forest where the trees are tall and the river is cold and clear."
)


def _turn_texts(tokenizer, persistent_state: bool) -> tuple[list[str], list[int]]:
    """Stream six turns, each input sent once the previous turn ends, and
    return each turn's text and the tokens the detokenizer retains at the
    turn's end, before the next input starts the next turn."""
    processor = _processor(tokenizer, persistent_state=persistent_state)
    queue = StreamingInputOutputCollector(RequestOutputKind.DELTA, "s")
    prompts = [
        tokenizer.encode(text, add_special_tokens=False)
        for text in ("Hello there.", "Next part:", "And then")
    ]
    generated = tokenizer.encode(_TURN_TEXT, add_special_tokens=False) * 2
    assert len(generated) >= 48
    turns = [generated[i : i + 8] for i in range(0, 48, 8)]
    processor.add_request(_input("s", prompts[0], detokenize=True), None, queue=queue)
    texts, retained = [], []
    for i, turn in enumerate(turns):
        processor.process_outputs(
            [EngineCoreOutput("s", turn, finish_reason=FinishReason.STOP)]
        )
        texts.append(_first(queue.get_nowait()).text)
        retained.append(len(processor.request_states["s"].detokenizer.token_ids))
        if i + 1 < len(turns):
            next_prompt = prompts[(i + 1) % len(prompts)]
            processor.add_request(_input("s", next_prompt, detokenize=True), None)
    return texts, retained


def test_detokenizer_tail_decodes_each_turn_as_full_history_does():
    tokenizer = get_tokenizer("facebook/opt-125m")
    expected, _ = _turn_texts(tokenizer, persistent_state=False)

    texts, retained = _turn_texts(tokenizer, persistent_state=True)

    assert texts == expected
    assert all(text for text in texts)
    assert max(retained[2:]) <= max(retained[:2])


Turn = tuple[list[int], bool]
"""A turn's output ids and whether it finished on a stop token (its last id)."""


def _core_outputs(turns: list[Turn], stream_mode: str) -> list[EngineCoreOutput]:
    """Core's outputs for the turns. An input-driven stream's only stop token
    ends its stop row, so each turn but the last becomes a completion report of
    its ids without the stop token, and the last turn, which ends on one,
    becomes the stop row."""
    if stream_mode == "turn":
        return [
            EngineCoreOutput(
                "s",
                ids,
                finish_reason=FinishReason.STOP if stop else FinishReason.LENGTH,
            )
            for ids, stop in turns
        ]
    *rows, (last_ids, last_stop) = turns
    assert last_stop
    reports = [
        EngineCoreOutput(
            "s",
            ids[:-1] if stop else ids,
            finish_reason=FinishReason.INPUT_COMPLETE,
        )
        for ids, stop in rows
    ]
    stop_row = EngineCoreOutput(
        "s", last_ids, finish_reason=FinishReason.STOP, terminal=True
    )
    return reports + [stop_row]


def _stream(
    tokenizer,
    turns: list[Turn],
    opener: list[int],
    prompts: list[list[int]],
    first_input: list[int] | None = None,
    after_turn=None,
    *,
    stream_mode: str = "turn",
    **sampling_kwargs,
) -> tuple[str, list[str]]:
    """Run the turns through a state stream, each input sent once the previous
    turn ends, and return the joined deltas and each turn's delta. With
    `first_input`, the stream opens as an admitted one does, with the `opener`
    prompt (empty), and the first turn's input follows."""
    processor = _processor(tokenizer, stream_mode=stream_mode)
    queue = StreamingInputOutputCollector(
        RequestOutputKind.DELTA, "s", **_mode(stream_mode)
    )
    processor.add_request(
        _input("s", opener, detokenize=True, **sampling_kwargs), None, queue=queue
    )
    if first_input is not None:
        processor.add_request(
            _input("s", first_input, detokenize=True, **sampling_kwargs), None
        )
    deltas = []
    for i, core_output in enumerate(_core_outputs(turns, stream_mode)):
        processor.process_outputs([core_output])
        deltas.append(_first(queue.get_nowait()).text)
        if after_turn is not None:
            after_turn(i, processor)
        if i + 1 < len(turns):
            next_prompt = prompts[i % len(prompts)]
            processor.add_request(
                _input("s", next_prompt, detokenize=True, **sampling_kwargs), None
            )
    return "".join(deltas), deltas


def _reference(
    tokenizer, turns: list[Turn], opener: list[int], **sampling_kwargs
) -> tuple[str, list[int]]:
    """The reference: one request with the opener prompt that
    decodes the turns' output ids in order, without each stop token, with the
    same detokenizer. Returns its text and the ids it decoded."""
    request = _input("ref", opener, detokenize=True, **sampling_kwargs)
    detokenizer = IncrementalDetokenizer.from_new_request(tokenizer, request)
    decoded = [ids[:-1] if stop else ids for ids, stop in turns]
    for ids in decoded:
        detokenizer.update(ids, stop_terminated=False)
    text = detokenizer.get_next_output_text(finished=True, delta=False)
    return text, [token_id for ids in decoded for token_id in ids]


# The turns' prompts hold only special tokens: BOS stands for an audio chunk
# carrier that decoding skips; the last prompt is empty.


# The stream's text costs time quadratic in a run that returns no text.


# Byte-fallback ids that no following byte can make valid: a continuation byte
# with no lead, and bytes UTF-8 never uses.


def test_completion_report_and_plain_request_finish_show_stop():
    processor = _processor(stream_mode="input_driven")
    stream = _admit(processor, stream_mode="input_driven")
    _queue_input(processor, [7])
    plain = RequestOutputCollector(RequestOutputKind.DELTA, "p")
    processor.add_request(_input("p", [1, 2], resumable=False), None, queue=plain)

    processor.process_outputs(
        [
            EngineCoreOutput("s", [4], finish_reason=FinishReason.INPUT_COMPLETE),
            EngineCoreOutput("p", [5], finish_reason=FinishReason.INPUT_COMPLETE),
        ]
    )

    report, finished = stream.get_nowait(), plain.get_nowait()
    assert report is not None and finished is not None
    assert (report.finished, _first(report).finish_reason) == (False, "stop")
    assert (finished.finished, _first(finished).finish_reason) == (True, "stop")


def _step(processor: OutputProcessor, output: EngineCoreOutput, timestamp: float):
    iteration_stats = IterationStats()
    processor.process_outputs([output], timestamp, iteration_stats)
    return iteration_stats


_ROW_TOKENS = [10, 11, 12, 13]
_END_ERROR = RequestError(code="validation_error", message="input too long")


def _undelivered(stream_mode: str):
    """A stream whose collector holds the output that ends its first input and
    has those of the next three in its backlog."""
    processor = _processor(stream_mode=stream_mode)
    queue = _admit(processor, stream_mode=stream_mode)
    for token in _ROW_TOKENS:
        _queue_input(processor, [token])
    for token in _ROW_TOKENS:
        _end_input(processor, stream_mode, token)
    return processor, queue


@pytest.mark.asyncio
async def test_error_reaches_the_consumer_behind_undelivered_reports():
    processor, queue = _undelivered("input_driven")
    queue.credits = credits = asyncio.Semaphore(0)

    _turn_end(
        processor,
        token=None,
        finish_reason=FinishReason.ERROR,
        terminal=True,
        error=_END_ERROR,
    )

    for token in _ROW_TOKENS:
        output = await queue.get()
        assert (output.outputs[0].token_ids, output.finished) == ([token], False)
        # The report returned its credit as the consumer took it.
        assert not credits.locked()
        await credits.acquire()
    with pytest.raises(VLLMValidationError, match=_END_ERROR.message):
        await queue.get()
