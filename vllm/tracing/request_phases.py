# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Child spans of llm_request for the phases a request went through."""

from typing import Any

from vllm import envs
from vllm.tracing import SpanAttributes, instrument_manual
from vllm.v1.metrics.stats import RequestPhaseEvent

QUEUE_SPAN_NAME = "vllm.queue"
PREFILL_SPAN_NAME = "vllm.prefill"
DECODE_SPAN_NAME = "vllm.decode"
REMAINING_SPAN_NAME = "vllm.remaining_phases"


def new_phase_events() -> list[tuple[RequestPhaseEvent, float]] | None:
    """Empty phase record of a traced request, None when phase spans are off."""
    return [] if envs.VLLM_TRACE_MAX_PHASE_SPANS > 0 else None


def build_phase_segments(
    phase_events: list[tuple[RequestPhaseEvent, float]],
    last_output_ts: float,
) -> list[tuple[str, float, float, dict[str, Any]]]:
    """Turn phase boundaries into back-to-back (name, start, end, attributes).

    Without preemption this is queue -> prefill -> decode. A preemption ends
    the running segment (`vllm.preempted`) and starts a new queue segment,
    and the next prefill recomputes the KV cache (`vllm.prefill.recompute`).
    Empty segments, such as the decode of a one-token request, are dropped.
    A streaming-input session repeats this for each input chunk, skipping the
    idle time between chunks. Segments past `VLLM_TRACE_MAX_PHASE_SPANS` are
    merged into a last `vllm.remaining_phases` segment.
    """
    segments: list[tuple[str, float, float, dict[str, Any]]] = []
    current: tuple[str, float, dict[str, Any]] | None = None
    preempted = False

    def close(end: float, attrs: dict[str, Any] | None = None) -> None:
        if current is not None and end > current[1]:
            segments.append((current[0], current[1], end, current[2] | (attrs or {})))

    for event, ts in phase_events:
        if event == RequestPhaseEvent.QUEUED:
            close(ts)
            preempted = False
            current = (QUEUE_SPAN_NAME, ts, {})
        elif event == RequestPhaseEvent.SCHEDULED:
            close(ts)
            attrs = {SpanAttributes.VLLM_PREFILL_RECOMPUTE: True} if preempted else {}
            current = (PREFILL_SPAN_NAME, ts, attrs)
        elif event == RequestPhaseEvent.FIRST_OUTPUT:
            close(ts)
            current = (DECODE_SPAN_NAME, ts, {})
        elif event == RequestPhaseEvent.PREEMPTED:
            close(ts, {SpanAttributes.VLLM_PREEMPTED: True})
            current = (QUEUE_SPAN_NAME, ts, {})
            preempted = True
        elif current is not None and current[0] != QUEUE_SPAN_NAME:
            # FINISHED. A next input chunk that is already queued ended this one.
            close(ts)
            current = None

    # A stop string found by the frontend has no FINISHED; a trailing queue
    # segment is incomplete.
    if current is not None and current[0] != QUEUE_SPAN_NAME:
        close(last_output_ts)

    limit = envs.VLLM_TRACE_MAX_PHASE_SPANS
    if 0 < limit < len(segments):
        merged = (REMAINING_SPAN_NAME, segments[limit - 1][1], segments[-1][2], {})
        segments[limit - 1 :] = [merged]
    return segments


def trace_request_phases(
    context: Any,
    phase_events: list[tuple[RequestPhaseEvent, float]],
    last_output_ts: float,
    clock_offset_s: float,
) -> None:
    """Emit the phase segments as child spans of `context`.

    Phase timestamps are engine core monotonic times; adding
    `clock_offset_s` maps them to the wall clock.
    """
    for name, start, end, attrs in build_phase_segments(phase_events, last_output_ts):
        instrument_manual(
            span_name=name,
            start_time=int((start + clock_offset_s) * 1e9),
            end_time=int((end + clock_offset_s) * 1e9),
            attributes=attrs,
            context=context,
        )
