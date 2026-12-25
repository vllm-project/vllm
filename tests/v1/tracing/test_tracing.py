# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa
import pytest
import time
from opentelemetry.sdk.environment_variables import OTEL_EXPORTER_OTLP_TRACES_INSECURE

from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.platforms import current_platform
from vllm.tracing import SpanAttributes
from vllm.tracing.request_phases import (
    DECODE_SPAN_NAME,
    PREFILL_SPAN_NAME,
    QUEUE_SPAN_NAME,
    REMAINING_SPAN_NAME,
    build_phase_segments,
    new_phase_events,
)
from vllm.v1.metrics.stats import RequestPhaseEvent

# Import shared fixtures from the tracing conftest
from tests.tracing.conftest import (  # noqa: F401
    FAKE_TRACE_SERVER_ADDRESS,
    FakeTraceService,
    trace_service,
)


@pytest.mark.parametrize("disable_log_stats", [False, True])
def test_traces(
    monkeypatch: pytest.MonkeyPatch,
    trace_service: FakeTraceService,
    disable_log_stats: bool,
):
    with monkeypatch.context() as m:
        m.setenv(OTEL_EXPORTER_OTLP_TRACES_INSECURE, "true")
        # The fake OTLP server starts gRPC worker threads before the engine
        # core is launched. gRPC's C-core is not fork-safe and can segfault
        # if forked.
        m.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        sampling_params = SamplingParams(
            temperature=0.01,
            top_p=0.1,
            max_tokens=256,
        )
        model = "facebook/opt-125m"
        llm = None
        try:
            llm = LLM(
                model=model,
                otlp_traces_endpoint=FAKE_TRACE_SERVER_ADDRESS,
                gpu_memory_utilization=0.3,
                disable_log_stats=disable_log_stats,
            )
            # Tracing must not turn on console or Prometheus stat logging.
            assert (llm.llm_engine.logger_manager is None) == disable_log_stats
            prompts = ["This is a short prompt"]
            outputs = llm.generate(prompts, sampling_params=sampling_params)
            print(f"test_traces outputs is : {outputs}")

            # Wait for the "llm_request" span to be exported.
            # The BatchSpanProcessor batches spans and exports them periodically,
            # so we need to wait specifically for the llm_request span to appear.
            timeout = 15
            deadline = time.time() + timeout
            llm_request_spans = []
            while time.time() < deadline:
                all_spans = trace_service.get_all_spans()
                llm_request_spans = [s for s in all_spans if s["name"] == "llm_request"]
                # Phase spans are emitted right after llm_request, decode last.
                if any(s["name"] == DECODE_SPAN_NAME for s in all_spans):
                    break
                time.sleep(0.5)

            assert len(llm_request_spans) == 1, (
                f"Expected exactly 1 'llm_request' span, but got "
                f"{len(llm_request_spans)}. "
                f"All span names: {[s['name'] for s in all_spans]}"
            )

            attributes = llm_request_spans[0]["attributes"]
            # assert attributes.get(SpanAttributes.GEN_AI_RESPONSE_MODEL) == model
            assert (
                attributes.get(SpanAttributes.GEN_AI_REQUEST_ID)
                == outputs[0].request_id
            )
            assert (
                attributes.get(SpanAttributes.GEN_AI_REQUEST_TEMPERATURE)
                == sampling_params.temperature
            )
            assert (
                attributes.get(SpanAttributes.GEN_AI_REQUEST_TOP_P)
                == sampling_params.top_p
            )
            assert (
                attributes.get(SpanAttributes.GEN_AI_REQUEST_MAX_TOKENS)
                == sampling_params.max_tokens
            )
            assert attributes.get(SpanAttributes.GEN_AI_REQUEST_N) == sampling_params.n
            assert attributes.get(SpanAttributes.GEN_AI_USAGE_PROMPT_TOKENS) == len(
                outputs[0].prompt_token_ids
            )
            completion_tokens = sum(len(o.token_ids) for o in outputs[0].outputs)
            assert (
                attributes.get(SpanAttributes.GEN_AI_USAGE_COMPLETION_TOKENS)
                == completion_tokens
            )

            assert attributes.get(SpanAttributes.GEN_AI_LATENCY_TIME_IN_QUEUE) > 0
            assert attributes.get(SpanAttributes.GEN_AI_LATENCY_TIME_TO_FIRST_TOKEN) > 0
            assert attributes.get(SpanAttributes.GEN_AI_LATENCY_E2E) > 0

            # Back-to-back phase spans inside llm_request.
            request = llm_request_spans[0]
            phases = sorted(
                (s for s in all_spans if s["parent_span_id"] == request["span_id"]),
                key=lambda s: s["start_time_unix_nano"],
            )
            assert [s["name"] for s in phases] == [
                QUEUE_SPAN_NAME,
                PREFILL_SPAN_NAME,
                DECODE_SPAN_NAME,
            ]
            assert all(
                a["end_time_unix_nano"] == b["start_time_unix_nano"]
                for a, b in zip(phases, phases[1:])
            )
            assert (
                request["start_time_unix_nano"]
                <= phases[0]["start_time_unix_nano"]
                < phases[-1]["end_time_unix_nano"]
                <= request["end_time_unix_nano"]
            )
        finally:
            if llm is not None:
                shutdown_timeout = 60.0 if current_platform.is_rocm() else 5.0
                llm.llm_engine.engine_core.shutdown(timeout=shutdown_timeout)
            cleanup_dist_env_and_memory()


@pytest.mark.parametrize("last_output_ts", [6.0, 4.5])
def test_phase_segments_after_preemption(last_output_ts):
    """A preemption cuts the running phase, requeues the request and makes the
    next prefill a recompute; segments stay back to back. A final decode with
    no output after the first one is dropped."""
    P = RequestPhaseEvent
    events = [
        (P.QUEUED, 1.0),
        (P.SCHEDULED, 1.5),
        (P.FIRST_OUTPUT, 2.0),
        (P.PREEMPTED, 3.0),
        (P.SCHEDULED, 4.0),
        (P.FIRST_OUTPUT, 4.5),
    ]
    final_decode = [(DECODE_SPAN_NAME, 4.5, 6.0, {})] if last_output_ts > 4.5 else []
    assert build_phase_segments(events, last_output_ts) == [
        (QUEUE_SPAN_NAME, 1.0, 1.5, {}),
        (PREFILL_SPAN_NAME, 1.5, 2.0, {}),
        (DECODE_SPAN_NAME, 2.0, 3.0, {SpanAttributes.VLLM_PREEMPTED: True}),
        (QUEUE_SPAN_NAME, 3.0, 4.0, {}),
        (PREFILL_SPAN_NAME, 4.0, 4.5, {SpanAttributes.VLLM_PREFILL_RECOMPUTE: True}),
        *final_decode,
    ]


def _streaming_input_events():
    """Three input chunks: the second arrives after an idle gap, the third is
    queued while the second is still running (its QUEUED precedes FINISHED)."""
    P = RequestPhaseEvent
    return [
        (P.QUEUED, 1.0),
        (P.SCHEDULED, 1.5),
        (P.FIRST_OUTPUT, 2.0),
        (P.FINISHED, 3.0),
        (P.QUEUED, 20.0),
        (P.SCHEDULED, 20.5),
        (P.FIRST_OUTPUT, 21.0),
        (P.QUEUED, 23.0),
        (P.FINISHED, 23.0),
        (P.SCHEDULED, 23.5),
        (P.FIRST_OUTPUT, 24.0),
        (P.FINISHED, 26.0),
    ]


def test_phase_segments_per_streaming_input_chunk():
    """Each input chunk of a streaming-input session gets its own phases, and
    the idle time between chunks belongs to none of them."""
    assert build_phase_segments(_streaming_input_events(), 26.0) == [
        (QUEUE_SPAN_NAME, 1.0, 1.5, {}),
        (PREFILL_SPAN_NAME, 1.5, 2.0, {}),
        (DECODE_SPAN_NAME, 2.0, 3.0, {}),
        (QUEUE_SPAN_NAME, 20.0, 20.5, {}),
        (PREFILL_SPAN_NAME, 20.5, 21.0, {}),
        (DECODE_SPAN_NAME, 21.0, 23.0, {}),
        (QUEUE_SPAN_NAME, 23.0, 23.5, {}),
        (PREFILL_SPAN_NAME, 23.5, 24.0, {}),
        (DECODE_SPAN_NAME, 24.0, 26.0, {}),
    ]


def test_phase_segments_merged_past_limit(monkeypatch: pytest.MonkeyPatch):
    """Segments past VLLM_TRACE_MAX_PHASE_SPANS become one last segment that
    runs to the end, bounding the spans of a long streaming-input session."""
    monkeypatch.setenv("VLLM_TRACE_MAX_PHASE_SPANS", "4")
    assert build_phase_segments(_streaming_input_events(), 26.0) == [
        (QUEUE_SPAN_NAME, 1.0, 1.5, {}),
        (PREFILL_SPAN_NAME, 1.5, 2.0, {}),
        (DECODE_SPAN_NAME, 2.0, 3.0, {}),
        (REMAINING_SPAN_NAME, 20.0, 26.0, {}),
    ]


def test_phase_recording_off_when_limit_is_zero(monkeypatch: pytest.MonkeyPatch):
    """VLLM_TRACE_MAX_PHASE_SPANS=0 leaves a traced request without a phase
    record, so llm_request stays its only span."""
    assert new_phase_events() == []
    monkeypatch.setenv("VLLM_TRACE_MAX_PHASE_SPANS", "0")
    assert new_phase_events() is None
