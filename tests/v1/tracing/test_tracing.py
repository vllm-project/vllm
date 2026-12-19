# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa
import pytest
import time
from opentelemetry.sdk.environment_variables import OTEL_EXPORTER_OTLP_TRACES_INSECURE

from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.platforms import current_platform
from vllm.tracing import SpanAttributes, init_tracer
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.stats import IterationStats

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
                if llm_request_spans:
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
            assert attributes.get(SpanAttributes.GEN_AI_REQUEST_NUM_PREEMPTIONS) == 0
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
        finally:
            if llm is not None:
                shutdown_timeout = 60.0 if current_platform.is_rocm() else 5.0
                llm.llm_engine.engine_core.shutdown(timeout=shutdown_timeout)
            cleanup_dist_env_and_memory()


@pytest.mark.parametrize("num_preemptions", [0, 2])
def test_llm_request_span_num_preemptions(
    monkeypatch: pytest.MonkeyPatch,
    trace_service: FakeTraceService,
    num_preemptions: int,
):
    """A preempted request's prefill or decode latency includes its requeue
    wait and recompute, so the span carries the preemption count. Feeds engine
    core outputs to the output processor; no engine or GPU."""
    monkeypatch.setenv(OTEL_EXPORTER_OTLP_TRACES_INSECURE, "true")
    init_tracer("vllm.llm_engine", FAKE_TRACE_SERVER_ADDRESS)
    output_processor = OutputProcessor(
        tokenizer=None, collect_stats=True, tracing_enabled=True
    )
    request = EngineCoreRequest(
        request_id=f"request-{num_preemptions}",
        external_req_id=f"external-{num_preemptions}",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(),
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    output_processor.add_request(request, None)

    # First token after one schedule; last token after num_preemptions
    # preemptions, each followed by a reschedule.
    first = EngineCoreOutput(
        request.request_id,
        [7],
        events=[
            EngineCoreEvent.new_event(EngineCoreEventType.QUEUED, 1.0),
            EngineCoreEvent.new_event(EngineCoreEventType.SCHEDULED, 2.0),
        ],
    )
    last = EngineCoreOutput(
        request.request_id,
        [8],
        finish_reason=FinishReason.LENGTH,
        events=[
            EngineCoreEvent.new_event(EngineCoreEventType.PREEMPTED, 3.0),
            EngineCoreEvent.new_event(EngineCoreEventType.SCHEDULED, 4.0),
        ]
        * num_preemptions,
    )
    output_processor.process_outputs([first], 2.5, IterationStats())
    output_processor.process_outputs([last], 5.0, IterationStats())

    deadline = time.time() + 15
    spans = []
    while time.time() < deadline:
        spans = [
            s
            for s in trace_service.get_all_spans()
            if s["name"] == "llm_request"
            and s["attributes"].get(SpanAttributes.GEN_AI_REQUEST_ID)
            == request.external_req_id
        ]
        if spans:
            break
        time.sleep(0.5)

    assert len(spans) == 1
    assert (
        spans[0]["attributes"].get(SpanAttributes.GEN_AI_REQUEST_NUM_PREEMPTIONS)
        == num_preemptions
    )
