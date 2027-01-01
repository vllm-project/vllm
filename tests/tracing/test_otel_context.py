# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import os
import threading
import time

import pytest

from vllm.tracing import (
    SpanKind,
    extract_trace_context,
    instrument,
    instrument_manual,
    is_otel_available,
)
from vllm.tracing import otel as otel_module

pytestmark = pytest.mark.skipif(not is_otel_available(), reason="OTel required")

if is_otel_available():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )


@pytest.fixture
def span_exporter(monkeypatch: pytest.MonkeyPatch):
    for key in ("traceparent", "tracestate", "TRACEPARENT", "TRACESTATE"):
        monkeypatch.delenv(key, raising=False)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_module.trace, "get_tracer", provider.get_tracer)

    yield exporter

    provider.shutdown()


def test_concurrent_async_instrument_does_not_leak_env_or_cross_parent(
    span_exporter,
):
    async def run():
        a_entered = asyncio.Event()
        b_entered = asyncio.Event()
        a_exited = asyncio.Event()

        @instrument(span_name="task_a")
        async def task_a():
            a_entered.set()
            await b_entered.wait()

        @instrument(span_name="task_b")
        async def task_b():
            await a_entered.wait()
            b_entered.set()
            await a_exited.wait()

        async def run_a():
            await task_a()
            a_exited.set()

        await asyncio.gather(run_a(), task_b())

    asyncio.run(run())

    assert "traceparent" not in os.environ
    assert "tracestate" not in os.environ

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    assert set(spans) == {"task_a", "task_b"}
    assert spans["task_a"].parent is None
    assert spans["task_b"].parent is None
    assert spans["task_a"].context.trace_id != spans["task_b"].context.trace_id


def test_concurrent_threads_propagate_trace_restores_base_env(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter,
):
    external_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    external_parent_id = "00f067aa0ba902b7"
    external_tp = f"00-{external_trace_id}-{external_parent_id}-01"
    monkeypatch.setenv("traceparent", external_tp)

    a_entered = threading.Event()
    b_entered = threading.Event()
    a_exited = threading.Event()

    @instrument(span_name="thread_a")
    def thread_a():
        a_entered.set()
        assert b_entered.wait(timeout=5)

    @instrument(span_name="thread_b")
    def thread_b():
        assert a_entered.wait(timeout=5)
        b_entered.set()
        assert a_exited.wait(timeout=5)

    def run_a():
        thread_a()
        a_exited.set()

    t_a = threading.Thread(target=run_a)
    t_b = threading.Thread(target=thread_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=5)
    t_b.join(timeout=5)
    assert not t_a.is_alive()
    assert not t_b.is_alive()

    assert os.environ["traceparent"] == external_tp

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    assert set(spans) == {"thread_a", "thread_b"}
    for span in spans.values():
        assert f"{span.context.trace_id:032x}" == external_trace_id
        assert span.parent is not None
        assert f"{span.parent.span_id:016x}" == external_parent_id


def test_nested_instrument_restores_parent_env_and_hierarchy(span_exporter):
    observed: dict[str, str | None] = {}

    @instrument(span_name="child")
    def child():
        observed["child"] = os.environ.get("traceparent")

    @instrument(span_name="parent")
    def parent():
        observed["parent_before"] = os.environ.get("traceparent")
        child()
        observed["parent_after"] = os.environ.get("traceparent")

    parent()

    assert "traceparent" not in os.environ

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    parent_span = spans["parent"]
    child_span = spans["child"]
    parent_span_id = f"{parent_span.context.span_id:016x}"
    child_span_id = f"{child_span.context.span_id:016x}"

    assert child_span.parent is not None
    assert child_span.parent.span_id == parent_span.context.span_id
    assert observed["parent_before"] is not None
    assert parent_span_id in observed["parent_before"]
    assert observed["child"] is not None
    assert child_span_id in observed["child"]
    assert observed["parent_after"] == observed["parent_before"]


@pytest.mark.parametrize("env_key", ["TRACEPARENT", "traceparent"])
def test_manual_server_span_without_context_ignores_env_traceparent(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter,
    env_key: str,
):
    external_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    external_parent_id = "00f067aa0ba902b7"
    monkeypatch.setenv(env_key, f"00-{external_trace_id}-{external_parent_id}-01")

    instrument_manual(
        span_name="llm_request",
        start_time=time.time_ns(),
        context=extract_trace_context(None),
        kind=SpanKind.SERVER,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.parent is None
    assert f"{span.context.trace_id:032x}" != external_trace_id


def test_manual_server_span_with_extracted_context_uses_request_headers(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter,
):
    ambient_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    ambient_parent_id = "00f067aa0ba902b7"
    monkeypatch.setenv("TRACEPARENT", f"00-{ambient_trace_id}-{ambient_parent_id}-01")

    req_trace_id = "11112222333344445555666677778888"
    req_parent_id = "9999aaaabbbbcccc"
    ctx = extract_trace_context(
        {"traceparent": f"00-{req_trace_id}-{req_parent_id}-01"}
    )

    instrument_manual(
        span_name="llm_request",
        start_time=time.time_ns(),
        context=ctx,
        kind=SpanKind.SERVER,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert f"{span.context.trace_id:032x}" == req_trace_id
    assert span.parent is not None
    assert f"{span.parent.span_id:016x}" == req_parent_id


def test_manual_internal_span_without_context_inherits_env_traceparent(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter,
):
    external_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    external_parent_id = "00f067aa0ba902b7"
    monkeypatch.setenv("TRACEPARENT", f"00-{external_trace_id}-{external_parent_id}-01")

    instrument_manual(
        span_name="internal_op",
        start_time=time.time_ns(),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert f"{span.context.trace_id:032x}" == external_trace_id
    assert span.parent is not None
    assert f"{span.parent.span_id:016x}" == external_parent_id
