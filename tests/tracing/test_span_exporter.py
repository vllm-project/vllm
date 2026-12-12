# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

pytest.importorskip("opentelemetry.exporter.otlp.proto.grpc")

from vllm.tracing.otel import get_span_exporter  # noqa: E402

_ENVS = (
    "OTEL_EXPORTER_OTLP_TRACES_INSECURE",
    "OTEL_EXPORTER_OTLP_INSECURE",
    "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in _ENVS:
        monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize(
    "endpoint,env,expected_insecure",
    [
        # Remote collector over TLS.
        ("https://collector.example.com:4317", None, False),
        # Explicit opt-out of plaintext must be honored (was ignored before).
        ("http://localhost:4317", "false", False),
        ("collector.internal:4317", "false", False),
        # Explicit insecure local collector.
        ("localhost:4317", "true", True),
        ("http://localhost:4317", None, True),
        # Backward compat: scheme-less endpoint, no setting -> plaintext.
        ("localhost:4317", None, True),
        ("10.0.0.5:4317", None, True),
    ],
)
def test_grpc_tls_selection(monkeypatch, endpoint, env, expected_insecure):
    if env is not None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_INSECURE", env)
    exporter = get_span_exporter(endpoint)
    assert exporter._insecure is expected_insecure


def test_http_protobuf_selected(monkeypatch):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter as OTLPHttpExporter,
    )

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/protobuf")
    assert isinstance(get_span_exporter("http://localhost:4318"), OTLPHttpExporter)


def test_invalid_protocol(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "carrier-pigeon")
    with pytest.raises(ValueError):
        get_span_exporter("localhost:4317")


_INSECURE_VARS = ("OTEL_EXPORTER_OTLP_TRACES_INSECURE", "OTEL_EXPORTER_OTLP_INSECURE")


@pytest.mark.parametrize(
    "endpoint,expected_insecure",
    [
        ("grpc://localhost:4317", True),  # old default kept (plaintext collector)
        ("dns:///localhost:4317", True),  # old default kept
        ("10.0.0.1:4317", True),  # scheme-less IP, old default kept
        ("grpcs://localhost:4317", False),  # explicit TLS scheme -> TLS
    ],
)
def test_non_http_schemes_without_env(monkeypatch, endpoint, expected_insecure):
    from vllm.tracing.otel import get_span_exporter

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", raising=False)
    for v in _INSECURE_VARS:
        monkeypatch.delenv(v, raising=False)
    assert get_span_exporter(endpoint)._insecure is expected_insecure


@pytest.mark.parametrize("endpoint", ["grpc://localhost:4317", "dns:///localhost:4317"])
def test_non_http_schemes_explicit_insecure_false(monkeypatch, endpoint):
    from vllm.tracing.otel import get_span_exporter

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_INSECURE", raising=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_INSECURE", "false")
    assert get_span_exporter(endpoint)._insecure is False
