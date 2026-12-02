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
