# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
    OTLPSpanExporter as OTLPGrpcExporter,
)
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter as OTLPHttpExporter,
)
from opentelemetry.sdk.environment_variables import (
    OTEL_EXPORTER_OTLP_TRACES_INSECURE,
    OTEL_EXPORTER_OTLP_TRACES_PROTOCOL,
)

from vllm.tracing.otel import get_span_exporter, is_otel_available

pytestmark = pytest.mark.skipif(not is_otel_available(), reason="OTel required")


def test_get_span_exporter_grpc_tls_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL, raising=False)
    monkeypatch.delenv(OTEL_EXPORTER_OTLP_TRACES_INSECURE, raising=False)

    exporter = get_span_exporter("https://collector.example.com:4317")
    assert isinstance(exporter, OTLPGrpcExporter)
    assert exporter._insecure is False


def test_get_span_exporter_grpc_explicit_insecure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL, raising=False)
    monkeypatch.setenv(OTEL_EXPORTER_OTLP_TRACES_INSECURE, "true")

    exporter = get_span_exporter("localhost:4317")
    assert isinstance(exporter, OTLPGrpcExporter)
    assert exporter._insecure is True


def test_get_span_exporter_grpc_http_scheme_insecure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL, raising=False)
    monkeypatch.delenv(OTEL_EXPORTER_OTLP_TRACES_INSECURE, raising=False)

    exporter = get_span_exporter("http://localhost:4317")
    assert isinstance(exporter, OTLPGrpcExporter)
    assert exporter._insecure is True


def test_get_span_exporter_http_and_invalid_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL, "http/protobuf")
    exporter = get_span_exporter("https://collector.example.com:4318/v1/traces")
    assert isinstance(exporter, OTLPHttpExporter)

    monkeypatch.setenv(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL, "invalid")
    with pytest.raises(ValueError, match="Unsupported OTLP protocol"):
        get_span_exporter("https://collector.example.com:4318")
