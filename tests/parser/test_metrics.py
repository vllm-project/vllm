# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from prometheus_client import CollectorRegistry, Counter

from vllm.parser import metrics


@pytest.fixture
def parser_metrics(monkeypatch: pytest.MonkeyPatch):
    """Isolate the parser metrics counter in a fresh Prometheus registry."""
    registry = CollectorRegistry()
    monkeypatch.setattr(metrics, "REGISTRY", registry)
    monkeypatch.setattr(
        metrics, "Counter", lambda **kwargs: Counter(**kwargs, registry=registry)
    )
    monkeypatch.setattr(metrics, "_tool_call_parser_invocations", None)
    monkeypatch.setattr(metrics, "_model_name", None)
    metrics.init_parser_metrics(model_name="repro")
    return metrics._tool_call_parser_invocations


def _get_count(counter, *, mode: str, outcome: str, request_type: str) -> float:
    # Read the existing child directly so missing series are not auto-created.
    return counter._metrics[("repro", mode, outcome, request_type)]._value.get()


def test_exception_records_error_outcome(parser_metrics):
    metrics.record_tool_parser_invocation(
        is_tool_called=ValueError("boom"),
        is_streaming=False,
        request=object(),
    )

    assert (
        _get_count(
            parser_metrics,
            mode="non_streaming",
            outcome="error",
            request_type="other",
        )
        == 1
    )
    assert (
        _get_count(
            parser_metrics,
            mode="non_streaming",
            outcome="no_tool_call",
            request_type="other",
        )
        == 0
    )


def test_error_series_preseeded_for_all_modes_and_request_types(parser_metrics):
    for mode in ("streaming", "non_streaming"):
        for request_type in ("chat_completions", "responses", "other"):
            assert (
                _get_count(
                    parser_metrics,
                    mode=mode,
                    outcome="error",
                    request_type=request_type,
                )
                == 0
            )


@pytest.mark.parametrize(
    "is_tool_called,expected_outcome",
    [(True, "tool_call"), (False, "no_tool_call")],
)
def test_bool_outcomes_unchanged(parser_metrics, is_tool_called, expected_outcome):
    metrics.record_tool_parser_invocation(
        is_tool_called=is_tool_called,
        is_streaming=True,
        request=object(),
    )

    assert (
        _get_count(
            parser_metrics,
            mode="streaming",
            outcome=expected_outcome,
            request_type="other",
        )
        == 1
    )
    assert (
        _get_count(
            parser_metrics,
            mode="streaming",
            outcome="error",
            request_type="other",
        )
        == 0
    )


def test_delegating_parser_exception_records_error(parser_metrics):
    from vllm.parser.abstract_parser import DelegatingParser

    class _RaisingToolParser:
        def extract_tool_calls(self, model_output, request):
            raise ValueError("boom")

    parser = object.__new__(DelegatingParser)
    parser._tool_parser = _RaisingToolParser()

    with pytest.raises(ValueError, match="boom"):
        parser.extract_tool_calls("text", request=object())

    assert (
        _get_count(
            parser_metrics,
            mode="non_streaming",
            outcome="error",
            request_type="other",
        )
        == 1
    )
