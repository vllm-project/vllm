# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest


@pytest.fixture
def parse_spec(monkeypatch):
    # Load batch_spec the same way as benchmarks/attention_benchmarks/benchmark.py.
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(root / "benchmarks" / "attention_benchmarks")
    from batch_spec import parse_batch_spec

    return parse_batch_spec


@pytest.mark.parametrize(
    ("spec", "invalid_segment"), [("q8s4", "q8s4"), ("q4_2q1ks512", "2q1ks512")]
)
def test_query_longer_than_sequence(parse_spec, spec, invalid_segment):
    with pytest.raises(ValueError, match=invalid_segment):
        parse_spec(spec)


def test_valid_context_lengths(parse_spec):
    requests = parse_spec("q8_q1ks1024_q1s4_q4s8")
    assert [request.context_len for request in requests] == [0, 0, 3, 4]
