# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for per-request speculative-decoding metrics accumulation.

These cover the pure histogram/per-step math (no GPU / no model): the engine-core
accumulator `RequestSpecDecodeMetrics` and its `to_dict` payload surfaced in the
response as `metrics.speculative_decoding`.
"""

import msgspec
import pytest

from vllm.outputs import CompletionOutput
from vllm.v1.engine import EngineCoreOutput
from vllm.v1.metrics.stats import RequestSpecDecodeMetrics


def _metrics(pairs, num_spec_tokens=3, detailed=False):
    s = RequestSpecDecodeMetrics.new(num_spec_tokens)
    for k, j in pairs:
        s.observe(
            num_draft_tokens=k, num_accepted=j, num_verified_tokens=k, detailed=detailed
        )
    return s


def test_new_allocates_dense_histogram_of_k_plus_one():
    s = RequestSpecDecodeMetrics.new(num_spec_tokens=3)
    assert s.num_spec_tokens == 3
    assert s.histogram == [0, 0, 0, 0]
    assert s.num_draft_tokens == 0
    assert s.per_step_accepted == []


def test_observe_buckets_by_accepted_draft_count():
    s = _metrics([(3, 0), (3, 3), (3, 2), (3, 3), (3, 1)])
    # j=0 ->1, j=1 ->1, j=2 ->1, j=3 ->2
    assert s.histogram == [1, 1, 1, 2]
    assert s.num_draft_tokens == 15
    # summary level does not record the ordered per-step arrays
    assert s.per_step_accepted == []
    assert s.per_step_drafted == []


def test_observe_detailed_records_ordered_per_step_arrays():
    # Distinct step count (3), max draft length (k=4), and per-step drafted
    # counts (4, 2, 4) so no accidental "everything is 3" pattern is implied.
    s = _metrics([(4, 3), (2, 2), (4, 0)], num_spec_tokens=4, detailed=True)
    assert s.per_step_accepted == [3, 2, 0]
    assert s.per_step_drafted == [4, 2, 4]
    # histogram (indexed by accepted j, length k+1=5) is still maintained
    assert s.histogram == [1, 0, 1, 1, 0]


def test_to_dict_summary_omits_per_step_arrays():
    d = _metrics([(3, 0), (3, 3), (3, 2), (3, 3), (3, 1)]).to_dict()
    assert d == {
        "mean_acceptance_length": pytest.approx(1 + 9 / 5),  # j+1
        "draft_acceptance_rate": pytest.approx(9 / 15),
        "acceptance_histogram": [1, 1, 1, 2],  # dense, index j = step count
        "num_spec_steps": 5,
        "num_accepted_draft_tokens": 9,
        "num_draft_tokens": 15,
        "num_spec_tokens": 3,
        "num_verified_draft_tokens": 15,
    }


def test_to_dict_detailed_appends_per_step_arrays():
    d = _metrics([(3, 3), (3, 2), (3, 0)], detailed=True).to_dict()
    assert d["per_step_accepted"] == [3, 2, 0]
    assert d["per_step_drafted"] == [3, 3, 3]
    assert d["per_step_verified"] == [3, 3, 3]
    # summary fields still present in detailed mode
    assert d["num_spec_steps"] == 3
    assert d["num_accepted_draft_tokens"] == 5


def test_to_dict_histogram_is_dense_list_indexed_by_j():
    # length k+1, index j holds the step count that accepted exactly j drafts
    d = _metrics([(3, 0), (3, 0), (3, 3)]).to_dict()
    assert d["acceptance_histogram"] == [2, 0, 0, 1]


def test_all_rejected_gives_mean_one_and_rate_zero():
    d = _metrics([(2, 0), (2, 0), (2, 0), (2, 0)], num_spec_tokens=2).to_dict()
    assert d["num_spec_steps"] == 4
    assert d["num_accepted_draft_tokens"] == 0
    assert d["acceptance_histogram"] == [4, 0, 0]
    assert d["mean_acceptance_length"] == pytest.approx(1.0)
    assert d["draft_acceptance_rate"] == pytest.approx(0.0)


def test_empty_metrics_do_not_divide_by_zero():
    d = RequestSpecDecodeMetrics.new(3).to_dict()
    assert d["num_spec_steps"] == 0
    assert d["num_draft_tokens"] == 0
    assert d["draft_acceptance_rate"] == 0.0
    assert d["mean_acceptance_length"] == 1.0
    assert "per_step_accepted" not in d


def test_observe_records_proposed_and_accepted_independently():
    # observe() takes proposed and accepted as independent inputs: the histogram
    # is keyed by accepted, num_draft_tokens sums the proposed as given. (The
    # scheduler counts grammar-invalid drafts before observe() -- see
    # test_per_request_spec_decode_counts_invalid_drafts.)
    s = RequestSpecDecodeMetrics.new(num_spec_tokens=3)
    s.observe(num_draft_tokens=2, num_accepted=1, num_verified_tokens=2)
    s.observe(num_draft_tokens=3, num_accepted=1, num_verified_tokens=3)
    d = s.to_dict()
    assert d["acceptance_histogram"] == [0, 2, 0, 0]  # both steps accepted 1
    assert d["num_draft_tokens"] == 5  # proposed summed independently: 2 + 3


def test_replay_round_trip_keeps_rejected_tokens():
    metrics = RequestSpecDecodeMetrics.new(4)
    metrics.observe(3, 1, 2, anchor=8, draft_token_ids=[4, 5, 6, -1])
    out = EngineCoreOutput(
        request_id="r1", new_token_ids=[4, 9], spec_decode_metrics=metrics
    )
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(out), type=EngineCoreOutput)
    payload = decoded.spec_decode_metrics.to_dict()
    assert payload["per_step_anchor"] == [8]
    assert payload["per_step_draft_token_ids"] == [[4, 5, 6]]
    assert payload["per_step_accepted"] == [1]
    assert "per_step_draft_token_ids" not in _metrics([(3, 1)], detailed=True).to_dict()


@pytest.mark.parametrize("ids", [None, [1, -1, 2], [1]])
def test_replay_rejects_missing_or_invalid_proposals(ids):
    with pytest.raises(ValueError, match="proposal"):
        RequestSpecDecodeMetrics.new(3).observe(2, 1, 2, anchor=7, draft_token_ids=ids)


def test_engine_core_output_round_trips_spec_decode_metrics():
    # The accumulator rides EngineCoreOutput (msgspec, array_like) to the
    # frontend; verify it serializes (incl. per-step arrays) and is omitted
    # when absent. ``new_token_ids`` is EngineCoreOutput's required "tokens
    # generated this step" field -- a dummy value here since we only exercise
    # spec_decode_metrics.
    metrics = _metrics([(3, 0), (3, 3), (3, 2)], detailed=True)
    out = EngineCoreOutput(
        request_id="r1", new_token_ids=[1, 2], spec_decode_metrics=metrics
    )
    decoder = msgspec.msgpack.Decoder(EngineCoreOutput)
    decoded = decoder.decode(msgspec.msgpack.encode(out))
    assert decoded.spec_decode_metrics.histogram == [1, 0, 1, 1]
    assert decoded.spec_decode_metrics.num_draft_tokens == 9
    assert decoded.spec_decode_metrics.per_step_accepted == [0, 3, 2]

    without = EngineCoreOutput(request_id="r2", new_token_ids=[1])
    decoded_without = decoder.decode(msgspec.msgpack.encode(without))
    assert decoded_without.spec_decode_metrics is None


def _completion_output(**kwargs):
    return CompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        **kwargs,
    )


def test_completion_output_carries_spec_decode_metrics():
    # Metrics are per output sequence, so they ride the CompletionOutput
    # (=> choices[i]), not the request-level RequestOutput.
    metrics = _metrics([(3, 3), (3, 1)])
    out = _completion_output(spec_decode_metrics=metrics)
    assert out.spec_decode_metrics is metrics
    assert _completion_output().spec_decode_metrics is None
