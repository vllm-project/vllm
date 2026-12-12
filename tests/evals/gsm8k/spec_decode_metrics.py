# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from prometheus_client.parser import text_string_to_metric_families


def mean_acceptance_length(metrics: str) -> float:
    """Tokens emitted per verification step across all engines, including the bonus."""
    drafts = "vllm:spec_decode_num_drafts_total"
    accepted = "vllm:spec_decode_num_accepted_tokens_total"
    counters = {drafts: {}, accepted: {}}
    for family in text_string_to_metric_families(metrics):
        for sample in family.samples:
            if sample.name in counters:
                counters[sample.name][frozenset(sample.labels.items())] = sample.value

    assert counters[drafts].keys() == counters[accepted].keys(), (
        "missing speculative decoding counter for one or more label sets"
    )
    num_drafts = sum(counters[drafts].values())
    assert num_drafts > 0, (
        "no drafts recorded; speculative decoding did not run for this config"
    )
    return 1.0 + sum(counters[accepted].values()) / num_drafts
