# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from .spec_decode_metrics import mean_acceptance_length

DRAFTS = "vllm:spec_decode_num_drafts_total"
ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"


@pytest.mark.parametrize("reverse", [False, True])
def test_acceptance_length_weights_all_engines(reverse):
    rows = [
        f'{DRAFTS}{{engine="0"}} 90',
        f'{ACCEPTED}{{engine="0"}} 0',
        f'{DRAFTS}{{engine="1"}} 10',
        f'{ACCEPTED}{{engine="1"}} 40',
        'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 10',
    ]
    metrics = "\n".join(reversed(rows) if reverse else rows)
    assert mean_acceptance_length(metrics) == 1.4


def test_acceptance_length_rejects_incomplete_scrape():
    metrics = (
        f'{DRAFTS}{{engine="0"}} 8\n'
        f'{ACCEPTED}{{engine="0"}} 0\n'
        f'{DRAFTS}{{engine="1"}} 2'
    )
    with pytest.raises(AssertionError, match="missing"):
        mean_acceptance_length(metrics)


def test_zero_accepted_tokens_are_measurable():
    assert mean_acceptance_length(f"{DRAFTS} 10\n{ACCEPTED} 0") == 1.0


def test_no_verification_steps():
    with pytest.raises(AssertionError, match="no drafts"):
        mean_acceptance_length(f"{DRAFTS} 0\n{ACCEPTED} 0")
