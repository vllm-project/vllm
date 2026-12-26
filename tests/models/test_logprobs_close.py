# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from .utils import check_logprobs_close


@pytest.mark.parametrize("token", [2, 3], ids=["missing-sample", "divergence"])
def test_always_check_logprobs_rejects_bad_second_step(token: int):
    first = {1: -0.1}
    with pytest.raises(AssertionError, match=r"Matched tokens:\s+\[1\]"):
        check_logprobs_close(
            outputs_0_lst=[([1, 2], "", [first, {2: -0.1}])],
            outputs_1_lst=[([1, token], "", [first, {3: -0.1}])],
            name_0="reference",
            name_1="candidate",
            always_check_logprobs=True,
        )


def test_always_check_logprobs_stops_at_first_divergence():
    # Both second tokens are plausible. Later predictions have different contexts.
    ref = [{1: -0.1, 7: -3.0}, {2: -0.7, 3: -0.8}, {4: -0.1}]
    other = [{1: -0.1, 8: -3.0}, {3: -0.7, 2: -0.8}, {5: -0.1}, {6: -0.1}]
    with pytest.warns(UserWarning, match=r"Matched tokens:\s+\[1\]"):
        check_logprobs_close(
            outputs_0_lst=[([1, 2, 4], "", ref)],
            outputs_1_lst=[([1, 3, 5, 6], "", other)],
            name_0="reference",
            name_1="candidate",
            always_check_logprobs=True,
        )
