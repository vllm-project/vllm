# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.v1.core.sched.graph_padding import graph_padding


@pytest.mark.parametrize(
    ("num_tokens", "expected"),
    [(0, 0), (1, 0), (1000, 24), (1024, 0), (1568, 224), (1792, 0), (4097, 0)],
)
def test_graph_padding_is_the_gap_to_the_next_graph(num_tokens, expected):
    sizes = [1, 512, 1024, 1280, 1536, 1792, 2048, 4096]
    assert graph_padding(num_tokens, sizes) == expected


def test_no_graphs_no_padding():
    assert graph_padding(100, []) == 0
