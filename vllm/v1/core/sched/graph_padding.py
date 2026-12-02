# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How many tokens a step can add before its CUDA graph pads it."""

import bisect
from collections.abc import Sequence


def graph_padding(num_tokens: int, graph_sizes: Sequence[int]) -> int:
    """Padding tokens of a step that runs a token-keyed CUDA graph.

    The model runner runs a step that is not a uniform decode batch with the
    smallest captured graph of at least `num_tokens` tokens (sorted
    `graph_sizes`) and computes the difference as padding. 0 when the step fits
    a graph exactly or is larger than every graph (it then runs eagerly).
    """
    i = bisect.bisect_left(graph_sizes, num_tokens)
    if num_tokens <= 0 or i == len(graph_sizes):
        return 0
    return graph_sizes[i] - num_tokens
