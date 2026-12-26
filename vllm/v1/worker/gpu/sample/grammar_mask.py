# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _count(value):
    n = 0
    value = np.uint64(value)
    while value:
        value &= value - np.uint64(1)
        n += 1
    return n


@njit(cache=True)
def classify_masks(
    words, mapping, padding, limit, ws_indices, ws_bits, start, stop_at_sparse
):
    """Return sparse and factored counts and the next row to scan."""
    sparse = factored = 0
    n = len(words) if mapping is None else len(mapping)
    for row in range(start, n):
        i = row if mapping is None else mapping[row]
        if i < 0:
            continue
        if i >= len(words):
            raise IndexError("Invalid grammar mask row")
        count = 0
        for j in range(words.shape[1]):
            word = words[i, j]
            count += _count(word)
        if padding:
            count -= _count(words[i, -1] >> np.uint64(words.itemsize * 8 - padding))
        if 0 < count <= limit:
            sparse += 1
        elif count > limit and ws_indices is not None:
            for j in range(len(ws_indices)):
                count -= _count(words[i, ws_indices[j]] & ws_bits[j])
            if count <= limit:
                factored += 1
        if stop_at_sparse and (sparse or factored):
            return sparse + factored, factored, row + 1
    return sparse + factored, factored, n
