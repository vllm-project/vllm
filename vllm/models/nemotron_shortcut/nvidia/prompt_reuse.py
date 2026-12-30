# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP checkpoint positions in prompt tokens."""


def tail_checkpoint(exact: int, page_size: int, unit: int, lookback: int | None) -> int:
    page = exact // page_size * page_size
    if lookback is None:
        return page
    return max(page, (exact - lookback) // unit * unit)


def checkpoint_position(
    start: int, exact: int, page_size: int, unit: int, lookback: int | None
) -> int:
    """Leave the first chunk and core's non-prompt checkpoints alone."""
    if start <= 0 or exact <= start:
        return exact
    page = exact // page_size * page_size
    if lookback is None:
        return page if start + page_size == page else exact
    tail = tail_checkpoint(exact, page_size, unit, lookback)
    return tail if tail > start else exact
