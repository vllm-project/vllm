# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Select a tuned schedule from the token count and local expert geometry."""

from bisect import bisect_left

from .common import BUCKET_ENDS, EP_SIZES, MAX_TOKENS, Geometry
from .config import Direct, Grouped
from .schedules import SCHEDULES

# Sharding changes local worklist bounds but preserves both projection widths.
_LOCAL_SCHEDULES = {
    (h, i, e // size, k): plans
    for (h, i, e, k), plans in SCHEDULES.items()
    for size in (1, *EP_SIZES)
}
assert len(_LOCAL_SCHEDULES) == len(SCHEDULES) * (1 + len(EP_SIZES))


def select(tokens: int, geometry: Geometry) -> Direct | Grouped:
    """Select the nearest power of two in log space without reading device data."""
    if not 1 <= tokens <= MAX_TOKENS:
        raise ValueError(f"Expected a nonempty chunk of at most {MAX_TOKENS} rows")
    return _LOCAL_SCHEDULES[geometry][bisect_left(BUCKET_ENDS, tokens)]
