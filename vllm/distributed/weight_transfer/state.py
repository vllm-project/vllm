# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What weight update sessions have left a model's weights in."""

import enum
from collections.abc import Iterable


class WeightUpdateState(enum.StrEnum):
    """The weights of a model after its weight update sessions.

    Members are ordered from best to worst, and an engine reports the worst
    state of its workers.
    """

    COMMITTED = "committed"
    """No update is open or has failed since the last one finished."""

    INCOMPLETE = "incomplete"
    """An update is open, so some weights may be overwritten. The model must
    not serve until it finishes. Also reported once an update has finished
    and until its version is committed, while the reported version still
    names the old weights."""

    POISONED = "poisoned"
    """An update failed, so some weights may be overwritten. The model must
    not serve until the process restarts or a new full update finishes, which
    may not repair every failure. When the KV cache lent to an update was
    changed and not restored, only a restart clears it."""

    @classmethod
    def worst(cls, states: Iterable[str]) -> "WeightUpdateState":
        """The worst of `states`, or `COMMITTED` when there are none."""
        order = list(cls)
        return max(map(cls, states), key=order.index, default=cls.COMMITTED)
