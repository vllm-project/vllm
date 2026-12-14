# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SlabDemand:
    """What admitting a request asks of the free slabs, in slab counts."""

    # Slabs the step takes where the groups prefer to put its blocks, and the
    # slabs reserved for in-flight loads.
    step: int
    # Slabs the whole sequence takes, when it must fit before it starts.
    full: int | None
    # Slabs running requests' prefix-cached states take to keep growing.
    headroom: int


class AdmissionPolicy:
    """Decide whether a waiting request starts now. It weighs slab counts only,
    never which blocks an allocation would pick."""

    def __init__(self, watermark_slabs: int) -> None:
        self.watermark_slabs = watermark_slabs

    def admit(
        self, demand: SlabDemand, num_free_slabs: int, has_running: bool
    ) -> int | None:
        """Return the free slabs to leave running requests, or None to wait.

        A request that needs a margin left starts only once its step fits where
        the groups prefer to put it: squeezing it into slabs other requests hold
        would evict their cached blocks.
        """
        margin = self.watermark_slabs + demand.headroom if has_running else 0
        if demand.full is not None and demand.full + margin > num_free_slabs:
            return None
        if margin and demand.step + margin > num_free_slabs:
            return None
        return margin
