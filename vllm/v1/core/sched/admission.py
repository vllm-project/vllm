# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator


class AdmissionPolicy:
    """Leave room for running requests when admitting a new sequence."""

    STATE_HEADROOM_TOKENS = 16

    def __init__(self, watermark_slabs: int) -> None:
        self.watermark_slabs = watermark_slabs

    def get_margin(
        self, coordinator: "KVCacheCoordinator", request_id: str, has_running: bool
    ) -> int:
        if not has_running:
            return 0
        return self.watermark_slabs + coordinator.get_num_state_headroom_slabs(
            request_id, self.STATE_HEADROOM_TOKENS
        )
