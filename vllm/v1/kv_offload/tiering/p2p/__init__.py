# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import envs

# Default per-peer NIXL descriptor budget: each registered block holds a native
# descriptor for the peer session's lifetime while still allowing unequal
# CPU-tier sizes within this cap.
MAX_PEER_BLOCKS = 1_000_000


def get_max_peer_blocks() -> int:
    """Return the configured per-peer NIXL block descriptor budget (>= 1)."""
    limit = envs.VLLM_P2P_MAX_PEER_BLOCKS
    if type(limit) is not int or limit < 1:
        raise ValueError(
            f"VLLM_P2P_MAX_PEER_BLOCKS: got {limit!r}, expected integer >= 1"
        )
    return limit
