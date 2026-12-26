# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ReplaySSM decode inputs shared by Mamba2 and GDN."""

import math
from typing import NamedTuple, Protocol, Self

import torch

from vllm.config.cache import CacheConfig


class ReplaySSMWorkspace(Protocol):
    """Builder-owned storage with address-stable batch views."""

    def for_batch(self, size: int) -> Self: ...


class ReplayDecodePlan(NamedTuple):
    write_pos: torch.Tensor
    is_flush: torch.Tensor
    seq_lens: torch.Tensor | None
    align_block_size: int

    @classmethod
    def for_batch(
        cls,
        write_pos: torch.Tensor,
        is_flush: torch.Tensor,
        *,
        size: int,
        seq_lens: torch.Tensor,
        num_reqs: int,
        cache_config: CacheConfig,
        block_size: int,
    ) -> Self:
        """Bind output views and optional prefix alignment for this batch."""
        align = cache_config.enable_prefix_caching
        return cls(
            write_pos[:size],
            is_flush[:size],
            seq_lens[:num_reqs] if align else None,
            get_replayssm_align_block_size(cache_config, block_size) if align else 0,
        )


class TrackerReplayState(NamedTuple):
    ring_start: torch.Tensor
    num_committed: torch.Tensor


class CursorReplayState(NamedTuple):
    ring_pos: torch.Tensor


def get_replayssm_align_block_size(cache_config: CacheConfig, block_size: int) -> int:
    """`plan_replayssm_decode` alignment for a Mamba group with prefix caching.

    A prefix-cache hit may resume a request at any prefix match unit inside a
    Mamba block, as a one-token decode in a copied block whose ring counter
    belongs to another request. Restarting the ring on every unit makes that
    step start from the exact cached state; with a unit that is a multiple of
    the ring length this adds no flushes.
    """
    if cache_config.prefix_match_unit is None:
        return block_size
    return math.gcd(block_size, cache_config.prefix_match_unit)
