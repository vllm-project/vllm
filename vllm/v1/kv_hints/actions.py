# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Payload schemas of native `vllm.*` KV hint actions."""

from typing import Annotated, Literal

import msgspec

from vllm.v1.kv_hints.primitives import (
    ApplyAt,
    Blocks,
    Location,
    names_existing_blocks,
)

_SECONDS_PER_TTL_UNIT = {"sec": 1.0, "ms": 1e-3, "us": 1e-6}


class SetPriority(  # type: ignore[call-arg]
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    """`vllm.set_priority`: set or release an eviction priority on cached copies.

    Copies without a priority are evicted first, in the policy's own order.
    Copies with a priority are evicted after them, lowest priority first, and
    the policy's own order breaks ties. The executor decides which earlier
    priorities a hint can change or release, for example by session ID.
    """

    apply_at: ApplyAt
    blocks: Blocks
    location: Location
    # 1..100 sets a priority; 0 releases it.
    priority: Annotated[int, msgspec.Meta(ge=0, le=100)]
    ttl_unit: Literal["sec", "ms", "us"]
    ttl_value: Annotated[int, msgspec.Meta(ge=1)]

    def __post_init__(self) -> None:
        if self.apply_at == "admission" and not names_existing_blocks(self.blocks):
            raise ValueError(
                "token_range and output_tokens name blocks that the request "
                "creates, so they need apply_at: completion"
            )

    @property
    def ttl_seconds(self) -> float:
        return self.ttl_value * _SECONDS_PER_TTL_UNIT[self.ttl_unit]
