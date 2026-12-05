# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Payload schemas of native `vllm.*` KV hint actions."""

from typing import Annotated, Any, Literal

import msgspec

from vllm.v1.kv_hints.fields import ApplyAt, BlockHashes, Blocks, Location


class SetPriority(  # type: ignore[call-arg]
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    """`vllm.set_priority`: set an eviction priority on cached copies.

    Copies without a priority are evicted first, in the policy's own order.
    Copies with a priority are evicted after them, lowest priority first, and
    the policy's own order breaks ties. A priority ends when its TTL ends or
    when `vllm.clear_priority` clears it. The executor decides which earlier
    priorities a hint can change or clear, for example by session ID.
    """

    apply_at: ApplyAt
    blocks: Blocks
    location: Location
    ttl_unit: Literal["sec", "ms", "us"]
    ttl_value: Annotated[int, msgspec.Meta(ge=1)]
    # 1..100; a higher priority is evicted later.
    priority: Annotated[int, msgspec.Meta(ge=1, le=100)] = 1
    # Options for the executor, such as a hard pin. The executor decides what
    # they mean.
    extra_args: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.apply_at == "admission" and not isinstance(self.blocks, BlockHashes):
            raise ValueError(
                "token_range and output_tokens name blocks that the request "
                "creates, so they need apply_at: completion"
            )


class ClearPriority(  # type: ignore[call-arg]
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    """`vllm.clear_priority`: clear an eviction priority on cached copies.

    The named copies return to the normal eviction policy once no priority
    remains on them. The executor decides which earlier priorities a hint can
    clear, for example by session ID.
    """

    apply_at: ApplyAt
    blocks: Blocks
    location: Location
    # Options for the executor. The executor decides what they mean.
    extra_args: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.apply_at == "admission" and not isinstance(self.blocks, BlockHashes):
            raise ValueError(
                "token_range and output_tokens name blocks that the request "
                "creates, so they need apply_at: completion"
            )


class Invalidate(  # type: ignore[call-arg]
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    """`vllm.invalidate`: remove blocks from the prefix cache.

    The named blocks are no longer cache hits. A running request that holds a
    block keeps using it.
    """

    apply_at: ApplyAt
    blocks: Blocks
    location: Location

    def __post_init__(self) -> None:
        if self.apply_at == "admission" and not isinstance(self.blocks, BlockHashes):
            raise ValueError(
                "token_range and output_tokens name blocks that the request "
                "creates, so they need apply_at: completion"
            )
