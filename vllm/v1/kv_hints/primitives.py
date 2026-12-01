# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Building blocks that every native KV hint payload uses."""

from typing import Annotated, Literal, TypeAlias

import msgspec

# When a hint applies: as the carrying request enters the scheduler, or when it
# completes successfully.
ApplyAt: TypeAlias = Literal["admission", "completion"]

# The full medium vocabulary. A valid medium that has no executor in this engine
# is reported as unsupported, not rejected.
Location: TypeAlias = Literal["GPU", "CPU", "STORAGE"]

_BLOCK_HASH_LIMIT = 1 << 64


class TokenRange(  # type: ignore[call-arg]
    msgspec.Struct,
    frozen=True,
    forbid_unknown_fields=True,
    tag_field="type",
    tag="token_range",
):
    """Tokens `[start, end)` of the carrying request. `end=None` runs to the end
    of the sequence, generated tokens included."""

    start: Annotated[int, msgspec.Meta(ge=0)]
    end: int | None = None

    def __post_init__(self) -> None:
        if self.end is not None and self.end <= self.start:
            raise ValueError("end must be greater than start")


class OutputTokens(  # type: ignore[call-arg]
    msgspec.Struct,
    frozen=True,
    forbid_unknown_fields=True,
    tag_field="type",
    tag="output_tokens",
):
    """The full blocks of tokens that the carrying request generates."""


class BlockHashes(  # type: ignore[call-arg]
    msgspec.Struct,
    frozen=True,
    forbid_unknown_fields=True,
    tag_field="type",
    tag="block_hashes",
):
    """Cached blocks named by the unsigned 64-bit hashes of KV events."""

    block_hashes: Annotated[
        list[Annotated[int, msgspec.Meta(ge=0)]], msgspec.Meta(min_length=1)
    ]

    def __post_init__(self) -> None:
        # msgspec bounds must fit in int64, so check the uint64 limit here.
        if any(block_hash >= _BLOCK_HASH_LIMIT for block_hash in self.block_hashes):
            raise ValueError("block_hashes must be unsigned 64-bit integers")


Blocks: TypeAlias = TokenRange | OutputTokens | BlockHashes


def names_existing_blocks(blocks: Blocks) -> bool:
    """Whether `blocks` can name blocks before the carrying request creates any.

    Token ranges and output tokens are relative to the carrying request, so they
    resolve only once its blocks exist, at completion."""
    return isinstance(blocks, BlockHashes)
