# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The boundary between core and a P/D handoff connector.

A handoff connector moves a request's prompt KV between this engine and a
peer engine: in, for a request a peer prefilled (`incoming`, then `load`), and
out, for a request this engine prefilled for a peer (`outgoing`). Core reports
when those requests finish (`on_events`). Which prompt tokens are handed off
and which blocks of each KV cache group carry them are decided by core
(`HandoffPlanner`), never by the connector.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RequestInfo:
    request_id: str
    kv_transfer_params: dict[str, Any]


@dataclass(frozen=True, slots=True)
class GroupBlocks:
    """Blocks of a request in one KV cache group: `block_ids[i]` is at
    position `first_block + i` of the request's blocks in the group."""

    group_id: int
    first_block: int
    block_ids: list[int]


@dataclass(frozen=True, slots=True)
class GPUBlocks:
    """A request's blocks, one entry per transfer group
    (`KVCacheConfig.transfer_group_ids`), or none."""

    groups: tuple[GroupBlocks, ...] = ()

    @property
    def block_ids(self) -> tuple[list[int], ...]:
        return tuple(group.block_ids for group in self.groups)

    @property
    def first_blocks(self) -> tuple[int, ...]:
        return tuple(group.first_block for group in self.groups)


@dataclass(frozen=True, slots=True)
class IncomingTransfer:
    """Prompt KV a peer offers for a request."""

    num_tokens: int | None = None
    """Prompt tokens the peer computed, or None if it does not say: it then
    stops where this engine would stop a prefill it hands off."""
    min_tokens: int = 1
    """Load only if this many tokens remain past the local prefix hit."""


@dataclass(frozen=True, slots=True)
class OutgoingTransfer:
    """A finished request's prompt KV, offered to a peer."""

    kv_transfer_params: dict[str, Any] | None = None
    """Returned to the client, which passes them to the peer."""


@dataclass(frozen=True, slots=True)
class RequestFinished:
    """No new transfer starts for the request; one already started may still
    complete."""

    request_id: str


KVEvent = RequestFinished
"""What core reports through `on_events`."""


class HandoffBackend(ABC):
    """Scheduler side of a P/D handoff connector whose transfers
    `HandoffPlanner` plans.

    An internal interface, not a stable API for out-of-tree connectors.

    Core calls these methods on the engine thread; they must return promptly.
    """

    mamba_checkpoint_backoff: bool = False
    """Whether a prefix-cached Mamba model hands off at the last state
    checkpoint instead of the last prompt token (`HandoffPlanner`). The
    connector reads it from its own config; the peer must agree."""

    @abstractmethod
    def incoming(self, request: RequestInfo) -> IncomingTransfer | None:
        """The prompt KV a peer offers for a request that has just arrived,
        read from its kv_transfer_params, or None."""

    @abstractmethod
    def load(self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks) -> None:
        """Receive the offered KV of `num_tokens` prompt tokens, past the
        local prefix hit, into `blocks`.

        Called once per offer. With `num_tokens` 0 there are no blocks:
        nothing is received, and the peer's KV can be released.
        """

    @abstractmethod
    def outgoing(
        self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks
    ) -> OutgoingTransfer | None:
        """Offer the KV of a request's first `num_tokens` tokens, held in
        `blocks`, to a peer, or return None not to.

        Called when the request finishes with its KV complete. Core keeps
        `blocks`, if any, until the connector reports them sent.
        """

    @abstractmethod
    def on_events(self, events: Sequence[KVEvent]) -> None:
        """What happened since the last call. Every request passed to
        `incoming` ends with a `RequestFinished`, after any `load` or
        `outgoing` for it."""


class SupportsHandoffPlanner(ABC):
    """A V1 connector whose P/D handoff side `HandoffPlanner` plans.

    An internal interface, not a stable API for out-of-tree connectors.
    """

    @property
    @abstractmethod
    def handoff_backend(self) -> HandoffBackend | None:
        """The handoff side of this connector's scheduler role, or None.
        Core loads the requests it offers; the connector loads nothing for
        them itself."""
