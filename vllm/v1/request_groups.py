# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ordered admission of independent generations in one EngineCore."""

import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import msgspec

from vllm.exceptions import VLLMValidationError


def _check_epoch(epoch: int) -> None:
    if type(epoch) is not int or not 0 <= epoch < 2**63:
        raise VLLMValidationError("epoch must be a non-negative int64")


class RequestGroup(msgspec.Struct, frozen=True):
    """A server-issued group ID and the caller's observation epoch."""

    id: str
    epoch: int

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not 0 < len(self.id) <= 128:
            raise VLLMValidationError("invalid request group ID")
        _check_epoch(self.epoch)


def validate_group_control(
    epoch: int, group_id: str | None, max_inflight: int | None, close: bool
) -> None:
    _check_epoch(epoch)
    if type(close) is not bool:
        raise VLLMValidationError("close must be a boolean")
    if group_id is not None:
        if not isinstance(group_id, str) or not 0 < len(group_id) <= 128:
            raise VLLMValidationError("invalid request group ID")
        if max_inflight is not None:
            raise VLLMValidationError("max_inflight is set only at group creation")
    elif close:
        raise VLLMValidationError("close requires a group ID")
    elif max_inflight is not None and (
        type(max_inflight) is not int or not 1 <= max_inflight <= 16
    ):
        raise VLLMValidationError("max_inflight must be an integer in [1, 16]")


@dataclass(slots=True)
class GroupState:
    epoch: int
    max_inflight: int
    idle_since: float
    members: dict[str, None] = field(default_factory=dict)

    def finish(self, request_id: str) -> None:
        self.members.pop(request_id, None)
        if not self.members:
            self.idle_since = time.monotonic()

    def retire(self) -> list[str]:
        victims = list(self.members)
        self.members.clear()
        return victims


class RequestGroupTable:
    """Only the engine loop mutates this table, including during a model step."""

    def __init__(self, max_groups: int = 4096, idle_ttl_s: float = 60.0):
        self.groups: dict[str, GroupState] = {}
        self.max_groups = max_groups
        self.idle_ttl_s = idle_ttl_s

    def _lookup(self, group_id: str, now: float) -> GroupState:
        group = self.groups.get(group_id)
        if group is not None:
            if group.members or now - group.idle_since < self.idle_ttl_s:
                return group
            del self.groups[group_id]
        raise VLLMValidationError("unknown or expired request group")

    def advance(
        self,
        epoch: int,
        group_id: str | None = None,
        max_inflight: int | None = None,
        close: bool = False,
    ) -> tuple[RequestGroup, list[str]]:
        validate_group_control(epoch, group_id, max_inflight, close)
        now = time.monotonic()
        if group_id is None:
            limit = 1 if max_inflight is None else max_inflight
            if len(self.groups) >= self.max_groups:
                self.groups = {
                    k: g
                    for k, g in self.groups.items()
                    if g.members or now - g.idle_since < self.idle_ttl_s
                }
                if len(self.groups) >= self.max_groups:
                    raise VLLMValidationError("request group capacity exhausted")
            group_id = secrets.token_hex(16)
            self.groups[group_id] = GroupState(epoch, limit, now)
            return RequestGroup(group_id, epoch), []

        group = self._lookup(group_id, now)
        group.idle_since = now
        if close:
            del self.groups[group_id]
            return RequestGroup(group_id, group.epoch), group.retire()
        if epoch <= group.epoch:
            return RequestGroup(group_id, group.epoch), []
        group.epoch = epoch
        return RequestGroup(group_id, epoch), group.retire()

    def admit(
        self, ref: RequestGroup, request_id: str, enqueue: Callable[[], None]
    ) -> tuple[GroupState, list[str]]:
        group = self._lookup(ref.id, time.monotonic())
        if ref.epoch < group.epoch:
            raise VLLMValidationError("stale request group epoch")
        if request_id in group.members:
            raise VLLMValidationError("duplicate group request ID")

        # A rejected replacement must leave the floor and live requests intact.
        enqueue()
        victims = []
        if ref.epoch > group.epoch:
            group.epoch = ref.epoch
            victims = group.retire()
        elif len(group.members) == group.max_inflight:
            oldest = next(iter(group.members))
            del group.members[oldest]
            victims = [oldest]
        group.members[request_id] = None
        return group, victims
