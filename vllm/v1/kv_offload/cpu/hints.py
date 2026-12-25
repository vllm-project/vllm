# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from dataclasses import dataclass, field

from vllm.logger import init_logger
from vllm.v1.kv_hints import KvHintsEnvelope

logger = init_logger(__name__)

KV_HINTS_PROTOCOL_VERSION = "0.1"
SUPPORTED_ACTION_MAJOR_VERSION = "1"
RETAIN_ACTION_TYPE = "cpu.retain"
RELEASE_ACTION_TYPE = "cpu.release"
INVALIDATE_ACTION_TYPE = "cpu.invalidate"
PREFETCH_ACTION_TYPE = "cpu.prefetch"

DEFAULT_RETENTION_TTL_S = 300.0
MAX_RETENTION_TTL_S = 3600.0
MAX_LEASE_ID_LEN = 256
MAX_PREFETCH_ACTIONS = 4
MAX_PREFETCH_HASHES = 1024

# Outcomes of `vllm:kv_offload_hint_actions`.
OUTCOME_APPLIED = "applied"
OUTCOME_IGNORED = "ignored"
OUTCOME_REJECTED = "rejected"

# Label of an action type this tier does not know. Caller-provided text never
# becomes a metric label.
UNKNOWN_ACTION_TYPE = "cpu.unknown"

_KNOWN_ACTION_TYPES = frozenset(
    {
        RETAIN_ACTION_TYPE,
        RELEASE_ACTION_TYPE,
        INVALIDATE_ACTION_TYPE,
        PREFETCH_ACTION_TYPE,
    }
)


def _outcome_action_type(action_type: str) -> str:
    """Return the bounded `action_type` label of an action."""
    return action_type if action_type in _KNOWN_ACTION_TYPES else UNKNOWN_ACTION_TYPE


@dataclass(slots=True)
class CPUActions:
    releases: list[str] = field(default_factory=list)
    # Leases whose keys are dropped from the cache, besides being released.
    invalidations: list[str] = field(default_factory=list)
    # lease_id -> ttl_s, granted when the request finishes.
    retains: dict[str, float] = field(default_factory=dict)
    # Whether the keys the request stored are dropped when it finishes.
    invalidate_request: bool = False
    # Block hashes named by `cpu.prefetch` actions, in action order.
    prefetches: list[tuple[bytes, ...]] = field(default_factory=list)
    # (action_type, outcome) -> count.
    outcomes: dict[tuple[str, str], int] = field(default_factory=dict)

    def record(self, action_type: str, outcome: str) -> None:
        key = (_outcome_action_type(action_type), outcome)
        self.outcomes[key] = self.outcomes.get(key, 0) + 1


def _parse_prefetch_hashes(block_hashes: list[str]) -> tuple[bytes, ...] | None:
    """Return the decoded block hashes, or None if any is not hex."""
    try:
        return tuple(bytes.fromhex(entry) for entry in block_hashes)
    except ValueError:
        return None


def parse_cpu_actions(
    envelope: KvHintsEnvelope,
    session_id: str | None,
    default_ttl_s: float = DEFAULT_RETENTION_TTL_S,
    *,
    max_prefetch_actions: int = MAX_PREFETCH_ACTIONS,
    max_prefetch_hashes: int = MAX_PREFETCH_HASHES,
) -> CPUActions:
    """Parse the `cpu.*` actions of an envelope; invalid actions are skipped.

    A `cpu.retain` or `cpu.release` without a `lease_id` in its payload falls
    back to `session_id`, and is skipped when neither names a lease. A
    `cpu.retain` without `ttl_s` gets `default_ttl_s`. An invalidate still
    needs an explicit `lease_id` or `scope`. A `cpu.prefetch` needs a
    non-empty `block_hashes` list of hex strings; a valid one is decoded but
    not counted as applied, since only a tiering manager promotes. At most
    `max_prefetch_actions` prefetches are decoded, each using only its first
    `max_prefetch_hashes` hashes; later actions are ignored and later hashes
    are cut without decoding them. A release or invalidate drops earlier
    retains of its lease.
    """
    actions = CPUActions()
    if envelope.protocol_version != KV_HINTS_PROTOCOL_VERSION:
        logger.debug("Ignoring KV hints with an unsupported protocol version")
        for action in envelope.actions:
            if action.action_type.startswith("cpu."):
                actions.record(action.action_type, OUTCOME_IGNORED)
        return actions
    action_ids: set[str] = set()
    num_prefetch_actions = 0
    for action in envelope.actions:
        action_type = action.action_type
        if not action_type.startswith("cpu."):
            continue
        if action_type not in _KNOWN_ACTION_TYPES:
            logger.debug("Ignoring unknown KV hint action %s", action_type)
            actions.record(action_type, OUTCOME_IGNORED)
            continue
        if action.action_version.split(".")[0] != SUPPORTED_ACTION_MAJOR_VERSION:
            logger.debug("Ignoring %s with an unsupported version", action_type)
            actions.record(action_type, OUTCOME_IGNORED)
            continue
        if action.action_id in action_ids:
            logger.debug("Ignoring %s with a duplicate action_id", action_type)
            actions.record(action_type, OUTCOME_IGNORED)
            continue
        action_ids.add(action.action_id)
        if action_type == PREFETCH_ACTION_TYPE:
            num_prefetch_actions += 1
            if num_prefetch_actions > max_prefetch_actions:
                logger.debug(
                    "Ignoring %s beyond the %d-action cap",
                    action_type,
                    max_prefetch_actions,
                )
                actions.record(action_type, OUTCOME_IGNORED)
                continue
            block_hashes = action.payload.get("block_hashes")
            if not isinstance(block_hashes, list) or not block_hashes:
                logger.debug("Rejecting %s without valid block_hashes", action_type)
                actions.record(action_type, OUTCOME_REJECTED)
                continue
            if len(block_hashes) > max_prefetch_hashes:
                logger.debug(
                    "Cutting %s to its first %d block_hashes",
                    action_type,
                    max_prefetch_hashes,
                )
                block_hashes = block_hashes[:max_prefetch_hashes]
            if not all(isinstance(entry, str) for entry in block_hashes):
                logger.debug("Rejecting %s without valid block_hashes", action_type)
                actions.record(action_type, OUTCOME_REJECTED)
                continue
            decoded = _parse_prefetch_hashes(block_hashes)
            if decoded is None:
                logger.debug("Rejecting %s without valid block_hashes", action_type)
                actions.record(action_type, OUTCOME_REJECTED)
                continue
            # Applied is counted where a manager acts on the hint; the CPU
            # tier never promotes, so it records only rejections here.
            actions.prefetches.append(decoded)
            continue
        if action_type == INVALIDATE_ACTION_TYPE and "scope" in action.payload:
            if action.payload["scope"] != "request" or "lease_id" in action.payload:
                logger.debug("Rejecting %s with an invalid scope", action_type)
                actions.record(action_type, OUTCOME_REJECTED)
                continue
            actions.invalidate_request = True
            actions.record(action_type, OUTCOME_APPLIED)
            continue
        lease_id = action.payload.get("lease_id")
        if lease_id is None and action_type != INVALIDATE_ACTION_TYPE:
            lease_id = session_id
        if not isinstance(lease_id, str) or not 0 < len(lease_id) <= MAX_LEASE_ID_LEN:
            logger.debug("Rejecting %s without a valid lease_id", action_type)
            actions.record(action_type, OUTCOME_REJECTED)
            continue
        if action_type == RELEASE_ACTION_TYPE:
            actions.retains.pop(lease_id, None)
            actions.releases.append(lease_id)
            actions.record(action_type, OUTCOME_APPLIED)
            continue
        if action_type == INVALIDATE_ACTION_TYPE:
            actions.retains.pop(lease_id, None)
            actions.invalidations.append(lease_id)
            actions.record(action_type, OUTCOME_APPLIED)
            continue
        ttl_s = action.payload.get("ttl_s")
        if ttl_s is None:
            ttl_s = default_ttl_s
        if (
            isinstance(ttl_s, bool)
            or not isinstance(ttl_s, (int, float))
            or not 0 < ttl_s < math.inf
        ):
            logger.debug("Rejecting %s with an invalid ttl_s", action_type)
            actions.record(action_type, OUTCOME_REJECTED)
            continue
        ttl_s = float(min(ttl_s, MAX_RETENTION_TTL_S))
        # Keep the longest TTL, as a refresh never shortens a lease.
        actions.retains[lease_id] = max(ttl_s, actions.retains.get(lease_id, 0.0))
        actions.record(action_type, OUTCOME_APPLIED)
    return actions
