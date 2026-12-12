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

DEFAULT_RETENTION_TTL_S = 300.0
MAX_RETENTION_TTL_S = 3600.0
MAX_LEASE_ID_LEN = 256

# Outcomes of `vllm:kv_offload_hint_keys`.
OUTCOME_APPLIED = "applied"
OUTCOME_SKIPPED = "skipped"


@dataclass(slots=True)
class CPUActions:
    releases: list[str] = field(default_factory=list)
    # Leases whose keys are dropped from the cache, besides being released.
    invalidations: list[str] = field(default_factory=list)
    # lease_id -> ttl_s, granted when the request finishes.
    retains: dict[str, float] = field(default_factory=dict)
    # Whether the keys the request stored are dropped when it finishes.
    invalidate_request: bool = False


def parse_cpu_actions(envelope: KvHintsEnvelope, session_id: str | None) -> CPUActions:
    """Parse the `cpu.*` actions of an envelope; invalid actions are skipped.

    A `cpu.retain` or `cpu.release` without a `lease_id` in its payload falls
    back to `session_id`, and is skipped when neither names a lease. An
    invalidate still needs an explicit `lease_id` or `scope`. A release or
    invalidate drops earlier retains of its lease.
    """
    actions = CPUActions()
    if envelope.protocol_version != KV_HINTS_PROTOCOL_VERSION:
        logger.debug("Ignoring KV hints with an unsupported protocol version")
        return actions
    action_ids: set[str] = set()
    for action in envelope.actions:
        action_type = action.action_type
        if not action_type.startswith("cpu."):
            continue
        if action_type not in (
            RETAIN_ACTION_TYPE,
            RELEASE_ACTION_TYPE,
            INVALIDATE_ACTION_TYPE,
        ):
            logger.debug("Ignoring unknown KV hint action %s", action_type)
            continue
        if action.action_version.split(".")[0] != SUPPORTED_ACTION_MAJOR_VERSION:
            logger.debug("Ignoring %s with an unsupported version", action_type)
            continue
        if action.action_id in action_ids:
            logger.debug("Ignoring %s with a duplicate action_id", action_type)
            continue
        action_ids.add(action.action_id)
        if action_type == INVALIDATE_ACTION_TYPE and "scope" in action.payload:
            if action.payload["scope"] != "request" or "lease_id" in action.payload:
                logger.debug("Rejecting %s with an invalid scope", action_type)
                continue
            actions.invalidate_request = True
            continue
        lease_id = action.payload.get("lease_id")
        if lease_id is None and action_type != INVALIDATE_ACTION_TYPE:
            lease_id = session_id
        if not isinstance(lease_id, str) or not 0 < len(lease_id) <= MAX_LEASE_ID_LEN:
            logger.debug("Rejecting %s without a valid lease_id", action_type)
            continue
        if action_type == RELEASE_ACTION_TYPE:
            actions.retains.pop(lease_id, None)
            actions.releases.append(lease_id)
            continue
        if action_type == INVALIDATE_ACTION_TYPE:
            actions.retains.pop(lease_id, None)
            actions.invalidations.append(lease_id)
            continue
        ttl_s = action.payload.get("ttl_s")
        if ttl_s is None:
            ttl_s = DEFAULT_RETENTION_TTL_S
        if (
            isinstance(ttl_s, bool)
            or not isinstance(ttl_s, (int, float))
            or not 0 < ttl_s < math.inf
        ):
            logger.debug("Rejecting %s with an invalid ttl_s", action_type)
            continue
        ttl_s = float(min(ttl_s, MAX_RETENTION_TTL_S))
        # Keep the longest TTL, as a refresh never shortens a lease.
        actions.retains[lease_id] = max(ttl_s, actions.retains.get(lease_id, 0.0))
    return actions
