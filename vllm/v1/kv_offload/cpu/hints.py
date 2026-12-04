# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

from vllm.logger import init_logger
from vllm.v1.kv_hints import KvHintsEnvelope

logger = init_logger(__name__)

KV_HINTS_PROTOCOL_VERSION = "0.1"
SUPPORTED_ACTION_MAJOR_VERSION = "1"
RETAIN_ACTION_TYPE = "cpu.retain"
RELEASE_ACTION_TYPE = "cpu.release"

DEFAULT_RETENTION_TTL_S = 300.0
MAX_RETENTION_TTL_S = 3600.0
MAX_LEASE_ID_LEN = 256


def parse_cpu_actions(
    envelope: KvHintsEnvelope,
) -> tuple[list[str], dict[str, float]]:
    """Parse the `cpu.retain` and `cpu.release` actions of an envelope.

    Returns the lease ids to release and the retains as lease_id -> ttl_s.
    A release drops earlier retains of its lease; invalid actions are skipped.
    """
    releases: list[str] = []
    retains: dict[str, float] = {}
    if envelope.protocol_version != KV_HINTS_PROTOCOL_VERSION:
        logger.debug("Ignoring KV hints with an unsupported protocol version")
        return releases, retains
    action_ids: set[str] = set()
    for action in envelope.actions:
        action_type = action.action_type
        if not action_type.startswith("cpu."):
            continue
        if action_type not in (RETAIN_ACTION_TYPE, RELEASE_ACTION_TYPE):
            logger.debug("Ignoring unknown KV hint action %s", action_type)
            continue
        if action.action_version.split(".")[0] != SUPPORTED_ACTION_MAJOR_VERSION:
            logger.debug("Ignoring %s with an unsupported version", action_type)
            continue
        if action.action_id in action_ids:
            logger.debug("Ignoring %s with a duplicate action_id", action_type)
            continue
        action_ids.add(action.action_id)
        lease_id = action.payload.get("lease_id")
        if not isinstance(lease_id, str) or not 0 < len(lease_id) <= MAX_LEASE_ID_LEN:
            logger.debug("Rejecting %s with an invalid lease_id", action_type)
            continue
        if action_type == RELEASE_ACTION_TYPE:
            retains.pop(lease_id, None)
            releases.append(lease_id)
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
        retains[lease_id] = max(ttl_s, retains.get(lease_id, 0.0))
    return releases, retains
