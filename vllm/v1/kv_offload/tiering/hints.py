# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV hint parsing and store-admission policy for storage secondary tiers."""

from enum import Enum

from vllm.logger import init_logger
from vllm.v1.kv_hints import KvHintsEnvelope

logger = init_logger(__name__)

KV_HINTS_PROTOCOL_VERSION = "0.1"
SUPPORTED_ACTION_MAJOR_VERSION = "1"
STORE_ACTION_VERB = "store"
SKIP_STORE_ACTION_VERB = "skip_store"


class TierStoreAdmission(Enum):
    """Default store-admission policy for a storage secondary tier.

    Configured through the optional `store_admission` key of a secondary tier's
    config:
      - `all` (default): cascade every request unless it carries
        `<tier>.skip_store`.
      - `hint_only`: skip cascading unless the request carries `<tier>.store`.
    """

    ALL = "all"
    HINT_ONLY = "hint_only"

    @classmethod
    def from_config(
        cls, value: "str | TierStoreAdmission | None"
    ) -> "TierStoreAdmission":
        """Parse a configured `store_admission` value, defaulting to `all`."""
        if value is None:
            return cls.ALL
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(
                f"store_admission must be a string, got "
                f"{type(value).__name__}: {value!r}"
            )
        try:
            return cls(value.strip().lower())
        except ValueError:
            valid = ", ".join(m.value for m in cls)
            raise ValueError(
                f"Invalid store_admission {value!r}; expected one of: {valid}"
            ) from None


class TierStoreDecision(Enum):
    """Per-request store preference extracted from `<tier>.*` KV hint actions."""

    DEFAULT = "default"
    STORE = "store"
    SKIP = "skip"


def parse_tier_store_actions(
    envelope: KvHintsEnvelope,
    tier_type: str,
) -> TierStoreDecision:
    """Parse `<tier_type>.store` and `<tier_type>.skip_store` actions.

    Unknown or malformed actions are ignored (fail-open). When an envelope
    contains both `<tier_type>.store` and `<tier_type>.skip_store`,
    `skip_store` takes precedence.
    """
    if envelope.protocol_version != KV_HINTS_PROTOCOL_VERSION:
        logger.debug("Ignoring KV hints with an unsupported protocol version")
        return TierStoreDecision.DEFAULT

    prefix = f"{tier_type}."
    store_action = f"{prefix}{STORE_ACTION_VERB}"
    skip_action = f"{prefix}{SKIP_STORE_ACTION_VERB}"

    decision = TierStoreDecision.DEFAULT
    action_ids: set[str] = set()
    for action in envelope.actions:
        action_type = action.action_type
        if not action_type.startswith(prefix):
            continue
        if action_type not in (store_action, skip_action):
            logger.debug("Ignoring unknown KV hint action %s", action_type)
            continue
        if action.action_version.split(".")[0] != SUPPORTED_ACTION_MAJOR_VERSION:
            logger.debug("Ignoring %s with an unsupported version", action_type)
            continue
        if action.action_id in action_ids:
            logger.debug("Ignoring %s with a duplicate action_id", action_type)
            continue
        action_ids.add(action.action_id)
        if action_type == skip_action:
            decision = TierStoreDecision.SKIP
        elif decision != TierStoreDecision.SKIP:
            decision = TierStoreDecision.STORE
    return decision


def resolve_tier_receives_stores(
    kv_hints: KvHintsEnvelope | None,
    *,
    tier_type: str,
    admission: TierStoreAdmission,
    can_write: bool,
) -> bool:
    """Resolve whether a request cascades primary stores to this tier."""
    if not can_write:
        return False
    decision = (
        parse_tier_store_actions(kv_hints, tier_type)
        if kv_hints is not None
        else TierStoreDecision.DEFAULT
    )
    if decision == TierStoreDecision.SKIP:
        return False
    if decision == TierStoreDecision.STORE:
        return True
    return admission == TierStoreAdmission.ALL
