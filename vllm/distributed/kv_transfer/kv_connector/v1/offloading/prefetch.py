# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefetch hints: warm the primary tier with offloaded KV before its request.

A prefetch hint names block hashes whose KV already lives in an offloading tier.
The connector commits the keys those hashes name to the tiering manager under a
context of its own, so the manager promotes secondary-tier chunks into the
primary tier while the request that will hit them is still on its way. That
request then finds them resident and loads them through the ordinary load path.

Only the arithmetic lives here so it can be tested without an engine: which
offload keys a hint names, and where each chunk ends.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from vllm.logger import init_logger
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key

logger = init_logger(__name__)

PREFETCH_ACTION_TYPE = "cpu.prefetch"
"""Action type of a prefetch hint. Payload is {"block_hashes": [<hex>, ...]}."""

PREFETCH_ACTION_VERSION = "1.0"

PREFETCH_REQ_ID = "cpu-prefetch"
"""Prefix of the request id a prefetch hint runs under.

Each hint gets its own `<PREFETCH_REQ_ID>-<n>` so that its lookup references
die with it: a tier records the asking request id against every key it probes
and only releases it in `on_request_finished()`. A shared id would let the
first hint to settle drop the probes of every hint still in flight, and a
hint that never finished would leave its verdicts -- a miss included -- on
those keys for good.
"""


@dataclass(slots=True, frozen=True)
class PrefetchPlan:
    """What a hint asks for, in the terms a manager commit needs."""

    block_hashes: tuple[bytes, ...]
    """Hashes the plan was built from, in token order."""

    tokens_per_hash: int

    hashes_per_chunk: dict[int, int]
    """Chunk stride of each KV cache group."""

    num_hashes: int
    """Length of the prefix every group has whole chunks for."""

    keys_by_group: dict[int, tuple[OffloadKey, ...]]
    """Offload key of each chunk, per KV cache group."""

    positions_by_group: dict[int, tuple[int, ...]]
    """End-token position of each key, parallel to `keys_by_group`."""

    def commits(self) -> tuple[tuple[OffloadKey, ...], tuple[int, ...]]:
        """Every group's keys and positions, as a `commit_hits()` call takes them."""
        keys = tuple(
            key for group_keys in self.keys_by_group.values() for key in group_keys
        )
        positions = tuple(
            position
            for group_positions in self.positions_by_group.values()
            for position in group_positions
        )
        return keys, positions


@dataclass(slots=True)
class PrefetchHint:
    """Scheduler-side state of one open hint."""

    plan: PrefetchPlan
    req_context: ReqContext
    """The context its keys were committed under, needed to finish it."""


def decode_prefetch_hashes(
    envelope: KvHintsEnvelope | None,
) -> tuple[bytes, ...]:
    """Block hashes named by a prefetch action of this envelope.

    Returns an empty tuple when the envelope carries no prefetch action, which
    is the common case: hints are usually for the request itself.
    """
    if not isinstance(envelope, KvHintsEnvelope):
        return ()
    for action in envelope.actions:
        if action.action_type != PREFETCH_ACTION_TYPE:
            continue
        if action.action_version != PREFETCH_ACTION_VERSION:
            logger.warning_once(
                "Ignoring prefetch hint with unsupported action_version %s",
                action.action_version,
            )
            continue
        raw = action.payload.get("block_hashes")
        if not isinstance(raw, list) or not raw:
            logger.warning_once("Ignoring prefetch hint without block_hashes")
            continue
        try:
            return tuple(bytes.fromhex(str(entry)) for entry in raw)
        except ValueError:
            logger.warning_once("Ignoring prefetch hint with a malformed hash")
    return ()


def plan_prefetch(
    block_hashes: tuple[bytes, ...],
    *,
    tokens_per_hash: int,
    hashes_per_chunk: Mapping[int, int],
) -> PrefetchPlan | None:
    """Turn per-hash block hashes into a prefix every group can key, or None.

    A chunk is keyed by the hash of its last block, so a group with a stride of
    `stride` names hashes `stride-1`, `2*stride-1`, ... A trailing partial
    chunk, if any, is dropped: its KV was never keyed and can never be a hit.
    Groups with different strides share the longest prefix they both cover.
    """
    if not block_hashes or tokens_per_hash <= 0 or not hashes_per_chunk:
        return None
    if any(stride <= 0 for stride in hashes_per_chunk.values()):
        return None
    num_hashes = min(
        len(block_hashes) // stride * stride for stride in hashes_per_chunk.values()
    )
    if num_hashes <= 0:
        return None
    kept = block_hashes[:num_hashes]
    keys_by_group: dict[int, tuple[OffloadKey, ...]] = {}
    positions_by_group: dict[int, tuple[int, ...]] = {}
    for group_idx, stride in hashes_per_chunk.items():
        ends = range(stride, num_hashes + 1, stride)
        keys_by_group[group_idx] = tuple(
            make_offload_key(kept[end - 1], group_idx) for end in ends
        )
        positions_by_group[group_idx] = tuple(end * tokens_per_hash for end in ends)
    return PrefetchPlan(
        block_hashes=kept,
        tokens_per_hash=tokens_per_hash,
        hashes_per_chunk=dict(hashes_per_chunk),
        num_hashes=num_hashes,
        keys_by_group=keys_by_group,
        positions_by_group=positions_by_group,
    )


def truncate_plan(plan: PrefetchPlan, num_hashes: int) -> PrefetchPlan | None:
    """Keep the chunks of `plan` that end within its leading `num_hashes` hashes.

    Used once lookups have shown how far the tiers can serve: only a contiguous
    prefix can be committed, so the rest is dropped.
    """
    if num_hashes <= 0:
        return None
    if num_hashes >= plan.num_hashes:
        return plan
    return plan_prefetch(
        plan.block_hashes[:num_hashes],
        tokens_per_hash=plan.tokens_per_hash,
        hashes_per_chunk=plan.hashes_per_chunk,
    )
