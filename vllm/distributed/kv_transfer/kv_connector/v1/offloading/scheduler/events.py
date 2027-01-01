# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Self-describing KV cache events for the offloading connector.

The OffloadingManager identifies an offloaded chunk only by its OffloadKey,
so its raw events carry no token ids, parent hash, or block size. For complete
chunks, `OffloadingEventsTracker` builds `BlockStored` from the tracked request
data indexed by the raw event's `req_id` and per-key `positions`. A store may
describe multiple blocks, and removals still expand to those block hashes using
captured metadata. Partial tails also use captured metadata. Opt-in via
`kv_connector_extra_config["self_describing_kv_events"]`; inert unless
KV cache events are enabled. See the PR description for the full design.

Recurrent (Mamba / linear-attention) state groups announce state checkpoints,
not token ranges: an offloaded chunk holds the recurrent state at the chunk's
last hash only. Their `BlockStored` therefore carries that single hash, its
parent, an empty `token_ids` and `kv_cache_spec_kind` `"mamba"`. A
consumer aligns it by hash with the attention group's blocks, and a hybrid
prefix is reusable only up to a boundary where every group has a residency.

A windowed attention chunk (sliding window, chunked local) can hold null pages
for blocks behind the window, and only its store knows which. Its events list
the hashes of the blocks after the last null page, without tokens. A chunk with
no captured store keeps the placeholder payload.
"""

from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import msgspec

from vllm.distributed.kv_events import (
    MEDIUM_CPU,
    MEDIUM_STORAGE,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    generate_lookahead_block_hash_extra_keys,
    maybe_convert_block_hash,
    resolve_block_hashes,
    to_event_extra_keys,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    get_kv_cache_kind,
)
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpecKind
from vllm.v1.kv_offload.base import (
    Locality,
    Medium,
    OffloadingEvent,
    OffloadingKVEventsConfig,
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (  # noqa: E501
        GroupOffloadConfig,
    )
    from vllm.lora.request import LoRARequest

logger = init_logger(__name__)

_MEDIUM_TO_EVENT_STR: dict[Medium, str] = {
    Medium.CPU: MEDIUM_CPU,
    Medium.STORAGE: MEDIUM_STORAGE,
}

# The tracker is CPU-primary by construction: the primary tier's residency bit.
_PRIMARY_RESIDENCY_BIT = 1
# Cap on retired request contexts kept when manager pending work never clears.
_MAX_RETIRED_REQUEST_CONTEXTS = 64


class OffloadingEventGroupSpec(NamedTuple):
    kv_cache_spec_kind: str | None
    kv_cache_spec_sliding_window: int | None


_EMPTY_GROUP_SPEC = OffloadingEventGroupSpec(None, None)


def get_offloading_event_group_spec(
    kv_cache_group: KVCacheGroup,
) -> OffloadingEventGroupSpec:
    return OffloadingEventGroupSpec(
        kv_cache_spec_kind=get_kv_cache_kind(
            kv_cache_group.manager_config, kv_cache_group.kv_cache_specs.values()
        ).value,
        kv_cache_spec_sliding_window=getattr(
            kv_cache_group.manager_config.params, "sliding_window", None
        ),
    )


_BlockExtraKeys = tuple[tuple[Any, ...] | None, ...]


class _OffloadEventMetadata(
    msgspec.Struct,
    gc=False,  # type: ignore[call-arg]
):
    """BlockStored payload snapshot for one OffloadKey, captured while the
    Request is available and kept until the final matching removal event.
    `medium` and `ownership` are forwarded from the OffloadingEvent.

    One is kept per offloaded chunk, so it is untracked by the cyclic GC: keep
    fields free of tracked containers (`active_residencies` is a bitmask)."""

    # The chunk's constituent block hashes; the last one is the OffloadKey.
    block_hashes: tuple[BlockHash, ...]
    parent_block_hash: BlockHash | None
    token_ids: tuple[int, ...]
    block_size: int
    lora_id: int | None
    lora_name: str | None
    extra_keys: _BlockExtraKeys
    group_idx: int
    kv_cache_spec: OffloadingEventGroupSpec
    active_residencies: int
    lookahead_token_ids: tuple[tuple[int, ...], ...] | None = None


@dataclass(slots=True)
class _RequestEventContext:
    """Request data used to describe complete offloaded chunks."""

    block_hashes: list[BlockHash]
    all_token_ids: Sequence[int]
    lora_request: "LoRARequest | None"
    extra_keys_by_block_size: dict[int, _BlockExtraKeys]
    kv_transfer_params: dict[str, Any] | None
    group_configs: dict[int, "GroupOffloadConfig"]
    # Captured stores that wait for their stored event.
    pending_stores: dict[OffloadKey, _OffloadEventMetadata] = field(
        default_factory=dict
    )

    def extra_keys_for(self, start: int, end: int, block_size: int) -> _BlockExtraKeys:
        """Slice the snapshot; repeat its final entry for later blocks."""
        keys = self.extra_keys_by_block_size[block_size]
        count = (end - start) // block_size
        prefix = keys[start // block_size : end // block_size]
        return prefix + (keys[-1],) * (count - len(prefix))


def describes_group(group_config: "GroupOffloadConfig") -> bool:
    """Whether a chunk of this group can be described from the request alone.

    True for full-attention groups and recurrent state groups
    (`MambaManager`). A windowed attention chunk (sliding window, chunked
    local) can hold null pages for blocks behind the window, so only its store
    knows which blocks it holds (`record_store`).
    """
    if group_config.sliding_window_size_in_chunks is None:
        return True
    return _is_recurrent_group(group_config)


def _is_recurrent_group(group_config: "GroupOffloadConfig") -> bool:
    return issubclass(group_config.manager_cls, MambaManager)


def _has_meta_prompt_embeds(request: Request) -> bool:
    # Meta tensors have a shape but no data to hash for event extra keys.
    return request.prompt_embeds is not None and request.prompt_embeds.is_meta


def _is_p_side_truncated(kv_transfer_params: dict[str, Any] | None) -> bool:
    return kv_transfer_params is not None and bool(
        kv_transfer_params.get("_p_side_truncated")
    )


def _as_state_checkpoint(meta: _OffloadEventMetadata) -> _OffloadEventMetadata:
    """Reduce a chunk payload to the recurrent state checkpoint it holds.

    A recurrent group's offloaded chunk is one state, valid at the chunk's
    last hash. Announcing the whole hash range would let a consumer treat
    every hash in it as a resumable position, so the payload keeps only the
    last hash (the OffloadKey), chained to the hash before it, and no tokens:
    the consumer aligns it with the attention group's blocks by hash.
    """
    assert meta.block_hashes
    if len(meta.block_hashes) > 1:
        meta.parent_block_hash = meta.block_hashes[-2]
    meta.block_hashes = meta.block_hashes[-1:]
    meta.extra_keys = meta.extra_keys[-1:]
    if meta.lookahead_token_ids is not None:
        meta.lookahead_token_ids = meta.lookahead_token_ids[-1:]
    meta.token_ids = ()
    return meta


def _as_window_blocks(
    meta: _OffloadEventMetadata, live_suffix_start: int
) -> _OffloadEventMetadata:
    """Reduce a chunk payload to the blocks after the chunk's last null page.

    Null pages stand for blocks behind the window when the chunk was stored.
    The payload lists the hashes from `live_suffix_start` on, chained to the
    hash before them, and no tokens: as with a recurrent group's checkpoint,
    the consumer aligns it with the attention group's blocks by hash. Live
    pages before an inner null page are left out.
    """
    assert 0 <= live_suffix_start < len(meta.block_hashes)
    if live_suffix_start:
        meta.parent_block_hash = meta.block_hashes[live_suffix_start - 1]
        meta.block_hashes = meta.block_hashes[live_suffix_start:]
        meta.extra_keys = meta.extra_keys[live_suffix_start:]
        if meta.lookahead_token_ids is not None:
            meta.lookahead_token_ids = meta.lookahead_token_ids[live_suffix_start:]
    return meta


def _continues_run(last: _OffloadEventMetadata, meta: _OffloadEventMetadata) -> bool:
    """Whether the event that ends with `last` can also describe `meta`.

    A state checkpoint is valid at its own hash only, so it keeps an event of
    its own. In any other event, each block has the same number of tokens, none
    if the group is windowed.
    """
    return (
        meta.parent_block_hash == last.block_hashes[-1]
        and meta.kv_cache_spec.kv_cache_spec_kind != KVCacheSpecKind.MAMBA
        and len(meta.token_ids) * len(last.block_hashes)
        == len(last.token_ids) * len(meta.block_hashes)
        and (meta.group_idx, meta.block_size, meta.lora_id, meta.lora_name)
        == (last.group_idx, last.block_size, last.lora_id, last.lora_name)
    )


def _block_extra_keys(
    req: Request,
    start: int,
    end: int,
    block_size: int,
    num_hash_lookahead_tokens: int,
) -> _BlockExtraKeys:
    """Each block's finished extra keys, as the GPU block pool publishes them."""
    assert (end - start) % block_size == 0
    keys: list[tuple[Any, ...] | None] = []
    mm_idx = 0
    if start > 0 and req.mm_features:
        mm_idx, _ = get_mm_features_in_window(req.mm_features, start, end)
    for block_start in range(start, end, block_size):
        block_end = block_start + block_size
        block_keys, mm_idx = generate_lookahead_block_hash_extra_keys(
            req, block_start, block_end, block_end + num_hash_lookahead_tokens, mm_idx
        )
        keys.append(block_keys)
    return tuple(to_event_extra_keys(keys) or ())


def _snapshot_extra_keys(
    request: Request, block_size: int, num_hash_lookahead_tokens: int
) -> _BlockExtraKeys:
    # Only the first block can include the salt. MM placeholders and prompt
    # embeddings can also affect a partial block that decode completes later.
    end = 1 if request.cache_salt else 0
    if request.mm_features:
        last = request.mm_features[-1].mm_position
        end = max(end, last.offset + last.length)
    if request.prompt_embeds is not None:
        end = max(end, len(request.prompt_embeds))
    # One more entry covers every later block, including any LoRA name
    # and the digest of an empty prompt-embedding slice.
    tail_end = (cdiv(end, block_size) + 1) * block_size
    return _block_extra_keys(
        request, 0, tail_end, block_size, num_hash_lookahead_tokens
    )


class OffloadingEventsTracker:
    """Builds complete stores from request context and expands removals.

    The store trigger handlers call `record_store` and the scheduler calls
    `record_lookup` for allocated primary-tier hits while the `Request` is
    available. Unallocated and missing lookups add no state. Entries remain until
    the final observed residency is removed or cleared.
    """

    def __init__(
        self,
        config: OffloadingKVEventsConfig,
        group_specs: dict[int, OffloadingEventGroupSpec] | None = None,
        num_hash_lookahead_tokens: int = 0,
        max_retired_request_contexts: int = _MAX_RETIRED_REQUEST_CONTEXTS,
    ):
        self.config = config
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        # Static classification survives resets and never asserts prefix residency.
        self._group_specs = group_specs or {}
        self.self_describing_enabled = (
            config.enable_kv_cache_events and config.self_describing_kv_events
        )

        # OffloadKey -> payload snapshot, kept until the last copy is gone.
        self._pending_event_metadata: dict[OffloadKey, _OffloadEventMetadata] = {}
        # Active and recently-removed request data, by req_id.
        self._request_contexts: dict[str, _RequestEventContext] = {}
        # Removed req_ids whose contexts are kept for later events, oldest first.
        self._retired_request_contexts: OrderedDict[str, None] = OrderedDict()
        self._max_retired_request_contexts = max_retired_request_contexts
        # Each distinct published store scope has its own residency bit.
        self._residency_bits: dict[tuple[Medium, Locality | None, str | None], int] = {
            (Medium.CPU, None, None): _PRIMARY_RESIDENCY_BIT
        }

    def on_new_request(
        self,
        request: Request,
        group_configs: tuple["GroupOffloadConfig", ...],
    ) -> None:
        """Retain only the request fields needed for complete-chunk stores."""
        if not self.self_describing_enabled:
            return
        # Captured stores still need a context even when no group can be
        # described from the request alone.
        groups = {}
        if (
            not request.resumable
            and not _is_p_side_truncated(request.kv_transfer_params)
            and not _has_meta_prompt_embeds(request)
        ):
            groups = {g.group_idx: g for g in group_configs if describes_group(g)}
        sizes = {g.tokens_per_block for g in groups.values()}
        self._retired_request_contexts.pop(request.request_id, None)
        self._request_contexts[request.request_id] = _RequestEventContext(
            block_hashes=request.block_hashes,
            all_token_ids=request.all_token_ids,
            lora_request=request.lora_request,
            extra_keys_by_block_size={
                size: _snapshot_extra_keys(
                    request, size, self.num_hash_lookahead_tokens
                )
                for size in sizes
            },
            kv_transfer_params=request.kv_transfer_params,
            group_configs=groups,
        )

    def on_request_removed(self, req_id: str) -> None:
        """Mark a removed request's event context eligible for pruning."""
        if req_id not in self._request_contexts:
            return
        self._retired_request_contexts[req_id] = None
        self._retired_request_contexts.move_to_end(req_id)

    def prune_retired_requests(self) -> None:
        """Drop every retired request context."""
        for req_id in self._retired_request_contexts:
            self._request_contexts.pop(req_id, None)
        self._retired_request_contexts.clear()

    def _metadata_for(
        self,
        state: _RequestEventContext,
        key: OffloadKey,
        boundary: int | None,
    ) -> _OffloadEventMetadata | None:
        group_config = state.group_configs.get(get_offload_group_idx(key))
        if (
            group_config is None
            or boundary is None
            or boundary <= 0
            or boundary % group_config.tokens_per_chunk != 0
        ):
            return None
        # A connector may truncate the request after registration.
        if _is_p_side_truncated(state.kv_transfer_params):
            return None
        chunk_idx = boundary // group_config.tokens_per_chunk - 1
        last_hash_idx = (chunk_idx + 1) * group_config.hashes_per_chunk
        if last_hash_idx > len(state.block_hashes):
            return None
        if state.block_hashes[last_hash_idx - 1] != get_offload_block_hash(key):
            return None
        return self._build_event_metadata(
            state,
            group_config,
            chunk_idx,
            state.extra_keys_for(
                boundary - group_config.tokens_per_chunk,
                boundary,
                group_config.tokens_per_block,
            ),
        )

    def _capture_event_metadata(
        self, req: Request, group_config: "GroupOffloadConfig", chunk_idx: int
    ) -> _OffloadEventMetadata:
        start = chunk_idx * group_config.tokens_per_chunk
        extra_keys = self._capture_extra_keys(
            req,
            start,
            start + group_config.tokens_per_chunk,
            group_config.tokens_per_block,
        )
        return self._build_event_metadata(req, group_config, chunk_idx, extra_keys)

    def _capture_extra_keys(
        self, req: Request, start: int, end: int, block_size: int
    ) -> _BlockExtraKeys:
        state = self._request_contexts.get(req.request_id)
        if state is not None and block_size in state.extra_keys_by_block_size:
            return state.extra_keys_for(start, end, block_size)
        # Windowed-only requests and partial tails at a different hash
        # granularity may have no snapshot for this block size.
        return _block_extra_keys(
            req, start, end, block_size, self.num_hash_lookahead_tokens
        )

    def record_store(
        self,
        req: Request,
        group_config: "GroupOffloadConfig",
        chunk_idx: int,
        offload_key: OffloadKey,
        live_suffix_start: int = 0,
    ) -> None:
        """Snapshot the KV cache event payload for one offloaded chunk.

        The event of a windowed attention chunk lists its blocks from
        `live_suffix_start` on, the position after the chunk's last null page.
        No-op when self-describing event capture is disabled.
        """
        if not self.self_describing_enabled or _has_meta_prompt_embeds(req):
            return
        meta = self._capture_event_metadata(req, group_config, chunk_idx)
        if describes_group(group_config):
            self._record_store_metadata(req.request_id, offload_key, meta)
            return
        # An earlier store of this key can have held other blocks, and its removal
        # may still be queued, so this payload waits for its own stored event.
        context = self._request_contexts[req.request_id]
        context.pending_stores[offload_key] = _as_window_blocks(meta, live_suffix_start)

    def _record_store_metadata(
        self, req_id: str, key: OffloadKey, meta: _OffloadEventMetadata
    ) -> None:
        if not self.config.primary_removal_expected:
            self._request_contexts[req_id].pending_stores[key] = meta
            return
        if existing := self._pending_event_metadata.get(key):
            meta.active_residencies |= existing.active_residencies
        self._pending_event_metadata[key] = meta

    def record_lookup(
        self,
        req: Request,
        group_config: "GroupOffloadConfig",
        chunk_idx: int,
        offload_key: OffloadKey,
    ) -> None:
        """Snapshot metadata for a ready or write-pending primary-tier hit."""
        if not self.self_describing_enabled or not self.config.primary_removal_expected:
            return
        if not describes_group(group_config):
            return
        meta = self._pending_event_metadata.get(offload_key)
        if meta is None:
            if _has_meta_prompt_embeds(req):
                return
            meta = self._capture_event_metadata(req, group_config, chunk_idx)
            self._pending_event_metadata[offload_key] = meta
        # Primary residency is registered here rather than by the manager's
        # prepare_write(): the payload needs the Request, which only the
        # scheduler holds at lookup time, and the manager reaches this tracker
        # only through OffloadingEvents.
        meta.active_residencies |= _PRIMARY_RESIDENCY_BIT

    def record_partial_store(
        self,
        req: Request,
        group_config: "GroupOffloadConfig",
        boundary_tokens: int,
        offload_key: OffloadKey,
    ) -> None:
        """Snapshot metadata for a newly stored partial recurrent tail."""
        if not describes_group(group_config):
            return
        self._record_partial_tail(req, group_config, boundary_tokens, offload_key)

    def record_partial_lookup(
        self,
        req: Request,
        group_config: "GroupOffloadConfig",
        boundary_tokens: int,
        offload_key: OffloadKey,
    ) -> None:
        """Snapshot metadata for a ready or write-pending partial-tail hit."""
        if not self.self_describing_enabled or not self.config.primary_removal_expected:
            return
        if not describes_group(group_config):
            return
        meta = self._pending_event_metadata.get(offload_key)
        if meta is None:
            self._record_partial_tail(req, group_config, boundary_tokens, offload_key)
        else:
            meta.active_residencies |= _PRIMARY_RESIDENCY_BIT

    def _record_partial_tail(
        self,
        req: Request,
        group_config: "GroupOffloadConfig",
        boundary_tokens: int,
        offload_key: OffloadKey,
    ) -> None:
        """Build metadata for the valid prefix of one physical cache block.

        A partial recurrent tail ends on a hash boundary but before its
        physical cache block is full. The event describes only the valid
        hashes and tokens, not the unused remainder of that physical block.
        """
        if not self.self_describing_enabled or _has_meta_prompt_embeds(req):
            return

        tokens_per_hash = group_config.tokens_per_chunk // group_config.hashes_per_chunk
        # Subtract one so the boundary token itself cannot select the next
        # physical block when the boundary lies exactly on a block edge.
        chunk_start = (
            (boundary_tokens - 1) // group_config.tokens_per_chunk
        ) * group_config.tokens_per_chunk
        first_hash_idx = chunk_start // tokens_per_hash
        last_hash_idx = boundary_tokens // tokens_per_hash
        assert chunk_start < boundary_tokens
        assert boundary_tokens % tokens_per_hash == 0
        assert last_hash_idx <= len(req.block_hashes)

        # Unlike a complete chunk, a partial tail contains only the hashes
        # between its physical block start and its valid token boundary.
        maybe_block_hashes = req.block_hashes[first_hash_idx:last_hash_idx]
        block_hashes = tuple(
            block_hash for block_hash in maybe_block_hashes if block_hash is not None
        )
        assert block_hashes and len(block_hashes) == len(maybe_block_hashes)
        parent_block_hash = (
            req.block_hashes[first_hash_idx - 1] if first_hash_idx > 0 else None
        )
        assert first_hash_idx == 0 or parent_block_hash is not None

        lora_id = req.lora_request.adapter_id if req.lora_request is not None else None
        lora_name = req.lora_request.name if req.lora_request is not None else None
        meta = _OffloadEventMetadata(
            block_hashes=block_hashes,
            parent_block_hash=parent_block_hash,
            token_ids=tuple(req.all_token_ids[chunk_start:boundary_tokens]),
            lookahead_token_ids=self._lookahead_tokens(
                req.all_token_ids, chunk_start, boundary_tokens, tokens_per_hash
            ),
            block_size=tokens_per_hash,
            lora_id=lora_id,
            lora_name=lora_name,
            extra_keys=self._capture_extra_keys(
                req, chunk_start, boundary_tokens, tokens_per_hash
            ),
            group_idx=group_config.group_idx,
            kv_cache_spec=group_config.kv_event_group_spec,
            active_residencies=_PRIMARY_RESIDENCY_BIT,
        )
        if _is_recurrent_group(group_config):
            meta = _as_state_checkpoint(meta)
        self._record_store_metadata(req.request_id, offload_key, meta)

    def take_events(self, events: Iterable[OffloadingEvent]) -> Iterable[KVCacheEvent]:
        """Translate raw OffloadingEvents into self-describing KV events.

        Complete metadata is available for full-attention and recurrent
        state groups when the tracker is enabled. A windowed attention chunk
        lists the blocks its store captured, without tokens, and falls back to
        the placeholder payload when no store was captured.

        Yields:
            `BlockStored`, `BlockRemoved`, or `AllBlocksCleared` events
            corresponding to the underlying `OffloadingEvent` stream.

        """
        removed_keys: set[OffloadKey] = set()
        for event in events:
            if event.cleared:
                residency_mask = ~self._residency_bits.get(
                    (event.medium, event.locality, event.ownership), 0
                )
                removed_keys.update(self._clear_residency(residency_mask))
                locality = event.locality.value if event.locality is not None else None
                yield AllBlocksCleared(
                    medium=_MEDIUM_TO_EVENT_STR[event.medium],
                    locality=locality,
                    ownership=event.ownership,
                )
            elif event.removed:
                if self.self_describing_enabled:
                    removed_keys.update(event.keys)
                yield from self._take_removed_event(event)
            else:
                yield from self._take_stored_event(event)

        # A primary removal can precede a queued secondary store in this batch.
        # Keep its payload until all stores have registered their residencies.
        for key in removed_keys:
            meta = self._pending_event_metadata.get(key)
            if meta is not None and not meta.active_residencies:
                self._pending_event_metadata.pop(key)

        # Cap only after the batch is translated, so a context removed before
        # this drain still describes the events in it.
        while len(self._retired_request_contexts) > self._max_retired_request_contexts:
            oldest_req_id, _ = self._retired_request_contexts.popitem(last=False)
            self._request_contexts.pop(oldest_req_id, None)

    def _clear_residency(self, mask: int) -> list[OffloadKey]:
        dropped = []
        for key, meta in self._pending_event_metadata.items():
            meta.active_residencies &= mask
            if not meta.active_residencies:
                dropped.append(key)
        return dropped

    def reset(self) -> None:
        """Drop primary snapshots but keep hashes for surviving secondary copies."""
        for key in self._clear_residency(~_PRIMARY_RESIDENCY_BIT):
            del self._pending_event_metadata[key]
        for state in self._request_contexts.values():
            state.pending_stores.clear()

    def _lookahead_tokens(
        self, all_token_ids: Sequence[int], start: int, end: int, block_size: int
    ) -> tuple[tuple[int, ...], ...] | None:
        length = self.num_hash_lookahead_tokens
        if not length:
            return None
        assert end + length <= len(all_token_ids)
        return tuple(
            tuple(all_token_ids[i : i + length])
            for i in range(start + block_size, end + 1, block_size)
        )

    def _build_event_metadata(
        self,
        req: Request | _RequestEventContext,
        group_config: "GroupOffloadConfig",
        chunk_idx: int,
        extra_keys: _BlockExtraKeys,
    ) -> _OffloadEventMetadata:
        """Build the payload snapshot for one offloaded chunk: its
        constituent per-block hashes, the whole chunk's tokens, and the
        per-block `block_size`. A recurrent group's chunk is reduced to
        its state checkpoint (see `_as_state_checkpoint`), a windowed
        attention chunk to the blocks it holds (see `_as_window_blocks`)."""
        hashes_per_chunk = group_config.hashes_per_chunk
        assert hashes_per_chunk > 0
        assert chunk_idx >= 0
        tokens_per_hash = group_config.tokens_per_chunk // hashes_per_chunk
        # Each chunk's final raw hash is its OffloadKey.
        first_hash_idx = chunk_idx * hashes_per_chunk
        last_hash_idx = first_hash_idx + hashes_per_chunk
        assert first_hash_idx >= 0
        assert last_hash_idx <= len(req.block_hashes)
        chunk_hashes: tuple[BlockHash, ...]
        if hashes_per_chunk == 1 and tokens_per_hash == group_config.tokens_per_block:
            chunk_hashes = (req.block_hashes[first_hash_idx],)
        else:
            chunk_hashes = tuple(
                resolve_block_hashes(
                    req.block_hashes[first_hash_idx:last_hash_idx],
                    tokens_per_hash,
                    group_config.tokens_per_block,
                )
            )
        for block_hash in chunk_hashes:
            assert block_hash is not None
        assert len(chunk_hashes) == (
            group_config.tokens_per_chunk // group_config.tokens_per_block
        )

        parent_block_hash: BlockHash | None
        if first_hash_idx == 0:
            parent_block_hash = None
        else:
            parent_block_hash = req.block_hashes[first_hash_idx - 1]
            assert parent_block_hash is not None

        tok_start = chunk_idx * group_config.tokens_per_chunk
        tok_end = tok_start + group_config.tokens_per_chunk
        assert tok_end <= len(req.all_token_ids)
        # Only a full-attention chunk's payload carries tokens; skip the copy.
        token_ids: tuple[int, ...] = (
            ()
            if group_config.sliding_window_size_in_chunks is not None
            else tuple(req.all_token_ids[tok_start:tok_end])
        )
        lookahead_token_ids = (
            self._lookahead_tokens(
                req.all_token_ids, tok_start, tok_end, group_config.tokens_per_block
            )
            if self.num_hash_lookahead_tokens and describes_group(group_config)
            else None
        )

        lora_id: int | None = None
        lora_name: str | None = None
        if req.lora_request is not None:
            lora_id = req.lora_request.adapter_id
            lora_name = req.lora_request.name

        meta = _OffloadEventMetadata(
            block_hashes=chunk_hashes,
            parent_block_hash=parent_block_hash,
            token_ids=token_ids,
            lookahead_token_ids=lookahead_token_ids,
            block_size=group_config.tokens_per_block,
            lora_id=lora_id,
            lora_name=lora_name,
            extra_keys=extra_keys,
            group_idx=group_config.group_idx,
            kv_cache_spec=group_config.kv_event_group_spec,
            active_residencies=_PRIMARY_RESIDENCY_BIT,
        )
        if _is_recurrent_group(group_config):
            meta = _as_state_checkpoint(meta)
        return meta

    def _placeholder_stored(
        self,
        key: OffloadKey,
        medium: Medium,
        locality: str | None,
        ownership: str | None,
    ) -> BlockStored:
        group_idx = get_offload_group_idx(key)
        # Static classification is part of the self-describing contract only;
        # legacy placeholders keep carrying just group_idx and the hash.
        spec = (
            self._group_specs.get(group_idx, _EMPTY_GROUP_SPEC)
            if self.self_describing_enabled
            else _EMPTY_GROUP_SPEC
        )
        return BlockStored(
            block_hashes=[
                maybe_convert_block_hash(BlockHash(get_offload_block_hash(key)))
            ],
            parent_block_hash=None,
            token_ids=[],
            lora_id=None,
            block_size=0,
            medium=_MEDIUM_TO_EVENT_STR[medium],
            lora_name=None,
            group_idx=group_idx,
            kv_cache_spec_kind=spec.kv_cache_spec_kind,
            kv_cache_spec_sliding_window=spec.kv_cache_spec_sliding_window,
            locality=locality,
            ownership=ownership,
        )

    def _take_stored_event(self, event: OffloadingEvent) -> Iterable[KVCacheEvent]:
        # Complete chunks use the originating request. Retained metadata still
        # covers partial tails until their request-context path moves in C.
        locality = event.locality.value if event.locality is not None else None
        residency_bit = 0
        if event.removal_expected:
            residency_bit = self._residency_bits.setdefault(
                (event.medium, event.locality, event.ownership),
                1 << len(self._residency_bits),
            )
        req_state = (
            self._request_contexts.get(event.req_id)
            if self.self_describing_enabled and event.req_id is not None
            else None
        )
        positions = event.positions
        if positions is not None:
            assert len(positions) == len(event.keys), (
                "OffloadingEvent.positions length must match keys length"
            )
        run: list[_OffloadEventMetadata] = []
        for idx, key in enumerate(event.keys):
            meta = self._pending_event_metadata.get(key)
            captured = (
                req_state.pending_stores.pop(key, None)
                if req_state is not None
                else None
            )
            # One payload describes the removals of every copy of a key, so the
            # hashes stay while another tier still announces them.
            if captured is not None and (meta is None or not meta.active_residencies):
                meta = captured
                if event.removal_expected:
                    self._pending_event_metadata[key] = meta
            if meta is None and req_state is not None and positions is not None:
                meta = self._metadata_for(req_state, key, positions[idx])
                if meta is not None and event.removal_expected:
                    # Temporary: keep the payload for block-granular removals.
                    # Remove this when removals switch to chunk keys.
                    meta.active_residencies = 0
                    self._pending_event_metadata[key] = meta
            if meta is not None and event.removal_expected:
                meta.active_residencies |= residency_bit
            if run and (meta is None or not _continues_run(run[-1], meta)):
                yield self._described_stored(run, event, locality)
                run = []
            if meta is None:
                if self.self_describing_enabled:
                    # Expected for unsupported shapes; warn once only.
                    logger.warning_once(
                        "OffloadingEventsTracker: no event metadata for "
                        "offload key during BlockStored emission; emitting a "
                        "placeholder payload. Expected for windowed attention "
                        "chunks with no captured store and for promotions not "
                        "observed as a primary-tier hit before translation."
                    )
                yield self._placeholder_stored(
                    key, event.medium, locality, event.ownership
                )
                continue

            run.append(meta)
        if run:
            yield self._described_stored(run, event, locality)

    def _described_stored(
        self,
        run: list[_OffloadEventMetadata],
        event: OffloadingEvent,
        locality: str | None,
    ) -> BlockStored:
        """One event for chunks that follow each other (see `_continues_run`)."""
        first = run[0]
        lookahead_token_ids = None
        if first.lookahead_token_ids is not None:
            lookahead_token_ids = [
                list(tokens)
                for meta in run
                for tokens in meta.lookahead_token_ids or ()
            ]
        return BlockStored(
            block_hashes=[
                maybe_convert_block_hash(h) for meta in run for h in meta.block_hashes
            ],
            parent_block_hash=(
                maybe_convert_block_hash(first.parent_block_hash)
                if first.parent_block_hash is not None
                else None
            ),
            token_ids=[token for meta in run for token in meta.token_ids],
            lookahead_token_ids=lookahead_token_ids,
            block_size=first.block_size,
            lora_id=first.lora_id,
            medium=_MEDIUM_TO_EVENT_STR[event.medium],
            lora_name=first.lora_name,
            extra_keys=[extra_keys for meta in run for extra_keys in meta.extra_keys],
            group_idx=first.group_idx,
            kv_cache_spec_kind=first.kv_cache_spec.kv_cache_spec_kind,
            kv_cache_spec_sliding_window=(
                first.kv_cache_spec.kv_cache_spec_sliding_window
            ),
            locality=locality,
            ownership=event.ownership,
        )

    def _take_removed_event(self, event: OffloadingEvent) -> Iterable[KVCacheEvent]:
        # Keep group_idx unambiguous if a manager batch spans groups.
        locality = event.locality.value if event.locality is not None else None
        by_group: dict[int, list] = {}
        residency_mask = ~self._residency_bits.get(
            (event.medium, event.locality, event.ownership), 0
        )
        for key in event.keys:
            meta = self._pending_event_metadata.get(key)
            if meta is not None:
                meta.active_residencies &= residency_mask
            if event.metadata_only:
                continue
            if meta is not None:
                group_idx = meta.group_idx
                by_group.setdefault(group_idx, []).extend(
                    maybe_convert_block_hash(h) for h in meta.block_hashes
                )
            else:
                if self.self_describing_enabled:
                    logger.warning_once(
                        "OffloadingEventsTracker: no event metadata for "
                        "offload key during BlockRemoved emission; emitting a "
                        "placeholder removal. Expected if the matching store "
                        "used the legacy placeholder payload; otherwise "
                        "indicates missing store metadata."
                    )
                group_idx = get_offload_group_idx(key)
                by_group.setdefault(group_idx, []).append(
                    maybe_convert_block_hash(BlockHash(get_offload_block_hash(key)))
                )

        for group_idx, hashes in by_group.items():
            yield BlockRemoved(
                block_hashes=hashes,
                medium=_MEDIUM_TO_EVENT_STR[event.medium],
                group_idx=group_idx,
                locality=locality,
                ownership=event.ownership,
            )
