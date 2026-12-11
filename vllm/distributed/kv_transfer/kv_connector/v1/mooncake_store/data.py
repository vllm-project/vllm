# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Data classes for MooncakeStoreConnector."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, cast

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    RankLocalStoreLayout,
    StoreLayout,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashListWithBlockSize,
)

logger = init_logger(__name__)


class BlobBlockHashes(Sequence[BlockHash]):
    """Lazy view over a flat buffer of fixed-size block hashes to avoid the overhead
    of materializing all hashes upfront.
    """

    def __init__(self, blob: memoryview, hash_len: int):
        self._blob = blob
        self._hash_len = hash_len
        self._n = len(blob) // hash_len if hash_len else 0

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._n))]
        if idx < 0:
            idx += self._n
        if not 0 <= idx < self._n:
            raise IndexError(idx)
        off = idx * self._hash_len
        return BlockHash(self._blob[off : off + self._hash_len])


class _CompactChunkHashList(BlockHashListWithBlockSize):
    """Key each chunk by its final chained hash, which identifies its full prefix.

    This keeps Store keys one digest long regardless of the chunk/hash size ratio.
    """

    def __init__(
        self,
        block_hashes: Sequence[BlockHash],
        hash_block_size: int,
        target_block_size: int,
    ):
        # The base class only needs sequence indexing and length.
        assert target_block_size % hash_block_size == 0
        self.block_hashes = block_hashes  # type: ignore[assignment]
        self.scale_factor = target_block_size // hash_block_size

    def _get_value_at(self, idx: int) -> BlockHash:
        return self.block_hashes[idx * self.scale_factor + self.scale_factor - 1]


def chunk_hashes_for_block_size(
    block_hashes: Sequence[BlockHash],
    hash_block_size: int,
    block_size: int,
) -> Sequence[BlockHash]:
    """Map `hash_block_size`-granular block hashes to one compact hash per
    `block_size` chunk (the chunk's last sub-hash). Returns `block_hashes`
    unchanged when the two sizes are equal.
    """
    if block_size == hash_block_size:
        return block_hashes
    # Structurally a Sequence[BlockHash] (indexable + sized); the base class
    # just isn't declared as one.
    return cast(
        "Sequence[BlockHash]",
        _CompactChunkHashList(block_hashes, hash_block_size, block_size),
    )


class ChunkedTokenDatabase:
    """Enumerates Store chunks and their prefix hashes."""

    def __init__(
        self,
        metadata: KeyMetadata,
        chunk_size: int,
        hash_block_size: int | None = None,
        store_layout: StoreLayout | None = None,
    ):
        self.metadata = metadata
        self.chunk_size = chunk_size
        self.hash_block_size = hash_block_size or chunk_size
        if self.chunk_size % self.hash_block_size != 0:
            raise ValueError(
                f"chunk_size ({self.chunk_size}) must be a multiple of "
                f"hash_block_size ({self.hash_block_size})"
            )
        self.store_layout = store_layout or RankLocalStoreLayout(
            metadata, chunk_size, self.hash_block_size
        )

    def _rank_local_layout(self) -> RankLocalStoreLayout:
        if not isinstance(self.store_layout, RankLocalStoreLayout):
            raise RuntimeError("This operation requires a rank-local Store layout")
        return self.store_layout

    def set_kv_caches_base_addr(self, kv_caches_base_addr: list[int]):
        self._rank_local_layout().set_kv_caches_base_addr(kv_caches_base_addr)

    def set_block_len(self, block_len: list[int]):
        self._rank_local_layout().set_block_len(block_len)

    def process_tokens(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        mask_num: int = 0,
        *,
        chunk_mask: list[bool] | None = None,
        tail_key_boundary: int | None = None,
        put_step: int = 1,
        put_step_rank: int = 0,
    ) -> Iterable[tuple[int, int, BlockHash]]:
        """Process tokens and yield (start_idx, end_idx, block_hash) tuples.

        When there are fewer KV heads than TP ranks, chunks are distributed
        across TP ranks to avoid duplicate load/store. The assignment keys off
        the absolute `chunk_id` so a given chunk always lands on the same
        rank regardless of where the processed suffix begins.

        Args:
            token_len: Total number of tokens. Must be hash-block aligned and
                covered by `block_hashes` when hashes are present.
            block_hashes: Block hashes computed at `hash_block_size` granularity.
                A chunk spanning multiple hashes is keyed by its last hash.
            mask_num: Number of tokens to skip from the beginning.
            chunk_mask: Optional mask over chunks after `mask_num`.
            tail_key_boundary: Token boundary whose prefix hash keys the final
                chunk (the stored tail key). Defaults to the chunk's own end.
            put_step: Stride for distributing chunks across ranks.
            put_step_rank: `chunk_id % put_step` value this rank stores.

        """
        assert put_step > 0
        if not block_hashes:
            return
        assert token_len % self.hash_block_size == 0
        assert token_len // self.hash_block_size <= len(block_hashes)
        start_chunk = max(0, cdiv(mask_num, self.chunk_size))
        max_chunks = cdiv(token_len, self.chunk_size)
        if chunk_mask is not None:
            max_chunks = min(max_chunks, start_chunk + len(chunk_mask))
        for chunk_id in range(start_chunk, max_chunks):
            if chunk_mask is not None and not chunk_mask[chunk_id - start_chunk]:
                continue
            if chunk_id % put_step != put_step_rank:
                continue
            start_idx = chunk_id * self.chunk_size
            end_idx = min(start_idx + self.chunk_size, token_len)
            key_end = (
                tail_key_boundary
                if end_idx == token_len and tail_key_boundary is not None
                else end_idx
            )
            h = block_hashes[key_end // self.hash_block_size - 1]
            yield start_idx, end_idx, h


@dataclass(frozen=True, slots=True)
class TailKeyBoundary:
    """Hash boundary used to key a group's tail block in the store.

    Attributes:
        group_id: KV-cache group containing the tail block.
        num_tokens: Token boundary whose prefix hash identifies the matched
            stored block. The loader uses
            `block_hashes[num_tokens // hash_block_size - 1]` instead of the
            hash implied by `MooncakeLookupResult.hit_length`. This changes
            only the load key, not the reusable prefix.

    """

    group_id: int
    num_tokens: int


@dataclass(slots=True)
class MooncakeLookupResult:
    """Lookup result used to build the subsequent load request.

    Attributes:
        hit_length: Longest prefix that every KV-cache group can reuse after
            their individual cache hits converge.
        tail_key_boundaries: Hash boundary used to store each cache group's
            tail block when `hit_length` does not identify its store key.
            There is one entry per group for every nonzero hit.
        older_tail_boundaries: Stored partial tails of the prompt that end
            before the loaded tail of their group. Filled only when superseded
            tails are removed with the loaded tail kept.

    """

    hit_length: int
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()
    older_tail_boundaries: tuple[TailKeyBoundary, ...] = ()


@dataclass(slots=True)
class LoadSpec:
    """Specification for loading KV cache from external store."""

    vllm_cached_tokens: int
    kvpool_cached_tokens: int
    can_load: bool
    token_len: int = 0
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()
    older_tail_boundaries: tuple[TailKeyBoundary, ...] = ()
    # Request length the lookup used; the load mask must use the same.
    num_request_tokens: int | None = None


@dataclass(slots=True)
class RequestTracker:
    """Tracks per-request state across scheduler ticks."""

    req_id: str
    token_len: int
    allocated_block_ids: tuple[list[int], ...]
    num_saved_tokens: int = 0
    token_ids: list[int] | None = None
    has_pending_offload: bool = False
    # Snapshot of the prefill range length at tracker creation time.
    # For a fresh request this is len(prompt). For a resumed-from-preemption
    # request it includes previously-generated tokens, which are re-prefilled.
    prefill_end_tokens: int = 0
    partial_tail_sent: bool = False
    max_offload_tokens: int | None = None
    # Per store group, the first block the request may store; see
    # `MooncakeStoreCoordinator.first_storable_block`.
    first_storable_blocks: tuple[int, ...] = ()

    def update(
        self,
        new_block_ids: tuple[list[int], ...] | list[int],
    ) -> None:
        # Backward-compat: accept a single list (broadcast to single group).
        if isinstance(new_block_ids, list):
            new_block_ids = (new_block_ids,)
        if len(new_block_ids) != len(self.allocated_block_ids):
            raise ValueError(
                f"Group count mismatch: tracker has "
                f"{len(self.allocated_block_ids)} groups, update has "
                f"{len(new_block_ids)}"
            )
        for existing, new in zip(self.allocated_block_ids, new_block_ids, strict=True):
            if new:
                existing.extend(new)


class BoundaryPut(NamedTuple):
    """A block stored under the hash of the prefix ending at `num_tokens`."""

    group_id: int
    block_id: int
    num_tokens: int


@dataclass
class ReqMeta:
    """Per-request metadata for store put/get operations."""

    req_id: str
    token_len_chunk: int
    block_ids: tuple[list[int], ...]
    block_hashes: list[BlockHash]

    can_save: bool | None = None
    load_spec: LoadSpec | None = None
    current_event: torch.cuda.Event | None = None

    token_ids: list[int] | None = None
    # Absolute request offset represented by token_ids[0].
    token_ids_start: int = 0
    num_hash_lookahead_tokens: int = 0
    num_prompt_tokens: int | None = None
    # Total prefill tokens, including generated tokens replayed after preemption.
    prefill_end_tokens: int | None = None
    # Identifies this store job for the engine's lifetime. A request id cannot
    # serve that purpose: it is reused once a preempted request resumes, so it
    # would release the wrong job's blocks.
    store_job_id: int | None = None
    # Identifies a load in its early completion reports (load_done.py).
    load_seq: int | None = None
    # start_loads_early (load_start.py): the step whose fence this load waits
    # for; None for the fence of the step that carries it.
    fence_step_seq: int | None = None
    # Blocks stored under an explicit prefix hash rather than by position:
    # core-provided mamba states (a block-aligned entry is a committed
    # snapshot, a non-aligned one the sub-block CoW prompt tail) and the
    # scheduler-resolved non-Mamba blocks of the prompt's partial tail. The
    # store-job reference keeps each block alive until every worker rank
    # finishes the job.
    boundary_puts: list[BoundaryPut] | None = None
    # Total computed prefix length at the end of this step.
    completed_token_len: int | None = None
    max_offload_tokens: int | None = None
    # Set on the save that first covers the whole prompt, so the scheduler
    # publishes the prompt's partial tail once rather than on every save.
    publish_partial_tail: bool = False
    # (group_id, boundary_tokens) of partial-tail keys this request loaded and
    # this job's boundary puts supersede. Each rank removes its own copies once
    # those puts succeed.
    remove_tail_keys: list[tuple[int, int]] | None = None
    # Per store group, the first block the request may store; see
    # `MooncakeStoreCoordinator.first_storable_block`. Empty: 0 for every group.
    first_storable_blocks: tuple[int, ...] = ()

    def first_storable_block(self, group_id: int) -> int:
        """First block of store group `group_id` this request may store."""
        if not self.first_storable_blocks:
            return 0
        return self.first_storable_blocks[group_id]

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        block_size: int,
        hash_block_size: int,
        load_spec: LoadSpec | None = None,
        skip_save: bool | None = False,
        block_hashes: list[BlockHash] | None = None,
        save_partial_tail: bool = False,
        num_prompt_tokens: int | None = None,
    ) -> "ReqMeta | None":
        """Create ReqMeta from a RequestTracker."""
        if save_partial_tail:
            assert num_prompt_tokens is not None
        if block_hashes is None:
            block_hashes = []
        input_token_len = tracker.token_len

        token_ids_start = tracker.num_saved_tokens
        chunk_boundary = cdiv(token_ids_start + 1, block_size) * block_size
        save_token_len = input_token_len
        if tracker.max_offload_tokens is not None:
            save_token_len = min(save_token_len, tracker.max_offload_tokens)
        num_tokens_to_save = save_token_len // block_size * block_size
        num_tokens_to_save = min(
            num_tokens_to_save,
            len(block_hashes) * hash_block_size // block_size * block_size,
        )

        publish_tail = (
            save_partial_tail
            and not tracker.partial_tail_sent
            and num_prompt_tokens is not None
            and 0 < num_prompt_tokens <= input_token_len
            and tracker.max_offload_tokens != 0
        )
        skip_save = skip_save or (
            num_tokens_to_save < chunk_boundary and not publish_tail
        )
        # A ReqMeta must never carry both a save AND a load.
        # The save would also be wasted work — the bytes are being looked up
        # in the store right now. Later cached_reqs steps save new tokens
        # normally.
        if load_spec is not None and load_spec.can_load:
            skip_save = True
        if skip_save and load_spec is None:
            return None

        if not skip_save:
            tracker.num_saved_tokens = num_tokens_to_save
            tracker.partial_tail_sent |= publish_tail

        token_ids = None
        if tracker.token_ids and not skip_save:
            # Scheduler tracking continues while this job is handled by an
            # asynchronous worker, so metadata must own a stable snapshot.
            token_ids = tracker.token_ids[token_ids_start:num_tokens_to_save]

        if load_spec is not None and load_spec.can_load:
            logger.debug(
                "Scheduled to load %d tokens for request %s",
                load_spec.kvpool_cached_tokens,
                tracker.req_id,
            )
        else:
            load_spec = None

        logger.debug(
            "request:%s, meta save spec:%s, meta load spec:%s",
            tracker.req_id,
            not skip_save,
            load_spec,
        )
        return ReqMeta(
            req_id=tracker.req_id,
            token_len_chunk=num_tokens_to_save,
            block_ids=tracker.allocated_block_ids,
            can_save=not skip_save,
            load_spec=load_spec,
            block_hashes=block_hashes,
            token_ids=token_ids,
            token_ids_start=token_ids_start,
            num_prompt_tokens=num_prompt_tokens,
            prefill_end_tokens=tracker.prefill_end_tokens,
            completed_token_len=input_token_len,
            publish_partial_tail=publish_tail and not skip_save,
            max_offload_tokens=tracker.max_offload_tokens,
            first_storable_blocks=tracker.first_storable_blocks,
        )


@dataclass
class MooncakeStoreWorkerMetadata(KVConnectorWorkerMetadata):
    """Maps `ReqMeta.store_job_id` to the number of ranks done with that job."""

    completed_saves: dict[int, int] = field(default_factory=dict)

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "MooncakeStoreWorkerMetadata":
        assert isinstance(other, MooncakeStoreWorkerMetadata)
        for store_job_id, count in other.completed_saves.items():
            self.completed_saves[store_job_id] = (
                self.completed_saves.get(store_job_id, 0) + count
            )
        return self


class MooncakeStoreConnectorMetadata(KVConnectorMetadata):
    """Metadata passed from scheduler to worker."""

    def __init__(
        self,
        unfinished_request_ids: set[str],
        preempted_req_ids: set[str],
    ):
        self.requests: list[ReqMeta] = []
        self.unfinished_request_ids = unfinished_request_ids
        self.preempted_req_ids = preempted_req_ids
        # start_loads_early (load_start.py): this step's sequence number.
        self.step_seq: int | None = None

    def add_request(self, req_meta: ReqMeta) -> None:
        self.requests.append(req_meta)
