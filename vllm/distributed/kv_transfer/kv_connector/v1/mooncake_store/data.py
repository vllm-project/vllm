# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Data classes for MooncakeStoreConnector."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from vllm.distributed.kv_transfer.kv_connector.store.interface import StoreLoadJob
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    StoreLayout,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import KVCacheConfig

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


class ChunkedTokenDatabase:
    """Enumerates Store chunks and their prefix hashes."""

    def __init__(
        self,
        metadata: KeyMetadata,
        chunk_size: int,
        store_layout: StoreLayout,
    ):
        self.metadata = metadata
        self.chunk_size = chunk_size
        self.hash_block_size = store_layout.hash_block_size
        if self.chunk_size % self.hash_block_size != 0:
            raise ValueError(
                f"chunk_size ({self.chunk_size}) must be a multiple of "
                f"hash_block_size ({self.hash_block_size})"
            )
        self.store_layout = store_layout

    def process_tokens(
        self,
        token_len: int,
        block_hashes: Sequence[BlockHash],
        mask_num: int = 0,
        *,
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
        for chunk_id in range(start_chunk, max_chunks):
            if chunk_id % put_step != put_step_rank:
                continue
            start_idx = chunk_id * self.chunk_size
            end_idx = min(start_idx + self.chunk_size, token_len)
            yield start_idx, end_idx, block_hashes[end_idx // self.hash_block_size - 1]


def store_group_index(kv_cache_config: KVCacheConfig) -> dict[int, int]:
    """KV cache group id -> index of its store group, for the groups the store
    holds."""
    return {
        group_id: store_group_id
        for store_group_id, group_id in enumerate(
            kv_cache_config.prefix_cacheable_group_ids
        )
    }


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

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        block_size: int,
        hash_block_size: int,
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
        if num_tokens_to_save < chunk_boundary and not publish_tail:
            return None
        tracker.num_saved_tokens = num_tokens_to_save
        tracker.partial_tail_sent |= publish_tail

        token_ids = None
        if tracker.token_ids:
            # Scheduler tracking continues while this job is handled by an
            # asynchronous worker, so metadata must own a stable snapshot.
            token_ids = tracker.token_ids[token_ids_start:num_tokens_to_save]

        logger.debug("request:%s, saving %d tokens", tracker.req_id, num_tokens_to_save)
        return ReqMeta(
            req_id=tracker.req_id,
            token_len_chunk=num_tokens_to_save,
            block_ids=tracker.allocated_block_ids,
            can_save=True,
            block_hashes=block_hashes,
            token_ids=token_ids,
            token_ids_start=token_ids_start,
            num_prompt_tokens=num_prompt_tokens,
            prefill_end_tokens=tracker.prefill_end_tokens,
            completed_token_len=input_token_len,
            publish_partial_tail=publish_tail,
            max_offload_tokens=tracker.max_offload_tokens,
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

    def __init__(self, preempted_req_ids: set[str]):
        self.requests: list[ReqMeta] = []
        self.loads: list[StoreLoadJob] = []
        self.preempted_req_ids = preempted_req_ids

    def add_request(self, req_meta: ReqMeta) -> None:
        self.requests.append(req_meta)
