# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side control plane for execution auxiliary outputs."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import chain, islice
from typing import TYPE_CHECKING

import numpy as np

from vllm.distributed.kv_events import MEDIUM_CPU, BlockRemoved, BlockStored
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    get_routed_experts_bytes_per_token,
)
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import (
    maybe_convert_block_hash,
    resolve_kv_cache_block_sizes,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_events import ExternalBlockHash, KVCacheEvent
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


def retained_objects(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    *,
    include_active: bool = False,
) -> tuple[int, int]:
    """Number of hash-block objects whose routed experts the scheduler retains,
    plus, with `include_active`, room in the worker's store for the rows of
    requests in flight; and the tokens per object."""
    block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    hashes_per_block = block_size // hash_block_size
    num_blocks = kv_cache_config.num_blocks
    max_bytes = vllm_config.aux_output_config.max_bytes
    num_configured = 0
    if max_bytes is not None:
        object_nbytes = hash_block_size * get_routed_experts_bytes_per_token(
            vllm_config
        )
        num_configured = max(max_bytes // object_nbytes, 1)
    if vllm_config.aux_output_tracks_offload_residency:
        # Blocks the GPU or the CPU tier holds, plus a grace queue of
        # GPU-evicted blocks whose CPU store may still be in flight. Requests
        # in flight hold GPU blocks, so they add nothing; a smaller explicit
        # capacity would only make the store grow by copying.
        cpu_objects = _cpu_tier_objects(vllm_config, kv_cache_config, hash_block_size)
        num_retained = 2 * num_blocks * hashes_per_block + cpu_objects
        return max(num_retained, num_configured), hash_block_size
    num_active = num_blocks * hashes_per_block if include_active else 0
    if max_bytes is not None:
        return num_configured + num_active, hash_block_size
    if vllm_config.kv_transfer_config is not None:
        num_blocks *= 2
    return num_blocks * hashes_per_block + num_active, hash_block_size


def _cpu_tier_objects(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, hash_block_size: int
) -> int:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    offload_config = build_offloading_config(vllm_config, kv_cache_config)
    spec = CPUOffloadingSpec(offload_config)
    tokens_per_block = max(group.tokens_per_block for group in offload_config.groups)
    return spec.num_chunks * spec.blocks_per_chunk * tokens_per_block // hash_block_size


@dataclass(slots=True)
class PackedBlockHashes:
    """Contiguous, self-contained block hashes for scheduler-worker IPC."""

    data: bytes
    item_size: int

    def __iter__(self) -> Iterator[bytes]:
        for start in range(0, len(self.data), self.item_size):
            yield self.data[start : start + self.item_size]


@dataclass(slots=True)
class AuxOutputConnectorMetadata:
    generation: int
    requests: dict[str, int]
    block_hashes: dict[str, PackedBlockHashes]
    finished_requests: tuple[str, ...]
    retained_block_hashes: PackedBlockHashes | None = None
    released_block_hashes: PackedBlockHashes | None = None


@dataclass(slots=True)
class AuxRequestOutput:
    token_start: int
    rows: np.ndarray


class AuxOutputSchedulerConnector:
    """Build worker metadata without owning auxiliary output payloads or stores."""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        num_objects: int,
        *,
        cpu_offload: bool = False,
    ) -> None:
        # Number of hashes already sent to the worker for each active request.
        self._sent_hash_counts: dict[str, int] = {}
        # Terminal events are delivered with the next connector metadata.
        self._finished_requests: dict[str, PackedBlockHashes | None] = {}
        self._generation = 0
        self._cpu_offload = cpu_offload
        coordinator = kv_cache_manager.coordinator
        self._group_id = getattr(coordinator, "full_attention_group_id", None) or 0
        self._block_pool = kv_cache_manager.block_pool
        self._manager = coordinator.single_type_managers[self._group_id]
        self._block_size = self._manager.block_size
        self._hash_block_size = self._block_pool.hash_block_size
        self._scheduler_block_size = coordinator.scheduler_block_size
        self._kv_cached: OrderedDict[ExternalBlockHash, Sequence[BlockHash]] = (
            OrderedDict()
        )
        self._loading: dict[str, set[ExternalBlockHash]] = {}
        # KV blocks whose rows are not all here: loaded without rows, or
        # computed from mid-block on. Any other cached GPU block has rows.
        self._rowless: dict[ExternalBlockHash, BlockHash] = {}
        # First token each active request computes here.
        self._computed_from: dict[str, int] = {}
        self._capacity = num_objects // (self._block_size // self._hash_block_size)
        self._retained_hashes: list[bytes] = []
        self._released_hashes: list[bytes] = []
        # With CPU offload, a block keeps its rows while the GPU, the CPU tier
        # or a pending load holds it; GPU-evicted blocks wait in `_unheld` for
        # their CPU store event.
        self._cpu_cached: Counter[ExternalBlockHash] = Counter()
        self._loading_blocks: Counter[ExternalBlockHash] = Counter()
        self._unheld: OrderedDict[ExternalBlockHash, None] = OrderedDict()
        self._max_unheld = kv_cache_manager.kv_cache_config.num_blocks
        # Retained blocks by the hash of a partial tail inside them, which the
        # CPU tier stores under that inner hash.
        self._tail_blocks: dict[ExternalBlockHash, set[ExternalBlockHash]] = {}
        # Blocks each request's admission marked rowless and it has not loaded:
        # a restore that never lands leaves no GPU removal to clear the mark.
        self._admission_marks: dict[str, set[ExternalBlockHash]] = {}

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests: dict[str, Request],
    ) -> AuxOutputConnectorMetadata:
        """Build one step's incremental worker metadata."""
        if self._cpu_offload:
            # Release rows of this step's GPU evictions before the worker
            # stores new ones.
            for event in self._block_pool.kv_event_queue:
                if isinstance(event, BlockRemoved):
                    gpu_removal = self._is_gpu_removal(event)
                    for block in event.block_hashes:
                        if gpu_removal:
                            self._forget_rowless(block)
                        self._release_uncached(block)
        scheduled_requests: dict[str, int] = {}
        block_hashes_by_request: dict[str, PackedBlockHashes] = {}
        for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            self._sent_hash_counts.setdefault(request_id, 0)
            request = requests[request_id]
            self._computed_from.setdefault(request_id, request.num_computed_tokens)
            self._mark_mid_block_start(request)
            packed = self._take_new_hashes(
                request, request.num_computed_tokens + num_tokens
            )
            if packed is not None:
                block_hashes_by_request[request_id] = packed
            self._set_loading(request_id, set())
            if marks := self._admission_marks.get(request_id):
                marks.difference_update(
                    block
                    for block, _ in islice(
                        self._kv_blocks(request.block_hashes),
                        cdiv(request.num_computed_tokens, self._block_size),
                    )
                )
            scheduled_requests[request_id] = self._emit_start(request)
        # A settled token can complete a hash block after the next async schedule
        # was built. Send a hash-only update if the request was not rescheduled.
        if len(self._sent_hash_counts) != len(scheduled_requests):
            for request_id in self._sent_hash_counts:
                if request_id in scheduled_requests:
                    continue
                request = requests[request_id]
                packed = self._take_new_hashes(request, request.num_computed_tokens)
                if packed is not None:
                    block_hashes_by_request[request_id] = packed
        # Sending transfers ownership of these one-shot events.
        finished_requests = tuple(self._finished_requests)
        block_hashes_by_request.update(
            (request_id, block_hashes)
            for request_id, block_hashes in self._finished_requests.items()
            if block_hashes is not None
        )
        self._finished_requests = {}
        metadata = AuxOutputConnectorMetadata(
            self._generation,
            scheduled_requests,
            block_hashes_by_request,
            finished_requests,
            self._pack_hashes(self._retained_hashes),
            self._pack_hashes(self._released_hashes),
        )
        self._retained_hashes, self._released_hashes = [], []
        return metadata

    @staticmethod
    def _emit_start(request: Request) -> int:
        if request.num_output_tokens:
            return request.num_tokens - 1
        assert request.sampling_params is not None
        # A P/D prefiller may cut the prompt short of the requested start.
        return min(
            request.sampling_params.routed_experts_prompt_start,
            request.num_prompt_tokens,
        )

    def max_cache_hit(self, request: Request) -> int:
        num_blocks = 0
        for block, keys in self._kv_blocks(request.block_hashes):
            if block in self._kv_cached:
                self._kv_cached.move_to_end(block)
            elif block in self._rowless or not self._gpu_cached(keys[-1]):
                break
            num_blocks += 1
        # A hit needs rows only from the first returned position on.
        num_hit = max(num_blocks * self._block_size, self._emit_start(request))
        return min(num_hit, request.num_tokens - 1)

    def cap_external_hit(
        self, request: Request, num_local: int, num_external: int, admit: bool = True
    ) -> int:
        """How much of a KV connector hit keeps the routed experts the request
        returns. An admitted hit marks the blocks it loads without them."""
        num_hit = num_local + num_external
        if num_hit <= self._emit_start(request):
            if not admit:
                return num_external
            for block, keys in islice(
                self._kv_blocks(request.block_hashes),
                num_local // self._block_size,
                cdiv(num_hit, self._block_size),
            ):
                if block not in self._kv_cached:
                    self._rowless[block] = keys[-1]
                    if self._cpu_offload:
                        marks = self._admission_marks.setdefault(
                            request.request_id, set()
                        )
                        marks.add(block)
            return num_external
        if self._cpu_offload:
            max_hit = request.aux_output_external_hit_limit
            if max_hit is None:
                max_hit = self.max_cache_hit(request)
            # Routed experts are kept per hash block: a hit within them stays
            # as planned, a partial tail inside a KV block included.
            if num_hit <= max_hit and num_hit % self._hash_block_size == 0:
                return num_external
            # Only a plan of whole KV blocks can be cut short consistently.
            if num_hit % self._scheduler_block_size:
                return 0
            num_hit = round_down(min(num_hit, max_hit), self._scheduler_block_size)
            return max(num_hit - num_local, 0)
        if num_hit % self._block_size or num_hit > self.max_cache_hit(request):
            return 0
        return num_external

    def request_loading(self, request: Request, num_tokens: int) -> None:
        blocks = islice(
            self._kv_blocks(request.block_hashes), cdiv(num_tokens, self._block_size)
        )
        self._set_loading(request.request_id, {block for block, _ in blocks})

    def _set_loading(self, request_id: str, loading: set[ExternalBlockHash]) -> None:
        previous = self._loading.pop(request_id, set())
        if loading:
            self._loading[request_id] = loading
        if self._cpu_offload:
            self._loading_blocks.subtract(previous - loading)
            self._loading_blocks.update(loading - previous)
            for block in previous | loading:
                if self._loading_blocks[block] <= 0:
                    del self._loading_blocks[block]
                self._release_uncached(block)

    def update_kv_cache_events(self, events: Iterable[KVCacheEvent]) -> None:
        """Follow GPU and CPU-tier residency from one step's KV cache events."""
        if not self._cpu_offload:
            return
        for event in events:
            if not isinstance(event, (BlockStored, BlockRemoved)):
                continue
            on_cpu = event.medium == MEDIUM_CPU and event.group_idx == self._group_id
            gpu_removal = self._is_gpu_removal(event)
            for block in event.block_hashes:
                if gpu_removal:
                    self._forget_rowless(block)
                if on_cpu:
                    self._cpu_cached[block] += (
                        1 if isinstance(event, BlockStored) else -1
                    )
                    if self._cpu_cached[block] <= 0:
                        del self._cpu_cached[block]
                        self._release_uncached(block, now=True)
                        for owner in list(self._tail_blocks.get(block, ())):
                            self._release_uncached(owner)
                self._release_uncached(block)

    def reset_connector_cache(self) -> None:
        """Forget the CPU tier after the KV connector dropped it."""
        if not self._cpu_offload:
            return
        self._cpu_cached.clear()
        for block in list(self._kv_cached):
            self._release_uncached(block, now=True)

    def _release_uncached(self, block: ExternalBlockHash, now: bool = False) -> None:
        keys = self._kv_cached.get(block)
        if not keys:
            return
        if self._held(block, keys):
            self._unheld.pop(block, None)
        elif now:
            self._unheld.pop(block, None)
            self._release(block)
        else:
            # A CPU store may still be in flight after a GPU eviction.
            self._unheld[block] = None
            while len(self._unheld) > self._max_unheld:
                victim, _ = self._unheld.popitem(last=False)
                # The oldest block may be held again by now, e.g. cached on
                # the GPU before its event arrives; its rows then stay.
                victim_keys = self._kv_cached.get(victim)
                if victim_keys and not self._held(victim, victim_keys):
                    self._release(victim)

    def _retain(self, block: ExternalBlockHash, keys: Sequence[BlockHash]) -> None:
        self._kv_cached[block] = keys
        self._retained_hashes.extend(keys)
        if self._cpu_offload:
            for key in keys[:-1]:
                tail = maybe_convert_block_hash(key)
                self._tail_blocks.setdefault(tail, set()).add(block)

    def _release(self, block: ExternalBlockHash) -> None:
        keys = self._kv_cached.pop(block)
        self._released_hashes.extend(keys)
        for key in keys[:-1] if self._cpu_offload else ():
            tail = maybe_convert_block_hash(key)
            if owners := self._tail_blocks.get(tail):
                owners.discard(block)
                if not owners:
                    del self._tail_blocks[tail]

    def _held(self, block: ExternalBlockHash, keys: Sequence[BlockHash]) -> bool:
        """Whether the GPU, a pending load or the CPU tier (the block, or a
        partial tail inside it) holds the block."""
        return (
            block in self._cpu_cached
            or bool(self._gpu_cached(keys[-1]))
            or block in self._loading_blocks
            or any(maybe_convert_block_hash(k) in self._cpu_cached for k in keys[:-1])
        )

    def _mark_mid_block_start(self, request: Request) -> None:
        """The block a request starts computing inside has no rows here for its
        earlier tokens. Mark it once its hash exists, before the scheduler can
        cache it, unless retained rows cover it."""
        computed_from = self._computed_from.get(request.request_id)
        if computed_from is None:
            return
        index, offset = divmod(computed_from, self._block_size)
        last = (index + 1) * (self._block_size // self._hash_block_size) - 1
        if offset and last < len(request.block_hashes):
            block_hash = request.block_hashes[last]
            block = maybe_convert_block_hash(block_hash)
            if block not in self._kv_cached:
                self._rowless[block] = block_hash

    def _is_gpu_removal(self, event: KVCacheEvent) -> bool:
        return (
            isinstance(event, BlockRemoved)
            and event.medium != MEDIUM_CPU
            and event.group_idx in (None, self._group_id)
        )

    def _forget_rowless(self, block: ExternalBlockHash) -> None:
        """A block that left the GPU is no longer cached without rows, unless
        a pending load is bringing it back without them."""
        block_hash = self._rowless.get(block)
        if (
            block_hash is not None
            and not self._gpu_cached(block_hash)
            and block not in self._loading_blocks
        ):
            del self._rowless[block]

    def _release_unheld(self) -> None:
        loading = set().union(*self._loading.values())
        if len(self._rowless) > self._capacity:
            self._rowless = {
                block: block_hash
                for block, block_hash in self._rowless.items()
                if block in loading or self._gpu_cached(block_hash)
            }
        excess = len(self._kv_cached) - self._capacity
        if excess <= 0:
            return
        victims = []
        for block, keys in self._kv_cached.items():
            if block not in loading and not self._gpu_cached(keys[-1]):
                victims.append(block)
                if len(victims) == excess:
                    break
        for block in victims:
            self._release(block)

    def _gpu_cached(self, block_hash: BlockHash) -> list[KVCacheBlock] | None:
        return self._manager.block_pool.get_cached_block(block_hash, [self._group_id])

    def _kv_blocks(
        self, hashes: Sequence[BlockHash]
    ) -> Iterator[tuple[ExternalBlockHash, Sequence[BlockHash]]]:
        step = self._block_size // self._hash_block_size
        for end in range(step, len(hashes) + 1, step):
            yield maybe_convert_block_hash(hashes[end - 1]), hashes[end - step : end]

    def take_output(
        self,
        request: Request,
        output: dict[str, AuxRequestOutput] | None,
    ) -> np.ndarray | None:
        """Return the accepted R3 rows for one scheduled request."""
        request_id = request.request_id
        self._mark_mid_block_start(request)
        assert output is not None and request_id in output, (
            f"auxiliary output worker output is missing {request_id}"
        )
        request_output = output[request_id]
        token_end = request.num_tokens - 1
        local_end = token_end - request_output.token_start
        if local_end < 0:
            assert not request.is_finished(), (
                "finished auxiliary output output has no accepted token range: "
                f"request={request_id}, token_end={token_end}, "
                f"output_start={request_output.token_start}, "
                "output_end="
                f"{request_output.token_start + len(request_output.rows)}"
            )
            return None
        assert local_end <= len(request_output.rows), (
            "auxiliary output worker output has an invalid token range: "
            f"request={request_id}, token_end={token_end}, "
            f"output_start={request_output.token_start}, "
            f"output_end={request_output.token_start + len(request_output.rows)}"
        )
        return request_output.rows[:local_end]

    def request_finished(self, request: Request) -> None:
        """Queue a request's terminal event and final block hashes."""
        request_id = request.request_id
        self._set_loading(request_id, set())
        if request_id in self._sent_hash_counts:
            # The next metadata delivers this terminal event to the worker.
            self._finished_requests[request_id] = self._take_new_hashes(
                request, request.num_computed_tokens
            )
            del self._sent_hash_counts[request_id]
        self._mark_mid_block_start(request)
        computed_from = self._computed_from.pop(request_id, request.num_tokens)
        num_blocks = request.num_computed_tokens // self._block_size
        blocks = islice(self._kv_blocks(request.block_hashes), num_blocks)
        for index, (block, keys) in enumerate(blocks):
            if index * self._block_size >= computed_from:
                self._rowless.pop(block, None)
            if (
                block not in self._kv_cached
                and block not in self._rowless
                and (self._gpu_cached(keys[-1]) or block in self._cpu_cached)
            ):
                self._retain(block, keys)
        if self._cpu_offload:
            # After retention, which these marks keep from claiming rows; marks
            # of GPU-cached or still-loading blocks stay.
            for block in self._admission_marks.pop(request_id, ()):
                self._forget_rowless(block)
        else:
            self._release_unheld()

    @staticmethod
    def _pack_hashes(hashes: Sequence[bytes]) -> PackedBlockHashes | None:
        if not hashes:
            return None
        return PackedBlockHashes(b"".join(hashes), len(hashes[0]))

    def _take_new_hashes(
        self, request: Request, num_computed_tokens: int
    ) -> PackedBlockHashes | None:
        block_hashes = request.block_hashes
        num_sent = self._sent_hash_counts[request.request_id]
        assert num_sent <= len(block_hashes), "KV block-hash history shrank"
        num_keyed = min(len(block_hashes), num_computed_tokens // self._hash_block_size)
        if num_keyed <= num_sent:
            return None
        self._sent_hash_counts[request.request_id] = num_keyed
        return self._pack_hashes(block_hashes[num_sent:num_keyed])

    def reset(self) -> None:
        """Start a new auxiliary output namespace after a prefix-cache reset."""
        # The worker drops temporary state on generation changes; resend hashes.
        self._sent_hash_counts.clear()
        self._computed_from.clear()
        self._finished_requests.clear()
        self._generation += 1
        self._released_hashes.extend(chain.from_iterable(self._kv_cached.values()))
        self._kv_cached.clear()
        self._rowless.clear()
        if self._cpu_offload:
            self._cpu_cached.clear()
            self._loading.clear()
            self._loading_blocks.clear()
            self._unheld.clear()
            self._tail_blocks.clear()
            self._admission_marks.clear()
