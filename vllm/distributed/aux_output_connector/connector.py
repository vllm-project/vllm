# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side control plane for execution auxiliary outputs."""

from __future__ import annotations

import copy
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np

import vllm.envs as envs
from vllm.distributed.aux_output_connector.object_store import (
    aux_salt_dir,
    client_cache_salt,
)
from vllm.distributed.aux_output_connector.params import aux_output_window
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    get_routed_experts_bytes_per_token,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.kv_cache_interface import get_reusable_prefix_length
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from queue import Queue

    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


def send_listed_abort_outputs(
    requests: list[Request],
    output_queue: Queue[tuple[int, EngineCoreOutputs] | bytes],
) -> list[Request]:
    """Send the final outputs of the aborted requests that have an object
    listing, with it, and return the other requests."""
    outputs: defaultdict[int, list[EngineCoreOutput]] = defaultdict(list)
    unlisted = []
    for request in requests:
        if request.aux_objects is None:
            unlisted.append(request)
            continue
        outputs[request.client_index].append(
            EngineCoreOutput(
                request.request_id,
                [],
                finish_reason=FinishReason.ABORT,
                aux_objects=request.aux_objects,
            )
        )
    for client_index, client_outputs in outputs.items():
        finished = {output.request_id for output in client_outputs}
        eco = EngineCoreOutputs(finished_requests=finished, outputs=client_outputs)
        output_queue.put_nowait((client_index, eco))
    return unlisted


def object_put_timeout_s() -> float:
    """Seconds an object write may take from being queued: 80% of the
    execute-model timeout, so that a step waiting on a full queue returns in
    time."""
    return 0.8 * envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS


def retained_objects(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> tuple[int, int]:
    """Number of hash-block objects whose routed experts the scheduler retains
    and the worker stores, and the tokens per object."""
    block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    max_bytes = vllm_config.aux_output_config.max_bytes
    if max_bytes is not None:
        object_nbytes = hash_block_size * get_routed_experts_bytes_per_token(
            vllm_config
        )
        return max(max_bytes // object_nbytes, 1), hash_block_size
    num_blocks = kv_cache_config.num_blocks
    if vllm_config.kv_transfer_config is not None:
        num_blocks *= 2
    num_tokens = num_blocks * block_size + _cpu_tier_tokens(
        vllm_config, kv_cache_config, block_size
    )
    return num_tokens // hash_block_size, hash_block_size


def _cpu_tier_tokens(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    block_size: int,
    transfer: Any | None = None,
) -> int:
    """Tokens held by a local CPU KV offload tier, or 0 for remote/disk tiers."""
    if transfer is None:
        transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return 0
    connector = getattr(transfer, "kv_connector", None)
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}

    if connector == "MultiConnector":
        from vllm.config.kv_transfer import KVTransferConfig

        engine_id = getattr(transfer, "engine_id", None)
        total = 0
        for child in extra.get("connectors", ()):
            total += _cpu_tier_tokens(
                vllm_config,
                kv_cache_config,
                block_size,
                KVTransferConfig(engine_id=engine_id, **child),
            )
        return total

    if connector == "OffloadingConnector":
        if not extra.get("cpu_bytes_to_use"):
            return 0
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
            build_offloading_config,
        )
        from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
        from vllm.v1.kv_offload.factory import OffloadingSpecFactory

        spec_cls = OffloadingSpecFactory.get_spec_cls(extra)
        if not issubclass(spec_cls, CPUOffloadingSpec):
            return 0
        cfg_view = vllm_config
        if transfer is not vllm_config.kv_transfer_config:
            cfg_view = copy.copy(vllm_config)
            cfg_view.kv_transfer_config = transfer
        spec = spec_cls(build_offloading_config(cfg_view, kv_cache_config))
        return (
            spec.num_chunks
            * spec.blocks_per_chunk
            * max(spec.tokens_per_block, default=0)
        )

    if connector == "SimpleCPUOffloadConnector":
        if (
            not vllm_config.cache_config.enable_prefix_caching
            or extra.get("kv_offload_backend", "cpu") != "cpu"
        ):
            return 0
        num_cpu_blocks = extra.get("num_cpu_blocks")
        if num_cpu_blocks is None:
            from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
                DEFAULT_CPU_CAPACITY_BYTES,
            )
            from vllm.v1.simple_kv_offload.sizing import num_offload_blocks

            per_rank = (
                int(extra["cpu_bytes_to_use_per_rank"])
                if "cpu_bytes_to_use_per_rank" in extra
                else int(extra.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES))
                // vllm_config.parallel_config.world_size
            )
            if per_rank <= 0:
                return 0
            num_cpu_blocks = num_offload_blocks(kv_cache_config, per_rank)
        elif type(num_cpu_blocks) is not int or num_cpu_blocks <= 0:
            return 0
        return num_cpu_blocks * block_size

    return 0


def create_aux_output_scheduler_connector(
    vllm_config: VllmConfig, kv_cache_manager: KVCacheManager
) -> AuxOutputSchedulerConnector:
    """The scheduler connector of the instance's delivery: objects when
    `AuxOutputConfig.object_key_prefix` is set, else inline rows."""
    key_prefix = vllm_config.aux_output_config.object_key_prefix
    if key_prefix is not None:
        return ObjectAuxOutputSchedulerConnector(kv_cache_manager, key_prefix)
    num_objects = retained_objects(vllm_config, kv_cache_manager.kv_cache_config)[0]
    return InlineAuxOutputSchedulerConnector(kv_cache_manager, num_objects)


AuxObject = tuple[str, int, int]
"""`(key, start, end)`: positions `[start, end)` are the first `end - start`
rows of the object `key`, whose first position is `start`."""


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
    # Object delivery: requests whose worker keeps the rows they compute from
    # now on, in a new run; the objects to write from them; positions per
    # object.
    object_runs: list[str] | None = None
    object_writes: dict[str, list[AuxObject]] | None = None
    object_block_size: int = 0
    object_windows: dict[str, tuple[int, int]] | None = None


@dataclass(slots=True)
class AuxRequestOutput:
    token_start: int
    rows: np.ndarray


class AuxOutputSchedulerConnector(ABC):
    """Build worker metadata without owning auxiliary output payloads or stores.
    An instance delivers every request's rows one way, chosen at construction
    by `create_aux_output_scheduler_connector`."""

    def __init__(self, kv_cache_manager: KVCacheManager) -> None:
        # Terminal events are delivered with the next connector metadata.
        self._finished_requests: dict[str, PackedBlockHashes | None] = {}
        self._generation = 0
        self._kv_cache_manager = kv_cache_manager
        self._group_id = next(
            (
                idx
                for idx, group in enumerate(
                    kv_cache_manager.kv_cache_config.kv_cache_groups
                )
                if issubclass(group.manager_cls, FullAttentionManager)
            ),
            0,
        )
        self._block_size = kv_cache_manager.group_block_sizes[self._group_id]
        self._hash_block_size = kv_cache_manager.hash_block_size

    @abstractmethod
    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests: dict[str, Request],
    ) -> AuxOutputConnectorMetadata:
        """Build one step's incremental worker metadata."""

    def flush_metadata(self) -> AuxOutputConnectorMetadata | None:
        """Metadata that hands the worker the writes due when the engine
        pauses, which no step would send before it resumes. `None` for inline
        rows."""
        return None

    @abstractmethod
    def max_cache_hit(self, request: Request) -> int: ...

    @abstractmethod
    def cap_external_hit(
        self, request: Request, num_local: int, num_external: int
    ) -> int: ...

    @abstractmethod
    def request_loading(self, request: Request, num_tokens: int) -> None: ...

    @abstractmethod
    def take_output(
        self,
        request: Request,
        output: dict[str, AuxRequestOutput] | None,
    ) -> np.ndarray | None:
        """Return the accepted R3 rows for one scheduled request."""

    @abstractmethod
    def request_finished(self, request: Request) -> None:
        """Queue a request's terminal event."""

    @abstractmethod
    def objects_dropped(self, keys: list[str] | None) -> None:
        """Note the objects the writer dropped."""

    @abstractmethod
    def loads_failed(self, request_ids: set[str]) -> None:
        """Note the requests about to end with an error because KV they hold
        failed to load."""

    def reset(self, *, clear_dropped: bool = True) -> None:
        """Start a new auxiliary output namespace after a prefix-cache reset."""
        self._finished_requests.clear()
        self._generation += 1

    def _take_metadata(
        self,
        scheduled_requests: dict[str, int],
        block_hashes_by_request: dict[str, PackedBlockHashes],
        **fields: Any,
    ) -> AuxOutputConnectorMetadata:
        # Sending transfers ownership of these one-shot events.
        finished_requests = tuple(self._finished_requests)
        block_hashes_by_request.update(
            (request_id, block_hashes)
            for request_id, block_hashes in self._finished_requests.items()
            if block_hashes is not None
        )
        self._finished_requests = {}
        return AuxOutputConnectorMetadata(
            self._generation,
            scheduled_requests,
            block_hashes_by_request,
            finished_requests,
            **fields,
        )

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


class InlineAuxOutputSchedulerConnector(AuxOutputSchedulerConnector):
    """Return rows inline, retained alongside the GPU prefix cache."""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        num_objects: int,
    ) -> None:
        super().__init__(kv_cache_manager)
        # Number of hashes already sent to the worker for each active request.
        self._sent_hash_counts: dict[str, int] = {}
        # Retained worker hash objects in LRU order -> backing GPU cache block.
        self._retained: OrderedDict[BlockHash, BlockHash] = OrderedDict()
        self._loading: dict[str, set[BlockHash]] = {}
        # KV blocks whose rows are not all here: loaded without rows, or
        # computed from mid-block on. Any other cached GPU block has rows.
        self._rowless: set[BlockHash] = set()
        # First token each active request computes here.
        self._computed_from: dict[str, int] = {}
        self._hashes_per_block = self._block_size // self._hash_block_size
        self._capacity = num_objects
        self._retained_hashes: list[bytes] = []
        self._released_hashes: list[bytes] = []

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests: dict[str, Request],
    ) -> AuxOutputConnectorMetadata:
        """Build one step's incremental worker metadata."""
        scheduled_requests: dict[str, int] = {}
        block_hashes_by_request: dict[str, PackedBlockHashes] = {}
        for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            self._sent_hash_counts.setdefault(request_id, 0)
            request = requests[request_id]
            if request_id not in self._computed_from:
                self._computed_from[request_id] = request.num_computed_tokens
                self._mark_partial_block_rowless(request, request.num_computed_tokens)
            packed = self._take_new_hashes(
                request, request.num_computed_tokens + num_tokens
            )
            if packed is not None:
                block_hashes_by_request[request_id] = packed
            self._loading.pop(request_id, None)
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
        metadata = self._take_metadata(
            scheduled_requests,
            block_hashes_by_request,
            retained_block_hashes=self._pack_hashes(self._retained_hashes),
            released_block_hashes=self._pack_hashes(self._released_hashes),
        )
        self._retained_hashes, self._released_hashes = [], []
        return metadata

    def max_cache_hit(self, request: Request) -> int:
        num_blocks = 0
        for block, keys in self._kv_blocks(request.block_hashes):
            if all(key in self._retained for key in keys):
                for key in keys:
                    self._retained.move_to_end(key)
            elif block in self._rowless or not self._gpu_cached(block):
                break
            num_blocks += 1
        num_hit = num_blocks * self._block_size
        if self._hashes_per_block > 1:
            start = num_blocks * self._hashes_per_block
            end = min(len(request.block_hashes), start + self._hashes_per_block - 1)
            for index in range(start, end):
                key = request.block_hashes[index]
                if key not in self._retained:
                    break
                self._retained.move_to_end(key)
                num_hit = (index + 1) * self._hash_block_size
        # A hit needs rows only from the first returned position on.
        num_hit = max(num_hit, self._emit_start(request))
        return min(num_hit, request.num_tokens - 1)

    def cap_external_hit(
        self, request: Request, num_local: int, num_external: int
    ) -> int:
        num_hit = num_local + num_external
        # A whole-prompt load (P/D) still recomputes the last prompt token.
        if min(num_hit, request.num_tokens - 1) <= self._emit_start(request):
            for block, keys in islice(
                self._kv_blocks(request.block_hashes),
                num_local // self._block_size,
                cdiv(num_hit, self._block_size),
            ):
                if not all(key in self._retained for key in keys):
                    self._rowless.add(block)
        elif num_hit % self._block_size or num_hit > self.max_cache_hit(request):
            if num_external:
                logger.warning_once(
                    "Routed experts: refused a KV connector hit past "
                    "routed_experts_prompt_start, which needs this engine to "
                    "hold the routed experts of every block it loads; the "
                    "request computes those tokens again. Set "
                    "routed_experts_prompt_start to the number of tokens whose "
                    "routed experts the client already holds; if their rows "
                    "were evicted for capacity, a larger --aux-output-config "
                    "max_bytes also keeps these hits."
                )
            return 0
        return num_external

    def request_loading(self, request: Request, num_tokens: int) -> None:
        blocks = islice(
            self._kv_blocks(request.block_hashes), cdiv(num_tokens, self._block_size)
        )
        self._loading[request.request_id] = {block for block, _ in blocks}

    def _release_unheld(self) -> None:
        loading = set().union(*self._loading.values())
        if len(self._rowless) > self._capacity // self._hashes_per_block:
            self._rowless = {
                block
                for block in self._rowless
                if block in loading or self._gpu_cached(block)
            }
        excess = len(self._retained) - self._capacity
        if excess <= 0:
            return
        victims = []
        for key, block in self._retained.items():
            if block not in loading and not self._gpu_cached(block):
                victims.append(key)
                if len(victims) == excess:
                    break
        for key in victims:
            del self._retained[key]
        self._released_hashes.extend(victims)

    def _gpu_cached(self, block_hash: BlockHash) -> bool:
        return self._kv_cache_manager.has_cached_block(block_hash, self._group_id)

    def _mark_partial_block_rowless(self, request: Request, computed_from: int) -> None:
        # A block started mid-block has no rows for its leading tokens unless
        # every hash block in the attention block is already retained.
        index, offset = divmod(computed_from, self._block_size)
        if not offset:
            return
        first = index * self._hashes_per_block
        last = first + self._hashes_per_block - 1
        if last < len(request.block_hashes):
            keys = request.block_hashes[first : last + 1]
            if not all(key in self._retained for key in keys):
                self._rowless.add(keys[-1])

    def _kv_blocks(
        self, hashes: Sequence[BlockHash]
    ) -> Iterator[tuple[BlockHash, Sequence[BlockHash]]]:
        step = self._hashes_per_block
        for end in range(step, len(hashes) + 1, step):
            yield hashes[end - 1], hashes[end - step : end]

    def take_output(
        self,
        request: Request,
        output: dict[str, AuxRequestOutput] | None,
    ) -> np.ndarray | None:
        """Return the accepted R3 rows for one scheduled request."""
        request_id = request.request_id
        self._mark_partial_block_rowless(
            request, self._computed_from.get(request_id, 0)
        )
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
        self._loading.pop(request_id, None)
        if request_id in self._sent_hash_counts:
            # The next metadata delivers this terminal event to the worker.
            self._finished_requests[request_id] = self._take_new_hashes(
                request, request.num_computed_tokens
            )
            del self._sent_hash_counts[request_id]
        computed_from = self._computed_from.pop(request_id, request.num_tokens)
        num_blocks = request.num_computed_tokens // self._block_size
        blocks = islice(self._kv_blocks(request.block_hashes), num_blocks)
        for index, (block, keys) in enumerate(blocks):
            if block in self._rowless and self._has_inherited_rows(
                keys, index * self._block_size, computed_from
            ):
                self._rowless.remove(block)
            if block not in self._rowless:
                self._retain_cached(keys)
        if self._hashes_per_block > 1:
            self._retain_prompt_tail(request, computed_from)
        self._release_unheld()

    def _retain_cached(self, keys: Sequence[BlockHash]) -> None:
        block = keys[-1]
        if not self._gpu_cached(block):
            return
        for key in keys:
            if key not in self._retained:
                self._retained_hashes.append(key)
            self._retained[key] = block
            self._retained.move_to_end(key)

    def _has_inherited_rows(
        self, keys: Sequence[BlockHash], block_start: int, computed_from: int
    ) -> bool:
        inherited = cdiv(max(0, computed_from - block_start), self._hash_block_size)
        return all(key in self._retained for key in keys[:inherited])

    def _retain_prompt_tail(self, request: Request, computed_from: int) -> None:
        end = get_reusable_prefix_length(
            request.num_prompt_tokens,
            self._kv_cache_manager.num_hash_lookahead_tokens,
            self._hash_block_size,
        )
        count = end // self._hash_block_size
        tail = count % self._hashes_per_block
        if (
            not tail
            or end > request.num_computed_tokens - request.num_in_flight_tokens
            or count > len(request.block_hashes)
        ):
            return
        keys = request.block_hashes[count - tail : count]
        if self._has_inherited_rows(
            keys, end - tail * self._hash_block_size, computed_from
        ):
            self._retain_cached(keys)

    def objects_dropped(self, keys: list[str] | None) -> None:
        """No objects are written."""

    def loads_failed(self, request_ids: set[str]) -> None:
        """Rows computed over KV that failed to load are not returned: the
        requests end with an error."""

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

    def reset(self, *, clear_dropped: bool = True) -> None:
        super().reset(clear_dropped=clear_dropped)
        # The worker drops temporary state on generation changes; resend hashes.
        self._sent_hash_counts.clear()
        self._computed_from.clear()
        self._released_hashes.extend(self._retained)
        self._retained.clear()
        self._rowless.clear()


@dataclass(slots=True)
class _ObjectRequest:
    request: Request
    # Key directory of its objects, from its client cache salt.
    salt_dir: str
    prompt_start: int
    # Start of its current run, end of the spans its runs wrote, and
    # positions computed when it was last preempted.
    start: int = 0
    written: int = 0
    computed: int = 0
    running: bool = False
    in_worker: bool = False
    # Finite windows only: their end, and the private objects written so far.
    emit_end: int | None = None
    listing: list[AuxObject] = field(default_factory=list)


class ObjectAuxOutputSchedulerConnector(AuxOutputSchedulerConnector):
    """Deliver every request's rows as shared objects, keyed
    `<key_prefix>/<salt dir>/<block hash>` with the key directory of its client
    cache salt (`aux_salt_dir`), and list them in its final output."""

    def __init__(self, kv_cache_manager: KVCacheManager, key_prefix: str) -> None:
        super().__init__(kv_cache_manager)
        if not kv_cache_manager.enable_caching:
            raise ValueError("AuxOutputConfig.object_key_prefix needs prefix caching.")
        if any(
            group.prefix_replay_tokens
            for group in kv_cache_manager.kv_cache_config.kv_cache_groups
        ):
            raise ValueError(
                "AuxOutputConfig.object_key_prefix does not support prefix "
                "replay: pass --no-swa-bounded-replay."
            )
        # Positions per object: every prefix-cache hit ends on an object
        # boundary.
        self._object_size = (
            self._hash_block_size
            if kv_cache_manager.enable_partial_hash_hits
            else self._block_size
        )
        self._key_prefix = key_prefix
        self._requests: dict[str, _ObjectRequest] = {}
        self._runs: list[str] = []
        self._writes: dict[str, list[AuxObject]] = {}
        self._dropped: set[bytes] = set()

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests: dict[str, Request],
    ) -> AuxOutputConnectorMetadata:
        """Build one step's incremental worker metadata."""
        for request_id in scheduler_output.num_scheduled_tokens:
            self._start_run(requests[request_id])
        return self._take_object_metadata()

    def flush_metadata(self) -> AuxOutputConnectorMetadata | None:
        return self._take_object_metadata()

    def _take_object_metadata(self) -> AuxOutputConnectorMetadata:
        size = self._object_size
        for state in self._requests.values():
            # Only settled steps publish; most steps complete no span.
            target = state.written - state.written % size + size
            if state.emit_end is not None:
                target = min(target, state.emit_end)
            if (
                state.running
                and state.written < target
                and (settled := self._settled(state.request)) >= target
            ):
                self._write_blocks(state, settled)
        metadata = self._take_metadata(
            {},
            {},
            object_runs=self._runs or None,
            object_writes=self._writes or None,
            object_block_size=size,
            object_windows={
                r: (state.prompt_start, state.emit_end)
                for r in self._runs
                if (state := self._requests[r]).emit_end is not None
            }
            or None,
        )
        self._runs, self._writes = [], {}
        return metadata

    def _start_run(self, request: Request) -> None:
        """Start a run of a scheduled request, in which the worker keeps the
        rows it computes. A preempted request runs again from its
        prefix-cache hit, a span boundary: the positions after it are
        computed again, and their rows replace the earlier ones, as for inline
        rows. The blocks before it were written at the preemption. A hit of
        the whole prompt computes its last position again; the run starts at
        the end of the hit, so that row is neither written nor listed."""
        state = self._requests.get(request.request_id)
        if state is None:
            params = request.sampling_params
            assert params is not None
            salt_dir = aux_salt_dir(client_cache_salt(request.cache_salt))
            start, end = aux_output_window(params) or (params.aux_output_start, None)
            if start is None:
                start = self._emit_start(request)
            state = _ObjectRequest(request, salt_dir, start, emit_end=end)
            self._requests[request.request_id] = state
        if state.running:
            return
        state.running = state.in_worker = True
        start = request.num_computed_tokens
        if state.emit_end is None:
            start = round_up(start, self._object_size)
        else:
            start = max(start, state.prompt_start)
        state.start = state.written = start
        state.listing.clear()
        self._runs.append(request.request_id)

    def _object_key(self, state: _ObjectRequest, start: int) -> str:
        block_hash = state.request.block_hashes[
            (start + self._object_size) // self._hash_block_size - 1
        ]
        return f"{self._key_prefix}/{state.salt_dir}/{block_hash.hex()}"

    def _write_blocks(self, state: _ObjectRequest, limit: int) -> None:
        """Write the full spans of the current run that end at `limit` or
        before and are hashed, whatever any KV cache group keeps: every span
        another request can hit was computed by a run that writes it."""
        if state.emit_end is not None:
            end = min(limit, state.request.num_tokens - 1, state.emit_end)
            if end != state.emit_end:
                end -= end % self._object_size
            self._write_window(state, end)
            return
        request, size = state.request, self._object_size
        end = min(limit, len(request.block_hashes) * self._hash_block_size)
        writes = [
            (self._object_key(state, start), start, start + size)
            for start in range(state.written, end - end % size, size)
        ]
        if writes:
            self._writes.setdefault(request.request_id, []).extend(writes)
            state.written = writes[-1][2]
            if self._dropped:
                self._dropped.difference_update(
                    bytes.fromhex(key.rpartition("/")[2]) for key, _, _ in writes
                )

    def _write_window(self, state: _ObjectRequest, end: int) -> None:
        size = self._object_size
        while state.written < end:
            stop = min(end, state.written - state.written % size + size)
            key = f"{self._key_prefix}/{state.salt_dir}/tail-{uuid.uuid4().hex}"
            span = (key, state.written, stop)
            state.listing.append(span)
            self._writes.setdefault(state.request.request_id, []).append(span)
            state.written = stop

    def _end_run(
        self, state: _ObjectRequest, end: int, limit: int, tail: bool = True
    ) -> list[AuxObject]:
        """End the run of a finished request: write its blocks up to `limit`,
        and list its positions from the block holding its prompt start up to
        `end`. A listing names only objects that are written: the blocks the
        run wrote, one object per span, and one tail object, written from the
        run's rows, for the positions after them. A run that holds no rows,
        or none before `end`, lists its written blocks up to `end` and no
        tail."""
        request = state.request
        end = min(end, request.num_tokens - 1)
        if state.emit_end is not None:
            end = min(end, state.emit_end)
            self._write_blocks(state, min(limit, end))
            if tail:
                self._write_window(state, end)
            return [
                (key, start, min(stop, end))
                for key, start, stop in state.listing
                if start < end
            ]
        self._write_blocks(state, limit)
        size = self._object_size
        first = state.prompt_start - state.prompt_start % size
        written = min(state.written, end)
        boundary = max(written - written % size, first)
        listing = [
            (self._object_key(state, start), start, start + size)
            for start in range(first, boundary, size)
        ]
        if tail and end > max(boundary, state.prompt_start) and boundary >= state.start:
            key = f"{self._key_prefix}/{state.salt_dir}/tail-{uuid.uuid4().hex}"
            listing.append((key, boundary, end))
            self._writes.setdefault(request.request_id, []).append((key, boundary, end))
        return listing

    @staticmethod
    def _settled(request: Request) -> int:
        """Positions the current run computed whose step outputs were
        processed. Stale output still in flight belongs to the run a
        preemption ended, not to this one."""
        in_flight = request.num_in_flight_tokens - request.num_stale_output_tokens
        return request.num_computed_tokens - in_flight

    def max_cache_hit(self, request: Request) -> int:
        window = aux_output_window(request.sampling_params)
        if window is None:
            limit = self._before_dropped(request)
        else:
            # A window computes its own rows; an empty one needs none.
            limit = window[0] if window[0] < window[1] else request.num_tokens
        return min(limit, request.num_tokens - 1)

    def cap_external_hit(
        self, request: Request, num_local: int, num_external: int
    ) -> int:
        num_hit = num_local + num_external
        if aux_output_window(request.sampling_params) is not None:
            # A whole-prompt load (P/D) still recomputes the last prompt token.
            skipped = min(num_hit, request.num_tokens - 1)
            return num_external if skipped <= self.max_cache_hit(request) else 0
        hashed = len(request.block_hashes) * self._hash_block_size
        usable = num_hit % self._object_size == 0 and num_hit <= min(
            hashed, self._before_dropped(request)
        )
        return num_external if usable else 0

    def request_loading(self, request: Request, num_tokens: int) -> None:
        """Hits are capped by `cap_external_hit` alone."""

    def take_output(
        self,
        request: Request,
        output: dict[str, AuxRequestOutput] | None,
    ) -> np.ndarray | None:
        """Rows are not returned inline."""
        return None

    def objects_dropped(self, keys: list[str] | None) -> None:
        """Stop hits on the spans whose objects the writer dropped, until a
        request computes and writes them again."""
        for key in keys or ():
            if not (name := key.rpartition("/")[2]).startswith("tail-"):
                self._dropped.add(bytes.fromhex(name))

    def _before_dropped(self, request: Request) -> int:
        """Start of the first object of `request` that was dropped."""
        if self._dropped:
            step = self._object_size // self._hash_block_size
            for end in range(step, len(request.block_hashes) + 1, step):
                if request.block_hashes[end - 1] in self._dropped:
                    return (end - step) * self._hash_block_size
        return request.num_tokens

    def loads_failed(self, request_ids: set[str]) -> None:
        """Requests about to end with an error because KV they hold failed to
        load: what their steps in flight compute is not written."""
        for request_id in request_ids:
            if (state := self._requests.get(request_id)) is not None:
                state.running = False

    def request_finished(self, request: Request) -> None:
        """Write the full blocks a preempted request computed, which the
        prefix cache keeps; it runs again from its prefix-cache hit.
        End the run of a finished one and keep its listing for its final
        output: the positions whose tokens it returned. One that ended with an
        error lists nothing and writes what it computed, which other requests
        may hit, unless KV it held failed to load (`loads_failed`).
        """
        request_id = request.request_id
        state = self._requests.get(request_id)
        if state is None:
            return
        num_computed = request.num_computed_tokens
        if not request.is_finished():
            # A preempted request that only loaded KV has no run to end.
            if state.running:
                self._write_blocks(state, num_computed)
                state.running = False
                state.computed = num_computed
            return
        del self._requests[request_id]
        if state.in_worker:
            self._finished_requests[request_id] = None
        if request.status == RequestStatus.FINISHED_ERROR:
            if state.running:
                self._write_blocks(state, num_computed)
            return
        tail = True
        if state.running and self._settled(request) >= state.written:
            end, limit = self._settled(request), num_computed
        elif state.running or not state.in_worker:
            # Its run holds no rows to list: a recompute of a failed load
            # took it back below the blocks it wrote, or a prefix-cache reset
            # dropped the run. It lists its written blocks.
            end = limit = state.written
            tail = False
        else:
            # Preempted: its run still holds the rows it computed, and rows
            # computed over a draft it did not keep end before its last token.
            end = state.computed
            limit = min(state.computed, request.num_tokens - 1)
        listing = self._end_run(state, end, limit, tail)
        aborted = request.status == RequestStatus.FINISHED_ABORTED
        request.aux_objects = None if aborted and not listing else listing

    def reset(self, *, clear_dropped: bool = True) -> None:
        """After a prefix-cache reset the worker drops its runs: a preempted
        request starts a new one when it runs again."""
        super().reset(clear_dropped=clear_dropped)
        for state in self._requests.values():
            state.in_worker = False
        if clear_dropped:
            self._dropped.clear()
