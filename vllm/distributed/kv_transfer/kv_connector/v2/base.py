# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV connector API V2: independent scheduler and worker interfaces.

The halves are separate components. The scheduler half runs on the engine
thread and responds to core-driven store queries (`KVStoreConnector`) with
plain boundary data, never receiving `SchedulerOutput`, `KVConnectorMetadata`,
or `KVConnectorOutput`. Core (`KVTransferJobs`) assigns job ids, pins GPU
blocks, enforces `after_step` GPU ordering, and aggregates worker results.
A worker half (`KVConnectorWorker`) runs on the worker's connector thread,
never on the model thread.
"""

import enum
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    ConnectorEnd,
    GPUBlocks,
    GroupBlocks,
    JobResult,
    TransferJob,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

# (group_id, block_id, boundary_tokens) snapshot for recurrent/Mamba state.
BoundaryStateOffload = tuple[int, int, int]


class SaveReason(enum.Enum):
    COMPUTED = enum.auto()
    FINISHED = enum.auto()


@dataclass(frozen=True, slots=True)
class RequestInfo:
    """Immutable request metadata at the V2 store boundary."""

    request_id: str
    num_prompt_tokens: int
    num_tokens: int
    num_computed_tokens: int = 0
    num_in_flight_tokens: int = 0
    kv_transfer_params: dict[str, Any] | None = None
    kv_hints: Any = None
    session_id: str | None = None


class JobSpec(NamedTuple):
    """A transfer requested by a scheduler-side connector. Core assigns the job
    id, pins GPU blocks, and computes `after_step` unless explicitly set."""

    connector: str
    request_id: str | None
    src: GPUBlocks | ConnectorEnd
    dst: GPUBlocks | ConnectorEnd
    after_step: int | None = None


class FinishedJob(NamedTuple):
    """A job every worker has reported. `failed_blocks` lists the GPU blocks
    a failed load left without valid KV, if the workers named them."""

    job: TransferJob
    ok: bool
    failed_blocks: list[GroupBlocks]


class TransferOutcomes(NamedTuple):
    """Terminal request-level outcomes delivered from `KVTransferJobs` to the
    scheduler. `finished_loads` and `failed_loads` are mutually exclusive."""

    finished_loads: set[str]
    failed_loads: set[str]
    released_requests: set[str]


class LookupOutcome(NamedTuple):
    """External prefix-cache hit offered by a store connector."""

    num_matched_tokens: int
    load_async: bool
    loaded_group_ids: tuple[int, ...]
    hit_sources: dict["CacheHitSource", int] | None = None


class KVConnectorCapabilities(NamedTuple):
    """Static capabilities of a V2 connector, queried without instantiation."""

    kv_cache_access: KVCacheAccess = KVCacheAccess.IN_PROCESS
    supports_sleep_mode: bool = False
    requires_piecewise_for_cudagraph: bool = False
    supports_hma: bool = True
    required_kvcache_layout: str | None = None
    only_restores_canonical_kv: bool = True
    supports_checkpointing: bool = False
    requires_block_hashes: bool = True


class KVStoreConnector(ABC):
    """Scheduler half of a V2 KV store connector."""

    name: str
    supported_group_ids: tuple[int, ...]

    def on_new_request(self, request: RequestInfo) -> None:
        return

    @abstractmethod
    def lookup(
        self,
        request: RequestInfo,
        block_hashes: Sequence["BlockHash"],
        local_hit_tokens: int,
        max_hit_tokens: int,
    ) -> LookupOutcome | None:
        """Look up external prefix-cache hits past `local_hit_tokens`, up to
        `max_hit_tokens`."""

    @abstractmethod
    def prepare_load(
        self,
        request_id: str,
        gpu_blocks: GPUBlocks,
        num_local_tokens: int,
        num_external_tokens: int,
    ) -> list[JobSpec]:
        """Pin store-side source objects and return transfer jobs writing into
        `gpu_blocks`."""

    def cancel_load_plan(self, request_id: str) -> None:
        """Release any uncommitted load plan for `request_id`."""
        return

    @abstractmethod
    def prepare_save(
        self,
        request: RequestInfo,
        block_hashes: Sequence["BlockHash"],
        gpu_blocks: GPUBlocks,
        num_computed_tokens: int,
        boundary_states: Sequence[BoundaryStateOffload],
        reason: SaveReason,
    ) -> list[JobSpec]:
        """Offer computed GPU KV to the store; return jobs for accepted keys."""

    @abstractmethod
    def on_transfers_done(self, finished: Sequence[FinishedJob]) -> None:
        """Every worker has reported these jobs, in completion order."""

    def on_schedule_end(self) -> None:
        """Called at the end of a scheduling pass after save offers."""
        return

    def on_request_finished(
        self,
        request: RequestInfo,
        block_hashes: Sequence["BlockHash"],
        gpu_blocks: GPUBlocks,
        num_computed_tokens: int,
        boundary_states: Sequence[BoundaryStateOffload],
        finished_partial_tails: Sequence[tuple[int, int, int]] = (),
    ) -> tuple[bool, list[JobSpec]]:
        """Handle request completion before its blocks are freed.

        Returns `(hold_request, final_save_jobs)`. When `hold_request` is True,
        core keeps the request's blocks alive until `take_released_requests()`
        releases it (e.g. a declined drain retried after an in-flight store)."""
        return False, []

    def has_held_requests(self) -> bool:
        return False

    def take_released_requests(self) -> set[str]:
        return set()

    def retry_held_saves(
        self,
        resolve_request: Callable[
            [str], tuple[RequestInfo, Sequence["BlockHash"], GPUBlocks] | None
        ],
    ) -> list[JobSpec]:
        """Offer held finished requests again when capacity may have freed."""
        return []

    def on_message(self, rank: int, payload: bytes) -> None:
        """A message from the worker half on worker `rank`."""
        return

    def reset_cache(self) -> bool:
        """Synchronously reset the store cache when idle. Returns False if busy
        or unsupported."""
        return False

    def take_events(self) -> Sequence["KVCacheEvent"]:
        return ()

    def get_stats(self) -> "KVConnectorStats | None":
        return None

    def shutdown(self) -> None:
        return


class KVConnectorWorker(ABC):
    """Worker half of a V2 connector, one per connector per worker process.
    Called only on the worker's connector thread; methods must return promptly.

    `complete` reports job results, `send` sends a message to the scheduler
    half, `request_poll` has the connector thread call `poll()`, and `on_error`
    forwards a terminal error from a helper thread; all four are thread-safe.
    A job is reported only once the worker's GPU accesses for it have finished,
    also when it is cancelled.
    """

    def __init__(
        self,
        name: str,
        rank: int,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
        complete: Callable[[Sequence[JobResult]], None],
        send: Callable[[bytes], None],
        request_poll: Callable[[], None],
        on_error: Callable[[Exception], None],
    ):
        self.name = name
        self.rank = rank
        self.complete = complete
        self.send = send
        self.request_poll = request_poll
        self.on_error = on_error

    @abstractmethod
    def submit(self, jobs: Sequence[TransferJob]) -> None:
        """Start `jobs`; their dependencies are already satisfied."""

    def cancel(self, job_ids: Collection[int]) -> None:
        """Stop `job_ids` early if possible. Their results still follow."""
        return

    def on_message(self, payload: bytes) -> None:
        """A message from the scheduler half."""
        return

    def poll(self) -> None:
        """Report finished jobs; called after `request_poll`."""
        return

    def shutdown(self) -> None:
        return
