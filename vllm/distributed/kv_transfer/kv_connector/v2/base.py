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

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    ConnectorEnd,
    GPUBlocks,
    JobResult,
    TransferJob,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
    from vllm.v1.metrics.cache_hit_source import CacheHitSource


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
    id, pins GPU blocks, and computes `after_step`."""

    connector: str
    request_id: str | None
    src: GPUBlocks | ConnectorEnd
    dst: GPUBlocks | ConnectorEnd


class FinishedJob(NamedTuple):
    """A job every worker has reported."""

    job: TransferJob
    ok: bool


class TransferOutcomes(NamedTuple):
    """Terminal request-level outcomes delivered from `KVConnectorV2` to the
    scheduler. `finished_loads` and `failed_loads` are mutually exclusive."""

    finished_loads: set[str]
    failed_loads: set[str]
    released_requests: set[str]


class LookupOutcome(NamedTuple):
    """External prefix-cache lookup result offered by a store connector.

    `num_matched_tokens=None` defers scheduling the request so it can retry
    lookup later (for example, while another request is already loading the
    same prefix into the GPU prefix cache).
    """

    num_matched_tokens: int | None
    loaded_group_ids: tuple[int, ...] = ()
    hit_sources: dict["CacheHitSource", int] | None = None


class KVConnectorCapabilities(NamedTuple):
    """Static capabilities of a V2 connector, queried without instantiation."""

    kv_cache_access: KVCacheAccess = KVCacheAccess.IN_PROCESS
    supports_sleep_mode: bool = False
    requires_piecewise_for_cudagraph: bool = False
    supports_hma: bool = False
    required_kvcache_layout: str | None = None
    only_restores_canonical_kv: bool = True


class KVStoreConnector(ABC):
    """Scheduler half of a V2 KV store connector.

    Experimental interface; methods (in particular `lookup` and `prepare_load`)
    may change without backward-compatibility guarantees.
    """

    name: str

    def on_new_request(self, request: RequestInfo) -> None:
        return

    def on_request_restarted(self, request_id: str) -> None:
        """Called when a request restarts from 0 computed tokens without
        performing an external lookup (e.g. failed-load recomputation)."""
        return

    def wants_save(self, request_id: str, num_computed_tokens: int) -> bool:
        """Fast pre-check before materializing `RequestInfo` and calling
        `prepare_save()` on a scheduling step."""
        return True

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
        resolve_blocks: Callable[[], GPUBlocks],
        num_computed_tokens: int,
    ) -> list[JobSpec]:
        """Offer computed GPU KV to the store; return jobs for accepted keys.
        `resolve_blocks` materializes the request's GPU block table lazily so
        steps with no eligible chunks avoid copying block IDs."""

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
        resolve_blocks: Callable[[], GPUBlocks],
        num_computed_tokens: int,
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
            [str],
            tuple[RequestInfo, Sequence["BlockHash"], Callable[[], GPUBlocks]] | None,
        ],
    ) -> list[JobSpec]:
        """Offer held finished requests again when capacity may have freed."""
        return []

    def reset_cache(self) -> bool:
        """Synchronously reset the store cache when idle. Returns False if busy
        or unsupported."""
        return False

    def get_stats(self) -> "KVConnectorStats | None":
        return None

    def shutdown(self) -> None:
        return


class KVConnectorWorker(ABC):
    """Worker half of a V2 connector, one per connector per worker process.
    Called only on the worker's connector thread; methods must return promptly.

    `complete` reports job results, `request_poll` has the connector thread
    call `poll()`, and `on_error` forwards a terminal error from a helper
    thread; all three are thread-safe. A job is reported only once the worker's
    GPU accesses for it have finished, also when it is cancelled.
    """

    def __init__(
        self,
        name: str,
        rank: int,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
        complete: Callable[[Sequence[JobResult]], None],
        request_poll: Callable[[], None],
        on_error: Callable[[Exception], None],
    ):
        self.name = name
        self.rank = rank
        self.complete = complete
        self.request_poll = request_poll
        self.on_error = on_error

    @abstractmethod
    def submit(self, jobs: Sequence[TransferJob]) -> None:
        """Start `jobs`; their dependencies are already satisfied."""

    def cancel(self, job_ids: Collection[int]) -> None:
        """Stop `job_ids` early if possible. Their results still follow."""
        return

    def poll(self) -> None:
        """Report finished jobs; called after `request_poll`."""
        return

    def shutdown(self) -> None:
        return
