# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV connector API V2: the scheduler and worker halves of a connector.

The halves are separate components. The scheduler half runs on the engine
thread and says which transfers to run; core gives each a job id, pins its GPU
blocks, orders it after the GPU steps that use those blocks and sends it to
every worker. A worker half runs on its worker's connector thread, never on
the model thread, and moves bytes between GPU blocks and a location only the
connector understands.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, NamedTuple

from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    ConnectorEnd,
    GPUBlocks,
    GroupBlocks,
    JobResult,
    TransferJob,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews


class JobSpec(NamedTuple):
    """A transfer the scheduler half asks for. Core adds the job id and the
    GPU step it must wait for: for a save, the step being scheduled; for a
    load, the last step that may still access its destination blocks."""

    request_id: str | None
    src: GPUBlocks | ConnectorEnd
    dst: GPUBlocks | ConnectorEnd


class FinishedJob(NamedTuple):
    """A job every worker has reported. `failed_blocks` lists the GPU blocks
    a failed load left without valid KV, if the workers named them."""

    job: TransferJob
    ok: bool
    failed_blocks: list[GroupBlocks]


class KVConnectorScheduler(ABC):
    """Scheduler half of a V2 connector.

    Cache-hit and finish decisions still use the scheduler hooks of the V1
    interface (`get_num_new_matched_tokens`, `update_state_after_alloc`,
    `request_finished`, ...), called where the scheduler calls them today.
    Transfers do not: no connector metadata is built for workers and no worker
    output reaches the connector except through `on_transfers_done`.
    """

    @abstractmethod
    def take_jobs(self, scheduler_output: "SchedulerOutput") -> list[JobSpec]:
        """Transfers to start, called at the end of each `schedule()`."""

    @abstractmethod
    def on_transfers_done(self, finished: Sequence[FinishedJob]) -> None:
        """Every worker has reported these jobs, given in the order they
        finished; one call per batch of results that arrived together."""

    def take_released_requests(self) -> set[str]:
        """Finished requests held by `request_finished` (`delay_free`) whose
        blocks the connector no longer reads."""
        return set()

    def on_message(self, rank: int, payload: bytes) -> None:
        """A message from the worker half on worker `rank`."""
        return


class KVConnectorWorker(ABC):
    """Worker half of a V2 connector, one per worker process. Called only on
    the worker's connector thread; methods must return promptly.

    `complete` reports job results, `send` sends a message to the scheduler
    half and `request_poll` has the connector thread call `poll()`; all three
    are thread-safe, so the connector can wait for completions on its own
    threads instead of being polled. A job is reported only once the
    worker's GPU accesses for it have finished, also when it is cancelled.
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
    ):
        self.name = name
        self.rank = rank
        self.complete = complete
        self.send = send
        self.request_poll = request_poll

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
