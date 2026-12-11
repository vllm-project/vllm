# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
import time
from collections import deque
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    kv_transfer_state,
)
from vllm.distributed.kv_transfer.kv_checksum.worker import create_kv_checksum_worker
from vllm.distributed.kv_transfer.kv_connector.channel import KVConnectorChannelSender
from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.worker.gpu.async_utils import AsyncKVChecksumOutput, KVChecksumCopy

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorTransferResults,
    )
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)

# Minimum time between polls for finished transfers.
_POLL_INTERVAL_S = 0.0004
# Stop polling once no step has run for this long: the engine is idle or paused.
_POLL_ACTIVE_WINDOW_S = 1.0


class KVConnector:
    """KVConnector interface used by GPUModelRunner.

    The runner calls handle_preemptions before request-state updates can
    overwrite KV cache blocks.
    """

    def handle_preemptions(self, scheduler_output: "SchedulerOutput") -> None:
        pass

    # Whether the connector may access a step's blocks without further GPU sync
    # once the scheduler has that step's output.
    requires_step_completion: bool = False

    def pre_forward(
        self,
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None" = None,
        attn_metadata: dict[str, Any] | None = None,
    ) -> None:
        pass

    def finish_forward(self) -> None:
        pass

    def post_forward(
        self, finished_req_ids: set[str], defer_finalize: bool = False
    ) -> KVConnectorOutput | None:
        return None

    def finalize_step(self) -> None:
        pass

    def record_mrope_position_delta(self, req_id: str, delta: int) -> None:
        pass

    def add_kv_checksums(
        self, output: ModelRunnerOutput | AsyncModelRunnerOutput
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        """`output`, made to wait for the KV checksums of the last
        `post_forward`, which its KV connector output carries."""
        return output

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        return EMPTY_MODEL_RUNNER_OUTPUT

    def next_poll_time(self) -> float | None:
        """When poll() is next due (time.monotonic()), or None if not needed."""
        return None

    def poll(self) -> None:
        pass

    def init_channel(self, rank: int, engine_id: bytes) -> str | None:
        """Start sending transfer results through the connector channel;
        returns the address of this worker's end."""
        return None

    def close(self) -> None:
        pass

    def transfer_results_taker(
        self,
    ) -> Callable[[ModelRunnerOutput], None] | None:
        """For an output whose step's GPU work is pending: a function that adds
        transfers finished meanwhile to it once that work is done."""
        return None

    def set_disabled(self, disabled: bool) -> None:
        pass

    def reset_capture_state(self) -> None:
        pass


class ActiveKVConnector(KVConnector):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig",
        kv_caches_dict: dict[str, torch.Tensor],
        output_copy_stream: torch.Stream,
    ):
        self.vllm_config = vllm_config
        self.kv_connector = get_kv_transfer_group()
        # Register kv caches with KV Connector if applicable.
        self.kv_connector.register_kv_caches(kv_caches_dict)
        self.kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)
        self.kv_checksum_worker = create_kv_checksum_worker(
            vllm_config, kv_cache_config, kv_caches_dict
        )

        self._pending_load_kwargs: dict[str, Any] | None = None
        self._output_copy_stream = output_copy_stream
        self._kv_checksums: KVChecksumCopy | None = None
        self._disabled = False
        # Either to send them (delivery), or to load into them once freed.
        self.requires_step_completion = (
            self.kv_connector.requires_kv_delivery
            or self.kv_connector.has_unordered_loads
        )

        # A KV producer reports each new request's M-RoPE position delta so the
        # scheduler can pass it on to the decode instance.
        kv_transfer_config = vllm_config.kv_transfer_config
        self._reports_mrope_position_deltas = (
            kv_transfer_config is not None and kv_transfer_config.is_kv_producer
        )
        self._mrope_position_deltas: dict[str, int] = {}

        # Transfer results go to the scheduler through the connector channel;
        # with polling they are also looked for between steps.
        self._channel: KVConnectorChannelSender | None = None
        self._polls = self.kv_connector.supports_transfer_polling
        # Steps reported by post_forward(), the last one in or after whose
        # post_forward() a step-bound report was sent, and the last one whose
        # output has a taker.
        self._num_steps = 0
        self._last_bound_step = 0
        self._last_taker_step = 0
        # Copies of the KV checksums of loads found by polls, each with the step
        # after whose post_forward() it was queued and the fence that names its
        # report: that step's output carries it, or a later one if it was already
        # taken; post_forward() takes them only for an output without a taker.
        self._polled_checksums = deque[
            tuple[int, dict[int, int] | None, KVChecksumCopy]
        ]()
        self._checksums_lock = threading.Lock()
        self._has_sync_loads = False
        self._polls_paused = False
        # Raised by the next post_forward(); polls have no RPC to fail.
        self._poll_error: Exception | None = None
        self._has_pending_transfers = False
        self._model_thread = threading.get_ident()
        self._last_step_time = 0.0
        self._next_poll_time = 0.0

    def handle_preemptions(self, scheduler_output: "SchedulerOutput") -> None:
        if self._disabled:
            return

        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.handle_preemptions(kv_connector_metadata)

    def pre_forward(
        self,
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None" = None,
        attn_metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._disabled:
            return

        self._has_pending_transfers = scheduler_output.has_pending_kv_transfers
        self._model_thread = threading.get_ident()
        self._last_step_time = time.monotonic()
        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.bind_connector_metadata(kv_connector_metadata)
        self._pending_load_kwargs = self._build_load_kwargs(
            scheduler_output, input_batch, attn_metadata
        )
        if self.kv_checksum_worker is not None:
            self.kv_checksum_worker.bind(scheduler_output.kv_checksum_scheduled)

        self._has_sync_loads = scheduler_output.has_sync_kv_loads
        if self._has_sync_loads or self.kv_checksum_worker is not None:
            # Leave the loads' failures, or checksums that must follow this
            # step's GPU work, to this step's post_forward().
            self._polls_paused = True
        if self._has_sync_loads:
            # Sync loads need to run before this step's forward.
            self._start_load_kv()
        # Otherwise start the async load after forward to keep submission
        # off the critical path.

    @staticmethod
    def _build_load_kwargs(
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None",
        attn_metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Keyword args for the connector's start_load_kv()."""
        if input_batch is None:
            # No forward this step.
            return {}
        load_kwargs: dict[str, Any] = dict(
            scheduler_output=scheduler_output,
            request_state_indices=input_batch.idx_mapping,
            request_ids=input_batch.req_ids,
            num_tokens=input_batch.num_tokens,
        )
        if attn_metadata is not None:
            load_kwargs["attn_metadata"] = attn_metadata
        return load_kwargs

    def _start_load_kv(self) -> None:
        load_kwargs = self._pending_load_kwargs
        assert load_kwargs is not None
        self._pending_load_kwargs = None
        # TODO: sort out KV Connectors' use of forward_context
        if is_forward_context_available():
            self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
        else:
            with set_forward_context(None, self.vllm_config):
                self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)

    def finish_forward(self) -> None:
        if not self._disabled:
            self.kv_connector.finish_forward()

    def reset_capture_state(self) -> None:
        self.kv_connector.reset_capture_state()

    def post_forward(
        self, finished_req_ids: set[str], defer_finalize: bool = False
    ) -> KVConnectorOutput | None:
        if self._disabled:
            return None

        if self._pending_load_kwargs is not None:
            self._start_load_kv()

        has_sync_loads, self._has_sync_loads = self._has_sync_loads, False
        self._polls_paused = False
        if self._poll_error is not None:
            error, self._poll_error = self._poll_error, None
            raise error
        if not defer_finalize:
            self.kv_connector.wait_for_save()
        transfer_results = self.kv_connector.get_transfer_results(finished_req_ids)
        output = self._build_transfer_output(transfer_results)
        output.kv_connector_worker_meta = (
            self.kv_connector.build_connector_worker_meta()
        )
        kv_checksums = self._checksum(transfer_results, finished_req_ids)
        copies: list[KVChecksumCopy] = []
        if self._last_taker_step <= self._num_steps:
            # Without a taker, this output carries the checksums of polled loads
            # that no output has taken; its fence names their reports.
            with self._checksums_lock:
                copies = [kv_copy for *_, kv_copy in self._polled_checksums]
                self._polled_checksums.clear()
        if self._channel is not None:
            self._num_steps += 1
            report, output = output, KVConnectorOutput()
            if not report.is_empty():
                # Results of this step's sync loads, and loads its checksums
                # verify, are applied with its output.
                step_bound = has_sync_loads or kv_checksums is not None
                self._channel.send(report, step_bound)
                if step_bound:
                    self._last_bound_step = self._num_steps
            output.kv_report_fence = self._channel.fence
        output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
        output.kv_cache_events = self.kv_connector.get_kv_connector_kv_cache_events()
        if self._mrope_position_deltas:
            output.mrope_position_deltas = self._mrope_position_deltas
            self._mrope_position_deltas = {}
        if kv_checksums is not None:
            copies.append(kv_checksums)
        if copies:
            # Every post_forward's checksums must reach an output.
            assert self._kv_checksums is None
            # Copies are ordered on one stream: the last covers the others.
            self._kv_checksums = copies[-1]
            output.kv_checksums = [kv_copy.record for kv_copy in copies]
        if not defer_finalize:
            self.kv_connector.clear_connector_metadata()
        return output

    def record_mrope_position_delta(self, req_id: str, delta: int) -> None:
        if self._reports_mrope_position_deltas and not self._disabled:
            self._mrope_position_deltas[req_id] = delta

    def finalize_step(self) -> None:
        if self._disabled:
            return
        self.kv_connector.wait_for_save()
        self.kv_connector.clear_connector_metadata()

    def _checksum(
        self, results: "KVConnectorTransferResults", finished_req_ids: set[str]
    ) -> KVChecksumCopy | None:
        """Queue the KV checksums of these results and this step's sends."""
        if self.kv_checksum_worker is None:
            return None
        pending = self.kv_checksum_worker.post_forward(results, finished_req_ids)
        if not pending:
            return None
        # Copied on their own event, so other outputs do not wait for them.
        return KVChecksumCopy(pending, current_stream(), self._output_copy_stream)

    def add_kv_checksums(
        self, output: ModelRunnerOutput | AsyncModelRunnerOutput
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        kv_checksums, self._kv_checksums = self._kv_checksums, None
        if kv_checksums is None:
            return output
        return AsyncKVChecksumOutput(output, kv_checksums)

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        if self._disabled:
            return EMPTY_MODEL_RUNNER_OUTPUT

        self.pre_forward(scheduler_output)
        self.finish_forward()
        finished_req_ids = scheduler_output.finished_req_ids
        kv_connector_output = self.post_forward(finished_req_ids)
        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

    def init_channel(self, rank: int, engine_id: bytes) -> str | None:
        self._channel = KVConnectorChannelSender(
            self.vllm_config.parallel_config, rank, engine_id
        )
        return self._channel.address

    def close(self) -> None:
        if self._channel is not None:
            self._channel.close()

    def next_poll_time(self) -> float | None:
        if (
            (self._channel is None or not self._polls or self._disabled)
            or (not self._has_pending_transfers or self._polls_paused)
            or self._poll_error is not None
            or time.monotonic() - self._last_step_time > _POLL_ACTIVE_WINDOW_S
        ):
            return None
        return self._next_poll_time

    def poll(self) -> None:
        """Report what has finished."""
        try:
            with torch.inference_mode():
                transfer_results = self.kv_connector.get_transfer_results(set())
                results = self._build_transfer_output(transfer_results)
                kv_checksums = self._checksum(transfer_results, set())
                if not results.is_empty():
                    # Metadata may also record these completions; the scheduler
                    # needs both in the same report.
                    results.kv_connector_worker_meta = (
                        self.kv_connector.build_connector_worker_meta()
                    )
        except Exception as e:
            logger.exception("Polling for finished KV transfers failed")
            self._poll_error = e
            return
        finally:
            # From the end of a poll, so that slow polls don't run back to back.
            self._next_poll_time = time.monotonic() + _POLL_INTERVAL_S
        assert self._channel is not None
        if not results.is_empty():
            # Loads with checksums are applied with the output carrying them.
            self._channel.send(results, step_bound=kv_checksums is not None)
        if kv_checksums is not None:
            self._last_bound_step = self._num_steps
            with self._checksums_lock:
                self._polled_checksums.append(
                    (self._num_steps, self._channel.fence, kv_checksums)
                )

    def transfer_results_taker(self) -> Callable[[ModelRunnerOutput], None] | None:
        if not self._polls or self._disabled:
            return None
        # Created before the post_forward() of the output's step.
        self._last_taker_step = self._num_steps + 1
        return partial(self._poll_for_output, self._last_taker_step)

    def _poll_for_output(self, step: int, output: ModelRunnerOutput) -> None:
        # With the uniproc executor or sync scheduling the model thread waited
        # for the GPU instead of polling between RPCs: what finished meanwhile
        # is applied with this output, unless a later step's output must be
        # processed first.
        polled = (
            threading.get_ident() == self._model_thread
            and self.next_poll_time() is not None
        )
        if polled:
            self.poll()
        # Checksums of polled loads that no earlier output took ride this
        # output, whose fence names their reports.
        with self._checksums_lock:
            taken = []
            while self._polled_checksums and self._polled_checksums[0][0] <= step:
                taken.append(self._polled_checksums.popleft())
        if not polled and not taken:
            return
        kv_output = output.kv_connector_output
        assert self._channel is not None and kv_output is not None
        if taken:
            kv_output.kv_checksums = [
                *(kv_output.kv_checksums or ()),
                *(kv_copy.record for *_, kv_copy in taken),
            ]
            # The fence this step's post_forward() set already names the
            # reports of loads polled before it.
            if taken[-1][0] == step:
                kv_output.kv_report_fence = taken[-1][1]
        if polled and self._last_bound_step <= step:
            kv_output.kv_report_fence = self._channel.fence
        if taken:
            # Copies are ordered on one stream: the last covers the others.
            taken[-1][2].copy_event.synchronize()

    def _build_transfer_output(
        self, results: "KVConnectorTransferResults"
    ) -> KVConnectorOutput:
        return KVConnectorOutput(
            finished_sending=results.finished_sending or None,
            finished_recving=results.finished_recving or None,
            failed_recving=results.failed_recving,
            invalid_block_ids=self.kv_connector.get_block_ids_with_load_errors(),
        )

    def set_disabled(self, disabled: bool) -> None:
        # Ensure that layer-wise connector hooks aren't called when disabled.
        kv_transfer_state._KV_CONNECTOR_AGENT = None if disabled else self.kv_connector
        self._disabled = disabled


NO_OP_KV_CONNECTOR = KVConnector()


def get_kv_connector(
    vllm_config: VllmConfig,
    kv_cache_config: "KVCacheConfig",
    kv_caches_dict: dict[str, torch.Tensor],
    output_copy_stream: torch.Stream,
) -> KVConnector:
    if not has_kv_transfer_group():
        # No-op connector.
        return NO_OP_KV_CONNECTOR

    return ActiveKVConnector(
        vllm_config, kv_cache_config, kv_caches_dict, output_copy_stream
    )
