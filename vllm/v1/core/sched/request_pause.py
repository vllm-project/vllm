# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in resident pauses for single-replica text decoding."""

from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus


@dataclass
class _Pause:
    lease: str
    ready: Future[int | None]

    def acknowledge(self, request: Request) -> None:
        if not (
            self.ready.done()
            or request.num_in_flight_tokens
            or request.num_output_placeholders
            or request.num_output_placeholder_steps
        ):
            self.ready.set_result(request.num_output_tokens)


class PausableScheduler(Scheduler):
    """A paused request stays RUNNING and owns its slot and KV references."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.scheduler_config.async_scheduling and not isinstance(
            self, AsyncScheduler
        ):
            raise ValueError("Select the pause scheduler matching async_scheduling")
        self._pauses: dict[str, _Pause] = {}
        self.blocked_by_pause = False

    def pause_request(self, request_id: str, lease: str) -> Future[int | None]:
        """Resolve to the committed output count, or None if the request ends."""
        req = self.requests.get(request_id)
        if (
            req is None
            or req.status != RequestStatus.RUNNING
            or self.pause_state != PauseState.UNPAUSED
            or not req.num_output_tokens
            or req.is_prefill_chunk
            or req.num_stale_output_tokens
            or request_id in self._pauses
        ):
            raise ValueError("Expected a running, unpaused decode request")
        if (
            self.use_pp
            or self.parallel_config.data_parallel_size != 1
            or self.parallel_config.tensor_parallel_size != 1
            or self.connector is not None
            or self.ec_connector is not None
            or self.aux_output_connector is not None
            or self.vllm_config.speculative_config is not None
            or self.prefill_hold is not None
            or self.has_mamba_layers
            or self.is_encoder_decoder
            or self.num_sampled_tokens_per_step != 1
            or req.lora_request is not None
            or req.prompt_embeds is not None
            or req.resumable
            or req.mm_features
            or req.use_structured_output
        ):
            raise NotImplementedError("Pause supports single-rank text decoding only")
        pause = _Pause(lease, Future())
        self._pauses[request_id] = pause
        pause.acknowledge(req)
        return pause.ready

    def resume_request(self, request_id: str, lease: str) -> bool:
        pause = self._pauses.get(request_id)
        if pause is None or pause.lease != lease:
            return False
        self._release_pause(request_id)
        return True

    def _release_pause(self, request_id: str) -> None:
        pause = self._pauses.pop(request_id, None)
        self.blocked_by_pause = False
        if pause is not None and not pause.ready.done():
            pause.ready.set_result(None)

    def release_pauses(self) -> None:
        for request_id in list(self._pauses):
            self._release_pause(request_id)

    def _needs_no_more_steps(self, request: Request) -> bool:
        return request.request_id in self._pauses or super()._needs_no_more_steps(
            request
        )

    def _connector_allows_preemption(self, request: Request) -> bool:
        return (
            request.request_id not in self._pauses
            and super()._connector_allows_preemption(request)
        )

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        self._release_pause(request.request_id)
        return super()._free_request(request, delay_free_blocks)

    def set_pause_state(self, pause_state: PauseState) -> None:
        if self._pauses and pause_state != PauseState.UNPAUSED:
            raise RuntimeError(
                "Resume or abort paused requests before pausing the engine"
            )
        super().set_pause_state(pause_state)

    def add_request(self, request: Request) -> None:
        super().add_request(request)
        self.blocked_by_pause = False

    def has_requests(self) -> bool:
        # The engine drains issued steps from its batch queue independently.
        if (
            not self._pauses
            or self.has_finished_requests()
            or self.dropped_streaming_updates
        ):
            return super().has_requests()
        if self.blocked_by_pause or (
            len(self.running) == len(self._pauses)
            and (
                len(self.running) >= self.max_num_active_reqs
                or not (self.waiting or self.kv_holding_waiting)
            )
        ):
            return False
        return super().has_requests()

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # A held decode cannot advance the engine's prefill cadence.
        if self._pauses and len(self.running) == len(self._pauses):
            throttle_prefills = False
        step = super().schedule(throttle_prefills)
        if (
            self._pauses
            and not step.total_num_scheduled_tokens
            and not step.finished_req_ids
            and not step.preempted_req_ids
            and not throttle_prefills
            and not self.deferred_waiting
            and not self._has_decode_awaiting_cadence()
            and not any(r.num_in_flight_tokens for r in self.running)
        ):
            self.blocked_by_pause = True
        return step

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if self._pauses:
            for rid in scheduler_output.num_scheduled_tokens:
                if pause := self._pauses.get(rid):
                    pause.acknowledge(self.requests[rid])
        return outputs


class PausableAsyncScheduler(PausableScheduler, AsyncScheduler):
    """Use the native async scheduler's placeholder and in-flight accounting."""
