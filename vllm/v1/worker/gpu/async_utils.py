# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.platforms import current_platform
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
)
from vllm.v1.worker.gpu.buffer_utils import UvaBuffer
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.utils import raise_if_nan_logits

if TYPE_CHECKING:
    from vllm.distributed.aux_output_connector.worker import PendingAuxOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass(frozen=True, slots=True)
class StepTimingSample:
    forward_ms: float
    drafter_ms: float
    num_target_tokens: int
    num_reqs: int
    full_cudagraph: bool


def _timing_event() -> torch.Event:
    return torch.Event(enable_timing=True)


@dataclass(slots=True)
class StepTimingEvents:
    forward_start: torch.Event = field(default_factory=_timing_event)
    forward_end: torch.Event = field(default_factory=_timing_event)
    drafter_start: torch.Event = field(default_factory=_timing_event)
    drafter_end: torch.Event = field(default_factory=_timing_event)


class StepTimingCollector:
    """Times the steps run inside `collect`; record calls no-op outside it.

    Every step gets its own events, so the steps queue back-to-back and the
    block resolves them all behind one sync on the way out.
    """

    def __init__(self):
        self._collecting = False
        self._step: StepTimingEvents | None = None
        self._batch = (False, 0, 0)
        self._timed: list[tuple[StepTimingEvents, tuple[bool, int, int]]] = []

    @contextlib.contextmanager
    def collect(self) -> Generator[list[StepTimingSample]]:
        """Time every step run in this block.

        The yielded list holds one sample per timed step once the block exits;
        it stays empty inside the block, where the timings are still on device.
        """
        samples: list[StepTimingSample] = []
        self._collecting = True
        try:
            yield samples
        finally:
            self._collecting = False
            timed, self._timed, self._step = self._timed, [], None
        if not timed:
            return
        # Same stream, issue order: once the last step is done, so are the rest.
        timed[-1][0].drafter_end.synchronize()
        samples.extend(
            StepTimingSample(
                events.forward_start.elapsed_time(events.forward_end),
                events.drafter_start.elapsed_time(events.drafter_end),
                num_target_tokens,
                num_reqs,
                full_cudagraph,
            )
            for events, (full_cudagraph, num_target_tokens, num_reqs) in timed
        )

    def record_batch(self, input_batch: "InputBatch", full_cudagraph: bool) -> None:
        """Costs from different execution modes must not share a cost curve."""
        self._batch = (full_cudagraph, input_batch.num_tokens, input_batch.num_reqs)

    def forward_start(self) -> None:
        if self._collecting:
            self._step = StepTimingEvents()
            self._step.forward_start.record()

    def forward_end(self) -> None:
        if self._step is not None:
            self._step.forward_end.record()

    def drafter_start(self) -> None:
        if self._step is not None:
            self._step.drafter_start.record()

    def drafter_end(self) -> None:
        """Ends the step: only steps that reach here have a draft cost."""
        if self._step is not None:
            self._step.drafter_end.record()
            self._timed.append((self._step, self._batch))
            self._step = None


class UvaOutputSlot:
    """One pre-allocated ring slot of UVA-mapped pinned host buffers for
    fused sampling/verification output writeback.

    The GPU kernel writes sampled tokens, sampled counts, and optional
    drafted/verified counts directly into these mapped pinned buffers on the
    main stream, eliminating per-step D2H `cudaMemcpyAsync` calls and
    cross-stream waits on the common decode path.
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_sampled_tokens: int,
        has_speculator: bool,
    ):
        self.max_num_reqs = max_num_reqs
        self.max_sampled_tokens = max_sampled_tokens
        self.sampled_token_ids = UvaBuffer(
            (max_num_reqs, max_sampled_tokens), dtype=torch.int32
        )
        self.num_sampled = UvaBuffer(max_num_reqs, dtype=torch.int32)
        self.num_drafted = (
            UvaBuffer(max_num_reqs, dtype=torch.int32) if has_speculator else None
        )
        self.num_verified = (
            UvaBuffer(max_num_reqs, dtype=torch.int32) if has_speculator else None
        )
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.event = torch.Event(blocking=True)
        self.in_use = False

    def release(self) -> None:
        self.in_use = False


class UvaOutputBuffers:
    """Ring buffer of `UvaOutputSlot`s sized for concurrent in-flight batches.

    Slots are acquired before the fused post-update kernel writes to them and
    released once `AsyncOutput.get_output()` has materialized Python outputs.
    If all slots are still held by unconsumed `AsyncOutput` instances, the ring
    grows dynamically so in-flight host buffers are never overwritten.
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_sampled_tokens: int,
        has_speculator: bool,
        num_slots: int = 3,
    ):
        self.max_num_reqs = max_num_reqs
        self.max_sampled_tokens = max_sampled_tokens
        self.has_speculator = has_speculator
        self._slots = [
            UvaOutputSlot(max_num_reqs, max_sampled_tokens, has_speculator)
            for _ in range(max(2, num_slots))
        ]
        self._next_idx = 0

    def acquire(self) -> UvaOutputSlot:
        num_slots = len(self._slots)
        # Pass 1: prefer an unused slot whose previous GPU write has already
        # retired so host submission never stalls when another slot is ready.
        for offset in range(num_slots):
            idx = (self._next_idx + offset) % num_slots
            slot = self._slots[idx]
            if not slot.in_use and slot.event.query():
                slot.in_use = True
                self._next_idx = (idx + 1) % num_slots
                return slot

        # Pass 2: all unused slots still have in-flight GPU writes retiring;
        # synchronize on the next available slot before reusing it.
        for offset in range(num_slots):
            idx = (self._next_idx + offset) % num_slots
            slot = self._slots[idx]
            if not slot.in_use:
                slot.event.synchronize()
                slot.in_use = True
                self._next_idx = (idx + 1) % num_slots
                return slot

        # All pre-allocated slots are still held by unconsumed AsyncOutputs;
        # grow the ring rather than risk overwriting unread host outputs.
        slot = UvaOutputSlot(
            self.max_num_reqs, self.max_sampled_tokens, self.has_speculator
        )
        slot.in_use = True
        self._slots.append(slot)
        self._next_idx = 0
        return slot


class AsyncOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampler_output: SamplerOutput,
        num_sampled_tokens: torch.Tensor,
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
        check_ep_fault: bool,
        pending_aux_output: "PendingAuxOutput | None",
        num_drafted_tokens_per_req: torch.Tensor | None = None,
        num_verified_tokens_per_req: torch.Tensor | None = None,
        take_kv_transfer_results: Callable[[ModelRunnerOutput], None] | None = None,
        uva_slot: UvaOutputSlot | None = None,
        num_reqs: int | None = None,
        sampled_width: int | None = None,
        has_draft_stats: bool = False,
    ):
        self.take_kv_transfer_results = take_kv_transfer_results
        self.model_runner_output = model_runner_output
        self.pending_aux_output = pending_aux_output
        self._uva_slot = uva_slot
        self._has_fault: torch.Tensor | None = None
        self._has_fault_gpu: torch.Tensor | None = None
        if check_ep_fault:
            # Computed on the main stream: the copy stream only carries copies.
            self._has_fault_gpu = get_ep_all2all_manager().query_fault()

        if uva_slot is not None:
            assert num_reqs is not None and sampled_width is not None
            self.sampled_token_ids = uva_slot.sampled_token_ids.np[
                :num_reqs, :sampled_width
            ]
            self.num_sampled_tokens_np = uva_slot.num_sampled.np[:num_reqs]
            if has_draft_stats:
                assert (
                    uva_slot.num_drafted is not None
                    and uva_slot.num_verified is not None
                )
                self.num_drafted_tokens_per_req_np: np.ndarray | None = (
                    uva_slot.num_drafted.np[:num_reqs]
                )
                self.num_verified_tokens_per_req_np: np.ndarray | None = (
                    uva_slot.num_verified.np[:num_reqs]
                )
            else:
                self.num_drafted_tokens_per_req_np = None
                self.num_verified_tokens_per_req_np = None

            self.logprobs_tensors: LogprobsTensors | None = None
            self.num_nans: np.ndarray | None = None
            self.sampling_mask_tensors: SamplingMaskTensors | None = None
            self.prompt_logprobs_dict: dict[str, LogprobsTensors | None] = {}
            self.prompt_token_id_logprobs_dict: dict[str, torch.Tensor] = {}

            needs_copy_stream = (
                sampler_output.logprobs_tensors is not None
                or sampler_output.num_nans is not None
                or sampler_output.sampling_mask_tensors is not None
                or bool(model_runner_output.prompt_logprobs_dict)
                or bool(model_runner_output.prompt_token_id_logprobs_dict)
                or pending_aux_output is not None
                or self._has_fault_gpu is not None
            )
            self.copy_event = uva_slot.event
            if not needs_copy_stream:
                # Common fast path: all outputs were written directly to UVA
                # mapped pinned host memory on main_stream.
                self.sampler_output = None
                self.num_sampled_tokens = None
                self.num_drafted_tokens_per_req = None
                self.num_verified_tokens_per_req = None
                self.copy_event.record(main_stream)
                return

            # Retain GPU tensors read on copy_stream until the copy completes.
            self.sampler_output = sampler_output
            self.num_sampled_tokens = None
            self.num_drafted_tokens_per_req = None
            self.num_verified_tokens_per_req = None
            with stream(copy_stream, main_stream):
                copy_stream.wait_stream(main_stream)
                self._copy_optional_outputs(sampler_output)
                self.copy_event.record(copy_stream)
            return

        # NOTE(woosuk): We must retain references to the GPU tensors,
        # as the copy operations are performed on a different CUDA stream than
        # the one where the tensors were created.
        self.sampler_output = sampler_output
        self.num_sampled_tokens = num_sampled_tokens
        self.num_drafted_tokens_per_req = num_drafted_tokens_per_req
        self.num_verified_tokens_per_req = num_verified_tokens_per_req
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)

            self.sampled_token_ids = async_copy_to_np(sampler_output.sampled_token_ids)
            self.num_sampled_tokens_np = async_copy_to_np(num_sampled_tokens)
            self.num_drafted_tokens_per_req_np = (
                async_copy_to_np(num_drafted_tokens_per_req)
                if num_drafted_tokens_per_req is not None
                else None
            )
            self.num_verified_tokens_per_req_np = (
                async_copy_to_np(num_verified_tokens_per_req)
                if num_verified_tokens_per_req is not None
                else None
            )
            self._copy_optional_outputs(sampler_output)
            self.copy_event.record(copy_stream)

    def _copy_optional_outputs(self, sampler_output: SamplerOutput) -> None:
        self.logprobs_tensors = None
        if sampler_output.logprobs_tensors is not None:
            self.logprobs_tensors = sampler_output.logprobs_tensors.to_cpu_nonblocking()
        self.num_nans = None
        if sampler_output.num_nans is not None:
            self.num_nans = async_copy_to_np(sampler_output.num_nans)
        self.sampling_mask_tensors = None
        if sampler_output.sampling_mask_tensors is not None:
            self.sampling_mask_tensors = (
                sampler_output.sampling_mask_tensors.to_cpu_nonblocking()
            )
        self.prompt_logprobs_dict = {
            k: v.to_cpu_nonblocking() if v is not None else None
            for k, v in self.model_runner_output.prompt_logprobs_dict.items()
        }
        token_id_logprobs = self.model_runner_output.prompt_token_id_logprobs_dict
        self.prompt_token_id_logprobs_dict = {
            k: v.to("cpu", non_blocking=True) for k, v in token_id_logprobs.items()
        }
        if self.pending_aux_output is not None:
            self.pending_aux_output.enqueue_cpu_copy(
                num_sampled=self.num_sampled_tokens_np,
                num_rejected=async_copy_to_np(sampler_output.num_rejected),
            )
        if self._has_fault_gpu is not None:
            self._has_fault = self._has_fault_gpu.to("cpu", non_blocking=True)

    def _release_uva_slot(self) -> None:
        if self._uva_slot is not None:
            self._uva_slot.release()
            self._uva_slot = None

    def __del__(self) -> None:
        # Ensure ring slots are returned even if an AsyncOutput is dropped
        # without calling get_output(); acquire() still waits on slot.event.
        self._release_uva_slot()

    def get_output(self) -> ModelRunnerOutput:
        try:
            try:
                self.copy_event.synchronize()
            finally:
                if self.take_kv_transfer_results is not None:
                    # Include transfers that finished while the GPU ran this step.
                    # On failure, they are reported with the step's KV output.
                    self.take_kv_transfer_results(self.model_runner_output)

            # NOTE(woosuk): The following code is to ensure compatibility with
            # the existing model runner.
            # Going forward, we should keep the data structures as NumPy arrays
            # rather than Python lists.
            sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
            num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
            for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
                del token_ids[num_tokens:]
            self.model_runner_output.sampled_token_ids = sampled_token_ids
            if self.num_drafted_tokens_per_req_np is not None:
                assert self.num_verified_tokens_per_req_np is not None
                num_drafted = self.num_drafted_tokens_per_req_np.tolist()
                num_verified = self.num_verified_tokens_per_req_np.tolist()
                self.model_runner_output.num_drafted_tokens_per_req = num_drafted
                self.model_runner_output.num_verified_tokens_per_req = num_verified

            if self.sampling_mask_tensors is not None:
                self.model_runner_output.sampling_masks = (
                    self.sampling_mask_tensors.tolists(self.num_sampled_tokens_np)
                )

            if self.num_nans is not None:
                self.model_runner_output.num_nans_in_logits = dict(
                    zip(self.model_runner_output.req_ids, self.num_nans.tolist())
                )
                if envs.VLLM_RAISE_ON_LOGIT_NANS:
                    raise_if_nan_logits(self.model_runner_output.num_nans_in_logits)

            if self.logprobs_tensors is not None:
                self.model_runner_output.logprobs = self.logprobs_tensors.tolists()
            self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs_dict
            self.model_runner_output.prompt_token_id_logprobs_dict = (
                self.prompt_token_id_logprobs_dict
            )
            if self.pending_aux_output is not None:
                self.model_runner_output.aux_output_connector_output = (
                    self.pending_aux_output.process_output()
                )
                self.model_runner_output.aux_dropped_objects = (
                    self.pending_aux_output.take_dropped_objects()
                )

            if self._has_fault is not None and self._has_fault.item():
                mask = get_ep_all2all_manager().query_active_mask()
                raise RuntimeError(
                    "Fault detected in EP all2all communication: "
                    "one or more ranks timed out during dispatch/combine. "
                    f"Mask: {mask.cpu().tolist()}"
                )

            return self.model_runner_output
        finally:
            self._release_uva_slot()

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


class AsyncPoolingOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        pooler_output: PoolerOutput,
        finished_mask: list[bool],
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
    ):
        self.model_runner_output = model_runner_output
        self.pooler_output = pooler_output
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            if isinstance(self.pooler_output, torch.Tensor) and all(finished_mask):
                self.pooler_output_cpu: PoolerOutput = self.pooler_output.to(
                    "cpu", non_blocking=True
                )
            else:
                outputs = (
                    self.pooler_output.unbind()
                    if isinstance(self.pooler_output, torch.Tensor)
                    else self.pooler_output
                )
                self.pooler_output_cpu = [
                    None
                    if output is None or not is_finished
                    else output.to("cpu", non_blocking=True)
                    for output, is_finished in zip(outputs, finished_mask, strict=True)
                ]
            self.copy_event.record(copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        if isinstance(self.pooler_output_cpu, torch.Tensor):
            pooler_output = list(self.pooler_output_cpu.unbind(dim=0))
        else:
            pooler_output = self.pooler_output_cpu
        self.copy_event.synchronize()
        self.model_runner_output.pooler_output = pooler_output
        return self.model_runner_output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


def async_copy_to_np(x: torch.Tensor) -> np.ndarray:
    return x.to("cpu", non_blocking=True, copy=True).numpy()


def new_d2h_stream(device: torch.device | int | None = None) -> torch.Stream:
    """Create a stream for non_blocking D2H copies.

    It must only carry copies: compute anything it copies on the producer stream
    first (see `conf_compute_utils.new_external_d2h_stream()`).
    """
    if not current_platform.is_confidential_compute():
        return torch.Stream(device)
    from vllm.v1.conf_compute_utils import new_external_d2h_stream

    return new_external_d2h_stream(device)


@contextlib.contextmanager
def stream(to_stream: torch.Stream, from_stream: torch.Stream):
    """Lightweight accelerator stream context manager which
    avoids current_stream and device lookups.
    """
    try:
        torch.accelerator.set_stream(to_stream)
        yield
    finally:
        torch.accelerator.set_stream(from_stream)
