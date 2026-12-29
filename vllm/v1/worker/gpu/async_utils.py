# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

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
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.gpu.spec_decode.verification_plan import ProposalMode
from vllm.v1.worker.utils import raise_if_nan_logits

if TYPE_CHECKING:
    from vllm.distributed.aux_output_connector.worker import PendingAuxOutput
    from vllm.distributed.kv_transfer.kv_checksum.worker import PendingKVChecksums
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass(frozen=True, slots=True)
class StepTimingSample:
    forward_ms: float
    drafter_ms: float
    num_target_tokens: int
    num_reqs: int
    full_cudagraph: bool
    context_len: int = 0
    skip_drafts: bool = False
    commit_ms: float = 0.0
    committed_tokens: int = 0
    tree_verify: bool = False
    proposal_mode: ProposalMode | None = None
    draft_full_cudagraph: bool = True


def _timing_event() -> torch.Event:
    return torch.Event(enable_timing=True)


@dataclass(slots=True)
class StepTimingEvents:
    forward_start: torch.Event = field(default_factory=_timing_event)
    forward_end: torch.Event = field(default_factory=_timing_event)
    commit_start: torch.Event = field(default_factory=_timing_event)
    commit_end: torch.Event = field(default_factory=_timing_event)
    drafter_start: torch.Event = field(default_factory=_timing_event)
    drafter_end: torch.Event = field(default_factory=_timing_event)
    commit_recorded: bool = False
    committed_tokens: int = 0
    forward_wall_ms: float = 0.0
    drafter_wall_ms: float = 0.0


class _PendingStepBatch(NamedTuple):
    full_cudagraph: bool = False
    num_tokens: int = 0
    num_reqs: int = 0
    context_len: int = 0
    skip_drafts: bool = False
    tree_verify: bool = False
    proposal_mode: ProposalMode | None = None
    draft_full_cudagraph: bool = True


class StepTimingCollector:
    """Times the steps run inside `collect`; record calls no-op outside it.

    Every step gets its own events, so the steps queue back-to-back and the
    block resolves them all behind one sync on the way out.
    """

    def __init__(self):
        self._collecting = False
        self._step: StepTimingEvents | None = None
        self._wall_start = 0.0
        self._batch = _PendingStepBatch()
        self._timed: list[tuple[StepTimingEvents, _PendingStepBatch]] = []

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
        for ev, batch in timed:
            fwd_ms = ev.forward_start.elapsed_time(ev.forward_end)
            draft_ms = ev.drafter_start.elapsed_time(ev.drafter_end)
            samples.append(
                StepTimingSample(
                    fwd_ms if batch.full_cudagraph else max(fwd_ms, ev.forward_wall_ms),
                    draft_ms
                    if batch.draft_full_cudagraph
                    else max(draft_ms, ev.drafter_wall_ms),
                    batch.num_tokens,
                    batch.num_reqs,
                    batch.full_cudagraph,
                    context_len=batch.context_len,
                    skip_drafts=batch.skip_drafts,
                    commit_ms=(
                        ev.commit_start.elapsed_time(ev.commit_end)
                        if ev.commit_recorded
                        else 0.0
                    ),
                    committed_tokens=ev.committed_tokens,
                    tree_verify=batch.tree_verify,
                    proposal_mode=batch.proposal_mode,
                    draft_full_cudagraph=batch.draft_full_cudagraph,
                )
            )

    @property
    def is_collecting(self) -> bool:
        return self._collecting

    def record_batch(
        self,
        input_batch: "InputBatch",
        full_cudagraph: bool,
        *,
        context_len: int = 0,
        skip_drafts: bool = False,
        tree_verify: bool = False,
        proposal_mode: ProposalMode | None = None,
        draft_full_cudagraph: bool = True,
    ) -> None:
        """Costs from different execution modes must not share a cost curve."""
        if self._collecting:
            self._batch = _PendingStepBatch(
                full_cudagraph=full_cudagraph,
                num_tokens=input_batch.num_tokens,
                num_reqs=input_batch.num_reqs,
                context_len=context_len,
                skip_drafts=skip_drafts,
                tree_verify=tree_verify,
                proposal_mode=proposal_mode,
                draft_full_cudagraph=draft_full_cudagraph,
            )

    def set_draft_full_cudagraph(self, draft_full_cudagraph: bool) -> None:
        if self._collecting:
            self._batch = self._batch._replace(
                draft_full_cudagraph=bool(draft_full_cudagraph)
            )

    def forward_start(self) -> None:
        if self._collecting:
            self._step = StepTimingEvents()
            self._wall_start = time.perf_counter()
            self._step.forward_start.record()

    def forward_end(self) -> None:
        if self._step is not None:
            self._step.forward_end.record()
            self._step.forward_wall_ms = (time.perf_counter() - self._wall_start) * 1e3

    def commit_start(self, committed_tokens: int = 0) -> None:
        if self._step is not None:
            self._step.committed_tokens = int(committed_tokens)
            self._step.commit_start.record()

    def commit_end(self) -> None:
        if self._step is not None:
            self._step.commit_end.record()
            self._step.commit_recorded = True

    def drafter_start(self) -> None:
        if self._step is not None:
            self._wall_start = time.perf_counter()
            self._step.drafter_start.record()

    def drafter_end(self) -> None:
        """Ends the step: only steps that reach here have a draft cost."""
        if self._step is not None:
            self._step.drafter_end.record()
            self._step.drafter_wall_ms = (time.perf_counter() - self._wall_start) * 1e3
            self._timed.append((self._step, self._batch))
            self._step = None

    def discard(self) -> None:
        """Exclude the current step from collected timing samples."""
        self._step = None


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
    ):
        self.take_kv_transfer_results = take_kv_transfer_results
        # NOTE(woosuk): We must retain references to the GPU tensors,
        # as the copy operations are performed on a different CUDA stream than
        # the one where the tensors were created.
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.copy_stream = copy_stream
        self.num_sampled_tokens = num_sampled_tokens
        self.pending_aux_output = pending_aux_output
        self.num_drafted_tokens_per_req = num_drafted_tokens_per_req
        self.num_verified_tokens_per_req = num_verified_tokens_per_req
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)
        self._has_fault: torch.Tensor | None = None
        self._has_fault_gpu: torch.Tensor | None = None
        if check_ep_fault:
            # Computed on the main stream: the copy stream only carries copies.
            self._has_fault_gpu = get_ep_all2all_manager().query_fault()

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)

            self.sampled_token_ids = async_copy_to_np(sampler_output.sampled_token_ids)
            self.logprobs_tensors: LogprobsTensors | None = None
            if sampler_output.logprobs_tensors is not None:
                self.logprobs_tensors = (
                    sampler_output.logprobs_tensors.to_cpu_nonblocking()
                )
            self.num_nans: np.ndarray | None = None
            if sampler_output.num_nans is not None:
                self.num_nans = async_copy_to_np(sampler_output.num_nans)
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
            self.sampling_mask_tensors: SamplingMaskTensors | None = None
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
            self.copy_event.record(copy_stream)

    def wait_for_stream(self, main_stream: torch.Stream) -> None:
        """Delay output readiness until work queued on main_stream completes."""
        self.copy_stream.wait_stream(main_stream)
        self.copy_event.record(self.copy_stream)

    def get_output(self) -> ModelRunnerOutput:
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


class KVChecksumCopy:
    """A step's KV checksums on their way to host memory."""

    def __init__(
        self,
        pending: "PendingKVChecksums",
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
    ):
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)
        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            self.record = pending.enqueue_async_cpu_copy()
            self.copy_event.record(copy_stream)


class AsyncKVChecksumOutput(AsyncModelRunnerOutput):
    """An output carrying the record of `kv_checksums`, which are copied to host
    memory on their own event so that the output's own copy need not wait for
    them."""

    def __init__(
        self,
        output: ModelRunnerOutput | AsyncModelRunnerOutput,
        kv_checksums: KVChecksumCopy,
    ):
        self.output = output
        self.kv_checksums = kv_checksums

    def get_output(self) -> ModelRunnerOutput:
        try:
            if isinstance(self.output, AsyncModelRunnerOutput):
                return self.output.get_output()
            return self.output
        finally:
            # Also on failure, as the KV output is then salvaged.
            self.kv_checksums.copy_event.synchronize()

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.output.get_kv_connector_output()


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
