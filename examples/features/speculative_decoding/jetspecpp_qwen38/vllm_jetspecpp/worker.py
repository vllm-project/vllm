# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JetSpec++ draft worker for a local verifier."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event, Lock
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import with_gpu_sync_check
from vllm.v1.worker.gpu.spec_decode.speculator import (
    BaseSpeculator,
    DeferredVerifierContext,
)

from .config import SPEC_TOKENS, TAP_LAYERS, DraftOptions
from .target_tail import TargetTailPacket, produce_target_tail

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

    from .draft_runtime import (
        DraftBlock,
        DraftForecast,
        DraftRuntime,
        DraftSequence,
        DraftSnapshot,
    )

LOGGER = init_logger("vllm.spec_decode.jetspecpp")


@dataclass
class DraftRequest:
    request_id: str
    prompt_tokens: list[int]
    prompt_index: int
    eligible: bool
    committed: int = 0
    sequence: DraftSequence | None = None
    block: DraftBlock | None = None
    stats: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True)
class ForecastPublication:
    forecast: DraftForecast
    ready: torch.cuda.Event
    stage: str


@dataclass
class PendingForecast:
    block: DraftBlock
    snapshot: DraftSnapshot
    result: Future[ForecastPublication] = field(init=False)
    stop: Event = field(default_factory=Event)
    publication_lock: Lock = field(default_factory=Lock)
    early: ForecastPublication | None = None

    def retire(self) -> ForecastPublication | None:
        with self.publication_lock:
            self.stop.set()
            return self.early

    def publish(self, publication: ForecastPublication) -> None:
        with self.publication_lock:
            if not self.stop.is_set():
                self.early = publication


@dataclass
class DeferredStep:
    batch: InputBatch
    width: int
    future: Future[tuple[torch.Tensor, torch.cuda.Event] | None] | None = None
    expects_verdict: bool = False


class JetSpecPPSpeculator(BaseSpeculator):
    defer_proposal = True

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, req_states: RequestState
    ) -> None:

        spec = vllm_config.speculative_config
        assert spec is not None
        parallel = vllm_config.parallel_config
        model = vllm_config.model_config
        scheduler = vllm_config.scheduler_config
        tp_size = parallel.tensor_parallel_size
        fp8 = model.quantization == "fp8"
        self.options = DraftOptions.parse(spec.speculator_options)
        if (
            device.type != "cuda"
            or parallel.distributed_executor_backend != "mp"
            or parallel.nnodes != 1
            or scheduler.async_scheduling
            or tp_size not in ((1, 2) if fp8 or self.options.native_j3 else (2,))
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or scheduler.max_num_seqs != 1
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.lora_config is not None
        ):
            raise ValueError(
                "JetSpec++ requires single-node multiprocessing with CUDA "
                "TP2, FP8 TP1 or native BF16 TP1, "
                "synchronous scheduling, DP1, PP1, context parallel sizes of 1, "
                "max_num_seqs=1, disabled prefix caching and no LoRA"
            )
        if (
            model.hf_text_config.model_type != "qwen3_5_text"
            or model.hf_text_config.num_hidden_layers != 64
            or model.dtype != torch.bfloat16
            or model.quantization not in (None, "fp8")
        ):
            raise ValueError(
                "JetSpec++ requires BF16 or FP8 Qwen3.8-27B with BF16 activations"
            )
        self.hidden_size = model.hf_text_config.hidden_size
        if self.options.native_j3 and model.enforce_eager:
            raise ValueError("Native JetSpec++ requires CUDA Graphs")
        if self.options.transfer_target_tail and (
            tp_size != 1 or vllm_config.cache_config.use_replayssm
        ):
            raise ValueError("Target-tail transfer requires TP1 without ReplaySSM")
        self.needs_deferred_verifier_context = self.options.transfer_target_tail
        self._target_tail_config = (
            vllm_config if self.needs_deferred_verifier_context else None
        )
        self._target_tail_refs: tuple[str, Any, str, Any] | None
        self.decoder_root = self.options.resolve_decoder_root(model.model, fp8=fp8)
        self.req_states = req_states
        self.tp = get_tp_group()
        self.device = device
        self.draft_device = torch.device(self.options.device or f"cuda:{tp_size}")
        self.colocated = self.draft_device.index == 0
        self.requests: dict[int, DraftRequest] = {}
        self.request_serial = 0
        self.runtime: DraftRuntime | None = None
        self.control_stream: torch.cuda.Stream | None = None
        self.forecast_stream: torch.cuda.Stream | None = None
        self.executor: ThreadPoolExecutor | None = None
        self.pending: PendingForecast | None = None
        self.deferred_step: DeferredStep | None = None
        self.draft_control: ThreadPoolExecutor | None = None
        self.tap_send: torch.cuda.Stream | None = None
        self.tap_receive: torch.cuda.Stream | None = None
        self.proposal_receive: torch.cuda.Stream | None = None
        if self.colocated:
            if (
                not fp8
                or tp_size != 2
                or vllm_config.cache_config.kv_cache_memory_bytes is not None
                or not SPEC_TOKENS + 1 < req_states.max_model_len <= 4096
            ):
                raise ValueError(
                    "Co-located JetSpec++ requires FP8 TP2, automatic KV cache "
                    "sizing and a model length between 17 and 4096"
                )
        elif (
            self.draft_device.index != tp_size
            or torch.accelerator.device_count() <= tp_size
            or self.device == self.draft_device
        ):
            raise ValueError(f"JetSpec++ requires dedicated visible cuda:{tp_size}")
        if self.tp.rank_in_group == 0:
            if self.colocated and self.device != self.draft_device:
                raise ValueError("Co-located JetSpec++ requires rank zero on cuda:0")
            if not self.colocated:
                if not torch.cuda.can_device_access_peer(
                    self.device.index, self.draft_device.index
                ) or not torch.cuda.can_device_access_peer(
                    self.draft_device.index, self.device.index
                ):
                    raise ValueError(
                        "Deferred JetSpec++ requires bidirectional CUDA P2P"
                    )
                self.tap_receive = torch.cuda.Stream(device=self.draft_device)
                self.proposal_receive = torch.cuda.Stream(device=self.device)
            self.tap_send = torch.cuda.Stream(device=self.device)
            self.draft_control = ThreadPoolExecutor(max_workers=1)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if self.options.native_j3 and cudagraph_mode.name == "NONE":
            raise ValueError("Native JetSpec++ requires CUDA Graph capture")

    def capture(self) -> None:
        if not self.options.native_j3 or self.tp.rank_in_group != 0:
            return
        if self.runtime is not None:
            return
        verifier_stream = torch.cuda.current_stream(self.device)
        try:
            self._start_runtime()
            self._capture_native_forecast()
        finally:
            torch.cuda.set_stream(verifier_stream)

    def _start_runtime(self) -> None:
        from .draft_runtime import DraftRuntime

        self.control_stream = torch.cuda.Stream(device=self.draft_device)
        with torch.cuda.stream(self.control_stream):
            self.runtime = DraftRuntime(
                self.options.reference_root,
                self.decoder_root,
                self.options.release_root,
                device=self.draft_device,
                schedule=self.options.schedule,
                dataset=self.options.dataset,
                rows=self.options.rows,
                rows_min=self.options.rows_min,
                seed=self.options.seed,
                batch_rows=self.options.batch_rows,
            )
        if self.options.overlap:
            self.forecast_stream = torch.cuda.Stream(device=self.draft_device)
            self.executor = ThreadPoolExecutor(max_workers=1)

    def _capture_native_forecast(self) -> None:
        from .native_forecast import ForecastNativeA1
        from .native_graph import NativeJ3Graph
        from .native_redraft import NativeMissRedraft

        assert self.runtime is not None
        assert self.forecast_stream is not None and self.control_stream is not None
        self.forecast_stream.wait_stream(self.control_stream)
        assert self.draft_device.index is not None
        with (
            torch.accelerator.device_index(self.draft_device.index),
            torch.cuda.stream(self.forecast_stream),
        ):
            bridge = NativeJ3Graph(
                self.runtime._forecast_driver,
                self.options.reference_root,
                self.draft_device,
                min(max(self.req_states.max_model_len, 512), 2560),
                self.forecast_stream,
                target_root=self.decoder_root,
                release_root=self.options.release_root,
                stage_a_only=self.options.native_early_j0,
            )
            if not bridge.prepare():
                raise RuntimeError(bridge.disabled_reason)
            forecast = ForecastNativeA1(self.runtime, bridge)
            if not forecast.prepare():
                raise RuntimeError("Native JetSpec++ A1 capture is unavailable")
            self.runtime._native_j3 = bridge
            self.runtime._native_forecast = forecast
        redraft = NativeMissRedraft(
            self.runtime,
            self.options.reference_root,
            self.draft_device,
            bridge.max_context,
            self.control_stream,
        )
        if redraft.prepare():
            self.runtime._native_redraft = redraft
        else:
            LOGGER.warning(
                "Native JetSpec++ redraft unavailable: %s", redraft.disabled_reason
            )

    def _profile_colocated_runtime(self) -> None:
        """Charge the draft weights and serial proposal workspace to rank zero."""
        self._start_runtime()
        assert self.runtime is not None and self.control_stream is not None
        rows = max(1, self.req_states.max_model_len - SPEC_TOKENS - 2)
        with torch.cuda.stream(self.control_stream):
            prompt = torch.zeros(rows, device=self.device, dtype=torch.int64)
            taps = torch.zeros(
                (rows, len(TAP_LAYERS) * self.hidden_size),
                device=self.device,
                dtype=torch.bfloat16,
            )
            sequence = self.runtime.start(prompt, taps, 0)
            try:
                self.runtime.propose(sequence)
            finally:
                self.runtime.close(sequence)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        if self.tp.rank_in_group != 0:
            return
        self._forget(req_index)
        sampling = new_req_data.sampling_params
        prompt = new_req_data.prompt_token_ids
        eligible = bool(
            prompt
            and prompt == new_req_data.prefill_token_ids
            and not new_req_data.num_computed_tokens
            and not new_req_data.mm_features
            and new_req_data.prompt_embeds is None
            and sampling is not None
            and sampling.temperature == 0
            and sampling.n == 1
            and sampling.structured_outputs is None
        )
        self.requests[req_index] = DraftRequest(
            new_req_data.req_id, prompt or [], self.request_serial, eligible
        )
        self.request_serial += 1
        if not eligible:
            LOGGER.info(
                "JetSpec++ skipped a request outside its greedy full-prefill path"
            )

    def _forget(self, index: int) -> None:
        request = self.requests.pop(index, None)
        if request is None:
            return
        if self.pending is not None and self.pending.block is request.block:
            self.pending.retire()
        if request.sequence is not None:
            assert self.runtime is not None
            self.runtime.close(request.sequence)
        if request.stats:
            LOGGER.info("JetSpec++ request results %s", dict(request.stats))

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        for index, request in list(self.requests.items()):
            if request.request_id in finished_req_ids:
                self._forget(index)

    def reset_state(self) -> None:
        for index in list(self.requests):
            self._forget(index)

    @torch.inference_mode()
    def _forecast(
        self, pending: PendingForecast, ready: torch.cuda.Event
    ) -> ForecastPublication:
        assert self.runtime is not None
        stream = self.forecast_stream
        assert stream is not None
        stage = "refined"
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            if self.options.publish_first:
                first: DraftForecast | None = None

                def publish(forecast: DraftForecast) -> None:
                    nonlocal first
                    first = forecast
                    pending.publish(
                        ForecastPublication(forecast, stream.record_event(), "j0")
                    )

                rows = self.runtime.forecast(
                    pending.snapshot,
                    pending.block,
                    publish=publish,
                    should_refine=lambda: not pending.stop.is_set(),
                )
                if rows is first:
                    stage = "j0"
            else:
                native_forecasts = self.runtime.native_forecasts
                rows = self.runtime.forecast(pending.snapshot, pending.block)
                if self.runtime.native_forecasts != native_forecasts:
                    stage = "native-j0" if self.options.native_early_j0 else "native-j3"
            return ForecastPublication(rows, stream.record_event(), stage)

    def _poll_forecast(self, block: DraftBlock | None) -> ForecastPublication | None:
        pending = self.pending
        if pending is None:
            return None
        matches = pending.block is block
        early = pending.retire() if matches else None
        if pending.result.done():
            publication = pending.result.result()
            if publication.ready.query():
                self.pending = None
                return publication if matches else None
        if early is None or not early.ready.query():
            return None
        return early

    def _queue_forecast(self, request: DraftRequest) -> None:
        if self.executor is None:
            return
        if self.pending is not None and (
            self.options.publish_first or self.options.native_early_j0
        ):
            self._poll_forecast(None)
        if self.pending is not None:
            request.stats["forecast_skipped_busy"] += 1
            return
        assert self.runtime is not None and self.control_stream is not None
        assert request.sequence is not None and request.block is not None
        if self.options.native_early_j0:
            native = self.runtime._native_j3
            assert native is not None
            if request.sequence.true_taps.shape[1] > native.max_context:
                request.stats["forecasts_skipped_context"] += 1
                return
        snapshot = self.runtime.snapshot(request.sequence)
        ready = self.control_stream.record_event()
        pending = PendingForecast(request.block, snapshot)
        pending.result = self.executor.submit(self._forecast, pending, ready)
        self.pending = pending
        request.stats["forecasts_started"] += 1

    def prepare_deferred_proposal(
        self,
        input_batch: InputBatch,
        aux_hidden_states: list[torch.Tensor] | None,
        num_speculative_tokens: int,
    ) -> Callable[[list[list[int]]], None] | None:
        return self._prepare_deferred_proposal(
            input_batch, aux_hidden_states, num_speculative_tokens, None
        )

    def prepare_deferred_proposal_from_verification(
        self,
        input_batch: InputBatch,
        aux_hidden_states: list[torch.Tensor] | None,
        num_speculative_tokens: int,
        context: DeferredVerifierContext,
    ) -> Callable[[list[list[int]]], None] | None:
        return self._prepare_deferred_proposal(
            input_batch, aux_hidden_states, num_speculative_tokens, context
        )

    def _prepare_deferred_proposal(
        self,
        input_batch: InputBatch,
        aux_hidden_states: list[torch.Tensor] | None,
        num_speculative_tokens: int,
        context: DeferredVerifierContext | None,
    ) -> Callable[[list[list[int]]], None] | None:
        if self.deferred_step is not None:
            raise RuntimeError("The previous JetSpec++ step has not been collected")
        if input_batch.num_reqs != 1:
            raise ValueError("Deferred JetSpec++ requires one scheduled request")
        width = (
            SPEC_TOKENS
            if num_speculative_tokens == SPEC_TOKENS
            and not input_batch.has_structured_output_reqs
            else 0
        )
        pending = DeferredStep(input_batch, width)
        self.deferred_step = pending
        if self.draft_control is None or not width:
            return None

        index = int(input_batch.idx_mapping_np[0])
        request = self.requests.get(index)
        if request is None or not request.eligible:
            return None
        if request.request_id != input_batch.req_ids[0]:
            raise RuntimeError("JetSpec++ slot does not match the scheduled request")
        rows = int(input_batch.query_start_loc_np[1])
        prefill = request.sequence is None
        if prefill:
            valid = (
                rows == len(request.prompt_tokens) and not input_batch.num_draft_tokens
            )
        else:
            valid = (
                not input_batch.has_prefill
                and input_batch.num_draft_tokens == SPEC_TOKENS
                and rows == SPEC_TOKENS + 1
            )
        limit = min(self.req_states.max_seq_len[index], self.req_states.max_model_len)
        if (
            not valid
            or limit - (rows if prefill else request.committed) <= SPEC_TOKENS + 1
        ):
            self._forget(index)
            return None

        tail_packet = (
            produce_target_tail(self, input_batch, context)
            if context is not None
            else None
        )
        current = torch.cuda.current_stream(self.device)
        assert self.tap_send is not None
        with torch.cuda.stream(self.tap_send):
            self.tap_send.wait_stream(current)
            taps = self._collect_taps(aux_hidden_states, rows)
            assert aux_hidden_states is not None
            for layer in aux_hidden_states:
                layer.record_stream(self.tap_send)
            if self.tap_receive is None:
                draft_taps = taps
                ready = self.tap_send.record_event()
            else:
                with torch.cuda.stream(self.tap_receive):
                    draft_taps = taps.to(self.draft_device, non_blocking=True)
                    ready = self.tap_receive.record_event()

        executor = self.draft_control
        pending.expects_verdict = True

        def on_sampled(sampled: list[list[int]]) -> None:
            if pending.future is not None or len(sampled) != 1:
                raise RuntimeError("Invalid JetSpec++ sampled output")
            pending.future = executor.submit(
                self._draft_after_verification,
                index,
                request,
                sampled[0],
                draft_taps,
                ready,
                prefill,
                limit,
                tail_packet,
            )

        return on_sampled

    @torch.inference_mode()
    def _draft_after_verification(
        self,
        index: int,
        request: DraftRequest,
        sampled_ids: list[int],
        draft_taps: torch.Tensor,
        inputs_ready: torch.cuda.Event,
        prefill: bool,
        limit: int,
        tail_packet: TargetTailPacket | None,
    ) -> tuple[torch.Tensor, torch.cuda.Event] | None:
        sampled = len(sampled_ids)
        if prefill:
            committed = len(request.prompt_tokens)
            if sampled != 1:
                raise RuntimeError("Expected one sampled token after full prefill")
            tap_rows = committed
        else:
            if not 1 <= sampled <= SPEC_TOKENS + 1:
                raise RuntimeError("Invalid B16 verification result")
            committed = request.committed + sampled
            tap_rows = sampled
            request.stats["verified_rounds"] += 1
            request.stats["accepted_drafts"] += sampled - 1
        if limit - committed <= SPEC_TOKENS + 1:
            self._forget(index)
            return None
        ready, attempted = self._match_forecast(request)
        if self.runtime is None:
            if self.colocated:
                raise RuntimeError("Co-located JetSpec++ draft was not memory-profiled")
            self._start_runtime()
        assert self.control_stream is not None
        with torch.cuda.stream(self.control_stream):
            self.control_stream.wait_event(inputs_ready)
            if self.options.native_j3 and ready is not None:
                self.control_stream.wait_event(ready.ready)
            draft_taps.record_stream(self.control_stream)
            tokens = self._advance_request(
                request,
                draft_taps[:tap_rows],
                sampled,
                sampled_ids[-1],
                committed,
                ready,
                attempted or self.options.overlap,
                tail_packet,
            )
            if self.proposal_receive is None:
                return tokens, self.control_stream.record_event()
            with torch.cuda.stream(self.proposal_receive):
                proposal = tokens.to(self.device, non_blocking=True)
                return proposal, self.proposal_receive.record_event()

    def _collect_taps(
        self, aux_hidden_states: list[torch.Tensor] | None, tap_rows: int
    ) -> torch.Tensor:
        if aux_hidden_states is None or len(aux_hidden_states) != len(TAP_LAYERS):
            raise RuntimeError("JetSpec++ did not receive five target taps")
        if any(
            tap.ndim != 2
            or tap.shape[0] < tap_rows
            or tap.shape[1] != self.hidden_size
            or tap.dtype != torch.bfloat16
            for tap in aux_hidden_states
        ):
            raise RuntimeError("JetSpec++ target taps have unexpected shape or dtype")
        return torch.cat([tap[:tap_rows] for tap in aux_hidden_states], dim=-1)

    def _match_forecast(
        self, request: DraftRequest
    ) -> tuple[ForecastPublication | None, bool]:
        pending = self.pending
        native = self.runtime._native_j3 if self.runtime is not None else None
        if (
            native is not None
            and not self.options.native_early_j0
            and pending is not None
            and pending.block is request.block
            and (prefix := pending.snapshot.prefix) is not None
            and prefix.length <= native.max_context
        ):
            publication = pending.result.result()
            if publication.forecast.source is not request.block:
                raise RuntimeError("Native forecast belongs to another request round")
            pending.retire()
            self.pending = None
            request.stats["exact_j3_joins"] += 1
            if publication.stage == "native-j3":
                request.stats["exact_native_j3_joins"] += 1
            return publication, True
        ready = self._poll_forecast(request.block)
        attempted = pending is not None and pending.block is request.block
        if ready is not None:
            request.stats["forecasts_ready"] += 1
            if self.options.publish_first or self.options.native_early_j0:
                request.stats[f"forecasts_{ready.stage}_ready"] += 1
        elif attempted:
            request.stats["forecasts_late"] += 1
        return ready, attempted

    def _advance_request(
        self,
        request: DraftRequest,
        true_taps: torch.Tensor,
        sampled: int,
        bonus: int,
        committed: int,
        ready: ForecastPublication | None,
        attempted: bool,
        tail_packet: TargetTailPacket | None,
    ) -> torch.Tensor:
        assert self.runtime is not None and self.control_stream is not None
        if request.sequence is None:
            request.sequence = self.runtime.start(
                request.prompt_tokens,
                true_taps,
                bonus,
                prompt_index=request.prompt_index,
            )
        else:
            assert request.block is not None
            hit = self.runtime.commit(
                request.sequence,
                request.block,
                accepted_count=sampled - 1,
                bonus_token=bonus,
                true_taps=true_taps,
                candidates=ready.forecast if ready is not None else None,
                forecast_attempted=attempted,
            )
            if hit:
                request.stats["forecast_hits"] += 1
                if ready is not None and (
                    self.options.publish_first or self.options.native_early_j0
                ):
                    request.stats[f"forecast_{ready.stage}_hits"] += 1
        if self.needs_deferred_verifier_context:
            request.stats["target_tail_steps"] += 1
            if tail_packet is not None:
                request.stats["target_tail_packets"] += 1
                if tail_packet.offer(
                    self.runtime,
                    request.sequence,
                    self.control_stream,
                    committed,
                    true_taps.shape[0],
                ):
                    request.stats["target_tail_accepted"] += 1
                    request.stats["target_tail_rows"] += true_taps.shape[0]
        request.committed = committed
        request.block = self.runtime.propose(request.sequence)
        if request.sequence.native_redrafts:
            request.stats["native_j0_redrafts"] = request.sequence.native_redrafts
        tokens = request.block.token_ids
        if tokens.shape != (SPEC_TOKENS,) or tokens.dtype != torch.int64:
            raise RuntimeError("JetSpec++ expected 15 int64 draft token IDs")
        tokens.record_stream(self.control_stream)
        self._queue_forecast(request)
        return tokens

    @with_gpu_sync_check
    def take_deferred_proposal(self) -> tuple[InputBatch, torch.Tensor] | None:
        pending = self.deferred_step
        self.deferred_step = None
        if pending is None:
            return None

        result = torch.full(
            (1, pending.width), -1, dtype=torch.int64, device=self.device
        )
        if not pending.width:
            return pending.batch, result
        proposed = False
        error = None
        if pending.expects_verdict:
            try:
                if pending.future is None:
                    raise RuntimeError(
                        "JetSpec++ did not receive the native sampled IDs"
                    )
                proposal = pending.future.result()
                if proposal is not None:
                    tokens, ready = proposal
                    stream = torch.cuda.current_stream(self.device)
                    stream.wait_event(ready)
                    tokens.record_stream(stream)
                    result[0].copy_(tokens)
                    proposed = True
            except Exception as exc:
                error = exc
        self.tp.broadcast(result, src=0)
        if error is not None:
            raise error
        # Only rank zero replies to the scheduler. The peer receives masked
        # drafts on a decline, while the scheduler gets no draft columns.
        if self.tp.rank_in_group == 0 and not proposed:
            result = result[:, :0]
        return pending.batch, result

    def shutdown(self) -> None:
        try:
            if self.draft_control is not None:
                self.draft_control.shutdown(wait=True, cancel_futures=True)
            if self.pending is not None:
                self.pending.retire()
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
            if self.runtime is not None and self.runtime._native_j3 is not None:
                self.runtime._native_j3.close()
                self.runtime._native_forecast = None
                LOGGER.info(
                    "Native %s A1 forecasts=%d",
                    "J0" if self.options.native_early_j0 else "J3",
                    self.runtime.native_forecasts,
                )
            for stream in (
                self.forecast_stream,
                self.control_stream,
                self.tap_send,
                self.tap_receive,
                self.proposal_receive,
            ):
                if stream is not None:
                    stream.synchronize()
            self.pending = None
            self.deferred_step = None
            self.reset_state()
            self.runtime = None
        finally:
            super().shutdown()

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        if not (dummy_run or is_profile):
            raise RuntimeError("JetSpec++ proposals must use the deferred path")
        if (
            is_profile
            and self.colocated
            and self.tp.rank_in_group == 0
            and self.runtime is None
        ):
            self._profile_colocated_runtime()
        return torch.full(
            (input_batch.num_reqs, SPEC_TOKENS),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
