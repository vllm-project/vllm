# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for `/pause?mode=wait` and `/sleep?mode=wait` with
in-flight online beam search (issue #77563)."""

from __future__ import annotations

import asyncio
import queue
from collections import Counter, deque
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.v1.core.utils import create_scheduler
from vllm import CompletionOutput, RequestOutput, SamplingParams
from vllm.config import VllmConfig, WatermarkConfig
from vllm.distributed.weight_transfer.state import WeightVersionState
from vllm.entrypoints.generate.beam_search.online import BeamSearchOnlineMixin
from vllm.exceptions import RetryableRequestError
from vllm.inputs import TokensInput
from vllm.logprobs import Logprob
from vllm.sampling_params import BeamSearchParams
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import (
    CheckpointState,
    EngineCoreOutputs,
    EngineCoreRequest,
    EngineCoreRequestType,
)
from vllm.v1.engine.core import (
    DPEngineCoreProc,
    EngineCore,
    EngineCoreProc,
    EngineShutdownState,
)
from vllm.v1.engine.core_client import DPLBAsyncMPClient
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


class _Tokenizer:
    eos_token_id = 0

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(str(t) for t in token_ids)


class _Renderer:
    def get_tokenizer(self) -> _Tokenizer:
        return _Tokenizer()


class _InputProcessor:
    def __init__(self) -> None:
        self.vllm_config = SimpleNamespace(
            watermark_config=WatermarkConfig(key=42),
            speculative_config=None,
            model_config=SimpleNamespace(is_diffusion=False),
        )
        self.generation_config_fields: dict[str, Any] = {}

    def resolve_watermarking(self, params: BeamSearchParams) -> bool:
        return False


class _FakeModelExecutor:
    """Minimal deterministic executor feeding fixed logprobs to EngineCore.step."""

    def __init__(self, *, emit_eos_at_prompt_len: int | None = None) -> None:
        self.emit_eos_at_prompt_len = emit_eos_at_prompt_len
        self.is_sleeping = False
        self.sleep_calls: list[int] = []
        self.wake_calls: list[list[str] | None] = []
        self.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_extensible_kv_cache=False)
        )
        self._last_output: ModelRunnerOutput | None = None

    def execute_model(
        self, scheduler_output: Any, non_block: bool = False
    ) -> Future[ModelRunnerOutput]:
        req_ids: list[str] = []
        sampled_token_ids: list[list[int]] = []
        lp_tokens: list[list[int]] = []
        lp_scores: list[list[float]] = []
        lp_ranks: list[int] = []

        for req_id in scheduler_output.num_scheduled_tokens:
            req_ids.append(req_id)
            req_len = 0
            for new_req in scheduler_output.scheduled_new_reqs:
                if new_req.req_id == req_id:
                    req_len = len(new_req.prompt_token_ids)
                    break
            if (
                self.emit_eos_at_prompt_len is not None
                and req_len >= self.emit_eos_at_prompt_len
            ):
                sampled_token_ids.append([0])
                lp_tokens.append([0, 0, 0, 0, 0])
                lp_scores.append([-0.1, -0.1, -10.0, -10.0, -10.0])
            else:
                sampled_token_ids.append([11])
                lp_tokens.append([11, 11, 12, 13, 14])
                lp_scores.append([-0.1, -0.1, -0.2, -0.3, -0.4])
            lp_ranks.append(1)

        logprobs = (
            LogprobsLists(
                np.array(lp_tokens, dtype=np.int32),
                np.array(lp_scores, dtype=np.float32),
                np.array(lp_ranks, dtype=np.int32),
            )
            if req_ids
            else None
        )
        output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
        )
        fut: Future[ModelRunnerOutput] = Future()
        fut.set_result(output)
        return fut

    def collective_rpc(
        self, method: str, timeout: float | None = None, args: tuple = ()
    ) -> list[Any]:
        return [None]

    def sleep(self, level: int) -> None:
        self.is_sleeping = True
        self.sleep_calls.append(level)

    def wake_up(self, tags: list[str] | None = None) -> None:
        self.is_sleeping = False
        self.wake_calls.append(tags)

    def reset_mm_cache(self) -> None:
        pass

    def reset_encoder_cache(self) -> None:
        pass


class _BeamEngineHarness(BeamSearchOnlineMixin):
    """Connects real `BeamSearchOnlineMixin`, real `EngineCoreProc`, and real
    `Scheduler` on CPU so pause/sleep drain races are tested deterministically."""

    def __init__(
        self,
        *,
        max_num_seqs: int = 8,
        emit_eos_at_prompt_len: int | None = None,
    ) -> None:
        self.renderer = _Renderer()
        self.engine_client = self
        self.input_processor = _InputProcessor()

        core = object.__new__(EngineCoreProc)
        core.vllm_config = VllmConfig()
        core.collect_stats = False
        core._weight_version = WeightVersionState()
        core._checkpoint_state = CheckpointState.RUNNING
        core._checkpoint_error = None
        core._checkpoint_release_weights = False
        core._startup_kv_engine_id = None
        core._kv_cache_reclaimable = False
        core.mm_receiver_cache = None
        core.scheduler = create_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            max_num_seqs=max_num_seqs,
        )
        core.model_executor = _FakeModelExecutor(
            emit_eos_at_prompt_len=emit_eos_at_prompt_len
        )
        core.input_queue = queue.Queue()
        core.output_queue = queue.Queue()
        core._deferred_inputs = deque()
        core.aborts_queue = queue.Queue()
        core.batch_queue = None
        core.engines_running = False
        core.shutdown_state = EngineShutdownState.RUNNING
        core._shutdown_deadline = float("inf")
        core.reject_new_requests = False
        core._idle_state_callbacks = []
        core.publish_dp_lb_stats = False
        core.prefill_schedule_interval = 1
        core.num_executed_steps = 0
        core.check_for_draft_tokens = False
        core.async_scheduling = False
        core.step_fn = core.step
        core.process_input_queue_block = False
        if hasattr(EngineCore, "end_continuation_group"):
            core._pending_continuation_reqs = {}
            core._active_continuation_groups = set()
        self.core = core

        self._waiters: dict[str, asyncio.Future[RequestOutput]] = {}
        self._prompts: dict[str, list[int]] = {}
        self.steps_executed = 0

    def _enqueue(self, req_type: EngineCoreRequestType, payload: Any) -> None:
        self.core.input_queue.put_nowait((req_type, payload))

    def _drain_outputs(self) -> None:
        while not self.core.output_queue.empty():
            item = self.core.output_queue.get_nowait()
            if isinstance(item, bytes):
                continue
            _, eco = item
            assert isinstance(eco, EngineCoreOutputs)
            if eco.utility_output is not None:
                continue
            packed_lps = eco.packed_logprobs
            for idx, out in enumerate(eco.outputs):
                if out.finish_reason is None and out.error is None:
                    continue
                fut = self._waiters.pop(out.request_id, None)
                prompt_tokens = self._prompts.pop(out.request_id, [])
                if fut is None or fut.done():
                    continue
                if out.error is not None:
                    fut.set_exception(out.error.to_exception())
                    continue
                lp_dict: dict[int, Logprob] | None = None
                if packed_lps is not None:
                    sliced = packed_lps.slice_request(idx)
                    if len(sliced.logprob_token_ids) > 0:
                        lp_dict = {
                            int(tok): Logprob(logprob=float(lp), rank=r)
                            for r, (tok, lp) in enumerate(
                                zip(
                                    sliced.logprob_token_ids[0],
                                    sliced.logprobs[0],
                                    strict=True,
                                )
                            )
                        }
                fut.set_result(
                    RequestOutput(
                        request_id=out.request_id,
                        prompt=None,
                        prompt_token_ids=prompt_tokens,
                        prompt_logprobs=None,
                        outputs=[
                            CompletionOutput(
                                index=0,
                                text="",
                                token_ids=list(out.new_token_ids),
                                cumulative_logprob=None,
                                logprobs=[lp_dict] if lp_dict is not None else None,
                                finish_reason=(
                                    str(out.finish_reason)
                                    if out.finish_reason is not None
                                    else None
                                ),
                            )
                        ],
                        finished=out.finish_reason is not None,
                    )
                )

    def pump_inputs(self) -> None:
        """Process all queued EngineCore inputs and idle callbacks (no step)."""
        while not self.core.input_queue.empty():
            self.core._handle_client_request(*self.core.input_queue.get_nowait())
        if not self.core.has_work():
            self.core._notify_idle_state_callbacks()
        self._drain_outputs()

    def step_once(self) -> bool:
        """Pump inputs, run one EngineCore step if it has work, and deliver
        outputs and idle callbacks."""
        self.pump_inputs()
        if not self.core.has_work():
            return False
        outputs, model_executed = self.core.step_fn()
        if model_executed:
            self.steps_executed += 1
        for output in outputs.items() if outputs else ():
            self.core.output_queue.put_nowait(output)
        if not self.core.has_work():
            self.core._notify_idle_state_callbacks()
        self._drain_outputs()
        return model_executed

    async def generate(
        self,
        prompt: TokensInput,
        sampling_params: SamplingParams,
        request_id: str,
        **kwargs: Any,
    ):
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[RequestOutput] = loop.create_future()
        self._waiters[request_id] = fut
        self._prompts[request_id] = list(prompt["prompt_token_ids"])
        req_kwargs: dict[str, Any] = {}
        if "continuation_group_id" in kwargs:
            req_kwargs["continuation_group_id"] = kwargs["continuation_group_id"]
        if "is_continuation" in kwargs:
            req_kwargs["is_continuation"] = kwargs["is_continuation"]
        request = Request(
            request_id=request_id,
            prompt_token_ids=list(prompt["prompt_token_ids"]),
            sampling_params=sampling_params,
            pooling_params=None,
            client_index=0,
            **req_kwargs,
        )
        self._enqueue(EngineCoreRequestType.ADD, (request, 0))
        try:
            yield await fut
        except (asyncio.CancelledError, GeneratorExit):
            self._waiters.pop(request_id, None)
            self._prompts.pop(request_id, None)
            self._enqueue(EngineCoreRequestType.ABORT, [request_id])
            raise

    async def end_continuation_group(self, group_id: str) -> None:
        if hasattr(self.core, "end_continuation_group"):
            self.core.end_continuation_group(group_id)
            if not self.core.has_work():
                self.core._notify_idle_state_callbacks()

    async def wait_for_enqueue(self, *, max_ticks: int = 20) -> None:
        for _ in range(max_ticks):
            if not self.core.input_queue.empty():
                return
            await asyncio.sleep(0)
        raise AssertionError("Timed out waiting for request enqueue")

    async def drive_until(self, predicate, *, max_iters: int = 200) -> None:
        for _ in range(max_iters):
            self.step_once()
            await asyncio.sleep(0)
            if predicate():
                return
        raise AssertionError("Timed out driving engine harness")


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_point", ["mid-step", "inter-step-gap"])
async def test_pause_wait_lets_running_beam_search_finish(pause_point: str) -> None:
    """`/pause?mode=wait` must let an in-flight beam search finish all steps
    instead of failing with HTTP 503 (`engine_paused`), wait until the search
    ends before completing the pause, and still reject new plain and beam
    search requests while draining."""
    harness = _BeamEngineHarness()
    prompt: TokensInput = {"type": "token", "prompt_token_ids": [1, 2, 3]}
    params = BeamSearchParams(
        beam_width=2, max_tokens=4, ignore_eos=True, watermarking=False
    )

    search_task = asyncio.create_task(
        anext(harness.beam_search(prompt, "beam-1", params))
    )
    await harness.wait_for_enqueue()

    if pause_point == "mid-step":
        # Put step 0 into the scheduler and run step 0 so its finished_req_id is
        # still pending when pause lands.
        harness.step_once()
        pause_future = harness.core.pause_generation(mode="wait", clear_cache=True)
    else:
        # Execute step 0 AND flush its finished_req_id so scheduler has zero
        # requests (exact inter-step gap between step 0 and step 1).
        harness.step_once()
        harness.step_once()
        assert not harness.core.has_work()
        pause_future = harness.core.pause_generation(mode="wait", clear_cache=True)

    # Pause must NOT complete yet because beam-1 is still in flight.
    assert isinstance(pause_future, Future)
    assert not pause_future.done()
    assert harness.core.reject_new_requests

    # While draining, a NEW plain request and a NEW beam search must be rejected
    # with RetryableRequestError (HTTP 503).
    new_plain = asyncio.create_task(
        anext(
            harness.generate(
                prompt, SamplingParams(max_tokens=2, watermarking=False), "new-plain"
            )
        )
    )
    new_beam = asyncio.create_task(
        anext(harness.beam_search(prompt, "new-beam", params))
    )
    await harness.drive_until(lambda: new_plain.done() and new_beam.done())
    with pytest.raises(RetryableRequestError, match="Generation is paused"):
        await new_plain
    with pytest.raises(RetryableRequestError, match="Generation is paused"):
        await new_beam

    # Drive engine until the running beam search finishes.
    await harness.drive_until(lambda: search_task.done() and pause_future.done())

    result = await search_task
    assert result.finished
    assert len(result.outputs) == 2
    for out in result.outputs:
        assert out.finish_reason == "length"
        assert len(out.token_ids) == 4
    assert pause_future.done()
    assert pause_future.result() is None

    # After resume, new requests succeed again.
    harness.core.resume_scheduler()
    after_resume = asyncio.create_task(
        anext(harness.beam_search(prompt, "beam-after-resume", params))
    )
    await harness.drive_until(after_resume.done)
    resumed_result = await after_resume
    assert len(resumed_result.outputs) == 2
    assert all(len(o.token_ids) == 4 for o in resumed_result.outputs)


@pytest.mark.asyncio
async def test_sleep_wait_drains_running_beam_search_before_sleeping() -> None:
    """`/sleep?level=1&mode=wait` must wait for a running beam search to finish
    all steps before offloading weights, while keeping new requests queued
    until `/wake_up`."""
    harness = _BeamEngineHarness()
    prompt: TokensInput = {"type": "token", "prompt_token_ids": [1, 2, 3]}
    params = BeamSearchParams(
        beam_width=2, max_tokens=4, ignore_eos=True, watermarking=False
    )

    search_task = asyncio.create_task(
        anext(harness.beam_search(prompt, "beam-sleep", params))
    )
    await harness.wait_for_enqueue()
    # Run step 0 and clear finished_req_ids (inter-step gap).
    harness.step_once()
    harness.step_once()

    sleep_future = harness.core.sleep(level=1, mode="wait")
    assert isinstance(sleep_future, Future)
    assert not sleep_future.done()
    assert harness.core.model_executor.sleep_calls == []

    # A new plain request arriving during sleep(mode="wait") must stay queued
    # and NOT run before sleep completes.
    queued_task = asyncio.create_task(
        anext(
            harness.generate(
                prompt, SamplingParams(max_tokens=1, watermarking=False), "queued-req"
            )
        )
    )
    await harness.wait_for_enqueue()

    await harness.drive_until(lambda: search_task.done() and sleep_future.done())

    result = await search_task
    assert len(result.outputs) == 2
    assert all(
        o.finish_reason == "length" and len(o.token_ids) == 4 for o in result.outputs
    )
    assert sleep_future.result() is None
    assert harness.core.model_executor.sleep_calls == [1]
    assert not queued_task.done()

    # Wake up and verify the queued request now completes.
    assert harness.core.wake_up() is True
    await harness.drive_until(queued_task.done)
    queued_result = await queued_task
    assert queued_result.finished


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["pause", "sleep"])
async def test_mode_abort_in_inter_step_gap_aborts_beam_search(kind: str) -> None:
    """`mode="abort"` landing in the inter-step gap must complete immediately
    and abort the search's next step cleanly with partial beams."""
    harness = _BeamEngineHarness()
    prompt: TokensInput = {"type": "token", "prompt_token_ids": [1, 2, 3]}
    params = BeamSearchParams(
        beam_width=2, max_tokens=4, ignore_eos=True, watermarking=False
    )

    search_task = asyncio.create_task(
        anext(harness.beam_search(prompt, "beam-abort", params))
    )
    await harness.wait_for_enqueue()
    # Complete step 0 and flush finished_req_ids so no request is in scheduler.
    harness.step_once()
    harness.step_once()

    if kind == "pause":
        res = harness.core.pause_generation(mode="abort", clear_cache=True)
    else:
        res = harness.core.sleep(level=1, mode="abort")

    # Abort completes immediately without waiting for the beam search.
    assert res is None
    if kind == "sleep":
        assert harness.core.model_executor.sleep_calls == [1]

    # When step 1 arrives, it must be aborted rather than queued or 503'd.
    await harness.drive_until(search_task.done)
    result = await search_task
    assert result.finished
    assert all(
        o.finish_reason == "abort" and len(o.token_ids) == 1 for o in result.outputs
    )


@pytest.mark.asyncio
async def test_pause_keep_does_not_wait_and_subsequent_wait_still_drains() -> None:
    """`mode="keep"` must not wait for an active beam search, and after resume
    a subsequent `mode="wait"` must still drain the remaining steps."""
    harness = _BeamEngineHarness()
    prompt: TokensInput = {"type": "token", "prompt_token_ids": [1, 2, 3]}
    params = BeamSearchParams(
        beam_width=2, max_tokens=4, ignore_eos=True, watermarking=False
    )

    search_task = asyncio.create_task(
        anext(harness.beam_search(prompt, "beam-keep", params))
    )
    await harness.wait_for_enqueue()
    harness.step_once()
    harness.step_once()

    # mode="keep" returns immediately without waiting.
    assert harness.core.pause_generation(mode="keep", clear_cache=False) is None
    assert not search_task.done()

    # Resume, run step 1, then pause with mode="wait" — must still wait!
    harness.core.resume_scheduler()
    await harness.wait_for_enqueue()
    harness.step_once()
    harness.step_once()

    wait_future = harness.core.pause_generation(mode="wait", clear_cache=True)
    assert isinstance(wait_future, Future)
    assert not wait_future.done()

    await harness.drive_until(lambda: search_task.done() and wait_future.done())
    result = await search_task
    assert all(
        o.finish_reason == "length" and len(o.token_ids) == 4 for o in result.outputs
    )
    assert wait_future.result() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["eos", "cancel"])
async def test_pause_wait_unblocks_on_early_eos_or_cancellation(
    stop_reason: str,
) -> None:
    """Early EOS completion or client cancellation must release continuation
    tracking so a pending `mode="wait"` pause never deadlocks."""
    harness = _BeamEngineHarness(
        emit_eos_at_prompt_len=4 if stop_reason == "eos" else None
    )
    prompt: TokensInput = {"type": "token", "prompt_token_ids": [1, 2, 3]}
    params = BeamSearchParams(
        beam_width=2,
        max_tokens=6,
        ignore_eos=False,
        watermarking=False,
    )

    search_task = asyncio.create_task(
        anext(harness.beam_search(prompt, f"beam-{stop_reason}", params))
    )
    await harness.wait_for_enqueue()
    harness.step_once()
    harness.step_once()

    pause_future = harness.core.pause_generation(mode="wait", clear_cache=True)
    assert isinstance(pause_future, Future)
    assert not pause_future.done()

    if stop_reason == "cancel":
        search_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await search_task
        await harness.drive_until(pause_future.done)
    else:
        await harness.drive_until(lambda: search_task.done() and pause_future.done())
        result = await search_task
        assert all(o.finish_reason == "stop" for o in result.outputs)

    assert pause_future.done()
    assert pause_future.result() is None
    assert not harness.core._active_continuation_groups
    assert not harness.core._pending_continuation_reqs


@pytest.mark.asyncio
async def test_queued_beam_search_step0_does_not_deadlock_pause_wait() -> None:
    """If step 0 of a beam search is still queued in `waiting` (not yet started)
    when `pause_generation(mode="wait")` arrives, pause must finish without
    deadlocking, and the queued beam search must run cleanly after resume."""
    harness = _BeamEngineHarness(max_num_seqs=1)
    prompt: TokensInput = {"type": "token", "prompt_token_ids": [1, 2, 3]}
    params = BeamSearchParams(
        beam_width=2, max_tokens=3, ignore_eos=True, watermarking=False
    )

    # Occupy the single running slot with a 2-token plain request.
    blocker = asyncio.create_task(
        anext(
            harness.generate(
                prompt, SamplingParams(max_tokens=2, watermarking=False), "blocker"
            )
        )
    )
    await harness.wait_for_enqueue()
    harness.step_once()  # blocker enters running and generates token 1/2.

    # Enqueue beam search step 0 behind blocker (sits in scheduler.waiting).
    queued_beam = asyncio.create_task(
        anext(harness.beam_search(prompt, "queued-beam", params))
    )
    await harness.wait_for_enqueue()
    harness.pump_inputs()

    pause_future = harness.core.pause_generation(mode="wait", clear_cache=False)
    assert isinstance(pause_future, Future)

    # Blocker drains and pause completes without waiting on queued-beam.
    await harness.drive_until(lambda: blocker.done() and pause_future.done())
    assert (await blocker).finished
    assert pause_future.result() is None
    assert not queued_beam.done()

    # After resume, queued-beam starts step 0 and completes all 3 tokens.
    harness.core.resume_scheduler()
    await harness.drive_until(queued_beam.done)
    result = await queued_beam
    assert len(result.outputs) == 2
    assert all(
        o.finish_reason == "length" and len(o.token_ids) == 3 for o in result.outputs
    )


def test_release_kv_cache_memory_rejects_draining_continuation() -> None:
    """`release_kv_cache_memory()` must refuse while a PAUSED_NEW drain is still
    waiting for an active continuation group."""
    harness = _BeamEngineHarness()
    harness.core._active_continuation_groups.add("group-1")
    harness.core.scheduler.set_pause_state(PauseState.PAUSED_NEW)

    with pytest.raises(RuntimeError, match="requires a completed pause"):
        harness.core.release_kv_cache_memory()


def test_dp_engine_core_keeps_wave_alive_while_draining_continuations() -> None:
    """`DPEngineCoreProc` must report local unfinished work while draining an
    active continuation group under `PAUSED_NEW`, but not under `PAUSED_ALL`."""
    core = object.__new__(DPEngineCoreProc)
    core.scheduler = MagicMock()
    core.scheduler.pause_state = PauseState.PAUSED_NEW
    core._active_continuation_groups = {"group-1"}

    assert core._has_draining_continuations() is True

    core.scheduler.pause_state = PauseState.PAUSED_ALL
    assert core._has_draining_continuations() is False

    core.scheduler.pause_state = PauseState.UNPAUSED
    assert core._has_draining_continuations() is False


@pytest.mark.asyncio
async def test_dp_lb_client_pins_continuation_group_to_same_engine() -> None:
    """All steps sharing a `continuation_group_id` must route to the DP engine
    that ran step 0, and `end_continuation_group_async` must target that engine
    and clear the affinity entry."""
    client = object.__new__(DPLBAsyncMPClient)
    client.client_count = 1
    client.client_index = 0
    client.core_engines = [b"eng-0", b"eng-1"]
    client.lb_engines = [[0, 0, 0.0], [0, 0, 0.0]]
    client.eng_start_index = 0
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.engine_inflight = Counter()
    client.continuation_group_engines = {}
    client.resources = SimpleNamespace(engine_dead=False)

    utility_calls: list[tuple[str, tuple[Any, ...], Any]] = []

    async def fake_call_utility(method: str, *args: Any, engine: Any) -> None:
        utility_calls.append((method, args, engine))

    client._call_utility_async = fake_call_utility  # type: ignore[method-assign]

    def _make_req(req_id: str, *, is_continuation: bool) -> EngineCoreRequest:
        return EngineCoreRequest(
            request_id=req_id,
            prompt_token_ids=None,
            mm_features=None,
            sampling_params=SamplingParams(max_tokens=1, watermarking=False),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            continuation_group_id="grp-1",
            is_continuation=is_continuation,
        )

    eng0 = client.get_core_engine_for_request(_make_req("step0", is_continuation=False))
    eng1_a = client.get_core_engine_for_request(
        _make_req("step1-b0", is_continuation=True)
    )
    eng1_b = client.get_core_engine_for_request(
        _make_req("step1-b1", is_continuation=True)
    )
    assert eng1_a == eng0
    assert eng1_b == eng0
    assert client.continuation_group_engines == {"grp-1": eng0}

    await client.end_continuation_group_async("grp-1")
    assert utility_calls == [("end_continuation_group", ("grp-1",), eng0)]
    assert client.continuation_group_engines == {}
