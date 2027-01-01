# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from concurrent.futures import Future
from typing import Any
from unittest.mock import PropertyMock, patch

import pytest
import torch

from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreRequest, checkpoint_resources
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
)
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput


class _SleepExecutor(Executor):
    def _init_executor(self) -> None:
        self.executions: list[SchedulerOutput] = []
        self._pending_output: ModelRunnerOutput | None = None

    def collective_rpc(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
    ) -> list[Any]:
        assert not non_block
        return [None]

    def check_health(self) -> None:
        pass

    @staticmethod
    def _completed(value: ModelRunnerOutput | None) -> Future:
        future = Future()
        future.set_result(value)
        return future

    def execute_model(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future:
        assert not self.is_sleeping, "model RPC while sleeping"
        self.executions.append(scheduler_output)
        if scheduler_output.total_num_scheduled_tokens == 0:
            output = EMPTY_MODEL_RUNNER_OUTPUT
        else:
            req_ids = list(scheduler_output.num_scheduled_tokens)
            self._pending_output = ModelRunnerOutput(
                req_ids=req_ids, sampled_token_ids=[[0] for _ in req_ids]
            )
            output = None
        return self._completed(output) if non_block else output

    def sample_tokens(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future:
        assert not self.is_sleeping, "sampling RPC while sleeping"
        assert self._pending_output is not None
        output, self._pending_output = self._pending_output, None
        return self._completed(output) if non_block else output


class _KVCacheInit:
    def _initialize_kv_caches(self, vllm_config: VllmConfig) -> KVCacheConfig:
        spec = AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        layer = KVCacheLayerConfig(FullAttentionManager.config(), spec)
        vllm_config.cache_config.num_gpu_blocks = 32
        return KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroup.from_layers({"layer": layer})],
        )


class _EngineCore(_KVCacheInit, EngineCore):
    def __init__(self, vllm_config: VllmConfig, executor_class: type[Executor]):
        super().__init__(vllm_config, executor_class, collect_stats=False)


class _EngineCoreProc(_KVCacheInit, EngineCoreProc):
    def __init__(self, vllm_config: VllmConfig, executor_class: type[Executor]):
        EngineCore.__init__(self, vllm_config, executor_class, collect_stats=False)
        self.engines_running = False


@pytest.fixture
def make_core():
    cores = []

    def make(*, batched: bool = False, proc: bool = False) -> EngineCore:
        vllm_config = EngineArgs(
            model="vllm/tiny-random-LlamaForCausalLM",
            enforce_eager=True,
            skip_tokenizer_init=True,
            enable_prefix_caching=False,
            block_size=16,
            max_model_len=64,
            max_num_seqs=4,
        ).create_engine_config()
        core_cls = _EngineCoreProc if proc else _EngineCore
        with patch.object(
            VllmConfig,
            "max_concurrent_batches",
            new_callable=PropertyMock,
            return_value=2 if batched else 1,
        ):
            core = core_cls(vllm_config, _SleepExecutor)
        cores.append(core)
        return core

    yield make
    for core in reversed(cores):
        core.shutdown()


def _add_request(core: EngineCore, request_id: str) -> None:
    request = EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
        mm_features=None,
        sampling_params=SamplingParams(temperature=0, max_tokens=16, ignore_eos=True),
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    core.add_request(*core.preprocess_add_request(request))


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("state", ["sleep1", "sleep2", "partial-wake", "prepare"])
def test_sleeping_steps_preserve_finished_requests(make_core, batched, state):
    """All sleep states hold abort cleanup without scheduling sleeping workers."""
    core = make_core(batched=batched)
    _add_request(core, "request")
    core.step_fn()
    if state in ("sleep1", "sleep2", "partial-wake"):
        core.sleep(level=2 if state == "sleep2" else 1, mode="keep")
        if state == "partial-wake":
            assert not core.wake_up(tags=["weights"])
    else:
        core.pause_scheduler(mode="keep", clear_cache=False)
        checkpoint_resources.prepare(core, release_weights=True)
    assert core.model_executor.is_sleeping
    assert not core.batch_queue

    core.abort_requests(["request"])
    executions = len(core.model_executor.executions)
    with patch.object(
        core.scheduler,
        "schedule",
        side_effect=AssertionError("scheduled while sleeping"),
    ):
        assert core.step_fn()[1] is False
    assert core.scheduler.finished_req_ids == {"request"}
    assert len(core.model_executor.executions) == executions


@pytest.mark.parametrize("batched", [False, True])
def test_full_wake_flushes_finished_requests_once(make_core, batched):
    """One awake step flushes all coalesced aborts before normal generation."""
    core = make_core(batched=batched)
    for request_id in ("first", "second"):
        _add_request(core, request_id)
    core.step_fn()
    core.sleep(level=1, mode="keep")
    core.abort_requests(["first", "second"])
    core.step_fn()
    executions = len(core.model_executor.executions)

    assert core.wake_up()
    assert core.step_fn()[1] is False
    assert len(core.model_executor.executions) == executions + 1
    cleanup = core.model_executor.executions[-1]
    assert cleanup.total_num_scheduled_tokens == 0
    assert cleanup.finished_req_ids == {"first", "second"}
    assert not core.scheduler.finished_req_ids

    _add_request(core, "next")
    assert core.step_fn()[1] is True
    assert core.model_executor.executions[-1].total_num_scheduled_tokens > 0
    assert core.scheduler.requests["next"].num_computed_tokens > 0


@pytest.mark.timeout(2)
@pytest.mark.parametrize("first_mode", ["abort", "keep"])
def test_repeated_sleep_does_not_spin_with_finished_requests(make_core, first_mode):
    """Repeated sleep keeps abort bookkeeping and skips an impossible store drain."""
    core = make_core()
    _add_request(core, "request")
    core.step()
    core.sleep(level=1, mode=first_mode)
    if first_mode == "keep":
        assert not core.scheduler.finished_req_ids
    else:
        assert core.scheduler.finished_req_ids == {"request"}
    executions = len(core.model_executor.executions)

    core.sleep(level=1, mode="abort", reset_connector=False)

    assert core.scheduler.finished_req_ids == {"request"}
    assert len(core.model_executor.executions) == executions
    assert core.model_executor.is_sleeping


def test_sleeping_batch_step_drains_only_inflight_work(make_core):
    """A queued output drains while a new request remains unscheduled asleep."""
    core = make_core(batched=True)
    _add_request(core, "inflight")
    core.step_with_batch_queue()
    assert len(core.batch_queue) == 1
    core.model_executor.sleep(level=1)
    _add_request(core, "waiting")
    executions = len(core.model_executor.executions)

    with patch.object(
        core.scheduler,
        "schedule",
        side_effect=AssertionError("scheduled while sleeping"),
    ):
        outputs, _ = core.step_with_batch_queue()
    assert outputs is not None
    assert not core.batch_queue
    assert len(core.scheduler.waiting) == 1
    assert core.scheduler.waiting[0].request_id == "waiting"
    assert len(core.model_executor.executions) == executions


def test_dp_pause_consensus_still_runs_while_sleeping(make_core):
    """Sleeping work is idle unless DP pause consensus requires another step."""
    core = make_core(proc=True)
    _add_request(core, "request")
    core.step()
    EngineCore.sleep(core, level=1, mode="keep")
    core.abort_requests(["request"])
    assert not core.has_work()

    core.engines_running = True
    assert core.has_work()
    executions = len(core.model_executor.executions)
    assert core.step() == ({}, False)
    assert core.scheduler.finished_req_ids == {"request"}
    assert len(core.model_executor.executions) == executions
