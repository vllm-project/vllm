# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import copy
import logging
from unittest.mock import AsyncMock, patch

import pytest

from tests.plugins.vllm_add_dummy_stat_logger.dummy_stat_logger.dummy_stat_logger import (  # noqa E501
    DummyStatLogger,
)
from tests.utils import wait_for_memory_to_settle
from vllm import SamplingParams
from vllm.config import CacheConfig
from vllm.platforms import current_platform
from vllm.v1.engine.async_llm import AsyncEngineArgs, AsyncLLM
from vllm.v1.metrics.iteration_workload import QueuedWorkload, ScheduledWorkload
from vllm.v1.metrics.loggers import PerEngineStatLoggerAdapter
from vllm.v1.metrics.ray_wrappers import RayPrometheusStatLogger
from vllm.v1.metrics.stats import SchedulerStats


def _required_utilization(engine_args: AsyncEngineArgs) -> float:
    # Unset resolves to 1.0 under the extensible KV cache, which does not need
    # that memory free up front; wait for the standard fraction instead.
    return (
        engine_args.gpu_memory_utilization or CacheConfig.DEFAULT_GPU_MEMORY_UTILIZATION
    )


@pytest.fixture
def log_stats_enabled_engine_args():
    """Shared fixture providing common AsyncEngineArgs configuration
    used across multiple tests.
    """
    return AsyncEngineArgs(
        model="distilbert/distilgpt2",
        dtype="half",
        disable_log_stats=False,
        enforce_eager=True,
    )


@pytest.mark.asyncio
async def test_async_llm_replace_default_loggers(log_stats_enabled_engine_args):
    """RayPrometheusStatLogger should replace the default PrometheusStatLogger."""
    engine = AsyncLLM.from_engine_args(
        log_stats_enabled_engine_args, stat_loggers=[RayPrometheusStatLogger]
    )
    try:
        assert engine.logger_manager is not None
        assert isinstance(
            engine.logger_manager.stat_loggers[0], RayPrometheusStatLogger
        )
    finally:
        engine.shutdown()
        wait_for_memory_to_settle(
            threshold_ratio=1.0 - _required_utilization(log_stats_enabled_engine_args)
        )


@pytest.mark.asyncio
async def test_async_llm_add_to_default_loggers(log_stats_enabled_engine_args):
    """It's still possible to use custom stat loggers exclusively by passing
    disable_log_stats=True in addition to a list of custom stat loggers.
    """
    # Create engine_args with disable_log_stats=True for this test
    disabled_log_engine_args = copy.deepcopy(log_stats_enabled_engine_args)
    disabled_log_engine_args.disable_log_stats = True

    # Disable default loggers; pass custom stat logger to the constructor
    engine = AsyncLLM.from_engine_args(
        disabled_log_engine_args, stat_loggers=[DummyStatLogger]
    )

    try:
        assert engine.logger_manager is not None
        assert len(engine.logger_manager.stat_loggers) == 2
        # DummyStatLogger is a per-engine logger, so the manager wraps it.
        per_engine_adapter = engine.logger_manager.stat_loggers[0]
        assert isinstance(per_engine_adapter, PerEngineStatLoggerAdapter)
        assert len(per_engine_adapter.per_engine_stat_loggers) == 1
        assert isinstance(
            per_engine_adapter.per_engine_stat_loggers[0],
            DummyStatLogger,
        )

        # log_stats is still True, since custom stat loggers are used
        assert engine.log_stats
    finally:
        engine.shutdown()
        wait_for_memory_to_settle(
            threshold_ratio=1.0 - _required_utilization(disabled_log_engine_args)
        )


@pytest.mark.asyncio
async def test_iteration_workload_reaches_custom_stat_loggers(
    log_stats_enabled_engine_args,
):
    """--enable-logging-iteration-details reports every iteration to stat
    loggers with its workload, the queued workload with the stats, and when
    the engine stops and resumes stepping.
    """
    engine_args = copy.deepcopy(log_stats_enabled_engine_args)
    engine_args.enable_logging_iteration_details = True
    all_stats: list[SchedulerStats] = []

    class RecordingStatLogger(DummyStatLogger):
        def record(self, scheduler_stats, *args, **kwargs):
            if scheduler_stats is not None:
                all_stats.append(scheduler_stats)

    engine = AsyncLLM.from_engine_args(engine_args, stat_loggers=[RecordingStatLogger])
    try:
        sampling_params = SamplingParams(max_tokens=8, ignore_eos=True)
        async for _ in engine.generate("Hello, my name is", sampling_params, "0"):
            pass

        # The engine stops once it has started, resumes with the request in its
        # queue, and stops again when the request has finished.
        idle_reports: list[SchedulerStats] = []
        async with asyncio.timeout(10):
            while len(idle_reports) < 3:
                await asyncio.sleep(0.01)
                idle_reports = [s for s in all_stats if s.engine_idle is not None]
        assert [stats.engine_idle for stats in idle_reports] == [True, False, True]
        resumed = idle_reports[1]

        records = [record for stats in all_stats for record in stats.iteration_records]
        prefill, decode = records[:2]
        timed = engine.vllm_config.gpu_iteration_timing
        assert all((record.elapsed_ms is not None) == timed for record in records)
        assert prefill.scheduled_workload == ScheduledWorkload()
        # The first decode attends to the prompt that the prefill computed.
        assert decode.scheduled_workload == ScheduledWorkload(
            sum_decode_kv_tokens=prefill.num_ctx_tokens
        )
        assert resumed.queued_workload == QueuedWorkload(
            num_prefill_requests=1, sum_prefill_tokens=prefill.num_ctx_tokens
        )
        all_stats.remove(resumed)
        assert all(stats.queued_workload == QueuedWorkload() for stats in all_stats)
    finally:
        engine.shutdown()
        wait_for_memory_to_settle(
            threshold_ratio=1.0 - _required_utilization(engine_args)
        )


@pytest.mark.asyncio
async def test_elastic_ep_scale_up_keeps_custom_stat_loggers(
    log_stats_enabled_engine_args,
):
    """Scale-up rebuilds the logger manager; custom loggers must survive it."""
    engine = AsyncLLM.from_engine_args(
        log_stats_enabled_engine_args, stat_loggers=[DummyStatLogger]
    )
    try:
        # Stop right after the loggers are rebuilt, before new engines start.
        with (
            patch.object(
                engine.engine_core,
                "prepare_elastic_ep",
                AsyncMock(side_effect=RuntimeError("stop")),
            ),
            pytest.raises(RuntimeError, match="stop"),
        ):
            await engine.scale_elastic_ep(2)

        assert engine.logger_manager is not None
        per_engine_adapter = engine.logger_manager.stat_loggers[0]
        assert isinstance(per_engine_adapter, PerEngineStatLoggerAdapter)
        assert set(per_engine_adapter.per_engine_stat_loggers) == {0, 1}
        assert all(
            isinstance(stat_logger, DummyStatLogger)
            for stat_logger in per_engine_adapter.per_engine_stat_loggers.values()
        )
    finally:
        engine.shutdown()
        wait_for_memory_to_settle(
            threshold_ratio=1.0 - _required_utilization(log_stats_enabled_engine_args)
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
@pytest.mark.parametrize("cudagraph_metrics", [False, True])
@pytest.mark.asyncio
async def test_async_llm_cudagraph_runtime_metrics(
    monkeypatch, caplog_vllm, cudagraph_metrics
):
    """Runtime graph statistics must reach the frontend logging table."""
    engine_args = AsyncEngineArgs(
        model="Qwen/Qwen3-0.6B",
        dtype="half",
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
        disable_log_stats=False,
        cudagraph_metrics=cudagraph_metrics,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1],
        },
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    try:
        # Engine initialization can reconfigure the vLLM logger.
        monkeypatch.setattr(logging.getLogger("vllm"), "propagate", True)
        caplog_vllm.clear()
        outputs = []
        async for output in engine.generate(
            "Hello, my name is",
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
            request_id="cudagraph-metrics",
        ):
            outputs.append(output)
        assert outputs[-1].finished
        assert len(outputs[-1].outputs[0].token_ids) == 8

        await engine.do_log_stats()
        tables = [
            message
            for message in caplog_vllm.messages
            if "**CUDAGraph Stats:**" in message
        ]
        if not cudagraph_metrics:
            assert not tables
            return

        assert tables, "No runtime CUDA graph statistics reached the frontend"
        rows = [
            [cell.strip() for cell in line.strip("|").split("|")]
            for table in tables
            for line in table.splitlines()
            if line.startswith("|")
        ]
        assert any(
            row[:4] == ["1", "1", "0", "FULL"] and int(row[4]) > 0 for row in rows
        ), "Expected a nonzero count of single-token FULL decode graph executions"
    finally:
        engine.shutdown()
        wait_for_memory_to_settle(
            threshold_ratio=1.0 - _required_utilization(engine_args)
        )
