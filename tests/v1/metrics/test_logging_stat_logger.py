# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for LoggingStatLogger via StatLoggerManager.record() and log()."""

import logging

import pytest
import regex as re

from vllm.compilation.cuda_graph import CUDAGraphLogging, CUDAGraphStat
from vllm.config import CompilationConfig, CUDAGraphMode, VllmConfig
from vllm.config.device import DeviceConfig
from vllm.v1.engine import FinishReason
from vllm.v1.metrics.loggers import StatLoggerManager
from vllm.v1.metrics.stats import (
    FinishedRequestStats,
    IterationStats,
    SchedulerIterationDetails,
    SchedulerStats,
)

LOGGER_NAME = "vllm.v1.metrics.loggers"


class _StubPrometheusStatLogger:
    """Stand-in for PrometheusStatLogger, which requires a registry."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def record(self, *args, **kwargs) -> None:
        pass

    def log(self) -> None:
        pass


@pytest.fixture()
def _mock_prometheus(monkeypatch):
    monkeypatch.setattr(
        "vllm.v1.metrics.loggers.PrometheusStatLogger", _StubPrometheusStatLogger
    )


@pytest.fixture()
def manager(_mock_prometheus, caplog_vllm):
    return StatLoggerManager(VllmConfig(device_config=DeviceConfig(device="cpu")))


@pytest.fixture()
def aggregated_manager(_mock_prometheus, caplog_vllm):
    return StatLoggerManager(
        VllmConfig(device_config=DeviceConfig(device="cpu")),
        aggregate_engine_logging=True,
    )


def _iteration(
    prompt_tokens: int = 0, gen_tokens: int = 0, finished: int = 0
) -> IterationStats:
    it = IterationStats()
    it.prompt_token_stats.computed = prompt_tokens
    it.num_generation_tokens = gen_tokens
    it.finished_requests = [
        FinishedRequestStats(finish_reason=FinishReason.LENGTH) for _ in range(finished)
    ]
    return it


def _log_and_capture(manager, caplog) -> logging.LogRecord:
    before = len(caplog.records)
    manager.log()
    stats = [
        r for r in caplog.records[before:] if "Avg prompt throughput" in r.getMessage()
    ]
    assert stats, "expected the periodic serving-stats line"
    return stats[-1]


def _throughput(line: str, field: str) -> float:
    match = re.search(rf"{field} throughput: ([\d.]+) tokens/s", line)
    assert match, line
    return float(match.group(1))


def test_iteration_counters_log_then_reset(manager, caplog_vllm):
    caplog_vllm.set_level(logging.DEBUG, logger=LOGGER_NAME)
    manager.record(None, _iteration(prompt_tokens=100, gen_tokens=200, finished=3))
    manager.record(None, _iteration(prompt_tokens=100, gen_tokens=200, finished=1))

    record = _log_and_capture(manager, caplog_vllm)
    line = record.getMessage()
    assert record.levelno == logging.INFO
    assert "Finished: 4 reqs" in line
    assert _throughput(line, "Avg prompt") > 0
    assert _throughput(line, "Avg generation") > 0

    # A new interval starts from zero: nothing recorded, nothing carried.
    record = _log_and_capture(manager, caplog_vllm)
    line = record.getMessage()
    assert "Finished: 0 reqs" in line
    assert _throughput(line, "Avg prompt") == 0.0
    assert _throughput(line, "Avg generation") == 0.0


def test_scheduler_values_reflect_latest_snapshot(manager, caplog_vllm):
    caplog_vllm.set_level(logging.DEBUG, logger=LOGGER_NAME)
    manager.record(
        SchedulerStats(num_running_reqs=3, num_waiting_reqs=1),
        _iteration(gen_tokens=10),
    )
    manager.record(
        SchedulerStats(num_running_reqs=7, num_waiting_reqs=2),
        _iteration(gen_tokens=10),
    )

    line = _log_and_capture(manager, caplog_vllm).getMessage()
    assert "Running: 7 reqs" in line
    assert "Waiting: 2 reqs" in line


def test_iteration_lines_have_an_elapsed_time_only_when_timed(manager, caplog_vllm):
    caplog_vllm.set_level(logging.INFO, logger=LOGGER_NAME)
    records = [
        SchedulerIterationDetails(0, 1, 8, 2, 2, elapsed_ms=1.5),
        SchedulerIterationDetails(1, 0, 0, 2, 2),
        SchedulerIterationDetails(2, 0, 0, 0, 0, is_dummy=True),
        SchedulerIterationDetails(3, 0, 0, 0, 0, elapsed_ms=0.0, is_dummy=True),
    ]
    manager.record(SchedulerStats(iteration_records=records), None)

    lines = [record.getMessage() for record in caplog_vllm.records]
    lines = [line for line in lines if "Iteration(" in line]
    assert [line.split("generation tokens")[1] for line in lines] == [
        ", iteration elapsed time: 1.50 ms, CPU KV cache usage: 0.0%",
        ", CPU KV cache usage: 0.0%",
        " (dummy), CPU KV cache usage: 0.0%",
        ", iteration elapsed time: 0.00 ms (dummy), CPU KV cache usage: 0.0%",
    ]


def test_preemptions_and_corrupted_render(manager, caplog_vllm, monkeypatch):
    caplog_vllm.set_level(logging.DEBUG, logger=LOGGER_NAME)
    monkeypatch.setattr(
        "vllm.v1.metrics.loggers.envs.VLLM_COMPUTE_NANS_IN_LOGITS", True
    )
    it = _iteration(gen_tokens=10)
    it.num_corrupted_reqs = 2
    manager.record(SchedulerStats(num_preempted_reqs=5), it)

    line = _log_and_capture(manager, caplog_vllm).getMessage()
    assert "Preemptions: 5" in line
    assert "Corrupted: 2 reqs" in line


def test_aggregated_logger_sums_engines(aggregated_manager, caplog_vllm):
    caplog_vllm.set_level(logging.DEBUG, logger=LOGGER_NAME)
    aggregated_manager.record(
        SchedulerStats(num_running_reqs=3, num_waiting_reqs=1),
        _iteration(gen_tokens=100, finished=2),
        engine_idx=0,
    )

    record = _log_and_capture(aggregated_manager, caplog_vllm)
    line = record.getMessage()
    assert "Engines Aggregated" in line
    assert "Running: 3 reqs" in line
    assert "Finished: 2 reqs" in line
    assert _throughput(line, "Avg generation") > 0


def test_quiet_intervals_drop_to_debug(manager, caplog_vllm):
    caplog_vllm.set_level(logging.DEBUG, logger=LOGGER_NAME)

    # Prompt-only activity logs at INFO.
    manager.record(None, _iteration(prompt_tokens=1000))
    assert _log_and_capture(manager, caplog_vllm).levelno == logging.INFO

    # One quiet interval keeps INFO (the previous interval was active)...
    assert _log_and_capture(manager, caplog_vllm).levelno == logging.INFO

    # ...the second quiet interval drops to DEBUG.
    assert _log_and_capture(manager, caplog_vllm).levelno == logging.DEBUG

    # Generation-only activity restores INFO.
    manager.record(None, _iteration(gen_tokens=1000))
    record = _log_and_capture(manager, caplog_vllm)
    assert record.levelno == logging.INFO
    assert _throughput(record.getMessage(), "Avg generation") > 0


def test_cudagraph_summary_groups_steps_by_mode_and_batch():
    """Each interval summarizes steps per (mode, batch kind) with their share,
    tokens and padding, and counts the eager steps that no prefill graph could
    hold, the case raising max_prefill_cudagraph_capture_tokens fixes."""
    cudagraph_logging = CUDAGraphLogging(
        CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            max_prefill_cudagraph_capture_tokens=512,
            max_decode_cudagraph_capture_requests=128,
            max_decode_cudagraph_capture_tokens=512,
        )
    )
    steps = [(120, 128, "FULL", True)] * 3 + [
        (300, 320, "PIECEWISE", False),
        (700, 700, "NONE", False),
        (400, 400, "NONE", False),
    ]
    for unpadded, padded, mode, is_decode in steps:
        cudagraph_logging.observe(
            CUDAGraphStat(unpadded, padded, padded - unpadded, mode, is_decode)
        )
    assert cudagraph_logging.summary().splitlines() == [
        (
            "CUDA graphs: 6 steps, 33.3% eager (configured FULL_AND_PIECEWISE, "
            "PIECEWISE prefill graphs up to 512 tokens, FULL decode graphs up to "
            "128 requests within 512 tokens):"
        ),
        "| Mode      | Batch   | Steps | Share | Avg tokens | Max tokens | Padding |",
        "| --------- | ------- | ----- | ----- | ---------- | ---------- | ------- |",
        "| FULL      | decode  | 3     | 50.0% | 120        | 120        | 6.2%    |",
        "| PIECEWISE | prefill | 1     | 16.7% | 300        | 300        | 6.2%    |",
        "| NONE      | prefill | 2     | 33.3% | 550        | 700        | 0.0%    |",
        (
            "1 of 2 eager steps had more tokens than "
            "max_prefill_cudagraph_capture_tokens=512."
        ),
    ]


def test_cudagraph_summary_shared_routine_has_no_request_limit():
    """FULL mode captures no request-keyed decode graphs: decode batches replay
    the token-keyed graphs, so only the token limit applies to them."""
    cudagraph_logging = CUDAGraphLogging(
        CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL,
            max_prefill_cudagraph_capture_tokens=512,
            max_decode_cudagraph_capture_requests=128,
        )
    )
    cudagraph_logging.observe(CUDAGraphStat(120, 128, 8, "FULL", True))
    assert cudagraph_logging.summary().splitlines()[0] == (
        "CUDA graphs: 1 steps, 0.0% eager (configured FULL, FULL graphs for decode "
        "and prefill up to 512 tokens):"
    )


@pytest.mark.parametrize(
    ("mode", "effective_max", "unpadded", "expected_header", "expected_over"),
    [
        (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            256,
            280,
            "PIECEWISE prefill graphs up to 256 tokens",
            (
                "1 of 1 eager steps had more tokens than "
                "max_prefill_cudagraph_capture_tokens=256."
            ),
        ),
        (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            1,
            128,
            "PIECEWISE prefill graphs up to 1 tokens",
            (
                "1 of 1 eager steps had more tokens than "
                "max_prefill_cudagraph_capture_tokens=1."
            ),
        ),
        (
            CUDAGraphMode.FULL_AND_PIECEWISE,
            0,
            24,
            (
                "configured FULL_AND_PIECEWISE, FULL decode graphs up to 128 requests "
                "within 512 tokens):"
            ),
            None,
        ),
        (
            CUDAGraphMode.FULL,
            256,
            280,
            "FULL graphs for decode and prefill up to 256 tokens",
            (
                "1 of 1 eager steps had more tokens than "
                "max_prefill_cudagraph_capture_tokens=256."
            ),
        ),
    ],
)
def test_cudagraph_summary_syncs_worker_effective_prefill_limit(
    mode: CUDAGraphMode,
    effective_max: int,
    unpadded: int,
    expected_header: str,
    expected_over: str | None,
) -> None:
    """CUDAGraphLogging must reflect worker-trimmed prefill limits instead of
    the stale frontend CompilationConfig cap."""
    cudagraph_logging = CUDAGraphLogging(
        CompilationConfig(
            cudagraph_mode=mode,
            max_prefill_cudagraph_capture_tokens=512,
            max_decode_cudagraph_capture_requests=128,
            max_decode_cudagraph_capture_tokens=512,
        )
    )
    cudagraph_logging.observe(
        CUDAGraphStat(
            unpadded,
            unpadded,
            0,
            "NONE",
            False,
            max_prefill_tokens=effective_max,
        )
    )
    summary = cudagraph_logging.summary()
    assert cudagraph_logging.max_prefill_tokens == effective_max
    assert expected_header in summary
    if expected_over is not None:
        assert expected_over in summary
    else:
        assert "prefill graphs up to" not in summary
        assert "had more tokens than" not in summary


def test_cudagraph_summary_none_limit_preserves_config_limit() -> None:
    """Legacy CUDAGraphStat values without max_prefill_tokens keep the config cap."""
    cudagraph_logging = CUDAGraphLogging(
        CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            max_prefill_cudagraph_capture_tokens=512,
            max_decode_cudagraph_capture_requests=128,
            max_decode_cudagraph_capture_tokens=512,
        )
    )
    cudagraph_logging.observe(CUDAGraphStat(700, 700, 0, "NONE", False))
    assert cudagraph_logging.max_prefill_tokens == 512
    assert "max_prefill_cudagraph_capture_tokens=512." in cudagraph_logging.summary()
