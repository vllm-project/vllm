# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vllm.config import ParallelConfig
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine.core import (
    CheckpointState,
    DPEngineCoreProc,
    EngineCore,
    EngineCoreProc,
)


def _make_engine_core(
    cls: type[EngineCore],
    *,
    weight_transfer_config: object = None,
    incomplete_flags: list[bool] | None = None,
) -> Any:
    core: Any = object.__new__(cls)
    core._checkpoint_state = CheckpointState.RUNNING
    core._kv_cache_reclaimable = True
    core.vllm_config = SimpleNamespace(weight_transfer_config=weight_transfer_config)
    core.model_executor = MagicMock()
    core.model_executor.vllm_config.cache_config.enable_extensible_kv_cache = False
    core.model_executor.collective_rpc.return_value = (
        incomplete_flags if incomplete_flags is not None else [False]
    )
    core.scheduler = MagicMock()
    core.scheduler.pause_state = PauseState.PAUSED_ALL
    core.scheduler.has_unfinished_requests.return_value = False
    if issubclass(cls, EngineCoreProc):
        core.reject_new_requests = True
    if issubclass(cls, DPEngineCoreProc):
        core.pending_pause = False
        core.engines_running = False
        core.ignore_start_dp_wave = True
        core.dp_group = MagicMock()
        core.enable_fault_tolerance = False
    return core


@pytest.mark.parametrize("cls", [EngineCore, EngineCoreProc, DPEngineCoreProc])
def test_resume_scheduler_blocks_when_weight_update_incomplete(cls):
    """Refuse to resume scheduling if any worker reports an incomplete weight
    update, leaving the scheduler paused and rejection state intact."""
    core = _make_engine_core(
        cls,
        weight_transfer_config=object(),
        incomplete_flags=[False, True],
    )

    with (
        patch.object(
            ParallelConfig,
            "has_unfinished_dp",
            side_effect=lambda _group, val: bool(val),
        ),
        pytest.raises(RuntimeError, match="weight update is incomplete"),
    ):
        core.resume_scheduler()

    core.model_executor.collective_rpc.assert_called_once_with(
        "has_incomplete_weight_update", None, (), None
    )
    core.scheduler.set_pause_state.assert_not_called()
    assert core._kv_cache_reclaimable is True
    if issubclass(cls, EngineCoreProc):
        assert core.reject_new_requests is True
    if issubclass(cls, DPEngineCoreProc):
        assert core.ignore_start_dp_wave is True
        core.scheduler.has_unfinished_requests.assert_not_called()


def test_dp_resume_scheduler_all_reduces_incomplete_flag_across_ranks():
    """If only one DP rank has an incomplete weight update, all DP ranks must
    raise together before any rank unpauses or enters the post-resume
    has_unfinished_dp barrier."""
    rank0 = _make_engine_core(
        DPEngineCoreProc,
        weight_transfer_config=object(),
        incomplete_flags=[False],
    )
    rank1 = _make_engine_core(
        DPEngineCoreProc,
        weight_transfer_config=object(),
        incomplete_flags=[True],
    )

    barrier = threading.Barrier(2, timeout=5.0)
    lock = threading.Lock()
    values: list[bool] = []
    reduced = False
    collective_calls = 0

    def _lockstep_has_unfinished_dp(_group: Any, has_unfinished: bool) -> bool:
        nonlocal reduced, collective_calls
        with lock:
            values.append(bool(has_unfinished))
        idx = barrier.wait()
        if idx == 0:
            reduced = any(values)
            values.clear()
            collective_calls += 1
        barrier.wait()
        return reduced

    errors: list[Exception | None] = [None, None]

    def _run(rank_idx: int, core: Any) -> None:
        try:
            core.resume_scheduler()
        except Exception as exc:
            errors[rank_idx] = exc

    with patch.object(
        ParallelConfig, "has_unfinished_dp", side_effect=_lockstep_has_unfinished_dp
    ):
        # 1. Rank 0 is clean, Rank 1 is incomplete -> both raise in lockstep.
        t0 = threading.Thread(target=_run, args=(0, rank0))
        t1 = threading.Thread(target=_run, args=(1, rank1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)

        assert isinstance(errors[0], RuntimeError)
        assert isinstance(errors[1], RuntimeError)
        assert "weight update is incomplete" in str(errors[0])
        assert "weight update is incomplete" in str(errors[1])
        assert collective_calls == 1
        for r in (rank0, rank1):
            r.scheduler.set_pause_state.assert_not_called()
            r.scheduler.has_unfinished_requests.assert_not_called()
            assert r.ignore_start_dp_wave is True
            assert r.reject_new_requests is True

        # 2. Repair Rank 1 -> both unpause and complete the post-resume barrier.
        errors = [None, None]
        rank1.model_executor.collective_rpc.return_value = [False]
        t0 = threading.Thread(target=_run, args=(0, rank0))
        t1 = threading.Thread(target=_run, args=(1, rank1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)

        assert errors == [None, None]
        # 1 all-reduce for incomplete check + 1 all-reduce for post-resume wave
        assert collective_calls == 3
        for r in (rank0, rank1):
            r.scheduler.set_pause_state.assert_called_once_with(PauseState.UNPAUSED)
            r.scheduler.has_unfinished_requests.assert_called_once()
            assert r.ignore_start_dp_wave is False
            assert r.reject_new_requests is False


@pytest.mark.parametrize("cls", [EngineCore, EngineCoreProc])
def test_resume_scheduler_succeeds_when_weight_update_complete(cls):
    """Allow resuming scheduling once all workers report no incomplete weight
    updates."""
    core = _make_engine_core(
        cls,
        weight_transfer_config=object(),
        incomplete_flags=[False, False],
    )

    core.resume_scheduler()

    core.model_executor.collective_rpc.assert_called_once_with(
        "has_incomplete_weight_update", None, (), None
    )
    core.scheduler.set_pause_state.assert_called_once_with(PauseState.UNPAUSED)
    assert core._kv_cache_reclaimable is False
    if issubclass(cls, EngineCoreProc):
        assert core.reject_new_requests is False


@pytest.mark.parametrize("cls", [EngineCore, EngineCoreProc])
def test_resume_scheduler_skips_rpc_without_weight_transfer_config(cls):
    """Avoid an extra collective_rpc when weight transfer is not configured."""
    core = _make_engine_core(cls, weight_transfer_config=None)

    core.resume_scheduler()

    core.model_executor.collective_rpc.assert_not_called()
    core.scheduler.set_pause_state.assert_called_once_with(PauseState.UNPAUSED)
    assert core._kv_cache_reclaimable is False
    if issubclass(cls, EngineCoreProc):
        assert core.reject_new_requests is False
