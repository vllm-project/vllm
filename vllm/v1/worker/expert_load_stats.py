# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import math
from collections.abc import Callable, Generator, Hashable, Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from time import monotonic
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.expert_load import (
    ExpertLoadStatsConfig,
    ExpertLoadStatsMode,
    resolve_expert_load_stats_mode,
)
from vllm.config.utils import hash_config_cached
from vllm.distributed import get_ep_group, get_pp_group, get_tp_group
from vllm.distributed.expert_load import (
    ExpertLoadLayer,
    ExpertLoadState,
    finish_expert_load_iteration,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import init_logger
from vllm.triton_utils import triton

logger = init_logger(__name__)

_EXPORT_WORK_LIMIT = 2
_EXPORT_WORK_LOCK = Lock()
_EXPORT_WORK_IN_FLIGHT = 0
_SUMMARY_WORK_LIMIT = 2
_SUMMARY_WORK_LOCK = Lock()
_SUMMARY_WORK_IN_FLIGHT = 0


@dataclass(frozen=True, slots=True)
class ExpertLoadStatsSettings:
    mode: ExpertLoadStatsMode
    reporting_config: ExpertLoadStatsConfig | None

    @classmethod
    def resolve(
        cls, parallel_config: Any, stats_config: ExpertLoadStatsConfig | None
    ) -> ExpertLoadStatsSettings:
        mode = resolve_expert_load_stats_mode(
            stats_config,
            (
                parallel_config.eplb_config.log_balancedness
                if stats_config is None and parallel_config.enable_eplb
                else False
            ),
            eplb_enabled=parallel_config.enable_eplb,
        )
        reporting_config = stats_config
        if mode == "legacy":
            reporting_config = ExpertLoadStatsConfig(
                enabled=True,
                log_interval=parallel_config.eplb_config.log_balancedness_interval,
            )
        return cls(mode, reporting_config)


class _DaemonExportExecutor:
    def __init__(self) -> None:
        self.tasks: Queue[tuple[Future[None], Callable[..., None], tuple[Any, ...]]] = (
            Queue(maxsize=_EXPORT_WORK_LIMIT)
        )
        self.thread: Thread | None = None
        self.thread_lock = Lock()

    def submit(self, fn: Callable[..., None], *args: Any) -> Future[None]:
        future: Future[None] = Future()
        with self.thread_lock:
            if self.thread is None:
                thread = Thread(target=self._run, name="expert-load", daemon=True)
                thread.start()
                self.thread = thread
            self.tasks.put_nowait((future, fn, args))
        return future

    def _run(self) -> None:
        while True:
            self._run_task(self.tasks.get())

    @staticmethod
    def _run_task(
        task: tuple[Future[None], Callable[..., None], tuple[Any, ...]],
    ) -> None:
        future, fn, args = task
        if not future.set_running_or_notify_cancel():
            _release_export_work()
            return
        try:
            fn(*args)
        except BaseException as exc:
            _release_export_work()
            future.set_exception(exc)
        else:
            _release_export_work()
            future.set_result(None)


_EXPORT_EXECUTOR = _DaemonExportExecutor()


def _reserve_export_work() -> bool:
    global _EXPORT_WORK_IN_FLIGHT
    with _EXPORT_WORK_LOCK:
        if _EXPORT_WORK_IN_FLIGHT >= _EXPORT_WORK_LIMIT:
            return False
        _EXPORT_WORK_IN_FLIGHT += 1

    return True


def _submit_reserved_export(fn: Callable[..., None], *args: Any) -> Future[None]:
    global _EXPORT_WORK_IN_FLIGHT
    try:
        future = _EXPORT_EXECUTOR.submit(fn, *args)
    except BaseException:
        with _EXPORT_WORK_LOCK:
            _EXPORT_WORK_IN_FLIGHT -= 1
        raise

    return future


def _release_export_work() -> None:
    global _EXPORT_WORK_IN_FLIGHT
    with _EXPORT_WORK_LOCK:
        _EXPORT_WORK_IN_FLIGHT -= 1


_MAX_PENDING_DROP_GENERATIONS_PER_LAYER = 2
_MapSnapshot = dict[int, tuple[int, ...]]
_MapSnapshots = _MapSnapshot | list[_MapSnapshot]
_MapState = tuple[list[int] | None, int, _MapSnapshots]


@dataclass
class _ExpertLoadModelMetadata:
    physical_slot_owners: tuple[int, ...] | None
    map_generations: list[int] | None
    map_snapshots: list[_MapSnapshot] | None
    snapshot_capacity: int


class ExpertLoadStatsMetadata:
    """Stats-owned placement metadata published by EPLB after map commits."""

    def __init__(self, snapshot_capacity: int):
        self.snapshot_capacity = snapshot_capacity
        self.models: dict[Hashable, _ExpertLoadModelMetadata] = {}

    def register_model(
        self,
        model_key: Hashable,
        initial_maps: Sequence[Sequence[int]] | torch.Tensor | None,
        ep_size: int,
        local_slots: int,
        num_layers: int,
        num_physical_experts: int,
        *,
        default_map: Sequence[int] | None = None,
    ) -> None:
        owners = None
        if local_slots * ep_size == num_physical_experts:
            owners = tuple(rank for rank in range(ep_size) for _ in range(local_slots))
        generations = [0] * num_layers if self.snapshot_capacity > 1 else None
        if generations is not None:
            if initial_maps is None:
                assert default_map is not None
                initial_maps = [default_map] * num_layers
            if isinstance(initial_maps, torch.Tensor):
                initial_maps = initial_maps.detach().cpu().tolist()
            assert len(initial_maps) == num_layers
            snapshots = [{0: tuple(mapping)} for mapping in initial_maps]
        else:
            snapshots = None
        self.models[model_key] = _ExpertLoadModelMetadata(
            owners, generations, snapshots, self.snapshot_capacity
        )

    def commit_layer(
        self, model_key: Hashable, layer: int, physical_to_logical: Sequence[int]
    ) -> None:
        model = self.models.get(model_key)
        if (
            model is None
            or model.map_generations is None
            or model.map_snapshots is None
        ):
            return
        generation = model.map_generations[layer] + 1
        model.map_generations[layer] = generation
        snapshots = model.map_snapshots[layer]
        snapshots[generation] = tuple(physical_to_logical)
        while len(snapshots) > model.snapshot_capacity:
            del snapshots[min(snapshots)]

    def commit_model(
        self, model_key: Hashable, physical_to_logical: Sequence[Sequence[int]]
    ) -> None:
        for layer, mapping in enumerate(physical_to_logical):
            self.commit_layer(model_key, layer, mapping)

    def publish_placement(
        self, model_key: Hashable, layer: int | None, mapping: torch.Tensor
    ) -> None:
        model = self.models.get(model_key)
        if model is None or model.map_generations is None:
            return
        rows = mapping.detach().cpu().tolist()
        if layer is None:
            self.commit_model(model_key, rows)
        else:
            self.commit_layer(model_key, layer, rows)

    def reset_model(
        self,
        model_key: Hashable,
        physical_to_logical: torch.Tensor,
        ep_size: int,
        local_slots: int,
    ) -> None:
        initial_maps = (
            physical_to_logical.detach().cpu().tolist()
            if self.snapshot_capacity > 1
            else None
        )
        self.register_model(
            model_key,
            initial_maps,
            ep_size,
            local_slots,
            physical_to_logical.shape[0],
            physical_to_logical.shape[1],
        )

    def get_model(self, model_key: Hashable) -> _ExpertLoadModelMetadata | None:
        return self.models.get(model_key)


def _trace_window_steps(
    step: int, window_size: int, first_trace_step: int = 1
) -> list[int]:
    return list(range(max(first_trace_step, step - window_size + 1), step + 1))


def _trace_flush_steps(
    step_end: int, config: ExpertLoadStatsConfig, first_trace_step: int = 1
) -> tuple[int, ...]:
    completed_report = step_end - step_end % config.log_interval
    next_report = completed_report + config.log_interval
    first_sample = max(
        first_trace_step,
        completed_report + 1,
        next_report - config.window_size + 1,
    )
    return tuple(range(first_sample, step_end + 1))


def _trace_rows_for_steps(
    step_to_row: dict[int, int], trace_steps: Sequence[int]
) -> list[int | None]:
    return [step_to_row.get(step) for step in trace_steps]


def _filter_unowned_shared_counts(
    snapshot: torch.Tensor,
    shared_counts: Sequence[torch.Tensor | None],
    observers: Sequence[bool],
) -> None:
    assert len(shared_counts) == len(observers)
    for index, (shared, observes) in enumerate(zip(shared_counts, observers)):
        if shared is not None and not observes:
            snapshot[:, index].zero_()


def _trace_history_row(
    history_size: int,
    shared_history_step: int | None,
    owner_history_row: int | None,
) -> int:
    row = owner_history_row if owner_history_row is not None else shared_history_step
    if row is None:
        raise RuntimeError("Missing expert-load trace history row")
    return row % history_size


def _copy_trace_rows(
    destination: torch.Tensor,
    history: torch.Tensor,
    rows: Sequence[int | None],
) -> None:
    if not rows:
        return
    if (
        destination.ndim != 3
        or history.ndim != 3
        or destination.shape[1] != history.shape[1]
        or destination.shape[2] < history.shape[2]
    ):
        raise ValueError("Trace destination cannot hold the history rows")
    start_row = rows[0]
    if start_row is not None and all(
        row == (start_row + index) % history.shape[0] for index, row in enumerate(rows)
    ):
        first_rows = min(len(rows), history.shape[0] - start_row)
        destination[1 : 1 + first_rows, :, : history.shape[2]].copy_(
            history[start_row : start_row + first_rows], non_blocking=True
        )
        remaining_rows = len(rows) - first_rows
        if remaining_rows:
            destination[1 + first_rows : 1 + len(rows), :, : history.shape[2]].copy_(
                history[:remaining_rows], non_blocking=True
            )
        return
    for index, row in enumerate(rows):
        if row is not None:
            destination[index + 1, :, : history.shape[2]].copy_(
                history[row], non_blocking=True
            )


def _trace_drop_details(
    layers: list[int],
    steps: Sequence[int],
    generations: Sequence[Sequence[int]],
    reason: str,
    maps: dict[tuple[int, int], tuple[int, ...]] | None = None,
) -> list[dict[str, Any]]:
    dropped: dict[tuple[int, int], list[int]] = {}
    for step, layer_generations in zip(steps, generations):
        for layer_index, generation in enumerate(layer_generations):
            if maps is not None and (layer_index, generation) in maps:
                continue
            dropped.setdefault((layer_index, generation), []).append(step)
    return [
        {
            "layer": layers[layer_index],
            "map_generation": generation,
            "sample_window": {
                "step_begin": min(dropped_steps),
                "step_end": max(dropped_steps),
            },
            "dropped_iterations": len(dropped_steps),
            "reason": reason,
        }
        for (layer_index, generation), dropped_steps in dropped.items()
    ]


def _coalesce_trace_drop_details(
    pending: list[dict[str, Any]], incoming: Sequence[dict[str, Any]]
) -> None:
    """Bound pending writer-drop details while preserving counts and ranges."""
    for detail in incoming:
        layer = detail["layer"]
        reason = detail["reason"]
        incoming_range = detail.get("map_generation_range")
        if incoming_range is None:
            generation = detail["map_generation"]
            generation_start = generation_end = generation
        else:
            generation_start = incoming_range["start"]
            generation_end = incoming_range["end"]
        exact = None
        overflow = None
        exact_count = 0
        for record in pending:
            if record["layer"] != layer or record["reason"] != reason:
                continue
            if record.get("map_generation_range") is not None:
                overflow = record
                continue
            exact_count += 1
            if incoming_range is None and record["map_generation"] == generation:
                exact = record
        existing = exact or overflow
        if existing is None:
            if (
                incoming_range is None
                and exact_count < _MAX_PENDING_DROP_GENERATIONS_PER_LAYER
            ):
                record = dict(detail)
                record["sample_window"] = dict(detail["sample_window"])
                pending.append(record)
                continue
            existing = dict(detail)
            existing["sample_window"] = dict(detail["sample_window"])
            existing["map_generation"] = None
            existing["map_generation_range"] = {
                "start": generation_start,
                "end": generation_end,
            }
            pending.append(existing)
            continue

        window = existing["sample_window"]
        new_window = detail["sample_window"]
        window["step_begin"] = min(window["step_begin"], new_window["step_begin"])
        window["step_end"] = max(window["step_end"], new_window["step_end"])
        existing["dropped_iterations"] += detail["dropped_iterations"]
        generation_range = existing.get("map_generation_range")
        if generation_range is not None:
            generation_range["start"] = min(generation_range["start"], generation_start)
            generation_range["end"] = max(generation_range["end"], generation_end)


@dataclass(frozen=True)
class _ExpertLoadReportPlan:
    report_summary: bool
    trace_steps: tuple[int, ...]
    drop_trace: bool


def _make_report_plan(
    step: int,
    config: ExpertLoadStatsConfig,
    trace_slot_available: bool,
    first_trace_step: int = 1,
) -> _ExpertLoadReportPlan | None:
    if step % config.log_interval:
        return None
    trace_steps = tuple(
        _trace_window_steps(step, config.window_size, first_trace_step)
        if config.trace_output_dir
        else ()
    )
    return _ExpertLoadReportPlan(
        report_summary=True,
        trace_steps=trace_steps,
        drop_trace=bool(trace_steps) and not trace_slot_available,
    )


def _advance_trace_window(pending_steps: set[int], plan: _ExpertLoadReportPlan) -> int:
    if not plan.trace_steps:
        return 0
    expired = {step for step in pending_steps if step < plan.trace_steps[0]}
    pending_steps.difference_update(expired)
    if plan.drop_trace:
        pending_steps.update(plan.trace_steps)
    else:
        pending_steps.difference_update(plan.trace_steps)
    return len(expired)


def _step_is_eligible(step: int, config: ExpertLoadStatsConfig) -> bool:
    if config.trace_output_dir:
        next_report = (step + config.log_interval - 1) // config.log_interval
        next_report *= config.log_interval
        if step >= next_report - config.window_size + 1:
            return True
    return step % config.log_interval == 0


def _requires_sample(
    step: int, config: ExpertLoadStatsConfig, recording_enabled: bool
) -> bool:
    return recording_enabled or _step_is_eligible(step, config)


def _destination_rank_counts(
    physical_counts: np.ndarray,
    slot_owners: list[np.ndarray],
    num_ranks: int,
) -> np.ndarray:
    rank_counts = np.zeros((len(slot_owners), num_ranks), dtype=np.int64)
    for layer, owners in enumerate(slot_owners):
        np.add.at(rank_counts[layer], owners, physical_counts[layer, : len(owners)])
    return rank_counts


def _validate_eplb_trace_layout(
    load_buffer: torch.Tensor,
    active_width: int,
    trace_history: torch.Tensor,
) -> None:
    if not 0 < active_width <= load_buffer.shape[1]:
        raise ValueError("Active EPLB load width exceeds its pass buffer")
    if trace_history.shape[1:] != (load_buffer.shape[0], active_width):
        raise ValueError(
            "Expert-load trace history does not match the active load width"
        )


def _resolved_static_physical_to_global(manager: Any) -> torch.Tensor:
    routing_tables = manager.routing_tables
    if routing_tables is not None:
        return routing_tables[1]
    return torch.arange(
        manager.global_num_experts,
        dtype=torch.int64,
        device=manager.expert_map.device,
    )


def _static_slot_ownership(
    local_expert_map: torch.Tensor,
    physical_to_global: torch.Tensor,
    ep_rank: int,
    device: torch.device,
) -> torch.Tensor:
    is_local = (local_expert_map.to(device)[physical_to_global.to(device)] >= 0).to(
        torch.int32
    )
    return torch.stack((is_local, is_local * (ep_rank + 1)))


def _resolve_static_slot_owners(
    manager: Any,
    expert_count: int,
    ep_group: GroupCoordinator,
    device: torch.device,
) -> np.ndarray | torch.Tensor:
    if manager is None or getattr(manager, "ep_size", None) != ep_group.world_size:
        raise ValueError("Cannot resolve static physical-slot owners")
    if ep_group.world_size == 1:
        return np.zeros(expert_count, dtype=np.int64)
    local_map = getattr(manager, "expert_map", None)
    if local_map is None:
        raise ValueError("Cannot resolve static physical-slot owners")
    physical_to_global = _resolved_static_physical_to_global(manager)
    if physical_to_global.numel() != expert_count:
        raise ValueError("Resolved physical map cannot be matched to its owner map")
    ownership = _static_slot_ownership(
        local_map,
        physical_to_global,
        ep_group.rank_in_group,
        device,
    )
    torch.distributed.all_reduce(ownership, group=ep_group.device_group)
    owner_counts, owner_values = ownership.cpu().tolist()
    if any(count != 1 for count in owner_counts) or any(
        owner < 1 or owner > ep_group.world_size for owner in owner_values
    ):
        raise ValueError("Physical slots do not have exactly one resolved owner")
    return ownership[1] - 1


def _expert_load_layer_state(module: Any) -> Any:
    stats_state = getattr(module, "get_expert_load_stats_state", None)
    if callable(stats_state):
        return stats_state()
    router_state = getattr(getattr(module, "router", None), "eplb_state", None)
    if router_state is not None:
        return router_state
    return getattr(module, "eplb_state", None)


def _expert_load_registration_modules(model: torch.nn.Module) -> list[Any]:
    modules = []
    shared_rows: set[tuple[int, int]] = set()
    for module in model.modules():
        layer_state = _expert_load_layer_state(module)
        shared_view = getattr(layer_state, "expert_load_view", None)
        load_state = getattr(layer_state, "expert_load_state", None)
        layer_index = getattr(layer_state, "moe_layer_idx", None)
        if (
            shared_view is not None
            and load_state is not None
            and isinstance(layer_index, int)
        ):
            row = (id(load_state), layer_index)
            if row in shared_rows:
                continue
            shared_rows.add(row)
        modules.append(module)
    return modules


def _is_aiter_mega_moe_experts(module: Any) -> bool:
    return callable(getattr(module, "get_expert_load_stats_state", None))


def _expert_load_trace_buffer(module: Any) -> torch.Tensor | None:
    layer_state = _expert_load_layer_state(module)
    if layer_state is None:
        return None
    load_state = getattr(layer_state, "expert_load_state", None)
    return getattr(load_state, "history_buffer", None)


def _reduce_to_ep_leader(
    payload: torch.Tensor, ep_group: GroupCoordinator | None
) -> bool:
    if ep_group is None or ep_group.world_size == 1:
        return True
    torch.distributed.reduce(
        payload,
        group_dst=0,
        group=ep_group.device_group,
    )
    return ep_group.rank_in_group == 0


def _balancedness_range(rank_counts: np.ndarray) -> tuple[float, float, float]:
    rank_max = rank_counts.max(axis=1)
    means = rank_counts.mean(axis=1)
    ratios = np.divide(means, rank_max, out=np.zeros_like(means), where=rank_max > 0)
    return float(ratios.min()), float(ratios.mean()), float(ratios.max())


@dataclass(frozen=True)
class _SummaryLogModel:
    role: str
    name: str
    start: int
    end: int


@dataclass
class _SummaryLogSlot:
    device: torch.Tensor
    host: torch.Tensor
    copied: torch.Event
    copy_stream: torch.Stream
    future: Future | None = None


class _SummaryJobOwner:
    """Track accepted summary jobs across reporter replacement for one runner."""

    def __init__(self) -> None:
        self.futures: set[Future[None]] = set()
        self.lock = Lock()

    def add(self, future: Future[None]) -> None:
        with self.lock:
            self.futures.add(future)

    def discard(self, future: Future[None]) -> None:
        with self.lock:
            self.futures.discard(future)

    def wait_for_pending(self, deadline: float | None) -> bool:
        with self.lock:
            futures = tuple(self.futures)
        for future in futures:
            timeout = None if deadline is None else max(0.0, deadline - monotonic())
            try:
                future.result(timeout=timeout)
            except FutureTimeoutError:
                logger.warning(
                    "Timed out waiting for expert-load summaries during shutdown; "
                    "remaining summaries may be lost when the process exits."
                )
                return False
        return True


class _DaemonSummaryExecutor:
    def __init__(self) -> None:
        self.tasks: Queue[
            tuple[
                Future[None],
                Callable[..., None],
                tuple[Any, ...],
                _SummaryJobOwner | None,
            ]
        ] = Queue(maxsize=_SUMMARY_WORK_LIMIT)
        self.thread: Thread | None = None
        self.thread_lock = Lock()

    def submit(
        self,
        fn: Callable[..., None],
        *args: Any,
        owner: _SummaryJobOwner | None = None,
    ) -> Future[None]:
        future: Future[None] = Future()
        if owner is not None:
            owner.add(future)
        try:
            with self.thread_lock:
                if self.thread is None:
                    thread = Thread(
                        target=self._run, name="expert-load-summary", daemon=True
                    )
                    thread.start()
                    self.thread = thread
                self.tasks.put_nowait((future, fn, args, owner))
        except BaseException:
            if owner is not None:
                owner.discard(future)
            raise
        return future

    def _run(self) -> None:
        while True:
            self._run_task(self.tasks.get())

    def _run_task(
        self,
        task: tuple[
            Future[None],
            Callable[..., None],
            tuple[Any, ...],
            _SummaryJobOwner | None,
        ],
    ) -> None:
        future, fn, args, owner = task
        if not future.set_running_or_notify_cancel():
            _release_summary_work()
            if owner is not None:
                owner.discard(future)
            return
        try:
            fn(*args)
        except BaseException:
            logger.exception("Expert-load balancedness summary failed")
        finally:
            _release_summary_work()
        future.set_result(None)
        if owner is not None:
            owner.discard(future)


_SUMMARY_EXECUTOR = _DaemonSummaryExecutor()


def _reserve_summary_work() -> bool:
    global _SUMMARY_WORK_IN_FLIGHT
    with _SUMMARY_WORK_LOCK:
        if _SUMMARY_WORK_IN_FLIGHT >= _SUMMARY_WORK_LIMIT:
            return False
        _SUMMARY_WORK_IN_FLIGHT += 1
    return True


def _submit_reserved_summary(
    fn: Callable[..., None],
    *args: Any,
    owner: _SummaryJobOwner | None = None,
) -> Future[None]:
    global _SUMMARY_WORK_IN_FLIGHT
    try:
        return _SUMMARY_EXECUTOR.submit(fn, *args, owner=owner)
    except BaseException:
        with _SUMMARY_WORK_LOCK:
            _SUMMARY_WORK_IN_FLIGHT -= 1
        raise


def _release_summary_work() -> None:
    global _SUMMARY_WORK_IN_FLIGHT
    with _SUMMARY_WORK_LOCK:
        _SUMMARY_WORK_IN_FLIGHT -= 1


def _log_summary_slot(
    slot: _SummaryLogSlot,
    step: int,
    models: list[_SummaryLogModel],
) -> None:
    slot.copied.synchronize()
    rank_counts = slot.host.numpy()
    for model in models:
        _log_balancedness(
            step,
            rank_counts[model.start : model.end],
            model.role,
            model.name,
        )


def _log_balancedness(
    step: int, destination_rank_counts: np.ndarray, model_role: str, model_name: str
) -> None:
    balancedness = _balancedness_range(destination_rank_counts)
    logger.info(
        "Expert balancedness [%s:%s] step=%d min/mean/max=%.4f/%.4f/%.4f",
        model_role,
        model_name,
        step,
        *balancedness,
    )


class ExpertLoadReporter:
    """CPU-side expert-load reporting and JSONL export."""

    def __init__(
        self,
        config: ExpertLoadStatsConfig | None = None,
        layers: list[int] | None = None,
        num_experts: int = 0,
        ranks: dict[str, int] | None = None,
        expert_counts: list[int] | None = None,
        model_role: str = "target",
        slot_owners: list[np.ndarray] | None = None,
        backend: str | None = None,
        ep_group_size: int | None = None,
        model_name: str = "unknown",
        summary_job_owner: _SummaryJobOwner | None = None,
    ):
        self.config = config
        self.layers = layers or []
        self.expert_counts = expert_counts or [num_experts] * len(self.layers)
        self.slot_owners = slot_owners or []
        self.backend = backend
        self.model_role = model_role
        self.model_name = model_name
        self.summary_job_owner = summary_job_owner or _SummaryJobOwner()
        self.labels = {
            "model_role": model_role,
            "expert_identity": "physical",
            **(ranks or {}),
        }
        if backend is not None:
            self.labels["backend"] = backend
        if ep_group_size is not None:
            self.labels["ep_group_size"] = ep_group_size
        self.counts = np.zeros((len(self.layers), num_experts), dtype=np.int64)
        self.dropped = 0
        self.export_errors = 0
        self.path: Path | None = None
        self.last_written_map_generation: dict[int, int] = {}
        self._summary_rank_counts: torch.Tensor | None = None
        self._summary_owner_layout: list[np.ndarray] | None = None
        self._singleton_owner_layouts: dict[tuple[int, int], list[np.ndarray]] = {}
        self._summary_owner_tensors: list[torch.Tensor] = []
        self._summary_slots: list[_SummaryLogSlot] = []
        self._summary_slot_key: tuple[Any, ...] | None = None
        if config is not None and config.trace_output_dir:
            assert ranks is not None
            rank_suffix = "-".join(f"{key}{value}" for key, value in ranks.items())
            self.path = Path(config.trace_output_dir) / (
                f"expert-load-{rank_suffix}-{uuid4().hex}.jsonl"
            )

    def _aggregate_rank_counts(
        self,
        physical_counts: torch.Tensor,
        slot_owners: list[np.ndarray],
        num_ranks: int,
    ) -> torch.Tensor:
        if not slot_owners and num_ranks == 1:
            shape = (physical_counts.shape[0], physical_counts.shape[1])
            if shape not in self._singleton_owner_layouts:
                self._singleton_owner_layouts[shape] = [
                    np.zeros(shape[1], dtype=np.int64) for _ in range(shape[0])
                ]
            slot_owners = self._singleton_owner_layouts[shape]
        elif not slot_owners:
            raise ValueError("Cannot aggregate expert load without slot ownership")
        owner_layout_changed = slot_owners is not self._summary_owner_layout
        if owner_layout_changed:
            self._summary_owner_layout = slot_owners
        shape = (len(slot_owners), num_ranks)
        if (
            self._summary_rank_counts is None
            or tuple(self._summary_rank_counts.shape) != shape
            or self._summary_rank_counts.device != physical_counts.device
            or self._summary_rank_counts.dtype != physical_counts.dtype
            or owner_layout_changed
        ):
            self._summary_rank_counts = torch.zeros(
                shape, dtype=physical_counts.dtype, device=physical_counts.device
            )
            self._summary_owner_tensors = [
                torch.tensor(row, dtype=torch.long, device=physical_counts.device)
                for row in slot_owners
            ]
        rank_counts = self._summary_rank_counts
        rank_counts.zero_()
        for row, owners in enumerate(self._summary_owner_tensors):
            rank_counts[row].index_add_(
                0, owners, physical_counts[row, : owners.numel()]
            )
        return rank_counts

    def _stage_rank_summary(
        self,
        rank_counts: torch.Tensor,
        step: int,
        ep_group: GroupCoordinator | None,
        models: list[_SummaryLogModel],
        *,
        already_reduced: bool,
    ) -> None:
        if not already_reduced and not _reduce_to_ep_leader(rank_counts, ep_group):
            return
        shape = tuple(rank_counts.shape)
        slot_key = (shape, rank_counts.dtype, rank_counts.device)
        if slot_key != self._summary_slot_key:
            from vllm.v1.worker.gpu.async_utils import new_d2h_stream

            copy_stream = new_d2h_stream(rank_counts.device)
            self._summary_slots = [
                _SummaryLogSlot(
                    torch.empty(
                        shape, dtype=rank_counts.dtype, device=rank_counts.device
                    ),
                    torch.empty(
                        shape, dtype=rank_counts.dtype, device="cpu", pin_memory=True
                    ),
                    torch.Event(device=rank_counts.device),
                    copy_stream,
                )
                for _ in range(2)
            ]
            self._summary_slot_key = slot_key
        slot = next(
            (
                candidate
                for candidate in self._summary_slots
                if candidate.future is None or candidate.future.done()
            ),
            None,
        )
        if slot is None:
            logger.warning_once(
                "Dropping expert balancedness summary because summary logging is "
                "behind the report cadence."
            )
            return
        if slot.future is not None:
            slot.future.result()
        if not _reserve_summary_work():
            logger.warning_once(
                "Dropping expert balancedness summary because summary logging is "
                "behind the report cadence."
            )
            return
        try:
            from vllm.v1.worker.gpu.async_utils import stream

            producer_stream = torch.accelerator.current_stream(rank_counts.device)
            slot.device.copy_(rank_counts)
            slot.copy_stream.wait_stream(producer_stream)
            with stream(slot.copy_stream, producer_stream):
                slot.host.copy_(slot.device, non_blocking=True)
                slot.copied.record()
        except BaseException:
            _release_summary_work()
            raise
        slot.future = _submit_reserved_summary(
            _log_summary_slot,
            slot,
            step,
            models,
            owner=self.summary_job_owner,
        )

    def log_balancedness(
        self,
        step: int,
        destination_rank_counts: np.ndarray,
        *,
        model_role: str | None = None,
        model_name: str | None = None,
    ) -> None:
        _log_balancedness(
            step,
            destination_rank_counts,
            model_role or self.model_role,
            model_name or self.model_name,
        )

    def wait_for_summaries(self, deadline: float | None) -> bool:
        return self.summary_job_owner.wait_for_pending(deadline)

    def consume(
        self,
        summary: np.ndarray,
        traces: np.ndarray,
        iterations: list[int],
        step_end: int,
        dropped: int,
        report_summary: bool,
        trace_generations: list[list[int]],
        summary_generations: list[int],
        maps: dict[tuple[int, int], tuple[int, ...]],
        dropped_summary_intervals: int = 0,
        dropped_trace_details: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        self.dropped += dropped
        records: list[dict[str, Any]] = []
        records.extend(
            {
                "event": "vllm.expert_load.trace_dropped",
                **self.labels,
                **detail,
            }
            for detail in dropped_trace_details or ()
        )
        records.extend(
            {
                "event": "vllm.expert_load.trace_dropped",
                **self.labels,
                **detail,
            }
            for detail in _trace_drop_details(
                self.layers,
                iterations,
                trace_generations,
                "map_snapshot_unavailable",
                maps,
            )
        )
        recorded_maps: set[tuple[int, int]] = set()
        sample_window = (
            {"step_begin": iterations[0], "step_end": iterations[-1]}
            if iterations
            else None
        )
        for trace_idx, (iteration, trace) in enumerate(zip(iterations, traces)):
            generations = trace_generations[trace_idx]
            for index, (layer, counts) in enumerate(zip(self.layers, trace)):
                generation = generations[index]
                self._append_map_record(
                    records, index, layer, generation, maps, recorded_maps
                )
                if (index, generation) not in maps:
                    continue
                counts = counts[: self.expert_counts[index]]
                for physical_slot, count in enumerate(counts):
                    owner = (
                        int(self.slot_owners[index][physical_slot])
                        if index < len(self.slot_owners)
                        and physical_slot < len(self.slot_owners[index])
                        else None
                    )
                    records.append(
                        {
                            "event": "vllm.expert_load.iteration",
                            **self.labels,
                            "iteration": iteration,
                            "forward_index": 0,
                            "layer": layer,
                            "destination_ep_rank": owner,
                            "physical_slot": physical_slot,
                            "count": int(count),
                            "placement_owner": (
                                {"kind": "ep_rank", "rank": owner}
                                if owner is not None
                                else None
                            ),
                            "map_generation": generation,
                            "sample_window": sample_window,
                            "zero_load": not bool(count),
                        }
                    )
        if report_summary:
            self.counts[:] = summary
            for index, (layer, counts) in enumerate(zip(self.layers, self.counts)):
                generation = summary_generations[index]
                self._append_map_record(
                    records, index, layer, generation, maps, recorded_maps
                )
                counts = counts[: self.expert_counts[index]]
                has_map = (index, generation) in maps
                if self.path is not None and not has_map:
                    records.append(
                        {
                            "event": "vllm.expert_load.trace_dropped",
                            **self.labels,
                            "layer": layer,
                            "map_generation": generation,
                            "sample_window": {
                                "step_begin": step_end,
                                "step_end": step_end,
                            },
                            "dropped_iterations": 1,
                            "reason": "map_snapshot_unavailable",
                        }
                    )
                total = int(counts.sum())
                mean = total / len(counts)
                record = {
                    "event": "vllm.expert_load",
                    **self.labels,
                    "layer": layer,
                    "map_generation": generation,
                    "step_begin": step_end,
                    "step_end": step_end,
                    "assignments": total,
                    "max": int(counts.max()),
                    "mean": mean,
                    "max_mean_ratio": float(counts.max() / mean) if total else 0.0,
                    "unused_experts": int(np.count_nonzero(counts == 0)),
                    "zero_load": total == 0,
                    "dropped_trace_iterations": self.dropped,
                    "dropped_summary_intervals": dropped_summary_intervals,
                }
                if has_map or self.path is None:
                    record["counts"] = counts.tolist()
                records.append(record)
            self.counts.fill(0)
            self.dropped = 0
        return records

    def _append_map_record(
        self,
        records: list[dict[str, Any]],
        index: int,
        layer: int,
        generation: int,
        maps: dict[tuple[int, int], tuple[int, ...]],
        recorded_maps: set[tuple[int, int]],
    ) -> None:
        key = (index, generation)
        if (
            self.path is None
            or generation <= self.last_written_map_generation.get(index, -1)
            or key in recorded_maps
        ):
            return
        mapping = maps.get(key)
        if mapping is not None:
            records.append(
                {
                    "event": "vllm.expert_load.physical_to_logical_map",
                    **self.labels,
                    "layer": layer,
                    "map_generation": generation,
                    "physical_slot_owners": (
                        [int(owner) for owner in self.slot_owners[index]]
                        if index < len(self.slot_owners)
                        else None
                    ),
                    "physical_to_logical_map": [
                        value if value >= 0 else None for value in mapping
                    ],
                }
            )
            recorded_maps.add(key)

    def write(self, records: list[dict[str, Any]]) -> None:
        if self.path is not None and not self.export_errors:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as output:
                    for record in records:
                        output.write(json.dumps(record, separators=(",", ":")) + "\n")
                self.last_written_map_generation.update(
                    {
                        self.layers.index(record["layer"]): record["map_generation"]
                        for record in records
                        if record["event"] == "vllm.expert_load.physical_to_logical_map"
                    }
                )
            except OSError:
                self.export_errors += 1
                logger.exception(
                    "Expert-load JSONL export disabled after a write error; "
                    "serving and summary logging will continue."
                )


@dataclass
class _ExportSlot:
    device: torch.Tensor
    host: torch.Tensor
    ready: torch.Event
    copied: torch.Event
    future: Future | None = None
    iterations: list[int] = field(default_factory=list)
    step_end: int = 0
    dropped: int = 0
    dropped_summary_intervals: int = 0
    report_summary: bool = True
    generations: list[list[int]] = field(default_factory=list)
    summary_generations: list[int] = field(default_factory=list)
    maps: dict[tuple[int, int], tuple[int, ...]] = field(default_factory=dict)
    dropped_trace_details: list[dict[str, Any]] = field(default_factory=list)


def _write_export_slot(reporter: ExpertLoadReporter, slot: _ExportSlot) -> None:
    # Only the reporter thread waits. The inference thread never does.
    slot.copied.synchronize()
    num_traces = len(slot.iterations)
    summary = slot.host[0].numpy()
    traces = slot.host[1 : 1 + num_traces].numpy()
    records = reporter.consume(
        summary,
        traces,
        slot.iterations,
        slot.step_end,
        slot.dropped,
        slot.report_summary,
        slot.generations,
        slot.summary_generations,
        slot.maps,
        slot.dropped_summary_intervals,
        slot.dropped_trace_details,
    )
    reporter.write(records)


@dataclass
class _PendingSummary:
    step_end: int
    dropped: int
    dropped_summary_intervals: int
    generations: list[int]
    maps: dict[tuple[int, int], tuple[int, ...]]
    dropped_trace_details: list[dict[str, Any]]


@dataclass
class _ExpertLoadStatsReportGroup:
    trackers: list[ExpertLoadStats]
    layer_slices: list[tuple[int, int, int]]
    payload: torch.Tensor | None
    summary_slices: list[tuple[int, int]]
    summary_payload: torch.Tensor | None
    collective_payload: torch.Tensor | None


@dataclass
class _PendingReport:
    step_end: int
    plan: _ExpertLoadReportPlan
    trace_generations: list[list[int]]
    summary_generations: list[int]
    maps: dict[tuple[int, int], tuple[int, ...]]


class ExpertLoadStats:
    """Persistent model counters with rolling history and async export slots.

    Graphs only reference `counts` and `num_valid_tokens`. Trace windows use
    a rolling device buffer; report snapshots are copied asynchronously.
    """

    @staticmethod
    def create_metadata_owner(
        vllm_config: VllmConfig,
        *,
        settings: ExpertLoadStatsSettings | None = None,
    ) -> ExpertLoadStatsMetadata | None:
        parallel = vllm_config.parallel_config
        settings = settings or ExpertLoadStatsSettings.resolve(
            parallel, vllm_config.expert_load_stats_config
        )
        if settings.mode == "disabled":
            return None
        snapshot_capacity = 0
        stats_config = settings.reporting_config
        if (
            stats_config is not None
            and stats_config.enabled
            and stats_config.trace_output_dir
        ):
            snapshot_capacity = min(3, max(1, stats_config.window_size + 1))
        return ExpertLoadStatsMetadata(snapshot_capacity)

    @staticmethod
    def create_state_owner(
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        settings: ExpertLoadStatsSettings | None = None,
    ) -> ExpertLoadState | None:
        parallel = vllm_config.parallel_config
        settings = settings or ExpertLoadStatsSettings.resolve(
            parallel, vllm_config.expert_load_stats_config
        )
        stats_config = settings.reporting_config
        if not parallel.enable_eplb:
            return None
        trace_window_size = (
            stats_config.window_size
            if settings.mode != "disabled"
            and stats_config is not None
            and stats_config.trace_output_dir
            else 0
        )
        policy_window_size = (
            parallel.eplb_config.window_size if parallel.eplb_config.rebalance else 1
        )
        return ExpertLoadState(
            device,
            policy_window_size + trace_window_size,
            policy_window_size=policy_window_size,
            trace_window_size=trace_window_size,
        )

    @staticmethod
    def agree_optional_registration_attempt(
        attempted: bool, device: torch.device, model_role: str
    ) -> bool:
        ep_group = get_ep_group()
        attempts = torch.tensor([int(attempted)], dtype=torch.int32, device=device)
        torch.distributed.all_reduce(attempts, group=ep_group.device_group)
        if attempts.item() not in (0, ep_group.world_size):
            logger.warning_once(
                "Skipping %s expert-load stats because EP ranks disagree whether "
                "registration was attempted",
                model_role,
            )
            return False
        return attempts.item() == ep_group.world_size

    @staticmethod
    def agree_registration_result(
        stats: ExpertLoadStats | None,
        error: Exception | None,
        device: torch.device,
        model_role: str,
        *,
        required: bool = False,
    ) -> ExpertLoadStats | None:
        ep_group = get_ep_group()
        status = torch.tensor(
            [int(stats is not None), int(error is not None)],
            dtype=torch.int32,
            device=device,
        )
        torch.distributed.all_reduce(status, group=ep_group.device_group)
        registered, failures = status.tolist()
        if failures:
            if stats is not None:
                stats.close()
            if required:
                raise error or ValueError(
                    f"An EP rank failed to register {model_role} expert-load stats"
                )
            logger.warning_once(
                "Skipping %s expert-load stats because an EP rank failed "
                "registration: %s",
                model_role,
                error or "registration failed on another EP rank",
            )
            return None
        if registered not in (0, ep_group.world_size):
            if stats is not None:
                stats.close()
            if required:
                raise RuntimeError(
                    f"EP ranks disagree whether {model_role} expert-load stats "
                    "registered successfully"
                )
            logger.warning_once(
                "Skipping %s expert-load stats because EP ranks disagreed on "
                "registration success",
                model_role,
            )
            return None
        return stats

    @staticmethod
    def _optional_registration_signature(model: torch.nn.Module) -> tuple[Any, ...]:
        def shape(value: Any) -> tuple[int, ...] | None:
            value_shape = getattr(value, "shape", None)
            return tuple(value_shape) if value_shape is not None else None

        def dtype(value: Any) -> str | None:
            value_dtype = getattr(value, "dtype", None)
            return str(value_dtype) if value_dtype is not None else None

        modules = _expert_load_registration_modules(model)

        def is_native_megamoe(module: Any) -> bool:
            return any(
                cls.__name__ == "DeepGemmMegaMoEExperts"
                and cls.__module__
                == "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
                for cls in type(module).__mro__
            )

        module_types = tuple(
            (type(module).__module__, type(module).__qualname__)
            for module in modules
            if getattr(module, "moe_config", None) is not None
            or _is_aiter_mega_moe_experts(module)
            or is_native_megamoe(module)
        )
        signature = []
        load_buffer_aliases: dict[int, int] = {}
        trace_buffer_aliases: dict[int, int] = {}

        def alias_group(value: Any, aliases: dict[int, int]) -> int | None:
            if value is None:
                return None
            identity = id(value)
            if identity not in aliases:
                aliases[identity] = len(aliases)
            return aliases[identity]

        for module in modules:
            moe_config = getattr(module, "moe_config", None)
            is_aiter = _is_aiter_mega_moe_experts(module)
            is_native = is_native_megamoe(module)
            if moe_config is None and not is_aiter and not is_native:
                continue
            layer_state = _expert_load_layer_state(module)
            routed_experts = getattr(module, "routed_experts", None)
            manager = getattr(module, "expert_map_manager", None)
            if manager is None:
                manager = getattr(routed_experts, "expert_map_manager", None)
            router = getattr(module, "router", None)
            quant_method = getattr(module, "_quant_method", None)
            routing_tables = getattr(manager, "routing_tables", None)
            expert_map = getattr(manager, "expert_map", None)
            physical_to_global = None
            map_error = None
            if manager is not None and expert_map is not None:
                try:
                    physical_to_global = _resolved_static_physical_to_global(manager)
                except Exception as exc:
                    map_error = type(exc).__qualname__
            shared_view = getattr(layer_state, "expert_load_view", None)
            load_state = getattr(layer_state, "expert_load_state", None)
            load_buffer = getattr(load_state, "current_buffer", None)
            layer_index = getattr(layer_state, "moe_layer_idx", None)
            if shared_view is not None and (
                load_buffer is None
                or not isinstance(layer_index, int)
                or load_buffer.ndim != 2
                or not 0 <= layer_index < load_buffer.shape[0]
                or shared_view.numel() > load_buffer.shape[1]
                or shared_view.data_ptr() != load_buffer[layer_index].data_ptr()
            ):
                raise ValueError("EPLB load view is not backed by its shared buffer")
            if shared_view is not None:
                owner_operation = "shared"
            elif type(module).__name__ == "DeepGemmMegaMoEExperts":
                owner_operation = "mega_moe"
            elif manager is not None and expert_map is not None:
                owner_operation = "static_reduce"
            else:
                owner_operation = "missing"
            signature.append(
                (
                    type(module).__module__,
                    type(module).__qualname__,
                    getattr(module, "layer_id", None),
                    type(router).__module__ if router is not None else None,
                    type(router).__qualname__ if router is not None else None,
                    getattr(module, "prefix", None),
                    getattr(
                        moe_config,
                        "num_logical_experts",
                        getattr(module, "num_logical_experts", None),
                    ),
                    getattr(
                        moe_config,
                        "num_experts",
                        getattr(module, "num_experts", None),
                    ),
                    getattr(
                        moe_config,
                        "sp_size",
                        getattr(
                            module,
                            "expert_load_sp_size",
                            1 if is_aiter else None,
                        ),
                    ),
                    getattr(module, "num_local_experts", None),
                    getattr(module, "expert_placement_strategy", None),
                    type(quant_method).__module__ if quant_method is not None else None,
                    type(quant_method).__qualname__
                    if quant_method is not None
                    else None,
                    getattr(quant_method, "is_monolithic", None),
                    owner_operation,
                    tuple(shape(table) for table in routing_tables)
                    if routing_tables is not None
                    else None,
                    type(manager).__module__ if manager is not None else None,
                    type(manager).__qualname__ if manager is not None else None,
                    shape(expert_map),
                    dtype(expert_map),
                    shape(physical_to_global),
                    dtype(physical_to_global),
                    map_error,
                    shape(shared_view),
                    shape(load_buffer),
                    alias_group(load_buffer, load_buffer_aliases),
                    layer_index,
                    alias_group(
                        _expert_load_trace_buffer(module), trace_buffer_aliases
                    ),
                    shape(_expert_load_trace_buffer(module)),
                )
            )
        return module_types, tuple(signature)

    @classmethod
    def agree_registration_layout(
        cls,
        model: torch.nn.Module | None,
        model_role: str,
        *,
        required: bool = True,
    ) -> bool:
        ep_group = get_ep_group()
        try:
            signature = (
                None if model is None else cls._optional_registration_signature(model)
            )
        except Exception as exc:
            signature = ("registration_error", type(exc).__qualname__)
        signatures: list[tuple[Any, ...] | None] = [None] * ep_group.world_size
        torch.distributed.all_gather_object(
            signatures, signature, group=ep_group.cpu_group
        )
        if (
            signature is None
            or signature[:1] == ("registration_error",)
            or any(item != signatures[0] for item in signatures)
        ):
            message = (
                f"EP ranks have different {model_role} expert-load registration layouts"
            )
            if required:
                raise RuntimeError(message)
            logger.warning_once(
                "Skipping %s expert-load stats: %s", model_role, message
            )
            return False
        return True

    @classmethod
    def create_optional(
        cls,
        vllm_config: VllmConfig,
        model: torch.nn.Module | None,
        device: torch.device,
        *,
        attempted: bool,
        model_role: str,
        settings: ExpertLoadStatsSettings | None = None,
        load_state_owner: ExpertLoadState | None = None,
        summary_job_owner: _SummaryJobOwner | None = None,
        map_metadata_owner: ExpertLoadStatsMetadata | None = None,
        defer_trace_collective: bool = False,
    ) -> ExpertLoadStats | None:
        parallel = vllm_config.parallel_config
        settings = settings or ExpertLoadStatsSettings.resolve(
            parallel, vllm_config.expert_load_stats_config
        )
        if settings.mode == "disabled":
            return None
        if (
            model_role == "target"
            and vllm_config.model_config is not None
            and vllm_config.model_config.get_num_experts() == 0
        ):
            return None
        if not parallel.enable_expert_parallel:
            return None
        if not cls.agree_optional_registration_attempt(attempted, device, model_role):
            return None
        if not cls.agree_registration_layout(model, model_role, required=False):
            return None
        return cls._create_and_agree(
            vllm_config,
            model,
            device,
            model_role=model_role,
            settings=settings,
            load_state_owner=load_state_owner,
            summary_job_owner=summary_job_owner,
            map_metadata_owner=map_metadata_owner,
            defer_trace_collective=defer_trace_collective,
            required=False,
            registration_layout_agreed=True,
        )

    @classmethod
    def create(
        cls,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        device: torch.device,
        *,
        model_role: str = "target",
        settings: ExpertLoadStatsSettings | None = None,
        load_state_owner: ExpertLoadState | None = None,
        summary_job_owner: _SummaryJobOwner | None = None,
        map_metadata_owner: ExpertLoadStatsMetadata | None = None,
        defer_trace_collective: bool = False,
        _registration_layout_agreed: bool = False,
    ) -> ExpertLoadStats | None:
        parallel = vllm_config.parallel_config
        settings = settings or ExpertLoadStatsSettings.resolve(
            parallel, vllm_config.expert_load_stats_config
        )
        if settings.mode == "disabled":
            return None
        if (
            model_role == "target"
            and vllm_config.model_config is not None
            and vllm_config.model_config.get_num_experts() == 0
        ):
            return None
        coordinate_target = (
            model_role == "target"
            and parallel.enable_expert_parallel
            and not _registration_layout_agreed
        )
        if not coordinate_target:
            return cls._create(
                vllm_config,
                model,
                device,
                model_role=model_role,
                settings=settings,
                load_state_owner=load_state_owner,
                summary_job_owner=summary_job_owner,
                map_metadata_owner=map_metadata_owner,
                defer_trace_collective=defer_trace_collective,
                _registration_layout_agreed=_registration_layout_agreed,
            )

        return cls._create_and_agree(
            vllm_config,
            model,
            device,
            model_role=model_role,
            settings=settings,
            load_state_owner=load_state_owner,
            summary_job_owner=summary_job_owner,
            map_metadata_owner=map_metadata_owner,
            defer_trace_collective=defer_trace_collective,
            required=settings.mode == "explicit",
            registration_layout_agreed=_registration_layout_agreed,
        )

    @classmethod
    def _create_and_agree(
        cls,
        vllm_config: VllmConfig,
        model: torch.nn.Module | None,
        device: torch.device,
        *,
        model_role: str,
        settings: ExpertLoadStatsSettings,
        load_state_owner: ExpertLoadState | None,
        summary_job_owner: _SummaryJobOwner | None,
        map_metadata_owner: ExpertLoadStatsMetadata | None,
        defer_trace_collective: bool,
        required: bool,
        registration_layout_agreed: bool,
    ) -> ExpertLoadStats | None:
        if not registration_layout_agreed and not cls.agree_registration_layout(
            model, model_role, required=required
        ):
            return None
        stats = None
        error = None
        try:
            stats = cls._create(
                vllm_config,
                model,
                device,
                model_role=model_role,
                settings=settings,
                load_state_owner=load_state_owner,
                summary_job_owner=summary_job_owner,
                map_metadata_owner=map_metadata_owner,
                defer_trace_collective=defer_trace_collective,
                _registration_layout_agreed=True,
            )
        except Exception as exc:
            error = exc
        return cls.agree_registration_result(
            stats,
            error,
            device,
            model_role,
            required=required,
        )

    @classmethod
    def _create(
        cls,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        device: torch.device,
        *,
        model_role: str = "target",
        settings: ExpertLoadStatsSettings | None = None,
        load_state_owner: ExpertLoadState | None = None,
        summary_job_owner: _SummaryJobOwner | None = None,
        map_metadata_owner: ExpertLoadStatsMetadata | None = None,
        defer_trace_collective: bool = False,
        _registration_layout_agreed: bool = False,
    ) -> ExpertLoadStats | None:
        parallel = vllm_config.parallel_config
        settings = settings or ExpertLoadStatsSettings.resolve(
            parallel, vllm_config.expert_load_stats_config
        )
        stats_config = settings.reporting_config
        compatibility_mode = settings.mode == "legacy"
        if stats_config is None or not stats_config.enabled:
            return None
        assert stats_config is not None
        config = stats_config
        if not _registration_layout_agreed:
            cls.agree_registration_layout(model, model_role)
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
            DeepGemmMegaMoEExperts,
        )
        from vllm.model_executor.layers.fused_moe.layer import MoERunner
        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
            RoutedExpertsCaptureSource,
        )
        from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

        modules = []
        for module in _expert_load_registration_modules(model):
            layer_state = _expert_load_layer_state(module)
            has_shared_eplb_load = (
                layer_state is not None
                and getattr(layer_state, "expert_load_view", None) is not None
            )
            if isinstance(module, DeepGemmMegaMoEExperts):
                tp_size = parallel.tensor_parallel_size
                if not has_shared_eplb_load and tp_size > 1:
                    raise ValueError(
                        "MegaMoE expert-load stats require a shared EPLB load "
                        "view for TP greater than one"
                    )
                modules.append(module)
                continue
            if _is_aiter_mega_moe_experts(module):
                if not parallel.enable_eplb or not has_shared_eplb_load:
                    raise ValueError(
                        "AITER MegaMoE expert-load stats require active EPLB state"
                    )
                modules.append(module)
                continue
            if (
                isinstance(module, RoutedExpertsCaptureSource)
                and not has_shared_eplb_load
            ):
                raise ValueError("Expert-load stats do not support custom MoE routers")
            if not isinstance(module, MoERunner):
                if has_shared_eplb_load:
                    modules.append(module)
                continue
            if not has_shared_eplb_load and (
                module._quant_method.is_monolithic
                or not isinstance(module.router, BaseRouter)
            ):
                reason = (
                    "Expert-load stats require a non-monolithic BaseRouter MoE backend"
                )
                raise ValueError(reason)
            if not has_shared_eplb_load and module.moe_config.sp_size not in (
                1,
                vllm_config.parallel_config.tensor_parallel_size,
            ):
                raise ValueError("Unsupported expert-load sequence-parallel topology")
            modules.append(module)
        layers = [
            getattr(
                module,
                "layer_id",
                getattr(_expert_load_layer_state(module), "moe_layer_idx", index),
            )
            for index, module in enumerate(modules)
        ]
        if len(layers) != len(set(layers)):
            raise ValueError("Expert-load stats require unique target MoE layer IDs")
        if not modules:
            if (
                parallel.pipeline_parallel_size == 1
                or parallel.is_moe_model is not True
            ):
                raise ValueError("Expert-load stats require a MoE target model")
            return None
        tp_rank = get_tp_group().rank_in_group

        shared_counts = [
            getattr(_expert_load_layer_state(module), "expert_load_view", None)
            for module in modules
        ]
        has_shared_eplb_load = bool(shared_counts) and all(
            shared is not None for shared in shared_counts
        )
        if compatibility_mode and not has_shared_eplb_load:
            raise ValueError(
                "EPLB compatibility reporting requires registered EPLB load views"
            )
        unsupported_reason = cls.validate(
            vllm_config, has_shared_eplb_load=has_shared_eplb_load
        )
        if unsupported_reason is not None:
            raise ValueError(unsupported_reason)
        shared_trace_windows = [_expert_load_trace_buffer(module) for module in modules]
        shared_load_buffer = None
        shared_trace_history = None
        if any(shared is not None for shared in shared_counts):
            layer_states = [_expert_load_layer_state(module) for module in modules]
            shared_buffers = [
                getattr(
                    getattr(layer_state, "expert_load_state", None),
                    "current_buffer",
                    None,
                )
                for layer_state in layer_states
            ]
            layer_indices = [
                getattr(layer_state, "moe_layer_idx", None)
                for layer_state in layer_states
            ]
            valid_layer_indices = [
                index for index in layer_indices if isinstance(index, int)
            ]
            shared_load_buffer = shared_buffers[0]
            shared_eplb_window = next(
                (history for history in shared_trace_windows if history is not None),
                None,
            )
            shared_trace_history = (
                shared_eplb_window if config.trace_output_dir else None
            )
            if (
                any(shared is None for shared in shared_counts)
                or shared_load_buffer is None
                or any(buffer is not shared_load_buffer for buffer in shared_buffers)
                or len(valid_layer_indices) != len(modules)
                or sorted(valid_layer_indices) != list(range(len(modules)))
                or shared_load_buffer.ndim != 2
                or shared_load_buffer.dtype not in (torch.int32, torch.int64)
                or shared_load_buffer.shape[0] != len(modules)
                or (
                    config.trace_output_dir
                    and any(
                        history is not shared_trace_history
                        for history in shared_trace_windows
                    )
                )
                or (
                    config.trace_output_dir
                    and (
                        shared_trace_history is None
                        or shared_trace_history.ndim != 3
                        or shared_trace_history.shape[1] != shared_load_buffer.shape[0]
                        or shared_trace_history.shape[2] > shared_load_buffer.shape[1]
                    )
                )
                or any(
                    shared is None
                    or shared.numel() > shared_load_buffer.shape[1]
                    or shared.data_ptr() != shared_load_buffer[index].data_ptr()
                    for shared, index in zip(shared_counts, valid_layer_indices)
                )
            ):
                raise ValueError(
                    "Expert-load stats require one shared EPLB load buffer "
                    "covering every target MoE layer"
                )
            if config.trace_output_dir:
                assert shared_trace_history is not None
                if shared_trace_history.shape[0] < config.window_size:
                    raise ValueError(
                        "Expert-load trace window exceeds the retained EPLB load window"
                    )
            ordered = sorted(
                zip(valid_layer_indices, modules, shared_counts),
                key=lambda item: item[0],
            )
            modules = [module for _, module, _ in ordered]
            shared_counts = [shared for _, _, shared in ordered]
            layers = [
                getattr(
                    module,
                    "layer_id",
                    getattr(_expert_load_layer_state(module), "moe_layer_idx", index),
                )
                for index, module in enumerate(modules)
            ]

        physical_maps = []
        for module, shared in zip(modules, shared_counts):
            routed_experts = getattr(module, "routed_experts", None)
            global_to_physical = getattr(
                routed_experts,
                "expert_global_to_physical",
                getattr(module, "expert_global_to_physical", None),
            )
            if (
                _expert_load_layer_state(module) is not None
                and shared is None
                and not isinstance(module, DeepGemmMegaMoEExperts)
            ):
                raise ValueError("Expert-load stats require EPLB's physical load view")
            if shared is not None:
                global_to_physical = None
            elif (
                global_to_physical is None
                and getattr(module, "expert_placement_strategy", "linear") != "linear"
            ):
                raise ValueError(
                    "Expert-load stats cannot resolve the static physical expert map"
                )
            physical_maps.append(global_to_physical)

        def physical_expert_count(module: Any) -> int:
            layer_state = _expert_load_layer_state(module)
            eplb_view = getattr(layer_state, "expert_load_view", None)
            if eplb_view is not None:
                if vllm_config.parallel_config.enable_elastic_ep:
                    load_state = getattr(layer_state, "expert_load_state", None)
                    assert load_state is not None
                    return load_state.current.shape[-1]
                return eplb_view.numel()
            if isinstance(module, DeepGemmMegaMoEExperts):
                return module.num_experts
            global_to_physical = getattr(
                getattr(module, "routed_experts", None),
                "expert_global_to_physical",
                getattr(module, "expert_global_to_physical", None),
            )
            manager = getattr(
                getattr(module, "routed_experts", None), "expert_map_manager", None
            )
            global_count = getattr(
                manager, "global_num_experts", module.moe_config.num_logical_experts
            )
            return (
                global_to_physical.numel()
                if global_to_physical is not None
                else global_count
            )

        expert_counts = [physical_expert_count(module) for module in modules]
        if min(expert_counts) <= 0:
            raise ValueError("Expert-load stats require physical expert slots")
        eplb_shared_load_buffer = shared_load_buffer is not None
        if eplb_shared_load_buffer and shared_trace_history is not None:
            assert shared_load_buffer is not None
            _validate_eplb_trace_layout(
                shared_load_buffer, max(expert_counts), shared_trace_history
            )
        load_state = load_state_owner if eplb_shared_load_buffer else None
        ep_group = get_ep_group()
        model_config = vllm_config.model_config
        if model_role == "draft":
            speculative_config = vllm_config.speculative_config
            draft_model_config = (
                speculative_config.draft_model_config
                if speculative_config is not None
                else None
            )
            if draft_model_config is not None:
                model_config = draft_model_config
        model_metadata = (
            map_metadata_owner.get_model(hash_config_cached(model_config))
            if map_metadata_owner is not None and model_config is not None
            else None
        )
        slot_owners = []
        for module, expert_count, shared in zip(modules, expert_counts, shared_counts):
            layer_state = _expert_load_layer_state(module)
            layer_idx = getattr(layer_state, "moe_layer_idx", None)
            owner_tensor = (
                model_metadata.physical_slot_owners
                if (shared is not None and model_metadata is not None)
                else None
            )
            if shared is not None and owner_tensor is None:
                raise ValueError("EPLB cannot resolve its physical-slot owner map")
            if owner_tensor is None and isinstance(module, DeepGemmMegaMoEExperts):
                local_count = module.num_local_experts
                if (
                    local_count * ep_group.world_size != expert_count
                    or module.experts_start_idx != ep_group.rank_in_group * local_count
                ):
                    raise ValueError("MegaMoE expert ranges do not match the EP group")
                owner_tensor = np.repeat(np.arange(ep_group.world_size), local_count)
            if owner_tensor is None:
                manager = getattr(
                    getattr(module, "routed_experts", None), "expert_map_manager", None
                )
                owner_tensor = _resolve_static_slot_owners(
                    manager, expert_count, ep_group, device
                )
            owner_size = (
                owner_tensor.numel()
                if isinstance(owner_tensor, torch.Tensor)
                else len(owner_tensor)
            )
            if owner_size < expert_count:
                raise ValueError("Owner map does not cover every physical slot")
            if isinstance(owner_tensor, torch.Tensor):
                slot_owners.append(owner_tensor[:expert_count].cpu().numpy())
            else:
                slot_owners.append(np.asarray(owner_tensor[:expert_count]))

        # Keep a tracker on every EP rank for report reduction, but record
        # replicated routing on TP rank zero only. SP routing before dispatch
        # owns a local shard on every TP rank.
        record_load = []
        for module in modules:
            if compatibility_mode or tp_rank == 0:
                record_load.append(True)
            elif isinstance(module, DeepGemmMegaMoEExperts):
                record_load.append(module.expert_load_sp_size > 1)
            else:
                record_load.append(
                    getattr(getattr(module, "moe_config", None), "sp_size", 1) > 1
                    and not getattr(module, "do_naive_dispatch_combine", True)
                )

        if shared_load_buffer is None:
            load_state = ExpertLoadState(
                device,
                config.window_size if config.trace_output_dir else 0,
                trace_window_size=(
                    config.window_size if config.trace_output_dir else 0
                ),
            )
            model_state = load_state.add_model(len(modules), max(expert_counts))
            shared_load_buffer = model_state.current
            shared_trace_history = model_state.history_buffer

        map_states: list[_MapState] = []
        for module, global_to_physical, shared in zip(
            modules, physical_maps, shared_counts
        ):
            layer_state = _expert_load_layer_state(module)
            if shared is not None:
                assert layer_state is not None
                layer_idx = layer_state.moe_layer_idx
                generations = (
                    model_metadata.map_generations
                    if model_metadata is not None
                    else None
                )
                snapshots = (
                    model_metadata.map_snapshots if model_metadata is not None else None
                )
                if config.trace_output_dir and (
                    generations is None or snapshots is None or layer_idx is None
                ):
                    raise ValueError("Stats metadata lacks physical map generations")
                if generations is None or snapshots is None or layer_idx is None:
                    map_states.append((None, 0, {}))
                    continue
                map_states.append((generations, layer_idx, snapshots))
                continue
            physical_to_logical = [-1] * expert_counts[len(map_states)]
            if isinstance(module, DeepGemmMegaMoEExperts):
                if module.num_logical_experts > len(physical_to_logical):
                    raise ValueError(
                        "MegaMoE logical experts exceed its physical slots"
                    )
                physical_to_logical[: module.num_logical_experts] = range(
                    module.num_logical_experts
                )
            elif global_to_physical is None:
                physical_to_logical = list(range(len(physical_to_logical)))
            else:
                for logical, physical in enumerate(global_to_physical.cpu().tolist()):
                    if 0 <= physical < len(physical_to_logical):
                        physical_to_logical[physical] = logical
            map_states.append((None, 0, {0: tuple(physical_to_logical)}))
        ranks = {
            "dp_rank": vllm_config.parallel_config.data_parallel_rank,
            "tp_rank": tp_rank,
            "pp_rank": get_pp_group().rank_in_group,
            "ep_rank": ep_group.rank_in_group,
        }
        counter_width = max(
            max(expert_counts),
            shared_load_buffer.shape[1] if shared_load_buffer is not None else 0,
        )
        stats = cls(
            config,
            layers,
            counter_width,
            ranks,
            device,
            expert_counts,
            shared_counts,
            shared_load_buffer,
            shared_trace_history,
            slot_owners,
            map_states=map_states,
            model_role=model_role,
            backend=vllm_config.parallel_config.all2all_backend,
            ep_group_size=ep_group.world_size,
            load_state=load_state,
            eplb_shared_load_buffer=eplb_shared_load_buffer,
            model_name=model_config.model if model_config is not None else "unknown",
            shared_count_observers=record_load,
            is_ep_leader=ep_group.rank_in_group == 0,
            summary_job_owner=summary_job_owner,
            compatibility_mode=compatibility_mode,
            defer_trace_collective=defer_trace_collective,
        )
        stats.ep_group = ep_group
        stats.vllm_config = vllm_config
        for index, module in enumerate(modules):
            if not record_load[index] or shared_counts[index] is not None:
                continue
            if isinstance(module, DeepGemmMegaMoEExperts):
                expert_load_stats = ExpertLoadLayer(
                    stats.counts[index, : expert_counts[index]],
                    stats.num_valid_tokens,
                    ranks["dp_rank"],
                    ranks["tp_rank"],
                    1,
                    False,
                    physical_maps[index],
                    stats.record_enabled,
                    recording_enabled=stats.recording_enabled,
                )
                stats.record_layers.append(expert_load_stats)

                previous_stats = module.expert_load_stats_fn
                record_fn = expert_load_stats.record
                module.expert_load_stats_fn = record_fn
                stats.mega_moe_stats_bindings.append(
                    (module, previous_stats, record_fn)
                )
                continue
            assert isinstance(module.router, BaseRouter)
            expert_load_stats = ExpertLoadLayer(
                stats.counts[index, : expert_counts[index]],
                stats.num_valid_tokens,
                ranks["dp_rank"],
                ranks["tp_rank"],
                module.moe_config.sp_size,
                module.do_naive_dispatch_combine,
                physical_maps[index],
                stats.record_enabled,
                recording_enabled=stats.recording_enabled,
                pcp_rank=module.moe_config.pcp_rank,
                pcp_size=module.moe_config.pcp_size,
            )
            stats.record_layers.append(expert_load_stats)
            previous_stats = module.router.expert_load_stats
            module.router.expert_load_stats = expert_load_stats
            stats.router_stats_bindings.append(
                (module.router, previous_stats, expert_load_stats)
            )
        return stats

    @staticmethod
    def validate(
        vllm_config: VllmConfig, *, has_shared_eplb_load: bool = False
    ) -> str | None:
        parallel = vllm_config.parallel_config
        if not has_shared_eplb_load and not parallel.enable_expert_parallel:
            return "Expert-load stats require expert parallelism"
        if not has_shared_eplb_load and parallel.all2all_backend in {
            "moonep",
            "passthrough",
        }:
            return (
                "Expert-load stats require an all2all backend that supports EPLB; "
                f"{parallel.all2all_backend!r} is unsupported"
            )
        if not has_shared_eplb_load and vllm_config.lora_config is not None:
            return "Expert-load stats do not support LoRA"
        return None

    def __init__(
        self,
        config: ExpertLoadStatsConfig,
        layers: list[int],
        num_experts: int,
        ranks: dict[str, int],
        device: torch.device,
        expert_counts: list[int] | None = None,
        shared_counts: list[torch.Tensor | None] | None = None,
        shared_load_buffer: torch.Tensor | None = None,
        shared_trace_history: torch.Tensor | None = None,
        slot_owners: list[np.ndarray] | None = None,
        map_states: list[_MapState] | None = None,
        model_role: str = "target",
        backend: str | None = None,
        ep_group_size: int | None = None,
        load_state: ExpertLoadState | None = None,
        eplb_shared_load_buffer: bool = False,
        model_name: str = "unknown",
        shared_count_observers: list[bool] | None = None,
        is_ep_leader: bool = True,
        summary_job_owner: _SummaryJobOwner | None = None,
        compatibility_mode: bool = False,
        defer_trace_collective: bool = False,
    ):
        self.config = config
        self.compatibility_mode = compatibility_mode
        self.model_role = model_role
        self.vllm_config: VllmConfig | None = None
        self.device = device
        self.active = False  # Activated only after compilation and startup warmup.
        self.recording_enabled = False
        self.step_pending = False
        self.step_dummy = False
        self.report_step: int | None = None
        self.iteration = 0
        self.first_trace_step = 1
        self.step_map_generations: list[int] = []
        self.dropped = 0
        self.pending_trace_steps: set[int] = set()
        shape = (len(layers), num_experts)
        self.shared_load_buffer = shared_load_buffer
        self.shared_trace_history = shared_trace_history
        self.load_state = load_state
        self.eplb_shared_load_buffer = eplb_shared_load_buffer
        self.slot_owners = slot_owners or []
        self.map_states = map_states or [
            (None, 0, {0: tuple(range(count))})
            for count in (expert_counts or [num_experts] * len(layers))
        ]
        self.trace_step_to_row: dict[int, int] = {}
        self.trace_step_generations: dict[int, list[int]] = {}
        self.ep_group: GroupCoordinator | None = None
        self.counts = (
            shared_load_buffer
            if shared_load_buffer is not None
            else torch.zeros(shape, dtype=torch.int64, device=device)
        )
        self.summary = torch.zeros(shape, dtype=torch.int64, device=device)
        self.shared_counts = shared_counts or [None] * len(layers)
        self.shared_count_observers = shared_count_observers or [True] * len(layers)
        self.num_valid_tokens = torch.zeros((), dtype=torch.int32, device=device)
        self.record_enabled = torch.zeros((), dtype=torch.bool, device=device)
        self.record_layers: list[ExpertLoadLayer] = []
        self.router_stats_bindings: list[
            tuple[Any, ExpertLoadLayer | None, ExpertLoadLayer]
        ] = []
        self.trace_history = shared_trace_history
        if config.trace_output_dir and (
            self.load_state is None or self.trace_history is None
        ):
            raise ValueError(
                "Expert-load tracing requires an ExpertLoadState history owner"
            )
        capacity = config.window_size if config.trace_output_dir else 0
        self.report_shape = (capacity + 1, *shape)
        self._report_snapshot: torch.Tensor | None = (
            None
            if config.trace_output_dir
            else torch.zeros(self.report_shape, dtype=torch.int64, device=device)
        )
        self.report_collective: torch.Tensor | None = None
        self.collective_snapshot: torch.Tensor | None = None
        self.collective_rank_counts: torch.Tensor | None = None
        self.pending_summary: torch.Tensor | None = None
        if config.trace_output_dir:
            self.pending_summary = torch.empty(shape, dtype=torch.int64, device=device)
            if not defer_trace_collective:
                self._enable_private_trace_collective(ep_group_size)
        self.pending_summary_metadata: _PendingSummary | None = None
        self.pending_report: _PendingReport | None = None
        self.slots = (
            [
                _ExportSlot(
                    torch.empty(
                        (capacity + 1, *shape), dtype=torch.int64, device=device
                    ),
                    torch.empty(
                        (capacity + 1, *shape),
                        dtype=torch.int64,
                        device="cpu",
                        pin_memory=True,
                    ),
                    torch.Event(device=device),
                    torch.Event(device=device),
                )
                for _ in range(2)
            ]
            if config.trace_output_dir and is_ep_leader
            else []
        )
        self.current: _ExportSlot | None = self.slots[0] if self.slots else None
        if config.trace_output_dir and is_ep_leader:
            from vllm.v1.worker.gpu.async_utils import new_d2h_stream

            self.copy_stream = new_d2h_stream(device)
        else:
            self.copy_stream = None
        self.reporter = ExpertLoadReporter(
            config,
            layers,
            num_experts,
            ranks,
            expert_counts,
            model_role,
            self.slot_owners,
            backend,
            ep_group_size,
            model_name=model_name,
            summary_job_owner=summary_job_owner,
        )
        self.mega_moe_stats_bindings: list[
            tuple[
                Any,
                Callable[[torch.Tensor], None] | None,
                Callable[[torch.Tensor], None],
            ]
        ] = []
        self.closed = False
        logger.info(
            "Expert-load stats enabled for %d %s MoE layers. "
            "Buffer bytes: %d GPU, %d pinned CPU.",
            len(layers),
            model_role,
            self.counts.nbytes
            + self.summary.nbytes
            + math.prod(self.report_shape) * self.summary.element_size()
            + (
                self.trace_history.nbytes
                if self.trace_history is not None and not self.eplb_shared_load_buffer
                else 0
            )
            + sum(slot.device.nbytes for slot in self.slots),
            sum(slot.host.nbytes for slot in self.slots),
        )

    def _enable_private_trace_collective(self, ep_group_size: int | None) -> None:
        if not self.config.trace_output_dir or self.report_collective is not None:
            return
        snapshot_size = math.prod(self.report_shape)
        ep_size = ep_group_size or 1
        self.report_collective = torch.empty(
            snapshot_size + self.report_shape[1] * ep_size,
            dtype=torch.int64,
            device=self.device,
        )
        self.collective_snapshot = self.report_collective[:snapshot_size].view(
            self.report_shape
        )
        self.collective_rank_counts = self.report_collective[snapshot_size:].view(
            self.report_shape[1], ep_size
        )
        self.report_snapshot = self.collective_snapshot

    @property
    def report_snapshot(self) -> torch.Tensor:
        assert self._report_snapshot is not None
        return self._report_snapshot

    @report_snapshot.setter
    def report_snapshot(self, value: torch.Tensor) -> None:
        self._report_snapshot = value

    def _acquire(self) -> None:
        if self.current is not None:
            return
        for slot in self.slots:
            if slot.future is None or slot.future.done():
                if slot.future is not None:
                    slot.future.result()  # I/O errors are handled by the reporter.
                    slot.future = None
                slot.iterations = []
                slot.dropped_trace_details = []
                self.current = slot
                return

    def begin(self, num_tokens: int) -> None:
        self._acquire()
        self.num_valid_tokens.fill_(num_tokens)
        self.step_map_generations = self._current_map_generations()

    def _set_recording(self, enabled: bool) -> None:
        if enabled != self.recording_enabled:
            self.record_enabled.fill_(enabled)
            self.recording_enabled = enabled
            for layer in self.record_layers:
                layer.recording_enabled = enabled

    def begin_step(
        self,
        num_tokens: int,
        *,
        is_dummy: bool = False,
        report_step: int | None = None,
    ) -> None:
        if not self.active or self.step_pending:
            return
        self.begin(num_tokens)
        step = (
            report_step
            if self.compatibility_mode and report_step is not None
            else self.iteration + 1
        )
        self.report_step = step if self.compatibility_mode else None
        self._set_recording(self._step_is_eligible(step))
        self.step_pending = True
        self.step_dummy = is_dummy

    def _step_is_eligible(self, step: int) -> bool:
        return _step_is_eligible(step, self.config)

    def _needs_sample(self, step: int) -> bool:
        return _requires_sample(step, self.config, self.recording_enabled)

    def _current_map_generations(self) -> list[int]:
        return [
            0 if generations is None else generations[layer_index]
            for generations, layer_index, _ in self.map_states
        ]

    def _capture_maps(
        self, trace_generations: list[list[int]], summary_generations: list[int]
    ) -> dict[tuple[int, int], tuple[int, ...]]:
        result = {}
        for layer_index, (generations, map_layer, snapshots) in enumerate(
            self.map_states
        ):
            requested = {summary_generations[layer_index]}
            requested.update(
                generations_for_step[layer_index]
                for generations_for_step in trace_generations
            )
            if generations is None:
                assert isinstance(snapshots, dict)
                layer_snapshots = snapshots
            else:
                assert isinstance(snapshots, list)
                layer_snapshots = snapshots[map_layer]
            for generation in requested:
                mapping = layer_snapshots.get(generation)
                if mapping is not None:
                    result[(layer_index, generation)] = tuple(mapping)
        return result

    def set_valid_tokens(self, num_tokens: int) -> None:
        if self.step_pending:
            self.num_valid_tokens.fill_(num_tokens)

    def finish_step(
        self,
        *,
        clear_shared: bool = False,
        history_step: int | None = None,
        defer_report: bool = False,
    ) -> None:
        if self.step_pending:
            report_step = self.report_step
            step = report_step if report_step is not None else self.iteration + 1
            needs_sample = self._needs_sample(step)
            is_dummy = self.step_dummy
            if self.shared_load_buffer is None and not self.step_dummy and needs_sample:
                for index, shared in enumerate(self.shared_counts):
                    if shared is not None:
                        self.counts[index, : shared.numel()].copy_(shared)
            elif (
                self.shared_load_buffer is not None
                and self.step_dummy
                and not self.eplb_shared_load_buffer
            ):
                self.shared_load_buffer.zero_()
            if clear_shared and self.shared_load_buffer is None:
                for shared in self.shared_counts:
                    if shared is not None:
                        shared.zero_()
            self.step_pending = False
            self.step_dummy = False
            self.end(
                clear_shared=clear_shared,
                history_step=history_step,
                defer_report=defer_report,
                is_dummy=is_dummy,
                report_step=report_step,
            )

    def abort_step(self) -> None:
        self.pending_report = None
        if not self.step_pending:
            return
        self._discard_step()

    def discard_step(self) -> None:
        if not self.step_pending:
            return
        self._discard_step()

    def _discard_step(self) -> None:
        self.step_pending = False
        self.step_dummy = False
        self.report_step = None
        self.num_valid_tokens.zero_()
        self._set_recording(False)
        if not self.eplb_shared_load_buffer:
            self.counts.zero_()
            for shared in self.shared_counts:
                if shared is not None:
                    shared.zero_()

    def reset_trace_window(self, resume_iteration: int | None = None) -> None:
        if resume_iteration is not None:
            self.iteration = max(self.iteration, resume_iteration)
        self.first_trace_step = self.iteration + 1
        self.step_pending = False
        self.step_dummy = False
        self.pending_report = None
        self.pending_summary_metadata = None
        self.trace_step_to_row.clear()
        self.trace_step_generations.clear()
        self.pending_trace_steps.clear()
        self.counts.zero_()
        self.summary.zero_()
        self.report_snapshot.zero_()
        if self.pending_summary is not None:
            self.pending_summary.zero_()
        self.num_valid_tokens.zero_()
        self.dropped = 0
        self._set_recording(False)
        if self.load_state is not None and not self.eplb_shared_load_buffer:
            self.load_state.reset()
        elif self.trace_history is not None and not self.eplb_shared_load_buffer:
            self.trace_history.zero_()
        if self.current is not None:
            self.current.device.zero_()
            self.current.iterations.clear()
            self.current.dropped_trace_details.clear()
            self.current.dropped = 0
            self.current.dropped_summary_intervals = 0
            self.current.generations.clear()
            self.current.summary_generations.clear()
            self.current.maps.clear()

    def warmup(self) -> None:
        """Compile export kernels before the serving-time JIT guard is enabled."""
        self.num_valid_tokens.zero_()
        self.counts.zero_()
        self.summary.zero_()
        slots = getattr(self, "slots", ())
        if self.config.trace_output_dir:
            assert self.trace_history is not None
            assert self.load_state is not None
        clear_counts_values = tuple(
            sorted(
                {
                    self.shared_load_buffer is None
                    or (clear_shared and self.load_state is None)
                    for clear_shared in (False, True)
                }
            )
        )
        for latest in (False, True):
            for clear_counts in clear_counts_values:
                finish_expert_load_iteration[(triton.cdiv(self.counts.numel(), 256),)](
                    self.counts,
                    self.summary,
                    None,
                    self.counts.numel(),
                    False,
                    256,
                    LATEST=latest,
                    CLEAR_COUNTS=clear_counts,
                )
        if self.trace_history is not None:
            warmup_buffer = slots[0].device if slots else self.report_snapshot
            assert warmup_buffer is not None
            _copy_trace_rows(warmup_buffer, self.trace_history, [0])
        for layer in getattr(self, "record_layers", ()):
            layer.warmup()

    def end(
        self,
        *,
        clear_shared: bool = False,
        history_step: int | None = None,
        defer_report: bool = False,
        is_dummy: bool = False,
        report_step: int | None = None,
    ) -> None:
        self.iteration += 1
        step = report_step if report_step is not None else self.iteration
        if (
            self.load_state is not None
            and self.load_state.trace_window_size
            and not self.eplb_shared_load_buffer
        ):
            self.load_state.advance_step()
        report = step % self.config.log_interval == 0
        trace = bool(self.config.trace_output_dir)
        trace_sample = trace and not (
            is_dummy and self.shared_trace_history is not None
        )
        if not self._needs_sample(step):
            if clear_shared:
                if self.shared_load_buffer is not None:
                    self.shared_load_buffer.zero_()
                else:
                    self.counts.zero_()
                    for shared in self.shared_counts:
                        if shared is not None:
                            shared.zero_()
            self.report_step = None
            return

        owner_history_row = None
        if self.load_state is not None and not self.eplb_shared_load_buffer:
            owner_history_row = self.load_state.commit_step(
                policy_record=False,
                trace_record=trace_sample,
                clear_current=False,
            )

        trace_history = self.trace_history
        if trace_sample:
            assert trace_history is not None
            assert self.load_state is not None
            history_row = _trace_history_row(
                trace_history.shape[0], history_step, owner_history_row
            )
        finish_expert_load_iteration[(triton.cdiv(self.counts.numel(), 256),)](
            self.counts,
            self.summary,
            None,
            self.counts.numel(),
            False,
            256,
            LATEST=report or trace,
            CLEAR_COUNTS=(
                self.shared_load_buffer is None
                or (clear_shared and self.load_state is None)
            ),
        )
        if self.load_state is not None and not self.eplb_shared_load_buffer:
            self.load_state.clear_current()
        self.num_valid_tokens.zero_()
        self.report_step = None
        if trace:
            self.trace_step_generations[step] = self.step_map_generations
            first_retained_step = max(1, step - self.config.window_size + 1)
            for sample_step in tuple(self.trace_step_generations):
                if sample_step < first_retained_step:
                    del self.trace_step_generations[sample_step]
        if trace_sample:
            self.trace_step_to_row[step] = history_row
            first_retained_step = max(1, step - self.config.window_size + 1)
            for sample_step in tuple(self.trace_step_to_row):
                if sample_step < first_retained_step:
                    del self.trace_step_to_row[sample_step]

        if report:
            self._acquire()
            plan = _make_report_plan(
                step,
                self.config,
                trace_slot_available=self.current is not None,
                first_trace_step=self.first_trace_step,
            )
            assert plan is not None
            shared_trace_rows = _trace_rows_for_steps(
                self.trace_step_to_row, plan.trace_steps
            )
            trace_generations = []
            for sample_step in plan.trace_steps:
                generations = self.trace_step_generations.get(sample_step)
                if generations is None:
                    raise RuntimeError(
                        "Missing expert-load map generation for trace step"
                    )
                trace_generations.append(generations)
            summary_generations = self.step_map_generations
            maps = self._capture_maps(trace_generations, summary_generations)
            self.report_snapshot.zero_()
            self.report_snapshot[0].copy_(self.summary)
            self.summary.zero_()
            if trace and plan.trace_steps:
                assert self.trace_history is not None
                _copy_trace_rows(
                    self.report_snapshot,
                    self.trace_history,
                    shared_trace_rows,
                )
            _filter_unowned_shared_counts(
                self.report_snapshot,
                self.shared_counts,
                self.shared_count_observers,
            )
            if defer_report:
                self.pending_report = _PendingReport(
                    step, plan, trace_generations, summary_generations, maps
                )
            else:
                self._queue_report(
                    step, plan, trace_generations, summary_generations, maps
                )

    def _store_pending_summary(
        self,
        summary: torch.Tensor,
        step_end: int,
        dropped: int,
        dropped_summary_intervals: int,
        generations: list[int],
        maps: dict[tuple[int, int], tuple[int, ...]],
        dropped_trace_details: list[dict[str, Any]],
    ) -> None:
        pending = self.pending_summary_metadata
        if pending is not None:
            dropped += pending.dropped
            dropped_summary_intervals += pending.dropped_summary_intervals + 1
            pending_details = pending.dropped_trace_details.copy()
            _coalesce_trace_drop_details(pending_details, dropped_trace_details)
            dropped_trace_details = pending_details
        assert self.pending_summary is not None
        self.pending_summary.copy_(summary)
        self.pending_summary_metadata = _PendingSummary(
            step_end,
            dropped,
            dropped_summary_intervals,
            generations,
            maps,
            dropped_trace_details,
        )

    def _accumulate_pending_summary_drops(
        self, dropped: int, details: list[dict[str, Any]]
    ) -> None:
        pending = self.pending_summary_metadata
        if pending is None:
            self._warn_trace_drops(details)
            return
        pending.dropped += dropped
        _coalesce_trace_drop_details(pending.dropped_trace_details, details)

    def _take_pending_summary(self) -> _PendingSummary | None:
        pending = self.pending_summary_metadata
        self.pending_summary_metadata = None
        return pending

    def _finalize_pending_trace_steps(self) -> None:
        dropped = len(self.pending_trace_steps)
        if not dropped:
            return
        self.pending_trace_steps.clear()
        pending = self.pending_summary_metadata
        if pending is None:
            self.dropped += dropped
        else:
            pending.dropped += dropped

    def _queue_report(
        self,
        step_end: int,
        plan: _ExpertLoadReportPlan,
        trace_generations: list[list[int]],
        summary_generations: list[int],
        maps: dict[tuple[int, int], tuple[int, ...]],
        *,
        payload: torch.Tensor | None = None,
        already_reduced: bool = False,
        rank_counts: torch.Tensor | None = None,
    ) -> None:
        ep_group = self.ep_group
        payload = self.report_snapshot if payload is None else payload
        if not self.config.trace_output_dir and plan.report_summary:
            ep_size = ep_group.world_size if ep_group is not None else 1
            if rank_counts is None:
                rank_counts = self.reporter._aggregate_rank_counts(
                    payload[0], self.reporter.slot_owners, ep_size
                )
            self.reporter._stage_rank_summary(
                rank_counts,
                step_end,
                ep_group,
                [
                    _SummaryLogModel(
                        self.model_role,
                        self.reporter.model_name,
                        0,
                        len(self.reporter.layers),
                    )
                ],
                already_reduced=already_reduced,
            )
            return
        if not already_reduced:
            if self.config.trace_output_dir and plan.report_summary:
                assert self.collective_snapshot is not None
                assert self.collective_rank_counts is not None
                assert self.report_collective is not None
                if payload is not self.collective_snapshot:
                    self.collective_snapshot.copy_(payload)
                local_rank_counts = self.reporter._aggregate_rank_counts(
                    payload[0],
                    self.reporter.slot_owners,
                    ep_group.world_size if ep_group is not None else 1,
                )
                self.collective_rank_counts.copy_(local_rank_counts)
                if not _reduce_to_ep_leader(self.report_collective, ep_group):
                    return
                payload = self.collective_snapshot
                rank_counts = self.collective_rank_counts
            elif not _reduce_to_ep_leader(payload, ep_group):
                return
        if plan.report_summary:
            if rank_counts is None:
                ep_size = ep_group.world_size if ep_group is not None else 1
                rank_counts = self.reporter._aggregate_rank_counts(
                    payload[0], self.reporter.slot_owners, ep_size
                )
            self.reporter._stage_rank_summary(
                rank_counts,
                step_end,
                ep_group,
                [
                    _SummaryLogModel(
                        self.model_role,
                        self.reporter.model_name,
                        0,
                        len(self.reporter.layers),
                    )
                ],
                already_reduced=True,
            )
        if not self.config.trace_output_dir:
            return
        slot = self.current
        admitted = slot is not None and _reserve_export_work()
        effective_plan = _ExpertLoadReportPlan(
            plan.report_summary,
            plan.trace_steps,
            plan.drop_trace or not admitted,
        )
        next_pending_trace_steps = self.pending_trace_steps.copy()
        self.dropped += _advance_trace_window(next_pending_trace_steps, effective_plan)
        dropped_trace_details = (
            _trace_drop_details(
                self.reporter.layers,
                plan.trace_steps,
                trace_generations,
                "writer_backpressure",
            )
            if effective_plan.drop_trace
            else []
        )
        if not admitted:
            self.pending_trace_steps = next_pending_trace_steps
            if plan.report_summary:
                self._store_pending_summary(
                    payload[0],
                    step_end,
                    self.dropped,
                    0,
                    summary_generations,
                    maps,
                    dropped_trace_details,
                )
            else:
                self._accumulate_pending_summary_drops(
                    self.dropped, dropped_trace_details
                )
            self.dropped = 0
            return

        assert slot is not None
        try:
            pending = self._take_pending_summary()
            slot.device.copy_(payload)
            if pending is not None and not plan.report_summary:
                slot.device[0].copy_(self.pending_summary)
            slot.step_end = (
                step_end if plan.report_summary or pending is None else pending.step_end
            )
            slot.dropped = self.dropped + (pending.dropped if pending else 0)
            self.dropped = 0
            slot.dropped_summary_intervals = (
                pending.dropped_summary_intervals + int(plan.report_summary)
                if pending
                else 0
            )
            slot.report_summary = plan.report_summary or pending is not None
            slot.iterations = (
                list(plan.trace_steps) if not effective_plan.drop_trace else []
            )
            slot.generations = (
                trace_generations if not effective_plan.drop_trace else []
            )
            slot.summary_generations = (
                summary_generations
                if plan.report_summary or pending is None
                else pending.generations
            )
            slot.maps = (
                maps if plan.report_summary or pending is None else pending.maps | maps
            )
            slot.dropped_trace_details = (
                pending.dropped_trace_details if pending else []
            )
            _coalesce_trace_drop_details(
                slot.dropped_trace_details, dropped_trace_details
            )
        except BaseException:
            _release_export_work()
            raise
        self.pending_trace_steps = next_pending_trace_steps
        self._flush_reserved(slot)

    @staticmethod
    def _warn_trace_drops(details: list[dict[str, Any]]) -> None:
        if details:
            logger.warning(
                "Dropping expert-load trace details without an available writer "
                "slot: %s",
                details,
            )

    def _flush(self, slot: _ExportSlot) -> bool:
        if not _reserve_export_work():
            dropped_trace_details = _trace_drop_details(
                self.reporter.layers,
                slot.iterations,
                slot.generations,
                "writer_backpressure",
            )
            if slot.report_summary:
                self._store_pending_summary(
                    slot.device[0],
                    slot.step_end,
                    slot.dropped,
                    slot.dropped_summary_intervals,
                    slot.summary_generations,
                    slot.maps,
                    slot.dropped_trace_details + dropped_trace_details,
                )
            else:
                self._warn_trace_drops(
                    slot.dropped_trace_details + dropped_trace_details
                )
            self.current = None
            return False
        self._flush_reserved(slot)
        return True

    def _flush_reserved(self, slot: _ExportSlot) -> None:
        assert self.copy_stream is not None
        try:
            slot.ready.record()
            size = 1 + len(slot.iterations)
            from vllm.v1.worker.gpu.async_utils import stream

            current_stream = torch.accelerator.current_stream(self.device)
            with stream(self.copy_stream, current_stream):
                self.copy_stream.wait_event(slot.ready)
                slot.host[:size].copy_(slot.device[:size], non_blocking=True)
                slot.copied.record()
        except BaseException:
            _release_export_work()
            raise
        slot.future = _submit_reserved_export(_write_export_slot, self.reporter, slot)
        self.current = None

    @contextmanager
    def record(
        self, num_tokens: int, *, history_step: int | None = None
    ) -> Generator[None, None, None]:
        """Bound collection to a real model forward, outside graph capture."""
        if not self.active or num_tokens == 0:
            yield
            return
        self.begin(num_tokens)
        self._set_recording(True)
        try:
            yield
        except BaseException:
            self.num_valid_tokens.zero_()
            self.counts.zero_()
            self._set_recording(False)
            raise
        self.end(
            clear_shared=self.shared_load_buffer is not None,
            history_step=history_step,
        )
        self._set_recording(False)

    def _wait_for_writers(self, deadline: float | None) -> bool:
        for slot in self.slots:
            future = slot.future
            if future is None:
                continue
            timeout = None if deadline is None else max(0.0, deadline - monotonic())
            try:
                future.result(timeout=timeout)
            except FutureTimeoutError:
                if future.done():
                    future.result()
                logger.warning(
                    "Timed out waiting for expert-load writer during shutdown; "
                    "remaining exports may be lost when the process exits."
                )
                return False
        return True

    @torch.inference_mode()
    def close(
        self,
        *,
        wait: bool = True,
        wait_timeout: float | None = None,
        wait_for_summaries: bool = True,
    ) -> None:
        if self.closed:
            return
        deadline = (
            monotonic() + max(0.0, wait_timeout)
            if wait and wait_timeout is not None
            else None
        )
        self.active = False
        self._set_recording(False)
        try:
            self._finalize_pending_trace_steps()
            writers_drained = not wait or self._wait_for_writers(deadline)
            self._acquire()
            pending = self.pending_summary_metadata
            if pending is not None and self.current is not None:
                assert self.pending_summary is not None
                slot = self.current
                slot.device[0].copy_(self.pending_summary)
                slot.step_end = pending.step_end
                slot.dropped = pending.dropped
                slot.dropped_summary_intervals = pending.dropped_summary_intervals
                slot.report_summary = True
                slot.iterations = []
                slot.generations = []
                slot.summary_generations = pending.generations
                slot.maps = pending.maps
                slot.dropped_trace_details = pending.dropped_trace_details
                self._take_pending_summary()
                self._flush(slot)
            elif pending is not None:
                logger.warning(
                    "Dropping pending expert-load summary during tracker close "
                    "because no export slot was available."
                )
                self._take_pending_summary()
            if wait and writers_drained:
                self._wait_for_writers(deadline)
            if self.pending_summary_metadata is not None:
                logger.warning(
                    "Dropping pending expert-load summary during tracker close "
                    "because no export slot was available."
                )
                self._take_pending_summary()
            if wait and wait_for_summaries:
                self.reporter.wait_for_summaries(deadline)
        finally:
            for router, previous, installed in self.router_stats_bindings:
                if router.expert_load_stats is installed:
                    router.expert_load_stats = previous
            self.router_stats_bindings.clear()
            for module, previous, installed in self.mega_moe_stats_bindings:
                if module.expert_load_stats_fn is installed:
                    module.expert_load_stats_fn = previous
            self.mega_moe_stats_bindings.clear()
            self.closed = True


class ExpertLoadStatsGroup:
    """Coordinate target and draft reporters for one model-runner step."""

    def __init__(self, trackers: list[ExpertLoadStats]):
        self.trackers = trackers
        trackers_by_group: dict[int, list[ExpertLoadStats]] = {}
        for tracker in trackers:
            ep_group = tracker.ep_group
            device_group = getattr(ep_group, "device_group", None)
            group_key = id(device_group if device_group is not None else ep_group)
            trackers_by_group.setdefault(group_key, []).append(tracker)

        self.report_groups: list[_ExpertLoadStatsReportGroup] = []
        for group_trackers in trackers_by_group.values():
            payload = None
            layer_slices = []
            summary_payload = None
            summary_slices = []
            collective_payload = None
            if len(group_trackers) == 1:
                tracker = group_trackers[0]
                tracker._enable_private_trace_collective(
                    tracker.ep_group.world_size if tracker.ep_group is not None else 1
                )
            if len(group_trackers) > 1:
                for tracker in group_trackers:
                    if tracker._report_snapshot is None:
                        tracker.report_snapshot = torch.zeros(
                            tracker.report_shape,
                            dtype=torch.int64,
                            device=tracker.device,
                        )
                    elif tracker.report_collective is not None:
                        tracker.report_snapshot = torch.zeros_like(
                            tracker.report_snapshot
                        )
                        tracker.report_collective = None
                        tracker.collective_snapshot = None
                        tracker.collective_rank_counts = None
                shapes = [tracker.report_snapshot.shape for tracker in group_trackers]
                assert all(shape[0] == shapes[0][0] for shape in shapes)
                layer_start = 0
                summary_start = 0
                for shape in shapes:
                    layer_end = layer_start + shape[1]
                    layer_slices.append((layer_start, layer_end, shape[2]))
                    summary_end = summary_start + shape[1]
                    summary_slices.append((summary_start, summary_end))
                    layer_start = layer_end
                    summary_start = summary_end
                trace_enabled = any(
                    tracker.config.trace_output_dir for tracker in group_trackers
                )
                ep_group = group_trackers[0].ep_group
                ep_size = ep_group.world_size if ep_group is not None else 1
                if trace_enabled:
                    physical_shape = (
                        shapes[0][0],
                        layer_start,
                        max(shape[2] for shape in shapes),
                    )
                    physical_size = math.prod(physical_shape)
                    collective_payload = torch.zeros(
                        physical_size + summary_start * ep_size,
                        dtype=torch.int64,
                        device=group_trackers[0].device,
                    )
                    payload = collective_payload[:physical_size].view(physical_shape)
                    summary_payload = collective_payload[physical_size:].view(
                        summary_start, ep_size
                    )
                else:
                    summary_payload = torch.zeros(
                        (summary_start, ep_size),
                        dtype=torch.int64,
                        device=group_trackers[0].device,
                    )
                    collective_payload = summary_payload.view(-1)
            self.report_groups.append(
                _ExpertLoadStatsReportGroup(
                    group_trackers,
                    layer_slices,
                    payload,
                    summary_slices,
                    summary_payload,
                    collective_payload,
                )
            )

    @property
    def active(self) -> bool:
        return bool(self.trackers) and all(tracker.active for tracker in self.trackers)

    @active.setter
    def active(self, enabled: bool) -> None:
        for tracker in self.trackers:
            if not enabled:
                tracker._set_recording(False)
            tracker.active = enabled

    @property
    def recording_enabled(self) -> bool:
        return any(tracker.recording_enabled for tracker in self.trackers)

    def begin_step(
        self,
        num_tokens: int,
        *,
        is_dummy: bool = False,
        report_step: int | None = None,
    ) -> None:
        for tracker in self.trackers:
            tracker.begin_step(num_tokens, is_dummy=is_dummy, report_step=report_step)

    def set_valid_tokens(self, num_tokens: int) -> None:
        for tracker in self.trackers:
            tracker.set_valid_tokens(num_tokens)

    def finish_step(
        self,
        *,
        clear_shared: bool = False,
        history_step: int | None = None,
        defer_report: bool = False,
    ) -> None:
        if len(self.trackers) == 1:
            self.trackers[0].finish_step(
                clear_shared=clear_shared,
                history_step=history_step,
                defer_report=defer_report,
            )
            return
        for tracker in self.trackers:
            tracker.finish_step(
                clear_shared=clear_shared,
                history_step=history_step,
                defer_report=True,
            )
        if not defer_report:
            self.flush_pending_reports()

    @staticmethod
    def _pack_summary_payload(
        report_group: _ExpertLoadStatsReportGroup,
    ) -> torch.Tensor:
        summary_payload = report_group.summary_payload
        assert summary_payload is not None
        summary_payload.zero_()
        trackers = report_group.trackers
        ep_group = trackers[0].ep_group
        ep_size = ep_group.world_size if ep_group is not None else 1
        for tracker, (start, end) in zip(trackers, report_group.summary_slices):
            rank_counts = tracker.reporter._aggregate_rank_counts(
                tracker.report_snapshot[0], tracker.reporter.slot_owners, ep_size
            )
            summary_payload[start:end].copy_(rank_counts)
        return summary_payload

    def flush_pending_reports(self) -> None:
        for report_group in self.report_groups:
            trackers = report_group.trackers
            pending = [tracker.pending_report for tracker in trackers]
            if not any(report is not None for report in pending):
                continue
            if any(report is None for report in pending):
                raise RuntimeError(
                    "Expert-load model roles have diverged reporting steps"
                )
            if len(trackers) == 1:
                tracker = trackers[0]
                report = pending[0]
                assert report is not None
                tracker._queue_report(
                    report.step_end,
                    report.plan,
                    report.trace_generations,
                    report.summary_generations,
                    report.maps,
                )
                tracker.pending_report = None
                continue
            payload = report_group.payload
            if payload is not None:
                payload.zero_()
                for tracker, (layer_start, layer_end, experts) in zip(
                    trackers, report_group.layer_slices
                ):
                    payload[:, layer_start:layer_end, :experts].copy_(
                        tracker.report_snapshot
                    )
            summary_payload = self._pack_summary_payload(report_group)
            assert report_group.collective_payload is not None
            ep_group = trackers[0].ep_group
            is_leader = _reduce_to_ep_leader(report_group.collective_payload, ep_group)
            if is_leader and payload is None:
                for tracker, report, (start, end) in zip(
                    trackers, pending, report_group.summary_slices
                ):
                    assert report is not None
                    tracker.reporter._stage_rank_summary(
                        summary_payload[start:end],
                        report.step_end,
                        ep_group,
                        [
                            _SummaryLogModel(
                                tracker.model_role,
                                tracker.reporter.model_name,
                                0,
                                len(tracker.reporter.layers),
                            )
                        ],
                        already_reduced=True,
                    )
            elif is_leader:
                assert payload is not None
                for index, (tracker, report) in enumerate(zip(trackers, pending)):
                    assert report is not None
                    report_payload = payload
                    if report_group.layer_slices:
                        layer_start, layer_end, experts = report_group.layer_slices[
                            index
                        ]
                        report_payload = payload[:, layer_start:layer_end, :experts]
                    summary_start, summary_end = report_group.summary_slices[index]
                    tracker._queue_report(
                        report.step_end,
                        report.plan,
                        report.trace_generations,
                        report.summary_generations,
                        report.maps,
                        payload=report_payload,
                        already_reduced=True,
                        rank_counts=summary_payload[summary_start:summary_end],
                    )
        for tracker in self.trackers:
            tracker.pending_report = None

    def flush_trace_window(
        self,
        ep_group: GroupCoordinator | None = None,
        *,
        local_only: bool = False,
    ) -> None:
        target_group = getattr(ep_group, "device_group", ep_group)
        for report_group in self.report_groups:
            trackers = report_group.trackers
            group = trackers[0].ep_group
            device_group = getattr(group, "device_group", group)
            if ep_group is not None and device_group is not target_group:
                continue
            if local_only and not _can_flush_trace_window_locally(trackers):
                continue
            trace_trackers = [
                tracker
                for tracker in trackers
                if tracker.config.trace_output_dir
                and tracker.shared_trace_history is not None
            ]
            if not trace_trackers:
                continue
            step_ends = {tracker.iteration for tracker in trace_trackers}
            window_sizes = {tracker.config.window_size for tracker in trace_trackers}
            log_intervals = {tracker.config.log_interval for tracker in trace_trackers}
            if len(step_ends) != 1 or len(window_sizes) != 1 or len(log_intervals) != 1:
                logger.warning(
                    "Dropping expert-load trace window before Elastic EP resize "
                    "because model roles have diverged report clocks."
                )
                continue
            step_end = next(iter(step_ends))
            steps = _trace_flush_steps(
                step_end,
                trace_trackers[0].config,
                max(tracker.first_trace_step for tracker in trace_trackers),
            )
            if not steps:
                continue

            trace_generations_by_tracker: dict[int, list[list[int]]] = {}
            for tracker in trackers:
                tracker.report_snapshot.zero_()
                if tracker not in trace_trackers:
                    continue
                generations_for_steps = []
                assert tracker.trace_history is not None
                for step in steps:
                    generations = tracker.trace_step_generations.get(step)
                    if generations is None:
                        raise RuntimeError(
                            "Missing expert-load map generation for trace step"
                        )
                    generations_for_steps.append(generations)
                _copy_trace_rows(
                    tracker.report_snapshot,
                    tracker.trace_history,
                    _trace_rows_for_steps(tracker.trace_step_to_row, steps),
                )
                _filter_unowned_shared_counts(
                    tracker.report_snapshot,
                    tracker.shared_counts,
                    tracker.shared_count_observers,
                )
                trace_generations_by_tracker[id(tracker)] = generations_for_steps

            payload = report_group.payload
            if payload is not None:
                payload.zero_()
                for tracker, (layer_start, layer_end, experts) in zip(
                    trackers, report_group.layer_slices
                ):
                    payload[:, layer_start:layer_end, :experts].copy_(
                        tracker.report_snapshot
                    )
            else:
                payload = trackers[0].report_snapshot
            try:
                is_leader = _reduce_to_ep_leader(payload, trackers[0].ep_group)
            except Exception as exc:
                logger.warning(
                    "Dropping expert-load trace window before Elastic EP resize "
                    "because the old EP group could not complete its final "
                    "reduction: %s",
                    exc,
                )
                is_leader = False
            if is_leader:
                for index, tracker in enumerate(trackers):
                    if tracker not in trace_trackers:
                        continue
                    report_payload = payload
                    if report_group.layer_slices:
                        layer_start, layer_end, experts = report_group.layer_slices[
                            index
                        ]
                        report_payload = payload[:, layer_start:layer_end, :experts]
                    trace_generations = trace_generations_by_tracker[id(tracker)]
                    summary_generations = tracker._current_map_generations()
                    maps = tracker._capture_maps(trace_generations, summary_generations)
                    discarded_steps = tracker.pending_trace_steps.difference(steps)
                    tracker.dropped += len(discarded_steps)
                    tracker.pending_trace_steps.difference_update(discarded_steps)
                    tracker._acquire()
                    tracker._queue_report(
                        steps[-1],
                        _ExpertLoadReportPlan(False, steps, False),
                        trace_generations,
                        summary_generations,
                        maps,
                        payload=report_payload,
                        already_reduced=True,
                    )
            for tracker in trace_trackers:
                tracker._finalize_pending_trace_steps()
                tracker.trace_step_to_row.clear()
                tracker.trace_step_generations.clear()

    def abort_step(self) -> None:
        for tracker in self.trackers:
            tracker.abort_step()

    def discard_step(self) -> None:
        for tracker in self.trackers:
            tracker.discard_step()

    def reset_trace_window(
        self, resume_iterations: Sequence[int] | None = None
    ) -> None:
        if resume_iterations is not None:
            assert len(resume_iterations) == len(self.trackers)
        for index, tracker in enumerate(self.trackers):
            resume_iteration = (
                resume_iterations[index] if resume_iterations is not None else None
            )
            tracker.reset_trace_window(resume_iteration)

    def warmup(self) -> None:
        for tracker in self.trackers:
            tracker.warmup()

    def close(
        self,
        *,
        wait_timeout: float | None = None,
        wait_for_summaries: bool = True,
    ) -> None:
        # Target and draft share one shutdown budget.
        deadline = (
            monotonic() + max(0.0, wait_timeout) if wait_timeout is not None else None
        )
        for tracker in self.trackers:
            remaining = None if deadline is None else max(0.0, deadline - monotonic())
            tracker.close(wait_timeout=remaining, wait_for_summaries=wait_for_summaries)


def _can_flush_trace_window_locally(trackers: Sequence[ExpertLoadStats]) -> bool:
    return all(
        tracker.vllm_config is not None
        and tracker.vllm_config.parallel_config.data_parallel_size == 1
        and getattr(tracker.ep_group, "world_size", 1) == 1
        for tracker in trackers
    )
