# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.expert_load import (
    ExpertLoadStatsConfig,
    resolve_expert_load_stats_mode,
)
from vllm.distributed import get_ep_group, get_pp_group, get_tp_group
from vllm.distributed.expert_load import (
    ExpertLoadLayer,
    ExpertLoadState,
    copy_expert_load_trace_window,
    finish_expert_load_iteration,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import triton

logger = init_logger(__name__)

_EXPORT_WORK_LIMIT = 2
_EXPORT_WORK_LOCK = Lock()
_EXPORT_WORK_IN_FLIGHT = 0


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


def _submit_reserved_export(
    fn: Callable[[Any], None], slot: _ExportSlot
) -> Future[None]:
    global _EXPORT_WORK_IN_FLIGHT
    try:
        future = _EXPORT_EXECUTOR.submit(fn, slot)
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


def _trace_window_steps(step: int, window_size: int) -> list[int]:
    return list(range(max(1, step - window_size + 1), step + 1))


def _trace_flush_steps(step_end: int, config: ExpertLoadStatsConfig) -> tuple[int, ...]:
    completed_report = step_end - step_end % config.log_interval
    next_report = completed_report + config.log_interval
    first_sample = max(
        1,
        completed_report + 1,
        next_report - config.window_size + 1,
    )
    return tuple(range(first_sample, step_end + 1))


def _trace_history_rows(
    history_step: int, step_end: int, trace_steps: Sequence[int], history_size: int
) -> list[int]:
    return [
        (history_step - (step_end - sample_step)) % history_size
        for sample_step in trace_steps
    ]


def _trace_rows_for_steps(
    step_to_row: dict[int, int], trace_steps: Sequence[int]
) -> list[int | None]:
    return [step_to_row.get(step) for step in trace_steps]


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
        if destination[1].shape == history[0].shape:
            num_values = history[0].numel()
            copy_expert_load_trace_window[(triton.cdiv(len(rows) * num_values, 256),)](
                history,
                destination[1],
                len(rows),
                start_row,
                num_values,
                history.shape[0],
                256,
            )
        else:
            first_rows = min(len(rows), history.shape[0] - start_row)
            destination[1 : 1 + first_rows, :, : history.shape[2]].copy_(
                history[start_row : start_row + first_rows], non_blocking=True
            )
            remaining_rows = len(rows) - first_rows
            if remaining_rows:
                destination[
                    1 + first_rows : 1 + len(rows), :, : history.shape[2]
                ].copy_(history[:remaining_rows], non_blocking=True)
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
    step: int, config: ExpertLoadStatsConfig, trace_slot_available: bool
) -> _ExpertLoadReportPlan | None:
    if step % config.log_interval:
        return None
    trace_steps = tuple(
        _trace_window_steps(step, config.window_size) if config.trace_output_dir else ()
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


def _expert_load_layer_state(module: Any) -> Any:
    router_state = getattr(getattr(module, "router", None), "eplb_state", None)
    if router_state is not None:
        return router_state
    return getattr(module, "eplb_state", None)


def _expert_load_trace_buffer(module: Any) -> torch.Tensor | None:
    layer_state = _expert_load_layer_state(module)
    if layer_state is None:
        return None
    buffer = getattr(layer_state, "expert_load_window_buffer", None)
    return (
        buffer
        if buffer is not None
        else getattr(layer_state, "expert_load_window", None)
    )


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


def _compute_legacy_eplb_load_stats(
    num_tokens_per_rank: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    avg_tokens = num_tokens_per_rank.mean(dim=1).sum()
    max_tokens = num_tokens_per_rank.max(dim=1).values.sum()
    return avg_tokens, max_tokens


class ExpertLoadReporter:
    """CPU-only JSONL writer, called serially after an export event completes."""

    def __init__(
        self,
        config: ExpertLoadStatsConfig,
        layers: list[int],
        num_experts: int,
        ranks: dict[str, int],
        expert_counts: list[int] | None = None,
        model_role: str = "target",
        slot_owners: list[np.ndarray] | None = None,
        backend: str | None = None,
        ep_group_size: int | None = None,
        model_name: str = "unknown",
    ):
        self.config = config
        self.layers = layers
        self.expert_counts = expert_counts or [num_experts] * len(layers)
        self.slot_owners = slot_owners or []
        self.backend = backend
        self.model_role = model_role
        self.model_name = model_name
        self.labels = {
            "model_role": model_role,
            "expert_identity": "physical",
            **ranks,
        }
        if backend is not None:
            self.labels["backend"] = backend
        if ep_group_size is not None:
            self.labels["ep_group_size"] = ep_group_size
        self.counts = np.zeros((len(layers), num_experts), dtype=np.int64)
        self.dropped = 0
        self.export_errors = 0
        self.path: Path | None = None
        self.written_maps: set[tuple[int, int]] = set()
        self.dropped_map_rows = 0
        if config.trace_output_dir:
            rank_suffix = "-".join(f"{key}{value}" for key, value in ranks.items())
            self.path = Path(config.trace_output_dir) / (
                f"expert-load-{rank_suffix}-{uuid4().hex}.jsonl"
            )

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
        sample_window = (
            {"step_begin": iterations[0], "step_end": iterations[-1]}
            if iterations
            else None
        )
        for trace_idx, (iteration, trace) in enumerate(zip(iterations, traces)):
            generations = trace_generations[trace_idx]
            for index, (layer, counts) in enumerate(zip(self.layers, trace)):
                generation = generations[index]
                self._append_map_record(records, index, layer, generation, maps)
                if (index, generation) not in maps:
                    self.dropped_map_rows += 1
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
                self._append_map_record(records, index, layer, generation, maps)
                counts = counts[: self.expert_counts[index]]
                has_map = (index, generation) in maps
                if self.path is not None and not has_map:
                    self.dropped_map_rows += 1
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
                    "dropped_map_rows": self.dropped_map_rows,
                }
                if has_map or self.path is None:
                    record["counts"] = counts.tolist()
                records.append(record)
            self.counts.fill(0)
            self.dropped = 0
            self.dropped_map_rows = 0
        return records

    def _append_map_record(
        self,
        records: list[dict[str, Any]],
        index: int,
        layer: int,
        generation: int,
        maps: dict[tuple[int, int], tuple[int, ...]],
    ) -> None:
        key = (index, generation)
        if self.path is None or key in self.written_maps:
            return
        mapping = maps.get(key)
        if mapping is not None and not any(
            record.get("event") == "vllm.expert_load.physical_to_logical_map"
            and record.get("layer") == layer
            and record.get("map_generation") == generation
            for record in records
        ):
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

    def write(
        self,
        records: list[dict[str, Any]],
        destination_rank_counts: np.ndarray | None = None,
    ) -> None:
        if self.path is not None and not self.export_errors:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as output:
                    for record in records:
                        output.write(json.dumps(record, separators=(",", ":")) + "\n")
                self.written_maps.update(
                    (self.layers.index(record["layer"]), record["map_generation"])
                    for record in records
                    if record["event"] == "vllm.expert_load.physical_to_logical_map"
                )
            except OSError:
                self.export_errors += 1
                logger.exception(
                    "Expert-load JSONL export disabled after a write error; "
                    "serving and summary logging will continue."
                )
        summaries = [r for r in records if r["event"] == "vllm.expert_load"]
        if summaries:
            if destination_rank_counts is None:
                ratios = [r["mean"] / r["max"] if r["max"] else 0.0 for r in summaries]
                balancedness = (min(ratios), sum(ratios) / len(ratios), max(ratios))
            else:
                balancedness = _balancedness_range(destination_rank_counts)
            health = []
            coalesced = summaries[0]["dropped_summary_intervals"]
            if coalesced:
                health.append(f"{coalesced} coalesced summary intervals")
            dropped_traces = summaries[0]["dropped_trace_iterations"]
            if dropped_traces:
                health.append(f"{dropped_traces} dropped trace iterations")
            health_suffix = f" ({', '.join(health)})" if health else ""
            logger.info(
                "Expert balancedness [%s:%s] step=%d min/mean/max=%.4f/%.4f/%.4f%s",
                self.model_role,
                self.model_name,
                summaries[0]["step_end"],
                *balancedness,
                health_suffix,
            )


@dataclass
class _ExportSlot:
    device: torch.Tensor
    host: torch.Tensor
    ready: torch.cuda.Event
    copied: torch.cuda.Event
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


@dataclass
class _ExpertLoadStatsReportGroup:
    trackers: list[ExpertLoadStats]
    layer_slices: list[tuple[int, int, int]]
    payload: torch.Tensor | None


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
    def create_state_owner(
        vllm_config: VllmConfig, device: torch.device
    ) -> ExpertLoadState | None:
        parallel = vllm_config.parallel_config
        stats_config = vllm_config.expert_load_stats_config
        mode = resolve_expert_load_stats_mode(
            stats_config, parallel.eplb_config.log_balancedness
        )
        if getattr(parallel, "enable_fault_tolerance", False) and mode == "explicit":
            raise ValueError(
                "Expert-load reporting is not supported with fault tolerance"
            )
        if not parallel.enable_eplb:
            return None
        trace_window_size = (
            stats_config.window_size
            if mode != "disabled"
            and stats_config is not None
            and stats_config.trace_output_dir
            else 0
        )
        policy_window_size = parallel.eplb_config.window_size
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
            raise RuntimeError(
                f"EP ranks disagree whether to register {model_role} expert-load stats"
            )
        return attempts.item() == ep_group.world_size

    @staticmethod
    def agree_registration_result(
        stats: ExpertLoadStats | None,
        error: ValueError | None,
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
            raise RuntimeError(
                f"EP ranks disagree whether {model_role} expert-load stats "
                "registered successfully"
            )
        return stats

    @staticmethod
    def _optional_registration_signature(model: torch.nn.Module) -> tuple[Any, ...]:
        def shape(value: Any) -> tuple[int, ...] | None:
            value_shape = getattr(value, "shape", None)
            return tuple(value_shape) if value_shape is not None else None

        def dtype(value: Any) -> str | None:
            value_dtype = getattr(value, "dtype", None)
            return str(value_dtype) if value_dtype is not None else None

        module_types = tuple(
            (type(module).__module__, type(module).__qualname__)
            for module in model.modules()
            if getattr(module, "moe_config", None) is not None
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

        for module in model.modules():
            moe_config = getattr(module, "moe_config", None)
            if moe_config is None:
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
            owner_tensor = getattr(layer_state, "physical_slot_owners", None)
            shared_view = getattr(layer_state, "expert_load_view", None)
            load_buffer = getattr(layer_state, "expert_load_buffer", None)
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
            if owner_tensor is not None:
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
                    getattr(moe_config, "num_logical_experts", None),
                    getattr(moe_config, "num_experts", None),
                    getattr(moe_config, "sp_size", None),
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
                    shape(owner_tensor),
                    dtype(owner_tensor),
                )
            )
        return module_types, tuple(signature)

    @classmethod
    def agree_registration_layout(
        cls, model: torch.nn.Module | None, model_role: str
    ) -> None:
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
            raise RuntimeError(
                f"EP ranks have different {model_role} expert-load registration layouts"
            )

    @classmethod
    def create_optional(
        cls,
        vllm_config: VllmConfig,
        model: torch.nn.Module | None,
        device: torch.device,
        *,
        attempted: bool,
        enabled: bool,
        model_role: str,
        load_state_owner: ExpertLoadState | None = None,
    ) -> ExpertLoadStats | None:
        if not enabled or not vllm_config.parallel_config.enable_expert_parallel:
            return None
        if cls._skip_fault_tolerance_reporting(vllm_config):
            return None
        if not cls.agree_optional_registration_attempt(attempted, device, model_role):
            return None
        cls.agree_registration_layout(model, model_role)
        stats = None
        error = None
        try:
            stats = cls.create(
                vllm_config,
                model,
                device,
                model_role=model_role,
                load_state_owner=load_state_owner,
                _registration_layout_agreed=True,
            )
        except ValueError as exc:
            error = exc
        return cls.agree_registration_result(stats, error, device, model_role)

    @classmethod
    def create(
        cls,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        device: torch.device,
        *,
        model_role: str = "target",
        load_state_owner: ExpertLoadState | None = None,
        _registration_layout_agreed: bool = False,
    ) -> ExpertLoadStats | None:
        stats_config = vllm_config.expert_load_stats_config
        if stats_config is not None and not stats_config.enabled:
            return None
        if cls._skip_fault_tolerance_reporting(vllm_config):
            return None
        legacy = vllm_config.parallel_config.eplb_config
        mode = resolve_expert_load_stats_mode(
            vllm_config.expert_load_stats_config, legacy.log_balancedness
        )
        coordinate_target = (
            model_role == "target"
            and mode != "disabled"
            and vllm_config.parallel_config.enable_expert_parallel
            and not _registration_layout_agreed
        )
        if not coordinate_target:
            return cls._create(
                vllm_config,
                model,
                device,
                model_role=model_role,
                load_state_owner=load_state_owner,
                _registration_layout_agreed=_registration_layout_agreed,
            )

        cls.agree_registration_layout(model, model_role)
        stats = None
        error = None
        try:
            stats = cls._create(
                vllm_config,
                model,
                device,
                model_role=model_role,
                load_state_owner=load_state_owner,
                _registration_layout_agreed=True,
            )
        except ValueError as exc:
            error = exc
        return cls.agree_registration_result(
            stats,
            error,
            device,
            model_role,
            required=mode == "explicit",
        )

    @staticmethod
    def _skip_fault_tolerance_reporting(vllm_config: VllmConfig) -> bool:
        parallel = vllm_config.parallel_config
        if not getattr(parallel, "enable_fault_tolerance", False):
            return False
        mode = resolve_expert_load_stats_mode(
            vllm_config.expert_load_stats_config,
            parallel.eplb_config.log_balancedness,
        )
        if mode == "explicit":
            raise ValueError(
                "Expert-load reporting is not supported with fault tolerance"
            )
        if mode == "legacy":
            logger.warning_once(
                "Legacy expert-load reporting is unsupported with fault tolerance "
                "and will be skipped."
            )
        return True

    @classmethod
    def _create(
        cls,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        device: torch.device,
        *,
        model_role: str = "target",
        load_state_owner: ExpertLoadState | None = None,
        _registration_layout_agreed: bool = False,
    ) -> ExpertLoadStats | None:
        stats_config = vllm_config.expert_load_stats_config
        if stats_config is not None and not stats_config.enabled:
            return None
        legacy = vllm_config.parallel_config.eplb_config
        mode = resolve_expert_load_stats_mode(stats_config, legacy.log_balancedness)
        if mode == "disabled":
            return None
        unsupported_reason = cls.validate(vllm_config)
        if unsupported_reason is not None:
            if mode == "explicit":
                raise ValueError(unsupported_reason)
            logger.warning_once(
                "Legacy expert balancedness reporting is unsupported here and will "
                "be skipped: %s",
                unsupported_reason,
            )
            return None
        config = stats_config or ExpertLoadStatsConfig(
            enabled=True, log_interval=legacy.log_balancedness_interval
        )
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
        for module in model.modules():
            if isinstance(module, DeepGemmMegaMoEExperts):
                if vllm_config.parallel_config.tensor_parallel_size != 1:
                    reason = "MegaMoE expert-load stats currently require TP=1"
                    if mode == "explicit":
                        raise ValueError(reason)
                    logger.warning_once(
                        "Legacy expert balancedness reporting is unsupported here "
                        "and will be skipped: %s",
                        reason,
                    )
                    return None
                layer_state = _expert_load_layer_state(module)
                if vllm_config.parallel_config.enable_eplb and (
                    layer_state is None or layer_state.expert_load_view is None
                ):
                    reason = "MegaMoE expert-load stats require active EPLB state"
                    if mode == "explicit":
                        raise ValueError(reason)
                    logger.warning_once(
                        "Legacy expert balancedness reporting is unsupported here "
                        "and will be skipped: %s",
                        reason,
                    )
                    return None
                modules.append(module)
                continue
            if isinstance(module, RoutedExpertsCaptureSource):
                reason = "Expert-load stats do not support custom MoE routers"
                if mode == "explicit":
                    raise ValueError(reason)
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            if not isinstance(module, MoERunner):
                continue
            if module._quant_method.is_monolithic or not isinstance(
                module.router, BaseRouter
            ):
                reason = (
                    "Expert-load stats require a non-monolithic BaseRouter MoE backend"
                )
                if mode == "explicit":
                    raise ValueError(reason)
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            if module.moe_config.sp_size not in (
                1,
                vllm_config.parallel_config.tensor_parallel_size,
            ):
                reason = "Unsupported expert-load sequence-parallel topology"
                if mode == "explicit":
                    raise ValueError(reason)
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            modules.append(module)
        layers = [module.layer_id for module in modules]
        if len(layers) != len(set(layers)):
            raise ValueError("Expert-load stats require unique target MoE layer IDs")
        if not modules:
            if mode == "explicit":
                parallel = vllm_config.parallel_config
                if (
                    parallel.pipeline_parallel_size == 1
                    or parallel.is_moe_model is not True
                ):
                    raise ValueError("Expert-load stats require a MoE target model")
                return None
            logger.warning_once(
                "Legacy expert balancedness reporting requires a MoE target model; "
                "reporting will be skipped."
            )
            return None
        tp_rank = get_tp_group().rank_in_group

        shared_counts = [
            getattr(_expert_load_layer_state(module), "expert_load_view", None)
            for module in modules
        ]
        shared_trace_windows = [_expert_load_trace_buffer(module) for module in modules]
        shared_load_buffer = None
        shared_trace_history = None
        if any(shared is not None for shared in shared_counts):
            layer_states = [_expert_load_layer_state(module) for module in modules]
            shared_buffers = [
                getattr(layer_state, "expert_load_buffer", None)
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
                    reason = (
                        "Expert-load trace window exceeds the retained EPLB load window"
                    )
                    if mode == "explicit":
                        raise ValueError(reason)
                    logger.warning_once("%s; legacy reporting will be skipped.", reason)
                    return None
            ordered = sorted(
                zip(valid_layer_indices, modules, shared_counts),
                key=lambda item: item[0],
            )
            modules = [module for _, module, _ in ordered]
            shared_counts = [shared for _, _, shared in ordered]
            layers = [module.layer_id for module in modules]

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
                and not (
                    isinstance(module, DeepGemmMegaMoEExperts)
                    and not vllm_config.parallel_config.enable_eplb
                )
            ):
                reason = "EPLB did not expose its physical load view"
                if mode == "explicit":
                    raise ValueError(f"Expert-load stats require {reason.lower()}")
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            if shared is not None:
                global_to_physical = None
            elif (
                global_to_physical is None
                and getattr(module, "expert_placement_strategy", "linear") != "linear"
            ):
                reason = "Cannot resolve the static physical expert map"
                if mode == "explicit":
                    raise ValueError(f"Expert-load stats {reason.lower()}")
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here and "
                    "will be skipped: %s",
                    reason,
                )
                return None
            physical_maps.append(global_to_physical)

        def physical_expert_count(module: Any) -> int:
            layer_state = _expert_load_layer_state(module)
            eplb_view = getattr(layer_state, "expert_load_view", None)
            if eplb_view is not None:
                if vllm_config.parallel_config.enable_elastic_ep:
                    active_window = getattr(layer_state, "expert_load_window", None)
                    assert active_window is not None
                    return active_window.shape[-1]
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
        slot_owners = []
        for module, expert_count, shared in zip(modules, expert_counts, shared_counts):
            layer_state = _expert_load_layer_state(module)
            owner_tensor = (
                getattr(layer_state, "physical_slot_owners", None)
                if shared is not None
                else None
            )
            if shared is not None and owner_tensor is None:
                reason = "EPLB cannot resolve its physical-slot owner map"
                if mode == "explicit":
                    raise ValueError(f"Expert-load stats {reason.lower()}")
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here: %s",
                    reason,
                )
                return None
            if owner_tensor is None and isinstance(module, DeepGemmMegaMoEExperts):
                local_count = module.num_local_experts
                if (
                    local_count * ep_group.world_size != expert_count
                    or module.experts_start_idx != ep_group.rank_in_group * local_count
                ):
                    reason = "MegaMoE expert ranges do not match the EP group"
                    if mode == "explicit":
                        raise ValueError(f"Expert-load stats require {reason.lower()}")
                    logger.warning_once(
                        "Legacy expert balancedness reporting is unsupported here: %s",
                        reason,
                    )
                    return None
                owner_tensor = np.repeat(np.arange(ep_group.world_size), local_count)
            if owner_tensor is None:
                manager = getattr(
                    getattr(module, "routed_experts", None), "expert_map_manager", None
                )
                local_map = getattr(manager, "expert_map", None)
                if manager is None or local_map is None:
                    reason = "Cannot resolve static physical-slot owners"
                    if mode == "explicit":
                        raise ValueError(f"Expert-load stats {reason.lower()}")
                    logger.warning_once(
                        "Legacy expert balancedness reporting is unsupported here: %s",
                        reason,
                    )
                    return None
                physical_to_global = _resolved_static_physical_to_global(manager)
                if physical_to_global.numel() != expert_count:
                    reason = "Resolved physical map cannot be matched to its owner map"
                    if mode == "explicit":
                        raise ValueError(f"Expert-load stats {reason.lower()}")
                    logger.warning_once(
                        "Legacy expert balancedness reporting is unsupported here: %s",
                        reason,
                    )
                    return None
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
                    reason = "Physical slots do not have exactly one resolved owner"
                    if mode == "explicit":
                        raise ValueError(f"Expert-load stats require {reason.lower()}")
                    logger.warning_once(
                        "Legacy expert balancedness reporting is unsupported here: %s",
                        reason,
                    )
                    return None
                owner_tensor = ownership[1] - 1
            owner_size = (
                owner_tensor.numel()
                if isinstance(owner_tensor, torch.Tensor)
                else len(owner_tensor)
            )
            if owner_size < expert_count:
                reason = "Owner map does not cover every physical slot"
                if mode == "explicit":
                    raise ValueError(f"Expert-load stats {reason.lower()}")
                logger.warning_once(
                    "Legacy expert balancedness reporting is unsupported here: %s",
                    reason,
                )
                return None
            if isinstance(owner_tensor, torch.Tensor):
                slot_owners.append(owner_tensor[:expert_count].cpu().numpy())
            else:
                slot_owners.append(np.asarray(owner_tensor[:expert_count]))

        # Keep a tracker on every EP rank for report reduction, but record
        # replicated routing on TP rank zero only. SP routing before dispatch
        # owns a local shard on every TP rank.
        record_load = [
            tp_rank == 0
            or (module.moe_config.sp_size > 1 and not module.do_naive_dispatch_combine)
            for module in modules
        ]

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
            shared_trace_history = model_state.history

        map_states: list[_MapState] = []
        for module, global_to_physical, shared in zip(
            modules, physical_maps, shared_counts
        ):
            layer_state = _expert_load_layer_state(module)
            if shared is not None:
                assert layer_state is not None
                layer_idx = layer_state.moe_layer_idx
                generations = getattr(layer_state, "map_generations", None)
                snapshots = getattr(layer_state, "map_snapshots", None)
                if config.trace_output_dir and (
                    generations is None or snapshots is None or layer_idx is None
                ):
                    reason = "EPLB does not expose physical map generations"
                    if mode == "explicit":
                        raise ValueError(f"Expert-load stats require {reason.lower()}")
                    logger.warning_once(
                        "Legacy expert balancedness reporting is unsupported here: %s",
                        reason,
                    )
                    return None
                if generations is None or snapshots is None or layer_idx is None:
                    map_states.append((None, 0, {}))
                    continue
                map_states.append((generations, layer_idx, snapshots))
                continue
            physical_to_logical = [-1] * expert_counts[len(map_states)]
            if isinstance(module, DeepGemmMegaMoEExperts):
                if module.num_logical_experts > len(physical_to_logical):
                    reason = "MegaMoE logical experts exceed its physical slots"
                    if mode == "explicit":
                        raise ValueError(f"Expert-load stats require {reason.lower()}")
                    logger.warning_once(
                        "Legacy expert balancedness reporting is unsupported here: %s",
                        reason,
                    )
                    return None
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
            mode,
            mode == "legacy" and vllm_config.parallel_config.enable_eplb,
            map_states,
            model_role,
            backend=vllm_config.parallel_config.all2all_backend,
            ep_group_size=ep_group.world_size,
            load_state=load_state,
            eplb_shared_load_buffer=eplb_shared_load_buffer,
            model_name=model_config.model,
        )
        stats.ep_group = ep_group
        stats.model = model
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
                previous_capture = module.capture_fn

                def capture_routed_experts(
                    topk_ids: torch.Tensor,
                    *,
                    previous: Callable[[torch.Tensor], None] | None = previous_capture,
                    counter: ExpertLoadLayer = expert_load_stats,
                ) -> None:
                    if previous is not None:
                        previous(topk_ids)
                    counter.record(topk_ids)

                module.capture_fn = capture_routed_experts
                stats.mega_moe_capture_bindings.append(
                    (module, previous_capture, capture_routed_experts)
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
    def validate(vllm_config: VllmConfig) -> str | None:
        parallel = vllm_config.parallel_config
        if getattr(parallel, "enable_fault_tolerance", False):
            return "Expert-load reporting is not supported with fault tolerance"
        if not current_platform.is_cuda():
            return "Expert-load stats currently require CUDA"
        if not parallel.enable_expert_parallel:
            return "Expert-load stats require expert parallelism"
        if get_ep_group().world_size <= 1:
            return "Expert-load stats require EP size greater than one"
        if parallel.all2all_backend in {"moonep", "passthrough"}:
            return (
                "Expert-load stats require an all2all backend that supports EPLB; "
                f"{parallel.all2all_backend!r} is unsupported"
            )
        if vllm_config.lora_config is not None:
            return "Expert-load stats do not support LoRA"
        if (
            vllm_config.ec_transfer_config is not None
            or vllm_config.cache_config.kv_sharing_fast_prefill
        ):
            return (
                "Expert-load stats do not support EC transfer or KV-sharing "
                "fast prefill"
            )
        if vllm_config.speculative_config is not None and getattr(
            vllm_config.speculative_config, "enable_adaptive_verification", False
        ):
            return "Expert-load stats do not support adaptive verification"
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
        mode: str = "explicit",
        legacy_eplb: bool = False,
        map_states: list[_MapState] | None = None,
        model_role: str = "target",
        backend: str | None = None,
        ep_group_size: int | None = None,
        load_state: ExpertLoadState | None = None,
        eplb_shared_load_buffer: bool = False,
        model_name: str = "unknown",
    ):
        self.config = config
        self.mode = mode
        self.legacy_eplb = legacy_eplb
        self.model_role = model_role
        self.model: torch.nn.Module | None = None
        self.vllm_config: VllmConfig | None = None
        self.device = device
        self.active = False  # Activated only after compilation and startup warmup.
        self.recording_enabled = False
        self.step_pending = False
        self.step_dummy = False
        self.iteration = 0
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
        history_size = (
            shared_trace_history.shape[0]
            if shared_trace_history is not None
            else config.window_size
        )
        self.trace_generations: list[list[int] | None] = [
            None for _ in range(history_size)
        ]
        self.trace_step_to_row: dict[int, int] = {}
        self.trace_step_generations: dict[int, list[int]] = {}
        self.ep_group: GroupCoordinator | None = None
        self.pending_legacy: deque[
            tuple[int, torch.Event, list[tuple[str, str, torch.Tensor]]]
        ] = deque()
        self.counts = (
            shared_load_buffer
            if shared_load_buffer is not None
            else torch.zeros(shape, dtype=torch.int64, device=device)
        )
        self.summary = torch.zeros(shape, dtype=torch.int64, device=device)
        self.shared_counts = shared_counts or [None] * len(layers)
        self.num_valid_tokens = torch.zeros((), dtype=torch.int32, device=device)
        self.record_enabled = torch.zeros((), dtype=torch.bool, device=device)
        self.record_layers: list[ExpertLoadLayer] = []
        self.router_stats_bindings: list[
            tuple[Any, ExpertLoadLayer | None, ExpertLoadLayer]
        ] = []
        self.trace_history = shared_trace_history
        if self.trace_history is None and config.trace_output_dir:
            self.trace_history = torch.zeros(
                (config.window_size, *shape), dtype=torch.int64, device=device
            )
        capacity = config.window_size if config.trace_output_dir else 0
        self.report_snapshot = torch.zeros(
            (capacity + 1, *shape), dtype=torch.int64, device=device
        )
        self.pending_summary = torch.empty(shape, dtype=torch.int64, device=device)
        self.pending_summary_step: int | None = None
        self.pending_summary_dropped = 0
        self.pending_summary_intervals = 0
        self.pending_summary_generations: list[int] = []
        self.pending_summary_maps: dict[tuple[int, int], tuple[int, ...]] = {}
        self.pending_summary_dropped_details: list[dict[str, Any]] = []
        self.pending_report: _PendingReport | None = None
        self.slots = [
            _ExportSlot(
                torch.empty((capacity + 1, *shape), dtype=torch.int64, device=device),
                torch.empty(
                    (capacity + 1, *shape),
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=True,
                ),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )
            for _ in range(2)
        ]
        self.current: _ExportSlot | None = self.slots[0]
        self.copy_stream = torch.cuda.Stream(device=device)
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
        )
        self.mega_moe_capture_bindings: list[
            tuple[
                Any,
                Callable[[torch.Tensor], None] | None,
                Callable[[torch.Tensor], None],
            ]
        ] = []
        self.closed = False
        if self.legacy_eplb:
            logger.info(
                "Legacy EPLB expert-load reporting is owned by ExpertLoadStats."
            )
        else:
            logger.info(
                "Expert-load stats enabled for %d %s MoE layers. "
                "Buffer bytes: %d GPU, %d pinned CPU.",
                len(layers),
                model_role,
                self.counts.nbytes
                + self.summary.nbytes
                + self.report_snapshot.nbytes
                + (
                    self.trace_history.nbytes
                    if self.trace_history is not None
                    and not self.eplb_shared_load_buffer
                    else 0
                )
                + sum(slot.device.nbytes for slot in self.slots),
                sum(slot.host.nbytes for slot in self.slots),
            )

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

    def begin_step(self, num_tokens: int, *, is_dummy: bool = False) -> None:
        if not self.active or self.step_pending:
            return
        self.begin(num_tokens)
        step = self.iteration + 1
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
            needs_sample = self._needs_sample(self.iteration + 1)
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
            )

    def abort_step(self) -> None:
        self.pending_report = None
        if not self.step_pending:
            return
        self.step_pending = False
        self.num_valid_tokens.zero_()
        self._set_recording(False)
        self.counts.zero_()
        for shared in self.shared_counts:
            if shared is not None:
                shared.zero_()

    def reset_trace_window(self) -> None:
        self.trace_step_to_row.clear()
        self.trace_step_generations.clear()
        self.trace_generations = [None] * len(self.trace_generations)
        self.pending_trace_steps.clear()
        self.counts.zero_()
        self.summary.zero_()
        self.num_valid_tokens.zero_()

    def warmup(self) -> None:
        """Compile export kernels before the serving-time JIT guard is enabled."""
        self.num_valid_tokens.zero_()
        self.counts.zero_()
        self.summary.zero_()
        destinations = [None]
        if self.config.trace_output_dir:
            assert self.trace_history is not None
            if self.shared_trace_history is None:
                self.trace_history.zero_()
            if self.load_state is None:
                destinations.append(self.slots[0].device[1])
        clear_counts_values = tuple(
            sorted(
                {
                    self.shared_load_buffer is None
                    or (clear_shared and self.load_state is None)
                    for clear_shared in (False, True)
                }
            )
        )
        for destination in destinations:
            for latest in (False, True):
                for clear_counts in clear_counts_values:
                    finish_expert_load_iteration[
                        (triton.cdiv(self.counts.numel(), 256),)
                    ](
                        self.counts,
                        self.summary,
                        destination,
                        self.counts.numel(),
                        destination is not None,
                        256,
                        LATEST=latest,
                        CLEAR_COUNTS=clear_counts,
                    )
        if self.trace_history is not None:
            _copy_trace_rows(self.slots[0].device, self.trace_history, [0])

    def end(
        self,
        *,
        clear_shared: bool = False,
        history_step: int | None = None,
        defer_report: bool = False,
        is_dummy: bool = False,
    ) -> None:
        self.iteration += 1
        step = self.iteration
        if self.legacy_eplb:
            self.num_valid_tokens.zero_()
            return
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
            return

        owner_history_row = None
        if self.load_state is not None and not self.eplb_shared_load_buffer:
            owner_history_row = self.load_state.commit_step(
                policy_record=False,
                trace_record=trace_sample,
                clear_current=False,
            )

        trace_destination = None
        history_size = 0
        trace_history = self.trace_history
        if trace:
            assert trace_history is not None
            history_size = trace_history.shape[0]
        if trace_sample:
            if self.shared_trace_history is not None:
                history_row = _trace_history_row(
                    history_size, history_step, owner_history_row
                )
            else:
                history_row = (step - 1) % history_size
            if self.load_state is None:
                assert trace_history is not None
                trace_destination = trace_history[history_row]
        trace_write = trace_sample and trace_destination is not None
        finish_expert_load_iteration[(triton.cdiv(self.counts.numel(), 256),)](
            self.counts,
            self.summary,
            trace_destination,
            self.counts.numel(),
            trace_write,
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
        if trace:
            self.trace_step_generations[step] = self.step_map_generations
            first_retained_step = max(1, step - self.config.window_size + 1)
            for sample_step in tuple(self.trace_step_generations):
                if sample_step < first_retained_step:
                    del self.trace_step_generations[sample_step]
        if trace_sample:
            self.trace_generations[history_row] = self.step_map_generations
            if self.shared_trace_history is not None:
                self.trace_step_to_row[step] = history_row
                first_retained_step = max(1, step - self.config.window_size + 1)
                for sample_step in tuple(self.trace_step_to_row):
                    if sample_step < first_retained_step:
                        del self.trace_step_to_row[sample_step]

        if report:
            self._acquire()
            plan = _make_report_plan(
                step, self.config, trace_slot_available=self.current is not None
            )
            assert plan is not None
            shared_trace_rows: list[int | None] = []
            if self.shared_trace_history is not None:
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
            elif trace:
                trace_rows = _trace_history_rows(
                    history_row, step, plan.trace_steps, history_size
                )
                trace_generations = []
                for row in trace_rows:
                    generation = self.trace_generations[row]
                    if generation is None:
                        raise RuntimeError(
                            "Missing expert-load map generation for trace row"
                        )
                    trace_generations.append(generation)
            else:
                trace_rows = []
                trace_generations = []
            summary_generations = self.step_map_generations
            maps = self._capture_maps(trace_generations, summary_generations)
            self.report_snapshot.zero_()
            self.report_snapshot[0].copy_(self.summary)
            self.summary.zero_()
            if trace and plan.trace_steps:
                assert self.trace_history is not None
                if self.shared_trace_history is not None:
                    _copy_trace_rows(
                        self.report_snapshot,
                        self.trace_history,
                        shared_trace_rows,
                    )
                else:
                    start_row = trace_rows[0]
                    num_values = self.counts.numel()
                    copy_expert_load_trace_window[
                        (triton.cdiv(len(plan.trace_steps) * num_values, 256),)
                    ](
                        self.trace_history,
                        self.report_snapshot[1],
                        len(plan.trace_steps),
                        start_row,
                        num_values,
                        history_size,
                        256,
                    )
            if defer_report:
                self.pending_report = _PendingReport(
                    step, plan, trace_generations, summary_generations, maps
                )
            else:
                self._queue_report(
                    step, plan, trace_generations, summary_generations, maps
                )
            self.dropped = 0

    def log_legacy_eplb(self, eplb_state: Any) -> None:
        """Emit EPLB's compatibility metric from the stats-owned logger."""
        self._log_pending_legacy()
        step = eplb_state.expert_rearrangement_step
        interval = eplb_state.parallel_config.eplb_config.log_balancedness_interval
        if step % interval:
            return
        load_passes = eplb_state._sync_load_pass()
        ep_group = self.ep_group
        if ep_group is None or ep_group.rank_in_group != 0:
            return

        in_progress = eplb_state._async_rearrangement_in_progress()
        steps_left = (
            eplb_state.expert_rearrangement_step_interval
            - eplb_state.expert_rearrangement_step
        )
        stats = []
        for load_pass, model_state in zip(
            load_passes, eplb_state.model_states.values()
        ):
            num_tokens_per_rank = (
                load_pass.reshape(load_pass.shape[0], ep_group.world_size, -1)
                .sum(dim=-1)
                .float()
            )
            avg_tokens, max_tokens = _compute_legacy_eplb_load_stats(
                num_tokens_per_rank
            )
            rearrangement_status = (
                "async rearrangement in progress: "
                f"{model_state.num_committed_layers}/"
                f"{model_state.model.num_moe_layers} layers committed"
                if in_progress
                else f"steps until the next rearrangement: {steps_left}"
            )
            tokens = torch.stack([avg_tokens, max_tokens]).to("cpu", non_blocking=True)
            stats.append((model_state.model_name, rearrangement_status, tokens))
        copied = torch.Event()
        copied.record()
        self.pending_legacy.append((step, copied, stats))

    def _log_pending_legacy(self, *, wait: bool = False) -> None:
        while self.pending_legacy:
            step, copied, stats = self.pending_legacy[0]
            if not copied.query():
                if not wait:
                    break
                copied.synchronize()
            self.pending_legacy.popleft()
            for model_name, rearrangement_status, tokens in stats:
                avg_tokens, max_tokens = tokens.tolist()
                balancedness = avg_tokens / max_tokens if max_tokens > 0 else 0.0
                logger.info(
                    "EPLB step: %d for model %s: avg_tokens=%.2f, "
                    "max_tokens=%d, balancedness=%.4f, %s",
                    step,
                    model_name,
                    avg_tokens,
                    max_tokens,
                    balancedness,
                    rearrangement_status,
                )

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
    ) -> None:
        ep_group = self.ep_group
        payload = self.report_snapshot if payload is None else payload
        if not already_reduced and not _reduce_to_ep_leader(payload, ep_group):
            return
        slot = self.current
        effective_plan = _ExpertLoadReportPlan(
            plan.report_summary,
            plan.trace_steps,
            plan.drop_trace or slot is None,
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
        if slot is None:
            self.pending_trace_steps = next_pending_trace_steps
            if not plan.report_summary:
                if self.pending_summary_step is None:
                    self._warn_trace_drops(dropped_trace_details)
                else:
                    self.pending_summary_dropped += self.dropped
                    _coalesce_trace_drop_details(
                        self.pending_summary_dropped_details, dropped_trace_details
                    )
                return
            if self.pending_summary_step is not None:
                self.pending_summary_intervals += 1
            self.pending_summary.copy_(payload[0])
            self.pending_summary_step = step_end
            self.pending_summary_dropped += self.dropped
            self.pending_summary_generations = summary_generations
            self.pending_summary_maps = maps
            _coalesce_trace_drop_details(
                self.pending_summary_dropped_details, dropped_trace_details
            )
            return

        if self.pending_summary_step is not None:
            assert self.pending_summary_step is not None
            slot.device.copy_(payload)
            if not plan.report_summary:
                slot.device[0].copy_(self.pending_summary)
            slot.step_end = (
                step_end if plan.report_summary else self.pending_summary_step
            )
            slot.dropped = self.pending_summary_dropped + self.dropped
            slot.dropped_summary_intervals = self.pending_summary_intervals + int(
                plan.report_summary
            )
            slot.report_summary = True
            slot.iterations = (
                list(plan.trace_steps) if not effective_plan.drop_trace else []
            )
            slot.generations = (
                trace_generations if not effective_plan.drop_trace else []
            )
            slot.summary_generations = (
                summary_generations
                if plan.report_summary
                else self.pending_summary_generations
            )
            slot.maps = (
                maps if plan.report_summary else self.pending_summary_maps | maps
            )
            slot.dropped_trace_details = self.pending_summary_dropped_details
            _coalesce_trace_drop_details(
                slot.dropped_trace_details, dropped_trace_details
            )
            self.pending_summary_step = None
            self.pending_summary_dropped = 0
            self.pending_summary_intervals = 0
            self.pending_summary_generations = []
            self.pending_summary_maps = {}
            self.pending_summary_dropped_details = []
        else:
            slot.device.copy_(payload)
            slot.step_end = step_end
            slot.dropped = self.dropped
            slot.dropped_summary_intervals = 0
            slot.report_summary = plan.report_summary
            slot.iterations = (
                list(plan.trace_steps) if not effective_plan.drop_trace else []
            )
            slot.generations = (
                trace_generations if not effective_plan.drop_trace else []
            )
            slot.summary_generations = summary_generations
            slot.maps = maps
            slot.dropped_trace_details = dropped_trace_details
        flushed = self._flush(slot)
        if not flushed and not effective_plan.drop_trace:
            next_pending_trace_steps.update(plan.trace_steps)
        self.pending_trace_steps = next_pending_trace_steps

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
                if self.pending_summary_step is not None:
                    self.pending_summary_intervals += 1
                self.pending_summary.copy_(slot.device[0])
                self.pending_summary_step = slot.step_end
                self.pending_summary_dropped += slot.dropped
                self.pending_summary_intervals += slot.dropped_summary_intervals
                self.pending_summary_generations = slot.summary_generations
                self.pending_summary_maps = slot.maps
                _coalesce_trace_drop_details(
                    self.pending_summary_dropped_details,
                    slot.dropped_trace_details + dropped_trace_details,
                )
            else:
                self._warn_trace_drops(
                    slot.dropped_trace_details + dropped_trace_details
                )
            self.current = None
            return False
        try:
            slot.ready.record()
            size = 1 + len(slot.iterations)
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(slot.ready)
                slot.host[:size].copy_(slot.device[:size], non_blocking=True)
                slot.copied.record()
        except BaseException:
            _release_export_work()
            raise
        slot.future = _submit_reserved_export(self._write_slot, slot)
        self.current = None
        return True

    def _write_slot(self, slot: _ExportSlot) -> None:
        # Only the reporter thread waits. The inference thread never does.
        slot.copied.synchronize()
        num_traces = len(slot.iterations)
        summary = slot.host[0].numpy()
        traces = slot.host[1 : 1 + num_traces].numpy()
        records = self.reporter.consume(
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
        destination_rank_counts = None
        if self.ep_group is not None:
            destination_rank_counts = _destination_rank_counts(
                summary, self.slot_owners, self.ep_group.world_size
            )
        self.reporter.write(records, destination_rank_counts)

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

    @torch.inference_mode()
    def close(self, *, wait: bool = True) -> None:
        if self.closed:
            return
        self.active = False
        self._set_recording(False)
        try:
            self._log_pending_legacy(wait=wait)
            if wait:
                for slot in self.slots:
                    if slot.future is not None:
                        slot.future.result()
                self._acquire()
            if self.pending_summary_step is not None and self.current is not None:
                slot = self.current
                slot.device[0].copy_(self.pending_summary)
                slot.step_end = self.pending_summary_step
                slot.dropped = self.pending_summary_dropped
                slot.dropped_summary_intervals = self.pending_summary_intervals
                slot.report_summary = True
                slot.iterations = []
                slot.generations = []
                slot.summary_generations = self.pending_summary_generations
                slot.maps = self.pending_summary_maps
                slot.dropped_trace_details = self.pending_summary_dropped_details
                self.pending_summary_step = None
                self.pending_summary_dropped = 0
                self.pending_summary_intervals = 0
                self.pending_summary_generations = []
                self.pending_summary_maps = {}
                self.pending_summary_dropped_details = []
                self._flush(slot)
            elif self.pending_summary_step is not None:
                logger.warning(
                    "Dropping pending expert-load summary during topology change "
                    "because writer slots are busy."
                )
                self.pending_summary_step = None
                self.pending_summary_dropped = 0
                self.pending_summary_intervals = 0
                self.pending_summary_generations = []
                self.pending_summary_maps = {}
                self.pending_summary_dropped_details = []
            if wait:
                for slot in self.slots:
                    if slot.future is not None:
                        slot.future.result()
            if self.pending_summary_step is not None:
                logger.warning(
                    "Dropping pending expert-load summary during tracker close "
                    "because no export slot was available."
                )
                self.pending_summary_step = None
                self.pending_summary_dropped = 0
                self.pending_summary_intervals = 0
                self.pending_summary_generations = []
                self.pending_summary_maps = {}
                self.pending_summary_dropped_details = []
        finally:
            for router, previous, installed in self.router_stats_bindings:
                if router.expert_load_stats is installed:
                    router.expert_load_stats = previous
            self.router_stats_bindings.clear()
            for module, previous, installed in self.mega_moe_capture_bindings:
                if module.capture_fn is installed:
                    module.capture_fn = previous
            self.mega_moe_capture_bindings.clear()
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
            if len(group_trackers) > 1:
                shapes = [tracker.report_snapshot.shape for tracker in group_trackers]
                assert all(shape[0] == shapes[0][0] for shape in shapes)
                layer_start = 0
                for shape in shapes:
                    layer_end = layer_start + shape[1]
                    layer_slices.append((layer_start, layer_end, shape[2]))
                    layer_start = layer_end
                payload = torch.zeros(
                    (shapes[0][0], layer_start, max(shape[2] for shape in shapes)),
                    dtype=torch.int64,
                    device=group_trackers[0].device,
                )
            self.report_groups.append(
                _ExpertLoadStatsReportGroup(group_trackers, layer_slices, payload)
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

    def begin_step(self, num_tokens: int, *, is_dummy: bool = False) -> None:
        for tracker in self.trackers:
            tracker.begin_step(num_tokens, is_dummy=is_dummy)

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
            is_leader = _reduce_to_ep_leader(payload, trackers[0].ep_group)
            if is_leader:
                for index, (tracker, report) in enumerate(zip(trackers, pending)):
                    assert report is not None
                    report_payload = payload
                    if report_group.layer_slices:
                        layer_start, layer_end, experts = report_group.layer_slices[
                            index
                        ]
                        report_payload = payload[:, layer_start:layer_end, :experts]
                    tracker._queue_report(
                        report.step_end,
                        report.plan,
                        report.trace_generations,
                        report.summary_generations,
                        report.maps,
                        payload=report_payload,
                        already_reduced=True,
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
                and not tracker.legacy_eplb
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
            steps = _trace_flush_steps(step_end, trace_trackers[0].config)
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
                tracker.trace_step_to_row.clear()
                tracker.trace_step_generations.clear()
                tracker.trace_generations = [None] * len(tracker.trace_generations)
                tracker.pending_trace_steps.clear()

    def abort_step(self) -> None:
        for tracker in self.trackers:
            tracker.abort_step()

    def reset_trace_window(self) -> None:
        for tracker in self.trackers:
            tracker.reset_trace_window()

    def warmup(self) -> None:
        for tracker in self.trackers:
            tracker.warmup()

    def log_legacy_eplb(self, eplb_state: Any) -> None:
        tracker = next((item for item in self.trackers if item.legacy_eplb), None)
        if tracker is not None:
            tracker.log_legacy_eplb(eplb_state)

    def close(self) -> None:
        for tracker in self.trackers:
            tracker.close()


def _can_flush_trace_window_locally(trackers: Sequence[ExpertLoadStats]) -> bool:
    return all(
        tracker.vllm_config is not None
        and tracker.vllm_config.parallel_config.data_parallel_size == 1
        and getattr(tracker.ep_group, "world_size", 1) == 1
        for tracker in trackers
    )
