# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared UMBP connector transfer and lookup statistics."""

from __future__ import annotations

import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)

Rank = tuple[int, int, int, int]
# Only prefix lookups open a scope. The same runtime also serves lazy stores
# and event reconciliation, potentially on other lookup threads.
lookup_rpc_times: ContextVar[list[tuple[Rank, int]] | None] = ContextVar(
    "umbp_lookup_rpc_times", default=None
)


@dataclass
class UMBPStoreConnectorStats(KVConnectorStats):
    """Serializable interval counters shared by every UMBP runtime."""

    data: dict[str, Any] = field(default_factory=dict)

    def record(
        self,
        operation: str,
        *,
        submitted: int = 0,
        completed: int = 0,
        failed: int = 0,
        num_bytes: int = 0,
    ) -> None:
        entry = self.data.setdefault(
            operation,
            {
                "submitted": 0,
                "completed": 0,
                "failed": 0,
                "num_bytes": 0,
            },
        )
        entry["submitted"] += submitted
        entry["completed"] += completed
        entry["failed"] += failed
        entry["num_bytes"] += num_bytes

    def record_lookup(
        self,
        mode: str,
        calls: int,
        wall_ns: int,
        cpu_ns: int,
        rpcs: dict[str, dict[str, int]],
    ) -> None:
        entry = self.data.setdefault("lookup_timing", {}).setdefault(
            mode, {"calls": 0, "wall_ns": 0, "cpu_ns": 0, "rpcs": {}}
        )
        entry["calls"] += calls
        entry["wall_ns"] += wall_ns
        entry["cpu_ns"] += cpu_ns
        for rank, rpc in rpcs.items():
            dest = entry["rpcs"].setdefault(rank, {"calls": 0, "wall_ns": 0})
            dest["calls"] += rpc["calls"]
            dest["wall_ns"] += rpc["wall_ns"]

    def reset(self) -> None:
        self.data.clear()

    def aggregate(self, other: KVConnectorStats) -> UMBPStoreConnectorStats:
        if not isinstance(other, UMBPStoreConnectorStats):
            raise TypeError("cannot aggregate incompatible UMBP stats")
        result = UMBPStoreConnectorStats()
        for operation, values in [*self.data.items(), *other.data.items()]:
            if operation == "lookup_timing":
                for mode, timing in values.items():
                    result.record_lookup(mode, **timing)
                continue
            result.record(
                operation,
                submitted=values.get("submitted", 0),
                completed=values.get("completed", 0),
                failed=values.get("failed", 0),
                num_bytes=values.get("num_bytes", 0),
            )
        return result

    def reduce(self) -> dict[str, int | float]:
        result: dict[str, int | float] = {}
        for operation, values in self.data.items():
            if operation == "lookup_timing":
                for mode, timing in values.items():
                    for key in ("calls", "wall_ns", "cpu_ns"):
                        result[f"lookup_{mode}_{key}"] = timing[key]
                    for rank, rpc in timing["rpcs"].items():
                        for key, value in rpc.items():
                            result[f"lookup_{mode}_rpc_{rank}_{key}"] = value
                continue
            for key, value in values.items():
                result[f"{operation}_{key}"] = value
        return result

    def is_empty(self) -> bool:
        return not self.data


class LookupMetrics:
    """Publish a completed prefix lookup and its RPCs in the same interval."""

    def __init__(self, mode: str) -> None:
        self._mode = mode
        self._lock = threading.Lock()
        self._calls = self._wall_ns = self._cpu_ns = 0
        self._rpcs: dict[Rank, tuple[int, int]] = {}

    def record(
        self, wall_ns: int, cpu_ns: int, samples: list[tuple[Rank, int]]
    ) -> None:
        with self._lock:
            self._calls += 1
            self._wall_ns += wall_ns
            self._cpu_ns += cpu_ns
            for rank, elapsed in samples:
                calls, total = self._rpcs.get(rank, (0, 0))
                self._rpcs[rank] = (calls + 1, total + elapsed)

    def snapshot(self) -> UMBPStoreConnectorStats | None:
        with self._lock:
            if not self._calls:
                return None
            calls, wall_ns, cpu_ns = self._calls, self._wall_ns, self._cpu_ns
            rpcs, self._rpcs = self._rpcs, {}
            self._calls = self._wall_ns = self._cpu_ns = 0
        stats = UMBPStoreConnectorStats()
        stats.record_lookup(
            self._mode,
            calls,
            wall_ns,
            cpu_ns,
            {
                f"tp{tp}:pcp{pcp}:dcp{dcp}:pp{pp}": {"calls": count, "wall_ns": ns}
                for (tp, pcp, dcp, pp), (count, ns) in rpcs.items()
            },
        )
        return stats


class UMBPStorePromMetrics(KVConnectorPromMetrics):
    """Prometheus counters for UMBP transfers and prefix lookups."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        super().__init__(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )
        labels = labelnames + ["operation"]
        self._submitted = self._counter_cls(
            name="vllm:umbp_transfer_submitted_total",
            documentation="Number of UMBP objects submitted.",
            labelnames=labels,
        )
        self._completed = self._counter_cls(
            name="vllm:umbp_transfer_completed_total",
            documentation="Number of UMBP objects completed.",
            labelnames=labels,
        )
        self._failed = self._counter_cls(
            name="vllm:umbp_transfer_failed_total",
            documentation="Number of UMBP objects failed.",
            labelnames=labels,
        )
        self._bytes = self._counter_cls(
            name="vllm:umbp_transfer_bytes_total",
            documentation="Bytes in successfully completed UMBP transfer ranges.",
            labelnames=labels,
        )
        labels = labelnames + ["mode"]
        self._lookup_calls = self._counter_cls(
            name="vllm:umbp_lookup_calls_total",
            documentation="UMBP prefix lookup attempts that have returned.",
            labelnames=labels,
        )
        self._lookup_seconds = self._counter_cls(
            name="vllm:umbp_lookup_seconds_total",
            documentation="UMBP prefix lookup wall time excluding executor queueing.",
            labelnames=labels,
        )
        self._lookup_cpu = self._counter_cls(
            name="vllm:umbp_lookup_cpu_seconds_total",
            documentation="Calling thread CPU time in UMBP prefix lookups.",
            labelnames=labels,
        )
        self._rpc_calls = self._counter_cls(
            name="vllm:umbp_lookup_rpc_calls_total",
            documentation="Embedded UMBP prefix lookup RPC attempts per rank.",
            labelnames=labels + ["rank"],
        )
        self._rpc_seconds = self._counter_cls(
            name="vllm:umbp_lookup_rpc_seconds_total",
            documentation="Wall time in embedded UMBP prefix lookup RPCs per rank.",
            labelnames=labels + ["rank"],
        )

    def observe(
        self,
        transfer_stats_data: dict[str, Any] | None,
        engine_idx: int = 0,
    ) -> None:
        if not transfer_stats_data:
            return
        for operation, values in transfer_stats_data.items():
            if operation == "lookup_timing":
                for mode, timing in values.items():
                    labels = self.per_engine_labelvalues[engine_idx] + [mode]
                    self._lookup_calls.labels(*labels).inc(timing["calls"])
                    self._lookup_seconds.labels(*labels).inc(timing["wall_ns"] / 1e9)
                    self._lookup_cpu.labels(*labels).inc(timing["cpu_ns"] / 1e9)
                    for rank, rpc in timing["rpcs"].items():
                        self._rpc_calls.labels(*labels, rank).inc(rpc["calls"])
                        self._rpc_seconds.labels(*labels, rank).inc(
                            rpc["wall_ns"] / 1e9
                        )
                continue
            labels = self.per_engine_labelvalues[engine_idx] + [operation]
            self._submitted.labels(*labels).inc(values.get("submitted", 0))
            self._completed.labels(*labels).inc(values.get("completed", 0))
            self._failed.labels(*labels).inc(values.get("failed", 0))
            self._bytes.labels(*labels).inc(values.get("num_bytes", 0))
