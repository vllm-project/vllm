# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import multiprocessing
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from benchmarks.cuda_graph_compatibility.collector import (
    OUTPUT_ENV,
    CompatibilityCollector,
    ProcessLocalCollector,
    install_from_env,
)
from benchmarks.cuda_graph_compatibility.summarize import (
    read_events,
    summarize_files,
)


@dataclass
class _UpdateInfo:
    result: int


class _UpdateResult:
    cudaGraphExecUpdateSuccess = 0


class _Runtime:
    cudaGraphExecUpdateResult = _UpdateResult

    def __init__(self) -> None:
        self.next_exec = 100
        self.next_graph = 1000
        self.exec_topologies: dict[int, str] = {}
        self.graph_topologies = {1: "a", 2: "a", 3: "b"}
        self.destroyed_execs: list[int] = []
        self.destroyed_graphs: list[int] = []

    def cudaGraphClone(self, raw_graph: int):
        clone = self.next_graph
        self.next_graph += 1
        self.graph_topologies[clone] = self.graph_topologies[raw_graph]
        return 0, clone

    def cudaGraphInstantiateWithFlags(self, raw_graph: int, flags: int):
        assert flags == 0
        graph_exec = self.next_exec
        self.next_exec += 1
        self.exec_topologies[graph_exec] = self.graph_topologies[raw_graph]
        return 0, graph_exec

    def cudaGraphExecUpdate(self, graph_exec: int, raw_graph: int):
        compatible = (
            self.exec_topologies[graph_exec] == self.graph_topologies[raw_graph]
        )
        if compatible:
            self.exec_topologies[graph_exec] = self.graph_topologies[raw_graph]
        return 0 if compatible else 910, _UpdateInfo(0 if compatible else 1)

    def cudaGraphExecDestroy(self, graph_exec: int):
        self.destroyed_execs.append(graph_exec)
        return (0,)

    def cudaGraphDestroy(self, raw_graph: int):
        self.destroyed_graphs.append(raw_graph)
        return (0,)


class _AsymmetricRuntime(_Runtime):
    def cudaGraphExecUpdate(self, graph_exec: int, raw_graph: int):
        current = self.exec_topologies[graph_exec]
        target = self.graph_topologies[raw_graph]
        compatible = current == target or (current == "a" and target == "b")
        if compatible:
            self.exec_topologies[graph_exec] = target
        return 0 if compatible else 910, _UpdateInfo(0 if compatible else 1)


class _Graph:
    def __init__(self, raw_graph: int) -> None:
        self.raw_graph = raw_graph

    def raw_cuda_graph(self) -> int:
        return self.raw_graph


def _captures(path):
    return [event for event in read_events(path) if event["event"] == "capture"]


def _observe_in_child(collector: ProcessLocalCollector) -> None:
    collector.observe(_Graph(2))
    collector.close()


def test_fork_creates_independent_process_collector(tmp_path) -> None:
    output = tmp_path / "evidence-{pid}.jsonl"
    collector = ProcessLocalCollector(
        lambda pid: CompatibilityCollector(
            _Runtime(),
            Path(str(output).replace("{pid}", str(pid))),
            metadata_factory=lambda: {"owner": "test"},
        )
    )
    parent_pid = os.getpid()

    child = multiprocessing.get_context("fork").Process(
        target=_observe_in_child, args=(collector,)
    )
    child.start()
    child.join()
    collector.observe(_Graph(1))
    collector.close()

    assert child.exitcode == 0
    parent_capture = _captures(tmp_path / f"evidence-{parent_pid}.jsonl")
    child_capture = _captures(tmp_path / f"evidence-{child.pid}.jsonl")
    assert [event["capture_id"] for event in parent_capture] == [0]
    assert [event["capture_id"] for event in child_capture] == [0]


def test_install_requires_per_process_output(monkeypatch) -> None:
    monkeypatch.setenv(OUTPUT_ENV, "/tmp/evidence.jsonl")

    with pytest.raises(ValueError, match=r"\{pid\} placeholder"):
        install_from_env()


def test_groups_only_bidirectionally_compatible_captures(tmp_path) -> None:
    output_path = tmp_path / "evidence.jsonl"
    runtime = _Runtime()
    collector = CompatibilityCollector(
        runtime, output_path, metadata_factory=lambda: {"owner": "test"}
    )

    for raw_graph in (1, 2, 3):
        collector.observe(_Graph(raw_graph))
    collector.close()

    captures = _captures(output_path)
    assert [capture["group_id"] for capture in captures] == [0, 0, 1]
    assert summarize_files([output_path]) == {
        "capture_errors": 0,
        "captures": 3,
        "compatibility_groups": 2,
        "forward_update_attempts": 2,
        "forward_update_successes": 1,
        "owners": {"test": 3},
        "processes": [
            {
                "captures": 3,
                "compatibility_groups": 2,
                "complete": True,
                "errors": 0,
            }
        ],
        "rejection_cuda_errors": {"910": 1},
        "reverse_update_failures": 0,
        "schema_version": 1,
    }
    assert runtime.destroyed_execs == [100, 101]
    assert runtime.destroyed_graphs == [1000, 1001]


def test_rejects_one_way_compatibility_and_restores_canonical_exec(tmp_path) -> None:
    output_path = tmp_path / "evidence.jsonl"
    runtime = _AsymmetricRuntime()
    collector = CompatibilityCollector(
        runtime, output_path, metadata_factory=lambda: {"owner": "test"}
    )

    collector.observe(_Graph(1))
    collector.observe(_Graph(3))

    captures = _captures(output_path)
    assert [capture["group_id"] for capture in captures] == [0, 1]
    assert captures[1]["reverse_update_failures"] == 1
    assert runtime.exec_topologies[101] == "a"
    collector.close()


def test_group_limit_records_error_without_breaking_capture(tmp_path) -> None:
    output_path = tmp_path / "evidence.jsonl"
    collector = CompatibilityCollector(
        _Runtime(),
        output_path,
        metadata_factory=lambda: {"owner": "test"},
        max_groups=1,
    )

    collector.observe(_Graph(1))
    collector.observe(_Graph(3))

    captures = _captures(output_path)
    assert "group limit reached" in captures[1]["error"]
    collector.close()


def test_append_only_scale_and_truncated_final_record(tmp_path) -> None:
    output_path = tmp_path / "evidence.jsonl"
    collector = CompatibilityCollector(
        _Runtime(), output_path, metadata_factory=lambda: {"owner": "test"}
    )

    for _ in range(1935):
        collector.observe(_Graph(1))
    collector.close()

    assert len(output_path.read_text().splitlines()) == 1937
    assert output_path.stat().st_size < 1_000_000
    with output_path.open("a") as output:
        output.write('{"event":')
    summary = summarize_files([output_path])
    assert summary["captures"] == 1935
    assert summary["compatibility_groups"] == 1
    assert summary["forward_update_attempts"] == 1934
