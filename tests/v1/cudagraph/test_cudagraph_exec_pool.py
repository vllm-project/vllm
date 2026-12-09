# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass

import pytest

from vllm.v1.worker.gpu.cudagraph_exec_pool import FullCUDAGraphExecPool


@dataclass
class _UpdateInfo:
    result: int


class _UpdateResult:
    cudaGraphExecUpdateSuccess = 0


class _Error:
    cudaErrorGraphExecUpdateFailure = 910


class _Runtime:
    cudaError_t = _Error
    cudaGraphExecUpdateResult = _UpdateResult

    def __init__(self, topologies: dict[int, str]) -> None:
        self.topologies = topologies
        self.exec_topologies: dict[int, str] = {}
        self.exec_templates: dict[int, int] = {}
        self.updates: list[tuple[int, int]] = []

    def instantiate(self, template: int, graph_exec: int) -> None:
        self.exec_topologies[graph_exec] = self.topologies[template]
        self.exec_templates[graph_exec] = template

    def cudaGraphExecUpdate(self, graph_exec: int, template: int):
        self.updates.append((graph_exec, template))
        compatible = self.exec_topologies[graph_exec] == self.topologies[template]
        if compatible:
            self.exec_topologies[graph_exec] = self.topologies[template]
            self.exec_templates[graph_exec] = template
        return (
            0 if compatible else 910,
            _UpdateInfo(0 if compatible else 1),
        )


class _Graph:
    next_exec = 100

    def __init__(self, runtime: _Runtime, template: int) -> None:
        self.runtime = runtime
        self.template = template
        self.graph_exec = 0
        self.instantiate_count = 0
        self.replayed_templates: list[int] = []

    def instantiate(self) -> None:
        self.graph_exec = _Graph.next_exec
        _Graph.next_exec += 1
        self.instantiate_count += 1
        self.runtime.instantiate(self.template, self.graph_exec)

    def raw_cuda_graph(self) -> int:
        return self.template

    def raw_cuda_graph_exec(self) -> int:
        return self.graph_exec

    def replay(self) -> None:
        self.replayed_templates.append(self.runtime.exec_templates[self.graph_exec])


def test_reuses_one_exec_and_restores_canonical_template() -> None:
    runtime = _Runtime({1: "a", 2: "a"})
    first, second = _Graph(runtime, 1), _Graph(runtime, 2)
    pool = FullCUDAGraphExecPool(runtime)

    pool.register("first", first)
    pool.register("second", second)
    pool.replay("second")
    pool.replay("first")

    assert pool.num_graphs == 2
    assert pool.num_groups == 1
    assert first.instantiate_count == 1
    assert second.instantiate_count == 0
    assert first.replayed_templates == [2, 1]
    assert runtime.exec_templates[first.graph_exec] == 1


def test_incompatible_template_owns_a_separate_exec() -> None:
    runtime = _Runtime({1: "a", 2: "b"})
    first, second = _Graph(runtime, 1), _Graph(runtime, 2)
    pool = FullCUDAGraphExecPool(runtime)

    pool.register("first", first)
    pool.register("second", second)

    assert pool.num_groups == 2
    assert first.instantiate_count == second.instantiate_count == 1


class _ReverseFailureRuntime(_Runtime):
    def cudaGraphExecUpdate(self, graph_exec: int, template: int):
        if template == 1 and self.exec_templates[graph_exec] == 2:
            return 910, _UpdateInfo(1)
        return super().cudaGraphExecUpdate(graph_exec, template)


def test_reverse_failure_rebuilds_canonical_before_new_group() -> None:
    runtime = _ReverseFailureRuntime({1: "a", 2: "a"})
    first, second = _Graph(runtime, 1), _Graph(runtime, 2)
    pool = FullCUDAGraphExecPool(runtime)

    pool.register("first", first)
    pool.register("second", second)

    assert pool.num_groups == 2
    assert first.instantiate_count == 2
    assert runtime.exec_templates[first.graph_exec] == 1


class _ReplayRestoreFailureRuntime(_Runtime):
    fail_restore = False

    def cudaGraphExecUpdate(self, graph_exec: int, template: int):
        if self.fail_restore and template == 1:
            self.fail_restore = False
            return 910, _UpdateInfo(1)
        return super().cudaGraphExecUpdate(graph_exec, template)


def test_replay_restore_failure_rebuilds_group_for_next_request() -> None:
    runtime = _ReplayRestoreFailureRuntime({1: "a", 2: "a"})
    first, second = _Graph(runtime, 1), _Graph(runtime, 2)
    pool = FullCUDAGraphExecPool(runtime)
    pool.register("first", first)
    pool.register("second", second)
    runtime.fail_restore = True

    with pytest.raises(RuntimeError, match="restore the canonical"):
        pool.replay("second")
    pool.replay("first")

    assert first.instantiate_count == 2
    assert first.replayed_templates == [2, 1]
    assert runtime.exec_templates[first.graph_exec] == 1


class _ReplayRestoreErrorRuntime(_Runtime):
    fail_restore = False

    def cudaGraphExecUpdate(self, graph_exec: int, template: int):
        if self.fail_restore and template == 1:
            self.fail_restore = False
            return 700, _UpdateInfo(1)
        return super().cudaGraphExecUpdate(graph_exec, template)


def test_replay_restore_error_rebuilds_group_for_next_request() -> None:
    runtime = _ReplayRestoreErrorRuntime({1: "a", 2: "a"})
    first, second = _Graph(runtime, 1), _Graph(runtime, 2)
    pool = FullCUDAGraphExecPool(runtime)
    pool.register("first", first)
    pool.register("second", second)
    runtime.fail_restore = True

    with pytest.raises(RuntimeError, match="cudaGraphExecUpdate failed: 700"):
        pool.replay("second")
    pool.replay("first")

    assert first.instantiate_count == 2
    assert first.replayed_templates == [2, 1]
    assert runtime.exec_templates[first.graph_exec] == 1


def test_duplicate_key_is_rejected_without_mutating_pool() -> None:
    runtime = _Runtime({1: "a", 2: "a"})
    pool = FullCUDAGraphExecPool(runtime)
    pool.register("graph", _Graph(runtime, 1))

    with pytest.raises(ValueError, match="already registered"):
        pool.register("graph", _Graph(runtime, 2))

    assert pool.num_graphs == pool.num_groups == 1


def test_clear_releases_all_registrations() -> None:
    runtime = _Runtime({1: "a"})
    pool = FullCUDAGraphExecPool(runtime)
    pool.register("graph", _Graph(runtime, 1))

    pool.clear()

    assert pool.num_graphs == pool.num_groups == 0
