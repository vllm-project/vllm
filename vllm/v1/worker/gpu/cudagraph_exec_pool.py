# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Executable sharing for update-compatible FULL CUDA graphs."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any, Protocol


class _CUDAGraph(Protocol):
    def instantiate(self) -> None: ...

    def raw_cuda_graph(self) -> int: ...

    def raw_cuda_graph_exec(self) -> int: ...

    def replay(self) -> None: ...


@dataclass(slots=True)
class _ExecGroup:
    owner: _CUDAGraph
    template: int
    graph_exec: int


class FullCUDAGraphExecPool:
    """Share executables among reversibly update-compatible FULL graphs."""

    def __init__(self, runtime: Any | None = None) -> None:
        if runtime is None:
            from cuda.bindings import runtime

        self._runtime = runtime
        self._groups: list[_ExecGroup] = []
        self._entries: dict[Hashable, tuple[int, _ExecGroup]] = {}
        self._update_failure = int(runtime.cudaError_t.cudaErrorGraphExecUpdateFailure)

    @property
    def num_groups(self) -> int:
        return len(self._groups)

    @property
    def num_graphs(self) -> int:
        return len(self._entries)

    def register(self, key: Hashable, graph: _CUDAGraph) -> None:
        """Register a captured template, instantiating only a new group owner."""
        if key in self._entries:
            raise ValueError(f"CUDA graph key is already registered: {key!r}")

        template = int(graph.raw_cuda_graph())
        for group in self._groups:
            if not self._try_update(group.graph_exec, template):
                continue
            if self._restore(group):
                self._entries[key] = (template, group)
                return

        graph.instantiate()
        group = _ExecGroup(graph, template, int(graph.raw_cuda_graph_exec()))
        self._groups.append(group)
        self._entries[key] = (template, group)

    def replay(self, key: Hashable) -> None:
        """Launch a template and restore its executable to the canonical graph."""
        template, group = self._entries[key]
        if template == group.template:
            group.owner.replay()
            return

        if not self._try_update(group.graph_exec, template):
            raise RuntimeError("registered CUDA graph is no longer update-compatible")
        try:
            group.owner.replay()
        finally:
            if not self._restore(group):
                raise RuntimeError("failed to restore the canonical CUDA graph")

    def clear(self) -> None:
        self._entries.clear()
        self._groups.clear()

    def _try_update(self, graph_exec: int, template: int) -> bool:
        error, info = self._runtime.cudaGraphExecUpdate(graph_exec, template)
        error = int(error)
        if error not in (0, self._update_failure):
            raise RuntimeError(f"cudaGraphExecUpdate failed: {error}")
        success = self._runtime.cudaGraphExecUpdateResult.cudaGraphExecUpdateSuccess
        return error == 0 and getattr(info, "result", None) == success

    def _restore(self, group: _ExecGroup) -> bool:
        try:
            restored = self._try_update(group.graph_exec, group.template)
        except Exception:
            self._reinstantiate(group)
            raise
        if not restored:
            self._reinstantiate(group)
        return restored

    @staticmethod
    def _reinstantiate(group: _ExecGroup) -> None:
        group.owner.instantiate()
        group.graph_exec = int(group.owner.raw_cuda_graph_exec())
