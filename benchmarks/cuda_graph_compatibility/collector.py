# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Group captured CUDA graphs by executable-update compatibility."""

from __future__ import annotations

import atexit
import dataclasses
import inspect
import json
import os
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

OUTPUT_ENV = "VLLM_CUDAGRAPH_COMPATIBILITY_OUTPUT"


def _capture_metadata() -> dict[str, Any]:
    owners = {
        "vllm/compilation/cuda_graph.py": "compiled_wrapper",
        "vllm/compilation/breakable_cudagraph.py": "breakable_segment",
        "vllm/v1/worker/gpu/cudagraph_utils.py": "model_runner",
    }
    owner = "unknown"
    frame = inspect.currentframe()
    while frame is not None:
        filename = frame.f_code.co_filename.replace("\\", "/")
        match = next(
            (name for suffix, name in owners.items() if filename.endswith(suffix)),
            None,
        )
        if match is not None:
            owner = match
            break
        frame = frame.f_back
    del frame

    metadata: dict[str, Any] = {"owner": owner}
    try:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if is_forward_context_available():
            context = get_forward_context()
            descriptor = context.batch_descriptor
            metadata.update(
                batch_descriptor=(
                    dataclasses.asdict(descriptor)
                    if dataclasses.is_dataclass(descriptor)
                    and not isinstance(descriptor, type)
                    else repr(descriptor)
                ),
                runtime_mode=getattr(context.cudagraph_runtime_mode, "name", None),
            )
    except Exception as error:
        metadata["context_error"] = f"{type(error).__name__}: {error}"
    return metadata


class CompatibilityCollector:
    """Collect reversible `cudaGraphExecUpdate` compatibility groups."""

    def __init__(
        self,
        runtime: Any,
        output_path: Path,
        *,
        metadata_factory: Callable[[], dict[str, Any]] = _capture_metadata,
        environment: dict[str, Any] | None = None,
        max_groups: int = 256,
    ) -> None:
        self.runtime = runtime
        self.metadata_factory = metadata_factory
        self.max_groups = max_groups
        self._lock = threading.Lock()
        self._closed = False
        self._capture_count = 0
        self._groups: list[dict[str, Any]] = []
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._output: TextIO = output_path.open("w")
        self._emit(
            {
                "event": "start",
                "schema_version": 1,
                "environment": environment or {},
                "max_groups": max_groups,
            }
        )

    def _emit(self, event: dict[str, Any]) -> None:
        self._output.write(json.dumps(event, sort_keys=True) + "\n")
        self._output.flush()

    @staticmethod
    def _unpack(result: tuple[Any, ...]) -> tuple[int, list[Any]]:
        error, *values = result
        return int(error), values

    def _instantiate(self, raw_graph: int) -> int:
        error, values = self._unpack(
            self.runtime.cudaGraphInstantiateWithFlags(raw_graph, 0)
        )
        if error != 0 or not values:
            raise RuntimeError(f"cudaGraphInstantiateWithFlags failed: {error}")
        return int(values[0])

    def _clone(self, raw_graph: int) -> int:
        error, values = self._unpack(self.runtime.cudaGraphClone(raw_graph))
        if error != 0 or not values:
            raise RuntimeError(f"cudaGraphClone failed: {error}")
        return int(values[0])

    def _destroy_exec(self, graph_exec: int) -> None:
        error, _ = self._unpack(self.runtime.cudaGraphExecDestroy(graph_exec))
        if error != 0:
            raise RuntimeError(f"cudaGraphExecDestroy failed: {error}")

    def _update(self, graph_exec: int, raw_graph: int) -> tuple[bool, int]:
        error, values = self._unpack(
            self.runtime.cudaGraphExecUpdate(graph_exec, raw_graph)
        )
        info = values[0] if values else None
        success = self.runtime.cudaGraphExecUpdateResult.cudaGraphExecUpdateSuccess
        return error == 0 and getattr(info, "result", None) == success, error

    def observe(self, graph: Any) -> None:
        """Record one capture without changing normal capture finalization."""
        with self._lock:
            if self._closed:
                return
            event = {
                "event": "capture",
                "capture_id": self._capture_count,
                **self.metadata_factory(),
            }
            attempts = successes = reverse_failures = 0
            rejection_errors: Counter[int] = Counter()
            try:
                raw_graph = int(graph.raw_cuda_graph())
                group = None
                for candidate in self._groups:
                    attempts += 1
                    compatible, error = self._update(candidate["exec"], raw_graph)
                    if not compatible:
                        rejection_errors[error] += 1
                        continue
                    successes += 1
                    reverse, _ = self._update(candidate["exec"], candidate["template"])
                    if reverse:
                        group = candidate
                        break
                    reverse_failures += 1
                    self._destroy_exec(candidate["exec"])
                    candidate["exec"] = self._instantiate(candidate["template"])

                if group is None:
                    if len(self._groups) >= self.max_groups:
                        raise RuntimeError(
                            f"compatibility group limit reached: {self.max_groups}"
                        )
                    template = self._clone(raw_graph)
                    try:
                        graph_exec = self._instantiate(template)
                    except Exception:
                        self.runtime.cudaGraphDestroy(template)
                        raise
                    group = {
                        "group_id": len(self._groups),
                        "exec": graph_exec,
                        "template": template,
                    }
                    self._groups.append(group)
                event["group_id"] = group["group_id"]
            except Exception as error:
                event["error"] = f"{type(error).__name__}: {error}"
            event.update(
                forward_update_attempts=attempts,
                forward_update_successes=successes,
                rejection_cuda_errors={
                    str(error): count for error, count in rejection_errors.items()
                },
                reverse_update_failures=reverse_failures,
            )
            self._capture_count += 1
            self._emit(event)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            errors = []
            for group in self._groups:
                for operation, handle in (
                    (self._destroy_exec, group["exec"]),
                    (self.runtime.cudaGraphDestroy, group["template"]),
                ):
                    try:
                        result = operation(handle)
                        if result is not None:
                            error, _ = self._unpack(result)
                            if error != 0:
                                raise RuntimeError(f"CUDA call failed: {error}")
                    except Exception as error:
                        errors.append(
                            {
                                "group_id": group["group_id"],
                                "error": f"{type(error).__name__}: {error}",
                            }
                        )
            self._emit(
                {
                    "event": "complete",
                    "capture_count": self._capture_count,
                    "group_count": len(self._groups),
                    "errors": errors,
                }
            )
            self._closed = True
            self._output.close()


class ProcessLocalCollector:
    """Create independent compatibility collectors after a process fork."""

    def __init__(self, factory: Callable[[int], CompatibilityCollector]) -> None:
        self._factory = factory
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._collector: CompatibilityCollector | None = factory(self._pid)
        os.register_at_fork(after_in_child=self._reset_after_fork)

    def _reset_after_fork(self) -> None:
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._collector = None

    def _get_collector(self) -> CompatibilityCollector:
        pid = os.getpid()
        if pid != self._pid:
            self._reset_after_fork()
        with self._lock:
            if self._collector is None:
                self._collector = self._factory(pid)
            return self._collector

    def observe(self, graph: Any) -> None:
        self._get_collector().observe(graph)

    def close(self) -> None:
        if os.getpid() == self._pid and self._collector is not None:
            self._collector.close()


def install_from_env() -> ProcessLocalCollector | None:
    output = os.environ.get(OUTPUT_ENV)
    if not output:
        return None
    if "{pid}" not in output:
        raise ValueError(f"{OUTPUT_ENV} must contain the {{pid}} placeholder")

    import torch
    from cuda.bindings import runtime as cuda_runtime

    environment = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
    }
    collector = ProcessLocalCollector(
        lambda pid: CompatibilityCollector(
            cuda_runtime,
            Path(output.replace("{pid}", str(pid))),
            environment=environment,
        )
    )
    torch.cuda.graphs.register_graph_capture_end_hook(collector.observe)
    atexit.register(collector.close)
    return collector
