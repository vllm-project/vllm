# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import CodeType, FunctionType, ModuleType
from typing import TYPE_CHECKING

from vllm.v1.live_update.bindings import Patch, binding, check_additions, publish
from vllm.v1.live_update.plan import (
    _MAX_SOURCE_BYTES,
    MAX_MODULES,
    CodeChange,
    Kind,
    Mode,
    _check_engine,
    _compile,
    _function_node,
    _split_target,
    version,
)
from vllm.v1.live_update.structure import function_code
from vllm.v1.live_update.triton_patch import Scope, Source, TritonPatch, jit_function

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _check_loaded_source(
    source: str | CodeType, fn: FunctionType, jit_source: str | None = None
) -> None:
    code = _compile(source) if isinstance(source, str) else source
    if fn.__code__ != function_code(code, fn.__qualname__):
        raise ValueError("Loaded code differs from the module on disk")
    if jit_source is not None:
        assert isinstance(source, str)
        # Triton can update its JIT source independently of the Python function.
        node = _function_node(ast.parse(source), fn.__qualname__.split("."))
        node.decorator_list.clear()
        expected = ast.Module(body=[node], type_ignores=[])
        if ast.dump(ast.parse(jit_source)) != ast.dump(expected):
            raise ValueError("Loaded Triton source differs from the module on disk")


def _source(target: str) -> tuple[ModuleType, str]:
    module_name, _ = _split_target(target)
    module = sys.modules.get(module_name)
    if module is None or not (filename := vars(module).get("__file__")):
        raise ValueError("Target module is not loaded")
    path = Path(filename).resolve()
    if path.suffix != ".py" or not path.is_relative_to(
        Path(__file__).resolve().parents[2]
    ):
        raise ValueError("Expected a vLLM source module")
    with path.open("rb") as f:
        source = f.read(_MAX_SOURCE_BYTES + 1)
    if len(source) > _MAX_SOURCE_BYTES:
        raise ValueError("Module exceeds size limit")
    return module, source.decode()


def _function(
    module: ModuleType, name: str, source: str | CodeType, kind: Kind
) -> FunctionType:
    fn = binding(module, name)
    jit_source = None
    if kind == "triton":
        fn = jit_function(fn)
        jit_source = fn.src
        fn = fn.fn
    elif kind != "python":
        raise ValueError("Unsupported kind")
    if (
        not isinstance(fn, FunctionType)
        or fn.__module__ != module.__name__
        or fn.__globals__ is not vars(module)
        or fn.__qualname__ != name
    ):
        raise ValueError("Expected the original function binding")
    _check_loaded_source(source, fn, jit_source)
    return fn


def _prepare(target: str, mode: Mode, candidate: str) -> Patch:
    module, base = _source(target)
    change = CodeChange(
        target=target, kind="python", mode=mode, base=base, candidate=candidate
    )
    _, edits = change.compile("L0")
    check_additions(module, edits)
    code = _compile(base)
    functions = {
        name: _function(module, name, code, "python") for name in edits.changed
    }
    return Patch(
        module, target, change.base_hash, change.candidate_hash, edits, functions
    )


def _prepare_triton(target: str, mode: Mode, candidate: str) -> TritonPatch:
    module, base = _source(target)
    change = CodeChange(
        target=target, kind="triton", mode=mode, base=base, candidate=candidate
    )
    _, edits = change.compile("L1")
    name = target.split(":")[1]
    _function(module, name, base, "triton")
    kernel = jit_function(binding(module, name))
    return TritonPatch(
        module,
        target,
        change.base_hash,
        change.candidate_hash,
        kernel,
        Source.read(kernel),
        Source.from_node(candidate, edits.changed[name]),
        Scope.discover(kernel),
    )


@dataclass
class _Update:
    operation_id: str
    change: tuple[Patch, ...] | TritonPatch
    restoring: bool
    phase: str = "prepare"
    remaining: set[int] = field(default_factory=set)
    verified: bool = False

    @property
    def patches(self) -> tuple[Patch | TritonPatch, ...]:
        return (self.change,) if isinstance(self.change, TritonPatch) else self.change

    @property
    def kind(self) -> Kind:
        return "triton" if isinstance(self.change, TritonPatch) else "python"

    @property
    def applied(self) -> bool:
        return self.restoring != (self.phase == "commit")

    def digest(self, applied: bool) -> str:
        return version(
            tuple(p.candidate_hash if applied else p.base_hash for p in self.patches)
        )

    def check(self) -> None:
        for patch in self.patches:
            patch.check(self.applied)

    def observe(self, frame, event, arg):
        if event == "call":
            self.remaining.discard(id(frame.f_code))
            if not self.remaining:
                sys.setprofile(None)

    @property
    def observer(self):
        return (
            self.change.observe
            if isinstance(self.change, TritonPatch)
            else self.observe
        )

    def stop_observing(self) -> None:
        if sys.getprofile() == self.observer:
            sys.setprofile(None)

    def publish(self, applied: bool) -> None:
        if isinstance(self.change, TritonPatch):
            self.change.switch(applied)
            return
        if applied and not self.restoring:
            for patch in self.change:
                patch.stage()
        publish(self.change, applied)

    def start(self, phase: str) -> None:
        self.stop_observing()
        self.check()
        if sys.getprofile() is not None:
            raise ValueError("Worker already has an active profiler")
        if phase == "commit":
            if self.phase != "prepare" or not self.verified:
                raise ValueError("Baseline not verified")
            self.publish(not self.restoring)
        elif phase == "rollback" and self.phase == "commit":
            self.publish(self.restoring)
        self.phase = phase
        self.verified = False
        if isinstance(self.change, TritonPatch):
            self.change.launches.clear()
            self.change.preparing = phase == "prepare" and not self.restoring
        else:
            self.remaining = {
                id(fn.__code__) for p in self.change for fn in p.functions.values()
            }
        # The worker thread runs only the coordinator's probe during this window.
        sys.setprofile(self.observer)

    def verify(self) -> list[dict]:
        self.stop_observing()
        self.check()
        if self.remaining:
            raise ValueError("Verification did not hit every edited function")
        proof = (
            self.change.verify(self.phase)
            if isinstance(self.change, TritonPatch)
            else []
        )
        self.verified = True
        return proof


class LiveUpdateWorkerExtension:
    """One local transaction per worker. Changes only run between drained steps."""

    rank: int
    vllm_config: "VllmConfig"
    _active_patch: _Update | None = None
    _pending_update: _Update | None = None

    def inspect_code_binding(
        self, target: str, kind: Kind, candidate: str | None = None
    ) -> dict:
        reply: dict = {"rank": self.rank}
        try:
            _check_engine(self.vllm_config)
            if active := self._active_patch:
                active.check()
                matches = [p for p in active.patches if p.target == target]
                if not matches or candidate is not None or kind != active.kind:
                    raise ValueError("Restore the active change first")
                digest = matches[0].candidate_hash
                if isinstance(active.change, TritonPatch):
                    reply["affected"] = list(Scope.discover(active.change.kernel).names)
            elif candidate is not None:
                if kind != "python":
                    raise ValueError("Only Python supports structural updates")
                digest = _prepare(target, "structural", candidate).base_hash
            else:
                module, source = _source(target)
                name = target.split(":")[1]
                _function(module, name, source, kind)
                if kind == "triton":
                    kernel = jit_function(binding(module, name))
                    reply["affected"] = list(Scope.discover(kernel).names)
                digest = hashlib.sha256(source.encode()).hexdigest()
        except (ValueError, OSError, SyntaxError, RecursionError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "Cannot read module"
            return {"rank": self.rank, "error": reason}
        return {**reply, "base_hash": digest}

    def prepare_code_change(
        self,
        operation_id: str,
        base_hash: str,
        candidate_hash: str,
        changes: list[tuple[str, Mode, str]],
        kind: Kind = "python",
        affected: tuple[str, ...] = (),
    ) -> dict:
        reply = {"rank": self.rank, "ack": f"{operation_id}:prepare"}
        try:
            _check_engine(self.vllm_config)
            if self._pending_update is not None:
                raise ValueError("Another transaction is pending")
            active = self._active_patch
            patches: tuple[Patch, ...] | TritonPatch
            if not changes:
                if active is None or active.kind != kind:
                    raise ValueError("No matching change to restore")
                patches = active.change
                if isinstance(patches, TritonPatch):
                    patches.scope = Scope.discover(patches.kernel)
            elif kind == "triton":
                if active is not None or len(changes) != 1:
                    raise ValueError("Expected one Triton definition")
                patches = _prepare_triton(*changes[0])
            else:
                if kind != "python" or active is not None or len(changes) > MAX_MODULES:
                    raise ValueError("Invalid change set")
                patches = tuple(_prepare(*change) for change in changes)
                if len({p.module for p in patches}) != len(patches):
                    raise ValueError("Duplicate module")
            if isinstance(patches, TritonPatch) and patches.scope.names != tuple(
                affected
            ):
                raise ValueError("Triton dependencies changed since preflight")
            pending = _Update(operation_id, patches, restoring=not changes)
            if (
                pending.digest(pending.applied) != base_hash
                or pending.digest(not pending.applied) != candidate_hash
            ):
                raise ValueError("Version mismatch")
            pending.start("prepare")
            self._pending_update = pending
            return {**reply, "base_hash": base_hash}
        except (ValueError, OSError, SyntaxError, RecursionError):
            return {**reply, "error": "Prepare failed"}

    def update_code_binding(self, operation_id: str, phase: str) -> dict:
        reply: dict = {"rank": self.rank, "ack": f"{operation_id}:{phase}"}
        try:
            _check_engine(self.vllm_config)
            pending = self._pending_update
            if pending is None and phase == "abort":
                return reply
            if pending is None or pending.operation_id != operation_id:
                raise ValueError("Unknown operation")
            if phase in ("commit", "rollback"):
                pending.start(phase)
            elif phase == "verify":
                if proof := pending.verify():
                    reply["launches"] = proof
            elif phase == "abort" and pending.phase == "prepare":
                pending.stop_observing()
                pending.check()
                self._pending_update = None
            elif (
                phase == "finalize" and pending.verified and pending.phase != "prepare"
            ):
                pending.check()
                if pending.phase == "commit":
                    self._active_patch = pending if pending.applied else None
                self._pending_update = None
            else:
                raise ValueError("Invalid transaction phase")
            return {**reply, "base_hash": pending.digest(pending.applied)}
        except Exception:
            return {**reply, "error": "Worker transaction failed"}
