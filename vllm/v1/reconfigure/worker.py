# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from types import CodeType, FunctionType
from typing import TYPE_CHECKING

from vllm.v1.reconfigure.plan import (
    _MAX_SOURCE_BYTES,
    CodeChange,
    Kind,
    _check_engine,
    _function_code,
    _function_node,
    _split_target,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _check_loaded_source(
    source: str, binding: FunctionType, jit_source: str | None = None
) -> None:
    names = binding.__qualname__.split(".")
    if binding.__code__ != _function_code(source, names):
        raise ValueError("Loaded code differs from the module on disk")
    if jit_source is not None:
        # Triton can update its JIT source independently of the Python function.
        fn = _function_node(ast.parse(source), names)
        fn.decorator_list.clear()
        expected = ast.Module(body=[fn], type_ignores=[])
        if ast.dump(ast.parse(jit_source)) != ast.dump(expected):
            raise ValueError("Loaded Triton source differs from the module on disk")


def _binding(target: str, kind: Kind) -> tuple[FunctionType, str]:
    module_name, names = _split_target(target)
    module = sys.modules.get(module_name)
    if module is None or not (filename := vars(module).get("__file__")):
        raise ValueError("Target module is not loaded")
    path = Path(filename).resolve()
    if path.suffix != ".py" or not path.is_relative_to(
        Path(__file__).resolve().parents[2]
    ):
        raise ValueError("Expected a vLLM source module")
    binding = vars(module).get(names[0])
    if len(names) == 2:
        if not isinstance(binding, type):
            raise ValueError("Expected a class")
        binding = vars(binding).get(names[1])
    jit_source = None
    if kind == "triton":
        from vllm.triton_utils import HAS_TRITON, triton

        if not HAS_TRITON or not isinstance(binding, triton.runtime.jit.JITFunction):
            raise ValueError("Expected a loaded Triton JIT function")
        jit_source = binding.src
        binding = binding.fn
    elif kind != "python":
        raise ValueError("Unsupported kind")
    if (
        not isinstance(binding, FunctionType)
        or binding.__module__ != module_name
        or binding.__qualname__ != ".".join(names)
    ):
        raise ValueError("Expected the original function binding")
    with path.open("rb") as f:
        source = f.read(_MAX_SOURCE_BYTES + 1)
    if len(source) > _MAX_SOURCE_BYTES:
        raise ValueError("Module exceeds size limit")
    text = source.decode()
    _check_loaded_source(text, binding, jit_source)
    return binding, text


@dataclass(frozen=True)
class _Version:
    code: CodeType
    digest: str


@dataclass
class _Update:
    operation_id: str
    target: str
    fn: FunctionType
    before: _Version
    after: _Version
    phase: str = "prepare"
    hit: bool = False
    verified: bool = False

    @property
    def current(self) -> _Version:
        return self.after if self.phase == "commit" else self.before

    def check(self) -> None:
        module, names = _split_target(self.target)
        obj = sys.modules.get(module)
        for name in names:
            if obj is None:
                raise ValueError("Missing target")
            obj = vars(obj).get(name)
        if obj is not self.fn or self.fn.__code__ is not self.current.code:
            raise ValueError("Function binding changed during the transaction")

    def observe(self, frame, event, arg):
        if event == "call" and frame.f_code is self.current.code:
            self.hit = True
            sys.setprofile(None)

    def stop_observing(self) -> None:
        if sys.getprofile() == self.observe:
            sys.setprofile(None)

    def start(self, phase: str) -> None:
        self.stop_observing()
        self.check()
        if sys.getprofile() is not None:
            raise ValueError("Worker already has an active profiler")
        if phase == "commit":
            if self.phase != "prepare" or not self.verified:
                raise ValueError("Baseline not verified")
            self.fn.__code__ = self.after.code
        elif phase == "rollback":
            self.fn.__code__ = self.before.code
        self.phase = phase
        self.hit = self.verified = False
        # The worker thread runs only the coordinator's probe during this window.
        sys.setprofile(self.observe)

    def verify(self) -> None:
        self.stop_observing()
        self.check()
        if not self.hit:
            raise ValueError("Verification did not hit the target")
        self.verified = True


class ReconfigureWorkerExtension:
    """One local transaction per worker. Changes only run between drained steps."""

    rank: int
    vllm_config: "VllmConfig"
    _active_patch: _Update | None = None
    _pending_update: _Update | None = None

    def inspect_code_binding(self, target: str, kind: Kind) -> dict:
        try:
            _check_engine(self.vllm_config)
            if patch := self._active_patch:
                if target != patch.target or kind != "python":
                    raise ValueError("Restore the active change first")
                patch.check()
                digest = patch.after.digest
            else:
                _, source = _binding(target, kind)
                digest = hashlib.sha256(source.encode()).hexdigest()
        except (ValueError, OSError, SyntaxError, RecursionError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "Cannot read module"
            return {"rank": self.rank, "error": reason}
        return {"rank": self.rank, "base_hash": digest}

    def prepare_code_change(
        self,
        operation_id: str,
        target: str,
        base_hash: str,
        candidate_hash: str,
        candidate: str | None,
    ) -> dict:
        reply = {"rank": self.rank, "ack": f"{operation_id}:prepare"}
        try:
            _check_engine(self.vllm_config)
            if self._pending_update is not None:
                raise ValueError("Another transaction is pending")
            active = self._active_patch
            if candidate is None:
                if active is None or active.target != target:
                    raise ValueError("No matching change to restore")
                pending = _Update(
                    operation_id, target, active.fn, active.after, active.before
                )
            else:
                if active is not None:
                    raise ValueError("Restore the active change first")
                fn, base = _binding(target, "python")
                change = CodeChange(
                    target=target, kind="python", base=base, candidate=candidate
                )
                _, code = change.compile("L0")
                pending = _Update(
                    operation_id,
                    target,
                    fn,
                    _Version(fn.__code__, change.base_hash),
                    _Version(code, change.candidate_hash),
                )
            if (
                pending.before.digest != base_hash
                or pending.after.digest != candidate_hash
            ):
                raise ValueError("Version mismatch")
            pending.start("prepare")
            self._pending_update = pending
            return {**reply, "base_hash": pending.before.digest}
        except (ValueError, OSError, SyntaxError, RecursionError):
            return {**reply, "error": "Prepare failed"}

    def update_code_binding(self, operation_id: str, phase: str) -> dict:
        reply = {"rank": self.rank, "ack": f"{operation_id}:{phase}"}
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
                pending.verify()
            elif phase == "abort" and pending.phase == "prepare":
                pending.stop_observing()
                pending.check()
                self._pending_update = None
            elif (
                phase == "finalize" and pending.verified and pending.phase != "prepare"
            ):
                pending.check()
                if pending.phase == "commit":
                    self._active_patch = None if self._active_patch else pending
                self._pending_update = None
            else:
                raise ValueError("Invalid transaction phase")
            return {**reply, "base_hash": pending.current.digest}
        except ValueError as exc:
            return {**reply, "error": str(exc)}
