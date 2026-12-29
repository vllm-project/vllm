# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only preflight for updates to loaded worker modules."""

import ast
import asyncio
import hashlib
import inspect
from dataclasses import dataclass, field
from types import CodeType
from typing import TYPE_CHECKING, Literal

from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.live_update.structure import Edits, function_code

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.engine.protocol import EngineClient

Level = Literal["L0", "L1"]
Kind = Literal["python", "triton"]
Mode = Literal["body", "structural"]
WORKER_EXTENSION = "vllm.v1.live_update.worker.LiveUpdateWorkerExtension"
_MAX_SOURCE_BYTES = 256 * 1024
MAX_MODULES = 4


def version(hashes: tuple[str, ...]) -> str:
    if len(hashes) == 1:
        return hashes[0]
    return hashlib.sha256("".join(hashes).encode()).hexdigest()


def _split_target(target: str) -> tuple[str, list[str]]:
    module, _, name = target.partition(":")
    names = name.split(".")
    if (
        not module.startswith("vllm.v1.worker.")
        or len(names) > 2
        or any(not part.isidentifier() for part in [*module.split("."), *names])
        or any(part.startswith("__") for part in names)
    ):
        raise ValueError("Expected a vllm.v1.worker function or method")
    return module, names


def _compile(source: str | ast.Module) -> CodeType:
    return compile(source, "<live-update>", "exec", dont_inherit=True)


def _function_node(module: ast.Module, names: list[str]) -> ast.FunctionDef:
    scope: ast.Module | ast.ClassDef = module
    if len(names) == 2:
        classes = [
            node
            for node in module.body
            if isinstance(node, ast.ClassDef) and node.name == names[0]
        ]
        if len(classes) != 1:
            raise ValueError("Expected one top-level class")
        scope = classes[0]
    functions = [
        node
        for node in scope.body
        if isinstance(node, ast.FunctionDef) and node.name == names[-1]
    ]
    if len(functions) != 1:
        raise ValueError("Expected one direct synchronous function or method")
    return functions[0]


@dataclass(frozen=True, kw_only=True)
class CodeChange:
    """Full UTF-8 module snapshots resolved by the trusted Python caller."""

    kind: Kind
    target: str
    base: str = field(repr=False)
    candidate: str = field(repr=False)
    mode: Mode = "body"

    @property
    def base_hash(self) -> str:
        return hashlib.sha256(self.base.encode()).hexdigest()

    @property
    def candidate_hash(self) -> str:
        return hashlib.sha256(self.candidate.encode()).hexdigest()

    def compile(self, max_level: Level = "L1") -> tuple[Level, Edits]:
        """Validate the edit independently of worker state or graph capture."""
        _, names = _split_target(self.target)
        if self.kind not in ("python", "triton") or max_level not in ("L0", "L1"):
            raise ValueError("Unsupported kind or max_level")
        for source in (self.base, self.candidate):
            if (
                len(source) > _MAX_SOURCE_BYTES
                or len(source.encode()) > _MAX_SOURCE_BYTES
            ):
                raise ValueError("Module exceeds size limit")
        try:
            before, after = ast.parse(self.base), ast.parse(self.candidate)
            original = _compile(before)
            edits = Edits(_compile(after))
            name = ".".join(names)
            if self.mode == "structural" and self.kind == "python":
                edits.discover(before.body, after.body)
                edits.validate(original, name)
                return "L0", edits
            if self.mode != "body":
                raise ValueError("Only Python supports structural updates")
            old, new = _function_node(before, names), _function_node(after, names)
            old_code = function_code(original, name)
            new_code = function_code(edits.code, name)
        except (SyntaxError, RecursionError):
            raise ValueError("Invalid module source") from None

        if (
            old_code.co_flags & inspect.CO_GENERATOR
            or old_code.co_flags != new_code.co_flags
            or old_code.co_freevars != new_code.co_freevars
        ):
            raise ValueError("Unsupported generator or closure change")
        if ast.dump(old) == ast.dump(new):
            raise ValueError("No change to the target")
        body, new.body = new.body, old.body
        if ast.dump(before) != ast.dump(after):
            raise ValueError("Only the target body may change")
        new.body = body
        edits.changed[name] = new
        if self.kind == "python":
            if old.decorator_list:
                raise ValueError("Expected an undecorated Python function")
            return "L0", edits
        decorators = [
            ast.unparse(d.func if isinstance(d, ast.Call) else d)
            for d in old.decorator_list
        ]
        if (
            len(names) != 1
            or decorators[-1:] != ["triton.jit"]
            or set(decorators[:-1]) - {"triton.autotune", "triton.heuristics"}
        ):
            raise ValueError("Expected a top-level @triton.jit function")
        if max_level == "L0":
            raise ValueError("Triton change requires L1")
        return "L1", edits


@dataclass(frozen=True)
class CodePlan:
    target: str
    level: Level
    base_hash: str
    candidate_hash: str
    ranks: tuple[int, ...]
    mode: Mode = "body"
    changed: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    affected: tuple[str, ...] = ()

    @property
    def kind(self) -> Kind:
        return "triton" if self.level == "L1" else "python"


def _check_engine(config: "VllmConfig") -> int:
    from vllm import envs

    if envs.VLLM_SERVER_DEV_MODE:
        raise ValueError("Live Update cannot be combined with server dev mode")
    parallel = config.parallel_config
    if parallel.worker_extension_cls != WORKER_EXTENSION:
        raise ValueError(f"Set worker_extension_cls={WORKER_EXTENSION!r} at launch")
    if (
        parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise ValueError("Only one engine core with tensor parallelism is supported")
    if config.kv_transfer_config is not None:
        raise ValueError("KV transfer is unsupported")
    compilation = config.compilation_config
    if compilation.cudagraph_mode != CUDAGraphMode.NONE:
        raise ValueError("CUDA graph invalidation requires L2")
    if (
        not config.model_config.enforce_eager
        or compilation.mode != CompilationMode.NONE
    ):
        raise ValueError("Only eager execution is supported")
    return parallel.tensor_parallel_size


class RankError(ValueError):
    """A collective returned an incomplete or negative acknowledgement."""


def _check_ranks(
    replies: list[dict], size: int, base_hash: str | None, *, ack: str | None = None
) -> tuple[int, ...]:
    ranks = tuple(range(size))
    received = [reply.get("rank") for reply in replies]
    if (
        len(received) != size
        or any(type(rank) is not int for rank in received)
        or set(received) != set(ranks)
    ):
        raise RankError(f"Expected one reply from each rank in {ranks}")
    for reply in replies:
        if ack is not None and reply.get("ack") != ack:
            raise RuntimeError("Unexpected transaction or phase in worker reply")
        if "error" in reply or (
            base_hash is not None and reply.get("base_hash") != base_hash
        ):
            reason = reply.get("error", "Base hash mismatch")
            raise RankError(f"Rank {reply['rank']}: {reason}")
    return ranks


def _check_affected(replies: list[dict], target: str) -> tuple[str, ...]:
    affected = tuple(replies[0].get("affected", ()))
    if target not in affected or any(
        tuple(r.get("affected", ())) != affected for r in replies
    ):
        raise RankError("Triton dependencies differ across ranks")
    return affected


async def plan_code_change(
    engine: "EngineClient", change: CodeChange, *, max_level: Level = "L1"
) -> CodePlan:
    """Dry run only. No pause, candidate execution, or binding changes."""
    size = _check_engine(engine.vllm_config)
    level, edits = await asyncio.to_thread(change.compile, max_level)
    structural = change.mode == "structural"
    replies = await engine.collective_rpc(
        "inspect_code_binding",
        args=(change.target, change.kind, change.candidate if structural else None),
    )
    base_hash = change.base_hash
    ranks = _check_ranks(replies, size, base_hash)
    return CodePlan(
        change.target,
        level,
        base_hash,
        change.candidate_hash,
        ranks,
        change.mode,
        tuple(edits.changed) if structural else (),
        tuple(edits.added),
        _check_affected(replies, change.target) if level == "L1" else (),
    )
