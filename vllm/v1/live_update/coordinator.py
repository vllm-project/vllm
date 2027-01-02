# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exclusive, single-frontend coordinator for eager Python worker updates."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from uuid import uuid4

from vllm.engine.protocol import EngineClient
from vllm.exceptions import GenerationError, GracefulHTTPError, VLLMClientError
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.exceptions import EngineGenerateError
from vllm.v1.live_update.plan import (
    MAX_MODULES,
    CodeChange,
    CodePlan,
    Level,
    RankError,
    _check_affected,
    _check_engine,
    _check_ranks,
    plan_code_change,
    version,
)

logger = init_logger(__name__)


class ConflictError(Exception):
    """The caller's view of the engine is stale or another writer owns it."""


class UnavailableError(Exception):
    """Recovery could not be verified. Keep admission closed until restart."""


@dataclass(frozen=True)
class Probe:
    prompt_token_ids: tuple[int, ...] = (1,)
    expected_token_id: int | None = None


@dataclass(frozen=True)
class _Active:
    plans: tuple[CodePlan, ...]
    restore_probe: Probe


class LiveUpdateCoordinator:
    """Owns admission, transaction ordering and the published revision."""

    def __init__(self, engine: EngineClient):
        self.engine = engine
        self.size = _check_engine(engine.vllm_config)
        self.instance_id = uuid4().hex
        self.revision = 0
        self.active: _Active | None = None
        self.failed = False
        self.operation: asyncio.Task | None = None
        self.last_result: dict | None = None
        self.ready = asyncio.Event()
        self.ready.set()
        self.idle = asyncio.Event()
        self.idle.set()
        self.in_flight = 0

    @asynccontextmanager
    async def admit(self):
        """Hold admission until the last streaming response byte is sent."""
        while not self.ready.is_set():
            await self.ready.wait()
        if self.failed:
            raise UnavailableError
        self.in_flight += 1
        self.idle.clear()
        try:
            yield
        finally:
            self.in_flight -= 1
            if self.in_flight == 0:
                self.idle.set()

    def status(self) -> dict:
        code = []
        if self.active:
            for p in self.active.plans:
                entry = {
                    "target": p.target,
                    "kind": p.kind,
                    "base_hash": p.base_hash,
                    "artifact_sha256": p.candidate_hash,
                }
                if p.mode == "structural":
                    entry["mode"] = p.mode
                code.append(entry)
        return {
            "instance_id": self.instance_id,
            "revision": self.revision,
            "spec": {"code": code},
            "busy": self.operation is not None,
            "admission_closed": self.failed or not self.ready.is_set(),
            "in_flight": self.in_flight,
            "restart_required": self.failed,
            "last_result": self.last_result,
        }

    async def update(
        self,
        change: CodeChange | tuple[CodeChange, ...] | None,
        *,
        expected_instance_id: str,
        expected_revision: int,
        operation_id: str,
        dry_run: bool = True,
        max_level: Level = "L0",
        verify: Probe | None = None,
    ) -> dict:
        if self.failed:
            raise UnavailableError
        if (
            expected_instance_id != self.instance_id
            or expected_revision != self.revision
        ):
            raise ConflictError("Engine instance or revision changed")
        if self.operation is not None:
            raise ConflictError("Another update is in progress")
        if self.last_result and self.last_result["operation_id"] == operation_id:
            raise ConflictError("Operation ID already used")
        changes = (change,) if isinstance(change, CodeChange) else change or ()
        if len(changes) > MAX_MODULES or (
            len(changes) > 1
            and (
                any(c.mode != "structural" for c in changes)
                or len({c.target.partition(":")[0] for c in changes}) != len(changes)
            )
        ):
            raise ValueError("Expected one structural artifact per module")
        # A client disconnect cannot strand a partially committed transaction.
        self.operation = asyncio.create_task(
            self._run(changes, operation_id, dry_run, max_level, verify or Probe())
        )
        self.operation.add_done_callback(self._completed)
        return await asyncio.shield(self.operation)

    def _completed(self, task: asyncio.Task) -> None:
        self.operation = None
        if not task.cancelled():
            task.exception()

    async def _run(
        self,
        changes: tuple[CodeChange, ...],
        op: str,
        dry_run: bool,
        max_level: Level,
        probe: Probe,
    ) -> dict:
        if changes:
            if self.active:
                raise ConflictError("Restore the active change first")
            plans = tuple(
                [
                    await plan_code_change(self.engine, change, max_level=max_level)
                    for change in changes
                ]
            )
        else:
            if self.active is None:
                raise ConflictError("No active change to restore")
            plans = self.active.plans
            for p in plans:
                replies = await self.engine.collective_rpc(
                    "inspect_code_binding", args=(p.target, p.kind)
                )
                _check_ranks(replies, self.size, p.candidate_hash)
                if p.level == "L1":
                    affected = _check_affected(replies, p.target)
                    plans = (replace(p, affected=affected),)
            probe = self.active.restore_probe
        base = version(tuple(p.base_hash for p in plans))
        candidate = version(tuple(p.candidate_hash for p in plans))
        if not changes:
            base, candidate = candidate, base
        plan = plans[0]
        result: dict = {
            "operation_id": op,
            "level": plan.level,
            "ranks": list(plan.ranks),
            "base_hash": base,
            "candidate_hash": candidate,
            "revision": self.revision,
            "outcome": "planned",
        }
        if plan.mode == "structural":
            result["modules"] = [
                {"target": p.target, "changed": list(p.changed), "added": list(p.added)}
                for p in plans
            ]
        if plan.level == "L1":
            if max_level != "L1":
                raise ValueError("Triton change requires L1")
            result["affected"] = list(plan.affected)
        model = self.engine.vllm_config.model_config
        tokens = probe.prompt_token_ids
        if not 1 <= len(tokens) < model.max_model_len or any(
            not 0 <= token < model.get_vocab_size() for token in tokens
        ):
            raise ValueError("Invalid verification tokens")
        if probe.expected_token_id is not None and not (
            0 <= probe.expected_token_id < model.get_vocab_size()
        ):
            raise ValueError("Invalid expected token")
        if dry_run:
            return result
        self.ready.clear()
        try:
            try:
                await asyncio.wait_for(self.idle.wait(), timeout=60)
            except TimeoutError:
                raise ConflictError("Requests did not drain") from None
            if await self.engine.is_paused():
                raise ConflictError("Engine is already paused")
            try:
                async with asyncio.timeout(120):
                    tx = f"{self.revision}:{op}"
                    outcome = await self._transaction(
                        tx, plans, changes, base, candidate, probe, result
                    )
            except asyncio.CancelledError:
                self.failed = True
                raise
            except Exception:
                self.failed = True
                logger.exception("Uncertain worker state, restart required")
                raise UnavailableError from None
            result.update(outcome=outcome, revision=self.revision)
            if outcome != "rejected":
                result["verified_ranks"] = list(plan.ranks)
            self.last_result = result
            return result
        finally:
            self.ready.set()

    async def _sample(self, probe: Probe) -> int | None:
        params = SamplingParams(max_tokens=1, temperature=0, detokenize=False)
        async for output in self.engine.generate(
            prompt={"prompt_token_ids": list(probe.prompt_token_ids)},
            sampling_params=params,
            request_id=f"live-update-{uuid4().hex}",
        ):
            if output.finished and output.outputs and output.outputs[0].token_ids:
                return output.outputs[0].token_ids[0]
        return None

    async def _transaction(
        self,
        op: str,
        plans: tuple[CodePlan, ...],
        changes: tuple[CodeChange, ...],
        base: str,
        candidate: str,
        probe: Probe,
        result: dict,
    ) -> str:
        plan = plans[0]

        async def step(phase: str, digest: str | None) -> list[dict]:
            replies = await self.engine.collective_rpc(
                "update_code_binding", args=(op, phase)
            )
            _check_ranks(replies, self.size, digest, ack=f"{op}:{phase}")
            return replies

        async def probe_version(digest: str, stage: str) -> int:
            await self.engine.resume_generation()
            try:
                actual = await self._sample(probe)
            except (
                VLLMClientError,
                GracefulHTTPError,
                GenerationError,
                EngineGenerateError,
            ):
                actual = None
            await self.engine.pause_generation(mode="wait")
            if actual is None:
                raise RankError("Verification request did not produce a token")
            replies = await step("verify", digest)
            if plan.level == "L1":
                if not all(r.get("launches") for r in replies):
                    raise RankError("Missing Triton launch evidence")
                result.setdefault("probes", {})[stage] = [
                    {"rank": r["rank"], "launches": r["launches"]} for r in replies
                ]
            return actual

        await self.engine.pause_generation(mode="wait")
        replies = await self.engine.collective_rpc(
            "prepare_code_change",
            args=(
                op,
                base,
                candidate,
                [(c.target, c.mode, c.candidate) for c in changes],
                plan.kind,
                plan.affected,
            ),
        )
        try:
            _check_ranks(replies, self.size, base, ack=f"{op}:prepare")
            before = await probe_version(base, "before")
        except RankError:
            await step("abort", None)
            await self.engine.resume_generation()
            return "rejected"

        expected = probe.expected_token_id
        if expected is None:
            expected = before
        try:
            await step("commit", candidate)
            accepted = await probe_version(candidate, "after") == expected
        except RankError:
            accepted = False

        if not accepted:
            await step("rollback", base)
            if await probe_version(base, "rollback") != before:
                raise RuntimeError("Rollback verification failed")
        await step("finalize", candidate if accepted else base)
        await self.engine.resume_generation()
        if not accepted:
            return "rolled_back"
        self.active = (
            _Active(plans, Probe(probe.prompt_token_ids, before)) if changes else None
        )
        self.revision += 1
        return "applied" if changes else "restored"
