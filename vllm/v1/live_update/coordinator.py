# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exclusive, single-frontend coordinator for eager Python worker updates."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import uuid4

from vllm.engine.protocol import EngineClient
from vllm.exceptions import GenerationError, GracefulHTTPError, VLLMClientError
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.exceptions import EngineGenerateError
from vllm.v1.live_update.plan import (
    CodeChange,
    CodePlan,
    Level,
    RankError,
    _check_engine,
    _check_ranks,
    plan_code_change,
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
    plan: CodePlan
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
            p = self.active.plan
            code.append(
                {
                    "target": p.target,
                    "kind": "python",
                    "base_hash": p.base_hash,
                    "artifact_sha256": p.candidate_hash,
                }
            )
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
        change: CodeChange | None,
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
        # A client disconnect cannot strand a partially committed transaction.
        self.operation = asyncio.create_task(
            self._run(change, operation_id, dry_run, max_level, verify or Probe())
        )
        self.operation.add_done_callback(self._completed)
        return await asyncio.shield(self.operation)

    def _completed(self, task: asyncio.Task) -> None:
        self.operation = None
        if not task.cancelled():
            task.exception()

    async def _run(
        self,
        change: CodeChange | None,
        op: str,
        dry_run: bool,
        max_level: Level,
        probe: Probe,
    ) -> dict:
        if change is not None:
            if self.active:
                raise ConflictError("Restore the active change first")
            plan = await plan_code_change(self.engine, change, max_level=max_level)
        else:
            if self.active is None:
                raise ConflictError("No active change to restore")
            p = self.active.plan
            replies = await self.engine.collective_rpc(
                "inspect_code_binding", args=(p.target, "python")
            )
            _check_ranks(replies, self.size, p.candidate_hash)
            plan = CodePlan(p.target, "L0", p.candidate_hash, p.base_hash, p.ranks)
            probe = self.active.restore_probe
        result = {
            "operation_id": op,
            "level": plan.level,
            "ranks": list(plan.ranks),
            "base_hash": plan.base_hash,
            "candidate_hash": plan.candidate_hash,
            "revision": self.revision,
            "outcome": "planned",
        }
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
        if plan.level != "L0":
            raise ValueError("Only L0 can be applied")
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
                    outcome = await self._transaction(tx, plan, change, probe)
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
        self, op: str, plan: CodePlan, change: CodeChange | None, probe: Probe
    ) -> str:
        async def step(phase: str, digest: str | None) -> None:
            replies = await self.engine.collective_rpc(
                "update_code_binding", args=(op, phase)
            )
            _check_ranks(replies, self.size, digest, ack=f"{op}:{phase}")

        async def probe_version(digest: str) -> int:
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
            await step("verify", digest)
            return actual

        await self.engine.pause_generation(mode="wait")
        replies = await self.engine.collective_rpc(
            "prepare_code_change",
            args=(
                op,
                plan.target,
                plan.base_hash,
                plan.candidate_hash,
                change.candidate if change else None,
            ),
        )
        try:
            _check_ranks(replies, self.size, plan.base_hash, ack=f"{op}:prepare")
            before = await probe_version(plan.base_hash)
        except RankError:
            await step("abort", None)
            await self.engine.resume_generation()
            return "rejected"

        expected = probe.expected_token_id
        if expected is None:
            expected = before
        try:
            await step("commit", plan.candidate_hash)
            accepted = await probe_version(plan.candidate_hash) == expected
        except RankError:
            accepted = False

        if not accepted:
            await step("rollback", plan.base_hash)
            if await probe_version(plan.base_hash) != before:
                raise RuntimeError("Rollback verification failed")
        await step("finalize", plan.candidate_hash if accepted else plan.base_hash)
        await self.engine.resume_generation()
        if not accepted:
            return "rolled_back"
        self.active = (
            _Active(plan, Probe(probe.prompt_token_ids, before)) if change else None
        )
        self.revision += 1
        return "applied" if change else "restored"
