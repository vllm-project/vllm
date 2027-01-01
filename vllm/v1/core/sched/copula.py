# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side group tracking and lazy forking for strict-independence Copula."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.core.sched.utils import check_sequence_repetition
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.metrics.stats import PrefillStats
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

CopulaLane = tuple[str, int]  # (req_id, int64 seed)


@dataclass(slots=True)
class CopulaGroup:
    followers: list[CopulaLane]
    dirty: bool = True


def check_fork_stop(
    parent: Request, prefix_output_len: int, token_id: int, max_model_len: int
) -> tuple[FinishReason | None, int | str | None]:
    """Match `vllm.v1.core.sched.utils.check_stop` for a diverged follower token."""
    params = parent.sampling_params
    assert params is not None
    if token_id == params.eos_token_id:
        return FinishReason.STOP, None
    if token_id in params.stop_token_ids_set:
        return FinishReason.STOP, token_id

    new_len = prefix_output_len + 1
    if (
        parent.num_prompt_tokens + new_len >= max_model_len
        or new_len >= parent.max_tokens
    ):
        return FinishReason.LENGTH, None
    if new_len >= params.min_tokens and params.repetition_detection is not None:
        candidate = [*parent.output_token_ids[:prefix_output_len], token_id]
        if check_sequence_repetition(candidate, params.repetition_detection):
            return FinishReason.REPETITION, "repetition_detected"
    return None, None


class CopulaGroupManager:
    """Tracks strict-independence Copula groups and lazily forks on divergence."""

    def __init__(self) -> None:
        self._groups: dict[str, CopulaGroup] = {}
        self._follower_to_leader: dict[str, str] = {}
        self._pending_clears: set[str] = set()
        self._step_snapshots: dict[int, dict[str, tuple[str, ...]]] = {}

    @property
    def has_groups(self) -> bool:
        return bool(self._groups or self._pending_clears or self._step_snapshots)

    def has_follower(self, req_id: str) -> bool:
        return req_id in self._follower_to_leader

    def register_request(self, request: Request) -> None:
        lanes = request.copula_lanes
        if not lanes:
            return
        request.copula_lanes = None
        rid = request.request_id
        self._pending_clears.discard(rid)
        self._groups[rid] = CopulaGroup(list(lanes), dirty=True)
        for fid, _ in lanes:
            self._follower_to_leader[fid] = rid

    def prepare_scheduled_step(self, scheduler_output: SchedulerOutput) -> None:
        """Emit sparse worker seed updates and snapshot follower order for async."""
        if not self._groups and not self._pending_clears:
            return
        new_req_ids = {req.req_id for req in scheduler_output.scheduled_new_reqs}
        updates: dict[str, list[int]] = {}
        snapshot: dict[str, tuple[str, ...]] = {}
        for req_id in scheduler_output.num_scheduled_tokens:
            if (group := self._groups.get(req_id)) is not None:
                snapshot[req_id] = tuple(fid for fid, _ in group.followers)
                if group.dirty or req_id in new_req_ids:
                    updates[req_id] = [seed for _, seed in group.followers]
                    group.dirty = False
            elif req_id in self._pending_clears:
                updates[req_id] = []
                self._pending_clears.discard(req_id)
        if self._pending_clears and scheduler_output.finished_req_ids:
            self._pending_clears.difference_update(scheduler_output.finished_req_ids)
        if updates:
            scheduler_output.copula_follower_seeds = updates
        if snapshot:
            self._step_snapshots[id(scheduler_output)] = snapshot

    def pop_step_snapshot(
        self, scheduler_output: SchedulerOutput
    ) -> dict[str, tuple[str, ...]] | None:
        return self._step_snapshots.pop(id(scheduler_output), None)

    @staticmethod
    def _make_output(
        req_id: str,
        token_id: int,
        finish_reason: FinishReason | None,
        stop_reason: int | str | None,
        leader_output: EngineCoreOutput,
    ) -> EngineCoreOutput:
        ps = leader_output.prefill_stats
        return EngineCoreOutput(
            request_id=req_id,
            new_token_ids=[token_id],
            finish_reason=finish_reason,
            stop_reason=stop_reason,
            prefill_stats=copy(ps) if ps is not None else None,
            trace_headers=leader_output.trace_headers,
        )

    def process_leader_step(
        self,
        leader: Request,
        leader_output: EngineCoreOutput,
        prefix_output_len: int,
        leader_stopped: bool,
        scheduled_follower_ids: tuple[str, ...],
        copula_tokens: dict[str, list[int]] | None,
        max_model_len: int,
        client_outputs: list[EngineCoreOutput],
        forked_requests: list[Request],
    ) -> None:
        """Resolve one sampled step for a leader's active Copula followers."""
        req_id = leader.request_id
        group = self._groups.get(req_id)
        if group is None or copula_tokens is None or req_id not in copula_tokens:
            return

        follower_tokens = copula_tokens[req_id]
        assert len(follower_tokens) == len(scheduled_follower_ids)
        leader_token = leader_output.new_token_ids[0]
        active_map = dict(group.followers)
        staying: list[CopulaLane] = []
        diverged: dict[int, list[CopulaLane]] = defaultdict(list)

        for fid, tok in zip(scheduled_follower_ids, follower_tokens, strict=True):
            if (seed := active_map.get(fid)) is None:
                continue  # Already forked or aborted in an earlier async step.
            (staying if tok == leader_token else diverged[tok]).append((fid, seed))

        for fid, _ in staying:
            client_outputs.append(
                self._make_output(
                    fid,
                    leader_token,
                    leader_output.finish_reason,
                    leader_output.stop_reason,
                    leader_output,
                )
            )
            if leader_stopped:
                self._follower_to_leader.pop(fid, None)

        prefix = list(leader.output_token_ids[:prefix_output_len]) if diverged else []
        for other_tok, lanes in diverged.items():
            finish, stop = check_fork_stop(
                leader, prefix_output_len, other_tok, max_model_len
            )
            for fid, _ in lanes:
                self._follower_to_leader.pop(fid, None)
                client_outputs.append(
                    self._make_output(fid, other_tok, finish, stop, leader_output)
                )
            if finish is None:
                forked_requests.append(
                    self._make_forked_request(
                        leader, lanes[0], lanes[1:], [*prefix, other_tok]
                    )
                )

        if leader_stopped or not staying:
            self._groups.pop(req_id, None)
            if not leader_stopped:
                self._pending_clears.add(req_id)
        elif len(staying) < len(group.followers):
            group.followers = staying
            group.dirty = True

    @staticmethod
    def _make_forked_request(
        parent: Request,
        new_leader: CopulaLane,
        remaining_followers: list[CopulaLane],
        output_token_ids: list[int],
    ) -> Request:
        assert parent.sampling_params is not None
        fork_params = copy(parent.sampling_params)
        fork_params.seed = new_leader[1]
        fork_req = Request(
            request_id=new_leader[0],
            client_index=parent.client_index,
            prompt_token_ids=(
                list(parent.prompt_token_ids)
                if parent.prompt_token_ids is not None
                else None
            ),
            prompt_embeds=parent.prompt_embeds,
            prompt_is_token_ids=parent.prompt_is_token_ids,
            mm_features=parent.mm_features,
            sampling_params=fork_params,
            pooling_params=None,
            arrival_time=parent.arrival_time,
            lora_request=parent.lora_request,
            cache_salt=parent.cache_salt,
            priority=parent.priority,
            trace_headers=parent.trace_headers,
            block_hasher=parent._block_hasher,
            session_id=parent.session_id,
            kv_hints=parent.kv_hints,
            copula_lanes=remaining_followers or None,
        )
        if output_token_ids:
            fork_req.append_output_token_ids(output_token_ids)
        fork_req.prefill_stats = None  # Reported on step 1.
        return fork_req

    def handle_finish_requests(
        self,
        request_ids: Iterable[str] | None,
        requests_by_id: dict[str, Request],
    ) -> list[Request]:
        """Handle external aborts touching Copula followers or leaders."""
        if not self._groups:
            return []
        if request_ids is None:
            for store in (
                self._groups,
                self._follower_to_leader,
                self._pending_clears,
                self._step_snapshots,
            ):
                store.clear()
            return []

        req_id_set = set(request_ids)
        affected_leaders = {
            lid
            for rid in req_id_set
            if (lid := self._follower_to_leader.pop(rid, None)) is not None
        }
        for lid in affected_leaders:
            if (group := self._groups.get(lid)) is None:
                continue
            group.followers = [ln for ln in group.followers if ln[0] not in req_id_set]
            if not group.followers:
                self._groups.pop(lid, None)
                self._pending_clears.add(lid)
            else:
                group.dirty = True

        promoted: list[Request] = []
        for rid in req_id_set:
            if (group := self._groups.pop(rid, None)) is None:
                continue
            self._pending_clears.discard(rid)
            for fid, _ in group.followers:
                self._follower_to_leader.pop(fid, None)
            leader = requests_by_id.get(rid)
            if leader is not None and not leader.is_finished() and group.followers:
                fork = self._make_forked_request(
                    leader,
                    group.followers[0],
                    group.followers[1:],
                    list(leader.output_token_ids),
                )
                if leader.num_output_tokens == 0:
                    fork.prefill_stats = PrefillStats()
                promoted.append(fork)
        return promoted
