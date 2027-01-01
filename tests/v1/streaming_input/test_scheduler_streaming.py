# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from collections import deque
from typing import TypedDict

import numpy as np
import pytest

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from tests.v1.core.utils import create_scheduler, mock_kv
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    hash_block_tokens,
    init_none_hash,
)
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.outputs import (
    DraftTokenIds,
    KVConnectorOutput,
    LogprobsLists,
    ModelRunnerOutput,
)
from vllm.v1.request import Request, RequestStatus, StreamingUpdate

STOP_TOKEN = 128001


class CachedState(TypedDict):
    """The subset of request state the model runner is simulated to cache."""

    req_id: str
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    num_computed_tokens: int


class DummyRequest(Request):
    def __init__(
        self,
        request_id,
        resumable=True,
        prompt_token_ids=None,
        mm_features: list[MultiModalFeatureSpec] | None = None,
        max_tokens: int | None = 16,
    ):
        super().__init__(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids if prompt_token_ids is not None else [],
            sampling_params=SamplingParams(
                stop_token_ids=[STOP_TOKEN], max_tokens=max_tokens
            ),
            pooling_params=None,
            mm_features=mm_features,
            resumable=resumable,
        )


def _stop_output(*request_ids: str) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=list(request_ids),
        sampled_token_ids=[[STOP_TOKEN] for _ in request_ids],
    )


class TestStreamingScheduler(unittest.TestCase):
    def test_resumed_sessions_make_progress_under_kv_pressure(self):
        """Sessions whose continuations cannot all fit must not deadlock:
        one is scheduled while a peer's retained blocks are reclaimed."""
        scheduler = create_scheduler(num_blocks=6)
        sessions = [
            DummyRequest(f"session-{i}", prompt_token_ids=[i + 1] * 32)
            for i in range(2)
        ]
        for session in sessions:
            scheduler.add_request(session)

        first = scheduler.schedule()
        assert set(first.num_scheduled_tokens) == {s.request_id for s in sessions}
        scheduler.update_from_output(
            first, _stop_output(*(s.request_id for s in sessions))
        )
        assert all(
            s.status == RequestStatus.WAITING_FOR_STREAMING_REQ for s in sessions
        )

        # Both sessions resume with continuations that do not fit together.
        for session in sessions:
            scheduler.add_request(
                DummyRequest(session.request_id, prompt_token_ids=[9] * 32)
            )
        assert all(s.status == RequestStatus.WAITING for s in sessions)
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() < 2

        # One session is scheduled; the other's retained blocks are reclaimed.
        resumed = scheduler.schedule()
        assert set(resumed.num_scheduled_tokens) == {sessions[0].request_id}
        assert resumed.preempted_req_ids == {sessions[1].request_id}
        victim = sessions[1]
        assert victim.num_computed_tokens == 0
        assert victim in scheduler.waiting
        assert victim not in scheduler.kv_holding_waiting

        # The scheduled session stops and parks; the reclaimed session then
        # fully recomputes with its tokens intact.
        scheduler.update_from_output(resumed, _stop_output(sessions[0].request_id))
        assert list(victim.all_token_ids) == [2] * 32 + [9] * 32
        recomputed = scheduler.schedule()
        assert recomputed.num_scheduled_tokens == {victim.request_id: 64}
        assert recomputed.preempted_req_ids == {sessions[0].request_id}
        scheduler.update_from_output(recomputed, _stop_output(victim.request_id))
        assert list(victim.all_token_ids) == [2] * 32 + [9] * 32 + [STOP_TOKEN]

        # Close the victim's stream; the other session (paused, reclaimed)
        # resumes and recomputes from scratch as well.
        scheduler.add_request(
            DummyRequest(
                victim.request_id, prompt_token_ids=[0], resumable=False, max_tokens=1
            )
        )
        assert victim.status == RequestStatus.FINISHED_ABORTED

        paused = sessions[0]
        scheduler.add_request(
            DummyRequest(paused.request_id, prompt_token_ids=[7] * 16)
        )
        assert list(paused.all_token_ids) == [1] * 32 + [9] * 32 + [7] * 16
        final = scheduler.schedule()
        assert final.num_scheduled_tokens == {paused.request_id: 80}
        scheduler.update_from_output(final, _stop_output(paused.request_id))
        assert list(paused.all_token_ids) == [1] * 32 + [9] * 32 + [7] * 16 + [
            STOP_TOKEN
        ]

    def test_paused_session_reclaimed_for_new_request(self):
        """A paused session's blocks are reclaimed for a new request; the
        session stays WAITING_FOR_STREAMING_REQ and recomputes from scratch
        when its continuation arrives."""
        scheduler = create_scheduler(num_blocks=6)
        session = DummyRequest("session", prompt_token_ids=[1] * 32)
        scheduler.add_request(session)
        scheduler.update_from_output(scheduler.schedule(), _stop_output("session"))
        assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        assert scheduler.num_waiting_for_streaming_input == 1

        # A new request that only fits if the paused session's blocks are
        # freed.
        request = DummyRequest("req", resumable=False, prompt_token_ids=[5] * 64)
        scheduler.add_request(request)
        scheduled = scheduler.schedule()
        assert scheduled.num_scheduled_tokens == {"req": 64}
        assert scheduled.preempted_req_ids == {"session"}
        assert session.num_computed_tokens == 0
        # The reclaim does not touch the streaming-input accounting.
        assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        assert scheduler.num_waiting_for_streaming_input == 1
        assert session in scheduler.waiting
        assert session not in scheduler.kv_holding_waiting

        scheduler.update_from_output(scheduled, _stop_output("req"))
        assert request.status == RequestStatus.FINISHED_STOPPED

        # The continuation folds onto the reclaimed session, which has
        # num_computed_tokens == 0; its prior tokens must be kept.
        scheduler.add_request(DummyRequest("session", prompt_token_ids=[9] * 16))
        assert scheduler.num_waiting_for_streaming_input == 0
        assert list(session.all_token_ids) == [1] * 32 + [9] * 16
        scheduled = scheduler.schedule()
        assert scheduled.num_scheduled_tokens == {"session": 48}
        scheduler.update_from_output(scheduled, _stop_output("session"))
        assert session.num_computed_tokens == 48
        assert list(session.all_token_ids) == [1] * 32 + [9] * 16 + [STOP_TOKEN]

    def test_allocation_failure_without_reclaim_victim(self):
        """Allocation failure with no idle resumable session leaves the
        request waiting and yields an empty schedule."""
        scheduler = create_scheduler(num_blocks=3)
        request = DummyRequest("req", resumable=False, prompt_token_ids=[1] * 48)
        scheduler.add_request(request)

        scheduled = scheduler.schedule()
        assert scheduled.num_scheduled_tokens == {}
        assert not scheduled.preempted_req_ids
        assert request.status == RequestStatus.WAITING
        assert request in scheduler.waiting

    def test_streaming_input_counter_survives_reclaim(self):
        """num_waiting_for_streaming_input and the unfinished-request count
        stay balanced through park, reclaim, resume, and abort."""
        scheduler = create_scheduler(num_blocks=6)
        session = DummyRequest("session", prompt_token_ids=[1] * 32)
        scheduler.add_request(session)
        scheduler.update_from_output(scheduler.schedule(), _stop_output("session"))
        assert scheduler.num_waiting_for_streaming_input == 1
        # A paused session has no runnable work.
        assert scheduler.get_num_unfinished_requests() == 0

        request = DummyRequest("req", resumable=False, prompt_token_ids=[5] * 64)
        scheduler.add_request(request)
        scheduled = scheduler.schedule()
        assert scheduled.preempted_req_ids == {"session"}
        assert scheduler.num_waiting_for_streaming_input == 1
        assert scheduler.get_num_unfinished_requests() == 1
        scheduler.update_from_output(scheduled, _stop_output("req"))

        scheduler.add_request(DummyRequest("session", prompt_token_ids=[9] * 16))
        assert scheduler.num_waiting_for_streaming_input == 0
        assert scheduler.get_num_unfinished_requests() == 1

        scheduler.finish_requests("session", RequestStatus.FINISHED_ABORTED)
        assert scheduler.num_waiting_for_streaming_input == 0
        assert scheduler.get_num_unfinished_requests() == 0
        assert not scheduler.waiting
        assert not scheduler.kv_holding_waiting
        assert not scheduler.deferred_waiting

    def test_chunk_logprobs_do_not_depend_on_continuation_arrival(self):
        """A queued continuation must not change the finishing chunk's logprobs."""
        for continuation_queued in (False, True):
            with self.subTest(continuation_queued=continuation_queued):
                scheduler = create_scheduler()
                session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
                session.sampling_params = SamplingParams(
                    stop_token_ids=[STOP_TOKEN], max_tokens=16, logprobs=0
                )
                scheduler.add_request(session)
                scheduled = scheduler.schedule()

                continuation = DummyRequest("session", prompt_token_ids=[4, 5])
                assert continuation.sampling_params is not None
                assert continuation.sampling_params.logprobs is None
                if continuation_queued:
                    scheduler.add_request(continuation)

                logprobs = LogprobsLists(
                    logprob_token_ids=np.array([[STOP_TOKEN]], dtype=np.int32),
                    logprobs=np.array([[-0.25]], dtype=np.float32),
                    sampled_token_ranks=np.array([1], dtype=np.int32),
                )
                runner_output = ModelRunnerOutput(
                    req_ids=[session.request_id],
                    sampled_token_ids=[[STOP_TOKEN]],
                    logprobs=logprobs,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                )
                outputs = scheduler.update_from_output(scheduled, runner_output)
                client_outputs = outputs[session.client_index]
                [output] = client_outputs.outputs

                if not continuation_queued:
                    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
                    scheduler.add_request(continuation)
                assert session.status == RequestStatus.WAITING
                assert session.sampling_params is continuation.sampling_params
                assert output.new_token_ids == [STOP_TOKEN]
                assert output.finish_reason == FinishReason.STOP
                assert client_outputs.packed_logprobs is not None, (
                    "The finishing chunk requested logprobs; the continuation's "
                    "settings must not suppress them"
                )
                new_logprobs = client_outputs.packed_logprobs.slice_request(0)
                np.testing.assert_array_equal(
                    new_logprobs.logprob_token_ids, logprobs.logprob_token_ids
                )
                np.testing.assert_array_equal(new_logprobs.logprobs, logprobs.logprobs)
                np.testing.assert_array_equal(
                    new_logprobs.sampled_token_ranks,
                    logprobs.sampled_token_ranks,
                )

    def test_add_request(self):
        scheduler = create_scheduler()

        request = DummyRequest(
            request_id="test_request",
            resumable=True,
        )

        scheduler.add_request(request)

        assert "test_request" in scheduler.requests
        assert request.status == RequestStatus.WAITING
        assert len(scheduler.waiting) == 1

        next_request = DummyRequest(
            request_id="test_request",
            resumable=True,
        )
        scheduler.add_request(next_request)

        assert next_request.status == RequestStatus.WAITING
        assert len(scheduler.requests["test_request"].streaming_queue) == 1

    def test_update_request_as_session_max_token(self):
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
        )
        session.append_output_token_ids(10)
        session.num_computed_tokens = len(session.prompt_token_ids)
        session.max_tokens = 2

        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5, 6],
        )
        new_request.sampling_params = SamplingParams(max_tokens=10)
        new_request.max_tokens = 10  # Additional max_tokens from new request

        update = StreamingUpdate.from_request(new_request)
        scheduler._update_request_as_session(session, update)

        assert session.sampling_params is not None
        assert session.sampling_params.max_tokens == 10
        assert session.max_tokens == 10

        session.append_output_token_ids(11)
        session.num_computed_tokens = len(session.prompt_token_ids)

        new_request2 = DummyRequest(
            request_id="session",
            prompt_token_ids=[7, 8, 9],
        )
        new_request2.sampling_params = SamplingParams(max_tokens=4)
        new_request2.max_tokens = 4
        update2 = StreamingUpdate.from_request(new_request2)
        scheduler._update_request_as_session(session, update2)

        assert session.sampling_params is not None
        assert session.sampling_params.max_tokens == 4
        assert session.max_tokens == 4

    def test_update_request_as_session(self):
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
        )
        session.append_output_token_ids(10)
        session.num_computed_tokens = len(session.prompt_token_ids)

        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5, 6],
        )
        new_request.sampling_params = SamplingParams(max_tokens=10)

        update = StreamingUpdate.from_request(new_request)
        scheduler._update_request_as_session(session, update)

        assert session.prompt_token_ids == [1, 2, 3, 4, 5, 6]
        assert session._all_token_ids == [1, 2, 3, 4, 5, 6]
        assert session.sampling_params is not None
        assert session.sampling_params.max_tokens == 10
        assert session.status == RequestStatus.WAITING

    def test_update_request_as_session_with_multimodal(self):
        scheduler = create_scheduler()

        mm_feature = MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="audio",
            identifier="",
            mm_position=PlaceholderRange(offset=1, length=1),
        )
        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
            mm_features=[mm_feature],
        )
        session.append_output_token_ids(10)
        session.num_computed_tokens = len(session.prompt_token_ids)

        mm_feature = MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="audio",
            identifier="",
            mm_position=PlaceholderRange(offset=2, length=1),
        )
        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5, 6, 7],
            mm_features=[mm_feature],
        )
        update = StreamingUpdate.from_request(new_request)
        scheduler._update_request_as_session(session, update)

        assert len(session.mm_features) == 2
        assert session.mm_features[0].mm_position.offset == 1
        # 2 + len([1, 2, 3])
        assert session.mm_features[1].mm_position.offset == 5

    def test_process_streaming_requests_with_finish_session(self):
        """Test that a non-resumable request signals stream completion.

        With the new streaming API, completion is signaled by closing/finishing
        the input generator. When a non-resumable request is added to a session
        in WAITING_FOR_STREAMING_REQ state, the session is finished immediately
        with FINISHED_ABORTED status.
        """
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
            resumable=True,
        )
        scheduler.add_request(session)
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        session.num_computed_tokens = len(session.prompt_token_ids)

        # A non-resumable request signals stream completion
        close_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[0],
            resumable=False,
            max_tokens=1,
        )
        scheduler.add_request(close_request)

        # The session should be immediately finished (stream completed)
        assert session.status == RequestStatus.FINISHED_ABORTED
        # The session should be removed from the scheduler
        assert session.request_id not in scheduler.requests

    def test_streaming_request_session_update(self):
        """Test that a resumable request updates a waiting session directly.

        When a session is in WAITING_FOR_STREAMING_REQ state and a new resumable
        request arrives, the update is applied directly via _update_request_as_session,
        not queued.
        """
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
            resumable=True,
        )
        scheduler.add_request(session)
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        session.append_output_token_ids(10)
        session.num_computed_tokens = len(session.prompt_token_ids)

        next_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5],
            resumable=True,
        )

        scheduler.add_request(next_request)

        # With the new behavior, when session is in WAITING_FOR_STREAMING_REQ,
        # the update is applied directly (not queued), and session status
        # becomes WAITING
        assert session.status == RequestStatus.WAITING
        assert session.prompt_token_ids == [1, 2, 3, 4, 5]

        _ = scheduler.schedule()

        assert session.status == RequestStatus.RUNNING

    def test_streaming_update_overflow_via_queue_drains_to_fitting_update(self):
        scheduler = create_scheduler(max_model_len=8)
        session = DummyRequest("session", prompt_token_ids=[1, 2, 3, 4])
        session.append_output_token_ids([10, 11])
        session.num_computed_tokens = 5
        session.status = RequestStatus.FINISHED_STOPPED
        session.streaming_queue = deque(
            [
                # (6 - 1) + 3 = 8 tokens leaves no room to sample: dropped.
                StreamingUpdate.from_request(
                    DummyRequest("session", prompt_token_ids=[7, 8, 9])
                ),
                StreamingUpdate.from_request(
                    DummyRequest("session", prompt_token_ids=[7, 8])
                ),
            ]
        )
        scheduler.requests[session.request_id] = session

        assert not scheduler._handle_stopped_request(session)

        assert session.status == RequestStatus.WAITING
        assert session.prompt_token_ids == [1, 2, 3, 4, 10, 7, 8]
        assert scheduler.num_waiting_for_streaming_input == 0
        assert scheduler.dropped_streaming_updates == [session]

    def test_update_request_as_session_with_output_tokens(self):
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],  # 3 prompt tokens
        )
        session.append_output_token_ids([10, 11])
        """
        The last output token (11) hasn't been "scheduled" yet, so `num_computed_tokens`
        only includes: 3 prompt + 1 output (the 10) = 4
        """
        session.num_computed_tokens = 4

        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5],
        )

        update = StreamingUpdate.from_request(new_request)
        scheduler._update_request_as_session(session, update)

        # _update_request_as_session keeps computed output tokens (they become
        # part of the prompt) and only discards the final uncomputed sampled
        # token. Computed output token 10 is kept, uncomputed token 11 is
        # discarded.
        assert session._all_token_ids == [1, 2, 3, 10, 4, 5]
        assert session.prompt_token_ids == [1, 2, 3, 10, 4, 5]
        # Output tokens list is cleared
        assert session._output_token_ids == []
        # num_computed_tokens is unchanged (KV cache still valid for computed
        # tokens)
        assert session.num_computed_tokens == 4
        # Verify that the next schedule will only process the new prompt tokens
        # num_new_tokens = num_tokens - num_computed_tokens = 6 - 4 = 2
        num_new_tokens = session.num_tokens - session.num_computed_tokens
        assert num_new_tokens == 2

    def test_update_request_as_session_drops_stale_block_hashes(self):
        """A discarded sampled token must not stay fingerprinted in
        block_hashes (#49377)."""
        init_none_hash(sha256)
        scheduler = create_scheduler()
        hash_block_size = scheduler.hash_block_size

        # hash_block_size - 1 prompt tokens, so the discarded sampled token
        # completes hash block 0.
        prompt = list(range(1, hash_block_size))
        discarded_token = 999
        session = Request(
            request_id="session",
            prompt_token_ids=list(prompt),
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
            block_hasher=get_request_block_hasher(hash_block_size, sha256),
            resumable=True,
        )
        session.append_output_token_ids(discarded_token)
        assert len(session.block_hashes) == 1
        stale_hash = session.block_hashes[0]
        session.num_computed_tokens = len(prompt)

        next_token = 42
        update = StreamingUpdate.from_request(
            DummyRequest(request_id="session", prompt_token_ids=[next_token])
        )
        scheduler._update_request_as_session(session, update)

        assert list(session.all_token_ids) == prompt + [next_token]
        assert len(session.block_hashes) == 1
        expected = hash_block_tokens(
            sha256, kv_cache_utils.NONE_HASH, tuple(prompt + [next_token])
        )
        assert session.block_hashes[0] == expected, (
            "block_hashes[0] does not identify the current token sequence"
        )
        assert session.block_hashes[0] != stale_hash, (
            "block_hashes[0] still fingerprints the discarded sampled token"
        )

    def test_streaming_e2e_lifecycle(self):
        """Comprehensive integration test covering complete streaming request lifecycle
        including scheduler state management and aliasing bug prevention.

        FULL LIFECYCLE:
        ================
        CYCLE 1 (Initial Decode):
        1. Add streaming request (seq_id=0) with prompt tokens [1,2,3]
        2. Schedule() creates NewRequestData with prompt_token_ids
        3. Model runner caches this prompt_token_ids reference (simulated)
        4. Model executes and generates output token 10
        5. update_from_output() appends token 10 to request._all_token_ids
        6. Request transitions to RUNNING state

        CYCLE 2 (Continue Decode):
        7. Schedule() again - request is now in scheduled_cached_reqs (not new)
        8. Model runner uses CACHED state to calculate num_tokens
        9. Model generates output token (STOP_TOKEN)
        10. update_from_output() appends STOP_TOKEN to request._all_token_ids
        11. Request transitions to WAITING_FOR_STREAMING_REQ

        CYCLE 3 (New Streaming Request):
        12. Add new streaming request (seq_id=1) with prompt tokens [4,5]
        13. Scheduler merges into session, creates NewRequestData again
        14. Model runner caches new prompt_token_ids reference
        15. Verify cached state from Cycle 1 wasn't corrupted by mutations

        CRITICAL BUG PREVENTION:
        ========================
        Without .copy() in _create_new_request_data():
        - Cycle 1 Step 3: cached_state["prompt_token_ids"] aliases
            request._all_token_ids
        - Cycle 1 Step 5: When appending token 10, cached state mutates:
            [1,2,3] -> [1,2,3,10]
        - Cycle 2 Step 8: num_tokens = len([1,2,3,10]) + len([10])
            = 5 (WRONG! Should be 4)
        - Cycle 2: Discard logic would see seq_lens=4 < num_tokens=5
            -> INCORRECTLY DISCARDS

        With .copy() in _create_new_request_data():
        - Cycle 1 Step 3: cached_state["prompt_token_ids"] is independent copy
        - Cycle 1 Step 5: Only request._all_token_ids mutates, cached stays [1,2,3]
        - Cycle 2 Step 8: num_tokens = len([1,2,3]) + len([10]) = 4 (CORRECT)
        - Cycle 2: Discard logic works correctly
        """
        scheduler = create_scheduler()

        # ═══════════════════════════════════════════════════════════════════
        # CYCLE 1: Initial Request Scheduling and First Decode
        # ═══════════════════════════════════════════════════════════════════

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
        )
        scheduler.add_request(session)

        # Step 2: Schedule creates NewRequestData
        scheduler_output_cycle1 = scheduler.schedule()

        # Verify request is in scheduled_new_reqs (first time scheduling)
        assert len(scheduler_output_cycle1.scheduled_new_reqs) == 1
        new_req_data_cycle1 = scheduler_output_cycle1.scheduled_new_reqs[0]
        assert new_req_data_cycle1.prompt_token_ids == [1, 2, 3]
        assert (
            scheduler_output_cycle1.num_scheduled_tokens[session.request_id] == 3
        )  # [1, 2, 3]
        assert (
            session.request_id
            not in scheduler_output_cycle1.scheduled_cached_reqs.req_ids
        )

        # Step 3: Simulate model runner caching the prompt_token_ids
        # The model runner makes a copy of prompt_token_ids when adding the request
        cached_state_cycle1: CachedState = {
            "req_id": session.request_id,
            "prompt_token_ids": list(
                new_req_data_cycle1.prompt_token_ids
            ),  # Explicit copy
            "output_token_ids": [],
            "num_computed_tokens": 0,
        }

        # Store original for verification
        original_cached_prompt_cycle1 = cached_state_cycle1["prompt_token_ids"].copy()

        # Step 4-5: Model execution generates token, scheduler updates request
        output_token_1 = 10
        cached_state_cycle1["output_token_ids"].append(output_token_1)

        mro_cycle1 = ModelRunnerOutput(
            req_ids=[session.request_id],
            sampled_token_ids=[[output_token_1]],
            logprobs=None,
            prompt_logprobs_dict={session.request_id: None},
            pooler_output=[],
        )
        session.num_computed_tokens = len(session.prompt_token_ids)
        eco_dict_cycle1 = scheduler.update_from_output(
            scheduler_output_cycle1, mro_cycle1
        )

        # Step 6: Verify request state after Cycle 1
        eco_cycle1 = eco_dict_cycle1[session.client_index].outputs[0]
        assert eco_cycle1.finish_reason is None  # Not stopped yet
        assert session.status == RequestStatus.RUNNING
        assert session in scheduler.running
        assert session._all_token_ids == [1, 2, 3, 10]  # Mutation happened here

        # CRITICAL ASSERTION: Cached prompt_token_ids must NOT have changed
        assert (
            cached_state_cycle1["prompt_token_ids"] == original_cached_prompt_cycle1
        ), (
            f"ALIASING BUG DETECTED in Cycle 1! "
            f"cached_state['prompt_token_ids'] was mutated from "
            f"{original_cached_prompt_cycle1} to "
            f"{cached_state_cycle1['prompt_token_ids']}. "
            f"This means _create_new_request_data() didn't call .copy()!"
        )
        assert cached_state_cycle1["prompt_token_ids"] is not session._all_token_ids, (
            "ALIASING BUG! cached_state['prompt_token_ids'] is the same object as "
            "session._all_token_ids. They must be independent copies."
        )

        # ═══════════════════════════════════════════════════════════════════
        # CYCLE 2: Continue Decoding (Using Cached State)
        # ═══════════════════════════════════════════════════════════════════

        # Step 7: Schedule again - now request uses cached state
        scheduler_output_cycle2 = scheduler.schedule()

        # Verify request is NOT in scheduled_new_reqs (already cached)
        assert not scheduler_output_cycle2.scheduled_new_reqs
        assert (
            session.request_id in scheduler_output_cycle2.scheduled_cached_reqs.req_ids
        )
        assert (
            scheduler_output_cycle2.num_scheduled_tokens[session.request_id] == 1
        )  # Only the output token [10]

        # Step 8: Calculate the cached request's token count.
        # This is where the bug would manifest!
        num_tokens_cycle2 = len(cached_state_cycle1["prompt_token_ids"]) + len(
            cached_state_cycle1["output_token_ids"]
        )

        # CRITICAL ASSERTION: num_tokens must be correct (3 prompt + 1 output = 4)
        # Without .copy(), cached_state["prompt_token_ids"] would be [1,2,3,10]
        # and num_tokens would incorrectly be 5, causing the discard bug
        expected_num_tokens_cycle2 = 4
        assert num_tokens_cycle2 == expected_num_tokens_cycle2, (
            f"DISCARD BUG WOULD TRIGGER! num_tokens calculation is wrong. "
            f"Expected {expected_num_tokens_cycle2}, got {num_tokens_cycle2}. "
            f"cached_state['prompt_token_ids'] = "
            f"{cached_state_cycle1['prompt_token_ids']} (should be [1,2,3], not [1,2,3,"
            f"10]). Without .copy(), this would be 5 = len([1,2,3,10]) + len([10]). "
            f"Discard logic would see: seq_lens={session.num_computed_tokens} "
            f"< num_tokens={num_tokens_cycle2}, triggering incorrect discard!"
        )

        # Step 9-10: Model generates STOP_TOKEN, scheduler updates
        output_token_2 = STOP_TOKEN
        cached_state_cycle1["output_token_ids"].append(output_token_2)

        mro_cycle2 = ModelRunnerOutput(
            req_ids=[session.request_id],
            sampled_token_ids=[[output_token_2]],
            logprobs=None,
            prompt_logprobs_dict={session.request_id: None},
            pooler_output=[],
        )
        eco_dict_cycle2 = scheduler.update_from_output(
            scheduler_output_cycle2, mro_cycle2
        )

        # Step 11: Verify request transitioned to WAITING_FOR_STREAMING_REQ
        eco_cycle2 = eco_dict_cycle2[session.client_index].outputs[0]
        assert eco_cycle2.finish_reason == FinishReason.STOP
        assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        # Sessions paused for streaming input keep their KV blocks, so they
        # live in the kv_holding_waiting queue.
        assert session in scheduler.kv_holding_waiting
        assert session._all_token_ids == [1, 2, 3, 10, STOP_TOKEN]

        # CRITICAL ASSERTION: Cached prompt_token_ids STILL must not have changed
        assert cached_state_cycle1["prompt_token_ids"] == [1, 2, 3], (
            f"ALIASING BUG DETECTED in Cycle 2! "
            f"cached_state['prompt_token_ids'] = "
            f"{cached_state_cycle1['prompt_token_ids']} (should still be [1,2,3]). "
            f"Mutations from update_from_output() leaked through!"
        )

        # ═══════════════════════════════════════════════════════════════════
        # CYCLE 3: New Streaming Request (Session Continuation)
        # ═══════════════════════════════════════════════════════════════════

        # Step 12: Add new streaming request with seq_id=1
        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5],
        )
        scheduler.add_request(new_request)

        # With the new streaming API, when session is in WAITING_FOR_STREAMING_REQ,
        # the update is applied directly via _update_request_as_session (not queued).
        # The session status becomes WAITING after the update is applied.
        assert session.status == RequestStatus.WAITING

        # Step 13: Scheduler schedules the updated session
        scheduler_output_cycle3 = scheduler.schedule()

        # Verify scheduler created NewRequestData with merged prompt_token_ids
        assert len(scheduler_output_cycle3.scheduled_new_reqs) == 1
        assert (
            scheduler_output_cycle3.scheduled_new_reqs[0].prompt_token_ids
            == session.prompt_token_ids
        )
        assert (
            scheduler_output_cycle3.num_scheduled_tokens[session.request_id] == 2
        )  # Only new tokens [4, 5]
        # Computed output tokens are kept (become part of prompt), only the
        # final uncomputed sampled token (STOP_TOKEN) is discarded
        assert session._all_token_ids == [1, 2, 3, 10, 4, 5]
        assert session.prompt_token_ids == [1, 2, 3, 10, 4, 5]  # Includes kept output
        assert session._output_token_ids == []  # Output tokens are cleared

        # Step 14: Model runner caches NEW prompt_token_ids reference
        # The model runner makes a copy of prompt_token_ids when adding the request
        new_req_data_cycle3 = scheduler_output_cycle3.scheduled_new_reqs[0]
        cached_state_cycle3: CachedState = {
            "req_id": session.request_id,
            "prompt_token_ids": list(
                new_req_data_cycle3.prompt_token_ids
            ),  # Explicit copy
            "output_token_ids": [],
            "num_computed_tokens": session.num_computed_tokens,
        }

        # Step 15: FINAL CRITICAL VERIFICATION
        # The old cached state from Cycle 1 must still be unchanged
        assert cached_state_cycle1["prompt_token_ids"] == [1, 2, 3], (
            f"PERSISTENT ALIASING BUG! Even after new scheduling cycle, "
            f"old cached_state was mutated to "
            f"{cached_state_cycle1['prompt_token_ids']}. This proves the aliasing bug "
            f"exists!"
        )

        # The new cached state must be independent
        assert cached_state_cycle3["prompt_token_ids"] is not session._all_token_ids, (
            "ALIASING BUG in Cycle 3! Cached state is aliased to _all_token_ids."
        )

        # Both cached states must be independent of each other
        assert (
            cached_state_cycle1["prompt_token_ids"]
            is not cached_state_cycle3["prompt_token_ids"]
        ), "Cached states from different cycles should be independent objects."


def _model_output(request_id: str, token_ids: list[int]) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=[request_id],
        sampled_token_ids=[token_ids],
        logprobs=None,
        prompt_logprobs_dict={request_id: None},
        pooler_output=[],
    )


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_next_chunk_fully_computed_after_stop_on_accepted_draft(async_scheduling):
    """A stop on an accepted draft trims the step's later tokens. The next
    chunk must still be computed in full rather than landing on positions
    whose KV belongs to the trimmed drafts."""
    scheduler = create_scheduler(
        num_speculative_tokens=2,
        async_scheduling=async_scheduling,
        speculative_method="ngram_gpu" if async_scheduling else None,
    )
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3], max_tokens=2)
    scheduler.add_request(session)
    scheduler.update_from_output(scheduler.schedule(), _model_output("session", [10]))
    scheduler.update_draft_token_ids(DraftTokenIds(["session"], [[11, 12]]))
    # Both drafts are accepted, but max_tokens stops at 11.
    scheduler.update_from_output(
        scheduler.schedule(), _model_output("session", [11, 12, 13])
    )
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    scheduler.add_request(DummyRequest("session", prompt_token_ids=[7, 8]))
    output = scheduler.schedule()

    assert list(session.prompt_token_ids) == [1, 2, 3, 10, 7, 8]
    assert output.num_scheduled_tokens["session"] == 2


@pytest.mark.parametrize("chunk_queued_before_stop", [False, True])
def test_session_resumes_after_stop_while_preempted(chunk_queued_before_stop):
    """A session preempted with a step in flight can stop when that step's
    output is delivered. It must stay schedulable and keep its tokens."""
    scheduler = create_scheduler(async_scheduling=True)
    session = DummyRequest("session", prompt_token_ids=list(range(10)))
    scheduler.add_request(session)
    scheduler.update_from_output(scheduler.schedule(), _model_output("session", [10]))
    in_flight = scheduler.schedule()
    next_chunk = DummyRequest("session", prompt_token_ids=[20, 21])
    if chunk_queued_before_stop:
        scheduler.add_request(next_chunk)

    scheduler.running.remove(session)
    scheduler._preempt_request(session, timestamp=0.0)
    scheduler.update_from_output(in_flight, _model_output("session", [STOP_TOKEN]))
    # The parked variant holds a streaming-input slot until the next chunk.
    assert scheduler.num_waiting_for_streaming_input == (
        0 if chunk_queued_before_stop else 1
    )
    if not chunk_queued_before_stop:
        scheduler.add_request(next_chunk)
    output = scheduler.schedule()

    assert scheduler.num_waiting_for_streaming_input == 0
    expected = list(range(10)) + [10, 20, 21]
    assert list(session.all_token_ids) == expected
    assert list(session.prompt_token_ids) == expected
    assert output.num_scheduled_tokens["session"] == len(expected)


def test_non_resumable_request_stays_dequeued_after_stop_while_preempted():
    """Only resumable requests continue after a stop; a request that finishes
    while preempted must not be put back in a queue."""
    scheduler = create_scheduler(async_scheduling=True)
    request = DummyRequest("req", resumable=False, prompt_token_ids=list(range(10)))
    scheduler.add_request(request)
    scheduler.update_from_output(scheduler.schedule(), _model_output("req", [10]))
    in_flight = scheduler.schedule()

    scheduler.running.remove(request)
    scheduler._preempt_request(request, timestamp=0.0)
    scheduler.update_from_output(in_flight, _model_output("req", [STOP_TOKEN]))

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request not in scheduler.waiting
    assert request not in scheduler.kv_holding_waiting
    assert request not in scheduler.deferred_waiting
    assert "req" not in scheduler.schedule().num_scheduled_tokens


def test_overflow_update_is_dropped_and_session_resumes():
    """Regression test for #62707."""
    scheduler = create_scheduler(
        max_num_seqs=4,
        max_model_len=16,
        max_num_batched_tokens=5,
        skip_tokenizer_init=True,
    )
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3], max_tokens=32)
    scheduler.add_request(session)

    def step(token_ids: list[int]) -> list[EngineCoreOutput]:
        output = scheduler.schedule()
        assert all(count > 0 for count in output.num_scheduled_tokens.values())
        ecos = scheduler.update_from_output(output, _model_output("session", token_ids))
        return ecos[session.client_index].outputs

    step([10])
    scheduler.add_request(
        DummyRequest("session", prompt_token_ids=[20, 21, 22, 23, 24])
    )
    step([STOP_TOKEN])
    step([11])
    step([12])
    # Merging this chunk would give 19 tokens > max_model_len.
    overflow_chunk = list(range(30, 38))
    scheduler.add_request(DummyRequest("session", prompt_token_ids=overflow_chunk))
    turn_output, dropped_output = step([STOP_TOKEN])
    assert turn_output.new_token_ids == [STOP_TOKEN]
    assert dropped_output.new_token_ids == []
    assert dropped_output.finish_reason == FinishReason.LENGTH
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert scheduler.num_waiting_for_streaming_input == 1

    # Dropped on arrival at the parked session; the pending empty turn keeps
    # the engine stepping.
    scheduler.add_request(DummyRequest("session", prompt_token_ids=overflow_chunk))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert scheduler.has_requests()

    # A fitting update (12 - 1 + 3 = 14 tokens) resumes the session, and its
    # output follows the dropped chunk's empty turn.
    scheduler.add_request(DummyRequest("session", prompt_token_ids=[40, 41, 42]))
    dropped_output, resumed_output = step([13])
    assert dropped_output.finish_reason == FinishReason.LENGTH
    assert resumed_output.new_token_ids == [13]
    assert list(session.all_token_ids)[-4:] == [40, 41, 42, 13]


@pytest.mark.parametrize("tokens", [64, 176, 304, 305, 320])
def test_reclaim_only_if_waiter_can_fit_this_step(tokens: int):
    """With one decode in progress, reclaiming the parked stream gives 19 blocks."""
    scheduler = create_scheduler(num_blocks=33)
    parked = DummyRequest("parked", prompt_token_ids=[1] * 192)
    active = DummyRequest("active", resumable=False, prompt_token_ids=[2] * 192)
    scheduler.add_request(parked)
    scheduler.add_request(active)
    scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(
            req_ids=["parked", "active"], sampled_token_ids=[[STOP_TOKEN], [42]]
        ),
    )

    scheduler.add_request(
        DummyRequest("waiter", resumable=False, prompt_token_ids=[3] * tokens)
    )
    scheduled = scheduler.schedule()
    # Active needs 13 of 32 usable blocks. With parked resident only 7 remain.
    fits = tokens <= 19 * 16
    reclaim = fits and tokens > 7 * 16
    assert scheduled.preempted_req_ids == ({"parked"} if reclaim else set())
    assert ("waiter" in scheduled.num_scheduled_tokens) == fits
    assert parked.num_computed_tokens == (0 if reclaim else 192)
    scheduler.update_from_output(
        scheduled, _stop_output(*scheduled.num_scheduled_tokens)
    )
    if not fits:
        retry = scheduler.schedule()
        assert retry.num_scheduled_tokens == {"waiter": tokens}
        assert not retry.preempted_req_ids
        scheduler.update_from_output(retry, _stop_output("waiter"))

    scheduler.add_request(DummyRequest("parked", prompt_token_ids=[4] * 64))
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == {"parked": 256 if reclaim else 64}
    assert list(parked.all_token_ids) == [1] * 192 + [4] * 64


def test_reclaimed_stream_readmitted_in_same_step():
    """A skipped stream can return as a partial prefill after reclaim."""
    init_none_hash(sha256)
    scheduler = create_scheduler(
        num_blocks=6,
        enable_prefix_caching=True,
        max_num_batched_tokens=64,
        max_model_len=128,
        long_prefill_token_threshold=48,
        disable_chunked_mm_input=True,
    )
    scheduler.scheduler_reserve_full_isl = False
    stream = Request(
        request_id="stream",
        prompt_token_ids=[1] * 48,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
        resumable=True,
    )
    scheduler.add_request(stream)
    scheduler.update_from_output(scheduler.schedule(), _stop_output("stream"))

    # The image can't be split at the 48-token prefill limit. Reclaiming
    # the stream lets the waiter take three of the five usable blocks.
    scheduler.add_request(
        Request(
            request_id="stream",
            prompt_token_ids=[2] * 64,
            mm_features=[
                MultiModalFeatureSpec(
                    data=MultiModalKwargsItem.dummy(),
                    modality="image",
                    identifier="image",
                    mm_position=PlaceholderRange(offset=0, length=64),
                )
            ],
            sampling_params=SamplingParams(
                prompt_logprobs=1,
                prompt_logprob_start=16,
                skip_reading_prefix_cache=False,
            ),
            pooling_params=None,
            resumable=True,
        )
    )
    scheduler.add_request(
        DummyRequest("waiter", resumable=False, prompt_token_ids=[3] * 48)
    )
    output = scheduler.schedule()
    # The hit covers one block. The remaining budget replays one more.
    assert output.preempted_req_ids == {"stream"}
    assert output.num_scheduled_tokens == {"waiter": 48, "stream": 16}
    assert stream in scheduler.running
    assert stream not in scheduler.kv_holding_waiting


def test_reclaimed_stream_can_reload_after_async_kv_hit():
    # Nine usable blocks. The stream loads four and reserves five for the image.
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        block_size=128,
        num_blocks=10,
        max_num_batched_tokens=576,
        max_model_len=2048,
        disable_chunked_mm_input=True,
        enable_prefix_caching=False,
        use_kv_connector=mock_kv(matched_tokens=512, is_async=True),
    )
    stream = DummyRequest(
        "stream",
        prompt_token_ids=[1] * (512 + 576),
        mm_features=[
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                modality="image",
                identifier="image",
                mm_position=PlaceholderRange(offset=512, length=576),
            )
        ],
    )

    def local_request(name: str, length: int) -> Request:
        return Request(
            request_id=name,
            prompt_token_ids=[2] * length,
            sampling_params=SamplingParams(
                skip_reading_prefix_cache=True, stop_token_ids=[STOP_TOKEN]
            ),
            pooling_params=None,
        )

    scheduler.add_request(stream)
    scheduler.add_request(local_request("decode", 16))
    first = scheduler.schedule()
    assert stream.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    received = KVConnectorOutput(finished_recving={"stream"})
    scheduler.update_from_output(
        first,
        ModelRunnerOutput(
            req_ids=["decode"], sampled_token_ids=[[42]], kv_connector_output=received
        ),
    )

    # One decode token leaves too little room for the unsplittable image.
    # The five-block waiter can only run by reclaiming the skipped stream.
    scheduler.add_request(local_request("waiter", 513))
    step = scheduler.schedule()
    assert step.preempted_req_ids == {"stream"}
    assert step.num_scheduled_tokens == {"decode": 1, "waiter": 513}
    scheduler.update_from_output(step, _stop_output("decode", "waiter"))

    # The stream must be able to use all nine blocks, including its old reservation.
    reload_step = scheduler.schedule()
    assert stream.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(
        reload_step,
        ModelRunnerOutput(
            req_ids=[],
            kv_connector_output=KVConnectorOutput(finished_recving={"stream"}),
        ),
    )
    assert scheduler.schedule().num_scheduled_tokens == {"stream": 576}


def test_reclaim_requires_enough_blocks_across_sessions():
    scheduler = create_scheduler(num_blocks=9)
    for i in range(3):
        scheduler.add_request(DummyRequest(str(i), prompt_token_ids=[i] * 32))
    scheduler.update_from_output(scheduler.schedule(), _stop_output("0", "1", "2"))
    scheduler.add_request(
        DummyRequest("waiter", resumable=False, prompt_token_ids=[4] * 96)
    )
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {"waiter": 96}
    assert len(scheduled.preempted_req_ids or ()) == 2
    assert scheduler.num_waiting_for_streaming_input == 3
    scheduler.finish_requests(list(scheduler.requests), RequestStatus.FINISHED_ABORTED)
    assert scheduler.num_waiting_for_streaming_input == 0
    assert scheduler.kv_cache_manager.get_num_free_blocks() == 8
