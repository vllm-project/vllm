# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefetch hints driven through a real Scheduler + OffloadingConnector pair.

`test_prefetch.py` covers the arithmetic of a hint. What is covered here is the
wiring: a hint that arrives on a request is committed to the manager under a
context of its own, the hint stays open while its chunks are on their way into
the primary tier, and the request path is left alone -- the hint prepares no
load and reserves no block.
"""

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockLoadStoreSpec,
    generate_store_output,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.prefetch import (
    PREFETCH_ACTION_TYPE,
    PREFETCH_ACTION_VERSION,
    PREFETCH_REQ_ID,
    plan_prefetch,
)
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import CommittedHits, LookupResult, ReqContext

BLOCK_SIZE = 4
NUM_BLOCKS = 24
HINT_HASHES = tuple(bytes([0xA0, i]) * 16 for i in range(8))
CARRIER_TOKENS = [9] * BLOCK_SIZE
"""The request that carries a hint shares no prefix with the hinted blocks."""


def make_runner(request_runner, *, blocks_per_chunk=1, enable_prefix_caching=True):
    runner = request_runner(
        block_size=BLOCK_SIZE,
        num_gpu_blocks=NUM_BLOCKS,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
        enable_prefix_caching=enable_prefix_caching,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **kwargs: generate_store_output(
            keys
        )
    )
    return runner


def prefetch_envelope(hashes):
    return KvHintsEnvelope(
        protocol_version="0.1",
        message_id="hint-1",
        actions=[
            KvHintAction(
                action_id="prefetch-1",
                action_type=PREFETCH_ACTION_TYPE,
                action_version=PREFETCH_ACTION_VERSION,
                payload={"block_hashes": [h.hex() for h in hashes]},
            )
        ],
    )


def plan_for(runner, hashes):
    """The plan the connector should build for these hashes."""
    cs = runner.connector_scheduler
    return plan_prefetch(
        hashes,
        tokens_per_hash=cs.config.tokens_per_hash,
        hashes_per_chunk={
            group.group_idx: group.hashes_per_chunk
            for group in cs.config.kv_group_configs
        },
    )


def tier_with(runner, keys, result=LookupResult.HIT):
    """Answer a lookup as a tier that holds exactly `keys`."""

    def lookup(key, req_context):
        return result if key in set(keys) else LookupResult.MISS

    runner.manager.lookup.side_effect = lookup


def record_loads(runner):
    """Record (req_id, keys) of every load the scheduler prepares."""
    calls = []

    def prepare_load(keys, positions, req_context):
        keys = list(keys)
        calls.append((req_context.req_id, keys))
        return MockLoadStoreSpec(keys)

    runner.manager.prepare_load = prepare_load
    return calls


def hint_contexts(runner, method):
    """Request ids of the hint contexts `method` was called with, in order."""
    return [
        arg.req_id
        for call in getattr(runner.manager, method).call_args_list
        for arg in call.args
        if isinstance(arg, ReqContext) and arg.req_id.startswith(f"{PREFETCH_REQ_ID}-")
    ]


def hint_commits(runner):
    """The (keys, positions) of every commit a hint made."""
    return [
        call.args[:2]
        for call in runner.manager.commit_hits.call_args_list
        if isinstance(call.args[2], ReqContext)
        and call.args[2].req_id.startswith(f"{PREFETCH_REQ_ID}-")
    ]


def add_hint(runner, hashes, req_id="carrier"):
    runner.new_request(
        token_ids=CARRIER_TOKENS, req_id=req_id, kv_hints=prefetch_envelope(hashes)
    )


def run_carrier(runner, post_step_fn=None):
    """Run the request that carries the hint, to completion."""
    runner._run(
        decoded_tokens=[EOS_TOKEN_ID],
        complete_transfers=True,
        post_step_fn=post_step_fn,
    )


def open_hint(runner, keys, post_step_fn=None):
    """Commit a hint whose chunks the manager says are on their way."""
    tier_with(runner, keys, LookupResult.HIT_PENDING)
    runner.manager.commit_hits.return_value = CommittedHits({}, readable=False)
    add_hint(runner, HINT_HASHES[: len(keys)])
    run_carrier(runner, post_step_fn=post_step_fn)


def test_hint_commits_every_chunk_under_its_own_context(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)
    plan = plan_for(runner, HINT_HASHES[:4])
    keys, positions = plan.commits()
    tier_with(runner, keys)

    add_hint(runner, HINT_HASHES[:4])
    run_carrier(runner)

    # Two chunks of two hashes: the key of each is its last hash.
    assert hint_commits(runner) == [(keys, positions)]
    assert positions == (8, 16)
    assert hint_contexts(runner, "on_new_request") == [f"{PREFETCH_REQ_ID}-1"]
    assert hint_contexts(runner, "commit_hits") == [f"{PREFETCH_REQ_ID}-1"]


def test_a_readable_commit_finishes_the_hint_at_once(request_runner):
    runner = make_runner(request_runner)
    keys, _ = plan_for(runner, HINT_HASHES[:2]).commits()
    tier_with(runner, keys)

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)

    assert runner.connector_scheduler._prefetch_hints == {}
    assert hint_contexts(runner, "on_request_finished") == [f"{PREFETCH_REQ_ID}-1"]
    assert not runner.scheduler_connector.has_pending_push_work()


def test_an_unreadable_commit_keeps_the_hint_open(request_runner):
    runner = make_runner(request_runner)
    keys, _ = plan_for(runner, HINT_HASHES[:2]).commits()

    open_hint(runner, keys)

    assert list(runner.connector_scheduler._prefetch_hints) == [f"{PREFETCH_REQ_ID}-1"]
    assert hint_contexts(runner, "on_request_finished") == []
    assert runner.scheduler_connector.has_pending_push_work()


def test_a_hint_settles_once_its_chunks_are_readable(request_runner):
    runner = make_runner(request_runner)
    keys, _ = plan_for(runner, HINT_HASHES[:2]).commits()

    # The next engine step finds the chunks readable.
    open_hint(runner, keys, post_step_fn=lambda: tier_with(runner, keys))

    assert runner.connector_scheduler._prefetch_hints == {}
    assert hint_contexts(runner, "on_request_finished") == [f"{PREFETCH_REQ_ID}-1"]
    assert not runner.scheduler_connector.has_pending_push_work()


def test_a_hint_gives_up_when_a_chunk_went_missing(request_runner):
    runner = make_runner(request_runner)
    keys, _ = plan_for(runner, HINT_HASHES[:3]).commits()

    # The first chunk landed, the second one is gone for good.
    open_hint(runner, keys, post_step_fn=lambda: tier_with(runner, keys[:1]))

    assert runner.connector_scheduler._prefetch_hints == {}
    assert hint_contexts(runner, "on_request_finished") == [f"{PREFETCH_REQ_ID}-1"]


def test_a_declined_commit_closes_the_context_it_opened(request_runner):
    runner = make_runner(request_runner)
    keys, _ = plan_for(runner, HINT_HASHES[:2]).commits()
    tier_with(runner, keys)
    runner.manager.commit_hits.return_value = None

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)

    assert hint_commits(runner) == [(keys, (4, 8))]
    assert hint_contexts(runner, "on_new_request") == [f"{PREFETCH_REQ_ID}-1"]
    assert hint_contexts(runner, "on_request_finished") == [f"{PREFETCH_REQ_ID}-1"]
    assert runner.connector_scheduler._prefetch_hints == {}
    assert not runner.scheduler_connector.has_pending_push_work()


def test_hint_commits_only_the_prefix_the_tiers_can_serve(request_runner):
    runner = make_runner(request_runner)
    keys, positions = plan_for(runner, HINT_HASHES[:4]).commits()
    tier_with(runner, keys[:2])

    add_hint(runner, HINT_HASHES[:4])
    run_carrier(runner)

    assert hint_commits(runner) == [(keys[:2], positions[:2])]


def test_a_hint_the_tiers_cannot_serve_commits_nothing(request_runner):
    runner = make_runner(request_runner)
    tier_with(runner, ())

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)

    assert hint_commits(runner) == []
    assert hint_contexts(runner, "on_new_request") == [f"{PREFETCH_REQ_ID}-1"]
    assert hint_contexts(runner, "on_request_finished") == [f"{PREFETCH_REQ_ID}-1"]
    assert runner.connector_scheduler._prefetch_hints == {}
    assert not runner.scheduler_connector.has_pending_push_work()


def test_a_hint_without_a_whole_chunk_opens_no_context(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)
    tier_with(runner, ())

    add_hint(runner, HINT_HASHES[:1])
    run_carrier(runner)

    assert hint_contexts(runner, "on_new_request") == []
    assert runner.connector_scheduler._prefetch_hints == {}
    assert not runner.scheduler_connector.has_pending_push_work()


def test_two_hints_are_committed_under_separate_contexts(request_runner):
    runner = make_runner(request_runner)
    tier_with(runner, plan_for(runner, HINT_HASHES[:4]).commits()[0])

    add_hint(runner, HINT_HASHES[:2], req_id="carrier-a")
    add_hint(runner, HINT_HASHES[2:4], req_id="carrier-b")
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert hint_contexts(runner, "commit_hits") == [
        f"{PREFETCH_REQ_ID}-1",
        f"{PREFETCH_REQ_ID}-2",
    ]
    assert hint_contexts(runner, "on_request_finished") == [
        f"{PREFETCH_REQ_ID}-1",
        f"{PREFETCH_REQ_ID}-2",
    ]


def test_reset_closes_the_hints_it_drops(request_runner):
    runner = make_runner(request_runner)
    keys, _ = plan_for(runner, HINT_HASHES[:2]).commits()
    open_hint(runner, keys)

    runner.scheduler_connector.reset_cache()

    assert f"{PREFETCH_REQ_ID}-1" in hint_contexts(runner, "on_request_finished")
    assert runner.connector_scheduler._prefetch_hints == {}
    assert runner.connector_scheduler._pending_prefetch_hints == []


def test_a_hint_prepares_no_load_and_holds_no_gpu_blocks(request_runner):
    runner = make_runner(request_runner, enable_prefix_caching=False)
    loads = record_loads(runner)
    keys, _ = plan_for(runner, HINT_HASHES[:2]).commits()
    pool = runner.scheduler.kv_cache_manager.block_pool
    free_when_carrier_done = []

    def record_free_blocks():
        if not free_when_carrier_done:
            free_when_carrier_done.append(pool.get_num_free_blocks())

    # The engine keeps stepping once the carrier is done, and the manager
    # still reports the chunks as on their way: the hint waits through those
    # steps and the GPU pool stays as it was.
    open_hint(runner, keys, post_step_fn=record_free_blocks)

    assert list(runner.connector_scheduler._prefetch_hints) == [f"{PREFETCH_REQ_ID}-1"]
    assert pool.get_num_free_blocks() == free_when_carrier_done[0]
    assert [req_id for req_id, _ in loads if req_id.startswith(PREFETCH_REQ_ID)] == []


def test_a_hint_waits_while_a_lookup_is_still_pending(request_runner):
    runner = make_runner(request_runner)
    keys, positions = plan_for(runner, HINT_HASHES[:2]).commits()
    runner.manager.commit_hits.return_value = CommittedHits({}, readable=False)

    # A secondary tier answers asynchronously: its first probe reports RETRY
    # and a later one finds the chunk on its way into the primary tier.
    settled = False

    def lookup(key, req_context):
        if key not in set(keys):
            return LookupResult.MISS
        return LookupResult.HIT_PENDING if settled else LookupResult.RETRY

    runner.manager.lookup.side_effect = lookup

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)

    # The carrier is done and the lookup has not landed: the hint waits on
    # its own context instead of declining, and keeps the engine stepping.
    assert hint_commits(runner) == []
    assert hint_contexts(runner, "on_request_finished") == []
    assert list(runner.connector_scheduler._retry_prefetch_hints) == [
        f"{PREFETCH_REQ_ID}-1"
    ]
    assert runner.scheduler_connector.has_pending_push_work()

    # The next step drains the lookup: the same context commits the hint.
    settled = True
    runner.scheduler.schedule()

    assert hint_commits(runner) == [(keys, positions)]
    assert hint_contexts(runner, "on_new_request") == [f"{PREFETCH_REQ_ID}-1"]
    assert runner.connector_scheduler._retry_prefetch_hints == {}
    assert list(runner.connector_scheduler._prefetch_hints) == [f"{PREFETCH_REQ_ID}-1"]


def test_reset_closes_a_hint_still_waiting_for_its_lookup(request_runner):
    runner = make_runner(request_runner)
    keys, _ = plan_for(runner, HINT_HASHES[:2]).commits()
    runner.manager.lookup.side_effect = lambda key, req_context: (
        LookupResult.RETRY if key in set(keys) else LookupResult.MISS
    )

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)
    assert list(runner.connector_scheduler._retry_prefetch_hints) == [
        f"{PREFETCH_REQ_ID}-1"
    ]

    runner.scheduler_connector.reset_cache()

    assert hint_contexts(runner, "on_request_finished") == [f"{PREFETCH_REQ_ID}-1"]
    assert runner.connector_scheduler._retry_prefetch_hints == {}
    assert not runner.scheduler_connector.has_pending_push_work()
