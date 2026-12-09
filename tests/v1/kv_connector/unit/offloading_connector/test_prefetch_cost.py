# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What a prefetch hint costs, asserted on the paths that pay for it.

The benefit side lives in `test_prefetch_benefit.py`, which runs on a tree
that does not have the feature. These tests look at the reservations and
transfers the feature itself makes, so they import it and only run where it
exists.
"""

from tests.v1.kv_connector.unit.offloading_connector.utils import (  # noqa: F401
    GPUBlock,
    MockLoadStoreSpec,
    generate_store_output,
    request_runner,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.prefetch import (
    PREFETCH_REQ_ID,
)
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    LookupResult,
    get_offload_block_hash,
    make_offload_key,
)
from vllm.v1.request import Request

BLOCK_SIZE = 4
NUM_BLOCKS = 24

WARM_TOKENS = [7] * BLOCK_SIZE * 3
"""A prompt of three blocks, used where real block hashes are needed."""

MAX_FRACTION = 0.25
"""The share of the free queue one reservation may take, by default."""


def make_runner(request_runner, num_blocks=NUM_BLOCKS):
    """A runner whose pool may reserve blocks ahead of their request."""
    runner = request_runner(
        block_size=BLOCK_SIZE, num_gpu_blocks=num_blocks, async_scheduling=False
    )
    runner.scheduler.kv_cache_manager.block_pool.enable_kv_cache_events = False
    # Every finished request offers its blocks to the tier, and the harness
    # reads the spec that comes back.
    runner.manager.prepare_store.side_effect = lambda keys, req_context, trigger: (
        generate_store_output(keys)
    )
    return runner


def hint_hashes(tag, count):
    """Block hashes for a hint, shared with nothing else in the pool."""
    return tuple(bytes([tag, index]) * 8 for index in range(count))


def build_request(runner, token_ids, req_id, kv_hints=None):
    """Build a request that may carry KV hints."""
    sampling_params = SamplingParams(max_tokens=1000)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=req_id,
        prompt_token_ids=token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=runner._block_hasher,
        resumable=False,
        kv_hints=kv_hints,
    )


def prefetch_envelope(hashes):
    return KvHintsEnvelope(
        protocol_version="0.1",
        message_id="hint",
        actions=[
            KvHintAction(
                action_id="prefetch",
                action_type="kv.prefetch",
                action_version="1.0",
                payload={"block_hashes": [h.hex() for h in hashes]},
            )
        ],
    )


def add_carrier(runner, req_id, hashes, token_ids):
    """Queue a request that carries a hint, without running a step yet.

    Hints are queued when the request is added, so two carriers added before
    the next step have their hints drained by that one step.
    """
    runner.scheduler.add_request(
        build_request(runner, token_ids, req_id, prefetch_envelope(hashes))
    )


def record_loads(runner):
    """Record (req_id, keys) of every load the scheduler prepares."""
    calls = []

    def prepare_load(keys, req_context):
        keys = list(keys)
        calls.append((req_context.req_id, keys))
        return MockLoadStoreSpec(keys)

    runner.manager.prepare_load = prepare_load
    return calls


def tier_with(runner, hashes):
    """Answer a lookup as a tier that holds exactly these blocks."""
    keys = {make_offload_key(h, 0) for h in hashes}
    runner.manager.lookup.side_effect = lambda key, req_context: (
        LookupResult.HIT if key in keys else LookupResult.MISS
    )


def watch_prefetch(runner):
    """Record every prefetch transfer a step submits.

    Also maps the GPU blocks a prefetch reserves: they belong to no request,
    and the harness can only translate the blocks of scheduled requests.
    """
    seen = []
    worker = runner.worker_connector
    bind = worker.bind_connector_metadata
    side = runner.connector_scheduler

    def job_for(job_id, keys):
        job = side._prefetch_jobs.get(job_id)
        if job is not None:
            return job
        for candidate in side._prefetch_jobs.values():
            if tuple(candidate.plan.keys_by_group[0]) == tuple(keys):
                return candidate
        return None

    def watch(metadata):
        for job_id, entry in metadata.load_jobs.items():
            if entry.req_id != PREFETCH_REQ_ID:
                continue
            keys = list(entry.src_spec.offload_keys)
            block_ids = [int(block_id) for block_id in entry.dst_spec.block_ids]
            job = job_for(job_id, keys)
            seen.append(
                {
                    "keys": keys,
                    "block_ids": block_ids,
                    "group_sizes": list(entry.dst_spec.group_sizes),
                    "plan_hashes": () if job is None else tuple(job.plan.block_hashes),
                    "plan_keys": (
                        () if job is None else tuple(job.plan.keys_by_group[0])
                    ),
                    "pinned_block_ids": (
                        []
                        if job is None
                        else [
                            block.block_id
                            for pinned in job.pinned
                            for block in pinned.blocks
                        ]
                    ),
                    "num_chunks": 0 if job is None else job.plan.num_chunks,
                }
            )
            offset = 0
            for group_idx, group_size in enumerate(entry.dst_spec.group_sizes):
                for position in range(group_size):
                    runner.gpu_blocks[block_ids[offset + position]] = GPUBlock(
                        group_idx, position
                    )
                    runner.offloaded[(keys[offset + position], 0)] = GPUBlock(
                        group_idx, position
                    )
                offset += group_size
        return bind(metadata)

    worker.bind_connector_metadata = watch
    return seen


def watch_publish(pool):
    """Record (group_id, hashes) of every publication into the cache."""
    published = []
    original = pool.publish_pinned_hashes

    def publish(pinned):
        published.append((pinned.kv_cache_group_id, tuple(pinned.block_hashes)))
        return original(pinned)

    pool.publish_pinned_hashes = publish
    return published


def warm(runner, token_ids, req_id):
    """Run a request to completion and return the hashes it stored."""
    stored = []

    def prepare_store(keys, req_context, trigger):
        stored.extend(keys)
        return generate_store_output(keys)

    runner.manager.prepare_store.side_effect = prepare_store
    runner.scheduler.add_request(build_request(runner, token_ids, req_id))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    return [get_offload_block_hash(key) for key in stored]


def test_two_hints_in_one_step_reserve_independently(request_runner):
    """Two hints drained by one step each get their own reservation."""
    runner = make_runner(request_runner)
    pool = runner.scheduler.kv_cache_manager.block_pool
    record_loads(runner)
    seen = watch_prefetch(runner)
    published = watch_publish(pool)

    left = hint_hashes(0x10, 2)
    right = hint_hashes(0x20, 2)
    tier_with(runner, left + right)

    add_carrier(runner, "left", left, [9] * BLOCK_SIZE)
    add_carrier(runner, "right", right, [11] * BLOCK_SIZE)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert len(seen) == 2, f"one transfer per hint, got {len(seen)}"
    assert len(published) == 2, f"one publication per hint, got {len(published)}"

    keys = [key for entry in seen for key in entry["keys"]]
    assert len(keys) == len(set(keys)) == 4, "no chunk may be loaded twice"
    assert {get_offload_block_hash(key) for key in keys} == set(left + right)

    reserved = [block_id for entry in seen for block_id in entry["block_ids"]]
    assert len(reserved) == len(set(reserved)) == 4, "no block reserved twice"
    assert all(pool.get_cached_block(h, [0]) is not None for h in left + right)


def test_a_hint_whose_prefix_is_in_flight_is_declined(request_runner):
    """A second hint over a prefix already on its way in reserves nothing."""
    runner = make_runner(request_runner)
    pool = runner.scheduler.kv_cache_manager.block_pool
    calls = record_loads(runner)
    seen = watch_prefetch(runner)
    published = watch_publish(pool)

    first = hint_hashes(0x10, 2)
    extra = hint_hashes(0x20, 1)
    second = (first[0],) + extra
    tier_with(runner, first + extra)

    add_carrier(runner, "first", first, [9] * BLOCK_SIZE)
    add_carrier(runner, "second", second, [11] * BLOCK_SIZE)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert len(seen) == 1, f"the second hint must not reserve, got {len(seen)}"
    assert len(published) == 1, f"one publication only, got {len(published)}"
    hinted = [call for call in calls if call[0].startswith(PREFETCH_REQ_ID)]
    assert len(hinted) == 1, f"one load only, got {len(hinted)}"
    assert [get_offload_block_hash(key) for key in hinted[0][1]] == list(first)

    assert all(pool.get_cached_block(h, [0]) is not None for h in first)
    assert pool.get_cached_block(extra[0], [0]) is None, (
        "the declined hint's own chunk was never reserved, so it cannot have "
        "been loaded"
    )


def test_a_reservation_over_the_fraction_limit_is_declined(request_runner):
    """A hint that would take too much of the free queue is refused whole."""
    runner = make_runner(request_runner)
    pool = runner.scheduler.kv_cache_manager.block_pool
    calls = record_loads(runner)
    seen = watch_prefetch(runner)
    published = watch_publish(pool)

    free_before = pool.get_num_free_blocks()
    hinted = hint_hashes(0x50, 8)
    assert len(hinted) > int(free_before * MAX_FRACTION), (
        "this test only means something while the hint is over the limit"
    )
    tier_with(runner, hinted)

    add_carrier(runner, "carrier", hinted, [9] * BLOCK_SIZE)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert seen == [], "a declined reservation submits no transfer"
    assert published == [], "a declined reservation publishes nothing"
    assert not [call for call in calls if call[0].startswith(PREFETCH_REQ_ID)]
    assert all(pool.get_cached_block(h, [0]) is None for h in hinted)
    assert pool.get_num_free_blocks() == free_before, (
        "every block is back in the free queue"
    )


def test_a_partly_resident_plan_still_reserves_one_block_per_chunk(request_runner):
    """The load keys and the blocks they land in line up one for one."""
    runner = make_runner(request_runner)
    pool = runner.scheduler.kv_cache_manager.block_pool
    seen = watch_prefetch(runner)

    hashes = warm(runner, WARM_TOKENS, "warm")
    assert len(hashes) == 3
    # Drop the GPU copies, then put one chunk back: the plan the hint makes
    # is served by the cache for its first chunk only.
    runner.scheduler.reset_prefix_cache()
    warm(runner, WARM_TOKENS[:BLOCK_SIZE], "one")
    assert pool.get_cached_block(hashes[0], [0]) is not None
    assert pool.get_cached_block(hashes[1], [0]) is None
    tier_with(runner, hashes)

    add_carrier(runner, "carrier", tuple(hashes), [9] * BLOCK_SIZE)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert len(seen) == 1
    entry = seen[0]
    assert entry["num_chunks"] == 3
    assert len(entry["keys"]) == len(entry["block_ids"]) == 3
    assert entry["group_sizes"] == [3]
    assert entry["plan_hashes"] == tuple(hashes)
    assert [get_offload_block_hash(key) for key in entry["keys"]] == list(hashes)
    assert entry["block_ids"] == entry["pinned_block_ids"], (
        "each chunk's key owns the block reserved for that same position"
    )
    assert entry["plan_keys"] == tuple(entry["keys"])


def test_a_settled_prefetch_leaves_the_pool_resettable(request_runner):
    """Once its job is released, the pool resets like any other cache."""
    runner = make_runner(request_runner)
    pool = runner.scheduler.kv_cache_manager.block_pool
    watch_prefetch(runner)

    hinted = hint_hashes(0x30, 2)
    tier_with(runner, hinted)
    add_carrier(runner, "carrier", hinted, [9] * BLOCK_SIZE)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert all(pool.get_cached_block(h, [0]) is not None for h in hinted)
    assert pool.reset_prefix_cache() is True
    assert all(pool.get_cached_block(h, [0]) is None for h in hinted)


def test_a_discarded_prefetch_leaves_the_pool_resettable(request_runner):
    """A job dropped before it settles returns its blocks and resets clean."""
    runner = make_runner(request_runner)
    pool = runner.scheduler.kv_cache_manager.block_pool
    side = runner.connector_scheduler
    record_loads(runner)

    hinted = hint_hashes(0x40, 2)
    tier_with(runner, hinted)
    free_before = pool.get_num_free_blocks()

    side._pending_prefetch_hints.append(hinted)
    side._drain_prefetch_hints()
    job_id = next(iter(side._prefetch_jobs))
    assert pool.get_num_free_blocks() == free_before - len(hinted)

    side._discard_prefetch_job(job_id)
    assert pool.get_num_free_blocks() == free_before
    assert pool.reset_prefix_cache() is True
    assert all(pool.get_cached_block(h, [0]) is None for h in hinted)


def test_a_hint_overlapping_an_in_flight_plan_loads_nothing_twice(request_runner):
    """A hint that overlaps a plan in flight is cut where the overlap starts.

    The first hint names a later segment, so the second hint's own first chunk
    is not in flight: the chunks the two hints share used to be reserved,
    loaded and published twice.
    """
    runner = make_runner(request_runner, num_blocks=48)
    pool = runner.scheduler.kv_cache_manager.block_pool
    seen = watch_prefetch(runner)
    published = watch_publish(pool)

    hashes = hint_hashes(0x60, 6)
    in_flight = hashes[2:6]
    overlapping = hashes[0:4]
    tier_with(runner, hashes)

    add_carrier(runner, "segment", in_flight, [9] * BLOCK_SIZE)
    add_carrier(runner, "prefix", overlapping, [11] * BLOCK_SIZE)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert len(seen) == 2, "the second hint still reserves what is new"
    keys = [key for entry in seen for key in entry["keys"]]
    assert len(keys) == len(set(keys)), "no chunk may be loaded twice"
    first = [get_offload_block_hash(key) for key in seen[0]["keys"]]
    second = [get_offload_block_hash(key) for key in seen[1]["keys"]]
    assert first == list(in_flight)
    assert second == list(hashes[0:2]), (
        "the plan is cut where the overlap starts, not declined whole"
    )

    assert len(published) == 2, "one publication per reserved plan"
    published_hashes = [h for _, group in published for h in group]
    assert len(published_hashes) == len(set(published_hashes)), (
        "no hash may be published twice"
    )
    assert all(pool.get_cached_block(h, [0]) is not None for h in hashes)


def test_reset_cache_leaves_an_in_flight_prefetch_to_settle_safely(request_runner):
    """A reset makes an in-flight job stale: discarded, never published.

    `reset_cache()` drops the pending hints and flushes the jobs in flight, but
    the prefetch job stays in `_prefetch_jobs` with its blocks reserved until
    the worker reports it. That report is what settles it, and it settles it as
    stale: the blocks go back to the pool unpublished.
    """
    runner = make_runner(request_runner)
    pool = runner.scheduler.kv_cache_manager.block_pool
    side = runner.connector_scheduler
    record_loads(runner)
    watch_prefetch(runner)
    published = watch_publish(pool)

    hinted = hint_hashes(0x70, 2)
    tier_with(runner, hinted)
    free_before = pool.get_num_free_blocks()

    add_carrier(runner, "carrier", hinted, [9] * BLOCK_SIZE)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=False)
    assert side._prefetch_jobs, "the hint's job is still in flight"
    held = pool.get_num_free_blocks()
    assert held < free_before, "the reservation takes blocks out of the free queue"

    side.reset_cache()
    assert published == [], "a reset publishes nothing of a job in flight"
    assert pool.get_num_free_blocks() == held, (
        "the blocks stay reserved until the worker reports the job"
    )

    # The flush reaches the worker with the next step's metadata.
    runner.scheduler.add_request(build_request(runner, [13] * BLOCK_SIZE, "after"))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert published == [], "a stale job is discarded, never published"
    assert side._prefetch_jobs == {}
    assert pool.get_num_free_blocks() == free_before, (
        "every reserved block is back in the free queue"
    )
    assert pool.reset_prefix_cache() is True
    assert all(pool.get_cached_block(h, [0]) is None for h in hinted)
