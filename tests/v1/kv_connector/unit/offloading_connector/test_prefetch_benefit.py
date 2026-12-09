# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The benefit of a prefetch hint, asserted on the ordinary request path.

A hint names block hashes whose KV already lives in an offloading tier and
asks for them to be resident before the request that needs them arrives. The
point of the feature is what the *next* request sees: its prompt covers the
hinted hashes, so it finds them in the prefix cache and never asks the tier to
transfer them.

Everything here therefore goes through the path that exists with or without
the feature: the loads the connector prepares for a request, and the hit the
KV cache manager reports for it. Nothing is imported from the feature's own
modules, so this file runs on a tree that does not have them -- and fails
there, because the probe has to fetch the hinted chunks itself.
"""

from tests.v1.kv_connector.unit.offloading_connector.utils import (  # noqa: F401
    GPUBlock,
    MockLoadStoreSpec,
    generate_store_output,
    request_runner,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm import SamplingParams
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    LookupResult,
    get_offload_block_hash,
    make_offload_key,
)
from vllm.v1.request import Request

BLOCK_SIZE = 4
"""Tokens per block. One chunk is one block, so hashes and blocks line up."""

NUM_BLOCKS = 24

NUM_WARM_BLOCKS = 3
"""Blocks the warmed request fills, i.e. how many chunks the tier holds."""

NUM_HINTED_BLOCKS = 2
"""Blocks the hint names: a strict prefix of the warmed prompt.

The probe still has a tail chunk of its own to fetch, so the assertion can be
about the hinted chunks rather than about the probe loading nothing at all.
"""

WARM_TOKENS = [7] * BLOCK_SIZE * NUM_WARM_BLOCKS

CARRIER_TOKENS = [9] * BLOCK_SIZE
"""The request that carries the hint shares no prefix with the warmed one, so
any load it triggers can only be the prefetch."""

PREFETCH_REQ_ID = "kv-prefetch"
"""The id a hint's transfer runs under. Spelled out here on purpose: this file
must not import anything that only exists where the feature does."""


def make_runner(request_runner):
    """A runner whose pool may reserve blocks ahead of their request."""
    runner = request_runner(
        block_size=BLOCK_SIZE, num_gpu_blocks=NUM_BLOCKS, async_scheduling=False
    )
    # The harness turns KV cache events on to drive the offloading tracker, and
    # a reservation stands down while they are on. Turning the flag off is what
    # a deployment without an event subscriber looks like.
    runner.scheduler.kv_cache_manager.block_pool.enable_kv_cache_events = False
    return runner


def build_request(runner, token_ids, req_id, kv_hints=None):
    """Build a request that may carry KV hints.

    Built here rather than through the harness so that the hint reaches the
    request on a tree whose harness has no `kv_hints` argument: the connector
    reads the envelope when the request is added, not when it is scheduled.
    """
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
        message_id="hint-1",
        actions=[
            KvHintAction(
                action_id="prefetch-1",
                action_type="kv.prefetch",
                action_version="1.0",
                payload={"block_hashes": [h.hex() for h in hashes]},
            )
        ],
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


def track_prefetch_transfers(runner):
    """Map the GPU blocks a prefetch reserves, so the harness can translate
    them. A prefetch fills blocks that belong to no request, and the harness
    only maps the blocks of scheduled requests."""
    worker = runner.worker_connector
    bind = worker.bind_connector_metadata

    def track(metadata):
        for entry in metadata.load_jobs.values():
            if entry.req_id != PREFETCH_REQ_ID:
                continue
            keys = list(entry.src_spec.offload_keys)
            block_ids = [int(block_id) for block_id in entry.dst_spec.block_ids]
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

    worker.bind_connector_metadata = track


def warm_and_offload(runner):
    """Fill blocks, store them to the mocked tier, drop the GPU copies."""
    stored = []

    def prepare_store(keys, req_context, trigger):
        stored.extend(keys)
        return generate_store_output(keys)

    runner.manager.prepare_store.side_effect = prepare_store
    runner.new_request(token_ids=WARM_TOKENS, req_id="warm")
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=tuple(range(NUM_WARM_BLOCKS)),
    )
    assert len(stored) == NUM_WARM_BLOCKS
    # The GPU copies go away, so only the tier still has these blocks: that is
    # the state a prefetch exists for.
    runner.scheduler.reset_prefix_cache()
    return [get_offload_block_hash(key) for key in stored]


def run_carrier(runner, hashes):
    """Run the request that carries the hint, to completion."""
    track_prefetch_transfers(runner)
    runner.scheduler.add_request(
        build_request(runner, CARRIER_TOKENS, "carrier", prefetch_envelope(hashes))
    )
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)


def test_a_published_hint_spares_the_next_request_the_transfer(request_runner):
    """The request that arrives after a hint never waits for those chunks."""
    runner = make_runner(request_runner)
    calls = record_loads(runner)
    hashes = warm_and_offload(runner)
    hinted = hashes[:NUM_HINTED_BLOCKS]
    tier_with(runner, hashes)

    run_carrier(runner, hinted)
    settled = len(calls)

    probe = build_request(runner, WARM_TOKENS, "probe")
    # What the scheduler will find for this prompt before it asks the tier.
    _, num_computed, _ = runner.scheduler.kv_cache_manager.get_computed_blocks(probe)
    runner.scheduler.add_request(probe)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    probe_keys = [key for _, keys in calls[settled:] for key in keys]
    refetched = [
        key for key in probe_keys if get_offload_block_hash(key) in set(hinted)
    ]
    assert not refetched, (
        "the hinted chunks were brought in by the hint, so the probe must not "
        f"ask the tier for them again; it asked for {len(refetched)} of "
        f"{len(hinted)}"
    )

    assert num_computed == BLOCK_SIZE * NUM_HINTED_BLOCKS, (
        "the hinted prefix is resident, so the probe hits the prefix cache for "
        f"it instead of recomputing it; the hit is {num_computed} tokens, "
        f"expected {BLOCK_SIZE * NUM_HINTED_BLOCKS}"
    )
