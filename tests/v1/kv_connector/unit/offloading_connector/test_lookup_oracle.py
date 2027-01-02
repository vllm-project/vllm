# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checks the connector's lookup walk against a brute-force search for the hit."""

import random
from typing import NamedTuple

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockOffloadingSpec,
    make_kv_cache_group,
    mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import (
    as_single_stage,
    create_request,
    create_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    RSWAManager,
    SinkFullAttentionManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.base import LookupResult, make_offload_key

HIT, PENDING, RETRY, MISS = (
    LookupResult.HIT,
    LookupResult.HIT_PENDING,
    LookupResult.RETRY,
    LookupResult.MISS,
)
SHAPE = {"num_kv_heads": 1, "head_size": 1, "dtype": torch.float32}


class Group(NamedTuple):
    """A KV cache group."""

    chunk: int  # In tokens.
    window: int | None = None
    # A DFlash drafter: its window ends with the request, not with the hit.
    draft: bool = False
    # A chunk holds one recurrent state, taken after its last token.
    recurrent: bool = False
    # Chunked local attention: a token attends only to tokens in the same
    # `window`-sized part of the request.
    local: bool = False
    # A hit reads what full attention reads, but another class manages the group.
    manager: tuple[type[FullAttentionManager], dict[str, int]] | None = None


STATES = Group(16, window=2, recurrent=True)
LAYOUTS = {
    "full": [Group(4)],
    "window": [Group(4, 9)],
    "two_windows": [Group(4, 5), Group(4, 13)],
    "full_and_window": [Group(4), Group(4, 9)],
    "reference_window": [Group(4, manager=(RSWAManager, {"rswa_window": 8}))],
    "sink_and_window": [
        Group(4, manager=(SinkFullAttentionManager, {"sink_len": 8})),
        Group(4, 9),
    ],
    "full_and_two_windows": [Group(4), Group(4, 6), Group(4, 16)],
    "large_full_chunks": [Group(16), Group(4, 9)],
    "large_window_chunks": [Group(4), Group(16, 24)],
    "three_chunk_sizes": [Group(8), Group(4, 11), Group(16, 20)],
    "draft": [Group(16), Group(4, 16, draft=True)],
    "draft_and_window": [Group(8), Group(4, 11), Group(4, 24, draft=True)],
    "large_draft_chunks": [Group(4), Group(16, 24, draft=True)],
    "window_and_states": [Group(16), Group(4, 9), STATES],
    "states_and_window": [Group(16), STATES, Group(4, 24)],
    "draft_and_states": [Group(16), Group(4, 16, draft=True), STATES],
    "full_and_local": [Group(4), Group(4, 16, local=True)],
    "large_full_and_local": [Group(8), Group(4, 24, local=True)],
}


def longest_hit(
    layout: list[Group],
    statuses: list[list[LookupResult]],
    num_tokens: int,
    num_computed: int,
    present: set[LookupResult],
) -> tuple[int, set[tuple[int, int]]]:
    """Try every boundary. Return the most tokens that can be loaded, and the
    chunks this takes, each as its group and its index."""
    window_chunks = [group.chunk for group in layout if group.window]
    # With a window the last prompt token is always computed again.
    cap = min(
        num_tokens - bool(window_chunks),
        *(num_tokens // g.chunk * g.chunk for g in layout),
    )
    best: tuple[int, set[tuple[int, int]]] = 0, set()
    if cap - num_computed < max(group.chunk for group in layout):
        return best
    # A window may cut a larger full-attention chunk, not the other way round.
    shortest = max(window_chunks, default=layout[0].chunk)
    for end in range(num_computed + shortest, cap + 1):
        if end != cap and all(end % group.chunk for group in layout):
            continue
        if any(group.recurrent and end % group.chunk for group in layout):
            continue
        needed = set()
        for idx, group in enumerate(layout):
            if not group.window:
                first = 0
            elif group.local:
                first = end // group.window * group.window
            else:
                # A token attends to the `window - 1` tokens before it.
                first = (num_tokens if group.draft else end) - group.window + 1
            start = max(num_computed, first) // group.chunk
            needed.update((idx, i) for i in range(start, cdiv(end, group.chunk)))
        if all(statuses[idx][i] in present for idx, i in needed):
            best = end - num_computed, needed
    return best


@pytest.mark.parametrize("name", LAYOUTS)
def test_walk_finds_the_longest_hit(request_runner, name):
    layout = LAYOUTS[name]
    groups = []
    for idx, (chunk, window, draft, recurrent, local, manager) in enumerate(layout):
        spec = AttentionSpec(block_size=chunk, **SHAPE)
        if recurrent:
            layer = mamba_layer(
                enable_prefix_caching=True,
                block_size=chunk,
                shapes=((4, 4),),
                dtypes=(torch.float32,),
            )
        elif local:
            layer = ChunkedLocalAttentionManager.layer_config(
                spec, attention_chunk_size=window
            )
        elif draft:
            layer = DFlashSlidingWindowManager.layer_config(
                spec,
                sliding_window=window,
                num_speculative_tokens=1,
                max_in_flight_steps=1,
            )
        elif window:
            layer = sliding_window_layer(
                block_size=chunk, sliding_window=window, **SHAPE
            )
        elif manager:
            manager_cls, params = manager
            layer = manager_cls.layer_config(spec, **params)
        else:
            layer = spec
        groups.append(make_kv_cache_group([f"layer{idx}"], layer))
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=100,
        async_scheduling=False,
        kv_cache_groups=groups,
    )
    connector = runner.connector_scheduler
    rng = random.Random(name)
    outcomes = set()
    for case in range(300):
        num_tokens = rng.randrange(17, 100)
        num_computed = 16 * rng.randrange(num_tokens // 16)
        weights = rng.choice(((8, 0, 0, 1), (8, 1, 0, 1), (30, 0, 1, 1), (4, 1, 1, 4)))
        statuses = [
            rng.choices((HIT, PENDING, RETRY, MISS), weights, k=num_tokens // g.chunk)
            for g in layout
        ]
        runner.new_request(token_ids=[case] * num_tokens, req_id=str(case))
        states = connector._req_status[str(case)].group_states
        results = {
            key: status
            for state, group in zip(states, statuses)
            for key, status in zip(state.offload_keys, group)
        }
        runner.manager.lookup.side_effect = lambda keys, *_, results=results, **__: [
            results[key] for key in keys
        ]

        request = runner.scheduler.requests[str(case)]
        hit, _ = connector.get_num_new_matched_tokens(request, num_computed)
        connector._release_step()

        args = layout, statuses, num_tokens, num_computed
        found, needed = longest_hit(*args, present={HIT, PENDING})
        possible, _ = longest_hit(*args, present={HIT, PENDING, RETRY})
        # A request may wait on a deferred lookup, and it has to if the answer can
        # change the hit. It also waits for a chunk that is still being written.
        is_pending = any(statuses[idx][i] is PENDING for idx, i in needed)
        allowed = {found} if found == possible and not is_pending else {None}
        if any(RETRY in group for group in statuses):
            allowed.add(None)
            if possible < layout[0].chunk:
                # It does not wait for a hit shorter than a full-attention chunk.
                allowed.add(0)
        assert hit in allowed, (args, found, possible)
        if hit:
            keys = runner.manager.commit_hits.call_args.args[0]
            expected = [states[idx].offload_keys[i] for idx, i in needed]
            assert sorted(keys) == sorted(expected), args
        outcomes.add(None if hit is None else hit > 0)
    assert outcomes == {None, True, False}


@pytest.mark.parametrize("num_full,num_mamba", [(1, 1), (2, 1), (1, 2)])
def test_walk_finds_the_longest_mamba_hit(num_full, num_mamba):
    """A Mamba state is stored where a prompt ended, so a hit can end inside a
    block. It takes the partial block of the full-attention groups there."""
    block, step = 16, 4
    config = create_vllm_config(
        block_size=block,
        kv_connector="OffloadingConnector",
        kv_connector_extra_config={
            "spec_name": "MockOffloadingSpec",
            "spec_module_path": MockOffloadingSpec.__module__,
        },
    )
    config.cache_config.prefix_match_unit = step
    full = AttentionSpec(block_size=block, **SHAPE)
    mamba = mamba_layer(
        enable_prefix_caching=True,
        block_size=block,
        shapes=((4, 4),),
        dtypes=(torch.float32,),
    )
    layers = [full] * num_full + [mamba] * num_mamba
    kv_cache_config = as_single_stage(
        KVCacheConfig(
            num_blocks=100,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group([f"layer{idx}"], layer)
                for idx, layer in enumerate(layers)
            ],
            cache_hit_alignment_tokens=step,
        )
    )
    spec = MockOffloadingSpec(build_offloading_config(config, kv_cache_config))
    connector = OffloadingConnectorScheduler(spec, config, kv_cache_config)

    rng = random.Random(num_full * 10 + num_mamba)
    outcomes = set()
    for case in range(300):
        num_tokens = rng.randrange(17, 100)
        # The scheduler passes whole blocks only.
        num_computed = block * rng.randrange(cdiv(num_tokens, block))
        weights = rng.choice(((8, 0, 0, 1), (8, 1, 0, 1), (30, 0, 1, 1), (4, 1, 1, 4)))
        ends = range(step, num_tokens + 1, step)
        statuses = [
            dict(
                zip(
                    ends, rng.choices((HIT, PENDING, RETRY, MISS), weights, k=len(ends))
                )
            )
            for _ in layers
        ]
        request = create_request(case, num_tokens=num_tokens, block_size=step)
        connector.on_new_request(request)
        keys = {
            (group, end): make_offload_key(request.block_hashes[end // step - 1], group)
            for group in range(len(layers))
            for end in ends
        }
        results = {key: statuses[group][end] for (group, end), key in keys.items()}
        spec.manager.lookup.side_effect = lambda keys, *_, results=results, **__: [
            results[key] for key in keys
        ]

        hit, _ = connector.get_num_new_matched_tokens(request, num_computed)
        connector._release_step()

        # The chunks that each possible hit takes, and their statuses. The last
        # prompt token is always computed again.
        chunks: dict[int, set[tuple[int, int]]] = {0: set()}
        for end in range(num_computed + step, num_tokens, step):
            ends_taken = {end, *range(num_computed + block, end, block)}
            chunks[end - num_computed] = {
                *((group, at) for group in range(num_full) for at in ends_taken),
                *((group, end) for group in range(num_full, len(layers))),
            }
        needed = {
            size: {statuses[group][at] for group, at in taken}
            for size, taken in chunks.items()
        }
        args = statuses, num_tokens, num_computed
        possible = max(size for size, taken in needed.items() if MISS not in taken)
        if RETRY in needed[possible]:
            # A shorter hit may be taken instead of waiting for the answer.
            assert hit is None or needed[hit] <= {HIT}, args
        elif any(RETRY in group.values() for group in statuses):
            # The answer cannot make the hit longer, but the request may wait for it.
            assert hit in (None, possible), args
        else:
            assert hit == (None if PENDING in needed[possible] else possible), args
        if hit:
            committed = spec.manager.commit_hits.call_args.args[0]
            assert sorted(committed) == sorted(keys[at] for at in chunks[hit]), args
        outcomes.add(None if hit is None else hit % block > 0)
    assert outcomes == {None, True, False}
