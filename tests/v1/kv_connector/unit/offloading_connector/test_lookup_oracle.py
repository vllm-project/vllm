# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checks the connector's lookup walk against a brute-force search for the hit."""

import random

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    sliding_window_layer,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import LookupResult

# Per KV cache group: tokens per chunk, and the attention window (None: full).
LAYOUTS = {
    "full": [(4, None)],
    "window": [(4, 9)],
    "two_windows": [(4, 5), (4, 13)],
    "full_and_window": [(4, None), (4, 9)],
    "full_and_two_windows": [(4, None), (4, 6), (4, 16)],
    "large_full_chunks": [(16, None), (4, 9)],
    "large_window_chunks": [(4, None), (16, 24)],
    "three_chunk_sizes": [(8, None), (4, 11), (16, 20)],
}


def longest_hit(
    layout: list[tuple[int, int | None]],
    statuses: list[list[LookupResult]],
    num_tokens: int,
    num_computed: int,
    present: set[LookupResult],
) -> tuple[int, set[LookupResult]]:
    """Try every boundary. Return the most tokens that can be loaded, and the
    statuses of the chunks this takes."""
    window_chunks = [chunk for chunk, window in layout if window]
    # With a window the last prompt token is always computed again.
    cap = min(
        num_tokens - bool(window_chunks), *(num_tokens // c * c for c, _ in layout)
    )
    best: tuple[int, set[LookupResult]] = 0, set()
    if cap - num_computed < max(chunk for chunk, _ in layout):
        return best
    # A window may cut a larger full-attention chunk, not the other way round.
    shortest = max(window_chunks, default=layout[0][0])
    for end in range(num_computed + shortest, cap + 1):
        if end != cap and all(end % chunk for chunk, _ in layout):
            continue
        needed = {
            statuses[group][idx]
            for group, (chunk, window) in enumerate(layout)
            for idx in range(
                # The next token attends to the `window - 1` tokens before it.
                max(num_computed, end - window + 1 if window else 0) // chunk,
                cdiv(end, chunk),
            )
        }
        if needed <= present:
            best = end - num_computed, needed
    return best


@pytest.mark.parametrize("name", LAYOUTS)
def test_walk_finds_the_longest_hit(request_runner, name):
    layout = LAYOUTS[name]
    groups = []
    for idx, (chunk, window) in enumerate(layout):
        shape = {"num_kv_heads": 1, "head_size": 1, "dtype": torch.float32}
        groups.append(
            make_kv_cache_group(
                [f"layer{idx}"],
                sliding_window_layer(block_size=chunk, sliding_window=window, **shape)
                if window
                else AttentionSpec(block_size=chunk, **shape),
            )
        )
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=100,
        async_scheduling=False,
        kv_cache_groups=groups,
    )
    connector = runner.connector_scheduler
    HIT, PENDING, RETRY, MISS = (
        LookupResult.HIT,
        LookupResult.HIT_PENDING,
        LookupResult.RETRY,
        LookupResult.MISS,
    )
    rng = random.Random(name)
    outcomes = set()
    for case in range(300):
        num_tokens = rng.randrange(17, 100)
        num_computed = 16 * rng.randrange(num_tokens // 16)
        weights = rng.choice(((8, 0, 0, 1), (8, 1, 0, 1), (30, 0, 1, 1), (4, 1, 1, 4)))
        statuses = [
            rng.choices((HIT, PENDING, RETRY, MISS), weights, k=num_tokens // chunk)
            for chunk, _ in layout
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

        args = layout, statuses, num_tokens, num_computed
        found, needed = longest_hit(*args, present={HIT, PENDING})
        possible, _ = longest_hit(*args, present={HIT, PENDING, RETRY})
        # A request may wait on a deferred lookup, and it has to if the answer can
        # change the hit. It also waits for a chunk that is still being written.
        allowed = {found} if found == possible and PENDING not in needed else {None}
        if any(RETRY in group for group in statuses):
            allowed.add(None)
            if possible < layout[0][0]:
                # It does not wait for a hit shorter than a full-attention chunk.
                allowed.add(0)
        assert hit in allowed, (args, found, possible)
        outcomes.add(None if hit is None else hit > 0)
    assert outcomes == {None, True, False}
