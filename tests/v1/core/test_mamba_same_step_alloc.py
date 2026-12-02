# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""allocate_slots must never take more blocks than its free-block check
counted. A synchronous (or same-step) connector load allocates the external hit
and the step's new tokens in one call; in Mamba "align" mode the hit's state
block is taken by allocate_external_computed_blocks apart from the blocks
allocate_new_blocks caps, so a chunk that leaves the hit's block needs one more
block than a first-allocation count that ignored it (real P/D: "Cannot get 1
free blocks from the pool" with the pool nearly full)."""

import pytest

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash

pytestmark = pytest.mark.cpu_test

MAMBA_BLOCK = 128
HASH = 16


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def _manager():
    config = _make_hybrid_kv_cache_config(MAMBA_BLOCK, 64, ["full", "mamba"])
    return make_kv_cache_manager(
        kv_cache_config=config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=HASH,
    )


def _spy_counts(manager) -> list[int]:
    counted: list[int] = []
    orig = manager.coordinator.get_num_blocks_to_allocate

    def spy(*a, **kw):
        n = orig(*a, **kw)
        counted.append(n)
        return n

    manager.coordinator.get_num_blocks_to_allocate = spy
    return counted


@pytest.mark.parametrize(
    "num_external,prompt_len",
    [
        (192, 300),  # hit mid-block 1, the step ends in block 2
        (128, 300),  # hit on a block boundary, the step ends in block 2
        (192, 250),  # the step stays in the hit's block
        (64, 200),
    ],
)
def test_sync_load_allocation_is_counted(num_external, prompt_len):
    manager = _manager()
    counted = _spy_counts(manager)
    request = make_request("r", list(range(prompt_len)), HASH, sha256)
    free = manager.block_pool.get_num_free_blocks()
    blocks = manager.allocate_slots(
        request,
        num_new_tokens=prompt_len - num_external,
        num_external_computed_tokens=num_external,
        delay_cache_blocks=True,
    )
    assert blocks is not None
    taken = free - manager.block_pool.get_num_free_blocks()
    assert taken <= counted[-1], (num_external, prompt_len, counted, taken)


@pytest.mark.parametrize("num_external,prompt_len", [(192, 300), (128, 300), (64, 200)])
def test_async_load_then_compute_allocations_are_counted(num_external, prompt_len):
    """The async-load path (hit first, compute in a later call) as a control."""
    manager = _manager()
    counted = _spy_counts(manager)
    request = make_request("r", list(range(prompt_len)), HASH, sha256)
    free = manager.block_pool.get_num_free_blocks()
    assert manager.allocate_slots(
        request, 0, num_external_computed_tokens=num_external, delay_cache_blocks=True
    )
    taken = free - manager.block_pool.get_num_free_blocks()
    assert taken <= counted[-1]
    request.num_computed_tokens = num_external
    manager.cache_blocks(request, num_external)
    free = manager.block_pool.get_num_free_blocks()
    assert manager.allocate_slots(request, prompt_len - num_external)
    assert free - manager.block_pool.get_num_free_blocks() <= counted[-1]
