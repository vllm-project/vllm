# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid Mamba prefix-caching extensions in align mode.

- `CacheConfig.mamba_extra_tail_checkpoint_tokens`: an extra block-aligned
  checkpoint before the prompt tail, retained under sparse retention.
- A sub-block budget cut stays on the hash grid.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from tests.v1.core.utils import create_requests, new_kv_cache_group
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    get_mamba_extra_tail_checkpoint_position,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

HASH = 16
BLOCK = 64
ALIGN = 16


@pytest.fixture(autouse=True)
def _none_hash() -> None:
    init_none_hash(sha256)


# ---------------------------------------------------------------------------
# Column and position rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "resume", "offset", "min_span", "expected"),
    [
        # Tail 992; 992 - 100 floored to the Mamba block.
        (1000, 0, 100, 0, 832),
        (1000, 0, 0, 0, 0),
        # Too short a prefill past its hit.
        (1000, 0, 100, 2000, 0),
        # At or below the hit.
        (1000, 832, 100, 0, 0),
        (1000, 900, 100, 0, 0),
    ],
)
def test_extra_tail_checkpoint_position(
    prompt: int, resume: int, offset: int, min_span: int, expected: int
) -> None:
    assert (
        get_mamba_extra_tail_checkpoint_position(
            prompt, resume, HASH, BLOCK, 0, offset, min_span
        )
        == expected
    )


# ---------------------------------------------------------------------------
# Scheduler split
# ---------------------------------------------------------------------------


def _split(
    request: Request,
    num_new_tokens: int,
    *,
    block_size: int = BLOCK,
    partial_hit: bool = True,
    shared_prefix_checkpoint: bool = False,
    max_num_scheduled_tokens: int = 8192,
    extra_tail_tokens: int = 0,
    extra_tail_min_span: int = 0,
) -> int:
    """Call the real `Scheduler._mamba_block_aligned_split` on a stub self."""
    stub = SimpleNamespace(
        block_size=block_size,
        cache_config=SimpleNamespace(
            block_size=block_size,
            mamba_extra_tail_checkpoint_min_span=extra_tail_min_span,
        ),
        mamba_block_size=block_size,
        hash_block_size=HASH,
        max_num_scheduled_tokens=max_num_scheduled_tokens,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        num_hash_lookahead_tokens=0,
        mamba_partial_cache_hit=partial_hit,
        mamba_shared_prefix_checkpoint=shared_prefix_checkpoint,
        mamba_has_prefill_checkpoint_blocks=True,
        mamba_prefill_checkpoint_alignment=ALIGN,
        mamba_extra_tail_checkpoint_tokens=extra_tail_tokens,
    )
    return Scheduler._mamba_block_aligned_split(stub, request, num_new_tokens)


def _request(prompt_len: int, computed: int = 0) -> Request:
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=HASH)
    request.num_computed_tokens = computed
    return request


@pytest.mark.parametrize("partial_hit", [False, True])
def test_sub_block_budget_cut_stays_on_the_hash_grid(partial_hit: bool) -> None:
    request = _request(3000)
    num_new = _split(
        request,
        500,
        block_size=1024,
        partial_hit=partial_hit,
        max_num_scheduled_tokens=500,
    )
    assert num_new == (496 if partial_hit else 500)


def test_extra_tail_checkpoint_ends_a_chunk() -> None:
    request = _request(1000)
    assert _split(request, 1000, extra_tail_tokens=100) == 832
    assert request.mamba_extra_checkpoint == 832
    # Decided once; the next chunk runs past it.
    request.num_computed_tokens = 832
    assert _split(request, 168, extra_tail_tokens=100) > 0
    assert request.mamba_extra_checkpoint == 832


def test_extra_tail_checkpoint_respects_the_min_span() -> None:
    request = _request(1000)
    num_new = _split(request, 1000, extra_tail_tokens=100, extra_tail_min_span=2000)
    assert num_new != 832
    assert request.mamba_extra_checkpoint == 0


# ---------------------------------------------------------------------------
# KV cache manager
# ---------------------------------------------------------------------------


def _manager(num_blocks: int = 64):
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=HASH,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(block_size=BLOCK, shapes=(1, 1), dtypes=(torch.float32,)),
                MambaManager.config(
                    enable_prefix_caching=True,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=ALIGN,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=config,
        max_model_len=8192,
        enable_caching=True,
        scheduler_block_size=BLOCK,
        hash_block_size=HASH,
    )
    assert manager.coordinator.enable_partial_hash_hits
    return manager


@pytest.mark.parametrize("extra", [0, 192])
def test_extra_tail_checkpoint_is_retained_under_sparse_retention(extra: int) -> None:
    manager = _manager()
    manager.coordinator.retention_interval = 0
    producer = make_request("producer", list(range(300)), HASH, sha256)
    producer.mamba_extra_checkpoint = extra
    computed = 0
    for end in (192, 300):
        assert manager.allocate_slots(producer, end - computed) is not None
        computed = producer.num_computed_tokens = end
        manager.new_step_starts()
    manager.free(producer)
    manager.new_step_starts()

    # Diverges a little past the extra checkpoint.
    probe = make_request("probe", list(range(200)) + [9999] * 40, HASH, sha256)
    _, hit, _ = manager.get_computed_blocks(probe)
    if extra:
        assert hit == 192
    else:
        assert hit < 192
