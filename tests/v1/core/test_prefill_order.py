# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from transformers import OPTConfig

from tests.v1.kv_connector.unit.utils import (
    create_scheduler as create_hybrid_scheduler,
)
from tests.v1.kv_connector.unit.utils import (
    create_vllm_config,
)
from vllm.config import KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.prefill_order import refresh_prefill_order, reserve_for_shorter
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.request import Request

from .utils import create_scheduler

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def model(tmp_path):
    OPTConfig(
        hidden_size=64,
        ffn_dim=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        vocab_size=128,
        max_position_embeddings=2048,
        architectures=["OPTForCausalLM"],
    ).save_pretrained(tmp_path)
    init_none_hash(sha256)
    return str(tmp_path)


@pytest.fixture
def scheduler(model):
    return create_scheduler(
        model=model,
        max_model_len=2048,
        max_num_batched_tokens=64,
        num_blocks=256,
        enable_prefix_caching=True,
        scheduling_policy="shortest-prefill-first",
        use_kv_connector=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "num_cpu_blocks": 64,
                "cpu_bytes_to_use_per_rank": 65536,
            },
        ),
    )


def _request(name, token, length, arrival):
    return Request(
        name,
        [token] * length,
        SamplingParams(max_tokens=1),
        None,
        arrival_time=arrival,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def test_cached_long_prompt_precedes_cold_short_prompt(scheduler):
    """Real admission must use the cached suffix cost, not prompt length."""
    seed = _request("seed", 1, 512, 0)
    cache = scheduler.kv_cache_manager
    assert cache.allocate_slots(seed, 480) is not None
    cache.cache_blocks(seed, 480)
    cache.free(seed)
    long = _request("long", 1, 512, 2)
    short = _request("short", 2, 128, 1)
    scheduler.add_request(short)
    scheduler.add_request(long)
    output = scheduler.schedule()
    assert [request.req_id for request in output.scheduled_new_reqs] == [
        "long",
        "short",
    ]
    assert output.num_scheduled_tokens["long"] == 32


def test_equal_work_preserves_arrival_order(scheduler):
    first = _request("first", 1, 32, 1)
    second = _request("second", 2, 32, 2)
    scheduler.add_request(second)
    scheduler.add_request(first)
    output = scheduler.schedule()
    assert [request.req_id for request in output.scheduled_new_reqs] == [
        "first",
        "second",
    ]


def test_partial_gpu_hit_does_not_count_unloadable_cpu_suffix(model):
    """Whole-block CPU copies cannot extend a fine-grained GPU checkpoint."""
    config = create_vllm_config(
        model=model,
        block_size=64,
        max_model_len=2048,
        max_num_batched_tokens=64,
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "num_cpu_blocks": 64,
            "cpu_bytes_to_use_per_rank": 65536,
        },
    )
    config.scheduler_config.policy = "shortest-prefill-first"
    config.cache_config.mamba_cache_mode = "align"
    config.cache_config.prefix_cache_retention_interval = 0
    specs = [
        FullAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        MambaSpec(
            block_size=64,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
        ),
    ]
    groups = [KVCacheGroupSpec([f"layer{i}"], spec) for i, spec in enumerate(specs)]
    kv_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(
                size=64 * spec.page_size_bytes,
                layers=group.layer_names,
                layer_stride=64 * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
            for group, spec in zip(groups, specs)
        ],
    )
    scheduler = create_hybrid_scheduler(
        config, num_blocks=64, kv_cache_config=kv_config, hash_block_size=16
    )
    long = _request("long", 1, 128, 1)
    short = _request("short", 2, 64, 2)
    manager = scheduler.connector.scheduler_manager
    # The real pools retain matching state at different boundaries: GPU16,
    # CPU64. No connector lookup or coordinator method is replaced.
    for pool, boundary in (
        (scheduler.kv_cache_manager.block_pool, 16),
        (manager.cpu_block_pool, 64),
    ):
        for group_id in range(2):
            blocks = pool.get_new_blocks(1)
            pool.cache_partial_block(
                request=long,
                block=blocks[0],
                num_tokens=boundary,
                kv_cache_group_id=group_id,
                block_size=64,
            )
            pool.free_blocks(blocks)
    _, local, _ = scheduler.kv_cache_manager.coordinator.find_longest_cache_hit(
        long.block_hashes, long.get_max_cache_hit_length()
    )
    assert local == 16
    assert manager.preview_num_matched_tokens(long, 0) == 64
    assert manager.get_num_new_matched_tokens(long, local) == (0, False)
    scheduler.add_request(long)
    scheduler.add_request(short)
    refresh_prefill_order(scheduler)
    assert [request.request_id for request in scheduler.waiting] == ["short", "long"]
    output = scheduler.schedule()
    assert [request.req_id for request in output.scheduled_new_reqs] == ["short"]
    # Hybrid prefill stops at the final hash boundary before its last token.
    assert output.num_scheduled_tokens == {"short": 48}


@pytest.mark.parametrize(
    "remaining,waiting,budget,alignment,slots,expected",
    [
        (100000, [], 16384, 64, 47, 16384),
        (100000, [1000, 2000], 16384, 64, 47, 13312),
        (100000, [1000], 16384, 64, 0, 16384),
        (100000, [1000, 2000], 16384, 64, 1, 15360),
        (100000, [16320], 16384, 64, 1, 64),
        (1024, [1024, 2048], 16384, 64, 2, 16384),
    ],
)
def test_shorter_work_reserves_aligned_budget(
    remaining, waiting, budget, alignment, slots, expected
):
    assert reserve_for_shorter(remaining, waiting, budget, alignment, slots) == expected
