# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DecodeBenchConnector.

Tests the functionality of the DecodeBenchConnector which fills KV cache
with dummy values for decode performance benchmarking.
"""

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    circular_buffer_layer,
    make_kv_cache_group,
    sliding_window_layer,
)
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

# ruff: noqa: E501
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
    DecodeBenchConnectorMetadata,
)
from vllm.forward_context import ForwardContext
from vllm.platforms import current_platform
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVQuantMode,
    MambaSpec,
)
from vllm.v1.request import Request

from .utils import (
    EOS_TOKEN_ID,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)


class DecodeBenchTestRunner:
    """Test runner for DecodeBenchConnector."""

    def __init__(
        self,
        block_size: int,
        num_gpu_blocks: int,
        kv_connector_extra_config: dict | None = None,
        *,
        kv_connector: str = "DecodeBenchConnector",
        enable_prefix_caching: bool = True,
    ):
        self.block_size = block_size
        self.num_gpu_blocks = num_gpu_blocks

        self.req_id = -1

        vllm_config = create_vllm_config(
            block_size=block_size,
            max_num_batched_tokens=1000,
            kv_connector=kv_connector,
            kv_connector_extra_config=kv_connector_extra_config,
        )

        vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
        self.vllm_config = vllm_config
        self.scheduler: Scheduler = create_scheduler(
            vllm_config, num_blocks=num_gpu_blocks
        )

        # Create worker-side connector
        self.worker_connector = KVConnectorFactory.create_connector(
            vllm_config,
            KVConnectorRole.WORKER,
            self.scheduler.kv_cache_config,
        )

        # Create dummy KV caches for testing
        # Shape: [num_blocks, 2, num_heads, block_size, head_dim]
        # Using simplified shape for testing
        num_heads = 4
        head_dim = 64
        layer_names = self.scheduler.kv_cache_config.kv_cache_groups[0].layer_names
        self.kv_caches = {
            layer_name: torch.zeros(num_gpu_blocks, 2, num_heads, block_size, head_dim)
            for layer_name in layer_names
        }

        # Register KV caches with worker connector
        self.worker_connector.register_kv_caches(self.kv_caches)

        # Extract scheduler-side connector
        scheduler_connector = self.scheduler.connector
        assert scheduler_connector is not None
        self.scheduler_connector = scheduler_connector

        init_none_hash(sha256)
        self._block_hasher = get_request_block_hasher(block_size, sha256)

        self._dummy_ctx: ForwardContext = ForwardContext(
            no_compile_layers={}, attn_metadata={}, slot_mapping={}
        )

    def new_request(self, token_ids: list[int]) -> Request:
        """Create a new request with given token IDs."""
        self.req_id += 1

        sampling_params = SamplingParams(max_tokens=100)
        sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)

        req = Request(
            request_id=str(self.req_id),
            prompt_token_ids=token_ids,
            sampling_params=sampling_params,
            pooling_params=None,
            block_hasher=self._block_hasher,
        )

        self.scheduler.add_request(req)
        return req

    def run_single_step(self, token_id: int = 0):
        """Run a single scheduler + worker step."""
        scheduler_output = self.scheduler.schedule()

        # Get connector metadata
        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        assert isinstance(kv_connector_metadata, DecodeBenchConnectorMetadata)

        # Bind metadata and load KV
        self.worker_connector.bind_connector_metadata(kv_connector_metadata)
        self.worker_connector.start_load_kv(self._dummy_ctx)

        if scheduler_output.total_num_scheduled_tokens > 0:
            self.worker_connector.wait_for_save()

        self.worker_connector.clear_connector_metadata()

        # Create model runner output
        model_runner_output = create_model_runner_output(
            reqs=self.scheduler.running,
            token_id=token_id,
        )

        self.scheduler.update_from_output(scheduler_output, model_runner_output)

        return scheduler_output, kv_connector_metadata


def test_decode_bench_connector_basic():
    """Test basic functionality of DecodeBenchConnector."""
    block_size = 16
    num_gpu_blocks = 100

    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=num_gpu_blocks)

    # Create a request with multiple blocks worth of tokens
    num_tokens = block_size * 3  # 3 blocks
    token_ids = [1] * num_tokens

    req = runner.new_request(token_ids)

    # Run first step - should fill KV cache with dummy values
    scheduler_output, metadata = runner.run_single_step()

    # Check that get_num_new_matched_tokens returned correct value
    # Should be num_tokens - 1 (all except the last token for decode)
    expected_fill_tokens = num_tokens - 1

    # Check metadata has the request to fill
    assert len(metadata.reqs_to_fill) == 1
    assert req.request_id in metadata.reqs_to_fill

    block_ids_per_group, num_tokens_to_fill = metadata.reqs_to_fill[req.request_id]
    assert num_tokens_to_fill == expected_fill_tokens

    # For standard attention, there's only one group
    assert len(block_ids_per_group) == 1
    block_ids = block_ids_per_group[0]

    # Calculate expected number of blocks
    expected_num_blocks = (expected_fill_tokens + block_size - 1) // block_size
    assert len(block_ids) == expected_num_blocks

    # Verify KV caches were filled with constant value
    for kv_cache in runner.kv_caches.values():
        for block_id in block_ids:
            # Check that the block was filled
            block_data = kv_cache[block_id]
            # Should be filled with constant value 0.015
            assert torch.allclose(block_data, torch.tensor(0.015))


@pytest.mark.parametrize(
    ("prompt_tokens", "cached_tokens", "startup_fill"),
    [(48, 32, False), (48, 32, True), (49, 33, False), (16, 0, False), (8, 0, False)],
)
def test_prefill_bench_connector_schedules_uncached_prompt_suffix(
    prompt_tokens, cached_tokens, startup_fill
):
    block_size = 16
    runner = DecodeBenchTestRunner(
        block_size=block_size,
        num_gpu_blocks=8,
        kv_connector="PrefillBenchConnector",
        kv_connector_extra_config={
            "uncached_prompt_tokens": 16,
            "startup_fill": startup_fill,
        },
        enable_prefix_caching=False,
    )
    req = runner.new_request(list(range(prompt_tokens)))
    output, metadata = runner.run_single_step()

    (scheduled_req,) = output.scheduled_new_reqs
    assert scheduled_req.num_computed_tokens == cached_tokens
    assert output.num_scheduled_tokens == {
        req.request_id: prompt_tokens - cached_tokens
    }
    expected_fills = {}
    if cached_tokens and not startup_fill:
        num_prefix_blocks = (cached_tokens + block_size - 1) // block_size
        prefix_blocks = scheduled_req.block_ids[0][:num_prefix_blocks]
        expected_fills[req.request_id] = ((prefix_blocks,), cached_tokens)
        for kv_cache in runner.kv_caches.values():
            torch.testing.assert_close(
                kv_cache[prefix_blocks], torch.full_like(kv_cache[prefix_blocks], 0.015)
            )
    assert metadata.reqs_to_fill == expected_fills


@pytest.mark.parametrize(
    ("extra_config", "enable_prefix_caching", "error"),
    [
        ({}, False, "positive integer"),
        ({"uncached_prompt_tokens": 0}, False, "positive integer"),
        ({"uncached_prompt_tokens": True}, False, "positive integer"),
        ({"uncached_prompt_tokens": 0.95}, False, "positive integer"),
        ({"uncached_prompt_tokens": 16}, True, "--no-enable-prefix-caching"),
    ],
)
def test_prefill_bench_connector_rejects_invalid_config(
    extra_config, enable_prefix_caching, error
):
    with pytest.raises(ValueError, match=error):
        DecodeBenchTestRunner(
            block_size=16,
            num_gpu_blocks=8,
            kv_connector="PrefillBenchConnector",
            kv_connector_extra_config=extra_config,
            enable_prefix_caching=enable_prefix_caching,
        )


def test_prefill_bench_connector_refills_preempted_request():
    runner = DecodeBenchTestRunner(
        block_size=16,
        num_gpu_blocks=8,
        kv_connector="PrefillBenchConnector",
        kv_connector_extra_config={"uncached_prompt_tokens": 16},
        enable_prefix_caching=False,
    )
    req = runner.new_request(list(range(48)))
    runner.run_single_step()
    assert runner.scheduler.reset_prefix_cache(reset_running_requests=True)

    output, metadata = runner.run_single_step()
    # The resumed request also recomputes the token sampled in the first step.
    assert output.num_scheduled_tokens == {req.request_id: 17}
    assert metadata.reqs_to_fill[req.request_id][1] == 32


def test_decode_bench_connector_prefix_hit_fills_only_suffix_blocks():
    """A local prefix-cache hit shifts the fill to the suffix blocks."""
    block_size = 16
    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=100)

    prefix = list(range(1, 1 + block_size * 3))
    req1 = runner.new_request(prefix)
    _, metadata = runner.run_single_step()
    (prefix_block_ids,), _ = metadata.reqs_to_fill[req1.request_id]
    assert len(prefix_block_ids) == 3

    scheduler_output = runner.scheduler.schedule()
    runner.scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            reqs=runner.scheduler.running,
            token_id=EOS_TOKEN_ID,
            use_eos=True,
        ),
    )
    assert not runner.scheduler.running

    suffix = list(range(1000, 1000 + block_size * 2))
    req2 = runner.new_request(prefix + suffix)
    _, metadata = runner.run_single_step()
    (fill_block_ids,), num_tokens_to_fill = metadata.reqs_to_fill[req2.request_id]

    req2_block_ids = runner.scheduler.kv_cache_manager.get_block_ids(req2.request_id)[0]
    assert req2_block_ids[:3] == prefix_block_ids
    assert num_tokens_to_fill == len(suffix) - 1
    assert fill_block_ids == req2_block_ids[3:5]
    assert set(fill_block_ids).isdisjoint(prefix_block_ids)
    for kv_cache in runner.kv_caches.values():
        for block_id in fill_block_ids:
            assert torch.allclose(kv_cache[block_id], torch.tensor(0.015))


def test_decode_bench_connector_fills_each_hma_group():
    """Each cache group is filled using its own block IDs."""
    block_size = 16
    num_gpu_blocks = 8
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
    )
    kv_cache_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["group_0_layer"], kv_cache_spec),
            make_kv_cache_group(["group_1_layer"], kv_cache_spec),
        ],
    )
    connector = DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.WORKER,
        kv_cache_config,
    )
    group_0_cache = torch.zeros(num_gpu_blocks, 2)
    group_1_cache = torch.zeros(num_gpu_blocks, 2)
    connector.register_kv_caches(
        {
            "group_0_layer": group_0_cache,
            "group_1_layer": group_1_cache,
        }
    )
    connector.bind_connector_metadata(
        DecodeBenchConnectorMetadata(reqs_to_fill={"request": (([1], [5]), block_size)})
    )

    connector.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )

    assert torch.allclose(group_0_cache[1], torch.tensor(0.015))
    assert torch.count_nonzero(group_0_cache[5]) == 0
    assert torch.count_nonzero(group_1_cache[1]) == 0
    assert torch.allclose(group_1_cache[5], torch.tensor(0.015))


def test_decode_bench_connector_zero_fills_circular_buffer_groups():
    """Circular buffers are zeroed to preserve packed non-floating metadata."""
    num_gpu_blocks = 8
    vllm_config = create_vllm_config(
        block_size=16,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["circular_layer"],
                circular_buffer_layer(
                    block_size=2,
                    num_kv_heads=1,
                    head_size=16,
                    head_size_v=0,
                    dtype=torch.bfloat16,
                ),
            ),
        ],
    )
    connector = DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.WORKER,
        kv_cache_config,
    )
    circular_cache = torch.ones(num_gpu_blocks, 16, dtype=torch.bfloat16)
    connector.register_kv_caches({"circular_layer": circular_cache})
    connector.bind_connector_metadata(
        DecodeBenchConnectorMetadata(reqs_to_fill={"request": (([5],), 1)})
    )

    connector.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )

    expected_circular = torch.ones_like(circular_cache)
    expected_circular[5] = 0
    assert torch.equal(circular_cache, expected_circular)


def test_decode_bench_connector_selects_external_blocks_per_group():
    """External fills follow the local prefix using each group's block size."""
    vllm_config = create_vllm_config(
        block_size=16,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
    )
    kv_cache_groups = [
        make_kv_cache_group(
            ["full_attention"],
            AttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["compressor_ring"],
            circular_buffer_layer(
                block_size=32,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
    ]
    connector = DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.SCHEDULER,
        KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=kv_cache_groups,
        ),
    )
    num_local_tokens = 32
    num_external_tokens = 17
    request = create_request(
        request_id=1,
        num_tokens=num_local_tokens + num_external_tokens + 1,
        block_size=16,
    )
    blocks = KVCacheBlocks(
        (
            [
                KVCacheBlock(block_id=0),
                KVCacheBlock(block_id=1),
                # Full external blocks may already be hashed by allocate_slots().
                KVCacheBlock(
                    block_id=2,
                    block_hash=make_block_hash_with_group_id(
                        BlockHash(b"external-full-block"), 0
                    ),
                    block_hash_num_tokens=48,
                ),
                KVCacheBlock(block_id=3),
            ],
            [KVCacheBlock(block_id=4)],
        )
    )

    connector.update_state_after_alloc(request, blocks, num_external_tokens)
    metadata = connector.build_connector_meta(SchedulerOutput.make_empty())

    assert isinstance(metadata, DecodeBenchConnectorMetadata)
    block_ids_per_group, num_tokens = metadata.reqs_to_fill[request.request_id]
    assert block_ids_per_group == ([2, 3], [4])
    assert num_tokens == num_external_tokens


def test_decode_bench_connector_skips_non_transfer_groups():
    """Groups with enable_kv_transfer=False get no blocks to fill.

    Regression test: HiSparse hot groups opt out of external KV transfer
    and have a bounded per-request allocation that does not scale with
    sequence length; the connector applied token-paged block-range math to
    them and asserted once the sequence outgrew the allocation.
    """
    vllm_config = create_vllm_config(
        block_size=16,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["attention"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
            make_kv_cache_group(
                ["hot"],
                HiSparseHotManager.layer_config(
                    HiSparsePageSpec(block_size=16, page_size=1024),
                    blocks_per_request=2,
                ),
                enable_kv_transfer=False,
            ),
        ],
    )
    scheduler_connector = DecodeBenchConnector(
        vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
    )
    num_external_tokens = 48
    request = create_request(
        request_id=1, num_tokens=num_external_tokens + 1, block_size=16
    )
    blocks = KVCacheBlocks(
        (
            [
                KVCacheBlock(block_id=1),
                KVCacheBlock(block_id=2),
                KVCacheBlock(block_id=3),
            ],
            [KVCacheBlock(block_id=4), KVCacheBlock(block_id=5)],
        )
    )
    scheduler_connector.update_state_after_alloc(request, blocks, num_external_tokens)
    metadata = scheduler_connector.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(metadata, DecodeBenchConnectorMetadata)
    assert metadata.reqs_to_fill == {
        request.request_id: (([1, 2, 3], []), num_external_tokens)
    }


def test_decode_bench_connector_selects_unaligned_external_block():
    """An external interval includes the block containing its first token."""
    block_size = 32
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
    )
    kv_cache_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    connector = DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.SCHEDULER,
        KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[make_kv_cache_group(["layer"], kv_cache_spec)],
        ),
    )
    num_local_tokens = 23
    num_external_tokens = 17
    request = create_request(
        request_id=1,
        num_tokens=num_local_tokens + num_external_tokens + 1,
        block_size=block_size,
    )
    blocks = KVCacheBlocks(([KVCacheBlock(block_id=1), KVCacheBlock(block_id=2)],))

    connector.update_state_after_alloc(request, blocks, num_external_tokens)
    metadata = connector.build_connector_meta(SchedulerOutput.make_empty())

    assert isinstance(metadata, DecodeBenchConnectorMetadata)
    assert metadata.reqs_to_fill[request.request_id] == (
        ([1, 2],),
        num_external_tokens,
    )


def test_decode_bench_connector_skips_null_padding():
    """External fills exclude null padding from a sliding-window group."""
    block_size = 16
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
    )
    kv_cache_layer = sliding_window_layer(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=2 * block_size,
    )
    connector = DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.SCHEDULER,
        KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[make_kv_cache_group(["layer"], kv_cache_layer)],
        ),
    )
    num_external_tokens = 4 * block_size
    request = create_request(
        request_id=1,
        num_tokens=num_external_tokens + 1,
        block_size=block_size,
    )
    null_block = KVCacheBlock(block_id=0, is_null=True)
    blocks = KVCacheBlocks(
        (
            [
                null_block,
                null_block,
                KVCacheBlock(block_id=1),
                KVCacheBlock(block_id=2),
                KVCacheBlock(block_id=3),
            ],
        )
    )

    connector.update_state_after_alloc(request, blocks, num_external_tokens)
    metadata = connector.build_connector_meta(SchedulerOutput.make_empty())

    assert isinstance(metadata, DecodeBenchConnectorMetadata)
    assert metadata.reqs_to_fill[request.request_id] == (
        ([1, 2],),
        num_external_tokens,
    )


def test_decode_bench_connector_uses_per_group_dcp_block_sizes():
    """DCP scales target blocks but not the replicated draft's window."""
    block_size = 16
    dcp_world_size = 2
    vllm_config = create_vllm_config(
        block_size=block_size,
        kv_connector="DecodeBenchConnector",
    )
    vllm_config.parallel_config.decode_context_parallel_size = dcp_world_size
    full_attention = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    sliding_window = sliding_window_layer(
        dcp_sharded=False,
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=2 * block_size,
    )
    connector = DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.SCHEDULER,
        KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(["full_attention"], full_attention),
                make_kv_cache_group(["sliding_window"], sliding_window),
            ],
        ),
    )
    num_external_tokens = block_size * dcp_world_size + 1
    request = create_request(
        request_id=1,
        num_tokens=num_external_tokens + 1,
        block_size=block_size,
    )
    blocks = KVCacheBlocks(
        (
            [KVCacheBlock(block_id=i) for i in (1, 2, 3)],
            [KVCacheBlock(block_id=i) for i in (5, 6, 7, 8)],
        )
    )

    connector.update_state_after_alloc(request, blocks, num_external_tokens)
    metadata = connector.build_connector_meta(SchedulerOutput.make_empty())

    assert isinstance(metadata, DecodeBenchConnectorMetadata)
    assert metadata.reqs_to_fill[request.request_id] == (
        ([1, 2], [5, 6, 7]),
        num_external_tokens,
    )


def test_decode_bench_connector_no_refill():
    """Test that DecodeBenchConnector only fills once per request."""
    block_size = 16
    num_gpu_blocks = 100

    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=num_gpu_blocks)

    # Create a request
    num_tokens = block_size * 2
    token_ids = [1] * num_tokens

    runner.new_request(token_ids)

    # Run first step - should fill KV cache
    _, metadata1 = runner.run_single_step()
    assert len(metadata1.reqs_to_fill) == 1

    # Run second step - should NOT fill again (already filled)
    _, metadata2 = runner.run_single_step()
    assert len(metadata2.reqs_to_fill) == 0


def test_decode_bench_connector_single_token():
    """Test DecodeBenchConnector with single token request."""
    block_size = 16
    num_gpu_blocks = 100

    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=num_gpu_blocks)

    # Create a request with just 1 token
    # Should not fill anything (need at least 2 tokens: 1 to fill, 1 to decode)
    token_ids = [1]

    runner.new_request(token_ids)

    # Run step - should NOT fill KV cache
    _, metadata = runner.run_single_step()
    assert len(metadata.reqs_to_fill) == 0


def test_decode_bench_connector_two_tokens():
    """Test DecodeBenchConnector with two token request."""
    block_size = 16
    num_gpu_blocks = 100

    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=num_gpu_blocks)

    # Create a request with 2 tokens
    # Should fill 1 token (first token), decode the second
    token_ids = [1, 2]

    req = runner.new_request(token_ids)

    # Run step
    _, metadata = runner.run_single_step()

    assert len(metadata.reqs_to_fill) == 1
    assert req.request_id in metadata.reqs_to_fill

    block_ids_per_group, num_tokens_to_fill = metadata.reqs_to_fill[req.request_id]
    assert num_tokens_to_fill == 1
    # For standard attention, there's only one group
    assert len(block_ids_per_group) == 1
    assert len(block_ids_per_group[0]) == 1  # 1 token needs 1 block


def test_decode_bench_connector_large_context():
    """Test DecodeBenchConnector with large context size."""
    block_size = 16
    num_gpu_blocks = 1000

    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=num_gpu_blocks)

    # Create a request with many blocks
    num_blocks = 20
    num_tokens = block_size * num_blocks
    token_ids = list(range(num_tokens))

    req = runner.new_request(token_ids)

    # Run step
    _, metadata = runner.run_single_step()

    assert len(metadata.reqs_to_fill) == 1
    assert req.request_id in metadata.reqs_to_fill

    block_ids_per_group, num_tokens_to_fill = metadata.reqs_to_fill[req.request_id]

    # Should fill all tokens except the last one
    expected_fill_tokens = num_tokens - 1
    assert num_tokens_to_fill == expected_fill_tokens

    # For standard attention, there's only one group
    assert len(block_ids_per_group) == 1
    block_ids = block_ids_per_group[0]

    # Calculate expected number of blocks
    expected_num_blocks = (expected_fill_tokens + block_size - 1) // block_size
    assert len(block_ids) == expected_num_blocks

    # Verify blocks were filled
    for kv_cache in runner.kv_caches.values():
        for block_id in block_ids:
            block_data = kv_cache[block_id]
            assert torch.allclose(block_data, torch.tensor(0.015))


def test_decode_bench_connector_multiple_requests():
    """Test DecodeBenchConnector with multiple sequential requests."""
    block_size = 16
    num_gpu_blocks = 100

    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=num_gpu_blocks)

    # First request
    req1 = runner.new_request([1] * (block_size * 2))
    _, metadata1 = runner.run_single_step()

    assert len(metadata1.reqs_to_fill) == 1
    assert req1.request_id in metadata1.reqs_to_fill

    # Complete first request
    while runner.scheduler.running:
        runner.run_single_step()

    # Add EOS to finish
    scheduler_output = runner.scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=runner.scheduler.running,
        token_id=EOS_TOKEN_ID,
        use_eos=True,
    )
    runner.scheduler.update_from_output(scheduler_output, model_runner_output)

    # Second request - should also get filled
    req2 = runner.new_request([2] * (block_size * 3))
    _, metadata2 = runner.run_single_step()

    assert len(metadata2.reqs_to_fill) == 1
    assert req2.request_id in metadata2.reqs_to_fill

    # Different request should have different metadata
    _, num_tokens1 = metadata1.reqs_to_fill[req1.request_id]
    _, num_tokens2 = metadata2.reqs_to_fill[req2.request_id]

    assert num_tokens1 == block_size * 2 - 1
    assert num_tokens2 == block_size * 3 - 1


def test_decode_bench_connector_partial_block():
    """Test DecodeBenchConnector with partial block filling."""
    block_size = 16
    num_gpu_blocks = 100

    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=num_gpu_blocks)

    # Create a request that doesn't align to block boundaries
    # e.g., 2.5 blocks worth of tokens
    num_tokens = block_size * 2 + block_size // 2
    token_ids = [1] * num_tokens

    req = runner.new_request(token_ids)

    # Run step
    _, metadata = runner.run_single_step()

    assert len(metadata.reqs_to_fill) == 1
    assert req.request_id in metadata.reqs_to_fill

    block_ids_per_group, num_tokens_to_fill = metadata.reqs_to_fill[req.request_id]

    # Should fill all tokens except the last one
    expected_fill_tokens = num_tokens - 1
    assert num_tokens_to_fill == expected_fill_tokens

    # For standard attention, there's only one group
    assert len(block_ids_per_group) == 1
    block_ids = block_ids_per_group[0]

    # Should allocate 3 blocks to hold the partial data
    expected_num_blocks = 3
    assert len(block_ids) == expected_num_blocks


def test_decode_bench_connector_concurrent_requests():
    """Test DecodeBenchConnector with multiple concurrent requests in the same batch."""
    block_size = 16
    num_gpu_blocks = 1000

    runner = DecodeBenchTestRunner(block_size=block_size, num_gpu_blocks=num_gpu_blocks)

    # Create multiple requests that will be batched together
    req1 = runner.new_request([1] * (block_size * 2))
    req2 = runner.new_request([2] * (block_size * 3))
    req3 = runner.new_request([3] * (block_size * 1))

    # Run first step - all requests should be filled concurrently
    _, metadata = runner.run_single_step()

    # All three requests should be in the metadata
    assert len(metadata.reqs_to_fill) == 3
    assert req1.request_id in metadata.reqs_to_fill
    assert req2.request_id in metadata.reqs_to_fill
    assert req3.request_id in metadata.reqs_to_fill

    # Verify each request has correct fill info
    block_ids_per_group1, num_tokens1 = metadata.reqs_to_fill[req1.request_id]
    block_ids_per_group2, num_tokens2 = metadata.reqs_to_fill[req2.request_id]
    block_ids_per_group3, num_tokens3 = metadata.reqs_to_fill[req3.request_id]

    # Verify token counts (all tokens except last one)
    assert num_tokens1 == block_size * 2 - 1
    assert num_tokens2 == block_size * 3 - 1
    assert num_tokens3 == block_size * 1 - 1

    # Verify block counts for each request
    assert len(block_ids_per_group1[0]) == 2  # 2 blocks
    assert len(block_ids_per_group2[0]) == 3  # 3 blocks
    assert len(block_ids_per_group3[0]) == 1  # 1 block

    # Verify all blocks are filled in KV cache
    for block_ids_per_group, _ in metadata.reqs_to_fill.values():
        block_ids = block_ids_per_group[0]
        for kv_cache in runner.kv_caches.values():
            for block_id in block_ids:
                block_data = kv_cache[block_id]
                assert torch.allclose(block_data, torch.tensor(0.015))

    # Run second step - should NOT fill again (already filled)
    _, metadata2 = runner.run_single_step()
    assert len(metadata2.reqs_to_fill) == 0


def _fill_single_block(cache_dtype, spec_dtype, kv_quant_mode, cache, fill_std=0.0):
    """Fill block 1 of a one-layer cache through the worker connector."""
    vllm_config = create_vllm_config(
        block_size=16,
        kv_connector="DecodeBenchConnector",
        kv_connector_extra_config={"fill_std": fill_std},
        cache_dtype=cache_dtype,
    )
    kv_cache_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=spec_dtype,
        kv_quant_mode=kv_quant_mode,
    )
    connector = DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.WORKER,
        KVCacheConfig(
            num_blocks=cache.shape[0],
            kv_cache_tensors=[],
            kv_cache_groups=[make_kv_cache_group(["layer"], kv_cache_spec)],
        ),
    )
    connector.register_kv_caches({"layer": cache})
    connector.bind_connector_metadata(
        DecodeBenchConnectorMetadata(reqs_to_fill={"request": (([1],), 16)})
    )
    connector.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )


@pytest.mark.parametrize(
    "cache_dtype,spec_dtype,kv_quant_mode,fp8_dtype",
    [
        (
            "fp8",
            torch.uint8,
            KVQuantMode.FP8_PER_TENSOR,
            current_platform.fp8_dtype(),
        ),
        ("fp8_e5m2", torch.uint8, KVQuantMode.FP8_PER_TENSOR, torch.float8_e5m2),
        ("auto", torch.float8_e4m3fn, KVQuantMode.NONE, torch.float8_e4m3fn),
    ],
)
@pytest.mark.parametrize("fill_std", [0.0, 0.1])
def test_decode_bench_connector_fills_fp8_caches(
    cache_dtype, spec_dtype, kv_quant_mode, fp8_dtype, fill_std
):
    """fp8 caches, including ones stored as uint8, get encoded fill values."""
    cache = torch.zeros(4, 16, 8, dtype=spec_dtype)
    _fill_single_block(cache_dtype, spec_dtype, kv_quant_mode, cache, fill_std)

    values = cache.view(fp8_dtype).float()
    assert torch.count_nonzero(values[[0, 2, 3]]) == 0
    filled = values[1]
    if fill_std == 0:
        expected = torch.tensor(0.015).to(fp8_dtype).float()
        torch.testing.assert_close(filled, expected.expand_as(filled))
    else:
        assert torch.isfinite(filled).all()
        assert filled.std() > 0


def test_decode_bench_connector_zero_fills_packed_uint8_caches():
    """uint8 layouts that do not hold plain fp8 values are zeroed."""
    cache = torch.full((4, 16, 8), 7, dtype=torch.uint8)
    _fill_single_block("nvfp4", torch.uint8, KVQuantMode.NVFP4, cache)

    assert torch.count_nonzero(cache[1]) == 0
    assert torch.all(cache[[0, 2, 3]] == 7)


@pytest.mark.parametrize("fill_std", [0.0, 0.1])
def test_decode_bench_connector_startup_fill_fills_registered_caches(fill_std):
    """Startup fill writes every cache view in place, including strided views."""
    vllm_config = create_vllm_config(
        block_size=16,
        kv_connector="DecodeBenchConnector",
        kv_connector_extra_config={"startup_fill": True, "fill_std": fill_std},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["attention", "transposed"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
        ],
    )
    connector = DecodeBenchConnector(
        vllm_config, KVConnectorRole.WORKER, kv_cache_config
    )
    attention = torch.full((4, 2, 16), -1.0)
    transposed = torch.full((2, 4, 16), -1.0).transpose(0, 1)
    connector.register_kv_caches({"attention": attention, "transposed": transposed})

    for filled in (attention, transposed):
        if fill_std == 0:
            torch.testing.assert_close(filled, torch.full_like(filled, 0.015))
        else:
            assert torch.isfinite(filled).all()
            assert filled.std() > 0


@pytest.mark.parametrize("fill_std", [0.0, 0.1])
def test_decode_bench_connector_startup_fill_encodes_fp8_caches(fill_std):
    """Startup fill encodes values in the fp8 dtype of a uint8 fp8 cache."""
    vllm_config = create_vllm_config(
        block_size=16,
        kv_connector="DecodeBenchConnector",
        kv_connector_extra_config={"startup_fill": True, "fill_std": fill_std},
        cache_dtype="fp8",
    )
    kv_cache_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    connector = DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.WORKER,
        KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[make_kv_cache_group(["layer"], kv_cache_spec)],
        ),
    )
    cache = torch.zeros(4, 16, 8, dtype=torch.uint8)
    connector.register_kv_caches({"layer": cache})

    values = cache.view(current_platform.fp8_dtype()).float()
    if fill_std == 0:
        expected = torch.tensor(0.015).to(current_platform.fp8_dtype()).float()
        torch.testing.assert_close(values, expected.expand_as(values))
    else:
        assert torch.isfinite(values).all()
        assert values.std() > 0


def test_decode_bench_connector_startup_fill_keeps_zeroed_groups_per_request():
    """Attention blocks the engine zeroes on allocation are filled per request."""
    vllm_config = create_vllm_config(
        block_size=16,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
        kv_connector_extra_config={"startup_fill": True},
    )
    # Mamba layers make the engine zero newly allocated attention blocks.
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["attention"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
            make_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=16,
                    shapes=((4,), (4,)),
                    dtypes=(torch.float32, torch.float32),
                ),
            ),
        ],
    )
    assert kv_cache_config.needs_kv_cache_zeroing
    scheduler_connector = DecodeBenchConnector(
        vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
    )
    num_external_tokens = 17
    request = create_request(
        request_id=1, num_tokens=num_external_tokens + 1, block_size=16
    )
    blocks = KVCacheBlocks(
        (
            [KVCacheBlock(block_id=1), KVCacheBlock(block_id=2)],
            [KVCacheBlock(block_id=3)],
        )
    )
    scheduler_connector.update_state_after_alloc(request, blocks, num_external_tokens)
    metadata = scheduler_connector.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(metadata, DecodeBenchConnectorMetadata)
    assert metadata.reqs_to_fill == {
        request.request_id: (([1, 2], []), num_external_tokens)
    }

    worker_connector = DecodeBenchConnector(
        vllm_config, KVConnectorRole.WORKER, kv_cache_config
    )
    attention = torch.full((4, 2), -1.0)
    mamba_states = (torch.zeros(4, 4), torch.zeros(4, 4))
    worker_connector.register_kv_caches({"attention": attention, "mamba": mamba_states})
    assert torch.all(attention == -1.0)

    worker_connector.bind_connector_metadata(metadata)
    worker_connector.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )
    torch.testing.assert_close(attention[1:3], torch.full_like(attention[1:3], 0.015))
    assert torch.all(attention[[0, 3]] == -1.0)


def test_decode_bench_connector_startup_fill_skips_per_step_fill():
    """Admitted requests need no per-step fill and leave existing KV intact."""
    block_size = 16
    runner = DecodeBenchTestRunner(
        block_size=block_size,
        num_gpu_blocks=100,
        kv_connector_extra_config={"startup_fill": True},
    )
    for kv_cache in runner.kv_caches.values():
        torch.testing.assert_close(kv_cache, torch.full_like(kv_cache, 0.015))
        kv_cache.fill_(7.0)

    req1 = runner.new_request([1] * (block_size * 2))
    scheduler_output, metadata = runner.run_single_step()
    assert scheduler_output.num_scheduled_tokens == {req1.request_id: 1}
    assert scheduler_output.scheduled_new_reqs[0].num_computed_tokens == (
        block_size * 2 - 1
    )
    assert metadata.reqs_to_fill == {}

    req2 = runner.new_request([2] * (block_size * 3))
    scheduler_output, metadata = runner.run_single_step()
    assert scheduler_output.num_scheduled_tokens == {
        req1.request_id: 1,
        req2.request_id: 1,
    }
    assert metadata.reqs_to_fill == {}

    # A re-admitted (e.g. preempted) request is not reported again.
    assert runner.scheduler_connector.get_num_new_matched_tokens(req1, 0) == (
        0,
        False,
    )
    for kv_cache in runner.kv_caches.values():
        assert torch.all(kv_cache == 7.0)


def test_decode_bench_connector_startup_fill_keeps_circular_buffer_zero_fill():
    """Circular buffers are still zeroed per request with startup fill."""
    vllm_config = create_vllm_config(
        block_size=16,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
        kv_connector_extra_config={"startup_fill": True},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["full_attention"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
            make_kv_cache_group(
                ["compressor_ring"],
                circular_buffer_layer(
                    block_size=32, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
        ],
    )
    scheduler_connector = DecodeBenchConnector(
        vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
    )
    num_external_tokens = 17
    request = create_request(
        request_id=1, num_tokens=num_external_tokens + 1, block_size=16
    )
    blocks = KVCacheBlocks(
        (
            [KVCacheBlock(block_id=1), KVCacheBlock(block_id=2)],
            [KVCacheBlock(block_id=4)],
        )
    )
    scheduler_connector.update_state_after_alloc(request, blocks, num_external_tokens)
    metadata = scheduler_connector.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(metadata, DecodeBenchConnectorMetadata)
    assert metadata.reqs_to_fill == {
        request.request_id: (([], [4]), num_external_tokens)
    }

    worker_connector = DecodeBenchConnector(
        vllm_config, KVConnectorRole.WORKER, kv_cache_config
    )
    attention_cache = torch.zeros(8, 2)
    ring_cache = torch.ones(8, 2)
    worker_connector.register_kv_caches(
        {"full_attention": attention_cache, "compressor_ring": ring_cache}
    )
    assert torch.all(ring_cache == 1.0)
    worker_connector.bind_connector_metadata(metadata)
    worker_connector.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )

    torch.testing.assert_close(attention_cache, torch.full_like(attention_cache, 0.015))
    expected_ring = torch.ones_like(ring_cache)
    expected_ring[4] = 0
    assert torch.equal(ring_cache, expected_ring)

def _make_decode_bench_worker(
    layer_names: list[str],
    kv_cache_spec: FullAttentionSpec,
    num_gpu_blocks: int = 8,
) -> DecodeBenchConnector:
    vllm_config = create_vllm_config(
        block_size=kv_cache_spec.block_size,
        max_num_batched_tokens=1000,
        kv_connector="DecodeBenchConnector",
    )
    return DecodeBenchConnector(
        vllm_config,
        KVConnectorRole.WORKER,
        KVCacheConfig(
            num_blocks=num_gpu_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(layer_names, kv_cache_spec)],
        ),
    )


def _bind_and_fill(
    connector: DecodeBenchConnector,
    reqs_to_fill: dict[str, tuple[tuple[list[int], ...], int]],
) -> None:
    connector.bind_connector_metadata(
        DecodeBenchConnectorMetadata(reqs_to_fill=reqs_to_fill)
    )
    connector.start_load_kv(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    )


@pytest.mark.parametrize(
    ("reqs_blocks", "expected_blocks"),
    [
        ({"r0": [1, 2, 3], "r1": [3, 4]}, [1, 2, 3, 4]),
        ({"r0": [1, 5], "r1": [5, 7]}, [1, 5, 7]),
        ({"r0": [2], "r1": [2], "r2": [2]}, [2]),
    ],
)
def test_decode_bench_connector_fills_unique_blocks_once(reqs_blocks, expected_blocks):
    """Overlapping block IDs across requests are merged and filled once."""
    num_gpu_blocks = 8
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    connector = _make_decode_bench_worker(["layer"], spec, num_gpu_blocks)
    kv_cache = torch.zeros(num_gpu_blocks, 2)
    connector.register_kv_caches({"layer": kv_cache})

    block_fill_calls: list[tuple[int, tuple[int, ...]]] = []
    worker = connector.connector_worker
    assert worker is not None
    orig_fill = worker._fill_block_tensor

    def _counting_fill(cache, block_ids, fill_mean, fill_std, fill_dtype):
        block_fill_calls.append((id(cache), tuple(block_ids)))
        return orig_fill(cache, block_ids, fill_mean, fill_std, fill_dtype)

    worker._fill_block_tensor = _counting_fill  # type: ignore[method-assign]
    _bind_and_fill(
        connector,
        {
            req_id: ((block_ids,), 16 * len(block_ids))
            for req_id, block_ids in reqs_blocks.items()
        },
    )

    assert block_fill_calls == [(id(kv_cache), tuple(expected_blocks))]
    expected = set(expected_blocks)
    for block_id in range(num_gpu_blocks):
        if block_id in expected:
            assert torch.allclose(kv_cache[block_id], torch.tensor(0.015))
        else:
            assert torch.count_nonzero(kv_cache[block_id]) == 0


def test_decode_bench_connector_fills_shared_layer_tensor_once():
    """Layers that alias the same KV tensor are filled once per invocation."""
    num_gpu_blocks = 8
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    connector = _make_decode_bench_worker(["layer_a", "layer_b"], spec, num_gpu_blocks)
    shared = torch.zeros(num_gpu_blocks, 2)
    connector.register_kv_caches({"layer_a": shared, "layer_b": shared})

    block_fill_calls: list[int] = []
    worker = connector.connector_worker
    assert worker is not None
    orig_fill = worker._fill_block_tensor

    def _counting_fill(cache, block_ids, fill_mean, fill_std, fill_dtype):
        block_fill_calls.append(id(cache))
        return orig_fill(cache, block_ids, fill_mean, fill_std, fill_dtype)

    worker._fill_block_tensor = _counting_fill  # type: ignore[method-assign]
    _bind_and_fill(
        connector,
        {
            "r0": (([1, 2],), 32),
            "r1": (([2, 3],), 32),
        },
    )

    assert block_fill_calls == [id(shared)]
    assert torch.allclose(shared[1], torch.tensor(0.015))
    assert torch.allclose(shared[2], torch.tensor(0.015))
    assert torch.allclose(shared[3], torch.tensor(0.015))
    assert torch.count_nonzero(shared[0]) == 0


def test_decode_bench_connector_fills_shared_state_tensors_once():
    """Shared hybrid state tensors are filled once per unique tensor object."""
    num_gpu_blocks = 8
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    connector = _make_decode_bench_worker(
        ["linear_a", "linear_b"], spec, num_gpu_blocks
    )
    state_conv = torch.zeros(4, 5)
    state_ssm = torch.zeros(2, 3)
    shared_states = [state_conv, state_ssm]
    connector.register_kv_caches({"linear_a": shared_states, "linear_b": shared_states})

    state_fill_ids: list[int] = []
    worker = connector.connector_worker
    assert worker is not None
    # Upstream renamed _fill_state_tensor -> _fill_tensor (fp8-aware).
    orig_fill = worker._fill_tensor

    def _counting_fill(cache, fill_mean, fill_std, fill_dtype):
        state_fill_ids.append(id(cache))
        return orig_fill(cache, fill_mean, fill_std, fill_dtype)

    worker._fill_tensor = _counting_fill  # type: ignore[method-assign]
    _bind_and_fill(
        connector,
        {
            "r0": (([0, 1],), 32),
            "r1": (([1, 2],), 32),
        },
    )

    assert state_fill_ids == [id(state_conv), id(state_ssm)]
    assert torch.allclose(state_conv, torch.tensor(0.015))
    assert torch.allclose(state_ssm, torch.tensor(0.015))


def test_decode_bench_connector_hybrid_model_near_full_pool():
    """Same-step fills on a hybrid Mamba model must fit the reserved blocks."""
    from vllm import LLM
    from vllm.config import KVTransferConfig

    llm = LLM(
        model="Qwen/Qwen3.5-0.8B",
        max_model_len=2400,
        max_num_batched_tokens=4096,
        num_gpu_blocks_override=20,
        gpu_memory_utilization=0.2,
        enable_prefix_caching=True,
        enforce_eager=True,
        kv_transfer_config=KVTransferConfig(
            kv_connector="DecodeBenchConnector", kv_role="kv_both"
        ),
    )
    # The first two prompts nearly fill the pool. The last one fills
    # 2304 = 4 * 576 tokens (a Mamba block boundary) and computes one more.
    prompt_lens = [1000, 1500, 2305]
    prompts = [
        {"prompt_token_ids": [1000 + (i * 7 + j) % 5000 for j in range(n)]}
        for i, n in enumerate(prompt_lens)
    ]
    outputs = llm.generate(
        prompts, SamplingParams(max_tokens=4, temperature=0, ignore_eos=True)
    )
    assert [len(o.outputs[0].token_ids) for o in outputs] == [4, 4, 4]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
