# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UMBP prefix hints and admission need neither GPUs nor a MORI service."""

import threading
from typing import cast

import pytest

from tests.v1.kv_connector.umbp_test_utils import (
    _hybrid_kv_cache_config,
    _kv_cache_config,
    _SchedulerHandle,
)
from tests.v1.simple_kv_offload.test_scheduler import (
    _make_vllm_config,
    make_request,
    make_scheduler,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    RankTopology,
    UMBPConnectorMetadata,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.v1.core.kv_cache_utils import BlockHash

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("hit", [False, True])
def test_known_prefix_waits_for_normal_reduction_without_querying(hybrid, hit):
    gate = threading.Event()

    class Handle(_SchedulerHandle):
        def lookup(self, keys):
            self.queries.append(list(keys))
            assert gate.wait(timeout=10)
            return [hit] * len(keys)

    handle = Handle([])
    config = _make_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"lookup_async": True},
    )
    scheduler = UMBPStoreConnectorScheduler(
        config,
        _hybrid_kv_cache_config() if hybrid else _kv_cache_config(),
        handle,
        BlockIdentityCodec(UMBPNamespace("known-prefix")),
    )
    request = make_request(num_blocks=2)
    try:
        assert scheduler.get_known_num_matched_tokens(request) is None
        assert handle.queries == []
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        assert scheduler.get_known_num_matched_tokens(request) is None
        gate.set()
        pending = scheduler._pending_lookups[request.request_id]
        pending.future.result(timeout=10)
        # The ordering hook must not run the stateful hybrid coordinator.
        assert scheduler.get_known_num_matched_tokens(request) is None
        assert scheduler._pending_lookups[request.request_id] is pending
        assert scheduler._load_specs == {}

        expected = 32 if hit else 0
        assert scheduler.get_num_new_matched_tokens(request, 0)[0] == expected
        load_specs = dict(scheduler._load_specs)
        assert scheduler.get_known_num_matched_tokens(request) == expected
        assert scheduler.get_known_num_matched_tokens(request) == expected
        assert len(handle.queries) == 1
        assert scheduler._load_specs == load_specs
        assert scheduler.reset_store()
        assert scheduler.get_known_num_matched_tokens(request) is None
    finally:
        gate.set()
        scheduler.close()


@pytest.mark.parametrize("local_tokens", [0, 16])
def test_simplecpu_known_miss_keeps_local_boundary_and_rechecks(local_tokens):
    scheduler = make_scheduler().scheduler
    request = make_request(num_blocks=2)
    assert scheduler.get_known_num_matched_tokens(request) is None
    assert scheduler.get_num_new_matched_tokens(request, local_tokens) == (0, False)
    assert scheduler.get_known_num_matched_tokens(request) == local_tokens
    assert scheduler.get_known_num_matched_tokens(request) == local_tokens
    # Reusing a string ID cannot transfer another request's knowledge.
    replacement = make_request(request_id=request.request_id)
    assert scheduler.get_known_num_matched_tokens(replacement) is None
    scheduler.request_finished(request, [])
    assert scheduler.get_known_num_matched_tokens(request) is None
    assert scheduler.get_num_new_matched_tokens(request, local_tokens) == (0, False)
    assert scheduler.reset()
    assert scheduler.get_known_num_matched_tokens(request) is None


@pytest.mark.parametrize("malformed", [False, True])
def test_failed_umbp_lookup_is_unknown_not_a_known_miss(malformed):
    class Handle(_SchedulerHandle):
        def lookup(self, keys):
            if malformed:
                return []
            raise TimeoutError("unavailable store")

    config = _make_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector", kv_role="kv_both"
    )
    scheduler = UMBPStoreConnectorScheduler(
        config,
        _kv_cache_config(),
        Handle([]),
        BlockIdentityCodec(UMBPNamespace("failed-prefix")),
    )
    request = make_request(num_blocks=2)
    try:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert scheduler.get_known_num_matched_tokens(request) is None
    finally:
        scheduler.close()


@pytest.mark.parametrize("change", ["tokens", "hashes", "skip_reads"])
def test_known_prefix_rejects_changed_request_context(change):
    scheduler = make_scheduler().scheduler
    request = make_request(num_blocks=2)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert scheduler.get_known_num_matched_tokens(request) == 0
    if change == "tokens":
        request.append_output_token_ids(100)
    elif change == "hashes":
        request.block_hashes[-1] = cast(BlockHash, b"changed")
    else:
        request.prefix_cache_hit_limit = 0
    assert scheduler.get_known_num_matched_tokens(request) is None


@pytest.mark.parametrize("hybrid", [False, True])
def test_admission_estimates_fresh_request_from_observed_prefix(hybrid):
    """A new request can be ordered without starting its own UMBP lookup."""
    from vllm.v1.request import Request

    config = _make_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector", kv_role="kv_both"
    )
    handle = _SchedulerHandle({})
    scheduler = UMBPStoreConnectorScheduler(
        config,
        _hybrid_kv_cache_config() if hybrid else _kv_cache_config(),
        handle,
        BlockIdentityCodec(UMBPNamespace("admission-observation")),
    )
    original = make_request(num_blocks=2)
    fresh = Request(
        "fresh",
        list(original.prompt_token_ids),
        original.sampling_params,
        None,
        block_hasher=lambda request: list(original.block_hashes),
    )
    try:
        assert scheduler.estimate_num_new_matched_tokens(fresh, 0) is None
        assert handle.queries == []
        # Simulate only the external store; the real connector performs lookup
        # and hybrid reduction, then exposes that observation to a new request.
        context = scheduler._build_lookup_context(
            original, 0, tuple(original.block_hashes)
        )
        handle.hits = dict.fromkeys(context.keys, True)
        assert scheduler.get_num_new_matched_tokens(original, 0)[0] == 32
        queries = list(handle.queries)
        load_specs = dict(scheduler._load_specs)
        assert scheduler.estimate_num_new_matched_tokens(fresh, 0) == 32
        assert scheduler.get_known_num_matched_tokens(fresh) is None
        assert handle.queries == queries
        assert scheduler._load_specs == load_specs
        assert scheduler._pending_loads == {}
        # Eviction not yet reported may leave a stale advisory hit. Real
        # admission must query again and decline that load.
        handle.hits.clear()
        assert scheduler.get_num_new_matched_tokens(fresh, 0) == (0, False)
        assert scheduler.estimate_num_new_matched_tokens(fresh, 0) == 0
        assert fresh.request_id not in scheduler._load_specs
        assert scheduler.reset_store()
        assert scheduler.estimate_num_new_matched_tokens(fresh, 0) is None
    finally:
        scheduler.close()


@pytest.mark.parametrize("hybrid", [False, True])
def test_failed_load_does_not_keep_advisory_hit_for_local_recompute(hybrid):
    """Recovery must invalidate ordering hints for this request, not its peers."""
    from vllm.v1.request import Request

    config = _make_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector", kv_role="kv_both"
    )
    handle = _SchedulerHandle({})
    scheduler = UMBPStoreConnectorScheduler(
        config,
        _hybrid_kv_cache_config() if hybrid else _kv_cache_config(),
        handle,
        BlockIdentityCodec(UMBPNamespace("recovery-ordering")),
    )
    request = make_request(num_blocks=2)
    peer = Request(
        "unaffected-peer",
        list(request.prompt_token_ids),
        request.sampling_params,
        None,
        block_hasher=lambda _: list(request.block_hashes),
    )
    try:
        context = scheduler._build_lookup_context(
            request, 0, tuple(request.block_hashes)
        )
        handle.hits = dict.fromkeys(context.keys, True)
        assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 32
        assert scheduler.get_known_num_matched_tokens(request) == 32
        queries = list(handle.queries)
        scheduler.on_load_failure({request.request_id})
        assert scheduler.get_known_num_matched_tokens(request) is None
        assert scheduler.estimate_num_new_matched_tokens(request, 0) == 0
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert scheduler.estimate_num_new_matched_tokens(peer, 0) == 32
        assert handle.queries == queries
    finally:
        scheduler.close()


@pytest.mark.parametrize("failed", [False, True])
def test_admission_waits_for_all_store_workers_and_tracks_eviction(failed):
    from tests.v1.simple_kv_offload.test_scheduler import make_scheduler_output
    from vllm.config import ParallelConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
        StoreEventResult,
        UMBPConnectorWorkerMetadata,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.outputs import KVConnectorOutput

    config = _make_vllm_config()
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=2, distributed_executor_backend="mp"
    )
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector", kv_role="kv_both"
    )
    handle = _SchedulerHandle({})
    scheduler = UMBPStoreConnectorScheduler(
        config,
        _kv_cache_config(),
        handle,
        BlockIdentityCodec(UMBPNamespace("completed-store-admission")),
    )
    request = make_request(num_blocks=2)
    blocks = KVCacheBlocks(([KVCacheBlock(1), KVCacheBlock(2)],))
    try:
        scheduler.update_state_after_alloc(request, blocks, 0)
        meta = scheduler.build_connector_meta(
            make_scheduler_output(
                {request.request_id: 32}, new_reqs={request.request_id: ([1, 2],)}
            )
        )
        assert isinstance(meta, UMBPConnectorMetadata)
        assert len(list(meta.store_plan_groups())) > 0
        identity = (0, request.block_hashes[0])
        first = StoreEventResult(1, {identity} if failed else set())
        scheduler.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=UMBPConnectorWorkerMetadata(
                    {meta.store_event: first}
                )
            )
        )
        assert scheduler.estimate_num_new_matched_tokens(request, 0) is None
        scheduler.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=UMBPConnectorWorkerMetadata(
                    {meta.store_event: StoreEventResult(1)}
                )
            )
        )
        assert scheduler.estimate_num_new_matched_tokens(request, 0) == (
            0 if failed else 32
        )
        assert handle.queries == []
        scheduler.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=UMBPConnectorWorkerMetadata(
                    evicted_objects={identity}
                )
            )
        )
        assert scheduler.estimate_num_new_matched_tokens(request, 0) == 0
        scheduler.bind_namespace(handle, BlockIdentityCodec(UMBPNamespace("new")))
        assert scheduler.estimate_num_new_matched_tokens(request, 0) is None
    finally:
        scheduler.close()


def test_observation_bound_is_not_refreshed_by_estimation():
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.preview import ResidencyHints

    hints = ResidencyHints(capacity=2)
    a, b, c = (0, b"a"), (0, b"b"), (0, b"c")
    hints.record(a, True)
    hints.record(b, False)
    assert hints.get(a) is True
    hints.record(c, True)
    assert hints.get(a) is None
    assert hints.get(b) is False
    assert hints.get(c) is True


@pytest.mark.parametrize("enabled", [False, True])
def test_real_scheduler_admits_observed_umbp_prefix(enabled, tmp_path, monkeypatch):
    from transformers import OPTConfig

    from tests.v1.core.utils import create_scheduler
    from vllm.platforms.cpu import CpuPlatform
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request, RequestStatus

    monkeypatch.setattr("vllm.platforms.current_platform", CpuPlatform())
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
    scheduler = create_scheduler(
        model=str(tmp_path),
        max_model_len=2048,
        max_num_batched_tokens=64,
        num_blocks=256,
        enable_prefix_caching=True,
        scheduling_policy="shortest_prefill_first",
        cache_aware_prefill_admission=enabled,
        use_kv_connector=KVTransferConfig(
            kv_connector="UMBPStoreConnector", kv_role="kv_both"
        ),
    )
    connector = scheduler.connector
    assert isinstance(connector, UMBPStoreConnector)
    store = connector.connector_scheduler
    assert store is not None
    handle = _SchedulerHandle({})
    store.bind_namespace(handle, BlockIdentityCodec(UMBPNamespace("admission-e2e")))

    def request(name, token, length, arrival):
        return Request(
            name,
            [token] * length,
            SamplingParams(max_tokens=1),
            None,
            arrival_time=arrival,
            block_hasher=get_request_block_hasher(16, sha256),
        )

    seed = request("seed", 1, 512, 0)
    cold = request("cold", 2, 128, 1)
    hot = request("hot", 1, 512, 2)
    try:
        context = store._build_lookup_context(seed, 0, tuple(seed.block_hashes))
        handle.hits = dict.fromkeys(context.keys[:30], True)
        assert connector.get_num_new_matched_tokens(seed, 0)[0] == 480
        assert connector.get_num_new_matched_tokens(cold, 0)[0] == 0
        queries = list(handle.queries)
        assert connector.estimate_num_new_matched_tokens(hot, 0) == 480
        assert connector.get_known_num_matched_tokens(hot) is None
        assert handle.queries == queries
        scheduler.add_request(cold)
        scheduler.add_request(hot)
        scheduler.schedule()
        assert hot.status == (
            RequestStatus.WAITING_FOR_REMOTE_KVS if enabled else RequestStatus.WAITING
        )
        assert hot.num_computed_tokens == (480 if enabled else 0)
    finally:
        store.close()


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("tp_size", [1, 8])
def test_gpu_hit_recency_selects_only_used_checkpoint(hybrid, tp_size):
    from vllm.v1.core.block_pool import BlockPool

    config = _make_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector", kv_role="kv_both"
    )
    codec = BlockIdentityCodec(UMBPNamespace("recency"))
    topology = RankTopology(tp_size=tp_size)
    store = UMBPStoreConnectorScheduler(
        config,
        _hybrid_kv_cache_config() if hybrid else _kv_cache_config(),
        _SchedulerHandle({}),
        codec,
        topology,
    )
    pool = BlockPool(32, True, 16, False)
    store.bind_gpu_block_pool(pool)
    request = make_request(num_blocks=4)
    for group in range(2 if hybrid else 1):
        blocks = pool.get_new_blocks(4)
        pool.cache_full_blocks(request, blocks, 0, 4, 16, group)
    try:
        expected = set(codec.keys_for_topology(request.block_hashes[0], topology, (0,)))
        expected.update(
            codec.keys_for_topology(request.block_hashes[1], topology, (0,))
        )
        if hybrid:
            expected.update(
                codec.keys_for_topology(request.block_hashes[1], topology, (1,))
            )
        # Earlier Mamba states and later GPU-resident prefixes were not used.
        assert set(store._gpu_hit_keys(request, 32)) == expected
        assert store._gpu_hit_keys(request, 0) == []
    finally:
        store.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_gpu_hit_recency_is_admission_only_and_has_bounded_backlog(enabled):
    from dataclasses import replace

    from tests.v1.simple_kv_offload.test_scheduler import make_scheduler_output
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks

    started = threading.Event()
    release = threading.Event()
    touched = []

    class Handle(_SchedulerHandle):
        def touch(self, keys):
            touched.append(tuple(keys))
            started.set()
            assert release.wait(timeout=10)

    config = _make_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"enable_lookup": enabled},
    )
    handle = Handle({})
    codec = BlockIdentityCodec(UMBPNamespace("admitted-recency"))
    store = UMBPStoreConnectorScheduler(config, _kv_cache_config(), handle, codec)
    pool = BlockPool(32, True, 16, False)
    store.bind_gpu_block_pool(pool)
    request = make_request(num_blocks=2)
    blocks = pool.get_new_blocks(3)
    pool.cache_full_blocks(request, blocks, 0, 2, 16, 0)
    try:
        store.estimate_num_new_matched_tokens(request, 0)
        store.get_num_new_matched_tokens(request, 32)
        assert touched == []
        store.update_state_after_alloc(request, KVCacheBlocks((blocks,)), 0)
        assert touched == []
        output = make_scheduler_output(
            {request.request_id: 1},
            new_reqs={request.request_id: ([b.block_id for b in blocks],)},
        )
        output = replace(
            output,
            scheduled_new_reqs=[
                replace(output.scheduled_new_reqs[0], num_computed_tokens=32)
            ],
        )
        store.build_connector_meta(output)
        if enabled:
            assert started.wait(timeout=10)
            # A slow pool cannot accumulate more hint tasks on later steps.
            store.build_connector_meta(output)
        release.set()
        store.close()
        expected = [tuple(codec.key(h, 0) for h in request.block_hashes[:2])]
        assert touched == (expected if enabled else [])
    finally:
        release.set()
        store.close()


def test_embedded_recency_bridge_uses_native_touch_without_lookup(tmp_path):
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded import (
        _lookup_socket_path,
        _MoriLookupServer,
        _MoriSchedulerHandle,
    )

    class Client:
        def __init__(self):
            self.touched = []

        def batch_touch(self, keys):
            self.touched.extend(keys)
            return len(keys)

        def batch_exists(self, keys):
            raise AssertionError("recency must not turn into lookup")

    client = Client()
    topology = RankTopology()
    server = _MoriLookupServer(
        _lookup_socket_path("touch", topology.local_namespace, str(tmp_path)), client
    )
    handle = _MoriSchedulerHandle("touch", topology, str(tmp_path))
    key = BlockIdentityCodec(UMBPNamespace("touch")).key(b"prefix", 0)
    server.start()
    try:
        handle.touch([key])
        assert client.touched == [key]
    finally:
        handle.close()
        server.close()


def test_gpu_hit_recency_uses_partial_hybrid_sliding_window():
    import torch

    from tests.v1.kv_connector.umbp_test_utils import new_kv_cache_group
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.kv_cache_interface import SlidingWindowSpec
    from vllm.v1.request import Request

    config = _make_vllm_config()
    config.cache_config.prefix_match_unit = 4
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector", kv_role="kv_both"
    )
    kv = _hybrid_kv_cache_config()
    kv.kv_cache_groups.append(
        new_kv_cache_group(
            ["draft"],
            SlidingWindowSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=8,
                dtype=torch.float16,
                sliding_window=20,
            ),
            is_eagle_group=True,
        )
    )
    codec = BlockIdentityCodec(UMBPNamespace("partial-recency"))
    store = UMBPStoreConnectorScheduler(config, kv, _SchedulerHandle({}), codec)
    pool = BlockPool(32, True, 4, False)
    store.bind_gpu_block_pool(pool)
    request = Request(
        "partial",
        list(range(65)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(4, sha256),
    )
    for group in range(3):
        blocks = pool.get_new_blocks(4)
        if group != 1:
            pool.cache_full_blocks(request, blocks, 0, 4, 16, group)
        for block, boundary in zip(blocks, (12, 28, 44, 60), strict=True):
            pool.cache_partial_block(request, block, boundary, group, 16)
    try:
        # Full attention retains its prefix; SSM only its resume state; SWA
        # only its window. Earlier retained SSM/SWA checkpoints stay cold.
        expected = {
            codec.key(request.block_hashes[end // 4 - 1], group)
            for group, ends in ((0, (16, 32, 48, 60)), (1, (60,)), (2, (48, 60)))
            for end in ends
        }
        assert set(store._gpu_hit_keys(request, 60)) == expected
    finally:
        store.close()


def test_gpu_hit_recency_excludes_external_load_tokens():
    from dataclasses import replace

    from tests.v1.simple_kv_offload.test_scheduler import make_scheduler_output
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks

    touched = []

    class Handle(_SchedulerHandle):
        def lookup(self, keys):
            return [True] * len(keys)

        def touch(self, keys):
            touched.extend(keys)

    config = _make_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector", kv_role="kv_both"
    )
    codec = BlockIdentityCodec(UMBPNamespace("mixed-load-recency"))
    store = UMBPStoreConnectorScheduler(config, _kv_cache_config(), Handle({}), codec)
    pool = BlockPool(32, True, 16, False)
    store.bind_gpu_block_pool(pool)
    request = make_request(num_blocks=4)
    blocks = pool.get_new_blocks(5)
    pool.cache_full_blocks(request, blocks, 0, 1, 16, 0)
    try:
        external, _ = store.get_num_new_matched_tokens(request, 16)
        assert external == 48
        store.update_state_after_alloc(request, KVCacheBlocks((blocks,)), external)
        # Restored blocks are now resident too, but the load already updates
        # their recency. They are not GPU-hit hints for this admission.
        pool.cache_full_blocks(request, blocks, 1, 4, 16, 0)
        output = make_scheduler_output(
            {request.request_id: 1},
            new_reqs={request.request_id: ([b.block_id for b in blocks],)},
        )
        output = replace(
            output,
            scheduled_new_reqs=[
                replace(output.scheduled_new_reqs[0], num_computed_tokens=64)
            ],
        )
        store.build_connector_meta(output)
        store.close()
        assert touched == [codec.key(request.block_hashes[0], 0)]
    finally:
        store.close()


def test_gpu_hit_recency_excludes_eagle_proof_block(tmp_path):
    from transformers import LlamaConfig

    from vllm.config import ModelConfig, SpeculativeConfig
    from vllm.v1.core.block_pool import BlockPool

    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    ).save_pretrained(tmp_path)
    config = _make_vllm_config()
    config.model_config = ModelConfig(model=str(tmp_path), dtype="float16")
    config.speculative_config = SpeculativeConfig(
        model=str(tmp_path),
        method="eagle",
        num_speculative_tokens=3,
        target_model_config=config.model_config,
        target_parallel_config=config.parallel_config,
    )
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="UMBPStoreConnector", kv_role="kv_both"
    )
    codec = BlockIdentityCodec(UMBPNamespace("eagle-recency"))
    store = UMBPStoreConnectorScheduler(
        config, _kv_cache_config(), _SchedulerHandle({}), codec
    )
    pool = BlockPool(32, True, 16, False)
    store.bind_gpu_block_pool(pool)
    request = make_request(num_blocks=4)
    blocks = pool.get_new_blocks(4)
    pool.cache_full_blocks(request, blocks, 0, 4, 16, 0)
    try:
        assert store.use_eagle
        assert set(store._gpu_hit_keys(request, 32)) == {
            codec.key(h, 0) for h in request.block_hashes[:2]
        }
    finally:
        store.close()
