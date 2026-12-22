# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MooncakeConnector hybrid FA + GDN support.

GDN is represented as a MambaSpec in vLLM, so these tests exercise the
Mooncake MambaSpec path with mamba_type=GDN_ATTN. Mamba2 is intentionally not
validated by this test module.
"""

import asyncio
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import numpy as np
import pytest
import torch

from tests.v1.core.utils import uniform_spec
from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from vllm import SamplingParams
from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    resolve_connector_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    KVConnectorRole,
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeConnectorScheduler,
    MooncakeConnectorWorker,
    MooncakeXferMetadata,
    SendBlockMeta,
    TransferRegion,
    _grouped_block_pairs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.scheduler import (
    NixlConnectorScheduler,
)
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheViews,
    MambaSpec,
)
from vllm.v1.request import Request

from .test_mooncake_connector import (
    _allocate_kv_caches,
    _attach_test_worker_config,
    _stub_worker_shutdown,
    mooncake_register_worker,
    patch_worker_dependencies,
)
from .utils import (
    create_request,
    create_scheduler,
    create_vllm_config,
    gdn_spec,
    maybe_update_block_size,
    set_mtp_config,
)


def noop_shutdown():
    pass


def make_hybrid_gdn_kv_cache_config(
    block_size: int, num_blocks: int = 16, enable_prefix_caching: bool = False
) -> KVCacheConfig:
    gdn_spec = MambaSpec(
        block_size=block_size,
        shapes=((6, 3), (1, 2, 2)),
        dtypes=(torch.float16, torch.float16),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    assert gdn_spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
    return KVCacheConfig(
        num_blocks=num_blocks,
        hash_block_size=block_size,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["model.layers.0.self_attn"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            make_kv_cache_group(
                ["model.layers.1.linear_attn"],
                gdn_spec,
                manager_config=MambaManager.config(
                    enable_prefix_caching=enable_prefix_caching
                ),
            ),
        ],
    )


def allocate_hybrid_gdn_kv_caches(
    kernel_block_sizes: list[int] | None = None,
) -> tuple[KVCacheConfig, KVCacheViews]:
    """The groups of `make_hybrid_gdn_kv_cache_config`, the GDN page padded to
    the attention page, placed as the engine core does and allocated."""
    config = make_hybrid_gdn_kv_cache_config(maybe_update_block_size(16))
    fa_group, gdn_group = config.kv_cache_groups
    gdn_spec = replace(
        uniform_spec(gdn_group),
        page_size_padded=uniform_spec(fa_group).page_size_bytes,
    )
    gdn_group = make_kv_cache_group(
        list(gdn_group.layer_names), gdn_spec, manager_config=MambaManager.config()
    )
    return _allocate_kv_caches(
        [fa_group, gdn_group], config.num_blocks, kernel_block_sizes=kernel_block_sizes
    )


def make_hybrid_gdn_scheduler(
    kv_role: str,
    mamba_checkpoint_backoff: bool = False,
) -> MooncakeConnectorScheduler:
    extra_config = (
        {"mamba_checkpoint_backoff": True} if mamba_checkpoint_backoff else None
    )
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role=kv_role,
        kv_connector_extra_config=extra_config,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    assert vllm_config.kv_transfer_config is not None
    return MooncakeConnectorScheduler(
        connector_config=resolve_connector_config(vllm_config.kv_transfer_config),
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=make_hybrid_gdn_kv_cache_config(
            vllm_config.cache_config.block_size
        ),
    )


@pytest.mark.cpu_test
def test_hybrid_gdn_remote_prefill_uses_mamba_n_minus_one():
    scheduler = make_hybrid_gdn_scheduler(kv_role="kv_consumer")
    request = create_request(num_tokens=10, do_remote_prefill=True)

    num_new_tokens, is_async = scheduler.get_num_new_matched_tokens(
        request, num_computed_tokens=0
    )

    assert num_new_tokens == request.num_prompt_tokens - 1
    assert is_async is True


@pytest.mark.cpu_test
@pytest.mark.parametrize("mamba_checkpoint_backoff", [False, True])
@pytest.mark.parametrize(
    "kv_role,expected_backoff_blocks,expected_default_blocks",
    [
        # The local attention prefix (4 blocks = 64) is kept; with checkpoint
        # backoff only the suffix up to C=80 (1 block) moves, whereas by
        # default P stops at N-1=95 (2 suffix blocks).
        ("kv_consumer", 1, 2),
        # Roles that prefill locally keep the reconciled lookup: no local hit,
        # pulling up to C=80 (5 blocks) or N-1=95 (6 blocks).
        ("kv_both", 5, 6),
    ],
)
def test_hybrid_gdn_remote_prefill_keeps_local_attention_prefix(
    kv_role: str,
    expected_backoff_blocks: int,
    expected_default_blocks: int,
    mamba_checkpoint_backoff: bool,
):
    extra_config = (
        {"mamba_checkpoint_backoff": True} if mamba_checkpoint_backoff else None
    )
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role=kv_role,
        kv_connector_extra_config=extra_config,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.cache_config.enable_prefix_caching = True
    block_size = vllm_config.cache_config.block_size
    kv_cache_config = make_hybrid_gdn_kv_cache_config(
        block_size, num_blocks=64, enable_prefix_caching=True
    )
    scheduler = create_scheduler(
        vllm_config,
        num_blocks=kv_cache_config.num_blocks,
        kv_cache_config=kv_cache_config,
    )
    manager = scheduler.kv_cache_manager

    # Cache a 4-block prefix, then evict its GDN states: the attention blocks
    # stay hit while no block boundary has a local recurrent state.
    prefix_len = 4 * block_size
    fill = create_request(num_tokens=prefix_len, common_prefix_len=prefix_len)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(fill)
    assert num_computed == 0
    gdn_ids = []
    for i in range(4):
        manager.allocate_slots(
            fill, block_size, new_computed_blocks=computed_blocks if i == 0 else None
        )
        fill.num_computed_tokens += block_size
        gdn_ids.append(manager.get_block_ids(fill.request_id)[1][i])
    manager.free(fill)
    manager.block_pool.evict_blocks(set(gdn_ids))

    replay = create_request(
        num_tokens=6 * block_size, common_prefix_len=prefix_len, max_tokens=1
    )
    replay.kv_transfer_params = dict(
        do_remote_prefill=True,
        remote_engine_id="prefill-engine",
        remote_bootstrap_addr="prefill-host:8998",
        transfer_id="xfer-0",
    )
    scheduler.add_request(replay)
    output = scheduler.schedule()

    assert isinstance(output.kv_connector_metadata, MooncakeConnectorMetadata)
    [pull] = output.kv_connector_metadata.reqs_to_recv["prefill-engine"].values()
    attn_pull, gdn_pull = pull.local_block_ids
    expected_attn_pull_blocks = (
        expected_backoff_blocks if mamba_checkpoint_backoff else expected_default_blocks
    )
    assert len(attn_pull) == expected_attn_pull_blocks
    assert len(gdn_pull) == 1


@pytest.mark.cpu_test
def test_hybrid_gdn_remote_decode_truncates_prefill_before_cache_lookup():
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    connector = MooncakeConnector(
        vllm_config,
        KVConnectorRole.SCHEDULER,
        make_hybrid_gdn_kv_cache_config(vllm_config.cache_config.block_size),
    )
    scheduler = connector.connector_scheduler
    assert scheduler is not None
    request = create_request(num_tokens=10, do_remote_decode=True)
    original_tokens = list(request.prompt_token_ids)

    connector.on_new_request(request)
    assert request.prompt_token_ids == original_tokens[:-1]
    assert request._all_token_ids == original_tokens[:-1]
    assert request.num_prompt_tokens == len(original_tokens) - 1
    assert request.max_tokens == 1
    assert request.kv_transfer_params is not None
    assert request.kv_transfer_params["_p_side_truncated"] is True

    # Re-adding or rescheduling the request must not truncate another token.
    scheduler.on_new_request(request)
    assert request.prompt_token_ids == original_tokens[:-1]

    # Prefix-cache matching must not mutate the request after its local lookup.
    with patch.object(
        scheduler,
        "_truncate_mamba_request_for_prefill",
        side_effect=AssertionError("late Mamba truncation"),
    ):
        num_new_tokens, is_async = scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens=0
        )

    assert num_new_tokens == 0
    assert is_async is False


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "hash_block_size, num_lookahead, nixl_kept",
    [(16, 0, 2), (16, 1, 2), (16, 5, 2), (4, 9, 1), (4, 17, 0)],
)
@pytest.mark.parametrize("use_embeds", [False, True])
@pytest.mark.parametrize(
    "scheduler_cls, connector_name",
    [
        (MooncakeConnectorScheduler, "MooncakeConnector"),
        (NixlConnectorScheduler, "NixlConnector"),
        (NixlPushConnectorScheduler, "NixlPushConnector"),
    ],
)
def test_lookahead_hashes_follow_truncated_prefill(
    scheduler_cls, connector_name, hash_block_size, num_lookahead, nixl_kept, use_embeds
):
    """P-side hashes must describe the shortened prompt and actual sampled token."""
    block_size = 16
    config = create_vllm_config(
        kv_connector=connector_name,
        kv_role="kv_producer",
    )
    if num_lookahead:
        set_mtp_config(config, num_lookahead)
    config.cache_config.prefix_match_unit = hash_block_size
    kv_config = make_hybrid_gdn_kv_cache_config(block_size)
    kv_config.hash_block_size = hash_block_size
    group = kv_config.kv_cache_groups[1]
    group.manager_config = group.manager_config.replace_params(
        enable_prefix_caching=True
    )
    if scheduler_cls is MooncakeConnectorScheduler:
        assert config.kv_transfer_config is not None
        scheduler = scheduler_cls(
            config,
            "test-engine",
            kv_config,
            connector_config=resolve_connector_config(config.kv_transfer_config),
        )
    else:
        scheduler = scheduler_cls(config, "test-engine", kv_config)
    # No Mamba checkpoint cut: only the lookahead backoff truncates.
    scheduler.bind_kv_cache_manager(
        SimpleNamespace(get_state_checkpoint_tokens=lambda num_tokens: 0)
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(hash_block_size, sha256, num_lookahead)
    tokens = list(range(3 * hash_block_size + num_lookahead))
    request = Request(
        request_id="prefill",
        prompt_token_ids=None if use_embeds else tokens,
        prompt_embeds=(
            torch.arange(len(tokens) * 4).reshape(-1, 4).float() if use_embeds else None
        ),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
    )
    request.kv_transfer_params = {"do_remote_decode": True}
    original_hashes = request.block_hashes.copy()
    assert len(original_hashes) == 3

    scheduler.on_new_request(request)

    assert request.block_hashes == original_hashes[:nixl_kept]
    assert all(a is b for a, b in zip(request.block_hashes, original_hashes))
    shortened_tokens = list(request.all_token_ids)
    request.append_output_token_ids(999)
    reference = Request(
        request_id="reference",
        prompt_token_ids=None if use_embeds else shortened_tokens,
        prompt_embeds=request.prompt_embeds,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
    )
    reference.append_output_token_ids(999)
    assert request.block_hashes == reference.block_hashes
    assert request.block_hashes != original_hashes
    scheduler.on_new_request(request)
    assert request.num_prompt_tokens == len(shortened_tokens)
    assert request.block_hashes == reference.block_hashes
    if isinstance(scheduler, (NixlConnectorScheduler, NixlPushConnectorScheduler)):
        scheduler.shutdown()


def test_register_kv_caches_emits_fa_and_gdn_regions(monkeypatch):
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        block_size=maybe_update_block_size(16),
    )
    kv_cache_config, kv_caches = allocate_hybrid_gdn_kv_caches()

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            kv_cache_config,
        )
        worker = connector.connector_worker
        assert worker is not None

        fa_spec = uniform_spec(kv_cache_config.kv_cache_groups[0])
        gdn_spec = uniform_spec(kv_cache_config.kv_cache_groups[1])
        fa_cache, gdn_cache = kv_caches.values()

        worker.register_kv_caches(kv_caches)

        assert worker.transfer_topo.is_mamba is True
        assert [r.layer_name for r in worker.registered_regions] == [
            "model.layers.0.self_attn",
            "model.layers.1.linear_attn",
        ]
        assert [r.kv_block_len for r in worker.registered_regions] == [
            fa_spec.page_size_bytes,
            gdn_spec.page_size_bytes,
        ]
        assert [r.group_index for r in worker.registered_regions] == [0, 1]
        assert [r.base_addr for r in worker.registered_regions] == [
            fa_cache.data_ptr(),
            gdn_cache.data_ptr(),
        ]

        worker.shutdown()
        _stub_worker_shutdown(worker, noop_shutdown)
        connector.connector_worker = None


def test_register_kv_caches_scales_attention_len_to_kernel_block(monkeypatch):
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        block_size=maybe_update_block_size(16),
    )
    block_size = vllm_config.cache_config.block_size
    factor = 4
    kv_cache_config, kv_caches = allocate_hybrid_gdn_kv_caches(
        [block_size // factor, block_size]
    )

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            kv_cache_config,
        )
        worker = connector.connector_worker
        assert worker is not None
        fa_spec = uniform_spec(kv_cache_config.kv_cache_groups[0])
        physical_page_bytes = fa_spec.page_size_bytes // factor

        worker.register_kv_caches(kv_caches)
        assert worker._physical_blocks_per_logical_kv_block == [factor, 1]

        # The attention layer's region is in kernel blocks; the GDN state's not.
        assert worker.registered_regions[0].block_len == physical_page_bytes
        assert worker.registered_regions[0].kv_block_len == physical_page_bytes

        worker.shutdown()
        _stub_worker_shutdown(worker, noop_shutdown)
        connector.connector_worker = None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block_offsets",
    [(0,), (1, 0), (2, 1, 0, 3, 4)],
    ids=["single", "descending", "descending-prefix-ascending-tail"],
)
async def test_build_transfer_params_uses_non_overlapping_physical_pages(block_offsets):
    ratio = 4
    block_size = maybe_update_block_size(16)
    kv_cache_config, kv_caches = allocate_hybrid_gdn_kv_caches(
        [block_size // ratio, block_size]
    )
    worker = object.__new__(MooncakeConnectorWorker)
    _attach_test_worker_config(worker, register=False)
    _stub_worker_shutdown(worker, noop_shutdown)
    # __new__ skips __init__, where these caches are created.
    worker._prepared_transfer_regions = {}
    worker._layout_by_peer = OrderedDict()
    worker._acked_layout_peers = set()
    worker.use_mla = False
    worker.transfer_backend = SimpleNamespace(
        register_regions=lambda *_: None,
        unregister_regions=lambda *_: None,
    )
    worker.is_kv_consumer = True
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.transfer_topo = SimpleNamespace(local_replicates_kv_cache=False)
    worker.kv_cache_config = kv_cache_config
    worker._layer_specs = {
        layer_name: spec
        for group in kv_cache_config.kv_cache_groups
        for layer_name, spec in group.kv_cache_specs.items()
    }

    fa_spec = uniform_spec(kv_cache_config.kv_cache_groups[0])
    physical_page_bytes = fa_spec.page_size_bytes // ratio
    worker.register_kv_caches(kv_caches)
    memory = kv_caches.memory
    fa_addr = memory.address(memory.layer_spans["model.layers.0.self_attn"][0])

    local_regions = [
        region
        for region in worker.registered_regions
        if region.layer_name == "model.layers.0.self_attn"
    ]
    remote_base_addr = 0x100000
    remote_regions = [
        TransferRegion(
            layer_name="model.layers.0.self_attn",
            layer_index=0,
            base_addr=remote_base_addr,
            block_len=physical_page_bytes,
            kv_block_len=physical_page_bytes,
            group_index=0,
        )
    ]

    local_logical_block = 2
    remote_logical_block = 5
    num_kernel_blocks = len(block_offsets) * ratio
    transfer_id = "xfer-physical-attention-pages"
    send_meta = SendBlockMeta(
        p_req_id="p-physical-attention-pages",
        transfer_id=transfer_id,
        local_block_ids=[
            [local_logical_block + offset for offset in block_offsets],
            [],
        ],
        ready=asyncio.Event(),
    )
    xfer_meta = MooncakeXferMetadata(
        remote_hostname="consumer-host",
        remote_port=54321,
        remote_tp_size=1,
        remote_tp_rank=0,
        req_blocks={
            "d-physical-attention-pages": (
                transfer_id,
                [[remote_logical_block + offset for offset in block_offsets], []],
            )
        },
        kv_caches_base_addr=[],
        block_lens=[],
        kv_block_lens=[],
    )

    (
        src_ptrs,
        dst_ptrs,
        lengths,
        err_reqs,
        err_msg,
    ) = await worker._build_transfer_params(
        [("d-physical-attention-pages", send_meta)],
        xfer_meta,
        local_regions,
        remote_regions,
    )

    assert err_reqs == []
    assert err_msg is None
    np.testing.assert_array_equal(
        src_ptrs,
        [fa_addr + local_logical_block * ratio * physical_page_bytes],
    )
    np.testing.assert_array_equal(
        dst_ptrs,
        [remote_base_addr + remote_logical_block * ratio * physical_page_bytes],
    )
    np.testing.assert_array_equal(lengths, [num_kernel_blocks * physical_page_bytes])

    def split_contiguous_blocks(src_ids, dst_ids):
        return np.arange(len(src_ids)), np.ones(len(src_ids), dtype=np.int64)

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
        "mooncake_connector._contiguous_runs",
        side_effect=split_contiguous_blocks,
    ):
        (
            src_ptrs,
            dst_ptrs,
            lengths,
            err_reqs,
            err_msg,
        ) = await worker._build_transfer_params(
            [("d-physical-attention-pages", send_meta)],
            xfer_meta,
            local_regions,
            remote_regions,
        )

    expected_src_ptrs = [
        fa_addr + (local_logical_block * ratio + offset) * physical_page_bytes
        for offset in range(num_kernel_blocks)
    ]
    expected_dst_ptrs = [
        remote_base_addr + (remote_logical_block * ratio + offset) * physical_page_bytes
        for offset in range(num_kernel_blocks)
    ]
    assert err_reqs == []
    assert err_msg is None
    np.testing.assert_array_equal(src_ptrs, expected_src_ptrs)
    np.testing.assert_array_equal(dst_ptrs, expected_dst_ptrs)
    np.testing.assert_array_equal(lengths, [physical_page_bytes] * num_kernel_blocks)
    assert all(
        next_ptr - ptr == physical_page_bytes
        for ptr, next_ptr in zip(src_ptrs, src_ptrs[1:])
    )
    assert all(
        next_ptr - ptr == physical_page_bytes
        for ptr, next_ptr in zip(dst_ptrs, dst_ptrs[1:])
    )


def test_register_kv_caches_deduplicates_shared_backing_memory(monkeypatch):
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        block_size=maybe_update_block_size(16),
    )
    # The two cache groups overlay one allocation.
    kv_cache_config, kv_caches = allocate_hybrid_gdn_kv_caches()
    (backing,) = kv_caches.memory.base_tensors

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            kv_cache_config,
        )
        worker = connector.connector_worker
        assert worker is not None

        with patch.object(
            worker.transfer_backend, "register_regions", return_value=None
        ) as register_regions:
            worker.register_kv_caches(kv_caches)

        assert [r.base_addr for r in worker.registered_regions] == [
            cache.data_ptr() for cache in kv_caches.values()
        ]
        register_regions.assert_called_once()
        regions = register_regions.call_args.args[0]
        assert [(region.base_addr, region.length) for region in regions] == [
            (backing.data_ptr(), backing.nbytes)
        ]

        worker.shutdown()
        _stub_worker_shutdown(worker, noop_shutdown)
        connector.connector_worker = None


def test_hybrid_gdn_transfer_params_preserve_group_identity(monkeypatch):
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        block_size=maybe_update_block_size(16),
    )
    kv_cache_config = make_hybrid_gdn_kv_cache_config(
        vllm_config.cache_config.block_size
    )

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            kv_cache_config,
        )
        worker = connector.connector_worker
        assert worker is not None

        block_len = 0x100
        transfer_id = "xfer-hybrid-gdn"

        async def build_transfer_params():
            send_meta = SendBlockMeta(
                p_req_id="p-hybrid-gdn",
                transfer_id=transfer_id,
                local_block_ids=[
                    [10, 11],
                    [NULL_BLOCK_ID, 4],
                ],
                ready=asyncio.Event(),
            )
            return await worker._build_transfer_params(
                [("d-hybrid-gdn", send_meta)],
                xfer_meta,
                local_regions,
                remote_regions,
            )

        xfer_meta = MooncakeXferMetadata(
            remote_hostname="consumer-host",
            remote_port=54321,
            remote_tp_size=1,
            remote_tp_rank=0,
            req_blocks={
                "d-hybrid-gdn": (
                    transfer_id,
                    [
                        [30, 31],
                        [NULL_BLOCK_ID, 7],
                    ],
                )
            },
            kv_caches_base_addr=[],
            block_lens=[],
            kv_block_lens=[],
        )

        local_regions = [
            TransferRegion(
                layer_name="model.layers.1.linear_attn",
                layer_index=1,
                base_addr=0x5000,
                block_len=block_len,
                kv_block_len=block_len,
                group_index=1,
            ),
            TransferRegion(
                layer_name="model.layers.0.self_attn",
                layer_index=0,
                base_addr=0x1000,
                block_len=block_len,
                kv_block_len=block_len,
                group_index=0,
            ),
        ]
        remote_regions = [
            TransferRegion(
                layer_name="model.layers.1.linear_attn",
                layer_index=1,
                base_addr=0x6000,
                block_len=block_len,
                kv_block_len=block_len,
                group_index=1,
            ),
            TransferRegion(
                layer_name="model.layers.0.self_attn",
                layer_index=0,
                base_addr=0x2000,
                block_len=block_len,
                kv_block_len=block_len,
                group_index=0,
            ),
        ]

        src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = asyncio.run(
            build_transfer_params()
        )

        assert err_reqs == []
        assert err_msg is None
        np.testing.assert_array_equal(
            src_ptrs,
            [
                0x5000 + 4 * block_len,
                0x1000 + 10 * block_len,
            ],
        )
        np.testing.assert_array_equal(
            dst_ptrs,
            [
                0x6000 + 7 * block_len,
                0x2000 + 30 * block_len,
            ],
        )
        np.testing.assert_array_equal(lengths, [block_len, 2 * block_len])

        worker.shutdown()
        _stub_worker_shutdown(worker, noop_shutdown)
        connector.connector_worker = None


def test_logical_to_kernel_block_ids_expands_fa_not_gdn():
    config = make_hybrid_gdn_kv_cache_config(block_size=544)
    src, dst, error = _grouped_block_pairs(
        [[2], [2]], [[3], [3]], config.transfer_groups, [17, 1]
    )
    assert error is None
    assert src == [list(range(34, 51)), [2]]
    assert dst == [list(range(51, 68)), [3]]


def test_hybrid_gdn_keeps_packed_fa_and_gdn_regions_whole(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        block_size=maybe_update_block_size(16),
    )
    kv_cache_config = make_hybrid_gdn_kv_cache_config(
        vllm_config.cache_config.block_size
    )

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            kv_cache_config,
        )
        worker = connector.connector_worker
        assert worker is not None

        regions = worker._remote_regions(
            MooncakeXferMetadata(
                remote_hostname="peer",
                remote_port=1,
                remote_tp_size=1,
                remote_tp_rank=0,
                req_blocks={},
                kv_caches_base_addr=[0x1000, 0x2000],
                block_lens=[0x100, 0x100],
                kv_block_lens=[0x40, 0x100],
                registered_layer_names=[
                    "model.layers.0.self_attn",
                    "model.layers.1.linear_attn",
                ],
                registered_layer_indices=[0, 1],
                registered_group_indices=[0, 1],
            )
        )

        assert [
            (region.group_index, region.base_addr, region.kv_block_len)
            for region in regions
        ] == [
            (0, 0x1000, 0x40),
            (1, 0x2000, 0x100),
        ]

        worker.shutdown()
        _stub_worker_shutdown(worker, noop_shutdown)
        connector.connector_worker = None


def _bind_mooncake_mamba_checkpoints(scheduler: MooncakeConnectorScheduler) -> None:
    block_size = scheduler.block_size
    scheduler.bind_kv_cache_manager(
        SimpleNamespace(
            get_state_checkpoint_tokens=lambda num_tokens: (
                (num_tokens - 1) // block_size * block_size
            )
        )
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("backoff", [False, True], ids=["default", "backoff"])
@pytest.mark.parametrize(
    "num_tokens,expected_backoff,expected_default",
    [(50, 48, 49), (49, 48, 48), (10, 9, 9)],
    ids=["cut_to_checkpoint", "n1_is_checkpoint", "no_checkpoint"],
)
def test_mooncake_mamba_checkpoint_cut(
    num_tokens: int, expected_backoff: int, expected_default: int, backoff: bool
):
    """With `mamba_checkpoint_backoff`, P stops at the Mamba checkpoint a
    local prefill would cache, and D loads up to it without relying on P's
    `remote_num_tokens`. By default both stop at N-1 so D stays decode-only."""
    expected = expected_backoff if backoff else expected_default
    p_sched = make_hybrid_gdn_scheduler("kv_producer", backoff)
    d_sched = make_hybrid_gdn_scheduler("kv_consumer", backoff)
    _bind_mooncake_mamba_checkpoints(p_sched)
    _bind_mooncake_mamba_checkpoints(d_sched)

    p_req = create_request(num_tokens=num_tokens, do_remote_decode=True)
    p_sched.on_new_request(p_req)
    assert p_req.num_prompt_tokens == expected

    d_req = create_request(num_tokens=num_tokens, do_remote_prefill=True)
    assert d_sched.get_num_new_matched_tokens(d_req, 0) == (expected, True)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "remote_num_tokens,expected",
    [(48, 48), (32, 32), (49, 49), (50, 0)],
    ids=["agree", "p_cut_lower", "p_without_cut", "p_past_backoff"],
)
def test_mooncake_mamba_checkpoint_cut_d_follows_prefiller(
    remote_num_tokens: int, expected: int
):
    """D loads what P computed when `remote_num_tokens` disagrees with D's cut,
    and recomputes locally when P's recurrent state is past D's backoff."""
    d_sched = make_hybrid_gdn_scheduler("kv_consumer", mamba_checkpoint_backoff=True)
    _bind_mooncake_mamba_checkpoints(d_sched)
    req = create_request(num_tokens=50, do_remote_prefill=True)
    assert req.kv_transfer_params is not None
    req.kv_transfer_params["remote_num_tokens"] = remote_num_tokens

    count, _ = d_sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
    assert count == expected


@pytest.mark.cpu_test
@pytest.mark.parametrize("p_tp,d_tp", [(1, 2), (2, 1)])
@pytest.mark.parametrize("conv_dim", [0, 1], ids=["DS", "SD"])
def test_gdn_tp_slicing(p_tp, d_tp, conv_dim):
    """Each decoder gets its own Q, K, V and temporal shards in both directions."""
    name = "model.layers.0.linear_attn"
    parts = [
        torch.arange(size * 3, dtype=torch.int16).view(size, 3) + 100 * i
        for i, size in enumerate((8, 8, 16))
    ]
    temporal = torch.arange(64, dtype=torch.float32).view(8, 2, 4)

    def register(tp, rank):
        conv = torch.cat([part.chunk(tp)[rank] for part in parts]).movedim(0, conv_dim)
        state = temporal.chunk(tp)[rank]
        spec = gdn_spec(
            block_size=16,
            shapes=(tuple(conv.shape), tuple(state.shape)),
            dtypes=(torch.float16, torch.float32),
            conv_dim=conv_dim,
        )
        group = make_kv_cache_group([name], spec, manager_config=MambaManager.config())
        config, caches = _allocate_kv_caches([group])
        with mooncake_register_worker(config, tp_size=tp, tp_rank=rank) as (worker, _):
            worker.register_kv_caches(caches)
        page = caches[name][1].view(-1)
        expected = torch.cat(
            [x.contiguous().view(torch.int8).flatten() for x in (conv, state)]
        )
        return worker, page, expected

    for d_rank in range(d_tp):
        decoder, dst, expected = register(d_tp, d_rank)
        dst.zero_()
        meta = decoder._build_xfer_metadata({"d": ("x", [[1]])}, include_regions=True)
        meta = msgspec.msgpack.decode(
            msgspec.msgpack.encode(meta), type=MooncakeXferMetadata
        )
        for p_rank in range(p_tp):
            producer, src, data = register(p_tp, p_rank)
            src.copy_(data)
            local, remote, error = producer._prepare_transfer_regions(meta)
            assert error is None
            layout = producer._build_xfer_metadata({}, include_regions=True)
            reads, writes, error = decoder._prepare_transfer_regions(
                layout, is_pull=True
            )
            assert error is None
            assert (reads, writes) == (remote, local)
            send = SendBlockMeta("p", "x", [[1]], asyncio.Event())
            sources, targets, lengths, errors, message = asyncio.run(
                producer._build_transfer_params([("d", send)], meta, local, remote)
            )
            assert not errors and message is None
            for source, target, length in zip(sources, targets, lengths):
                src_offset = int(source) - src.data_ptr()
                dst_offset = int(target) - dst.data_ptr()
                assert src_offset >= 0 and dst_offset >= 0
                dst.narrow(0, dst_offset, int(length)).copy_(
                    src.narrow(0, src_offset, int(length))
                )
        assert torch.equal(dst, expected)
