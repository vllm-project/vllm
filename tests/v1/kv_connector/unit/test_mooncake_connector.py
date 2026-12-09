# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import errno
import os
import resource
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch
import zmq.asyncio
from huggingface_hub.utils import httpx
from transformers import DeepseekV2Config

from tests.v1.attention.utils import dense_kv_cache_views
from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from vllm import envs
from vllm.config import KVTransferConfig, ParallelConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import (
    kv_connector_may_load_foreign_kv,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector,
    mooncake_utils,
    transfer_engine_registry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.dcp_mapping import (
    _filter_dcp_block_ids,
    _get_decode_ranks_for_prefill,
    _get_prefill_rank_groups,
    _get_prefill_ranks_for_decode,
    _validate_dcp_group_block_sizes,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    _SHARED_REGION_GROUP_ID,
    KVConnectorRole,
    LeaseHeartbeat,
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeConnectorWorker,
    MooncakeLeaseHeartbeat,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullReqMeta,
    SendBlockMeta,
    TransferRegion,
    _align_transfer_regions,
    _block_ids_for_region,
    _build_pending_block_slice,
    _coalesce_contiguous_transfer_regions,
    _compute_sender_transfer_plan,
    _contiguous_runs,
    _has_opaque_packed_row,
    _normalize_paired_block_order,
    _pp_mismatch_hides_packed_layers,
    _validate_asymmetric_region_lengths,
    get_mooncake_bootstrap_addr,
    should_launch_bootstrap_server,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    MLAAttentionSpec,
)
from vllm.v1.request import RequestStatus

from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    maybe_update_block_size,
)


@pytest.fixture(autouse=True)
def _reset_shared_transfer_engine():
    yield
    transfer_engine_registry._SHARED = None


def _stub_worker_shutdown(
    worker: MooncakeConnectorWorker, shutdown: Callable[[], object]
) -> None:
    # Keep the stub installed through __del__, after the test's patch scopes end.
    worker.shutdown = shutdown  # type: ignore[method-assign]


@pytest.mark.parametrize(
    ("remote_tp_size", "expected_dst_offsets"),
    [
        (1, [0, None, 65536, None, 131072, None, 196608, None]),
        (2, [0, None, 65536, None, 0, None, 65536, None]),
    ],
)
@pytest.mark.parametrize("local_tp_rank", range(8))
def test_sender_plan_replicated_gqa_tp8_to_smaller_tp(
    remote_tp_size,
    expected_dst_offsets,
    local_tp_rank,
):
    expected_dst_offset = expected_dst_offsets[local_tp_rank]
    plan = _compute_sender_transfer_plan(
        local_tp_rank=local_tp_rank,
        local_tp_size=8,
        remote_tp_rank=local_tp_rank // (8 // remote_tp_size),
        remote_tp_size=remote_tp_size,
        local_kv_block_len=65536,
        remote_kv_block_len=262144 // remote_tp_size,
        producer_cache_replicated=True,
        total_num_kv_heads=4,
    )
    if expected_dst_offset is None:
        assert not plan[0]
    else:
        assert plan == (True, 0, expected_dst_offset, 65536)


@pytest.mark.parametrize(
    ("local_tp_size", "expected_src_offsets"),
    [
        (1, [0, 0, 65536, 65536, 131072, 131072, 196608, 196608]),
        (2, [0, 0, 65536, 65536, 0, 0, 65536, 65536]),
        (4, [0] * 8),
    ],
)
@pytest.mark.parametrize("remote_tp_rank", range(8))
def test_sender_plan_gqa_to_replicated_tp8(
    local_tp_size,
    expected_src_offsets,
    remote_tp_rank,
):
    local_head_count = 4 // local_tp_size
    plan = _compute_sender_transfer_plan(
        local_tp_rank=remote_tp_rank // (8 // local_tp_size),
        local_tp_size=local_tp_size,
        remote_tp_rank=remote_tp_rank,
        remote_tp_size=8,
        local_kv_block_len=local_head_count * 65536,
        remote_kv_block_len=65536,
        producer_cache_replicated=False,
        total_num_kv_heads=4,
    )
    assert plan == (True, expected_src_offsets[remote_tp_rank], 0, 65536)


@pytest.mark.parametrize(
    "local_tp,remote_tp,local_len,remote_len,valid",
    [
        (1, 8, 262144, 65536, True),
        (8, 1, 65536, 262144, True),
        (1, 8, 262144, 131072, False),
        (8, 1, 131072, 262144, False),
    ],
)
def test_region_length_validation_checks_replicated_gqa_heads(
    local_tp, remote_tp, local_len, remote_len, valid
):
    """Replicated heads must have matching, whole per-head payloads."""
    local_region = TransferRegion("layer", 0, 0, local_len, local_len)
    remote_region = TransferRegion("layer", 0, 0, remote_len, remote_len)

    assert (
        _validate_asymmetric_region_lengths(
            local_regions=[local_region],
            remote_regions=[remote_region],
            local_tp_size=local_tp,
            remote_tp_size=remote_tp,
            producer_cache_replicated=local_tp > 4,
            total_num_kv_heads=4,
        )
        is None
    ) == valid


def _make_test_kv_cache_config() -> KVCacheConfig:
    block_size = maybe_update_block_size(16)
    return KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                [
                    "model.layers.0.self_attn",
                    "model.layers.1.self_attn",
                    "model.layers.0.mla_attn",
                    "model.layers.1.eagle_attn",
                ],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=4,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ],
    )


def _make_worker_vllm_config(
    kv_role: str, kv_connector_extra_config: dict | None = None
):
    return create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role=kv_role,
        block_size=maybe_update_block_size(16),
        kv_connector_extra_config=kv_connector_extra_config,
    )


def _make_compressed_kv_cache_config() -> KVCacheConfig:
    spec = MLAAttentionSpec(
        block_size=384,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        tokens_per_state=8,
    )
    return KVCacheConfig(2, [], [make_kv_cache_group(["summary"], spec)])


def _make_packed_mla_kv_cache_config(
    num_blocks: int, *, num_groups: int = 1
) -> KVCacheConfig:
    spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.uint8,
    )
    if num_groups == 1:
        groups = [
            make_kv_cache_group(
                ["model.layers.0.mla_attn", "model.layers.1.indexer"],
                spec,
            )
        ]
    else:
        groups = [
            make_kv_cache_group(["model.layers.0.mla_attn"], spec),
            make_kv_cache_group(["model.layers.1.indexer"], spec),
        ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


class FakeMooncakeWrapper:
    """Mock Mooncake TransferEngine for unit testing environments."""

    def __init__(self, *args, **kwargs):
        self._inner = object()

    def initialize(self, local_hostname, metadata_server, protocol, device_name) -> int:
        return 0

    def get_rpc_port(self) -> int:
        return 12345

    def get_engine(self):
        return self._inner

    def batch_transfer_sync_write(
        self, target_hostname, buffers, peer_buffer_addresses, lengths
    ) -> int:
        return 0

    def batch_register_memory(self, buffer_addresses, capacities) -> int:
        return 0

    def batch_unregister_memory(self, buffer_addresses) -> int:
        return 0


def test_align_transfer_regions_uses_layer_name_occurrences():
    """Repeated layer names should align by occurrence order."""
    local_regions = [
        TransferRegion(
            layer_name="model.layers.1.self_attn",
            layer_index=1,
            base_addr=0x1000,
            block_len=256,
            kv_block_len=128,
        ),
        TransferRegion(
            layer_name="model.layers.1.self_attn",
            layer_index=1,
            base_addr=0x1100,
            block_len=256,
            kv_block_len=128,
        ),
    ]
    remote_regions = [
        TransferRegion(
            layer_name="model.layers.0.self_attn",
            layer_index=0,
            base_addr=0xA000,
            block_len=256,
            kv_block_len=128,
        ),
        TransferRegion(
            layer_name="model.layers.1.self_attn",
            layer_index=1,
            base_addr=0xB000,
            block_len=256,
            kv_block_len=128,
        ),
        TransferRegion(
            layer_name="model.layers.1.self_attn",
            layer_index=1,
            base_addr=0xB100,
            block_len=256,
            kv_block_len=128,
        ),
    ]

    aligned_local, aligned_remote, err = _align_transfer_regions(
        local_regions, remote_regions
    )

    assert err is None
    assert [r.base_addr for r in aligned_local] == [0x1000, 0x1100]
    assert [r.base_addr for r in aligned_remote] == [0xB000, 0xB100]

    # Hetero PP with no shared layers is an empty success. Same PP fails closed.
    p_regions = [
        _region(
            0x1000,
            block_len=2048,
            kv_block_len=1024,
            row_offset=0,
            layer_name="model.layers.2.mla_attn",
            layer_index=2,
        )
    ]
    early_d = [
        _region(
            0xA000,
            block_len=2048,
            kv_block_len=1024,
            row_offset=0,
            layer_name="model.layers.0.mla_attn",
            layer_index=0,
        )
    ]
    none_p, none_d, none_err = _align_transfer_regions(
        p_regions, early_d, allow_partial_layers=True
    )
    assert none_err is None
    assert none_p == [] and none_d == []
    _, _, mismatch_err = _align_transfer_regions(
        p_regions, early_d, allow_partial_layers=False
    )
    assert mismatch_err is not None


@pytest.mark.parametrize(
    (
        "p_block_ids",
        "d_block_ids",
        "p_dcp_rank",
        "p_dcp_size",
        "d_dcp_rank",
        "d_dcp_size",
        "num_computed_tokens",
        "expected_p_blocks",
        "expected_d_blocks",
    ),
    [
        # P splits a full D block range into finer DCP slices.
        ([10], list(range(20, 28)), 0, 8, 0, 1, 0, [10], [20]),
        ([10], list(range(20, 28)), 7, 8, 0, 1, 0, [10], [27]),
        # P keeps full blocks while D asks for one finer DCP slice.
        (list(range(10, 18)), [20], 0, 1, 4, 8, 0, [14], [20]),
        # Different DCP sizes: match by sequence-block position.
        ([10, 11, 12, 13], [20, 21], 1, 4, 5, 8, 0, [11, 13], [20, 21]),
        ([10, 11], [20, 21, 22, 23], 5, 8, 1, 4, 0, [10, 11], [21, 23]),
        # Partial prefix hit: D only requests a non-zero sequence span.
        ([10], [20, 21, 22, 23], 4, 8, 0, 1, 64, [10], [20]),
        ([10], [20, 21, 22, 23], 0, 8, 0, 1, 64, [], []),
        # Full-prefill short spans align from sequence block zero.
        ([10], list(range(20, 30)), 0, 8, 0, 1, 0, [10], [20]),
        ([10], [20], 1, 4, 1, 8, 0, [10], [20]),
        ([10], [20], 1, 4, 5, 8, 0, [], []),
    ],
)
@pytest.mark.cpu_test
def test_filter_dcp_block_ids(
    p_block_ids: list[int],
    d_block_ids: list[int],
    p_dcp_rank: int,
    p_dcp_size: int,
    d_dcp_rank: int,
    d_dcp_size: int,
    num_computed_tokens: int,
    expected_p_blocks: list[int],
    expected_d_blocks: list[int],
):
    actual_p_blocks, actual_d_blocks = _filter_dcp_block_ids(
        p_block_ids=p_block_ids,
        d_block_ids=d_block_ids,
        p_dcp_rank=p_dcp_rank,
        p_dcp_size=p_dcp_size,
        d_dcp_rank=d_dcp_rank,
        d_dcp_size=d_dcp_size,
        num_computed_tokens=num_computed_tokens,
        block_size=16,
    )
    assert actual_p_blocks == expected_p_blocks
    assert actual_d_blocks == expected_d_blocks


@pytest.fixture
def mla_config(tmp_path):
    model_path = tmp_path / "mla-model"
    DeepseekV2Config(
        architectures=["DeepseekV2ForCausalLM"],
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=16,
        num_hidden_layers=2,
        max_position_embeddings=16384,
        kv_lora_rank=512,
        q_lora_rank=None,
    ).save_pretrained(model_path)
    return create_vllm_config(
        model=str(model_path),
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        attention_backend="CPU_MLA" if current_platform.is_cpu() else None,
    )


def test_mooncake_dcp_interleave_ignores_replicated_groups(mla_config):
    config = replace(
        mla_config,
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
        ),
    )
    spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.uint8,
    )
    groups = [
        make_kv_cache_group(["latent"], spec),
        make_kv_cache_group(
            ["indexer"], replace(spec, block_size=8, dcp_sharded=False)
        ),
    ]
    config.adjust_dcp_kv_cache_interleave_size(groups)
    config.validate_block_size()
    assert config.parallel_config.cp_kv_cache_interleave_size == 16


@pytest.mark.asyncio
@pytest.mark.parametrize("rank", [0, 4])
@pytest.mark.parametrize("indexer_sharded", [False, True])
async def test_build_transfer_params_filters_dcp_blocks(
    mla_config, rank, indexer_sharded
):
    """Shared registered rows retain each group's ownership and prefix offset."""
    config = replace(
        mla_config,
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            distributed_executor_backend="mp",
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=16,
        ),
    )
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    cache_config = KVCacheConfig(
        32,
        [],
        [
            make_kv_cache_group(["model.layers.0.mla_attn"], spec),
            make_kv_cache_group(
                ["model.layers.1.indexer"], replace(spec, dcp_sharded=indexer_sharded)
            ),
        ],
    )
    with mooncake_register_worker(
        cache_config, vllm_config=config, tp_size=8, tp_rank=rank
    ) as (worker, _):
        backing = torch.zeros((32, 1024), dtype=torch.uint8)
        worker.register_kv_caches(
            {
                name: backing
                for group in cache_config.transfer_groups
                for name in group.layer_names
            }
        )
        local = worker._get_transfer_regions(
            worker.kv_caches_base_addr,
            worker.block_len_per_layer,
            worker.kv_block_len_per_layer,
            worker.registered_layer_names,
            worker.registered_layer_indices,
            worker.registered_group_indices,
            worker.region_shared_groups,
            worker.region_row_offsets,
        )
        assert len(local) == 1 and local[0].shared_group_ids == (0, 1)
        block_len = local[0].block_len
        remote = [replace(local[0], base_addr=0x2000)]
        indexer_blocks = [15] if indexer_sharded else list(range(7, 15))
        send = SendBlockMeta("p", "xfer", [[10], indexer_blocks], asyncio.Event())
        meta = _xfer_meta(
            remote,
            {"d": ("xfer", [[20, 21, 22, 23], [24, 26, 28, 30]])},
            req_num_computed_tokens={"d": 64},
            kernel_block_size=16,
            remote_group_block_sizes=[16, 16],
            remote_group_dcp_sharded=[True, indexer_sharded],
        )
        src, dst, lengths, failed, error = await worker._build_transfer_params(
            [("d", send)], meta, local, remote
        )
        expected = [(10, 20)] if rank == 4 else []
        if indexer_sharded and rank == 4:
            expected.append((15, 24))
        elif not indexer_sharded and rank == 0:
            expected.extend(zip(range(11, 15), [24, 26, 28, 30]))
        assert failed == [] and error is None
        assert src.tolist() == [backing.data_ptr() + p * block_len for p, _ in expected]
        assert dst.tolist() == [0x2000 + d * block_len for _, d in expected]
        assert lengths.tolist() == [block_len] * len(expected)


def test_del_keeps_quiet_when_the_constructor_did_not_finish():
    """A constructor that raised leaves no state for the hook to tear down."""
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)

    worker.__del__()


def test_del_shuts_down_a_worker_that_started():
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.async_zmq_ctx = MagicMock()
    worker.shutdown = MagicMock()  # type: ignore[method-assign]

    worker.__del__()

    worker.shutdown.assert_called_once_with()


@pytest.mark.asyncio
async def test_build_transfer_params_separates_prefill_pp_layers():
    """Each producer PP stage should send only its registered layer shard."""
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.async_zmq_ctx = MagicMock()
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.dcp_size = 1
    worker.use_mla = False
    worker.kv_cache_config = _make_test_kv_cache_config()
    worker._physical_blocks_per_logical_kv_block = 1
    worker.transfer_topo = SimpleNamespace(
        local_replicates_kv_cache=False,
        total_num_kv_heads=4,
    )

    block_len = 256
    remote_regions = [
        TransferRegion(
            layer_name=f"model.layers.{layer_index}.self_attn",
            layer_index=layer_index,
            base_addr=base_addr,
            block_len=block_len,
            kv_block_len=block_len,
        )
        for layer_index, base_addr in [
            (0, 0xA000),
            (1, 0xB000),
            (2, 0xC000),
            (3, 0xD000),
        ]
    ]
    producer_pp_regions = {
        0: [
            TransferRegion(
                layer_name="model.layers.0.self_attn",
                layer_index=0,
                base_addr=0x1000,
                block_len=block_len,
                kv_block_len=block_len,
            ),
            TransferRegion(
                layer_name="model.layers.1.self_attn",
                layer_index=1,
                base_addr=0x2000,
                block_len=block_len,
                kv_block_len=block_len,
            ),
        ],
        1: [
            TransferRegion(
                layer_name="model.layers.2.self_attn",
                layer_index=2,
                base_addr=0x3000,
                block_len=block_len,
                kv_block_len=block_len,
            ),
            TransferRegion(
                layer_name="model.layers.3.self_attn",
                layer_index=3,
                base_addr=0x4000,
                block_len=block_len,
                kv_block_len=block_len,
            ),
        ],
    }
    expected_by_pp_rank = {
        0: {
            "layers": [0, 1],
            "src_ptrs": [0x1000 + 10 * block_len, 0x2000 + 10 * block_len],
            "dst_ptrs": [0xA000 + 20 * block_len, 0xB000 + 20 * block_len],
        },
        1: {
            "layers": [2, 3],
            "src_ptrs": [0x3000 + 10 * block_len, 0x4000 + 10 * block_len],
            "dst_ptrs": [0xC000 + 20 * block_len, 0xD000 + 20 * block_len],
        },
    }

    transfer_id = "xfer-pp-split"
    send_meta = SendBlockMeta(
        p_req_id="p-req-pp",
        transfer_id=transfer_id,
        local_block_ids=[[10, 11]],
        ready=asyncio.Event(),
    )
    xfer_meta = _xfer_meta(remote_regions, {"d-req-pp": (transfer_id, [[20, 21]])})

    for pp_rank, local_regions in producer_pp_regions.items():
        aligned_local, aligned_remote, err = _align_transfer_regions(
            local_regions, remote_regions
        )

        assert err is None
        assert [r.layer_index for r in aligned_local] == (
            expected_by_pp_rank[pp_rank]["layers"]
        )
        assert [r.layer_index for r in aligned_remote] == (
            expected_by_pp_rank[pp_rank]["layers"]
        )

        (
            src_ptrs,
            dst_ptrs,
            lengths,
            err_reqs,
            err_msg,
        ) = await worker._build_transfer_params(
            ready_reqs=[("d-req-pp", send_meta)],
            agent_meta=xfer_meta,
            local_regions=aligned_local,
            remote_regions=aligned_remote,
        )

        assert err_reqs == []
        assert err_msg is None
        np.testing.assert_array_equal(
            src_ptrs, expected_by_pp_rank[pp_rank]["src_ptrs"]
        )
        np.testing.assert_array_equal(
            dst_ptrs, expected_by_pp_rank[pp_rank]["dst_ptrs"]
        )
        np.testing.assert_array_equal(lengths, [2 * block_len, 2 * block_len])


@pytest.mark.asyncio
async def test_send_kv_to_decode_aligns_consumer_regions_by_layer_metadata(
    monkeypatch,
):
    """Producer sends its PP layer shard to the matching consumer layer address."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = _make_worker_vllm_config("kv_producer")

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        prefill_connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            _make_test_kv_cache_config(),
        )
        prefill_worker = prefill_connector.connector_worker
        assert prefill_worker is not None

        block_len = 4096
        prefill_worker.kv_caches_base_addr = [0x1000]
        prefill_worker.block_len_per_layer = [block_len]
        prefill_worker.kv_block_len_per_layer = [block_len]
        prefill_worker.registered_layer_names = ["model.layers.1.self_attn"]
        prefill_worker.registered_layer_indices = [1]

        class InlineSenderLoop:
            async def run_in_executor(self, executor, func, *args):
                return func(*args)

        origin_sender_loop = prefill_worker.sender_loop
        prefill_worker.sender_loop = InlineSenderLoop()

        transfer_id = "xfer-layer-align"
        send_meta = SendBlockMeta(
            p_req_id="p-req-layer-align",
            transfer_id=transfer_id,
            local_block_ids=[[10]],
            ready=asyncio.Event(),
        )
        prefill_worker.reqs_need_send[transfer_id] = send_meta
        send_meta.ready.set()

        xfer_meta = _xfer_meta(
            [
                _region(
                    0xA000,
                    block_len=block_len,
                    row_offset=-1,
                    layer_name="model.layers.0.self_attn",
                    layer_index=0,
                ),
                _region(
                    0xB000,
                    block_len=block_len,
                    row_offset=-1,
                    layer_name="model.layers.1.self_attn",
                    layer_index=1,
                ),
            ],
            {"d-req-layer-align": (transfer_id, [[20]])},
        )
        mock_socket = AsyncMock(spec=zmq.asyncio.Socket)
        mock_socket.send_multipart = AsyncMock()
        identity = b"consumer-layer-align"

        with patch.object(
            prefill_worker, "_send_blocks", return_value=None
        ) as mock_send_blocks:
            await prefill_worker.send_kv_to_decode(identity, mock_socket, xfer_meta)

        src_ptrs, dst_ptrs, lengths = mock_send_blocks.call_args[0][1:]
        np.testing.assert_array_equal(src_ptrs, [0x1000 + 10 * block_len])
        np.testing.assert_array_equal(dst_ptrs, [0xB000 + 20 * block_len])
        np.testing.assert_array_equal(lengths, [block_len])

        sent_identity, sent_payload = mock_socket.send_multipart.call_args[0][0]
        assert sent_identity == identity
        response = prefill_worker._xfer_resp_decoder.decode(sent_payload)
        assert response.status == MooncakeXferResponseStatus.FINISH
        assert response.ok_reqs == ["d-req-layer-align"]

        prefill_worker.sender_loop = origin_sender_loop
        prefill_worker.shutdown()


def test_basic_interface():
    """Unit test for basic MooncakeConnector interface functionality."""
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector", kv_role="kv_consumer"
    )
    scheduler = create_scheduler(vllm_config)

    # 2 Full Blocks and 1 Half Block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_prefill=True,
    )
    request_id = request.request_id
    assert request.kv_transfer_params is not None
    request.kv_transfer_params.update(
        {
            "transfer_id": request_id,
            "remote_bootstrap_addr": 54321,
        }
    )

    scheduler.add_request(request)

    # Remote Prefill, triggers NixlConnectorMetadata.
    scheduler_output = scheduler.schedule()
    kv_connector_metadata = scheduler_output.kv_connector_metadata
    assert kv_connector_metadata is not None
    assert isinstance(kv_connector_metadata, MooncakeConnectorMetadata)

    assert len(kv_connector_metadata.reqs_to_recv) == 1
    assert request_id in kv_connector_metadata.reqs_to_recv["my-engine-id"]
    req_meta = kv_connector_metadata.reqs_to_recv["my-engine-id"][request_id]

    # local_block_ids is list[list[int]] (per-group); flatten for comparison.
    all_block_ids = [bid for group in req_meta.local_block_ids for bid in group]
    for block_id, block in zip(
        all_block_ids,
        scheduler.kv_cache_manager.coordinator.single_type_managers[0].req_to_blocks[
            request_id
        ],
    ):
        assert block_id == block.block_id


@pytest.mark.parametrize(
    ("extra_config", "may_load_foreign_kv"),
    [
        (None, True),
        ({"canonical_kv": True}, False),
        # Only a JSON true opts in; a string is not parsed.
        ({"canonical_kv": "false"}, True),
    ],
)
def test_canonical_kv_is_opt_in(extra_config, may_load_foreign_kv):
    """Backends keep foreign-KV-unsafe fast paths only when the operator opts in."""
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config=extra_config,
    )
    assert kv_connector_may_load_foreign_kv(vllm_config) is may_load_foreign_kv


@pytest.mark.parametrize("transfer_mode", ["request", "layerwise"])
def test_prompt_less_than_block_size(transfer_mode):
    """Test that we can handle case where prompt is < block."""
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"transfer_mode": transfer_mode},
    )
    scheduler = create_scheduler(vllm_config)

    # Half of a block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_TOKENS = int(BLOCK_SIZE * 0.5)

    # Request will have 1 partial remote block.
    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_prefill=True,
        num_remote_blocks=1,
    )
    assert request.kv_transfer_params is not None
    request.kv_transfer_params.update(
        {
            "transfer_id": request.request_id,
            "remote_bootstrap_addr": 54321,
        }
    )

    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()

    # This request will read async.
    kv_connector_metadata = scheduler_output.kv_connector_metadata
    assert kv_connector_metadata is not None
    assert isinstance(kv_connector_metadata, MooncakeConnectorMetadata)
    assert len(kv_connector_metadata.reqs_to_recv["my-engine-id"]) == 1
    pull_meta = kv_connector_metadata.reqs_to_recv["my-engine-id"][request.request_id]
    assert pull_meta.num_external_tokens == NUM_TOKENS
    assert len(scheduler_output.scheduled_new_reqs) == 0


@pytest.fixture
def bootstrap_server():
    """Fixture to launch and cleanup a Mooncake Bootstrap HTTP Server."""
    server = MooncakeBootstrapServer("127.0.0.1", 0)
    try:
        server.start()
        yield server
    finally:
        server.shutdown()


def test_bootstrap_server_occupied_port_raises_to_caller():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        server = MooncakeBootstrapServer("127.0.0.1", listener.getsockname()[1])
        try:
            with pytest.raises(OSError) as exc_info:
                server.start(timeout=0.05)
            assert exc_info.value.errno == errno.EADDRINUSE
        finally:
            server.shutdown()


def test_bootstrap_server_retains_and_releases_assigned_port(bootstrap_server):
    port = bootstrap_server.port
    assert port > 0
    with (
        pytest.raises(OSError) as exc_info,
        socket.create_server(("127.0.0.1", port)),
    ):
        pass
    assert exc_info.value.errno == errno.EADDRINUSE

    bootstrap_server.shutdown()
    with socket.create_server(("127.0.0.1", port)):
        pass


@pytest.mark.parametrize("failure", ["exit", "error", "timeout"])
def test_bootstrap_server_startup_failure_releases_port(monkeypatch, failure):
    stop = threading.Event()

    def run_without_starting(server, *, sockets):
        if failure == "error":
            raise SystemExit(1)
        if failure == "timeout":
            while not server.should_exit and not stop.wait(0.01):
                pass

    monkeypatch.setattr(mooncake_utils.uvicorn.Server, "run", run_without_starting)
    server = MooncakeBootstrapServer("127.0.0.1", 0)
    try:
        error = TimeoutError if failure == "timeout" else RuntimeError
        with pytest.raises(error):
            server.start(timeout=0.05 if failure == "timeout" else 1.0)
        assert server.port > 0
        with socket.create_server(("127.0.0.1", server.port)):
            pass
    finally:
        stop.set()
        server.shutdown()


@pytest.mark.parametrize("state", ["stopping", "exited"])
def test_bootstrap_server_rejects_stale_started_state(monkeypatch, state):
    release = threading.Event()

    def run_until_released(server, *, sockets):
        server.started = True
        release.wait()

    monkeypatch.setattr(mooncake_utils.uvicorn.Server, "run", run_until_released)
    server = MooncakeBootstrapServer("127.0.0.1", 0)
    try:
        server.start()
        thread = server.server_thread
        assert thread is not None
        if state == "stopping":
            with patch.object(thread, "join", return_value=None):
                server.shutdown()
        else:
            release.set()
            thread.join(timeout=5)
            assert not thread.is_alive()

        with pytest.raises(RuntimeError, match="still starting or stopping"):
            server.start()
    finally:
        release.set()
        server.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("external", [False, True])
async def test_register_worker_recovers_from_slow_bootstrap_server(
    monkeypatch, external
):
    """End-to-end: a real HTTP server that responds slower than the configured
    timeout must be retried on the wire, not treated as fatal."""
    original = MooncakeBootstrapServer.register_worker
    state = {"done": False, "calls": 0}

    async def slow_register(self, payload: RegisterWorkerPayload):
        state["calls"] += 1
        if not state["done"]:
            state["done"] = True
            # Record the worker first, then stall past the client timeout, so
            # the retry exercises the duplicate-registration path.
            response = await original(self, payload)
            await asyncio.sleep(1.5)
            return response
        return await original(self, payload)

    monkeypatch.setattr(MooncakeBootstrapServer, "register_worker", slow_register)

    monkeypatch.setenv("VLLM_MOONCAKE_CONNECTOR_TIMEOUT", "0.5")
    monkeypatch.setattr(mooncake_connector, "_BOOTSTRAP_MAX_ATTEMPTS", 5)

    server = MooncakeBootstrapServer("127.0.0.1", 0)
    server.start()
    try:
        monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", str(server.port))
        worker = _make_local_register_worker_stub()
        if external:
            worker.vllm_config = _make_bootstrap_vllm_config(
                bootstrap_server_address=f"127.0.0.1:{server.port}"
            )
            assert not should_launch_bootstrap_server(worker.vllm_config)
        await MooncakeConnectorWorker.register_worker_with_bootstrap(worker)
        assert state["calls"] == 2

        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://127.0.0.1:{server.port}/query")
            assert response.status_code == 200
            assert response.json()["0"]["engine_id"] == "eng-1"
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_bootstrap_server(bootstrap_server: MooncakeBootstrapServer):
    """Tests the bootstrap server's api for worker registration and querying.

    Validates DP/TP/PP rank indexing and error handling for duplicate registrations.
    """
    import httpx

    base_url = f"http://127.0.0.1:{bootstrap_server.port}"

    # Query when empty
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{base_url}/query")
        assert response.status_code == 200
        assert response.json() == {}

    # Register multiple PP workers from the same producer engine.
    payload1 = {
        "engine_id": "eng-1",
        "dp_rank": 0,
        "tp_rank": 0,
        "pp_rank": 0,
        "addr": "tcp://1.1.1.1:1111",
        "dcp_size": 2,
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{base_url}/register", json=payload1)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    payload2 = {
        "engine_id": "eng-1",
        "dp_rank": 0,
        "tp_rank": 0,
        "pp_rank": 1,
        "addr": "tcp://2.2.2.2:2222",
        "dcp_size": 2,
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{base_url}/register", json=payload2)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    # Query after registration should preserve the PP dimension.
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{base_url}/query")
        assert response.status_code == 200
        data = response.json()
        assert "0" in data
        assert data["0"]["engine_id"] == "eng-1"
        assert data["0"]["dcp_size"] == 2
        assert data["0"]["worker_addr"]["0"]["0"] == "tcp://1.1.1.1:1111"
        assert data["0"]["worker_addr"]["0"]["1"] == "tcp://2.2.2.2:2222"

    # Re-registering the identical payload is idempotent.
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{base_url}/register", json=payload1)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    # DCP topology must agree across workers in the same engine.
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{base_url}/register", json=dict(payload2, dcp_size=4)
        )
        assert response.status_code == 400
        assert "DCP size mismatch" in response.text
        response = await client.get(f"{base_url}/query")
        assert response.json()["0"]["dcp_size"] == 2

    # Test failure: same ranks, conflicting address
    payload1_conflict = dict(payload1, addr="tcp://9.9.9.9:9999")
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{base_url}/register", json=payload1_conflict)
        assert response.status_code == 400
        assert "is already registered" in response.text

    # Test failure: engine_id mismatch for same dp_rank
    payload3_fail = {
        "engine_id": "eng-2",
        "dp_rank": 0,
        "tp_rank": 1,
        "pp_rank": 0,
        "addr": "tcp://3.3.3.3:3333",
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{base_url}/register", json=payload3_fail)
        assert response.status_code == 400
        assert "Engine ID mismatch" in response.text


def _make_bootstrap_vllm_config(
    *,
    local_engines_only: bool = False,
    data_parallel_rank_local: int = 0,
    data_parallel_index: int = 0,
    nnodes_within_dp: int = 1,
    bootstrap_server_address: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "bootstrap_server_address": bootstrap_server_address
            },
        ),
        parallel_config=SimpleNamespace(
            local_engines_only=local_engines_only,
            data_parallel_rank_local=data_parallel_rank_local,
            data_parallel_index=data_parallel_index,
            nnodes_within_dp=nnodes_within_dp,
            master_addr="model-parallel-master",
            data_parallel_master_ip="data-parallel-master",
        ),
    )


def _make_local_register_worker_stub():
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=None,
            parallel_config=SimpleNamespace(
                local_engines_only=False,
                data_parallel_rank_local=0,
                data_parallel_index=0,
                nnodes_within_dp=1,
                master_addr="127.0.0.1",
                data_parallel_master_ip="127.0.0.1",
            ),
        ),
        hostname="127.0.0.1",
        side_channel_port=1234,
        engine_id="eng-1",
        dp_rank=0,
        tp_rank=0,
        dcp_size=1,
        pp_rank=0,
    )


def _make_register_worker_stub():
    return SimpleNamespace(
        vllm_config=_make_bootstrap_vllm_config(),
        hostname="127.0.0.1",
        side_channel_port=1234,
        engine_id="eng-1",
        dp_rank=0,
        tp_rank=0,
        dcp_size=1,
        pp_rank=0,
    )


class _FlakyAsyncClient:
    """httpx.AsyncClient stub that read-times-out `failures` times first."""

    def __init__(self, failures: int, calls: list[int], **kwargs):
        self.failures = failures
        self.calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def post(self, url, json=None):
        self.calls.append(1)
        if len(self.calls) <= self.failures:
            raise mooncake_connector.httpx.ReadTimeout(
                "simulated slow bootstrap server"
            )
        response = MagicMock()
        response.raise_for_status = MagicMock()
        return response


@pytest.mark.asyncio
async def test_register_worker_retries_on_read_timeout(monkeypatch):
    """A slow rank-0 bootstrap response must be retried, not treated as fatal."""
    monkeypatch.setattr(mooncake_connector, "_BOOTSTRAP_MAX_ATTEMPTS", 5)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    calls: list[int] = []
    monkeypatch.setattr(
        mooncake_connector.httpx,
        "AsyncClient",
        lambda **kwargs: _FlakyAsyncClient(2, calls),
    )

    worker = _make_register_worker_stub()
    await MooncakeConnectorWorker.register_worker_with_bootstrap(worker)

    assert len(calls) == 3


@pytest.mark.asyncio
async def test_register_worker_raises_after_max_attempts(monkeypatch):
    """Terminal registration failure must raise, not loop forever."""
    monkeypatch.setattr(mooncake_connector, "_BOOTSTRAP_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    calls: list[int] = []
    monkeypatch.setattr(
        mooncake_connector.httpx,
        "AsyncClient",
        lambda **kwargs: _FlakyAsyncClient(99, calls),
    )

    worker = _make_register_worker_stub()
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        await MooncakeConnectorWorker.register_worker_with_bootstrap(worker)

    assert len(calls) == 3


@pytest.mark.asyncio
async def test_sender_listener_failure_propagates_to_caller(monkeypatch):
    """A terminal registration failure must surface via the Future rather than
    leaving register_kv_caches blocked on its ready event."""
    monkeypatch.setenv("VLLM_MOONCAKE_CONNECTOR_TIMEOUT", "0.1")
    monkeypatch.setattr(mooncake_connector, "_BOOTSTRAP_MAX_ATTEMPTS", 1)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def failing_listener(ready_event):
        raise RuntimeError("simulated terminal registration failure")

    try:
        ready_event = threading.Event()
        fut = asyncio.run_coroutine_threadsafe(failing_listener(ready_event), loop)

        deadline = time.monotonic() + 10.0
        raised = None
        while not ready_event.wait(timeout=0.1):
            if fut.done():
                try:
                    fut.result()
                except RuntimeError as e:
                    raised = e
                break
            assert time.monotonic() < deadline, "caller blocked past its deadline"

        assert raised is not None
        assert "simulated terminal registration failure" in str(raised)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


@pytest.mark.parametrize(
    (
        "tp_rank",
        "pp_rank",
        "local_engines_only",
        "data_parallel_rank_local",
        "data_parallel_index",
        "expected",
    ),
    [
        (1, 0, False, 0, 0, False),
        (0, 1, False, 0, 0, False),
        (0, 0, True, 0, 1, True),
        (0, 0, True, 1, 0, False),
        (0, 0, False, 0, 0, True),
        (0, 0, False, 0, 1, False),
    ],
    ids=[
        "nonzero_tp_rank",
        "nonzero_pp_rank",
        "local_engine_rank_zero",
        "local_engine_nonzero_rank",
        "internal_lb_first_dp_engine",
        "internal_lb_nonzero_dp_engine",
    ],
)
def test_should_launch_bootstrap_server_selects_single_owner(
    tp_rank: int,
    pp_rank: int,
    local_engines_only: bool,
    data_parallel_rank_local: int,
    data_parallel_index: int,
    expected: bool,
):
    vllm_config = _make_bootstrap_vllm_config(
        local_engines_only=local_engines_only,
        data_parallel_rank_local=data_parallel_rank_local,
        data_parallel_index=data_parallel_index,
    )
    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
            "mooncake_connector.get_tensor_model_parallel_rank",
            return_value=tp_rank,
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
            "mooncake_connector.get_pp_group"
        ) as mock_pp_group,
    ):
        mock_pp_group.return_value.rank_in_group = pp_rank
        assert should_launch_bootstrap_server(vllm_config) is expected


@pytest.mark.parametrize(
    ("local_engines_only", "nnodes_within_dp", "expected_host"),
    [
        (True, 2, "127.0.0.1"),
        (False, 2, "model-parallel-master"),
        (False, 1, "data-parallel-master"),
    ],
    ids=["local_engine", "multi_node_tp_or_pp", "single_node_internal_lb"],
)
def test_get_mooncake_bootstrap_addr_selects_expected_host(
    local_engines_only: bool,
    nnodes_within_dp: int,
    expected_host: str,
):
    vllm_config = _make_bootstrap_vllm_config(
        local_engines_only=local_engines_only,
        nnodes_within_dp=nnodes_within_dp,
    )

    assert get_mooncake_bootstrap_addr(vllm_config) == (
        expected_host,
        envs.VLLM_MOONCAKE_BOOTSTRAP_PORT,
    )


@pytest.mark.parametrize(
    ("address", "expected"),
    [("external:12345", ("external", 12345)), ("[::1]:12345", ("::1", 12345))],
)
def test_get_mooncake_bootstrap_addr_uses_external_endpoint(address, expected):
    config = _make_bootstrap_vllm_config(bootstrap_server_address=address)
    assert get_mooncake_bootstrap_addr(config) == expected


@pytest.mark.parametrize("address", [":12345", "host:0", "host:65536"])
def test_get_mooncake_bootstrap_addr_rejects_invalid_external_address(address):
    config = _make_bootstrap_vllm_config(bootstrap_server_address=address)
    with pytest.raises(ValueError, match="bootstrap_server_address"):
        get_mooncake_bootstrap_addr(config)


def test_scheduler_request_finished():
    """Tests the scheduler-side logic when a request finishes.

    Differentiates between 'Finished' (requires transfer)
    and 'Aborted' (immediate free).
    """
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector", kv_role="kv_producer"
    )
    scheduler = create_scheduler(vllm_config)
    connector = scheduler.get_kv_connector()
    assert isinstance(connector, MooncakeConnector)
    scheduler_connector = connector.connector_scheduler
    assert scheduler_connector is not None

    request = create_request(request_id=1, do_remote_decode=True)
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["transfer_id"] = request.request_id

    # Case: Capped length (Successful prefill, need to send to decoder)
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    delay_free, _ = scheduler_connector.request_finished(request, block_ids=([10, 11],))
    assert delay_free is True
    assert "id-1" in scheduler_connector._reqs_need_send
    assert scheduler_connector._reqs_need_send["id-1"][1] == [[10, 11]]

    # Case: Aborted (No need to transfer, free blocks immediately)
    scheduler_connector._reqs_need_send.clear()
    request.status = RequestStatus.FINISHED_ABORTED
    delay_free, _ = scheduler_connector.request_finished(request, block_ids=([12],))
    assert delay_free is False
    assert len(scheduler_connector._reqs_need_send) == 0
    assert "id-1" in scheduler_connector._reqs_not_processed


def _live_peer_monitor() -> MagicMock:
    """A ZMQ socket monitor that never reports a lost peer."""

    async def wait_forever():
        await asyncio.get_running_loop().create_future()

    return MagicMock(recv_multipart=AsyncMock(side_effect=wait_forever))


@contextlib.contextmanager
def patch_worker_dependencies():
    """Helper to mock all distributed and network dependencies for Worker tests."""
    with (
        patch("torch.accelerator.current_device_index", return_value=0),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.get_current_attn_backends",
            return_value=[],
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.current_platform.set_device"
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.TransferEngine",
            FakeMooncakeWrapper,
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.get_ip",
            return_value="127.0.0.1",
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.get_pp_group"
        ) as mock_pp,
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.should_launch_bootstrap_server",
            return_value=False,
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.make_zmq_socket"
        ) as mock_make_zmq,
        patch.object(mooncake_connector.httpx, "AsyncClient") as mock_async_client,
    ):
        # Mock PP group
        mock_pp_group = MagicMock()
        mock_pp_group.rank_in_group = 0
        mock_pp.return_value = mock_pp_group

        # Mock ZMQ socket
        mock_socket_object = AsyncMock()
        mock_socket_object.setsockopt = MagicMock()
        mock_socket_object.get_monitor_socket = MagicMock(
            return_value=_live_peer_monitor()
        )
        mock_socket_object.disable_monitor = MagicMock()
        mock_socket_ctx = MagicMock()
        mock_socket_ctx.__enter__.return_value = mock_socket_object
        mock_make_zmq.return_value = mock_socket_ctx

        # Mock httpx client
        mock_http_client_instance = AsyncMock()
        mock_async_client.return_value = mock_http_client_instance

        yield {
            "mock_make_zmq": mock_make_zmq,
            "mock_socket_object": mock_socket_object,
            "mock_async_client": mock_async_client,
            "mock_http_client": mock_http_client_instance,
        }


def _region(
    base: int,
    *,
    block_len: int = 256,
    kv_block_len: int | None = None,
    row_offset: int | None = None,
    layer_name: str = "layer",
    layer_index: int = 0,
    group_index: int = 0,
    shared_group_ids: tuple[int, ...] = (),
) -> TransferRegion:
    """One transfer slice. `row_offset` defaults to `base` for in-row addresses."""
    return TransferRegion(
        layer_name=layer_name,
        layer_index=layer_index,
        base_addr=base,
        block_len=block_len,
        kv_block_len=block_len if kv_block_len is None else kv_block_len,
        group_index=group_index,
        shared_group_ids=shared_group_ids,
        row_offset=base if row_offset is None else row_offset,
    )


def _xfer_meta(
    regions: list[TransferRegion],
    req_blocks: dict,
    **overrides,
) -> MooncakeXferMetadata:
    """Handshake metadata derived from the regions under test."""
    fields = dict(
        remote_hostname="consumer-host",
        remote_port=54321,
        remote_tp_size=1,
        remote_tp_rank=0,
        req_blocks=req_blocks,
        kv_caches_base_addr=[region.base_addr for region in regions],
        block_lens=[region.block_len for region in regions],
        kv_block_lens=[region.kv_block_len for region in regions],
        registered_layer_names=[region.layer_name for region in regions],
        registered_layer_indices=[region.layer_index for region in regions],
        registered_group_indices=[region.group_index for region in regions],
        registered_shared_group_ids=[
            list(region.shared_group_ids) for region in regions
        ],
        registered_row_offsets=[region.row_offset for region in regions],
    )
    fields.update(overrides)
    return MooncakeXferMetadata(**fields)


@contextlib.contextmanager
def mooncake_register_worker(
    kv_cache_config,
    *,
    kv_role: str = "kv_consumer",
    transfer_mode: str = "request",
    vllm_config=None,
    tp_size=1,
    tp_rank=0,
):
    """Build a worker whose engine registration and sender thread are patched."""
    if vllm_config is None:
        vllm_config = _make_worker_vllm_config(
            kv_role, {"transfer_mode": transfer_mode}
        )
    connector_mod = (
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
    )
    with (
        set_current_vllm_config(vllm_config),
        patch_worker_dependencies(),
        patch(
            f"{connector_mod}.get_tensor_model_parallel_world_size",
            return_value=tp_size,
        ),
        patch(
            f"{connector_mod}.get_tensor_model_parallel_rank",
            return_value=tp_rank,
        ),
        patch(
            "vllm.v1.hisparse.runtime.get_tensor_model_parallel_rank",
            return_value=tp_rank,
        ),
        patch(f"{connector_mod}.threading.Event"),
        patch(f"{connector_mod}.threading.Thread") as mock_thread,
    ):
        connector = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )
        worker = connector.connector_worker
        assert worker is not None
        mock_thread.return_value.is_alive.return_value = False
        with patch.object(
            FakeMooncakeWrapper, "batch_register_memory", return_value=0
        ) as reg:
            yield worker, reg


@pytest.mark.asyncio
@pytest.mark.parametrize("array_api", ["available", "missing", "not_callable"])
@pytest.mark.parametrize("base_addr", [0x1000, 0xFF00000000200000])
async def test_transfer_arrays_and_legacy_list_fallback(
    monkeypatch, array_api, base_addr
):
    """Both engine generations receive exact descriptors, including high pointers."""
    calls = []

    def transfer(api, session, src, dst, lengths):
        calls.append((api, session, src, dst, lengths))
        expected_type = np.ndarray if array_api == "available" else list
        for values in (src, dst, lengths):
            assert isinstance(values, expected_type)
            if isinstance(values, np.ndarray):
                assert values.dtype == np.uint64
                assert values.ndim == 1 and values.flags.c_contiguous
            else:
                assert all(type(value) is int for value in values)
        return 0

    monkeypatch.setattr(
        FakeMooncakeWrapper,
        "batch_transfer_sync_write",
        lambda engine, *args: transfer("list", *args),
    )
    if array_api != "missing":
        monkeypatch.setattr(
            FakeMooncakeWrapper,
            "batch_transfer_sync_write_arrays",
            (lambda engine, *args: transfer("arrays", *args))
            if array_api == "available"
            else None,
            raising=False,
        )

    with mooncake_register_worker(_make_test_kv_cache_config()) as (worker, _):
        try:
            local_regions = [_region(base_addr + i * 0x10000) for i in range(2)]
            remote_regions = [
                _region(base_addr + i * 0x10000 + 0x8000) for i in range(2)
            ]
            meta = SendBlockMeta(
                p_req_id="p-array",
                transfer_id="xfer-array",
                local_block_ids=[[2, 5]],
                ready=asyncio.Event(),
            )
            xfer = _xfer_meta(remote_regions, {"d-array": ("xfer-array", [[7, 9]])})
            src, dst, lengths, errors, error = await worker._build_transfer_params(
                [("d-array", meta)], xfer, local_regions, remote_regions
            )
            assert errors == [] and error is None
            for values in (src, dst, lengths):
                assert isinstance(values, np.ndarray)
                assert values.dtype == np.uint64
                assert values.ndim == 1 and values.flags.c_contiguous
            assert worker._send_blocks("peer:1234", src, dst, lengths) is None
            assert len(calls) == 1
            api, session, got_src, got_dst, got_lengths = calls[0]
            assert api == ("arrays" if array_api == "available" else "list")
            assert session == "peer:1234"
            if array_api == "available":
                assert got_src is src and got_dst is dst and got_lengths is lengths
            np.testing.assert_array_equal(
                got_src, [r.base_addr + b * 256 for r in local_regions for b in (2, 5)]
            )
            np.testing.assert_array_equal(
                got_dst, [r.base_addr + b * 256 for r in remote_regions for b in (7, 9)]
            )
            np.testing.assert_array_equal(got_lengths, [256] * 4)
            stats = worker.xfer_stats.clone_and_reset().data
            assert stats["bytes_transferred"] == [1024]
            assert type(stats["bytes_transferred"][0]) is int
            assert stats["num_descriptors"] == [4]
            empty = await worker._build_transfer_params([], xfer, [], [])
            for values in empty[:3]:
                assert values.shape == (0,) and values.dtype == np.uint64
        finally:
            worker.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("local_pp_size", "local_pp_rank", "expected_addrs"),
    [
        (1, 0, ["tcp://producer-pp0:1234", "tcp://producer-pp1:1234"]),
        (2, 1, ["tcp://producer-pp1:1234"]),
    ],
    ids=["heterogeneous_pp_pulls_all_remote_pp", "matching_pp_pulls_same_rank"],
)
async def test_receive_kv_selects_remote_pp_workers(
    local_pp_size: int,
    local_pp_rank: int,
    expected_addrs: list[str],
):
    """Decode workers should not hard-code producer pp_rank 0."""
    vllm_config = _make_worker_vllm_config("kv_consumer")

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        decode_connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            _make_test_kv_cache_config(),
        )
        decode_worker = decode_connector.connector_worker
        assert decode_worker is not None
        decode_worker.pp_size = local_pp_size
        decode_worker.pp_rank = local_pp_rank
        decode_worker._remote_agents = {
            "p-engine": {
                0: {
                    0: "tcp://producer-pp0:1234",
                    1: "tcp://producer-pp1:1234",
                }
            }
        }
        decode_worker._tp_size["p-engine"] = 1

        pull_metas = {
            "d-req-1": PullReqMeta(
                d_req_id="d-req-1",
                transfer_id="xfer-req-1",
                local_block_ids=[[100, 101]],
                remote_engine_id="p-engine",
                remote_bootstrap_addr="http://bootstrap:33333",
            )
        }
        seen_addrs: list[str] = []

        async def fake_receive(worker_addr: str, metas: dict[str, PullReqMeta]):
            seen_addrs.append(worker_addr)
            for meta in metas.values():
                meta.pull_tasks_count -= 1

        with patch.object(
            decode_worker,
            "receive_kv_from_single_worker",
            side_effect=fake_receive,
        ):
            decode_worker.receive_kv("p-engine", pull_metas)
            await asyncio.sleep(0)

        assert seen_addrs == expected_addrs
        assert pull_metas["d-req-1"].pull_tasks_count == 0
        decode_worker.shutdown()


@pytest.mark.cpu_test
@pytest.mark.asyncio
async def test_prefill_early_abort_cleanup_is_idempotent():
    """An abort for a transfer the worker never recorded must not stop cleanup."""
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.async_zmq_ctx = MagicMock()
    worker.is_kv_consumer = True
    worker.is_kv_producer = True

    def pending(transfer_id: str) -> SendBlockMeta:
        return SendBlockMeta(
            p_req_id=transfer_id,
            transfer_id=transfer_id,
            local_block_ids=[],
            ready=asyncio.Event(),
        )

    unrelated = pending("unrelated")
    worker.reqs_need_send = {"recorded": pending("recorded"), "unrelated": unrelated}

    metadata = MooncakeConnectorMetadata()
    metadata.reqs_not_processed = {"never-recorded", "recorded"}

    # The second call repeats the abort after the record is already gone.
    for _ in range(2):
        await worker.record_send_reqs(metadata)
        assert worker.reqs_need_send == {"unrelated": unrelated}


def test_resolve_need_send_accounts_for_remote_tp_fanout():
    """Producer-side completion waits for every paired consumer TP pull."""
    send_meta = SendBlockMeta(
        p_req_id="p-req-1",
        transfer_id="xfer-req-1",
        local_block_ids=[[1]],
        ready=asyncio.Event(),
    )

    with mooncake_register_worker(_make_test_kv_cache_config(), kv_role="kv_both") as (
        worker,
        _,
    ):
        worker.resolve_need_send(send_meta, remote_tp_ranks=[0, 1])

    assert send_meta.need_send == 2


@pytest.mark.parametrize("kernel_block_size,raises", [(384, False), (64, True)])
def test_mooncake_compressed_kernel_split(kernel_block_size, raises):
    """Mooncake keeps compressed pages whole or rejects a layer-outer split."""
    config = _make_worker_vllm_config("kv_both")
    config.cache_config.block_size = 384
    config.cache_config.kv_cache_layout = "LBHNC"
    ctx = pytest.raises(NotImplementedError) if raises else contextlib.nullcontext()
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies(),
        patch.object(
            mooncake_connector,
            "select_common_block_size",
            return_value=kernel_block_size,
        ),
        ctx,
    ):
        worker = MooncakeConnector(
            config, KVConnectorRole.WORKER, _make_compressed_kv_cache_config()
        ).connector_worker
        assert worker is not None
        worker.shutdown()


@pytest.mark.asyncio
async def test_heterogeneous_pp_waits_for_consumer_without_shared_layers():
    """P4/D2 must retain KV until both D stages finish, including a no-op pull."""
    config = _make_worker_vllm_config("kv_producer")
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies(),
        patch.object(MooncakeConnectorWorker, "_sync_block_size_with_kernel"),
    ):
        worker = MooncakeConnector(
            config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert worker is not None
        try:
            worker.pp_size = 4
            worker.kv_caches_base_addr = [0x1000]
            worker.block_len_per_layer = [256]
            worker.kv_block_len_per_layer = [256]
            worker.registered_layer_names = ["model.layers.0.self_attn"]
            worker.registered_layer_indices = [0]
            send_meta = SendBlockMeta(
                p_req_id="p-req",
                transfer_id="transfer",
                local_block_ids=[[1]],
                ready=asyncio.Event(),
            )
            send_meta.ready.set()
            worker.reqs_need_send["transfer"] = send_meta
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with (
                patch.object(worker, "sender_loop", asyncio.get_running_loop()),
                patch.object(worker, "_send_blocks", return_value=None) as send,
            ):
                for pp_rank in range(2):
                    metadata = _xfer_meta(
                        [
                            _region(
                                0x2000,
                                row_offset=-1,
                                layer_name=f"model.layers.{pp_rank}.self_attn",
                                layer_index=pp_rank,
                            )
                        ],
                        {"d-req": ("transfer", [[2]])},
                        remote_hostname="consumer",
                        remote_port=1234 + pp_rank,
                        remote_pp_size=2,
                    )
                    await worker.send_kv_to_decode(b"consumer", sock, metadata)
                    response = worker._xfer_resp_decoder.decode(
                        sock.send_multipart.call_args.args[0][1]
                    )
                    assert response.status == MooncakeXferResponseStatus.FINISH
                    assert response.ok_reqs == ["d-req"]
                    assert ("transfer" in worker.reqs_need_send) == (pp_rank == 0)
                    assert worker.finished_sending_reqs == (
                        set() if pp_rank == 0 else {"p-req"}
                    )
                send.assert_called_once_with("consumer:1234", [0x1100], [0x2200], [256])
        finally:
            worker.shutdown()
            worker.is_kv_consumer = True


@pytest.mark.asyncio
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.TransferEngine",
    FakeMooncakeWrapper,
)
async def test_kv_producer(monkeypatch):
    """Simulates a Producer Worker (Prefiller) receiving a transfer request
    from a Consumer (Decoder).

    Verifies memory offset calculation: ptr = base_addr + block_id * block_len.
    """
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = _make_worker_vllm_config("kv_producer")

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        prefill_connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            _make_test_kv_cache_config(),
        )
        prefill_worker = prefill_connector.connector_worker
        assert prefill_worker is not None
        prefill_worker.kv_caches_base_addr = [0x1000]
        block_len = 4096
        prefill_worker.block_len_per_layer = [block_len]
        prefill_worker.kv_block_len_per_layer = [block_len]
        prefill_worker.registered_layer_names = ["model.layers.0.self_attn"]
        prefill_worker.registered_layer_indices = [0]

        # Override loop to use current test loop
        origin_sender_loop = prefill_worker.sender_loop
        prefill_worker.sender_loop = asyncio.get_event_loop()

        # A request is finished on Producer and ready to be sent.
        transfer_id = "xfer-req-1"
        send_meta = SendBlockMeta(
            p_req_id="p-req-1",
            transfer_id=transfer_id,
            local_block_ids=[[10, 11]],
            ready=asyncio.Event(),
        )
        prefill_worker.reqs_need_send[transfer_id] = send_meta
        send_meta.ready.set()

        # Remote consumer request metadata
        xfer_meta = _xfer_meta(
            [
                _region(
                    0x2000,
                    block_len=block_len,
                    row_offset=-1,
                    layer_name="model.layers.0.self_attn",
                    layer_index=0,
                )
            ],
            {"d-req-1": (transfer_id, [[20, 21]])},
        )

        mock_socket = AsyncMock(spec=zmq.asyncio.Socket)
        mock_socket.send_multipart = AsyncMock()
        identity = b"consumer-id"

        with patch.object(
            prefill_worker, "_send_blocks", return_value=None
        ) as mock_send_blocks:

            def expected_transfers(src_base, dst_base, src_blocks, dst_blocks):
                n = len(src_blocks)
                return (
                    [src_base + src_blocks[0] * block_len],
                    [dst_base + dst_blocks[0] * block_len],
                    [n * block_len],
                )

            # Normal case: 2 blocks to 2 blocks
            await prefill_worker.send_kv_to_decode(identity, mock_socket, xfer_meta)
            src, dst, lens = expected_transfers(0x1000, 0x2000, [10, 11], [20, 21])
            mock_send_blocks.assert_called_once_with(
                "consumer-host:54321",
                src,
                dst,
                lens,
            )
            mock_socket.send_multipart.assert_called_once()

            # Verify the response sent back to the consumer
            sent_call = mock_socket.send_multipart.call_args[0][0]
            sent_identity, sent_payload = sent_call
            assert sent_identity == identity
            response = prefill_worker._xfer_resp_decoder.decode(sent_payload)
            assert response.status == MooncakeXferResponseStatus.FINISH
            assert response.ok_reqs == ["d-req-1"]

            # Verify internal state cleanup
            assert transfer_id not in prefill_worker.reqs_need_send
            assert "p-req-1" in prefill_worker.finished_sending_reqs

            # More cases:
            # Consumer only needs 1 block (less than P)
            mock_send_blocks.reset_mock()
            mock_socket.send_multipart.reset_mock()
            prefill_worker.reqs_need_send[transfer_id] = send_meta
            send_meta.sent = 0
            send_meta.ready.set()
            xfer_meta.req_blocks["d-req-1"] = (transfer_id, [[20]])
            # Worker processes the consumer's request
            await prefill_worker.send_kv_to_decode(identity, mock_socket, xfer_meta)
            # Verify transfer parameters are correct: 11 to 20
            src, dst, lens = expected_transfers(0x1000, 0x2000, [11], [20])
            mock_send_blocks.assert_called_once_with(
                "consumer-host:54321",
                src,
                dst,
                lens,
            )
            mock_socket.send_multipart.assert_called_once()

            # Consumer needs 3 blocks (more than P, error case)
            mock_send_blocks.reset_mock()
            mock_socket.send_multipart.reset_mock()
            prefill_worker.reqs_need_send[transfer_id] = send_meta
            send_meta.sent = 0
            send_meta.ready.set()
            xfer_meta.req_blocks["d-req-1"] = (transfer_id, [[20, 21, 22]])
            # Worker processes the consumer's request
            await prefill_worker.send_kv_to_decode(identity, mock_socket, xfer_meta)
            # This should not be called because error.
            mock_send_blocks.assert_not_called()
            mock_socket.send_multipart.assert_called_once()
            _, sent_payload = mock_socket.send_multipart.call_args[0][0]
            response = prefill_worker._xfer_resp_decoder.decode(sent_payload)
            assert response.err_msg == "P num blocks less than D"
            assert response.err_reqs == ["d-req-1"]

            # Timeout
            mock_send_blocks.reset_mock()
            mock_socket.send_multipart.reset_mock()
            prefill_worker.reqs_need_send[transfer_id] = send_meta
            send_meta.sent = 0
            send_meta.ready.clear()
            xfer_meta.req_blocks["d-req-1"] = (transfer_id, [[20, 21]])
            # Worker processes the consumer's request
            await prefill_worker.send_kv_to_decode(identity, mock_socket, xfer_meta)
            # This should not be called because timeout.
            mock_send_blocks.assert_not_called()
            mock_socket.send_multipart.assert_called_once()
            _, sent_payload = mock_socket.send_multipart.call_args[0][0]
            response = prefill_worker._xfer_resp_decoder.decode(sent_payload)
            assert response.err_msg == "Timeout waiting for P side ready."
            assert response.err_reqs == ["d-req-1"]

        # Transfer error
        with patch.object(
            prefill_worker,
            "_send_blocks",
            return_value="Mooncake transfer engine returned 123",
        ) as mock_send_blocks:
            mock_socket.send_multipart.reset_mock()
            prefill_worker.reqs_need_send[transfer_id] = send_meta
            send_meta.sent = 0
            send_meta.ready.set()
            xfer_meta.req_blocks["d-req-1"] = (transfer_id, [[20, 21]])
            # Worker processes the consumer's request
            await prefill_worker.send_kv_to_decode(identity, mock_socket, xfer_meta)
            mock_send_blocks.assert_called_once()
            mock_socket.send_multipart.assert_called_once()
            _, sent_payload = mock_socket.send_multipart.call_args[0][0]
            response = prefill_worker._xfer_resp_decoder.decode(sent_payload)
            assert response.err_msg == "Mooncake transfer engine returned 123"
            assert response.err_reqs == ["d-req-1"]

        # Clean up
        prefill_worker.sender_loop = origin_sender_loop
        prefill_worker.shutdown()


@pytest.mark.parametrize(
    ("local_block_ids", "expected_finished"),
    [
        ([], set()),
        ([[]], set()),
        ([[100]], {"d-req-1"}),
    ],
)
def test_pull_completion_requires_local_blocks(
    local_block_ids: list[list[int]],
    expected_finished: set[str],
):
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    _stub_worker_shutdown(worker, MagicMock())
    worker.finished_recving_reqs = set()
    pull_meta = PullReqMeta(
        d_req_id="d-req-1",
        transfer_id="xfer-req-1",
        local_block_ids=local_block_ids,
        remote_engine_id="p-engine",
        remote_bootstrap_addr="http://bootstrap:33333",
        pull_tasks_count=1,
    )
    response = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.FINISH,
        ok_reqs=["d-req-1"],
    )

    worker.process_pulling_result(response, {"d-req-1": pull_meta})

    assert pull_meta.pull_tasks_count == 0
    assert worker.finished_recving_reqs == expected_finished


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["error", "exception", "finish"])
async def test_peer_failure_only_settles_its_pending_requests(terminal):
    """Partial and duplicate replies must not release another peer's targets."""
    with mooncake_register_worker(_make_test_kv_cache_config()) as (worker, _):
        metas = {
            f"d-req-{i}": PullReqMeta(
                d_req_id=f"d-req-{i}",
                transfer_id=f"xfer-{i}",
                local_block_ids=[[i]],
                remote_engine_id="p-engine",
                remote_bootstrap_addr="http://bootstrap:33333",
                pull_tasks_count=2,
            )
            for i in range(1, 4)
        }
        requests = list(metas.values())
        partial = MooncakeXferResponse(
            status=MooncakeXferResponseStatus.CONTINUE,
            ok_reqs=["d-req-1"],
            err_reqs=["d-req-2"],
            err_msg="one request failed",
        )
        end = (
            RuntimeError("connection lost")
            if terminal == "exception"
            else worker._encoder.encode(
                MooncakeXferResponse(
                    status=(
                        MooncakeXferResponseStatus.FINISH
                        if terminal == "finish"
                        else MooncakeXferResponseStatus.ERROR
                    ),
                    err_msg="peer finished",
                )
            )
        )
        assert isinstance(mooncake_connector.make_zmq_socket, MagicMock)
        sock = mooncake_connector.make_zmq_socket.return_value.__enter__.return_value
        sock.recv.side_effect = [worker._encoder.encode(partial)] * 2 + [end]
        await worker.receive_kv_from_single_worker("tcp://producer:1234", metas)
        assert [meta.pull_tasks_count for meta in requests] == [1, 1, 1]
        assert [meta.failed for meta in requests] == [False, True, True]
        assert worker.finished_recving_reqs == set()
        assert worker.get_block_ids_with_load_errors() == {2, 3}
        worker.process_pulling_result(
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH, ok_reqs=list(metas)
            ),
            metas,
        )
        assert worker.finished_recving_reqs == {meta.d_req_id for meta in requests}
        assert all(meta.pull_tasks_count == 0 for meta in requests)
        worker.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_peer_succeeds", [True, False])
async def test_expired_peer_finish_settles_pending_receive(first_peer_succeeds):
    """An expired peer's omitted result must not strand the decoder's blocks."""
    config = _make_test_kv_cache_config()
    with mooncake_register_worker(config, kv_role="kv_producer") as (producer, _):
        try:
            producer.kv_caches_base_addr = [0x1000]
            producer.block_len_per_layer = [256]
            producer.kv_block_len_per_layer = [256]
            producer.registered_layer_names = ["model.layers.0.self_attn"]
            producer.registered_layer_indices = [0]
            send_meta = SendBlockMeta(
                p_req_id="p-req-1",
                transfer_id="xfer-req-1",
                local_block_ids=[[1]],
                ready=asyncio.Event(),
                expire_time=time.perf_counter() - 1,
            )
            send_meta.ready.set()
            producer.reqs_need_send[send_meta.transfer_id] = send_meta

            async def expire_before_send():
                producer._expire_sends()
                assert producer.get_finished()[0] == {"p-req-1"}

            metadata = _xfer_meta(
                [
                    _region(
                        0x2000,
                        row_offset=-1,
                        layer_name=producer.registered_layer_names[0],
                    )
                ],
                {"d-req-1": (send_meta.transfer_id, [[100]])},
            )
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with (
                patch.object(send_meta.ready, "wait", side_effect=expire_before_send),
                patch.object(producer, "_send_blocks") as send,
            ):
                await producer.send_kv_to_decode(b"consumer", sock, metadata)
                send.assert_not_called()
            assert send_meta.transfer_id not in producer.reqs_need_send
            sock.send_multipart.assert_awaited_once()
            _, payload = sock.send_multipart.call_args.args[0]
            response = producer._xfer_resp_decoder.decode(payload)
            assert response.status == MooncakeXferResponseStatus.FINISH
            assert not response.ok_reqs
            assert not response.err_reqs
        finally:
            producer.shutdown()
            producer.is_kv_consumer = True

    with mooncake_register_worker(config) as (worker, _):
        try:
            meta = PullReqMeta(
                d_req_id="d-req-1",
                transfer_id="xfer-req-1",
                local_block_ids=[[100]],
                remote_engine_id="p-engine",
                remote_bootstrap_addr="http://bootstrap:33333",
                pull_tasks_count=2,
            )
            worker.process_pulling_result(
                MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.FINISH,
                    ok_reqs=[meta.d_req_id] if first_peer_succeeds else None,
                    err_reqs=None if first_peer_succeeds else [meta.d_req_id],
                ),
                {meta.d_req_id: meta},
            )
            assert meta.pull_tasks_count == 1
            assert worker.finished_recving_reqs == set()
            assert isinstance(mooncake_connector.make_zmq_socket, MagicMock)
            sock = (
                mooncake_connector.make_zmq_socket.return_value.__enter__.return_value
            )
            sock.recv.return_value = payload
            await worker.receive_kv_from_single_worker(
                "tcp://producer:1234", {meta.d_req_id: meta}
            )
            assert meta.pull_tasks_count == 0
            assert meta.failed
            assert worker.finished_recving_reqs == {meta.d_req_id}
            assert worker.get_block_ids_with_load_errors() == {100}
            stats = worker.get_kv_connector_stats()
            assert stats is not None
            assert stats.reduce()["Num failed recvs"] == 1
        finally:
            worker.shutdown()


@pytest.mark.asyncio
async def test_kv_consumuer(monkeypatch):
    """Simulates a Consumer Worker (Decoder) initiating a pull from a Producer.

    Verifies that MooncakeXferMetadata is correctly serialized and sent via ZMQ.
    """
    vllm_config = _make_worker_vllm_config("kv_consumer")

    with set_current_vllm_config(vllm_config), patch_worker_dependencies() as mocks:
        decode_connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            _make_test_kv_cache_config(),
        )
        decode_worker = decode_connector.connector_worker
        assert decode_worker is not None
        decode_worker.kv_caches_base_addr = [0x1000]
        decode_worker.block_len_per_layer = [4096]
        decode_worker.kv_block_len_per_layer = [4096]
        decode_worker.registered_layer_names = ["model.layers.0.self_attn"]
        decode_worker.registered_layer_indices = [0]
        decode_worker.rpc_port = 54321

        # A request to pull data arrives.
        pull_metas = {
            "d-req-1": PullReqMeta(
                d_req_id="d-req-1",
                transfer_id="xfer-req-1",
                local_block_ids=[[100, 101]],
                remote_engine_id="p-engine",
                remote_bootstrap_addr="http://bootstrap:33333",
                pull_tasks_count=1,
            )
        }
        decode_worker._remote_agents = {"p-engine": {0: {0: "tcp://producer:1234"}}}
        decode_worker._tp_size["p-engine"] = 1

        # Mock the response from the producer.
        mock_response = MooncakeXferResponse(
            status=MooncakeXferResponseStatus.FINISH, ok_reqs=["d-req-1"]
        )
        encoded_response = decode_worker._encoder.encode(mock_response)
        mocks["mock_socket_object"].recv.return_value = encoded_response

        # Trigger the receive logic.
        decode_worker.receive_kv("p-engine", pull_metas)
        await asyncio.sleep(1)  # Allow async task to run

        # Verify the metadata sent to the producer.
        mocks["mock_make_zmq"].assert_called_with(
            decode_worker.async_zmq_ctx,
            "tcp://producer:1234",
            zmq.DEALER,
            bind=False,
            linger=0,
            heartbeat_ivl_ms=mooncake_connector._PULL_HEARTBEAT_IVL_MS,
            heartbeat_timeout_ms=mooncake_connector._PULL_HEARTBEAT_TIMEOUT_MS,
        )
        sent_payload = mocks["mock_socket_object"].send.call_args[0][0]
        sent_meta = decode_worker._xfer_meta_decoder.decode(sent_payload)

        assert sent_meta.remote_hostname == "127.0.0.1"
        assert sent_meta.remote_port == 54321
        assert sent_meta.req_blocks["d-req-1"] == ("xfer-req-1", [[100, 101]])
        assert sent_meta.kv_caches_base_addr == [0x1000]
        assert sent_meta.block_lens == [4096]
        assert sent_meta.registered_layer_names == ["model.layers.0.self_attn"]
        assert sent_meta.registered_layer_indices == [0]

        # Verify internal state is updated correctly.
        assert "d-req-1" in decode_worker.finished_recving_reqs

        # Clean up
        decode_worker.shutdown()


@pytest.mark.asyncio
async def test_worker_get_finished_timeout(monkeypatch):
    """Tests the cleanup mechanism for requests."""
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        prefill_connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            _make_test_kv_cache_config(),
        )
        prefill_worker = prefill_connector.connector_worker
        assert prefill_worker is not None

        # Add an expired request (expire_time is in the past).
        prefill_worker.reqs_need_send["tx-expired"] = SendBlockMeta(
            p_req_id="p-req-expired",
            transfer_id="tx-expired",
            local_block_ids=[[1, 2]],
            ready=MagicMock(),
            expire_time=time.perf_counter() - 100,
        )

        # Add a non-expired request.
        prefill_worker.reqs_need_send["tx-active"] = SendBlockMeta(
            p_req_id="p-req-active",
            transfer_id="tx-active",
            local_block_ids=[[3, 4]],
            ready=MagicMock(),
            expire_time=time.perf_counter() + 100,
        )

        prefill_worker._expire_sends()
        finished_reqs = prefill_worker.get_transfer_results().finished_sending

        assert "p-req-expired" in finished_reqs
        assert "p-req-active" not in finished_reqs
        assert "tx-expired" not in prefill_worker.reqs_need_send
        assert "tx-active" in prefill_worker.reqs_need_send


def test_transfer_results_do_not_wait_for_the_sender_loop():
    """The worker polls between steps, so a busy event loop must not block it.
    Sends expire on that loop, without any call from the worker."""
    vllm_config = _make_worker_vllm_config("kv_producer")
    with (
        set_current_vllm_config(vllm_config),
        patch_worker_dependencies(),
        patch.object(mooncake_connector, "_SEND_EXPIRY_CHECK_INTERVAL_S", 0.01),
    ):
        producer = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert producer is not None
        unblock = threading.Event()
        try:
            producer.finished_sending_reqs.add("p-req-sent")
            producer.sender_loop.call_soon_threadsafe(unblock.wait, 30)
            start = time.perf_counter()
            assert producer.get_transfer_results().finished_sending == {"p-req-sent"}
            assert producer.get_transfer_results().finished_sending == set()
            assert time.perf_counter() - start < 10
            unblock.set()

            producer.reqs_need_send["tx-expired"] = SendBlockMeta(
                p_req_id="p-req-expired",
                transfer_id="tx-expired",
                local_block_ids=[[1]],
                ready=MagicMock(),
                expire_time=time.perf_counter() - 1,
            )
            expiry = asyncio.run_coroutine_threadsafe(
                producer._expire_sends_periodically(), producer.sender_loop
            )
            deadline = time.perf_counter() + 10
            finished: set[str] = set()
            while not finished and time.perf_counter() < deadline:
                finished = producer.get_transfer_results().finished_sending
                time.sleep(0.01)
            expiry.cancel()
            assert finished == {"p-req-expired"}
        finally:
            unblock.set()
            producer.shutdown()


class _BootstrapClientStub:
    """httpx.AsyncClient stand-in for the prefill bootstrap server."""

    def __init__(self, workers: dict | None = None, **kwargs):
        self.workers = workers or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def post(self, url, json=None):
        return MagicMock()

    async def get(self, url):
        response = MagicMock()
        response.json.return_value = self.workers
        return response


def _lease_decode_scheduler(kv_lease_duration: float | None):
    extra_config = (
        {} if kv_lease_duration is None else {"kv_lease_duration": kv_lease_duration}
    )
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config=extra_config,
    )
    return create_scheduler(vllm_config), vllm_config.cache_config.block_size


def _remote_prefill_request(request_id: int, block_size: int):
    request = create_request(
        request_id=request_id,
        block_size=block_size,
        num_tokens=block_size * 2,
        do_remote_prefill=True,
    )
    assert request.kv_transfer_params is not None
    request.kv_transfer_params.update(
        {
            "transfer_id": f"xfer-{request_id}",
            "remote_bootstrap_addr": "http://prefill:8998",
        }
    )
    return request


@pytest.mark.parametrize("kv_lease_duration", [None, 30])
def test_decode_lease_renewal_is_opt_in_and_throttled(kv_lease_duration):
    scheduler, block_size = _lease_decode_scheduler(kv_lease_duration)
    scheduler.add_request(_remote_prefill_request(1, block_size))

    output = scheduler.schedule()
    if kv_lease_duration is None:
        assert not output.kv_connector_metadata.lease_heartbeats
    else:
        assert output.kv_connector_metadata.lease_heartbeats == {
            "my-engine-id": LeaseHeartbeat(
                remote_bootstrap_addr="http://prefill:8998", transfer_ids=["xfer-1"]
            )
        }
    scheduler.update_from_output(output, create_model_runner_output(reqs=[]))
    # At most one renewal per kv_lease_duration / 6 seconds.
    assert not scheduler.schedule().kv_connector_metadata.lease_heartbeats


def _next_lease_heartbeats(scheduler, scheduler_output, timeout: float = 5.0):
    connector = scheduler.get_kv_connector()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        meta = connector.build_connector_meta(scheduler_output)
        if meta.lease_heartbeats:
            return meta.lease_heartbeats
        time.sleep(0.005)
    return {}


@pytest.mark.parametrize("settled_by", ["finished_recving", "abort"])
def test_decode_renews_lease_until_pull_settles(settled_by):
    # Renew every 10 ms so the test can wait for the next renewal.
    scheduler, block_size = _lease_decode_scheduler(0.06)
    settled = _remote_prefill_request(1, block_size)
    kept = _remote_prefill_request(2, block_size)
    scheduler.add_request(settled)
    scheduler.add_request(kept)

    output = scheduler.schedule()
    meta = output.kv_connector_metadata
    assert len(meta.reqs_to_recv["my-engine-id"]) == 2
    assert sorted(meta.lease_heartbeats["my-engine-id"].transfer_ids) == [
        "xfer-1",
        "xfer-2",
    ]
    if settled_by == "finished_recving":
        scheduler.update_from_output(
            output,
            create_model_runner_output(reqs=[], finished_recving={settled.request_id}),
        )
    else:
        scheduler.update_from_output(output, create_model_runner_output(reqs=[]))
        scheduler.finish_requests(settled.request_id, RequestStatus.FINISHED_ABORTED)

    # The pull of `kept` has been issued but not settled, so it is still renewed.
    assert _next_lease_heartbeats(scheduler, output) == {
        "my-engine-id": LeaseHeartbeat(
            remote_bootstrap_addr="http://prefill:8998", transfer_ids=["xfer-2"]
        )
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "role"),
    [
        ("request", "kv_consumer"),
        ("request", "kv_both"),
        ("layerwise", "kv_consumer"),
    ],
)
async def test_decode_heartbeat_reaches_every_paired_prefill_worker(mode, role):
    """A renewal for a request still queued on D queries P's bootstrap first."""
    vllm_config = _make_worker_vllm_config(
        role,
        kv_connector_extra_config={"kv_lease_duration": 30, "transfer_mode": mode},
    )
    # P TP=2 serves this D TP=1 worker from both of its ranks.
    workers = {
        "0": {
            "engine_id": "p-engine",
            "worker_addr": {
                "0": {"0": "tcp://prefill-tp0:1234"},
                "1": {"0": "tcp://prefill-tp1:1234"},
            },
        }
    }
    with (
        set_current_vllm_config(vllm_config),
        patch_worker_dependencies() as mocks,
        patch.object(
            mooncake_connector.httpx,
            "AsyncClient",
            lambda **kwargs: _BootstrapClientStub(workers),
        ),
    ):
        worker = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert worker is not None
        sock = mocks["mock_socket_object"]
        sock.recv.return_value = msgspec.msgpack.encode(
            MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)
        )
        metadata = MooncakeConnectorMetadata()
        metadata.lease_heartbeats = {
            "p-engine": LeaseHeartbeat(
                remote_bootstrap_addr="http://prefill:8998",
                transfer_ids=["xfer-1", "xfer-2"],
            )
        }
        worker.start_load_kv(metadata)

        deadline = time.monotonic() + 10
        while sock.send.await_count < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        addrs = sorted(c.args[1] for c in mocks["mock_make_zmq"].call_args_list)
        assert addrs == ["tcp://prefill-tp0:1234", "tcp://prefill-tp1:1234"]
        for call in sock.send.await_args_list:
            heartbeat = msgspec.msgpack.decode(
                call.args[0], type=MooncakeLeaseHeartbeat
            )
            assert heartbeat.lease_transfer_ids == ["xfer-1", "xfer-2"]
        worker.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("kv_lease_duration", [30, None])
async def test_prefill_side_channel_renews_leases(kv_lease_duration):
    extra_config = (
        {} if kv_lease_duration is None else {"kv_lease_duration": kv_lease_duration}
    )
    vllm_config = _make_worker_vllm_config(
        "kv_producer", kv_connector_extra_config=extra_config
    )
    with (
        set_current_vllm_config(vllm_config),
        patch_worker_dependencies(),
        patch.object(mooncake_connector.httpx, "AsyncClient", _BootstrapClientStub),
        patch.object(mooncake_connector, "_SEND_EXPIRY_CHECK_INTERVAL_S", 60.0),
    ):
        producer = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert producer is not None

        # Allocation, then prefill end, as the scheduler reports them.
        for block_ids in ([], [[1]]):
            meta = MooncakeConnectorMetadata()
            meta.reqs_to_send = {f"p-req-{i}": (f"xfer-{i}", block_ids) for i in (1, 2)}
            before = time.perf_counter()
            await producer.record_send_reqs(meta)
        initial = kv_lease_duration or envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
        for send_meta in producer.reqs_need_send.values():
            assert before + initial <= send_meta.expire_time
            assert send_meta.expire_time <= time.perf_counter() + initial
            # Both deadlines pass.
            send_meta.expire_time = before - 1

        listener = asyncio.create_task(
            producer._mooncake_sender_listener(threading.Event())
        )
        ctx = zmq.asyncio.Context()
        dealer = ctx.socket(zmq.DEALER)
        try:
            while not producer.side_channel_port:
                await asyncio.sleep(0.01)
            dealer.connect(f"tcp://127.0.0.1:{producer.side_channel_port}")

            async def request(message) -> MooncakeXferResponse:
                await dealer.send(msgspec.msgpack.encode(message))
                reply = await asyncio.wait_for(dealer.recv(), timeout=10)
                return msgspec.msgpack.decode(reply, type=MooncakeXferResponse)

            renewal = MooncakeLeaseHeartbeat(lease_transfer_ids=["xfer-1", "xfer-9"])
            response = await request(renewal)
            if kv_lease_duration is None:
                assert response.status == MooncakeXferResponseStatus.ERROR
                expired = {"p-req-1", "p-req-2"}
            else:
                assert response.status == MooncakeXferResponseStatus.FINISH
                renewed = producer.reqs_need_send["xfer-1"].expire_time
                assert renewed >= before + kv_lease_duration * 2 / 3
                # A renewal never recreates a transfer P does not hold, and
                # never shortens a deadline.
                assert "xfer-9" not in producer.reqs_need_send
                producer.reqs_need_send["xfer-1"].expire_time = renewed + 100
                await request(renewal)
                assert producer.reqs_need_send["xfer-1"].expire_time == renewed + 100
                expired = {"p-req-2"}

            # Pulls on the same channel still reach the sender workers.
            pull = _xfer_meta(
                [_region(0x2000)], {"d-req-1": ("xfer-1", [[1]])}, remote_tp_rank=1
            )
            response = await request(pull)
            assert response.status == MooncakeXferResponseStatus.ERROR
            assert response.err_msg is not None
            assert "not paired" in response.err_msg

            producer._expire_sends()
            assert producer.get_finished()[0] == expired
        finally:
            listener.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await listener
            dealer.close(linger=0)
            ctx.term()
            producer.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_live_req", [False, True])
async def test_pull_after_expiry_fails_without_waiting(with_live_req):
    """A pull for KV that P already freed must not wait for a prefill."""
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert producer is not None
        producer.kv_caches_base_addr = [0x1000]
        producer.block_len_per_layer = [256]
        producer.kv_block_len_per_layer = [256]
        producer.registered_layer_names = ["model.layers.0.self_attn"]
        producer.registered_layer_indices = [0]
        sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()

        producer.reqs_need_send["xfer-expired"] = SendBlockMeta(
            p_req_id="p-req-expired",
            transfer_id="xfer-expired",
            local_block_ids=[[1]],
            ready=asyncio.Event(),
            expire_time=time.perf_counter() - 1,
        )
        producer._expire_sends()
        assert producer.get_finished()[0] == {"p-req-expired"}

        req_blocks = {"d-req-expired": ("xfer-expired", [[100]])}
        if with_live_req:
            live = SendBlockMeta(
                p_req_id="p-req-live",
                transfer_id="xfer-live",
                local_block_ids=[[2]],
                ready=asyncio.Event(),
                expire_time=time.perf_counter() + 100,
            )
            live.ready.set()
            producer.reqs_need_send["xfer-live"] = live
            req_blocks["d-req-live"] = ("xfer-live", [[200]])
        metadata = _xfer_meta(
            [_region(0x2000, row_offset=-1, layer_name="model.layers.0.self_attn")],
            req_blocks,
        )
        sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
        with patch.object(producer, "_send_blocks", return_value=None):
            await producer.send_kv_to_decode(b"consumer", sock, metadata)

        # No placeholder that would wait for a prefill that already ran.
        assert "xfer-expired" not in producer.reqs_need_send
        responses = [
            producer._xfer_resp_decoder.decode(c.args[0][1])
            for c in sock.send_multipart.call_args_list
        ]
        assert responses[0].err_reqs == ["d-req-expired"]
        if with_live_req:
            assert responses[0].status == MooncakeXferResponseStatus.CONTINUE
            assert len(responses) == 2
            assert responses[1].status == MooncakeXferResponseStatus.FINISH
            assert responses[1].ok_reqs == ["d-req-live"]
            assert producer.finished_sending_reqs == {"p-req-live"}
        else:
            assert responses[0].status == MooncakeXferResponseStatus.FINISH
            assert len(responses) == 1

        producer.sender_loop = sender_loop
        producer.shutdown()


# A P worker that takes one pull and never answers it.
_SILENT_PREFILL_WORKER = """
import zmq
router = zmq.Context().socket(zmq.ROUTER)
print(router.bind_to_random_port("tcp://127.0.0.1"), flush=True)
router.recv_multipart()
print("pulled", flush=True)
router.recv_multipart()
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("loss", ["killed", "frozen", "not_listening"])
async def test_pull_fails_fast_when_prefill_worker_is_lost(loss):
    """D must not hold a pull's blocks for the full timeout once P is gone."""
    prefill = subprocess.Popen(
        [sys.executable, "-c", _SILENT_PREFILL_WORKER],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert prefill.stdout is not None
    addr = f"tcp://127.0.0.1:{prefill.stdout.readline().strip()}"
    if loss == "not_listening":
        prefill.kill()
        prefill.wait()
    vllm_config = _make_worker_vllm_config("kv_consumer")
    with (
        set_current_vllm_config(vllm_config),
        patch_worker_dependencies(),
        patch.object(mooncake_connector, "make_zmq_socket", make_zmq_socket),
        patch.object(mooncake_connector, "_PULL_HEARTBEAT_IVL_MS", 100),
        patch.object(mooncake_connector, "_PULL_HEARTBEAT_TIMEOUT_MS", 500),
    ):
        worker = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert worker is not None
        worker._remote_agents = {
            "p-engine": {0: {0: addr}},
            "other-engine": {0: {0: "tcp://127.0.0.1:1"}},
        }
        metas = {
            "d-req-1": PullReqMeta(
                d_req_id="d-req-1",
                transfer_id="xfer-1",
                local_block_ids=[[1]],
                remote_engine_id="p-engine",
                remote_bootstrap_addr="http://bootstrap:33333",
                pull_tasks_count=1,
            )
        }
        pull = asyncio.create_task(worker.receive_kv_from_single_worker(addr, metas))
        try:
            if loss != "not_listening":
                await asyncio.to_thread(prefill.stdout.readline)
                os.kill(
                    prefill.pid, signal.SIGKILL if loss == "killed" else signal.SIGSTOP
                )
            # Far less than the pull's own VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60s.
            await asyncio.wait_for(pull, timeout=10)
        finally:
            prefill.kill()
            prefill.wait()
        assert worker.get_block_ids_with_load_errors() == {1}
        # Later requests for P query its bootstrap server again.
        assert list(worker._remote_agents) == ["other-engine"]
        worker.shutdown()


# Far above the 341 pulls that fit in libzmq's default 1023 sockets per
# context: each pull holds a DEALER socket and a lost-peer monitor pair.
_NUM_CONCURRENT_PULLS = 600


@pytest.mark.asyncio
async def test_many_concurrent_pulls_do_not_exhaust_zmq_sockets():
    """D must not fail pulls just because many of them wait on P at once."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    needed = 8 * _NUM_CONCURRENT_PULLS
    if hard != resource.RLIM_INFINITY and hard < needed:
        pytest.skip(f"RLIMIT_NOFILE hard limit {hard} < {needed}")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, needed), hard))
    # P takes every pull and answers none, as while its prefills are queued.
    prefill_ctx = zmq.asyncio.Context()
    router = prefill_ctx.socket(zmq.ROUTER)
    addr = f"tcp://127.0.0.1:{router.bind_to_random_port('tcp://127.0.0.1')}"
    vllm_config = _make_worker_vllm_config("kv_consumer")
    pulls: list[asyncio.Task] = []
    try:
        with (
            set_current_vllm_config(vllm_config),
            patch_worker_dependencies(),
            patch.object(mooncake_connector, "make_zmq_socket", make_zmq_socket),
        ):
            worker = MooncakeConnector(
                vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
            ).connector_worker
            assert worker is not None
            for i in range(_NUM_CONCURRENT_PULLS):
                metas = {
                    f"d-req-{i}": PullReqMeta(
                        d_req_id=f"d-req-{i}",
                        transfer_id=f"xfer-{i}",
                        local_block_ids=[[i + 1]],
                        remote_engine_id="p-engine",
                        remote_bootstrap_addr="http://bootstrap:33333",
                        pull_tasks_count=1,
                    )
                }
                pulls.append(
                    asyncio.create_task(
                        worker.receive_kv_from_single_worker(addr, metas)
                    )
                )

            async def recv_all_pulls():
                for _ in range(_NUM_CONCURRENT_PULLS):
                    await router.recv_multipart()

            # A pull that failed to open its socket never reaches P.
            await asyncio.wait_for(recv_all_pulls(), timeout=60)
            assert not any(pull.done() for pull in pulls)
            assert worker.get_block_ids_with_load_errors() == set()
            for pull in pulls:
                pull.cancel()
            await asyncio.gather(*pulls, return_exceptions=True)
            worker.shutdown()
    finally:
        for pull in pulls:
            pull.cancel()
        router.close(linger=0)
        prefill_ctx.term()
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_worker_publishes_and_clears_shared_engine():
    """A late shutdown must not drop an engine published after this worker."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_engine_registry import (  # noqa: E501
        clear_shared_transfer_engine,
        get_shared_transfer_engine,
        register_shared_transfer_engine,
    )

    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
            "mooncake_connector.torch.accelerator.current_device_index",
            return_value=0,
        ),
        mooncake_register_worker(_make_test_kv_cache_config()) as worker_reg,
    ):
        worker, _reg = worker_reg
        shared = get_shared_transfer_engine()
        assert shared is not None
        assert shared.engine is worker.transfer_backend.engine
        assert shared.hostname == "127.0.0.1"
        assert shared.rpc_port == 12345
        assert shared.protocol == "rdma"

        replacement = object()
        register_shared_transfer_engine(
            engine=replacement,
            hostname="10.0.0.2",
            rpc_port=9,
            protocol="rdma",
        )
        worker.shutdown()
        replaced = get_shared_transfer_engine()
        assert replaced is not None
        assert replaced.engine is replacement
        clear_shared_transfer_engine(replacement)
        assert get_shared_transfer_engine() is None


@pytest.mark.parametrize(
    ("layout", "separate_kv_head_groups"),
    [
        (KVCacheLayout.LBHNC, False),
        (KVCacheLayout.BLHNC, False),
        (KVCacheLayout.BHLNC, False),
        # LHBNC gives each head group its own region; the K/V split doubles the
        # head count but the registration shape is driven by the layout.
        (KVCacheLayout.LHBNC, False),
        (KVCacheLayout.LHBNC, True),
    ],
)
def test_register_kv_caches(layout: KVCacheLayout, separate_kv_head_groups: bool):
    """Tests the memory registration logic with the underlying Mooncake engine."""
    spec = AttentionSpec(
        block_size=maybe_update_block_size(16),
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
        num_head_slots=2 if separate_kv_head_groups else None,
        state_content_bytes=4 * 64 * 2 if separate_kv_head_groups else None,
    )
    layer_names = [
        "model.layers.0.self_attn",
        "model.layers.1.self_attn",
    ]
    with mooncake_register_worker(_make_test_kv_cache_config()) as (worker, reg):
        for layer_name in layer_names:
            worker._layer_specs[layer_name] = spec
        raw = torch.zeros(2 * 2 * spec.page_size_bytes, dtype=torch.int8)
        tensor1, tensor2 = dense_kv_cache_views(raw, spec, 2, 2, layout)
        kv_caches = dict(zip(layer_names, (tensor1, tensor2)))
        worker.register_kv_caches(kv_caches)

        reg.assert_called_once()
        registered_ptrs, registered_lens = reg.call_args[0]
        assert registered_ptrs == [raw.data_ptr()]
        assert registered_lens == [raw.nbytes]

        n_blocks = tensor1.shape[0] if tensor1.ndim > 1 else 1
        storage_end = raw.data_ptr() + raw.nbytes
        for base, stride, kv_len in zip(
            worker.kv_caches_base_addr,
            worker.block_len_per_layer,
            worker.kv_block_len_per_layer,
        ):
            assert base + (n_blocks - 1) * stride + kv_len <= storage_end

        # Expected shape is the layout, not a recomputation of the pack predicate.
        kind = {
            KVCacheLayout.LBHNC: "page",
            KVCacheLayout.BLHNC: "page",
            KVCacheLayout.BHLNC: "opaque",
            KVCacheLayout.LHBNC: "per_head",
        }[layout]
        if kind == "opaque":
            packed_row = raw.nbytes // n_blocks
            assert worker.kv_caches_base_addr == [raw.data_ptr()]
            assert worker.block_len_per_layer == [packed_row]
            assert worker.kv_block_len_per_layer == [packed_row]
            assert worker.registered_layer_names == [layer_names[0]]
        elif kind == "per_head":
            expected_addrs = [
                cache[:, head_idx].data_ptr()
                for cache in (tensor1, tensor2)
                for head_idx in range(cache.shape[1])
            ]
            head_block_bytes = tensor1.stride(0) * tensor1.element_size()
            assert worker.kv_caches_base_addr == expected_addrs
            assert worker.block_len_per_layer == [head_block_bytes] * len(
                expected_addrs
            )
            assert worker.kv_block_len_per_layer == [head_block_bytes] * len(
                expected_addrs
            )
            assert worker.registered_layer_names == [
                layer_name
                for layer_name in layer_names
                for _ in range(tensor1.shape[1])
            ]
        else:
            page_stride = tensor1.stride(0) * tensor1.element_size()
            assert len(worker.block_len_per_layer) == len(kv_caches)
            assert worker.block_len_per_layer == [page_stride, page_stride]
            assert worker.kv_block_len_per_layer == [spec.page_size_bytes] * 2
            assert worker.registered_layer_names == list(kv_caches)
            assert worker.registered_layer_indices == [0, 1]


def test_register_noncontiguous_packed_allows_matching_pp():
    """Same PP on both sides can still register a non-contiguous packed row.

    A remote PP mismatch is rejected at send time, once the peer PP size is
    known. Rejecting every local PP>1 layout at startup is too strict.
    """
    spec = AttentionSpec(
        block_size=maybe_update_block_size(16),
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
    )
    layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    with mooncake_register_worker(_make_test_kv_cache_config()) as (worker, _reg):
        worker.pp_size = 2
        for layer_name in layer_names:
            worker._layer_specs[layer_name] = spec
        raw = torch.zeros(2 * 2 * spec.page_size_bytes, dtype=torch.int8)
        tensor1, tensor2 = dense_kv_cache_views(raw, spec, 2, 2, KVCacheLayout.BHLNC)
        assert not tensor1[0].is_contiguous()
        worker.register_kv_caches(dict(zip(layer_names, (tensor1, tensor2))))
        assert worker.kv_caches_base_addr == [raw.data_ptr()]
        assert worker.region_row_offsets == [0]


def test_register_kv_caches_supports_mixed_mla_and_eagle_shapes():
    """Mixed MLA+Eagle caches should register by byte length, not shape."""
    with mooncake_register_worker(_make_test_kv_cache_config()) as (worker, reg):
        worker.use_mla = True
        worker.transfer_topo.is_mla = True
        block_size = maybe_update_block_size(16)
        mla_cache = torch.zeros((2, block_size, 512), dtype=torch.float16)
        eagle_cache = torch.zeros((2, block_size, 8, 64), dtype=torch.float16)
        kv_caches = {
            "model.layers.0.mla_attn": mla_cache,
            "model.layers.1.eagle_attn": eagle_cache,
        }
        worker.register_kv_caches(kv_caches)

    reg.assert_called_once()
    registered_ptrs, registered_lens = reg.call_args[0]
    assert registered_ptrs == [mla_cache.data_ptr(), eagle_cache.data_ptr()]
    assert registered_lens == [mla_cache.nbytes, eagle_cache.nbytes]
    assert worker.block_len_per_layer == [
        mla_cache.nbytes // mla_cache.shape[0],
        eagle_cache.nbytes // eagle_cache.shape[0],
    ]
    assert worker.registered_layer_names == [
        "model.layers.0.mla_attn",
        "model.layers.1.eagle_attn",
    ]
    assert worker.registered_layer_indices == [0, 1]
    assert len(worker.kv_caches_base_addr) == 2


def test_packed_and_unpacked_region_lengths_fail_homogeneous_tp_handshake():
    packed = TransferRegion(
        layer_name="model.layers.0.mla_attn",
        layer_index=0,
        base_addr=0x1000,
        block_len=2048,
        kv_block_len=2048,
        group_index=0,
    )
    unpacked = TransferRegion(
        layer_name="model.layers.0.mla_attn",
        layer_index=0,
        base_addr=0x1000,
        block_len=64,
        kv_block_len=64,
        group_index=0,
    )
    err = _validate_asymmetric_region_lengths(
        local_regions=[packed],
        remote_regions=[unpacked],
        local_tp_size=1,
        remote_tp_size=1,
        producer_cache_replicated=False,
    )
    assert err is not None
    assert "length mismatch" in err

    count_err = _validate_asymmetric_region_lengths(
        local_regions=[packed],
        remote_regions=[unpacked, unpacked],
        local_tp_size=1,
        remote_tp_size=1,
        producer_cache_replicated=False,
    )
    assert count_err is not None
    assert "region counts" in count_err


# A nonzero tail is the ROCm page padding of the shared allocation; it must not
# change the registered layout, or P and D ranks can disagree on it.
@pytest.mark.parametrize("tail", [0, 512])
@pytest.mark.parametrize(
    ("num_groups", "expected_group_index"),
    [(1, 0), (2, _SHARED_REGION_GROUP_ID)],
)
@pytest.mark.parametrize("transfer_mode", ["request", "layerwise"])
def test_register_kv_caches_shared_mla_storage(
    num_groups, expected_group_index, transfer_mode, tail
):
    """Only request mode collapses writers sharing a packed region."""
    num_blocks = 4
    packed_row = 1024
    with mooncake_register_worker(
        _make_packed_mla_kv_cache_config(num_blocks, num_groups=num_groups),
        transfer_mode=transfer_mode,
    ) as (worker, reg):
        raw = torch.zeros(num_blocks * packed_row + tail, dtype=torch.uint8)
        backing = raw[: num_blocks * packed_row].view(num_blocks, packed_row)
        caches = dict.fromkeys(
            ["model.layers.0.mla_attn", "model.layers.1.indexer"], backing
        )
        if transfer_mode == "layerwise" and num_groups == 1:
            with pytest.raises(ValueError, match="aliased cache writers"):
                worker.register_kv_caches(caches)
            return
        worker.register_kv_caches(caches)

    reg.assert_called_once()
    registered_ptrs, registered_lens = reg.call_args[0]
    assert registered_ptrs == [backing.data_ptr()]
    assert registered_lens == [backing.untyped_storage().nbytes()]
    regions = 2 if transfer_mode == "layerwise" else 1
    assert worker.kv_caches_base_addr == [backing.data_ptr()] * regions
    assert worker.block_len_per_layer == [packed_row] * regions
    assert worker.kv_block_len_per_layer == [packed_row] * regions
    assert worker.registered_layer_names == list(caches)[:regions]
    assert worker.registered_group_indices == (
        [0, 1] if transfer_mode == "layerwise" else [expected_group_index]
    )
    if transfer_mode == "request" and expected_group_index == _SHARED_REGION_GROUP_ID:
        assert worker.region_shared_groups == [(0, 1)]


def test_block_ids_for_region_flattens_shared_groups():
    ids = [[10, 11], [12]]
    assert _block_ids_for_region(ids, 0) == [10, 11]
    assert _block_ids_for_region(ids, 1) == [12]
    assert _block_ids_for_region(ids, _SHARED_REGION_GROUP_ID, (0, 1)) == [
        10,
        11,
        12,
    ]
    # A group that does not share the allocation stays out.
    assert _block_ids_for_region(
        [[10, 11], [12], [99]], _SHARED_REGION_GROUP_ID, (0, 1)
    ) == [10, 11, 12]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("group_index", "local_ids", "remote_ids", "n_blocks"),
    [
        (0, [[10, 11]], [[20, 21]], 2),
        (_SHARED_REGION_GROUP_ID, [[10, 11], [12]], [[20, 21], [22]], 3),
    ],
)
async def test_build_transfer_params_sends_packed_region_once(
    group_index, local_ids, remote_ids, n_blocks
):
    """Packed region coalesces contiguous blocks, including shared-group flatten."""
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.async_zmq_ctx = MagicMock()
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.dcp_size = 1
    worker.use_mla = True
    worker.kv_cache_config = _make_packed_mla_kv_cache_config(
        num_blocks=4, num_groups=len(local_ids)
    )
    worker._physical_blocks_per_logical_kv_block = 1
    worker.transfer_topo = SimpleNamespace(
        local_replicates_kv_cache=False,
        total_num_kv_heads=1,
    )

    block_len = 256
    shared = (0, 1) if group_index == _SHARED_REGION_GROUP_ID else ()
    local_region = _region(
        0x1000,
        block_len=block_len,
        row_offset=0,
        layer_name="model.layers.0.mla_attn",
        group_index=group_index,
        shared_group_ids=shared,
    )
    remote_region = _region(
        0xA000,
        block_len=block_len,
        row_offset=0,
        layer_name="model.layers.0.mla_attn",
        group_index=group_index,
        shared_group_ids=shared,
    )
    transfer_id = "xfer-packed"
    send_meta = SendBlockMeta(
        p_req_id="p-packed",
        transfer_id=transfer_id,
        local_block_ids=local_ids,
        ready=asyncio.Event(),
    )
    xfer_meta = _xfer_meta([remote_region], {"d-packed": (transfer_id, remote_ids)})

    (
        src_ptrs,
        dst_ptrs,
        lengths,
        err_reqs,
        err_msg,
    ) = await worker._build_transfer_params(
        ready_reqs=[("d-packed", send_meta)],
        agent_meta=xfer_meta,
        local_regions=[local_region],
        remote_regions=[remote_region],
    )

    assert err_reqs == []
    assert err_msg is None
    np.testing.assert_array_equal(src_ptrs, [0x1000 + 10 * block_len])
    np.testing.assert_array_equal(dst_ptrs, [0xA000 + 20 * block_len])
    np.testing.assert_array_equal(lengths, [n_blocks * block_len])


@pytest.mark.parametrize(
    ("src", "dst", "starts", "run_lens"),
    [
        ([], [], [], []),
        ([3, 4, 5], [7, 8, 9], [0], [3]),
        ([5, 4, 3], [9, 8, 7], [0, 1, 2], [1, 1, 1]),
        ([1, 2, 7, 8, 9], [4, 5, 6, 10, 11], [0, 2, 3], [2, 1, 2]),
    ],
)
def test_contiguous_runs(src, dst, starts, run_lens):
    """A run breaks wherever either side does not step by +1."""
    got_starts, got_lens = _contiguous_runs(
        np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)
    )
    assert got_starts.tolist() == starts
    assert got_lens.tolist() == run_lens


@pytest.mark.asyncio
@pytest.mark.parametrize("kv_block_len", [256, 128])
async def test_build_transfer_params_fragmented_block_ids(kv_block_len):
    """Fragmented ids give one copy per contiguous run per layer, in layer order.

    A kv_block_len shorter than the block row cannot be merged across blocks.
    """
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.async_zmq_ctx = MagicMock()
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.dcp_size = 1
    worker.use_mla = False
    worker.kv_cache_config = _make_test_kv_cache_config()
    worker._physical_blocks_per_logical_kv_block = 1
    worker.transfer_topo = SimpleNamespace(
        local_replicates_kv_cache=False,
        total_num_kv_heads=4,
    )

    block_len = 256
    local_regions, remote_regions = (
        [
            _region(
                base + layer * 0x10000,
                block_len=block_len,
                kv_block_len=kv_block_len,
                row_offset=0,
                layer_name=f"model.layers.{layer}.self_attn",
                layer_index=layer,
            )
            for layer in range(2)
        ]
        for base in (0x100000, 0xA00000)
    )
    transfer_id = "xfer-fragmented"
    send_meta = SendBlockMeta(
        p_req_id="p-fragmented",
        transfer_id=transfer_id,
        local_block_ids=[[3, 4, 9, 6]],
        ready=asyncio.Event(),
    )
    xfer_meta = _xfer_meta(
        remote_regions, {"d-fragmented": (transfer_id, [[7, 8, 2, 5]])}
    )

    (
        src_ptrs,
        dst_ptrs,
        lengths,
        err_reqs,
        err_msg,
    ) = await worker._build_transfer_params(
        ready_reqs=[("d-fragmented", send_meta)],
        agent_meta=xfer_meta,
        local_regions=local_regions,
        remote_regions=remote_regions,
    )

    if kv_block_len == block_len:
        local_ids, remote_ids, sizes = [3, 9, 6], [7, 2, 5], [512, 256, 256]
    else:
        local_ids, remote_ids, sizes = [3, 4, 9, 6], [7, 8, 2, 5], [128] * 4
    assert err_reqs == []
    assert err_msg is None
    np.testing.assert_array_equal(
        src_ptrs,
        [r.base_addr + b * block_len for r in local_regions for b in local_ids],
    )
    np.testing.assert_array_equal(
        dst_ptrs,
        [r.base_addr + b * block_len for r in remote_regions for b in remote_ids],
    )
    np.testing.assert_array_equal(lengths, sizes * len(local_regions))


def test_coalesce_promotes_padding_only_for_a_full_row():
    """A full-row merge includes the padding tail; a partial row does not."""
    page, row = 1024, 2560
    local = [
        _region(0, block_len=row, kv_block_len=page, row_offset=0),
        _region(page, block_len=row, kv_block_len=page, row_offset=page),
    ]
    remote = [
        _region(100, block_len=row, kv_block_len=page, row_offset=0),
        _region(100 + page, block_len=row, kv_block_len=page, row_offset=page),
    ]
    full_local, full_remote = _coalesce_contiguous_transfer_regions(
        local, remote, promote_full_row=True
    )
    assert len(full_local) == 1
    assert full_local[0].kv_block_len == full_remote[0].kv_block_len == row

    partial_local, _ = _coalesce_contiguous_transfer_regions(local, remote)
    assert partial_local[0].kv_block_len == 2 * page


def test_coalesce_spans_padding_between_pages():
    """Unpadded pages merge across the padding gap without a full-row lift."""
    row = 2560
    merged, _ = _coalesce_contiguous_transfer_regions(
        [
            _region(0, block_len=row, kv_block_len=1000),
            _region(1024, block_len=row, kv_block_len=1000),
        ],
        [
            _region(5000, block_len=row, kv_block_len=1000, row_offset=0),
            _region(6024, block_len=row, kv_block_len=1000, row_offset=1024),
        ],
    )
    assert len(merged) == 1
    assert merged[0].kv_block_len == 2024
    assert merged[0].row_offset == 0


def test_coalesce_promotes_each_group_that_starts_at_row_zero():
    """Groups overlay one row, so each row-start run is its own full-row copy."""
    page, gap, row = 1000, 1024, 4096

    def side(origin: int) -> list[TransferRegion]:
        return [
            _region(
                origin + base,
                block_len=row,
                kv_block_len=page,
                row_offset=offset,
                layer_name=f"group-{group}",
                layer_index=group,
                group_index=group,
            )
            for group, base, offset in (
                (0, 0, 0),
                (0, gap, gap),
                (1, 0, 0),
                (1, gap, gap),
            )
        ]

    merged_local, merged_remote = _coalesce_contiguous_transfer_regions(
        side(0), side(8000), promote_full_row=True
    )
    assert [region.group_index for region in merged_local] == [0, 1]
    assert [region.kv_block_len for region in merged_local] == [row, row]
    assert [region.kv_block_len for region in merged_remote] == [row, row]
    assert merged_local[1].base_addr == 0
    assert merged_remote[1].base_addr == 8000


def test_coalesce_does_not_promote_a_mid_row_run():
    """A matched PP slice that does not start at row offset 0 stays partial."""
    page, row = 1000, 4096
    merged, _ = _coalesce_contiguous_transfer_regions(
        [
            _region(
                1024, block_len=row, kv_block_len=page, row_offset=1024, layer_index=2
            ),
            _region(
                2048, block_len=row, kv_block_len=page, row_offset=2048, layer_index=2
            ),
        ],
        [
            _region(
                9000 + 1024,
                block_len=row,
                kv_block_len=page,
                row_offset=1024,
                layer_index=2,
            ),
            _region(
                9000 + 2048,
                block_len=row,
                kv_block_len=page,
                row_offset=2048,
                layer_index=2,
            ),
        ],
        promote_full_row=True,
    )
    assert len(merged) == 1
    assert merged[0].row_offset == 1024
    assert merged[0].kv_block_len == 1024 + page


def test_opaque_packed_row_is_full_stride_at_offset_zero():
    """Branch B is row-sized at offset 0. A page view at offset 0 is not."""
    assert _has_opaque_packed_row([0], [4096], [4096])
    assert not _has_opaque_packed_row([0, 1024], [1000, 1000], [4096, 4096])
    assert not _has_opaque_packed_row([], [4096], [4096])


def test_pp_mismatch_rejects_opaque_row_in_both_directions():
    """The smaller PP side can be either the producer or the consumer."""
    page_view = dict(
        remote_row_offsets=[0, 1024],
        remote_kv_block_lens=[1000, 1000],
        remote_block_lens=[4096, 4096],
    )
    opaque_row = dict(
        remote_row_offsets=[0],
        remote_kv_block_lens=[4096],
        remote_block_lens=[4096],
    )
    # P pp=2, D pp=1, local row is opaque.
    assert _pp_mismatch_hides_packed_layers(
        2, 1, local_has_opaque_row=True, **page_view
    )
    # P pp=1, D pp=2, remote row is opaque.
    assert _pp_mismatch_hides_packed_layers(
        1, 2, local_has_opaque_row=False, **opaque_row
    )
    # Matching PP still aligns by the shared first layer name.
    assert not _pp_mismatch_hides_packed_layers(
        2, 2, local_has_opaque_row=True, **opaque_row
    )
    # Hetero PP with page-contiguous views is not this rejection.
    assert not _pp_mismatch_hides_packed_layers(
        2, 1, local_has_opaque_row=False, **page_view
    )


def test_prepare_transfer_regions_reuses_success_and_error():
    """A peer layout is built once. Re-registering drops the cache."""
    worker, _, _, _ = _register_sliced_packed_mla([0, 1])
    regions = worker._get_transfer_regions(
        worker.kv_caches_base_addr,
        worker.block_len_per_layer,
        worker.kv_block_len_per_layer,
        worker.registered_layer_names,
        worker.registered_layer_indices,
        worker.registered_group_indices,
        [tuple(groups) for groups in worker.region_shared_groups],
        worker.region_row_offsets,
    )
    meta = _xfer_meta(
        regions,
        {},
        remote_hostname="peer",
        remote_port=1,
        remote_tp_size=worker.tp_size,
        remote_pp_size=worker.pp_size,
    )
    calls = 0
    original = worker._get_transfer_regions

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    worker._get_transfer_regions = counting
    prepared = worker._prepare_transfer_regions(meta)
    assert prepared[2] is None
    assert calls == 2
    assert worker._prepare_transfer_regions(meta) == prepared
    assert calls == 2

    needs_draft = msgspec.structs.replace(meta, requires_draft_context_kv=True)
    local, remote, err = worker._prepare_transfer_regions(needs_draft)
    assert not local and not remote
    assert err is not None and "Configure the same drafter on prefill" in err

    mismatch = _xfer_meta(
        [
            _region(
                0x2000,
                block_len=1024,
                row_offset=0,
                layer_name="model.layers.9.mla_attn",
                layer_index=9,
            )
        ],
        {},
        remote_hostname="peer",
        remote_port=2,
        remote_tp_size=worker.tp_size,
        remote_pp_size=worker.pp_size,
    )
    failed = worker._prepare_transfer_regions(mismatch)
    assert failed[2] is not None
    assert calls == 4
    assert worker._prepare_transfer_regions(mismatch)[2] == failed[2]
    assert calls == 4

    page = 1024
    backing = torch.zeros((4, page * 2), dtype=torch.uint8)
    kv_caches = {
        "model.layers.0.mla_attn": backing[:, :page],
        "model.layers.1.mla_attn": backing[:, page:],
    }
    worker.is_kv_consumer = True
    # The first register built a producer. Its thread patch is already gone,
    # so stay on the consumer path and return before the sender thread starts.
    with patch.object(FakeMooncakeWrapper, "batch_register_memory", return_value=0):
        worker.register_kv_caches(kv_caches)
    assert worker._prepared_transfer_regions == {}
    worker._prepare_transfer_regions(meta)
    assert calls == 6


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("token_end", "destination", "expected_source", "expected_end"),
    [
        (79, (100,), (14,), 80),
        (80, (100,), (14,), 80),
        (81, (100, 101), (14, 15), 96),
        (159, (100, 101, 102, 103, 104, 105), (14, 15, 16, 17, 18, 19), 160),
    ],
)
def test_layerwise_explicit_start_preserves_final_tail(
    token_end, destination, expected_source, expected_end
):
    mapping = _build_pending_block_slice(
        tuple(range(10, 20)),
        destination,
        token_start=64,
        token_end=token_end,
        available=token_end,
        sent=None,
        block_size=16,
        final=True,
    )
    assert mapping is not None
    assert mapping.source == expected_source
    assert mapping.destination == destination
    assert mapping.end_tokens == expected_end


@pytest.mark.cpu_test
@pytest.mark.parametrize("token_start", [None, 64])
def test_layerwise_suffix_progress_waits_for_complete_blocks(token_start):
    kwargs = dict(
        source=tuple(range(10, 20)),
        destination=(100, 101, 102, 103, 104, 105),
        token_start=token_start,
        token_end=159,
        block_size=16,
        final=False,
    )
    assert _build_pending_block_slice(**kwargs, available=79, sent=None) is None
    first = _build_pending_block_slice(**kwargs, available=80, sent=None)
    assert first is not None
    assert first.source == (14,)
    assert first.destination == (100,)
    second = _build_pending_block_slice(**kwargs, available=100, sent=first.end_tokens)
    assert second is not None
    assert second.source == (15,)
    assert second.destination == (101,)
    assert second.end_tokens == 96


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("token_start", "error"),
    [
        (-16, "outside the P handoff range"),
        (176, "outside the P handoff range"),
        (65, "must align"),
        (48, "disagrees with destination blocks"),
        (80, "disagrees with destination blocks"),
    ],
)
def test_layerwise_rejects_inconsistent_destination_start(token_start, error):
    # A different start must fail even before any new source block is ready.
    with pytest.raises(ValueError, match=error):
        _build_pending_block_slice(
            tuple(range(10, 20)),
            (100, 101, 102, 103, 104, 105),
            token_start=token_start,
            token_end=159,
            available=0,
            sent=None,
            block_size=16,
            final=False,
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("include_layout", [False, True])
def test_external_token_counts_survive_wire_roundtrip(include_layout):
    """Token ranges remain request-specific even when D omits cached layouts."""
    meta = MooncakeXferMetadata(
        remote_hostname="decoder",
        remote_port=9,
        remote_tp_size=1,
        remote_tp_rank=0,
        req_blocks={"load": ("t1", [[1, 2]]), "release": ("t2", [])},
        kv_caches_base_addr=[4096] if include_layout else [],
        block_lens=[1024] if include_layout else [],
        kv_block_lens=[1024] if include_layout else [],
        req_num_external_tokens={"load": 95, "release": 0},
    )
    payload = msgspec.msgpack.encode(meta)
    decoded = msgspec.msgpack.decode(payload, type=MooncakeXferMetadata)
    assert decoded.req_num_external_tokens == {"load": 95, "release": 0}
    assert decoded.req_blocks == meta.req_blocks

    # A peer that omits the new field leaves its counts unknown, not zero.
    legacy_payload = msgspec.msgpack.decode(payload)
    del legacy_payload["req_num_external_tokens"]
    legacy = msgspec.msgpack.decode(
        msgspec.msgpack.encode(legacy_payload), type=MooncakeXferMetadata
    )
    assert legacy.req_num_external_tokens == {}


def _short_xfer_meta(worker, layout_id: int, req_blocks: dict) -> MooncakeXferMetadata:
    return MooncakeXferMetadata(
        remote_hostname="peer",
        remote_port=9,
        remote_tp_size=worker.tp_size,
        remote_tp_rank=0,
        remote_pp_size=worker.pp_size,
        layout_id=layout_id,
        req_blocks=req_blocks,
        kv_caches_base_addr=[],
        block_lens=[],
        kv_block_lens=[],
    )


@pytest.mark.asyncio
async def test_steady_pull_omits_layout_and_unknown_id_asks_for_resend():
    """A later pull is much smaller, and an unseen layout_id is not guessed."""
    n = 146
    names = [f"model.layers.{i}.self_attn" for i in range(n)]
    req_blocks = {"d": ("xfer", [[1, 2, 3]])}
    full = MooncakeXferMetadata(
        remote_hostname="h",
        remote_port=1,
        remote_tp_size=4,
        remote_tp_rank=0,
        layout_id=1,
        req_blocks=req_blocks,
        kv_caches_base_addr=list(range(n)),
        block_lens=[4096] * n,
        kv_block_lens=[3000] * n,
        registered_layer_names=names,
        registered_layer_indices=list(range(n)),
        registered_group_indices=[i % 5 for i in range(n)],
        registered_shared_group_ids=[[] for _ in range(n)],
        registered_row_offsets=[i * 100 for i in range(n)],
    )
    steady = MooncakeXferMetadata(
        remote_hostname="h",
        remote_port=1,
        remote_tp_size=4,
        remote_tp_rank=0,
        layout_id=1,
        req_blocks=req_blocks,
        kv_caches_base_addr=[],
        block_lens=[],
        kv_block_lens=[],
    )
    encoder = msgspec.msgpack.Encoder()
    full_bytes = len(encoder.encode(full))
    steady_bytes = len(encoder.encode(steady))
    assert steady_bytes < full_bytes * 0.2

    worker, _, regions, _ = _register_sliced_packed_mla([0, 1])
    calls = 0
    original = worker._get_transfer_regions

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    worker._get_transfer_regions = counting

    def handshake(layout_id: int) -> MooncakeXferMetadata:
        return _xfer_meta(
            regions,
            req_blocks,
            remote_hostname="peer",
            remote_port=9,
            remote_tp_size=worker.tp_size,
            remote_pp_size=worker.pp_size,
            layout_id=layout_id,
        )

    prepared = worker._prepare_transfer_regions(handshake(1))
    assert prepared[2] is None
    assert calls == 2
    stored = worker._layout_by_peer[worker._peer_layout_key(handshake(1))]
    assert stored == (prepared[0], prepared[1])

    # Same layout under a new id hits the tuple cache and must still be stored.
    worker._prepare_transfer_regions(handshake(3))
    assert calls == 2
    assert worker._peer_layout_key(handshake(3)) in worker._layout_by_peer

    sock = MagicMock()
    sock.send_multipart = AsyncMock()
    await worker.send_kv_to_decode(b"d", sock, _short_xfer_meta(worker, 5, req_blocks))
    _, payload = sock.send_multipart.call_args[0][0]
    response = worker._xfer_resp_decoder.decode(payload)
    assert response.status == MooncakeXferResponseStatus.LAYOUT_MISS
    assert calls == 2


@pytest.mark.asyncio
async def test_peer_layouts_evict_least_recently_used(monkeypatch):
    """Stale layout ids are bounded, and an evicted peer is asked to resend."""
    monkeypatch.setattr(mooncake_connector, "_MAX_PEER_LAYOUTS", 2)
    worker, _, regions, _ = _register_sliced_packed_mla([0])
    req_blocks = {"d": ("xfer", [[1]])}

    def handshake(layout_id: int) -> MooncakeXferMetadata:
        return _xfer_meta(
            regions,
            req_blocks,
            remote_hostname="peer",
            remote_port=9,
            remote_tp_size=worker.tp_size,
            remote_pp_size=worker.pp_size,
            layout_id=layout_id,
        )

    worker._prepare_transfer_regions(handshake(1))
    worker._prepare_transfer_regions(handshake(3))
    assert worker._lookup_peer_layout(_short_xfer_meta(worker, 1, req_blocks))
    worker._prepare_transfer_regions(handshake(5))

    assert worker._lookup_peer_layout(_short_xfer_meta(worker, 1, req_blocks))
    assert worker._lookup_peer_layout(_short_xfer_meta(worker, 5, req_blocks))
    sock = MagicMock()
    sock.send_multipart = AsyncMock()
    await worker.send_kv_to_decode(b"d", sock, _short_xfer_meta(worker, 3, req_blocks))
    _, payload = sock.send_multipart.call_args[0][0]
    response = worker._xfer_resp_decoder.decode(payload)
    assert response.status == MooncakeXferResponseStatus.LAYOUT_MISS


class _ScriptedSock:
    def __init__(self, responses: list[bytes], sent: list[bytes]):
        self._responses = responses
        self._sent = sent

    def setsockopt(self, *_args, **_kwargs):
        return None

    async def send(self, data: bytes):
        self._sent.append(data)

    async def recv(self):
        return self._responses.pop(0)

    def get_monitor_socket(self, *_args):
        return _live_peer_monitor()

    def disable_monitor(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _single_pull() -> dict[str, PullReqMeta]:
    return {
        "d": PullReqMeta(
            d_req_id="d",
            transfer_id="t",
            local_block_ids=[[1]],
            remote_engine_id="p",
            remote_bootstrap_addr="http://bootstrap",
        )
    }


async def _pull_once(worker, addr: str, responses: list[MooncakeXferResponse]):
    sent: list[bytes] = []
    encoded = [worker._encoder.encode(response) for response in responses]
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
        "mooncake_connector.make_zmq_socket",
        return_value=_ScriptedSock(encoded, sent),
    ):
        await worker.receive_kv_from_single_worker(addr, _single_pull())
    return sent


@pytest.mark.asyncio
async def test_pull_resends_layout_when_prefill_forgot_it():
    worker, _, _, _ = _register_sliced_packed_mla([0])
    addr = "tcp://peer:1"
    worker._acked_layout_peers.add(addr)
    sent = await _pull_once(
        worker,
        addr,
        [
            MooncakeXferResponse(status=MooncakeXferResponseStatus.LAYOUT_MISS),
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                ok_reqs=["d"],
                layout_id=worker._kv_layout_id,
            ),
        ],
    )
    assert len(sent) == 2
    assert len(sent[1]) > len(sent[0])
    assert addr in worker._acked_layout_peers


@pytest.mark.asyncio
async def test_pull_keeps_layout_for_prefill_that_does_not_echo_it():
    """A prefill without layout_id support never gets a layout-less pull."""
    worker, _, _, _ = _register_sliced_packed_mla([0])
    addr = "tcp://old-peer:1"
    finish = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.FINISH, ok_reqs=["d"]
    )
    first = await _pull_once(worker, addr, [finish])
    assert addr not in worker._acked_layout_peers
    second = await _pull_once(worker, addr, [finish])
    assert len(second[0]) == len(first[0])


def test_coalesce_keeps_a_run_inside_its_starting_row():
    """The row bound is the run start, not the previous slice."""
    row = 2500
    slices = [
        _region(base, block_len=row, kv_block_len=1000) for base in (0, 1000, 2000)
    ]
    merged, _ = _coalesce_contiguous_transfer_regions(slices, slices)
    assert len(merged) == 2
    assert merged[0].kv_block_len == 2000
    assert merged[1].base_addr == 2000
    assert merged[1].kv_block_len == 1000


def _layer_name(idx: int) -> str:
    return f"model.layers.{idx}.mla_attn"


@pytest.mark.parametrize(
    ("source", "destination", "expected_source", "expected_destination"),
    [
        ([2, 3, 4], [12, 13, 14], [2, 3, 4], [12, 13, 14]),
        ([4, 3, 2], [14, 13, 12], [2, 3, 4], [12, 13, 14]),
        (
            [9, 8, 7, 20, 21, 30, 29],
            [109, 108, 107, 120, 121, 130, 129],
            [7, 8, 9, 20, 21, 29, 30],
            [107, 108, 109, 120, 121, 129, 130],
        ),
        ([6, 4, 5], [106, 104, 105], [6, 4, 5], [106, 104, 105]),
        ([3, 2, 1], [11, 12, 13], [3, 2, 1], [11, 12, 13]),
        ([1, 2, 3], [13, 12, 11], [1, 2, 3], [13, 12, 11]),
    ],
)
def test_normalize_paired_block_order(
    source, destination, expected_source, expected_destination
):
    """Normalize joint descending runs without sorting or changing block pairs."""
    original_source, original_destination = source.copy(), destination.copy()
    src, dst = _normalize_paired_block_order(source, destination)
    assert src == expected_source and dst == expected_destination
    assert source == original_source and destination == original_destination
    assert sorted(zip(src, dst)) == sorted(zip(source, destination))
    if source == expected_source and destination == expected_destination:
        assert src is source and dst is destination


def _register_sliced_packed_mla(
    layer_idxs: list[int], *, page: int = 1024, num_blocks: int = 4, vllm_config=None
):
    """Register column slices of one MLA packed row. Returns worker fields."""
    spec = MLAAttentionSpec(
        block_size=maybe_update_block_size(16),
        num_kv_heads=1,
        head_size=64,
        dtype=torch.uint8,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group([_layer_name(i) for i in layer_idxs], spec),
        ],
    )
    backing = torch.zeros((num_blocks, page * len(layer_idxs)), dtype=torch.uint8)
    kv_caches = {
        _layer_name(idx): backing[:, i * page : (i + 1) * page]
        for i, idx in enumerate(layer_idxs)
    }
    with mooncake_register_worker(
        kv_cache_config, kv_role="kv_producer", vllm_config=vllm_config
    ) as (worker, _):
        worker.register_kv_caches(kv_caches)
    regions = worker._get_transfer_regions(
        worker.kv_caches_base_addr,
        worker.block_len_per_layer,
        worker.kv_block_len_per_layer,
        worker.registered_layer_names,
        worker.registered_layer_indices,
        worker.registered_group_indices,
        row_offsets=worker.region_row_offsets,
    )
    return worker, kv_cache_config, regions, backing.data_ptr()


def test_sliced_packed_mla_registers_each_layer_view():
    """Each column of a packed MLA row stays its own view, in row order."""
    page = 1024
    layer_idxs = [0, 1]
    with mooncake_register_worker(
        KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    [_layer_name(i) for i in layer_idxs],
                    MLAAttentionSpec(
                        block_size=maybe_update_block_size(16),
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.uint8,
                    ),
                )
            ],
        ),
        kv_role="kv_producer",
    ) as (worker, reg):
        backing = torch.zeros((4, page * len(layer_idxs)), dtype=torch.uint8)
        worker.register_kv_caches(
            {
                _layer_name(idx): backing[:, i * page : (i + 1) * page]
                for i, idx in enumerate(layer_idxs)
            }
        )
    reg.assert_called_once()
    assert reg.call_args[0][0] == [backing.data_ptr()]
    assert worker.region_row_offsets == [0, page]


async def _copy_packed_slices(
    p_layers: list[int],
    d_layers: list[int],
    *,
    allow_partial: bool,
    local_ids: list[list[int]],
    remote_ids: list[list[int]],
    page: int = 1024,
):
    p_worker, p_config, p_regions, p_base = _register_sliced_packed_mla(
        p_layers, page=page
    )
    _, _, d_regions, d_base = _register_sliced_packed_mla(d_layers, page=page)
    aligned_p, aligned_d, err = _align_transfer_regions(
        p_regions, d_regions, allow_partial_layers=allow_partial
    )
    assert err is None
    coalesced_p, coalesced_d = _coalesce_contiguous_transfer_regions(
        aligned_p, aligned_d
    )
    transfer_id = "xfer-packed-slices"
    send_meta = SendBlockMeta(
        p_req_id="p-slices",
        transfer_id=transfer_id,
        local_block_ids=local_ids,
        ready=asyncio.Event(),
    )
    p_worker.kv_cache_config = p_config
    src, dst, lengths, err_reqs, err_msg = await p_worker._build_transfer_params(
        ready_reqs=[("d-slices", send_meta)],
        agent_meta=_xfer_meta(coalesced_d, {"d-slices": (transfer_id, remote_ids)}),
        local_regions=coalesced_p,
        remote_regions=coalesced_d,
    )
    return SimpleNamespace(
        p_regions=p_regions,
        d_regions=d_regions,
        coalesced_p=coalesced_p,
        coalesced_d=coalesced_d,
        p_base=p_base,
        d_base=d_base,
        src=src,
        dst=dst,
        lengths=lengths,
        err_reqs=err_reqs,
        err_msg=err_msg,
    )


@pytest.mark.asyncio
async def test_packed_hetero_pp_keeps_shared_layers():
    """P-PP4/D-PP2 copies the shared MLA span, not either side's full row."""
    page = 1024
    copied = await _copy_packed_slices(
        [2, 3],
        [0, 1, 2, 3],
        allow_partial=True,
        local_ids=[[10, 11]],
        remote_ids=[[10, 11]],
        page=page,
    )
    assert [region.layer_index for region in copied.p_regions] == [2, 3]
    assert [region.kv_block_len for region in copied.p_regions] == [page, page]
    assert copied.p_regions[0].block_len == 2 * page
    assert copied.d_regions[0].block_len == 4 * page
    assert len(copied.coalesced_p) == 1
    assert copied.coalesced_p[0].kv_block_len == 2 * page
    assert copied.coalesced_d[0].base_addr == copied.d_base + 2 * page
    assert copied.err_reqs == []
    assert copied.err_msg is None
    np.testing.assert_array_equal(copied.lengths, [2 * page, 2 * page])
    np.testing.assert_array_equal(
        copied.src,
        [
            copied.p_base + 10 * (2 * page),
            copied.p_base + 11 * (2 * page),
        ],
    )
    np.testing.assert_array_equal(
        copied.dst,
        [
            copied.d_base + 2 * page + 10 * (4 * page),
            copied.d_base + 2 * page + 11 * (4 * page),
        ],
    )


@pytest.mark.asyncio
async def test_packed_matching_layers_coalesce_to_one_copy():
    """Identical packed layer sets still emit one copy for contiguous blocks."""
    page = 1024
    copied = await _copy_packed_slices(
        [0, 1],
        [0, 1],
        allow_partial=False,
        local_ids=[[10, 11]],
        remote_ids=[[20, 21]],
        page=page,
    )
    assert copied.err_reqs == []
    assert copied.err_msg is None
    assert len(copied.coalesced_p) == 1
    assert copied.coalesced_p[0].kv_block_len == copied.coalesced_p[0].block_len
    block_len = 2 * page
    np.testing.assert_array_equal(copied.src, [copied.p_base + 10 * block_len])
    np.testing.assert_array_equal(copied.dst, [copied.d_base + 20 * block_len])
    np.testing.assert_array_equal(copied.lengths, [2 * block_len])


@pytest.mark.asyncio
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
    "mooncake_connector.TransferEngine",
    FakeMooncakeWrapper,
)
@pytest.mark.parametrize("d_tp_size", [1, 4], ids=["p_tp2_d_tp1", "p_tp2_d_tp4"])
async def test_kv_producer_heterogeneous_tp(monkeypatch, d_tp_size):
    """Tests heterogeneous TP support in the producer transfer path.

    Verifies correct pointer and offset calculation when producer TP=2
    sends to consumer with TP=1 (P>D) or TP=4 (P<D).

    Parametrized cases:
    - P TP=2 > D TP=1: one D rank receives; dst_offset based on P rank
    - P TP=2 < D TP=4: two D ranks receive; src_offset based on D rank
    """
    P_TP_SIZE = 2
    P_TP_RANK = 0
    LOCAL_BLOCK_LEN = 4096

    local_block_len = LOCAL_BLOCK_LEN
    remote_block_len = LOCAL_BLOCK_LEN * P_TP_SIZE // d_tp_size

    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = _make_worker_vllm_config("kv_producer")

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        prefill_connector = MooncakeConnector(
            vllm_config,
            KVConnectorRole.WORKER,
            _make_test_kv_cache_config(),
        )
        prefill_worker = prefill_connector.connector_worker
        assert prefill_worker is not None

        # Override TP rank/size to simulate P TP=2
        prefill_worker.tp_rank = P_TP_RANK
        prefill_worker.tp_size = P_TP_SIZE
        prefill_worker._tp_size[prefill_worker.engine_id] = P_TP_SIZE
        prefill_worker.transfer_topo.tp_rank = P_TP_RANK
        prefill_worker.transfer_topo.tp_size = P_TP_SIZE

        prefill_worker.kv_caches_base_addr = [0x1000]
        prefill_worker.block_len_per_layer = [local_block_len]
        prefill_worker.kv_block_len_per_layer = [local_block_len]
        prefill_worker.registered_layer_names = ["model.layers.0.self_attn"]
        prefill_worker.registered_layer_indices = [0]

        origin_sender_loop = prefill_worker.sender_loop
        prefill_worker.sender_loop = asyncio.get_event_loop()

        transfer_id = "xfer-hetero-1"
        local_block_ids = [[10, 11]]
        send_meta = SendBlockMeta(
            p_req_id="p-req-h1",
            transfer_id=transfer_id,
            local_block_ids=local_block_ids,
            ready=asyncio.Event(),
        )
        prefill_worker.reqs_need_send[transfer_id] = send_meta
        send_meta.ready.set()

        # Compute target D ranks using the production code path
        target_d_ranks = prefill_worker.transfer_topo.handshake_target_ranks(d_tp_size)

        mock_socket = AsyncMock(spec=zmq.asyncio.Socket)
        mock_socket.send_multipart = AsyncMock()
        identity = b"consumer-hetero"

        # Assign different remote block IDs per D rank (nested per-group)
        d_rank_remote_blocks = {
            rank: [[20 + i * 10, 21 + i * 10]] for i, rank in enumerate(target_d_ranks)
        }

        with patch.object(
            prefill_worker, "_send_blocks", return_value=None
        ) as mock_send_blocks:
            for d_rank in target_d_ranks:
                remote_block_ids = d_rank_remote_blocks[d_rank]
                xfer_meta = _xfer_meta(
                    [
                        _region(
                            0x2000,
                            block_len=remote_block_len,
                            row_offset=-1,
                            layer_name="model.layers.0.self_attn",
                            layer_index=0,
                        )
                    ],
                    {
                        f"d-req-h1-r{d_rank}": (
                            transfer_id,
                            remote_block_ids,
                        )
                    },
                    remote_tp_size=d_tp_size,
                    remote_tp_rank=d_rank,
                )

                mock_send_blocks.reset_mock()
                mock_socket.send_multipart.reset_mock()

                await prefill_worker.send_kv_to_decode(identity, mock_socket, xfer_meta)

                # Verify _send_blocks was called
                mock_send_blocks.assert_called_once()
                call_args = mock_send_blocks.call_args[0]
                src_ptrs = call_args[1]
                dst_ptrs = call_args[2]
                lengths = call_args[3]

                # Flatten nested per-group block IDs for assertions
                flat_local = [b for g in local_block_ids for b in g]
                flat_remote = [b for g in remote_block_ids for b in g]
                num_blocks = len(flat_local)

                assert len(src_ptrs) == num_blocks
                assert len(dst_ptrs) == num_blocks
                assert len(lengths) == num_blocks

                if d_tp_size <= P_TP_SIZE:
                    tp_ratio = P_TP_SIZE // d_tp_size
                    expected_src_off = 0
                    expected_dst_off = (P_TP_RANK % tp_ratio) * local_block_len
                    expected_xfer_len = local_block_len
                else:
                    ratio_abs = d_tp_size // P_TP_SIZE
                    expected_src_off = (d_rank % ratio_abs) * remote_block_len
                    expected_dst_off = 0
                    expected_xfer_len = remote_block_len

                local_region_base = 0x1000
                remote_region_base = 0x2000
                for blk_idx, (lblk, rblk) in enumerate(zip(flat_local, flat_remote)):
                    assert src_ptrs[blk_idx] == (
                        local_region_base + lblk * local_block_len + expected_src_off
                    )
                    assert dst_ptrs[blk_idx] == (
                        remote_region_base + rblk * remote_block_len + expected_dst_off
                    )
                    assert lengths[blk_idx] == expected_xfer_len

                # Verify successful response sent back to consumer
                mock_socket.send_multipart.assert_called_once()
                _, sent_payload = mock_socket.send_multipart.call_args[0][0]
                response = prefill_worker._xfer_resp_decoder.decode(sent_payload)
                assert response.status == MooncakeXferResponseStatus.FINISH
                assert response.ok_reqs == [f"d-req-h1-r{d_rank}"]

        # After serving all D ranks, the request should be complete
        assert transfer_id not in prefill_worker.reqs_need_send
        assert "p-req-h1" in prefill_worker.finished_sending_reqs

        prefill_worker.sender_loop = origin_sender_loop
        prefill_worker.shutdown()


def test_sleep_unregisters_and_restores_kv_caches():
    spec = AttentionSpec(
        block_size=maybe_update_block_size(16),
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
    )
    layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    with mooncake_register_worker(_make_test_kv_cache_config()) as (worker, reg):
        for layer_name in layer_names:
            worker._layer_specs[layer_name] = spec
        raw = torch.zeros(2 * 2 * spec.page_size_bytes, dtype=torch.int8)
        views = dense_kv_cache_views(raw, spec, 2, 2, KVCacheLayout.LBHNC)
        worker.register_kv_caches(dict(zip(layer_names, views)))
        reg.reset_mock()
        with patch.object(
            FakeMooncakeWrapper, "batch_unregister_memory", return_value=0
        ) as unreg:
            worker.unregister_kv_caches()
            worker.unregister_kv_caches()
        unreg.assert_called_once_with([raw.data_ptr()])
        worker.restore_kv_caches()
        worker.restore_kv_caches()
        reg.assert_called_once_with([raw.data_ptr()], [raw.nbytes])


@pytest.mark.parametrize(
    ("d_tp_rank", "d_tp_size", "d_dcp_size", "p_tp_size", "p_dcp_size", "expected"),
    [
        (0, 1, 1, 8, 8, list(range(8))),
        (0, 8, 8, 1, 1, [0]),
        (7, 8, 8, 1, 1, [0]),
        (0, 4, 4, 8, 8, [0, 4]),
        (3, 4, 4, 8, 8, [3, 7]),
        (0, 8, 8, 4, 4, [0]),
        (7, 8, 8, 4, 4, [3]),
        (0, 1, 1, 16, 16, list(range(16))),
        (15, 16, 16, 1, 1, [0]),
    ],
)
@pytest.mark.cpu_test
def test_get_prefill_ranks_for_decode_mla_cases(
    d_tp_rank: int,
    d_tp_size: int,
    d_dcp_size: int,
    p_tp_size: int,
    p_dcp_size: int,
    expected: list[int],
):
    assert (
        _get_prefill_ranks_for_decode(
            d_tp_rank=d_tp_rank,
            d_tp_size=d_tp_size,
            d_dcp_size=d_dcp_size,
            p_tp_size=p_tp_size,
            p_dcp_size=p_dcp_size,
        )
        == expected
    )


def test_process_pulling_result_waits_for_all_dcp_acks():
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.finished_recving_reqs = set()
    pull_meta = PullReqMeta(
        d_req_id="d-req-dcp-acks",
        transfer_id="xfer-dcp-acks",
        local_block_ids=[[0]],
        remote_engine_id="p-engine",
        remote_bootstrap_addr="http://bootstrap:33333",
        pull_tasks_count=2,
    )
    pull_metas = {pull_meta.d_req_id: pull_meta}

    response = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.CONTINUE,
        ok_reqs=[pull_meta.d_req_id],
    )
    worker.process_pulling_result(response, dict(pull_metas))
    assert pull_meta.pull_tasks_count == 1
    assert pull_meta.d_req_id not in worker.finished_recving_reqs

    response = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.FINISH,
        ok_reqs=[pull_meta.d_req_id],
    )
    worker.process_pulling_result(response, dict(pull_metas))
    assert pull_meta.pull_tasks_count == 0
    assert pull_meta.d_req_id in worker.finished_recving_reqs


@pytest.mark.asyncio
@pytest.mark.parametrize("p_dcp,d_rank,expected", [(2, 1, [1]), (4, 0, [0, 2])])
async def test_bootstrap_selects_remote_dcp_peer_ranks(
    mla_config, p_dcp, d_rank, expected
):
    """Bootstrap DCP metadata selects all producers owning a decoder shard."""
    config = replace(
        mla_config,
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnector", kv_role="kv_consumer"
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            decode_context_parallel_size=2,
            cp_kv_cache_interleave_size=16,
        ),
    )
    with mooncake_register_worker(
        _make_packed_mla_kv_cache_config(32),
        vllm_config=config,
        tp_size=2,
        tp_rank=d_rank,
    ) as (worker, _):
        bootstrap = _BootstrapClientStub(
            {
                "0": {
                    "engine_id": "p-engine",
                    "dcp_size": p_dcp,
                    "worker_addr": {
                        str(rank): {"0": f"tcp://producer-tp{rank}:1234"}
                        for rank in range(p_dcp)
                    },
                }
            }
        )
        with patch.object(
            mooncake_connector.httpx, "AsyncClient", return_value=bootstrap
        ):
            await worker._query_bootstrap("http://bootstrap:33333")
        assert worker._select_remote_workers("p-engine") == {
            rank: [0] for rank in expected
        }


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "p_tp,p_dcp,d_tp,d_dcp", [(4, 2, 2, 2), (4, 4, 6, 6), (4, 0, 4, 4)]
)
def test_dcp_routing_rejects_unsupported_topologies(p_tp, p_dcp, d_tp, d_dcp):
    with pytest.raises(ValueError):
        _get_prefill_ranks_for_decode(0, d_tp, d_dcp, p_tp, p_dcp)


@pytest.mark.cpu_test
@pytest.mark.parametrize("p_dcp,d_dcp", [(1, 4), (4, 1), (2, 4), (4, 2), (4, 4)])
@pytest.mark.parametrize("prefix_blocks", [0, 1, 3])
@pytest.mark.parametrize("tail_blocks", [1, 3, 4, 5])
def test_dcp_block_mapping_reconstructs_global_sequence(
    p_dcp, d_dcp, prefix_blocks, tail_blocks
):
    """Each requested logical block arrives once, including prefix hits and tails."""
    start = prefix_blocks * d_dcp
    stop = start + tail_blocks
    for d_rank in range(d_dcp):
        wanted = list(range(start + d_rank, stop, d_dcp))
        # Non-contiguous cache IDs must not influence logical ownership.
        d_ids = [100 + 3 * i for i in range(len(wanted))]
        received = {}
        for p_rank in range(p_dcp):
            positions = list(range(p_rank, stop, p_dcp))
            p_ids = [200 + 7 * i for i in range(len(positions))]
            src, dst = _filter_dcp_block_ids(
                p_ids, d_ids, p_rank, p_dcp, d_rank, d_dcp, start * 16, 16
            )
            for source, destination in zip(src, dst):
                assert destination not in received
                received[destination] = positions[p_ids.index(source)]
        assert received == dict(zip(d_ids, wanted))


@pytest.mark.cpu_test
@pytest.mark.parametrize("tokens", [-16, 1, 15, 17])
def test_dcp_block_mapping_rejects_partial_prefix_block(tokens):
    with pytest.raises(ValueError, match="physical block boundary"):
        _filter_dcp_block_ids([10], [20], 0, 1, 0, 2, tokens, 16)


@pytest.mark.cpu_test
@pytest.mark.parametrize("include_layout", [False, True])
def test_dcp_metadata_roundtrip_preserves_prefix_and_layout_id(include_layout):
    meta = MooncakeXferMetadata(
        remote_hostname="decoder",
        remote_port=1234,
        remote_tp_size=4,
        remote_tp_rank=1,
        req_blocks={"request": ("transfer", [[7, 9]])},
        kv_caches_base_addr=[4096] if include_layout else [],
        block_lens=[256] if include_layout else [],
        kv_block_lens=[256] if include_layout else [],
        layout_id=42,
        remote_pp_size=2,
        remote_pp_rank=1,
        remote_dcp_size=4,
        remote_interleave_size=16,
        remote_group_block_sizes=[16, 8],
        remote_group_dcp_sharded=[True, False],
        req_num_computed_tokens={"request": 64},
    )
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(meta), type=MooncakeXferMetadata
    )
    assert decoded == meta
    assert decoded.req_blocks["request"] == ("transfer", [[7, 9]])
    assert decoded.req_num_computed_tokens["request"] == 64
    assert decoded.remote_group_block_sizes == [16, 8]
    assert decoded.remote_interleave_size == 16
    assert decoded.remote_group_dcp_sharded == [True, False]


@pytest.mark.cpu_test
def test_mooncake_metadata_accepts_existing_non_dcp_wire_format():
    payload = dict(
        remote_hostname="decoder",
        remote_port=1234,
        remote_tp_size=1,
        remote_tp_rank=0,
        req_blocks={"request": ("transfer", [[7, 9]])},
        kv_caches_base_addr=[4096],
        block_lens=[256],
        kv_block_lens=[256],
    )
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(payload), type=MooncakeXferMetadata
    )
    assert decoded.req_blocks["request"] == ("transfer", [[7, 9]])
    assert decoded.req_num_computed_tokens == {}
    assert decoded.remote_dcp_size == 1
    assert decoded.remote_pp_rank == 0
    assert decoded.remote_group_block_sizes == []
    assert decoded.remote_group_dcp_sharded == []


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "block_sizes,sharded,dcp_size,interleave",
    [
        ((16, 8, 16), (True, False, True), 4, 16),
        ((8, 32), (False, False), 4, 16),
        ((16, 32), (True, True), 1, 1),
        ((), (), 4, 16),
    ],
)
def test_dcp_group_sizes_respect_sequence_sharding(
    block_sizes, sharded, dcp_size, interleave
):
    assert (
        _validate_dcp_group_block_sizes(block_sizes, sharded, dcp_size, interleave)
        is None
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("block_size", [8, 32])
def test_dcp_group_sizes_reject_non_block_aligned_sharding(block_size):
    with pytest.raises(ValueError, match="transfer group 1 requires"):
        _validate_dcp_group_block_sizes((8, block_size), (False, True), 4, 16)


@pytest.mark.cpu_test
def test_dcp_group_sizes_reject_incomplete_group_metadata():
    with pytest.raises(ValueError, match="metadata lengths must match"):
        _validate_dcp_group_block_sizes((16, 16), (True,), 4, 16)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "sharded,expected",
    [
        ((True, False, True), {1: (0, 2), 2: (1,), 3: (0, 1, 2)}),
        ((True, True), {1: (0, 1), 3: (0, 1)}),
        ((False, False), {2: (0, 1), 3: (0, 1)}),
        ((), {2: (), 3: ()}),
    ],
)
def test_dcp_peer_groups_union_preserves_each_group(sharded, expected):
    assert (
        _get_prefill_rank_groups(
            d_tp_rank=1,
            d_tp_size=2,
            d_dcp_size=2,
            p_tp_size=4,
            p_dcp_size=4,
            group_dcp_sharded=sharded,
            non_dcp_ranks=[2, 3],
        )
        == expected
    )


@pytest.mark.cpu_test
def test_dcp_peer_groups_keep_completion_only_producer_replicas():
    assert _get_prefill_rank_groups(
        d_tp_rank=1,
        d_tp_size=4,
        d_dcp_size=4,
        p_tp_size=4,
        p_dcp_size=1,
        group_dcp_sharded=(True, False),
        non_dcp_ranks=[1],
    ) == {0: (0,), 1: (0, 1), 2: (0,), 3: (0,)}


@pytest.mark.cpu_test
def test_dcp_peer_groups_preserve_legacy_routing_when_dcp_disabled():
    assert _get_prefill_rank_groups(
        d_tp_rank=1,
        d_tp_size=2,
        d_dcp_size=1,
        p_tp_size=4,
        p_dcp_size=1,
        group_dcp_sharded=(True, False),
        non_dcp_ranks=[2, 3],
    ) == {2: (0, 1), 3: (0, 1)}


@pytest.mark.cpu_test
def test_dcp_peer_groups_reject_unsupported_sharded_topology():
    with pytest.raises(ValueError, match="must be 1 or TP size"):
        _get_prefill_rank_groups(
            d_tp_rank=0,
            d_tp_size=4,
            d_dcp_size=4,
            p_tp_size=4,
            p_dcp_size=2,
            group_dcp_sharded=(False, True),
            non_dcp_ranks=[0],
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("flags", [(), (True,), (False,), (True, False)])
@pytest.mark.parametrize(
    "p_tp,p_dcp,d_tp,d_dcp",
    [(4, 1, 4, 4), (4, 4, 4, 1), (4, 4, 2, 2), (2, 2, 4, 4), (4, 1, 2, 1)],
)
def test_dcp_producer_group_union_matches_actual_consumer_peers(
    flags, p_tp, p_dcp, d_tp, d_dcp
):
    def legacy_peers(rank, local_tp, remote_tp):
        if local_tp >= remote_tp:
            return [rank // (local_tp // remote_tp)]
        ratio = remote_tp // local_tp
        return list(range(rank * ratio, (rank + 1) * ratio))

    incoming = {p: [] for p in range(p_tp)}
    for d in range(d_tp):
        peers = _get_prefill_rank_groups(
            d_tp_rank=d,
            d_tp_size=d_tp,
            d_dcp_size=d_dcp,
            p_tp_size=p_tp,
            p_dcp_size=p_dcp,
            group_dcp_sharded=flags,
            non_dcp_ranks=legacy_peers(d, d_tp, p_tp),
        )
        for p in peers:
            incoming[p].append(d)
    assert all(incoming.values()), "Every producer must receive a completion ACK"
    for p, expected in incoming.items():
        assert (
            _get_decode_ranks_for_prefill(
                p,
                p_tp,
                p_dcp,
                d_tp,
                d_dcp,
                group_dcp_sharded=flags,
                non_dcp_ranks=legacy_peers(p, p_tp, d_tp),
            )
            == expected
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("unsharded_arrival", range(5))
def test_dcp_pp_completion_waits_for_four_sharded_and_one_replicated_pull(
    unsharded_arrival,
):
    send = SendBlockMeta("p", "transfer", [[1]], asyncio.Event())
    counts = [
        len(
            _get_decode_ranks_for_prefill(
                0, 4, 1, 4, 4, group_dcp_sharded=flags, non_dcp_ranks=[0]
            )
        )
        for flags in ((True,), (False,))
    ]
    assert counts == [4, 1]
    stages = [0] * unsharded_arrival + [1] + [0] * (4 - unsharded_arrival)
    for index, stage in enumerate(stages):
        send.update_need_send(counts[stage], pp_count=2, pp_rank=stage)
        assert send.mark_sent() is (index == 4)
    assert send.need_send == send.sent == 5


@pytest.mark.cpu_test
@pytest.mark.parametrize("stage,count", [(0, 4), (1, 1)])
def test_dcp_pp_completion_keeps_blocks_until_other_stage_appears(stage, count):
    send = SendBlockMeta("p", "transfer", [[1]], asyncio.Event())
    for _ in range(count):
        send.update_need_send(count, pp_count=2, pp_rank=stage)
        assert not send.mark_sent()
    assert send.need_send == 0


@pytest.mark.cpu_test
def test_dcp_pp_completion_does_not_count_failed_transfer():
    send = SendBlockMeta("p", "transfer", [[1]], asyncio.Event())
    send.update_need_send(4, pp_count=2, pp_rank=0)
    send.update_need_send(1, pp_count=2, pp_rank=1)
    # Only successful transfers call mark_sent in send_kv_to_decode.
    for _ in range(4):
        assert not send.mark_sent()
    assert send.sent == 4 < send.need_send


@pytest.mark.cpu_test
def test_send_completion_preserves_legacy_pp_fanout():
    send = SendBlockMeta("p", "transfer", [[1]], asyncio.Event())
    send.update_need_send(2, pp_count=3)
    assert send.need_send == 6
    assert [send.mark_sent() for _ in range(6)] == [False] * 5 + [True]


@pytest.mark.cpu_test
def test_dcp_pp_completion_rejects_inconsistent_stage_fanout():
    send = SendBlockMeta("p", "transfer", [[1]], asyncio.Event())
    send.update_need_send(4, pp_count=2, pp_rank=0)
    with pytest.raises(ValueError, match="fanout changed"):
        send.update_need_send(1, pp_count=2, pp_rank=0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("invalid_field", "expected_error"),
    [
        ("negative_prefix", "physical block boundary"),
        ("partial_prefix", "physical block boundary"),
        ("block_size", "group block sizes"),
        ("kernel_block_size", "kernel block sizes"),
        ("sharding", "DCP sharding"),
    ],
)
async def test_dcp_transfer_rejects_invalid_pull_before_building_descriptors(
    mla_config, invalid_field, expected_error
):
    worker, config, regions, _ = _register_sliced_packed_mla(
        [0], vllm_config=mla_config
    )
    block_size = config.transfer_groups[0].block_size
    overrides = dict(
        remote_tp_size=2,
        remote_dcp_size=2,
        kernel_block_size=worker.block_size,
        remote_group_block_sizes=[block_size],
        remote_group_dcp_sharded=[True],
        req_num_computed_tokens={"d-req": 0},
    )
    if invalid_field == "negative_prefix":
        overrides["req_num_computed_tokens"] = {"d-req": -1}
    elif invalid_field == "partial_prefix":
        overrides["req_num_computed_tokens"] = {"d-req": 1}
    elif invalid_field == "block_size":
        overrides["remote_group_block_sizes"] = [block_size * 2]
    elif invalid_field == "kernel_block_size":
        overrides["kernel_block_size"] = worker.block_size * 2
    elif invalid_field == "sharding":
        overrides["remote_group_dcp_sharded"] = [False]
    meta = _xfer_meta(regions, {"d-req": ("xfer", [[0]])}, **overrides)
    send_meta = SendBlockMeta(
        p_req_id="p-req",
        transfer_id="xfer",
        local_block_ids=[[0, 1]],
        ready=asyncio.Event(),
    )
    src, dst, lengths, failed, error = await worker._build_transfer_params(
        [("d-req", send_meta)], meta, regions, regions
    )
    assert src.size == dst.size == lengths.size == 0
    assert failed == ["d-req"]
    assert expected_error in error


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "p_tp,p_dcp,d_tp,d_dcp",
    [
        (4, 1, 4, 4),
        (4, 4, 4, 1),
        (4, 4, 2, 2),
        (2, 2, 4, 4),
        (1, 1, 4, 4),
        (4, 4, 1, 1),
        (4, 1, 2, 1),
    ],
)
@pytest.mark.parametrize("prefix_blocks", [0, 1, 3])
@pytest.mark.parametrize("flags", [(True, True), (True, False), (False, True)])
def test_mla_dcp_group_payload_arrives_once(
    p_tp, p_dcp, d_tp, d_dcp, prefix_blocks, flags
):
    """Compose routing, block ownership and sender planning; copy actual bytes.

    The two payload widths represent latent KV and a separate DSA index cache.
    This exercises descriptor mathematics, not a running Mooncake worker.
    """

    def payload(group, position, width):
        return bytes((group * 61 + position * 7 + j) % 256 for j in range(width))

    stop = 11
    for d_rank in range(d_tp):
        if d_tp >= p_tp:
            legacy_peers = [d_rank // (d_tp // p_tp)]
        else:
            ratio = p_tp // d_tp
            legacy_peers = list(range(d_rank * ratio, (d_rank + 1) * ratio))
        peers = _get_prefill_rank_groups(
            d_tp_rank=d_rank,
            d_tp_size=d_tp,
            d_dcp_size=d_dcp,
            p_tp_size=p_tp,
            p_dcp_size=p_dcp,
            group_dcp_sharded=flags,
            non_dcp_ranks=legacy_peers,
        )
        for group, sharded in enumerate(flags):
            p_size, d_size = (p_dcp, d_dcp) if sharded else (1, 1)
            first = prefix_blocks + (d_rank % d_size - prefix_blocks) % d_size
            wanted = list(range(first, stop, d_size))
            d_ids = [3 * i + 2 for i in range(len(wanted))]
            width = (64, 32)[group]
            destination = bytearray((max(d_ids, default=0) + 1) * width)
            writes = dict.fromkeys(d_ids, 0)
            expected = {
                block: payload(group, pos, width) for block, pos in zip(d_ids, wanted)
            }
            for p_rank, groups in peers.items():
                if group not in groups:
                    continue
                positions = list(range(p_rank % p_size, stop, p_size))
                p_ids = [2 * i + 1 for i in range(len(positions))]
                source = bytearray((max(p_ids, default=0) + 1) * width)
                for block, pos in zip(p_ids, positions):
                    source[block * width : (block + 1) * width] = payload(
                        group, pos, width
                    )
                if sharded and (p_dcp > 1 or d_dcp > 1):
                    local_ids, remote_ids = _filter_dcp_block_ids(
                        p_ids,
                        d_ids,
                        p_rank % p_size,
                        p_size,
                        d_rank % d_size,
                        d_size,
                        prefix_blocks * 16,
                        16,
                    )
                else:
                    local_ids, remote_ids = (p_ids[-len(d_ids) :], d_ids)
                send, src_offset, dst_offset, length = _compute_sender_transfer_plan(
                    p_rank,
                    p_tp,
                    d_rank,
                    d_tp,
                    width,
                    width,
                    True,
                    local_dcp_size=p_size,
                    remote_dcp_size=d_size,
                )
                if not send:
                    continue
                for src, dst in zip(local_ids, remote_ids):
                    src_addr, dst_addr = (
                        src * width + src_offset,
                        dst * width + dst_offset,
                    )
                    destination[dst_addr : dst_addr + length] = source[
                        src_addr : src_addr + length
                    ]
                    writes[dst] += 1
            assert writes == dict.fromkeys(d_ids, 1)
            for block in d_ids:
                assert (
                    destination[block * width : (block + 1) * width] == expected[block]
                )
