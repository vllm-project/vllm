# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import errno
import operator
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

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from vllm import envs
from vllm.config import CUDAGraphMode, KVTransferConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import (
    kv_connector_may_load_foreign_kv,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector,
    mooncake_pull_connector,
    mooncake_utils,
    transfer_engine_registry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    ConfigMarker,
    ConfigSource,
    PeermemEnvObservation,
    begin_worker_config,
    resolve_connector_config,
    resolve_worker_config,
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
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.factory import (
    resolve_transfer_engine_with_sources,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.tent import (
    DEFAULT_TRANSFER_TIMEOUT_S,
)
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    KVCacheTensor,
    KVCacheViews,
    MLAAttentionSpec,
)
from vllm.v1.request import RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache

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


def _allocate_kv_caches(
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int = 2,
    layout: KVCacheLayout = KVCacheLayout.LBHNC,
    kernel_block_sizes: list[int] | None = None,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> tuple[KVCacheConfig, KVCacheViews]:
    """Place `kv_cache_groups` as the engine core does and allocate them on the
    CPU as a worker does."""
    vllm_config = _make_worker_vllm_config("kv_consumer")
    vllm_config.cache_config.kv_cache_layout = layout.name
    kv_cache_config = get_kv_cache_config_from_groups(
        vllm_config, kv_cache_groups, num_blocks
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config, torch.device("cpu"), layout, kernel_block_sizes, allocate
    )
    return kv_cache_config, kv_caches


def _make_worker_vllm_config(
    kv_role: str, kv_connector_extra_config: dict | None = None
):
    return create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role=kv_role,
        block_size=maybe_update_block_size(16),
        kv_connector_extra_config=kv_connector_extra_config,
    )


def _make_two_attention_group_kv_cache_config() -> KVCacheConfig:
    spec = AttentionSpec(
        block_size=maybe_update_block_size(16),
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
    )
    layer_groups = [["model.layers.0.self_attn"], ["model.layers.1.self_attn"]]
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=spec.page_size_bytes * 4,
                layers=layers,
                layer_stride=spec.page_size_bytes * 4,
                block_stride=spec.page_size_bytes,
            )
            for layers in layer_groups
        ],
        kv_cache_groups=[make_kv_cache_group(layers, spec) for layers in layer_groups],
    )


def _make_compressed_kv_cache_config() -> KVCacheConfig:
    spec = MLAAttentionSpec(
        block_size=384,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        tokens_per_state=8,
    )
    page = spec.page_size_bytes
    layer = "model.layers.0.summary"
    return KVCacheConfig(
        2,
        [KVCacheTensor(2 * page, [layer], layer_stride=2 * page, block_stride=page)],
        [make_kv_cache_group([layer], spec)],
    )


def _make_packed_mla_kv_cache_config(
    num_blocks: int, *, num_groups: int = 1
) -> KVCacheConfig:
    spec = MLAAttentionSpec(
        block_size=maybe_update_block_size(16),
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
    _attach_test_worker_config(worker)
    worker.async_zmq_ctx = MagicMock()
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.use_mla = False
    worker.kv_cache_config = _make_test_kv_cache_config()
    worker._physical_blocks_per_logical_kv_block = [1]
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
        port = server.port % 65535 + 1 if external else server.port
        monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", str(port))
        address = f"127.0.0.1:{server.port}" if external else None
        worker = _make_register_worker_stub(address)
        # Retries must keep using the worker's original endpoint and timeout.
        monkeypatch.setenv("VLLM_MOONCAKE_CONNECTOR_TIMEOUT", "invalid")
        monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", "invalid")
        if external:
            assert not should_launch_bootstrap_server(
                worker.vllm_config.parallel_config, external_address=address
            )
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
        assert data["0"]["worker_addr"]["0"]["0"] == "tcp://1.1.1.1:1111"
        assert data["0"]["worker_addr"]["0"]["1"] == "tcp://2.2.2.2:2222"

    # Re-registering the identical payload is idempotent.
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{base_url}/register", json=payload1)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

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
    pcp_size: int = 1,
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
            prefill_context_parallel_size=pcp_size,
            local_engines_only=local_engines_only,
            data_parallel_rank_local=data_parallel_rank_local,
            data_parallel_index=data_parallel_index,
            nnodes_within_dp=nnodes_within_dp,
            master_addr="model-parallel-master",
            data_parallel_master_ip="data-parallel-master",
        ),
    )


def _make_register_worker_stub(address=None):
    config = _make_bootstrap_vllm_config(bootstrap_server_address=address)
    config.parallel_config.data_parallel_master_ip = "127.0.0.1"
    worker = SimpleNamespace(
        vllm_config=config,
        hostname="127.0.0.1",
        side_channel_port=1234,
        engine_id="eng-1",
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
    )
    _attach_test_worker_config(
        worker, extra=config.kv_transfer_config.kv_connector_extra_config
    )
    return worker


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
@pytest.mark.parametrize("pcp_size,pcp_rank", [(1, 0), (2, 0), (2, 1)])
def test_should_launch_bootstrap_server_selects_single_owner(
    tp_rank: int,
    pp_rank: int,
    local_engines_only: bool,
    data_parallel_rank_local: int,
    data_parallel_index: int,
    expected: bool,
    pcp_size: int,
    pcp_rank: int,
):
    vllm_config = _make_bootstrap_vllm_config(
        pcp_size=pcp_size,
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
        patch.object(mooncake_connector, "get_pcp_group") as mock_pcp_group,
    ):
        mock_pp_group.return_value.rank_in_group = pp_rank
        mock_pcp_group.return_value.rank_in_group = pcp_rank
        assert should_launch_bootstrap_server(
            vllm_config.parallel_config, external_address=None
        ) is (expected and pcp_rank == 0)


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

    assert get_mooncake_bootstrap_addr(
        vllm_config.parallel_config, external_address=None, embedded_port=9100
    ) == (
        expected_host,
        9100,
    )


@pytest.mark.parametrize(
    ("address", "expected"),
    [("external:12345", ("external", 12345)), ("[::1]:12345", ("::1", 12345))],
)
def test_get_mooncake_bootstrap_addr_uses_external_endpoint(address, expected):
    config = _make_bootstrap_vllm_config(bootstrap_server_address=address)
    assert (
        get_mooncake_bootstrap_addr(
            config.parallel_config, external_address=address, embedded_port=None
        )
        == expected
    )


@pytest.mark.parametrize("address", [":12345", "host:0", "host:65536"])
def test_get_mooncake_bootstrap_addr_rejects_invalid_external_address(address):
    config = _make_bootstrap_vllm_config(bootstrap_server_address=address)
    with pytest.raises(ValueError, match="bootstrap_server_address"):
        get_mooncake_bootstrap_addr(
            config.parallel_config, external_address=address, embedded_port=None
        )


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


def test_scheduler_ships_kv_checksums_with_finished_blocks():
    """The KV checksums of requests finished since the last step ride the
    metadata that hands their finished blocks to the workers."""
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector", kv_role="kv_producer"
    )
    scheduler = create_scheduler(vllm_config)
    connector = scheduler.get_kv_connector()
    assert isinstance(connector, MooncakeConnector)
    request = create_request(request_id=1, do_remote_decode=True)
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["transfer_id"] = request.request_id
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    connector.request_finished_all_groups(request, ([10, 11],))

    meta = connector.build_connector_meta(
        MagicMock(kv_checksums_to_send={"id-1": b"checksums"})
    )
    assert isinstance(meta, MooncakeConnectorMetadata)
    assert meta.kv_checksums == {"id-1": b"checksums"}


@pytest.mark.asyncio
async def test_record_send_reqs_attaches_kv_checksums():
    """The producer worker keeps a finished request's KV checksums with the
    blocks it sends."""
    worker = SimpleNamespace(reqs_need_send={})
    _attach_test_worker_config(worker)
    meta = MooncakeConnectorMetadata()
    meta.reqs_to_send = {"p-req": ("xfer", [])}
    await MooncakeConnectorWorker.record_send_reqs(worker, meta)
    meta.reqs_to_send = {"p-req": ("xfer", [[10, 11]])}
    meta.kv_checksums = {"p-req": b"checksums"}
    await MooncakeConnectorWorker.record_send_reqs(worker, meta)

    send_meta = worker.reqs_need_send["xfer"]
    assert send_meta.ready.is_set()
    assert send_meta.kv_checksums == b"checksums"


def _live_peer_monitor() -> MagicMock:
    """A ZMQ socket monitor that never reports a lost peer."""

    async def wait_forever():
        await asyncio.get_running_loop().create_future()

    return MagicMock(recv_multipart=AsyncMock(side_effect=wait_forever))


@contextlib.contextmanager
def patch_worker_dependencies():
    """Helper to mock all distributed and network dependencies for Worker tests."""
    with (
        pytest.MonkeyPatch.context() as env,
        patch("torch.accelerator.current_device_index", return_value=0),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.get_current_attn_backends",
            return_value=[],
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.current_platform.set_device"
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector._load_transfer_engine",
            return_value=FakeMooncakeWrapper,
        ) as load_engine,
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
        ) as launch_bootstrap,
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.make_zmq_socket"
        ) as mock_make_zmq,
        patch.object(mooncake_connector.httpx, "AsyncClient") as mock_async_client,
    ):
        # Only explicit TENT tests should bypass FakeMooncakeWrapper.
        env.delenv("MC_USE_TENT", raising=False)
        env.delenv("MC_USE_TEV1", raising=False)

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
            "load_engine": load_engine,
            "get_pp_group": mock_pp,
            "launch_bootstrap": launch_bootstrap,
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
    max_group = max(
        (
            gid
            for region in regions
            for gid in (
                region.shared_group_ids
                if region.group_index < 0
                else (region.group_index,)
            )
        ),
        default=-1,
    )
    fields = dict(
        remote_hostname="consumer-host",
        remote_port=54321,
        remote_tp_size=1,
        remote_tp_rank=0,
        physical_blocks_per_group=[1] * (max_group + 1),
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
        # The mocked thread never drains the listener from the event loop.
        patch.object(
            asyncio,
            "run_coroutine_threadsafe",
            side_effect=lambda coro, loop: coro.close(),
        ),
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
    _attach_test_worker_config(worker)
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
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    _attach_test_worker_config(worker)
    worker.async_zmq_ctx = MagicMock()
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    send_meta = SendBlockMeta(
        p_req_id="p-req-1",
        transfer_id="xfer-req-1",
        local_block_ids=[[1]],
        ready=asyncio.Event(),
    )

    worker.resolve_need_send(send_meta, remote_tp_ranks=[0, 1])

    assert send_meta.need_send == 2


@pytest.mark.parametrize("ratio,raises", [(1, False), (2, True)])
def test_mooncake_compressed_kernel_split(ratio, raises):
    """Mooncake keeps compressed pages whole or rejects a layer-outer split."""
    config = _make_worker_vllm_config("kv_both")
    config.cache_config.block_size = 384
    config.cache_config.kv_cache_layout = "LBHNC"
    kv_cache_config = _make_compressed_kv_cache_config()
    layer_name = kv_cache_config.transfer_groups[0].layer_names[0]
    spec = kv_cache_config.transfer_groups[0].kv_cache_specs[layer_name]
    kv_caches = allocate_kv_cache(
        kv_cache_config, torch.device("cpu"), KVCacheLayout.LBHNC
    )
    ctx = pytest.raises(NotImplementedError) if raises else contextlib.nullcontext()
    with (
        mooncake_register_worker(kv_cache_config, vllm_config=config) as (worker, _),
        ctx,
    ):
        worker.register_kv_caches(
            KVCacheViews(kv_caches, kv_caches.memory, (spec.block_size // ratio,))
        )
        assert worker._physical_blocks_per_logical_kv_block == [ratio]


def test_register_kv_caches_resolves_kernel_split_per_group():
    """Each group's split comes off the kernel block size core selected."""
    from vllm.v1.worker.utils import allocate_kv_cache

    kv_cache_config = _make_two_attention_group_kv_cache_config()
    spec = next(iter(kv_cache_config.transfer_groups[0].kv_cache_specs.values()))
    kv_caches = allocate_kv_cache(
        kv_cache_config,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [spec.block_size // 2, spec.block_size],
    )
    with mooncake_register_worker(kv_cache_config) as (worker, _reg):
        worker.register_kv_caches(kv_caches)

        assert worker._physical_blocks_per_logical_kv_block == [2, 1]
        assert worker.kv_block_len_per_layer == [
            spec.page_size_bytes // 2,
            spec.page_size_bytes,
        ]
        assert worker._logical_to_kernel_block_ids([[2], [2]]) == [[4, 5], [2]]


@pytest.mark.asyncio
@pytest.mark.parametrize("remote_pcp_size", [1, 2])
@pytest.mark.parametrize("local_pp_size,remote_pp_size", [(4, 2), (1, 1)])
async def test_heterogeneous_pp_waits_for_consumer_without_shared_layers(
    remote_pcp_size,
    local_pp_size,
    remote_pp_size,
):
    """Retain KV until every D PP/PCP worker finishes, including no-op pulls."""
    config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(config), patch_worker_dependencies():
        worker = MooncakeConnector(
            config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert worker is not None
        try:
            worker.pp_size = local_pp_size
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
                for peer in range(remote_pp_size * remote_pcp_size):
                    pcp_rank, pp_rank = divmod(peer, remote_pp_size)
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
                        remote_port=1234 + peer,
                        remote_pp_size=remote_pp_size,
                        remote_pcp_rank=pcp_rank,
                        remote_pcp_size=remote_pcp_size,
                    )
                    await worker.send_kv_to_decode(b"consumer", sock, metadata)
                    response = worker._xfer_resp_decoder.decode(
                        sock.send_multipart.call_args.args[0][1]
                    )
                    assert response.status == MooncakeXferResponseStatus.FINISH
                    assert response.ok_reqs == ["d-req"]
                    complete = peer == remote_pp_size * remote_pcp_size - 1
                    assert ("transfer" in worker.reqs_need_send) == (not complete)
                    assert worker.finished_sending_reqs == (
                        {"p-req"} if complete else set()
                    )
                assert [call.args for call in send.call_args_list] == [
                    (
                        f"consumer:{1234 + remote_pp_size * rank}",
                        [0x1100],
                        [0x2200],
                        [256],
                    )
                    for rank in range(remote_pcp_size)
                ]
        finally:
            worker.shutdown()
            worker.is_kv_consumer = True


@pytest.mark.cpu_test
def test_request_pcp_replica_reports_completion_without_pending_sends():
    """Non-sending replicas finish only after P publishes its handoff blocks."""
    config = _make_worker_vllm_config("kv_producer")
    config.parallel_config.prefill_context_parallel_size = 2
    name = "model.layers.0.self_attn"
    spec = _make_test_kv_cache_config().kv_cache_groups[0].kv_cache_specs[name]
    kv_cache_config, kv_caches = _allocate_kv_caches(
        [make_kv_cache_group([name], spec)]
    )
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies(),
        patch.object(mooncake_connector, "get_pcp_group") as pcp,
    ):
        pcp.return_value.rank_in_group = 1
        pcp.return_value.broadcast_object.return_value = "pcp-engine"
        worker = MooncakeConnector(
            config, KVConnectorRole.WORKER, kv_cache_config
        ).connector_worker
        assert worker is not None
        try:
            assert worker.engine_id == "pcp-engine"
            worker.register_kv_caches(kv_caches)
            assert worker.registered_layer_names == [name]
            assert worker.side_channel_port == 0
            for blocks, finished in (([], None), ([[1]], {"p-req"})):
                metadata = MooncakeConnectorMetadata()
                metadata.reqs_to_send = {"p-req": ("transfer", blocks)}
                worker.start_load_kv(metadata)
                assert worker.get_finished() == (finished, None)
                assert not worker.reqs_need_send
            assert worker.get_finished() == (None, None)
        finally:
            worker.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer", "kv_both"])
@pytest.mark.parametrize("role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER])
def test_request_pcp_rejects_dcp_sharded_cache(kv_role, role):
    config = _make_worker_vllm_config(kv_role)
    config.parallel_config.prefill_context_parallel_size = 2
    config.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="complete KV replicas"):
        MooncakeConnector(config, role, _make_test_kv_cache_config())


@pytest.mark.asyncio
@pytest.mark.parametrize("size,rank", [(0, 0), (-1, 0), (2, -1), (2, 2)])
async def test_request_rejects_invalid_pcp_before_recording_transfer(size, rank):
    with mooncake_register_worker(
        _make_test_kv_cache_config(), kv_role="kv_producer"
    ) as (worker, _):
        try:
            meta = _xfer_meta(
                [],
                {"d-req": ("transfer", [[1]])},
                remote_pcp_size=size,
                remote_pcp_rank=rank,
            )
            with pytest.raises(ValueError, match="Invalid remote PCP topology"):
                await worker.send_kv_to_decode(b"consumer", AsyncMock(), meta)
            assert not worker.reqs_need_send
        finally:
            worker.shutdown()


@pytest.mark.asyncio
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
            kv_checksums=b"checksums",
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
            # The KV checksums travel with the response reporting the KV sent.
            assert response.kv_checksums == {"d-req-1": b"checksums"}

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
    _attach_test_worker_config(worker)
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
@pytest.mark.parametrize("pcp_size,pcp_rank", [(1, 0), (2, 0), (2, 1)])
async def test_kv_consumuer(monkeypatch, pcp_size, pcp_rank):
    """Simulates a Consumer Worker (Decoder) initiating a pull from a Producer.

    Verifies that MooncakeXferMetadata is correctly serialized and sent via ZMQ.
    """
    vllm_config = _make_worker_vllm_config("kv_consumer")
    vllm_config.parallel_config.prefill_context_parallel_size = pcp_size

    with (
        set_current_vllm_config(vllm_config),
        patch_worker_dependencies() as mocks,
        patch.object(mooncake_connector, "get_pcp_group") as pcp,
    ):
        pcp.return_value.rank_in_group = pcp_rank
        pcp.return_value.broadcast_object.return_value = "pcp-engine"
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
            status=MooncakeXferResponseStatus.FINISH,
            ok_reqs=["d-req-1"],
            kv_checksums={"d-req-1": b"checksums"},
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
        assert sent_meta.remote_pcp_rank == pcp_rank
        assert sent_meta.remote_pcp_size == pcp_size
        assert sent_meta.req_blocks["d-req-1"] == ("xfer-req-1", [[100, 101]])
        assert sent_meta.kv_caches_base_addr == [0x1000]
        assert sent_meta.block_lens == [4096]
        assert sent_meta.registered_layer_names == ["model.layers.0.self_attn"]
        assert sent_meta.registered_layer_indices == [0]

        # Verify internal state is updated correctly.
        assert "d-req-1" in decode_worker.finished_recving_reqs
        # The finished load is reported with the producer's KV checksums.
        results = decode_worker.get_transfer_results()
        assert results.finished_recving == {"d-req-1"}
        assert results.kv_checksums == {"d-req-1": b"checksums"}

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
    kv_cache_config, kv_caches = _allocate_kv_caches(
        [make_kv_cache_group(layer_names, spec)], layout=layout
    )
    (raw,) = kv_caches.memory.base_tensors
    tensor1, tensor2 = kv_caches.values()
    with mooncake_register_worker(kv_cache_config) as (worker, reg):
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
    kv_cache_config, kv_caches = _allocate_kv_caches(
        [make_kv_cache_group(layer_names, spec)], layout=KVCacheLayout.BHLNC
    )
    (raw,) = kv_caches.memory.base_tensors
    with mooncake_register_worker(kv_cache_config) as (worker, _reg):
        worker.pp_size = 2
        assert not kv_caches[layer_names[0]][0].is_contiguous()
        worker.register_kv_caches(kv_caches)
        assert worker.kv_caches_base_addr == [raw.data_ptr()]
        assert worker.region_row_offsets == [0]


def test_register_kv_caches_supports_mixed_mla_and_eagle_shapes():
    """Mixed MLA+Eagle caches should register by byte length, not shape."""
    block_size = maybe_update_block_size(16)
    mla = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=512, dtype=torch.float16
    )
    eagle = AttentionSpec(
        block_size=block_size, num_kv_heads=8, head_size=64, dtype=torch.float16
    )
    kv_cache_config, kv_caches = _allocate_kv_caches(
        [
            make_kv_cache_group_from_specs(
                {"model.layers.0.mla_attn": mla, "model.layers.1.eagle_attn": eagle}
            )
        ]
    )
    (allocation,) = kv_caches.memory.base_tensors
    with mooncake_register_worker(kv_cache_config) as (worker, reg):
        worker.use_mla = True
        worker.transfer_topo.is_mla = True
        worker.register_kv_caches(kv_caches)

    reg.assert_called_once()
    registered_ptrs, registered_lens = reg.call_args[0]
    assert registered_ptrs == [allocation.data_ptr()]
    assert registered_lens == [allocation.nbytes]
    assert worker.block_len_per_layer == [mla.page_size_bytes, eagle.page_size_bytes]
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
@pytest.mark.parametrize("transfer_mode", ["request", "layerwise"])
def test_register_kv_caches_shared_mla_storage(transfer_mode, tail):
    """Only request mode collapses the writers of overlaid cache groups."""
    num_blocks = 4
    kv_cache_config, caches = _allocate_kv_caches(
        _make_packed_mla_kv_cache_config(num_blocks, num_groups=2).kv_cache_groups,
        num_blocks,
        layout=KVCacheLayout.LBNHC,
        allocate=lambda size: torch.zeros(size + tail, dtype=torch.int8),
    )
    packed_row = kv_cache_config.kv_cache_groups[0].page_size_bytes
    (raw,) = caches.memory.base_tensors
    with mooncake_register_worker(kv_cache_config, transfer_mode=transfer_mode) as (
        worker,
        reg,
    ):
        worker.register_kv_caches(caches)

    reg.assert_called_once()
    registered_ptrs, registered_lens = reg.call_args[0]
    assert registered_ptrs == [raw.data_ptr()]
    assert registered_lens == [num_blocks * packed_row + tail]
    regions = 2 if transfer_mode == "layerwise" else 1
    assert worker.kv_caches_base_addr == [raw.data_ptr()] * regions
    assert worker.block_len_per_layer == [packed_row] * regions
    assert worker.kv_block_len_per_layer == [packed_row] * regions
    assert worker.registered_layer_names == list(caches)[:regions]
    assert worker.registered_group_indices == (
        [0, 1] if transfer_mode == "layerwise" else [_SHARED_REGION_GROUP_ID]
    )
    if transfer_mode == "request":
        assert worker.region_shared_groups == [(0, 1)]


@pytest.mark.parametrize("use_mla", [False, True])
@pytest.mark.parametrize("transfer_mode", ["request", "layerwise"])
def test_register_kv_caches_committed_segments_match_single_allocation(
    use_mla, transfer_mode
):
    """Multi-segment committed memory registers exact ranges without changing layout."""
    block_size = maybe_update_block_size(16)
    spec = (
        MLAAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
        )
        if use_mla
        else AttentionSpec(
            block_size=block_size, num_kv_heads=4, head_size=64, dtype=torch.float16
        )
    )
    layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    capacity_blocks = 8
    committed_blocks = 4
    kv_cache_config, single_caches = _allocate_kv_caches(
        [make_kv_cache_group(layer_names, spec)],
        num_blocks=capacity_blocks,
        layout=KVCacheLayout.LBNHC,
    )
    committed_segments = tuple(
        single_caches.memory.span_view(segment, committed_blocks)
        for segment in single_caches.memory.segments
    )
    committed_memory = replace(
        single_caches.memory, registration_tensors=(committed_segments,)
    )
    committed_caches = KVCacheViews(
        single_caches, committed_memory, single_caches.kernel_block_sizes
    )

    # One worker at a time: each patches the same engine method.
    with mooncake_register_worker(kv_cache_config, transfer_mode=transfer_mode) as (
        single_worker,
        _,
    ):
        single_worker.register_kv_caches(single_caches)
    with mooncake_register_worker(kv_cache_config, transfer_mode=transfer_mode) as (
        committed_worker,
        committed_reg,
    ):
        committed_worker.register_kv_caches(committed_caches)

    committed_reg.assert_called_once()
    assert list(zip(*committed_reg.call_args[0])) == [
        (seg.data_ptr(), seg.nbytes) for seg in committed_segments
    ]
    assert committed_worker.kv_caches_base_addr == single_worker.kv_caches_base_addr
    assert committed_worker.block_len_per_layer == single_worker.block_len_per_layer
    assert (
        committed_worker.kv_block_len_per_layer == single_worker.kv_block_len_per_layer
    )
    assert (
        committed_worker.registered_layer_names == single_worker.registered_layer_names
    )
    assert (
        committed_worker.registered_group_indices
        == single_worker.registered_group_indices
    )
    assert committed_worker.region_row_offsets == [-1, -1]
    assert not committed_worker.opaque_packed_storages
    assert not _has_opaque_packed_row(
        committed_worker.region_row_offsets,
        committed_worker.kv_block_len_per_layer,
        committed_worker.block_len_per_layer,
    )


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
    _attach_test_worker_config(worker)
    worker.async_zmq_ctx = MagicMock()
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.use_mla = True
    worker.kv_cache_config = _make_packed_mla_kv_cache_config(
        num_blocks=4, num_groups=len(local_ids)
    )
    worker._physical_blocks_per_logical_kv_block = [1] * len(
        worker.kv_cache_config.transfer_groups
    )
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
    _attach_test_worker_config(worker)
    worker.async_zmq_ctx = MagicMock()
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.use_mla = False
    worker.kv_cache_config = _make_test_kv_cache_config()
    worker._physical_blocks_per_logical_kv_block = [1]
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
    # Re-register without launching a sender after the thread patch ends.
    worker, _, _, _ = _register_sliced_packed_mla([0, 1], kv_role="kv_consumer")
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

    _, kv_caches = _allocate_packed_mla([0, 1])
    with patch.object(FakeMooncakeWrapper, "batch_register_memory", return_value=0):
        worker.register_kv_caches(kv_caches)
    assert worker._prepared_transfer_regions == {}
    worker._prepare_transfer_regions(meta)
    assert calls == 6


def test_prepare_transfer_regions_validates_kernel_splits():
    """Peer splits are checked per aligned region for push, pull, and region maps."""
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
    base_meta = _xfer_meta(
        regions,
        {},
        remote_hostname="peer",
        remote_port=1,
        remote_tp_size=worker.tp_size,
        remote_pp_size=worker.pp_size,
    )
    for bad_splits in ([2], []):
        bad_meta = msgspec.structs.replace(
            base_meta, physical_blocks_per_group=bad_splits
        )
        local, remote, err = worker._prepare_transfer_regions(bad_meta)
        assert not local and not remote and err is not None

    # Region-mapped pull: producer has 1 group ([1]), decoder has 2 ([1, 1]).
    decoder_cfg = _make_packed_mla_kv_cache_config(4, num_groups=2)
    names = [group.layer_names[0] for group in decoder_cfg.kv_cache_groups]
    page = decoder_cfg.kv_cache_groups[0].kv_cache_specs[names[0]].page_size_bytes
    # Layer-outermost, so each layer is its own region of its own group.
    decoder_cfg.kv_cache_tensors = [
        KVCacheTensor(8 * page, names, layer_stride=4 * page, block_stride=page)
    ]
    caches = allocate_kv_cache(decoder_cfg, torch.device("cpu"), KVCacheLayout.LBNHC)
    mla_vllm_cfg = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        hf_overrides={"model_type": "deepseek_v2", "kv_lora_rank": 16},
    )
    with mooncake_register_worker(decoder_cfg, vllm_config=mla_vllm_cfg) as (
        decoder,
        _,
    ):
        decoder.register_kv_caches(caches)
        producer_regions = [
            _region(
                0x1000 + i * page,
                block_len=page,
                kv_block_len=page,
                row_offset=0,
                layer_name=layer_name,
                layer_index=i,
                group_index=0,
            )
            for i, layer_name in enumerate(caches)
        ]
        ok_meta = _xfer_meta(producer_regions, {}, physical_blocks_per_group=[1])
        local, remote, err = decoder._prepare_transfer_regions(ok_meta, is_pull=True)
        assert err is None and len(local) == len(remote) == 2

        split_meta = msgspec.structs.replace(ok_meta, physical_blocks_per_group=[2])
        local, remote, err = decoder._prepare_transfer_regions(split_meta, is_pull=True)
        assert not local and not remote and err is not None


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
        physical_blocks_per_group=list(worker._physical_blocks_per_logical_kv_block),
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


def _allocate_packed_mla(
    layer_idxs: list[int], page: int = 1024, num_blocks: int = 4
) -> tuple[KVCacheConfig, KVCacheViews]:
    block_size = maybe_update_block_size(16)
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=page // block_size,
        dtype=torch.uint8,
    )
    assert spec.page_size_bytes == page
    return _allocate_kv_caches(
        [make_kv_cache_group([_layer_name(i) for i in layer_idxs], spec)],
        num_blocks,
        layout=KVCacheLayout.BLNHC,
    )


def _register_sliced_packed_mla(
    layer_idxs: list[int],
    *,
    page: int = 1024,
    num_blocks: int = 4,
    kv_role: str = "kv_producer",
):
    """Register MLA layers packed block-outermost, each page a column of its
    block's row. Returns worker fields."""
    kv_cache_config, kv_caches = _allocate_packed_mla(layer_idxs, page, num_blocks)
    (backing,) = kv_caches.memory.base_tensors
    with mooncake_register_worker(kv_cache_config, kv_role=kv_role) as (
        worker,
        _,
    ):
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
    kv_cache_config, kv_caches = _allocate_packed_mla(layer_idxs, page)
    (backing,) = kv_caches.memory.base_tensors
    with mooncake_register_worker(kv_cache_config, kv_role="kv_producer") as (
        worker,
        reg,
    ):
        worker.register_kv_caches(kv_caches)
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
    kv_cache_config, kv_caches = _allocate_kv_caches(
        [make_kv_cache_group(layer_names, spec)]
    )
    (raw,) = kv_caches.memory.base_tensors
    with mooncake_register_worker(kv_cache_config) as (worker, reg):
        worker.register_kv_caches(kv_caches)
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


@pytest.mark.asyncio
async def test_send_kv_to_decode_releases_sending_on_transfer_error():
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    _attach_test_worker_config(worker)
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.pp_size = 1
    worker.use_mla = True
    worker.opaque_packed_storages = set()
    worker._expired_transfer_ids = {}
    worker.finished_sending_reqs = set()
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.handshake_target_ranks.return_value = [0]
    worker._producer_cache_is_replicated = lambda: False
    worker._prepare_transfer_regions = lambda _meta: ([], [], None)
    worker._build_transfer_params = AsyncMock(
        return_value=(
            np.asarray([0x1000], dtype=np.uint64),
            np.asarray([0x2000], dtype=np.uint64),
            np.asarray([64], dtype=np.uint64),
            [],
            None,
        )
    )
    worker.sender_loop = asyncio.get_running_loop()
    worker._sender_executor = None
    worker._sender_transfer_semaphore = asyncio.Semaphore(1)
    worker._send_blocks = MagicMock(side_effect=RuntimeError("engine error"))

    ready_meta = SendBlockMeta(
        p_req_id="p-ready",
        transfer_id="t-ready",
        local_block_ids=[[1]],
        ready=asyncio.Event(),
    )
    ready_meta.ready.set()
    pending_meta = SendBlockMeta(
        p_req_id="p-pending",
        transfer_id="t-pending",
        local_block_ids=[[2]],
        ready=asyncio.Event(),
    )
    worker.reqs_need_send = {"t-ready": ready_meta, "t-pending": pending_meta}

    meta = _xfer_meta(
        [_region(0x2000, row_offset=-1, layer_name="layer.0", layer_index=0)],
        {"d-ready": ("t-ready", [[1]]), "d-pending": ("t-pending", [[2]])},
        remote_hostname="consumer",
        remote_port=1234,
        remote_tp_size=1,
        remote_pp_size=1,
    )
    sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())

    with pytest.raises(RuntimeError, match="engine error"):
        await worker.send_kv_to_decode(b"consumer", sock, meta)

    assert ready_meta.sending == 0
    assert pending_meta.sending == 0
    await asyncio.sleep(0)
    other_tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert other_tasks == []


@pytest.mark.parametrize("value,expected", [(None, None), ("30", 30.0), (True, 1.0)])
def test_lease_duration_conversion(value, expected):
    config = _make_worker_vllm_config("kv_producer", {"kv_lease_duration": value})
    connector = MooncakeConnector(
        config, KVConnectorRole.SCHEDULER, _make_test_kv_cache_config()
    )
    scheduler = connector.connector_scheduler
    assert scheduler is not None
    assert scheduler._kv_lease_duration == expected
    assert type(scheduler._kv_lease_duration) is type(expected)


@pytest.mark.parametrize(
    "switch,engine,expected",
    [
        (None, None, True),
        ("1", None, False),
        ("0", "te", False),
        (None, "tent", True),
    ],
)
def test_sleep_mode_checks_switch_presence(monkeypatch, switch, engine, expected):
    for name in ("MC_FORCE_MNNVL", "MC_INTRANODE_NVLINK", "MC_USE_TENT", "MC_USE_TEV1"):
        monkeypatch.delenv(name, raising=False)
    if switch is not None:
        monkeypatch.setenv("MC_USE_TENT", switch)
    kv = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"transfer_engine": engine, "kv_lease_duration": -1},
    )
    assert MooncakeConnector.supports_sleep_mode(kv) is expected


@pytest.mark.parametrize("value", [None, 1, True, "true"])
def test_canonical_requires_literal_true(value):
    kv = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"canonical_kv": value, "transfer_mode": None},
    )
    assert MooncakeConnector.only_restores_canonical_kv(kv) is (value is True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "address,error",
    [
        ("", ValueError),
        ("[::1]", IndexError),
        (123, AttributeError),
        ("host:0", ValueError),
    ],
)
async def test_external_address_is_parsed_at_registration(address, error):
    config = _make_worker_vllm_config(
        "kv_producer", {"bootstrap_server_address": address}
    )
    with set_current_vllm_config(config), patch_worker_dependencies():
        worker = MooncakeConnector(
            config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert worker is not None
        try:
            with pytest.raises(error):
                await worker.register_worker_with_bootstrap()
        finally:
            worker.shutdown()


def test_push_decode_ignores_unused_worker_count():
    config = _make_worker_vllm_config("kv_consumer", {"num_workers": None})
    with set_current_vllm_config(config), patch_worker_dependencies():
        worker = MooncakeConnector(
            config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert worker is not None
        try:
            assert not worker.worker_config.is_active("num_workers")
            assert not hasattr(worker, "_sender_executor")
        finally:
            worker.shutdown()


def _resolve_settings(
    extra, *, pool=True, register=True, get_typed=None, is_set=None, get_raw=None
):
    kv = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        kv_connector_extra_config=extra,
    )
    pending = begin_worker_config(kv.kv_connector_extra_config, uses_worker_pool=pool)
    selection = resolve_transfer_engine_with_sources(extra, environ={})
    return resolve_worker_config(
        pending,
        connector=resolve_connector_config(kv),
        engine_sources=selection.sources,
        needs_bootstrap_registration=register,
        tent_default_timeout_s=DEFAULT_TRANSFER_TIMEOUT_S,
        get_typed=get_typed or (lambda name: getattr(envs, name)),
        is_set=is_set or envs.is_set,
        get_raw=get_raw or os.environ.get,
    )


def _attach_test_worker_config(worker, *, extra=None, register=True):
    worker.worker_config, _ = _resolve_settings(
        extra or {}, pool=register, register=register
    )
    worker.connector_config = worker.worker_config.connector


def test_config_sources_and_scope():
    devices = ",".join(f"rocep129s0f{i}" for i in range(16))
    extra = {
        "transfer_mode": "request",
        "mooncake_protocol": "future_protocol",
        "device_name": devices,
        "kv_lease_duration": None,
        "layerwise_transfer_interval": [],
        "canonical_kv": 1,
        "mamba_checkpoint_backoff": "false",
        "transfer_timeout_s": -1,
        "tent_config": {"native": {"x": 2}},
        "unknown": 1,
    }
    cfg, overrides = _resolve_settings(extra)
    shared = cfg.connector
    default = "connector_default"
    source = "kv_connector_extra_config"
    assert shared.sources["transfer_mode"] == (
        ConfigSource(default, "request"),
        ConfigSource(source, "request"),
    )
    assert shared.is_active("kv_lease_duration")
    assert shared.sources["kv_lease_duration"][-1] == ConfigSource(source, None)
    assert not shared.canonical_kv and shared.mamba_checkpoint_backoff
    assert shared.sources["canonical_kv"][-1] == ConfigSource(source, False, 1)
    assert shared.sources["mamba_checkpoint_backoff"][-1].raw_value == "false"
    assert shared.inactive_keys == {"layerwise_transfer_interval"}
    assert shared.sources["layerwise_transfer_interval"] == (
        ConfigSource(source, ConfigMarker.OPAQUE),
    )
    assert cfg.inactive_keys == {"tent_config", "transfer_timeout_s"}
    assert cfg.transfer_timeout_s is None and overrides is None
    assert cfg.sources["transfer_timeout_s"] == (ConfigSource(source, -1),)
    assert cfg.sources["tent_config"] == (ConfigSource(source, ConfigMarker.OPAQUE),)
    assert cfg.kv_retention_timeout == cfg.abort_request_timeout
    assert cfg.sources.keys().isdisjoint(shared.sources)
    for owner, key in [
        (cfg, "transfer_mode"),
        (shared, "transfer_engine"),
        (cfg, "unknown"),
    ]:
        with pytest.raises(KeyError):
            owner.is_active(key)
    extra.clear()
    assert cfg.mooncake_protocol == "future_protocol"
    assert cfg.sources["device_name"][-1].value == devices == cfg.device_name
    with pytest.raises(AttributeError):
        cfg.device_name = "other"
    with pytest.raises(TypeError):
        operator.setitem(cfg.sources, "device_name", ())


@pytest.mark.parametrize(
    "value,canonical,raw",
    [
        (None, False, None),
        ("true", False, "true"),
        (True, True, ConfigMarker.UNSET),
        ([1, 2], False, ConfigMarker.OPAQUE),
    ],
)
def test_config_bool_sources(value, canonical, raw):
    shared = _resolve_settings(
        {"canonical_kv": value, "mamba_checkpoint_backoff": value}
    )[0].connector
    assert shared.canonical_kv is canonical
    assert shared.mamba_checkpoint_backoff is bool(value)
    for key in ("canonical_kv", "mamba_checkpoint_backoff"):
        source = shared.sources[key][-1]
        assert source.value is getattr(shared, key)
        assert source.raw_value == raw


@pytest.mark.parametrize("value", [True, "30", float("nan"), float("inf")])
def test_config_lease_source(value):
    cfg, _ = _resolve_settings({"kv_lease_duration": value})
    source = cfg.connector.sources["kv_lease_duration"][-1]
    assert source.value is cfg.kv_retention_timeout
    assert type(source.value) is float
    assert source.raw_value is (ConfigMarker.UNSET if type(value) is float else value)


@pytest.mark.parametrize(
    "key,value",
    [
        ("transfer_mode", None),
        ("kv_lease_duration", False),
        ("kv_lease_duration", 0),
        ("kv_lease_duration", -1),
    ],
)
def test_config_rejects_invalid_shared_values(key, value):
    with pytest.raises(ValueError, match=key):
        _resolve_settings({key: value})


@pytest.mark.parametrize(
    "extra", [{}, {"num_workers": 3}, {"num_workers": "abc"}, {"num_workers": [1, 2]}]
)
def test_config_inactive_decode_pool(extra):
    cfg, _ = _resolve_settings(extra, pool=False, register=False)
    assert cfg.num_workers is None and not cfg.is_active("num_workers")
    if not extra:
        assert "num_workers" not in cfg.sources
    else:
        value = extra["num_workers"]
        if isinstance(value, list):
            value.clear()
            value = ConfigMarker.OPAQUE
        assert cfg.sources["num_workers"] == (
            ConfigSource("kv_connector_extra_config", value),
        )


@pytest.mark.parametrize("tent", [True, False])
@pytest.mark.parametrize(
    "extra,marker",
    [
        ({}, None),
        ({"tent_config": None}, None),
        ({"tent_config": {}}, ConfigMarker.EMPTY_MAPPING),
        ({"tent_config": {"native": []}}, ConfigMarker.OPAQUE),
        ({"tent_config": 123}, ConfigMarker.OPAQUE),
    ],
)
def test_config_opaque_tent_overrides(tent, extra, marker):
    cfg, overrides = _resolve_settings(
        dict(extra, transfer_engine="tent" if tent else "te")
    )
    assert overrides is (extra.get("tent_config") if tent else None)
    assert cfg.is_active("tent_config") is tent
    if extra:
        assert cfg.sources["tent_config"] == (
            ConfigSource("kv_connector_extra_config", marker),
        )
    else:
        assert "tent_config" not in cfg.sources


@pytest.mark.parametrize(
    "extra,expected",
    [
        ({}, 60.0),
        ({"transfer_timeout_s": None}, 60.0),
        ({"transfer_timeout_s": 0}, 0.0),
        ({"transfer_timeout_s": 0.0001}, 0.0001),
    ],
)
def test_config_tent_timeout(extra, expected):
    cfg, _ = _resolve_settings(dict(extra, transfer_engine="tent"))
    assert type(cfg.transfer_timeout_s) is float and cfg.transfer_timeout_s == expected
    chain = cfg.sources["transfer_timeout_s"]
    assert chain[0] == ConfigSource("adapter_default", DEFAULT_TRANSFER_TIMEOUT_S)
    assert len(chain) == (1 if extra.get("transfer_timeout_s") is None else 2)
    assert chain[-1].value == expected
    if expected == 0:
        assert type(chain[-1].raw_value) is int


@pytest.mark.parametrize(
    "key,default,other",
    [
        ("bootstrap_port", 8998, 9100),
        ("connector_timeout", 30.0, 0.5),
        ("abort_request_timeout", 480, 7),
    ],
)
def test_config_env_sources(monkeypatch, key, default, other):
    name = "VLLM_MOONCAKE_" + key.upper()
    monkeypatch.delenv(name, raising=False)
    first, _ = _resolve_settings({})
    assert first.sources[key] == (ConfigSource("connector_default", default),)
    for value in (default, other):
        monkeypatch.setenv(name, str(value))
        cfg, _ = _resolve_settings({})
        assert cfg.sources[key] == (ConfigSource(name, value),)
        assert type(getattr(cfg, key)) is type(default)
    monkeypatch.setenv(name, "invalid")
    with pytest.raises(ValueError):
        _resolve_settings({})
    assert getattr(first, key) == default and getattr(cfg, key) == other


@pytest.mark.parametrize(
    "address,register", [("bootstrap:9001", True), ("", True), ("invalid", False)]
)
@pytest.mark.parametrize(
    "port", [None, "9100", "-1", "+12", " 9100 ", "1e3", "x" * 500, ""]
)
def test_config_inactive_port(address, register, port):
    name = "VLLM_MOONCAKE_BOOTSTRAP_PORT"

    def typed(k):
        assert k != name
        return getattr(envs, k)

    def is_set(k):
        assert k != name
        return False

    raw = MagicMock(return_value=port)
    cfg, _ = _resolve_settings(
        {"bootstrap_server_address": address},
        register=register,
        get_typed=typed,
        is_set=is_set,
        get_raw=raw,
    )
    raw.assert_called_once_with(name)
    assert cfg.bootstrap_port is None and not cfg.is_active("bootstrap_port")
    assert cfg.is_active("bootstrap_server_address") is register
    assert cfg.bootstrap_server_address == (address if register else None)
    assert cfg.sources["bootstrap_server_address"][-1].value == address
    assert cfg.sources.get("bootstrap_port", ()) == (
        () if port is None else (ConfigSource(name, port),)
    )


def test_config_preserves_explicit_inputs():
    cfg, _ = _resolve_settings(
        {
            "num_workers": True,
            "mooncake_protocol": None,
            "device_name": None,
            "bootstrap_server_address": None,
            "transfer_engine": None,
        }
    )
    assert cfg.num_workers is True
    assert cfg.sources["num_workers"][-1].value is True
    for key in ("mooncake_protocol", "device_name", "bootstrap_server_address"):
        assert getattr(cfg, key) is None
        assert cfg.sources[key][-1] == ConfigSource("kv_connector_extra_config", None)
    assert cfg.sources["transfer_engine"] == (ConfigSource("connector_default", "te"),)
    other, _ = _resolve_settings({"device_name": ""})
    assert other.sources["device_name"][-1].value == ""
    assert other.num_workers == 10 and other.mooncake_protocol == "rdma"


def test_config_cached_environment(monkeypatch):
    # Isolate cache warming from resolution and restore the original cache.
    name = "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"
    monkeypatch.setattr(envs, "__getattr__", envs.__getattr__)
    envs.disable_envs_cache()
    monkeypatch.setenv(name, "19")
    envs.enable_envs_cache()
    monkeypatch.setenv(name, "21")
    cached, _ = _resolve_settings({})
    envs.disable_envs_cache()
    fresh, _ = _resolve_settings({})
    assert cached.abort_request_timeout == 19
    assert fresh.abort_request_timeout == 21
    assert cached.sources["abort_request_timeout"] == (ConfigSource(name, 19),)


@pytest.mark.parametrize(
    "cls", [MooncakeConnector, mooncake_pull_connector.MooncakePullConnector]
)
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer", "kv_both"])
@pytest.mark.asyncio
async def test_config_per_instance(monkeypatch, cls, role):
    config = _make_worker_vllm_config(
        role,
        {
            "num_workers": 2,
            "kv_lease_duration": 11,
            "device_name": "mlx5_0",
            "transfer_timeout_s": "invalid",
            "tent_config": 123,
        },
    )
    kv = config.kv_transfer_config
    kv.kv_connector = cls.__name__
    cache = _make_test_kv_cache_config()
    config.cache_config.enable_extensible_kv_cache = False
    monkeypatch.setenv("WITH_NVIDIA_PEERMEM", "1")
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "7")
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies() as mocks,
        patch.object(FakeMooncakeWrapper, "initialize", return_value=0) as init,
        contextlib.ExitStack() as stack,
    ):
        calls = [
            stack.enter_context(
                patch.object(
                    mooncake_connector, name, wraps=getattr(mooncake_connector, name)
                )
            )
            for name in (
                "resolve_connector_config",
                "begin_worker_config",
                "resolve_transfer_engine_with_sources",
                "resolve_worker_config",
            )
        ]
        sched = cls(config, KVConnectorRole.SCHEDULER, cache)
        assert sched.connector_scheduler.connector_config is sched.connector_config
        assert sched.supports_transfer_polling
        assert [f.call_count for f in calls] == [1, 0, 0, 0]
        mocks["load_engine"].assert_not_called()
        connector = cls(config, KVConnectorRole.WORKER, cache)
        worker = connector.connector_worker
        assert worker is not None
        try:
            init.assert_called_once_with("127.0.0.1", "P2PHANDSHAKE", "rdma", "mlx5_0")
            cfg = worker.worker_config
            assert cfg.connector is connector.connector_config
            assert cfg.connector is not sched.connector_config
            assert worker._peermem_env_observation is None
            assert os.environ["WITH_NVIDIA_PEERMEM"] == "1"
            sender = role != "kv_consumer"
            reader = (
                cls is mooncake_pull_connector.MooncakePullConnector
                and role != "kv_producer"
            )
            assert hasattr(worker, "_sender_executor") == sender
            assert hasattr(worker, "_reader_executor") == reader
            assert cfg.is_active("num_workers") == (sender or reader)
            assert cfg.num_workers == (2 if sender or reader else None)
            assert hasattr(worker, "_sender_transfer_semaphore") == sender
            assert cfg.needs_bootstrap_registration == sender
            assert cfg.is_active("bootstrap_port") == sender
            assert cfg.abort_request_timeout == 7
            assert cfg.kv_retention_timeout == 11
            kv.kv_connector_extra_config.update(
                transfer_engine="bad", kv_lease_duration=0
            )
            monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "invalid")
            with pytest.raises(AttributeError):
                worker._kv_lease_duration = 0
            if sender:
                meta = MooncakeConnectorMetadata()
                meta.reqs_to_send = {"p": ("xfer", [[1]])}
                now = time.perf_counter()
                await worker.record_send_reqs(meta)
                worker._expire_sends()
                assert worker.reqs_need_send["xfer"].expire_time >= now + 11
            if reader:
                assert worker._read_lease_timeout() == 11
        finally:
            worker.shutdown()
        # Repeated shutdown must not resolve settings again.
        worker.shutdown()
        assert [f.call_count for f in calls] == [2, 1, 1, 1]


@pytest.mark.parametrize("value", [None, "0", "1", "false", "other"])
def test_config_peermem_observation(monkeypatch, value):
    name = "WITH_NVIDIA_PEERMEM"
    monkeypatch.setenv(name, value or "0")
    if value is None:
        monkeypatch.delenv(name)
    config = _make_worker_vllm_config("kv_consumer")
    config.cache_config.enable_extensible_kv_cache = True
    enabled = value not in (None, "0")
    driver = MagicMock(spec=mooncake_connector.CudaVmmDriver)
    check = driver.supports_gpudirect_rdma_with_vmm
    check.return_value = True
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies(),
        patch.object(mooncake_connector, "get_vmm_driver", return_value=driver),
    ):
        for i in range(2 if value is None else 1):
            worker = MooncakeConnector(
                config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
            ).connector_worker
            assert worker is not None
            try:
                source = (
                    "adapter_default" if value is None and i == 0 else "preexisting"
                )
                assert worker._peermem_env_observation == PeermemEnvObservation(
                    source, enabled
                )
                assert os.environ[name] == (value or "0")
                assert check.call_count == int(enabled)
            finally:
                worker.shutdown()
        if enabled:
            check.return_value = False
            config.kv_transfer_config.kv_connector_extra_config["transfer_engine"] = (
                "bad"
            )
            with pytest.raises(RuntimeError, match="GPUDirect RDMA"):
                MooncakeConnector(
                    config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
                )


def test_bootstrap_owner_shutdown_uses_local_resources(monkeypatch):
    config = _make_worker_vllm_config("kv_producer")
    monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", "0")
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies() as mocks,
        patch.object(
            mooncake_connector,
            "should_launch_bootstrap_server",
            should_launch_bootstrap_server,
        ),
    ):
        worker = MooncakeConnector(
            config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert worker is not None
        try:
            port = worker.bootstrap_server.port
            assert port > 0
            mocks["get_pp_group"].side_effect = AssertionError
        finally:
            worker.shutdown()
        with socket.create_server(("127.0.0.1", port)):
            pass


@pytest.mark.parametrize(
    "mode,role,rank",
    [
        ("request", "kv_producer", 0),
        ("request", "kv_producer", 1),
        ("request", "kv_both", 1),
        ("layerwise", "kv_producer", 0),
        ("layerwise", "kv_producer", 1),
    ],
)
def test_config_registration_scope(monkeypatch, mode, role, rank):
    extra = {"transfer_mode": mode}
    if role == "kv_producer":
        extra["bootstrap_server_address"] = "host:0"
    config = _make_worker_vllm_config(role, extra)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.parallel_config.prefill_context_parallel_size = 1 + rank
    monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", "invalid")
    cache, kv = _allocate_kv_caches(
        _make_test_kv_cache_config().kv_cache_groups, num_blocks=64
    )
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies() as mocks,
        patch.object(mooncake_connector, "get_pcp_group") as get_group,
    ):
        get_group.return_value.rank_in_group = rank
        get_group.return_value.broadcast_object.return_value = "pcp-engine"
        connector = MooncakeConnector(config, KVConnectorRole.WORKER, cache)
        worker = connector.connector_worker
        assert worker is not None
        try:
            assert connector.supports_transfer_polling == (mode == "request")
            cfg = worker.worker_config
            assert not cfg.is_active("bootstrap_port")
            assert cfg.needs_bootstrap_registration == (rank == 0)
            if rank:
                assert worker.engine_id == "pcp-engine"
                mocks["launch_bootstrap"].assert_not_called()
                worker.register_kv_caches(kv)
                assert worker.side_channel_port == 0
            elif mode == "layerwise":
                with pytest.raises(ValueError, match="host and port"):
                    worker.register_kv_caches(kv)
            else:
                with pytest.raises(RuntimeError, match="exited before becoming ready"):
                    worker.register_kv_caches(kv)
        finally:
            worker.shutdown()


@pytest.mark.asyncio
async def test_sender_listener_does_not_hol_block_ready_pulls(monkeypatch):
    """Blocked pulls awaiting prefill readiness must not stall ready pulls."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config(
        "kv_producer", kv_connector_extra_config={"num_workers": 2}
    )
    with (
        set_current_vllm_config(vllm_config),
        patch_worker_dependencies(),
        patch.object(mooncake_connector.httpx, "AsyncClient", _BootstrapClientStub),
    ):
        producer = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert producer is not None

        producer.kv_caches_base_addr = [0x1000]
        producer.block_len_per_layer = [4096]
        producer.kv_block_len_per_layer = [4096]
        producer.registered_layer_names = ["model.layers.0.self_attn"]
        producer.registered_layer_indices = [0]

        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()

        # Mark only the late-arriving transfer ready; the first 6 stay blocked.
        ready_meta = SendBlockMeta(
            p_req_id="p-ready",
            transfer_id="xfer-ready",
            local_block_ids=[[1]],
            ready=asyncio.Event(),
        )
        ready_meta.ready.set()
        producer.reqs_need_send["xfer-ready"] = ready_meta

        listener_ready = threading.Event()
        listener = asyncio.create_task(
            producer._mooncake_sender_listener(listener_ready)
        )
        ctx = zmq.asyncio.Context()
        dealers: list[zmq.asyncio.Socket] = []
        try:
            while not listener_ready.is_set():
                await asyncio.sleep(0.01)

            endpoint = f"tcp://127.0.0.1:{producer.side_channel_port}"
            remote_regions = [
                _region(
                    0x2000,
                    block_len=4096,
                    row_offset=-1,
                    layer_name="model.layers.0.self_attn",
                    layer_index=0,
                )
            ]

            with patch.object(producer, "_send_blocks", return_value=None) as mock_send:
                # Saturate more than 2 * num_workers with unready pulls.
                for i in range(6):
                    dealer = ctx.socket(zmq.DEALER)
                    dealer.connect(endpoint)
                    dealers.append(dealer)
                    pull = _xfer_meta(
                        remote_regions, {f"d-slow-{i}": (f"xfer-slow-{i}", [[1]])}
                    )
                    await dealer.send(msgspec.msgpack.encode(pull))

                # Yield so the listener drains the incoming slow pulls before
                # the ready pull arrives.
                for _ in range(50):
                    if len(producer.reqs_need_send) >= 7:
                        break
                    await asyncio.sleep(0.01)

                # Now send a ready pull; it must complete immediately without
                # waiting behind the 6 unready pulls.
                fast_dealer = ctx.socket(zmq.DEALER)
                fast_dealer.connect(endpoint)
                dealers.append(fast_dealer)
                fast_pull = _xfer_meta(
                    remote_regions, {"d-ready": ("xfer-ready", [[1]])}
                )
                await fast_dealer.send(msgspec.msgpack.encode(fast_pull))

                reply = await asyncio.wait_for(fast_dealer.recv(), timeout=2.0)
                response = msgspec.msgpack.decode(reply, type=MooncakeXferResponse)
                assert response.status == MooncakeXferResponseStatus.FINISH
                assert response.ok_reqs == ["d-ready"]
                assert len(producer.reqs_need_send) == 6
                mock_send.assert_called_once()

            listener.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await listener
            other_tasks = [
                t for t in asyncio.all_tasks() if t is not asyncio.current_task()
            ]
            assert other_tasks == []
        finally:
            if not listener.done():
                listener.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await listener
            for dealer in dealers:
                dealer.close(linger=0)
            ctx.term()
            producer.sender_loop = origin_sender_loop
            producer.shutdown()
            _stub_worker_shutdown(producer, lambda: None)


@pytest.mark.asyncio
async def test_send_kv_to_decode_bounds_admission_and_rechecks_expiry():
    """Queued ready pulls keep sending==0 under congestion and skip if expired."""
    vllm_config = _make_worker_vllm_config(
        "kv_producer", kv_connector_extra_config={"num_workers": 1}
    )
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert producer is not None
        producer.kv_caches_base_addr = [0x1000]
        producer.block_len_per_layer = [4096]
        producer.kv_block_len_per_layer = [4096]
        producer.registered_layer_names = ["model.layers.0.self_attn"]
        producer.registered_layer_indices = [0]
        origin_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()

        meta = SendBlockMeta(
            "p-q", "xfer-q", [[1]], asyncio.Event(), expire_time=time.perf_counter() - 1
        )
        meta.ready.set()
        producer.reqs_need_send["xfer-q"] = meta
        regions = [
            _region(
                0x2000,
                block_len=4096,
                row_offset=-1,
                layer_name="model.layers.0.self_attn",
                layer_index=0,
            )
        ]
        sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
        try:
            with patch.object(producer, "_send_blocks") as mock_send:
                async with producer._sender_transfer_semaphore:
                    task = asyncio.create_task(
                        producer.send_kv_to_decode(
                            b"c", sock, _xfer_meta(regions, {"d-q": ("xfer-q", [[1]])})
                        )
                    )
                    for _ in range(10):
                        if producer._sender_transfer_semaphore._waiters:
                            break
                        await asyncio.sleep(0)
                    assert producer._sender_transfer_semaphore._waiters
                    assert meta.sending == 0
                    producer._expire_sends()
                    assert "xfer-q" not in producer.reqs_need_send
                await task
                mock_send.assert_not_called()
            resp = producer._xfer_resp_decoder.decode(
                sock.send_multipart.call_args.args[0][1]
            )
            assert resp.status == MooncakeXferResponseStatus.FINISH
            assert not resp.ok_reqs
        finally:
            producer.sender_loop = origin_loop
            producer.shutdown()
            _stub_worker_shutdown(producer, lambda: None)
