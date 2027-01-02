# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import socket
import threading
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import msgpack
import msgspec
import pytest
import torch
import zmq

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    sliding_window_layer,
)
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    ROLE,
    MoRIIOAgentMetadata,
    MoRIIOConnectorMetadata,
    MoRIIOConstants,
    MoRIIOError,
    MoRIIOMode,
    resolve_host_ip,
    set_role,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    KVConnectorRole,
    MoRIIOConnector,
    MoRIIOConnectorScheduler,
    MoRIIOConnectorWorker,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import (
    get_ip,
    make_zmq_path,
)
from vllm.v1.core.single_type_kv_cache_manager import ChunkedLocalAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    compute_layer_kv_cache_shape_bytes,
)

from ..utils import create_request, create_scheduler


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _make_test_kv_cache_config() -> KVCacheConfig:
    layer_names = ["layer0", "layer1", "layer2"]
    num_blocks = 2
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
    )
    page = spec.page_size_bytes
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(layer_names) * num_blocks * page,
                layers=layer_names,
                layer_stride=num_blocks * page,
                block_stride=page,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(layer_names, spec)],
    )


aiter_available = importlib.util.find_spec("aiter") is not None
mori_available = importlib.util.find_spec("mori") is not None

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and mori_available),
    reason="MoRIIOs are only available on ROCm with aiter package installed",
)


@pytest.fixture
def mock_parallel_groups():
    """Mock tensor/data parallel group functions for single-rank tests."""
    mock_group = MagicMock()
    mock_group.rank = 0
    mock_group.local_rank = 0
    mock_group.world_size = 1

    with (
        patch.multiple(
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common",
            get_tensor_model_parallel_rank=MagicMock(return_value=0),
            get_tensor_model_parallel_world_size=MagicMock(return_value=0),
        ),
        patch.multiple(
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector",
            get_tensor_model_parallel_world_size=MagicMock(return_value=0),
            get_world_group=MagicMock(return_value=mock_group),
            get_tp_group=MagicMock(return_value=mock_group),
        ),
    ):
        yield mock_group


def _setup_kv_transfer_request(
    request, remote_host="127.0.0.1", fake_port=4789, fake_transfer_id="0"
):
    """Setup KV transfer parameters for a request."""
    request.kv_transfer_params.update(
        {
            "transfer_id": fake_transfer_id,
            "remote_notify_port": fake_port,
            "remote_block_ids": None,
            "remote_host": remote_host,
            "remote_port": fake_port,
            "remote_handshake_port": fake_port,
            "remote_engine_id": "test_engine",
        }
    )
    zmq_addr = f"host:{remote_host},handshake:{fake_port},notify:{fake_port}"
    fake_uuid = uuid.uuid4().hex
    request.request_id = (
        f"___prefill_addr_{zmq_addr}___decode_addr_{zmq_addr}_{fake_uuid}"
    )
    return request


def _write_consumer_scheduler_for_finished_request(tp_size: int = 2):
    scheduler = MoRIIOConnectorScheduler.__new__(MoRIIOConnectorScheduler)
    scheduler.is_producer = False
    scheduler.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={})
    scheduler.mode = MoRIIOMode.WRITE
    scheduler.tp_size = tp_size
    scheduler._has_mamba = False
    scheduler._reqs_need_recv = {}
    scheduler.transfer_id_to_request_id = {}
    scheduler._write_recvs_in_flight = {}
    scheduler.unmap_request_id = MagicMock()  # type: ignore[method-assign]
    return scheduler


def _write_producer_scheduler(block_size: int = 1) -> Any:
    """Bare WRITE-mode PRODUCER scheduler exercising the save path without a
    real engine/RDMA stack. Uses a single full-attention KV group (index 0)."""
    scheduler = MoRIIOConnectorScheduler.__new__(MoRIIOConnectorScheduler)
    scheduler.mode = MoRIIOMode.WRITE
    scheduler.is_producer = True
    scheduler.block_size = block_size
    scheduler._has_mamba = False
    scheduler.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
    )
    scheduler.blocks_per_sw = [0]
    scheduler._group_block_sizes = [block_size]
    scheduler.transfer_id_to_request_id = {}
    scheduler._reqs_need_recv = {}
    scheduler._reqs_need_abort = {}
    scheduler._reqs_need_save = {}
    scheduler._reqs_need_pending_save = {}
    scheduler._req_kv_params = {}
    scheduler._reqs_need_send = {}
    return scheduler


def _spec_kv_params(transfer_id: str = "xfer-spec") -> dict[str, Any]:
    # request_id embeds no zmq address, so add_new_req resolves the peer here.
    return {
        "transfer_id": transfer_id,
        "remote_engine_id": "remote-engine",
        "remote_block_ids": [],
        "remote_host": "127.0.0.1",
        "remote_handshake_port": 5000,
        "remote_notify_port": 5001,
    }


def _build_meta(
    scheduler: Any, req_ids=None, new_block_ids=None, num_scheduled_tokens=None
) -> Any:
    # Final-chunk detection reads num_scheduled_tokens, so expose it.
    scheduler_output = SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=req_ids or [],
            new_block_ids=new_block_ids or [],
        ),
        num_scheduled_tokens=num_scheduled_tokens or {},
    )
    return scheduler.build_connector_meta(scheduler_output)


def test_write_mode_does_not_reload_remote_kv_after_preemption():
    scheduler = _write_consumer_scheduler_for_finished_request()
    request = create_request(request_id=1, num_tokens=32, do_remote_prefill=True)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (32, True)

    assert request.kv_transfer_params is not None
    request.kv_transfer_params["do_remote_prefill"] = False
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)


class FakeMoRIIOWrapper:
    # A fake MoRIIOWrapper for testing purposes
    def __init__(self, *args, **kwargs):
        pass

    def set_moriio_engine(self, moriio_engine):
        pass

    def set_backend_type(self, backend_type):
        pass

    def get_agent_metadata(self):
        pass

    def register_remote_engine(self, remote_packed_engine_metadata):
        pass

    def register_local_tensor(self, tensor: torch.Tensor):
        pass

    def get_unpack_memory_metadata(self, packed_memory_metadata):
        pass

    def build_session(self, local_memory_metadata, remote_memory_metadata):
        pass

    def read_remote_data(
        self, transfer_size_byte, local_offset=0, remote_offset=0, session=None
    ):
        pass

    def write_remote_data(
        self, transfer_size_byte, local_offset=0, remote_offset=0, session=None
    ):
        pass

    def write_remote_data_single(
        self, transfer_size_byte, local_offset=0, remote_offset=0, sess_idx=0
    ):
        pass

    def waiting_for_transfer_complete(self):
        pass

    def async_wait_reqid(self):
        pass

    def _handle_message(self, msg: bytes):
        pass

    def _handle_structured_message(self, data: dict):
        pass

    def _handle_completion_message(self, msg: str):
        pass

    def send_notify(
        self,
        req_ids,
        remote_ip,
        remote_port,
        message_type=None,
        message_fields=None,
    ):
        pass

    def pop_finished_req_ids(self):
        pass

    def pop_finished_write_req_ids(self):
        pass

    def shutdown(self):
        pass


class FakeMoRIIOConnectorWorker(MoRIIOConnectorWorker):
    # Define a fake remote engine id for testing
    REMOTE_ENGINE_ID = "remote_engine"

    def __init__(
        self,
        vllm_config,
        engine_id,
        *args,
        hand_shake_latency: float = 1.8,
        kv_cache_layout="LBHNC",
        kv_cache_config=None,
        **kwargs,
    ):
        super().__init__(
            vllm_config, engine_id, kv_cache_config or _make_test_kv_cache_config()
        )


def create_vllm_config(
    model: str = "facebook/opt-125m",
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 64,
    block_size: int = 16,
    max_model_len: int = 10000,
    enable_chunked_prefill: bool = True,
    enable_permute_local_kv: bool = False,
    role="kv_consumer",
    read_mode: bool = False,
) -> VllmConfig:
    """Initialize VllmConfig for testing."""
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=enable_chunked_prefill,
        is_encoder_decoder=False,
    )
    model_config = ModelConfig(model=model, dtype="bfloat16", seed=42)
    # Cache config, optionally force APC
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    # These tests exercise connector setup, not real RDMA transfer (MoRI wrapper is
    # mocked), so we can use any backend without affecting test validity. Use xGMI to
    # avoid requiring RNICs in CI.
    kv_transfer_config = KVTransferConfig(
        kv_connector="MoRIIOConnector",
        kv_role=role,
        enable_permute_local_kv=enable_permute_local_kv,
        kv_connector_extra_config={"read_mode": read_mode, "backend": "xgmi"},
    )
    return VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        kv_transfer_config=kv_transfer_config,
        device_config=DeviceConfig("cpu"),
    )


def test_write_mode_saves_local_block_ids():
    """Write mode records local block ids in MoRIIOConnectorMetadata.reqs_to_save."""
    # Setup Scheduler and Request
    vllm_config = create_vllm_config(role="kv_producer")
    scheduler = create_scheduler(vllm_config)

    # 2 Full Blocks and 1 Half Block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_decode=True,
        do_remote_prefill=False,
    )

    # Setup KV transfer params and embed ZMQ addrs in request_id before
    # adding to scheduler so the ID is consistent everywhere.
    request = _setup_kv_transfer_request(request)
    request_id = request.request_id

    scheduler.add_request(request)

    # Remote Prefill, triggers MoRIIOConnectorMetadata.
    scheduler_output = scheduler.schedule()
    kv_connector_metadata = scheduler_output.kv_connector_metadata
    assert kv_connector_metadata is not None, "kv_connector_metadata is None"
    assert isinstance(kv_connector_metadata, MoRIIOConnectorMetadata)

    assert len(kv_connector_metadata.reqs_to_save) == 1, (
        "Unexpected number of reqs_to_save"
    )
    assert len(kv_connector_metadata.reqs_to_recv) == 0, (
        "Unexpected number of reqs_to_recv"
    )
    assert len(kv_connector_metadata.reqs_to_send) == 0, (
        "Unexpected number of reqs_to_send"
    )
    assert request_id in kv_connector_metadata.reqs_to_save, (
        "Request ID not in reqs_to_save"
    )
    req_meta = kv_connector_metadata.reqs_to_save[request_id]

    assert tuple(req_meta.local_block_ids) == scheduler.kv_cache_manager.get_block_ids(
        request_id
    )


def test_write_mode_with_chunked_prefill_saves_local_block_ids():
    """Write mode with chunked prefill still records correct local block ids."""
    # Setup Scheduler and Request
    MAX_NUM_BATCHED_TOKENS = 64
    NUM_TOKENS = MAX_NUM_BATCHED_TOKENS * 2 + MAX_NUM_BATCHED_TOKENS // 2

    vllm_config = create_vllm_config(
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS, role="kv_producer"
    )
    BLOCK_SIZE = vllm_config.cache_config.block_size

    scheduler = create_scheduler(vllm_config)

    # 2 Full Blocks and 1 Half Block.

    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_decode=True,
        do_remote_prefill=False,
    )

    # Setup KV transfer params and embed ZMQ addrs in request_id before
    # adding to scheduler so the ID is consistent everywhere.
    request = _setup_kv_transfer_request(request)
    request_id = request.request_id

    scheduler.add_request(request)

    # Remote Prefill with chunked prefill, triggers multiple schedules.
    expected_counts = [(0, 0, 0), (0, 0, 0), (1, 0, 0)]
    kv_connector_metadata = None
    for _, (expected_save, expected_recv, expected_send) in enumerate(expected_counts):
        scheduler_output = scheduler.schedule()
        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert isinstance(kv_connector_metadata, MoRIIOConnectorMetadata)

        assert len(kv_connector_metadata.reqs_to_save) == expected_save
        assert len(kv_connector_metadata.reqs_to_recv) == expected_recv
        assert len(kv_connector_metadata.reqs_to_send) == expected_send
    assert kv_connector_metadata is not None, "kv_connector_metadata is None"
    assert isinstance(kv_connector_metadata, MoRIIOConnectorMetadata)
    assert request_id in kv_connector_metadata.reqs_to_save, (
        "Request ID not in reqs_to_save"
    )
    req_meta = kv_connector_metadata.reqs_to_save[request_id]

    assert tuple(req_meta.local_block_ids) == scheduler.kv_cache_manager.get_block_ids(
        request_id
    )


def test_read_mode_loads_remote_block_ids():
    """Read mode loads remote block ids into local cache mapping."""
    # Setup Scheduler and Request
    vllm_config = create_vllm_config(role="kv_consumer", read_mode=True)
    scheduler = create_scheduler(vllm_config)

    # 2 Full Blocks and 1 Half Block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_decode=False,
        do_remote_prefill=True,
    )

    # Setup KV transfer params and embed ZMQ addrs in request_id before
    # adding to scheduler so the ID is consistent everywhere.
    request = _setup_kv_transfer_request(request)
    request_id = request.request_id

    scheduler.add_request(request)
    request.kv_transfer_params["remote_block_ids"] = [[100, 101, 102]]

    # Remote Prefill, triggers MoRIIOConnectorMetadata.

    scheduler_output = scheduler.schedule()
    kv_connector_metadata = scheduler_output.kv_connector_metadata
    assert kv_connector_metadata is not None, "kv_connector_metadata is None"
    assert isinstance(kv_connector_metadata, MoRIIOConnectorMetadata), (
        "kv_connector_metadata is not MoRIIOConnectorMetadata"
    )
    assert len(kv_connector_metadata.reqs_to_save) == 0, (
        "Unexpected number of reqs_to_save"
    )
    assert len(kv_connector_metadata.reqs_to_recv) == 1, (
        "Unexpected number of reqs_to_recv"
    )
    assert len(kv_connector_metadata.reqs_to_send) == 0, (
        "Unexpected number of reqs_to_send"
    )
    assert request_id in kv_connector_metadata.reqs_to_recv, (
        "Request ID not in reqs_to_recv"
    )
    req_meta = kv_connector_metadata.reqs_to_recv[request_id]

    assert tuple(req_meta.local_block_ids) == scheduler.kv_cache_manager.get_block_ids(
        request_id
    )


@pytest.mark.parametrize(
    ("transfer_id", "extra_params", "expected_notifications"),
    [
        pytest.param(
            "xfer-7",
            {"remote_host": "127.0.0.1", "remote_notify_port": 7000},
            [
                ("xfer-7", "127.0.0.1", 7000),
                ("xfer-7", "127.0.0.1", 7001),
            ],
            id="address-available",
        ),
        pytest.param("xfer-8", {}, [], id="address-unavailable-plain-id"),
    ],
)
def test_write_mode_finished_before_alloc_releases_prefill_blocks(
    transfer_id, extra_params, expected_notifications
):
    scheduler = _write_consumer_scheduler_for_finished_request(tp_size=2)
    notifications = []
    scheduler._send_transfer_release = lambda transfer_id, host, port: (
        notifications.append((transfer_id, host, port))
    )
    request = create_request(request_id=7, do_remote_prefill=True)
    request.request_id = "plain-decode-id"
    request.kv_transfer_params = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "transfer_id": transfer_id,
    } | extra_params

    delay_free, new_params = scheduler.request_finished(request, block_ids=[])

    assert not delay_free
    assert new_params is None
    assert request.kv_transfer_params["do_remote_prefill"] is False
    assert scheduler._reqs_need_recv == {}
    assert notifications == expected_notifications


def test_send_transfer_release_sends_structured_release_message():
    scheduler = _write_consumer_scheduler_for_finished_request()
    path = make_zmq_path("tcp", "127.0.0.1", 7000)
    sock = MagicMock()
    scheduler.paths = {path: sock}

    scheduler._send_transfer_release("xfer-7", "127.0.0.1", 7000)

    payload = sock.send.call_args.args[0]
    # Unlike the READ-mode release in _pop_done_transfers, which every decode
    # rank sends, the decode scheduler sends this one once per prefill rank on
    # behalf of all decode ranks (the fixture's tp_size is 2), so the prefill
    # rank must count it as its only ACK.
    assert msgspec.msgpack.decode(payload) == {
        "type": "release",
        "transfer_id": "xfer-7",
        "consumer_tp_size": 1,
    }


@pytest.mark.skipif(
    not aiter_available, reason="Requires aiter package for ROCm FlashAttention backend"
)
def test_register_kv_caches(mock_parallel_groups):
    """Test that MoRIIOConnector.register_kv_caches correctly registers kv caches."""
    ROLE = "kv_consumer"
    IP = get_ip()
    vllm_config = create_vllm_config(role=ROLE)
    DEFAULT_PORT = 6301
    TP_RANK = 0
    DP_RANK = 0
    # Create test kv cache tensors using KVCacheSpec layout
    shape = compute_layer_kv_cache_shape_bytes(
        AttentionSpec(block_size=16, num_kv_heads=4, head_size=64, dtype=torch.float16),
        2,
    )
    shared_tensor = torch.zeros(*shape, dtype=torch.int8).view(torch.float16)
    unique_tensor = torch.zeros(*shape, dtype=torch.int8).view(torch.float16)
    kv_caches = {
        "layer0": shared_tensor,
        "layer1": unique_tensor,
        "layer2": shared_tensor,
    }

    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector.threading.Event"
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector.threading.Thread"
        ),
    ):
        # Create connector
        assert vllm_config.kv_transfer_config is not None
        vllm_config.kv_transfer_config.kv_connector_extra_config.update(
            {
                "proxy_ip": "127.0.0.1",
                "proxy_ping_port": 12345,
                "http_port": 12346,
            }
        )

        with set_current_vllm_config(vllm_config):
            connector = MoRIIOConnector(
                vllm_config,
                KVConnectorRole.WORKER,
                _make_test_kv_cache_config(),
            )
            connector.connector_worker = FakeMoRIIOConnectorWorker(
                vllm_config, connector.engine_id, hand_shake_latency=0
            )

        from mori.io import (
            MemoryDesc,
        )

        # Execute register_kv_caches
        connector.register_kv_caches(kv_caches)

        # Verify that the MemoryDesc stored in layer_name_to_local_kv_cache_metadata
        assert (
            shared_tensor.data_ptr()
            == MemoryDesc.unpack(
                connector.connector_worker.layer_name_to_local_kv_cache_metadata[
                    "layer0"
                ][0]
            ).data
        )
        assert (
            unique_tensor.data_ptr()
            == MemoryDesc.unpack(
                connector.connector_worker.layer_name_to_local_kv_cache_metadata[
                    "layer1"
                ][0]
            ).data
        )
        assert (
            shared_tensor.data_ptr()
            == MemoryDesc.unpack(
                connector.connector_worker.layer_name_to_local_kv_cache_metadata[
                    "layer2"
                ][0]
            ).data
        )

        # Verify engine keys
        expected_engine_key = f"{ROLE[3:]}:{IP}:{DEFAULT_PORT}:tp{TP_RANK}:dp{DP_RANK}"
        assert (
            MemoryDesc.unpack(
                connector.connector_worker.layer_name_to_local_kv_cache_metadata[
                    "layer0"
                ][0]
            ).engine_key
            == expected_engine_key
        )


@pytest.mark.skipif(
    not aiter_available, reason="Requires aiter package for ROCm FlashAttention backend"
)
def test_moriio_handshake_returns_metadata(mock_parallel_groups):
    """MoRIIO handshake socket returns valid agent metadata over ZMQ."""
    ROLE = "kv_consumer"
    vllm_config = create_vllm_config(role=ROLE)
    # Create test kv cache tensors using KVCacheSpec layout
    shape = compute_layer_kv_cache_shape_bytes(
        AttentionSpec(block_size=16, num_kv_heads=4, head_size=64, dtype=torch.float16),
        2,
    )
    shared_tensor = torch.zeros(*shape, dtype=torch.int8).view(torch.float16)
    unique_tensor = torch.zeros(*shape, dtype=torch.int8).view(torch.float16)
    kv_caches = {
        "layer0": shared_tensor,
        "layer1": unique_tensor,
        "layer2": shared_tensor,
    }

    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine.MoRIIOWrapper",
            FakeMoRIIOWrapper,
        ),
    ):
        handshake_port = _find_free_port()
        # Create connector
        assert vllm_config.kv_transfer_config is not None
        vllm_config.kv_transfer_config.kv_connector_extra_config.update(
            {
                "proxy_ip": "127.0.0.1",
                "proxy_ping_port": 12345,
                "http_port": 12346,
                "handshake_port": handshake_port,
            }
        )
        with set_current_vllm_config(vllm_config):
            connector = MoRIIOConnector(
                vllm_config,
                KVConnectorRole.WORKER,
                _make_test_kv_cache_config(),
            )

        # Execute register_kv_caches
        connector.register_kv_caches(kv_caches)

        # Connect to handshake socket and request metadata
        path = make_zmq_path("tcp", "127.0.0.1", handshake_port)
        with zmq_ctx(zmq.DEALER, path) as sock:
            sock.send(MoRIIOConstants.GET_META_MSG)
            received_frame = sock.recv_multipart()

            if len(received_frame) != 2 or received_frame[0] != b"":
                raise ValueError(f"Unexpected frame! {received_frame = }")

            metadata_bytes = received_frame[1]
            decoder = msgspec.msgpack.Decoder(MoRIIOAgentMetadata)
            metadata = decoder.decode(metadata_bytes)
            assert isinstance(metadata, MoRIIOAgentMetadata), (
                "Decoded metadata is not MoRIIOAgentMetadata"
            )


def test_moriio_handshake_listener_survives_bad_messages_and_stops():
    """A malformed or unknown message must not kill the P-side handshake
    listener (it would accept no new handshakes until restart), each handshake
    must send the current tensor metadata, and
    MoRIIOConnectorWorker.shutdown() must end the thread."""
    metadata = MoRIIOAgentMetadata(
        engine_id="engine-p",
        agent_metadata=b"agent",
        kv_caches_base_addr=[0],
        num_blocks=1,
        block_len=1,
        attn_backend_name="TEST",
    )
    layer_metadata = {"layer0": [b"meta0"]}
    port = _find_free_port()
    ready_event = threading.Event()
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._stop_event = threading.Event()
    listener = threading.Thread(
        target=MoRIIOConnectorWorker._moriio_handshake_listener,
        args=(metadata, ready_event, worker._stop_event, port, 0, 0, layer_metadata),
        daemon=True,
    )
    worker._moriio_handshake_listener_t = listener
    listener.start()
    try:
        assert ready_event.wait(timeout=10)

        path = make_zmq_path("tcp", "127.0.0.1", port)
        with zmq_ctx(zmq.DEALER, path) as sock:
            sock.setsockopt(zmq.RCVTIMEO, 10_000)
            sock.send_multipart([b"too", b"many", b"frames"])
            sock.send(b"not_a_handshake_msg")
            sock.send(MoRIIOConstants.GET_META_MSG)

            _, engine_meta = sock.recv_multipart()
            _, tensor_meta = sock.recv_multipart()

            assert (
                msgspec.msgpack.decode(engine_meta, type=MoRIIOAgentMetadata)
                == metadata
            )
            assert msgpack.loads(tensor_meta) == layer_metadata

            # Regions re-registered in place (e.g. after a wake-up) must reach
            # the next handshake.
            layer_metadata["layer0"] = [b"meta1"]
            sock.send(MoRIIOConstants.GET_META_MSG)
            sock.recv_multipart()
            _, tensor_meta = sock.recv_multipart()
            assert msgpack.loads(tensor_meta) == {"layer0": [b"meta1"]}

        # shutdown() joins without a timeout; run it on a helper thread so a
        # listener that ignores the stop event fails the test instead of
        # hanging the suite.
        shutdown = threading.Thread(target=worker.shutdown, daemon=True)
        shutdown.start()
        shutdown.join(timeout=10)
        assert not shutdown.is_alive(), "shutdown() did not return"
        assert not listener.is_alive()
        assert worker._moriio_handshake_listener_t is None
    finally:
        worker._stop_event.set()
        listener.join(timeout=10)


def test_resolve_host_ip_prefers_extra_config():
    """An explicit `host_ip` in kv_connector_extra_config overrides get_ip()
    (so an external router can advertise a routable/internal address); an
    absent or empty value falls back to get_ip()."""
    assert resolve_host_ip({"host_ip": "10.0.0.7"}) == "10.0.0.7"

    fallback = get_ip()
    assert resolve_host_ip({}) == fallback
    assert resolve_host_ip({"host_ip": ""}) == fallback


def test_write_mode_excludes_spec_lookahead_blocks():
    # The save path must record only the prompt blocks, clamping off the
    # trailing lookahead blocks decode never allocates.
    set_role(ROLE.PRODUCER)
    scheduler = _write_producer_scheduler(block_size=1)

    req_id = "req-spec"
    prompt_blocks = [10, 11, 12, 13, 14, 15, 16, 17]
    lookahead_blocks = [18, 19, 20]
    local_block_ids = [prompt_blocks + lookahead_blocks]

    # block_size=1 => num_prompt_tokens == prompt block count, all scheduled in
    # this single chunk, so final-chunk detection fires.
    num_prompt_tokens = len(prompt_blocks)
    req = SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=num_prompt_tokens,
        num_computed_tokens=0,
        kv_transfer_params=_spec_kv_params(),
    )
    scheduler._reqs_need_save[req_id] = (req, local_block_ids)
    scheduler._req_kv_params[req_id] = _spec_kv_params()

    meta = _build_meta(scheduler, num_scheduled_tokens={req_id: num_prompt_tokens})

    assert isinstance(meta, MoRIIOConnectorMetadata)
    assert req_id in meta.reqs_to_save
    saved = meta.reqs_to_save[req_id]
    assert saved.local_block_ids == [prompt_blocks]


def test_write_mode_chunked_prefill_clamps_spec_lookahead_blocks():
    # Non-final chunks are buffered untouched; lookahead blocks are only clamped
    # on the final-chunk save.
    set_role(ROLE.PRODUCER)
    scheduler = _write_producer_scheduler(block_size=1)

    req_id = "req-spec-chunked"
    num_prompt_tokens = 8
    first_chunk = [10, 11, 12, 13]
    final_chunk = [14, 15, 16, 17, 18, 19, 20]  # 4 prompt + 3 lookahead
    prompt_blocks = [10, 11, 12, 13, 14, 15, 16, 17]

    req = SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=num_prompt_tokens,
        num_computed_tokens=0,
        kv_transfer_params=_spec_kv_params(),
    )

    # Step 1: first chunk (4 of 8 tokens) is buffered, not saved.
    scheduler._reqs_need_save[req_id] = (req, [first_chunk])
    scheduler._req_kv_params[req_id] = _spec_kv_params()
    meta_step1 = _build_meta(scheduler, num_scheduled_tokens={req_id: 4})
    assert req_id not in meta_step1.reqs_to_save
    assert req_id in scheduler._reqs_need_pending_save
    assert scheduler._reqs_need_pending_save[req_id][1] == [first_chunk]

    # Step 2: final chunk (computed 4 + scheduled 4 >= 8) assembles the full
    # local set, clamps the lookahead, and records only the prompt blocks.
    req.num_computed_tokens = 4
    meta_step2 = _build_meta(
        scheduler,
        req_ids=[req_id],
        new_block_ids=[[final_chunk]],
        num_scheduled_tokens={req_id: 4},
    )
    assert req_id in meta_step2.reqs_to_save
    assert meta_step2.reqs_to_save[req_id].local_block_ids == [prompt_blocks]
    assert req_id not in scheduler._reqs_need_pending_save


@pytest.mark.parametrize(
    ("block_size", "num_prompt_tokens", "num_prompt_blocks"),
    [
        # block_size=4: exact multiple (2 full blocks) and non-multiple (3 blocks,
        # last one partial).
        pytest.param(4, 8, 2, id="bs4-exact-multiple"),
        pytest.param(4, 9, 3, id="bs4-non-multiple"),
        # block_size=16: exact multiple (2 full blocks) and non-multiple (3
        # blocks, last one partial).
        pytest.param(16, 32, 2, id="bs16-exact-multiple"),
        pytest.param(16, 40, 3, id="bs16-non-multiple"),
    ],
)
def test_write_mode_clamps_prompt_blocks_with_block_size_gt_1(
    block_size, num_prompt_tokens, num_prompt_blocks
):
    # With block_size > 1 the clamp must keep exactly
    # ceil(num_prompt_tokens / block_size) prompt blocks and drop the tail.
    set_role(ROLE.PRODUCER)
    scheduler = _write_producer_scheduler(block_size=block_size)

    req_id = f"req-bs{block_size}-{num_prompt_tokens}"
    prompt_blocks = list(range(10, 10 + num_prompt_blocks))
    lookahead_blocks = [10 + num_prompt_blocks]
    local_block_ids = [prompt_blocks + lookahead_blocks]

    req = SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=num_prompt_tokens,
        num_computed_tokens=0,
        kv_transfer_params=_spec_kv_params(),
    )
    scheduler._reqs_need_save[req_id] = (req, local_block_ids)
    scheduler._req_kv_params[req_id] = _spec_kv_params()

    meta = _build_meta(scheduler, num_scheduled_tokens={req_id: num_prompt_tokens})

    assert isinstance(meta, MoRIIOConnectorMetadata)
    assert req_id in meta.reqs_to_save
    assert len(prompt_blocks) == num_prompt_blocks
    assert meta.reqs_to_save[req_id].local_block_ids == [prompt_blocks]


def test_write_mode_defers_save_until_prompt_complete_with_lookahead():
    # Under speculative decoding the producer reserves lookahead blocks beyond
    # the last-scheduled prompt token, inflating the accumulated block count on
    # a non-final chunk. Token-progress detection must keep deferring until the
    # prompt is complete, where the lookahead is clamped off.
    #
    # block_size=1, num_prompt_tokens=10, chunk=4, num_lookahead=3: after 8
    # prompt tokens the producer holds 8 + 3 = 11 blocks, but token progress
    # 8 < 10 must keep waiting until the final chunk completes tokens 9-10.
    set_role(ROLE.PRODUCER)
    scheduler = _write_producer_scheduler(block_size=1)

    req_id = "req-lookahead-final-chunk"
    num_prompt_tokens = 10

    chunk1_blocks = [100, 101, 102, 103]  # prompt tokens 1-4
    chunk2_blocks = [104, 105, 106, 107, 108, 109, 110]  # 4 prompt + 3 lookahead
    prompt_blocks = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]

    req = SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=num_prompt_tokens,
        num_computed_tokens=0,
        kv_transfer_params=_spec_kv_params(),
    )
    scheduler._req_kv_params[req_id] = _spec_kv_params()

    # Chunk 1 (tokens 1-4): computed 0 + scheduled 4 < 10 -> buffered.
    scheduler._reqs_need_save[req_id] = (req, [chunk1_blocks])
    meta1 = _build_meta(scheduler, num_scheduled_tokens={req_id: 4})
    assert req_id not in meta1.reqs_to_save, "chunk 1 must not be saved"
    assert req_id in scheduler._reqs_need_pending_save
    assert scheduler._reqs_need_pending_save[req_id][1] == [chunk1_blocks]

    # Chunk 2 (tokens 5-8) inflates the buffered count to 11 via lookahead, but
    # token progress 4 + 4 = 8 < 10 keeps the request deferred.
    req.num_computed_tokens = 4
    meta2 = _build_meta(
        scheduler,
        req_ids=[req_id],
        new_block_ids=[[chunk2_blocks]],
        num_scheduled_tokens={req_id: 4},
    )
    assert req_id not in meta2.reqs_to_save, (
        "second-to-last chunk saved prematurely despite incomplete prompt"
    )
    assert req_id in scheduler._reqs_need_pending_save
    assert scheduler._reqs_need_pending_save[req_id][1] == [
        chunk1_blocks + chunk2_blocks
    ]

    # Final chunk (tokens 9-10, no new blocks): computed 8 + scheduled 2 >= 10
    # emits the save with the trailing lookahead block clamped off.
    req.num_computed_tokens = 8
    meta3 = _build_meta(
        scheduler,
        req_ids=[req_id],
        new_block_ids=[None],
        num_scheduled_tokens={req_id: 2},
    )
    assert req_id in meta3.reqs_to_save, "final chunk must emit the WRITE save"
    assert meta3.reqs_to_save[req_id].local_block_ids == [prompt_blocks]
    assert req_id not in scheduler._reqs_need_pending_save


def test_clamp_to_prompt_blocks_clamps_each_group_by_its_own_block_size():
    # Two full-attention groups with different block sizes are each clamped to
    # their own prompt-block count; a sliding-window group is left untouched.
    scheduler = MoRIIOConnectorScheduler.__new__(MoRIIOConnectorScheduler)
    scheduler.blocks_per_sw = [0, 0, 3]
    scheduler._has_mamba = False
    scheduler._group_block_sizes = [16, 32, 16]

    req = SimpleNamespace(num_prompt_tokens=40)
    block_ids = [
        [0, 1, 2, 3, 4],  # ceil(40/16)=3 -> clamp to 3
        [10, 11, 12],  # ceil(40/32)=2 -> clamp to 2
        [20, 21, 22, 23, 24],  # sliding-window -> untouched
    ]
    clamped = scheduler._clamp_to_prompt_blocks(req, block_ids)
    assert clamped == [[0, 1, 2], [10, 11], [20, 21, 22, 23, 24]]


def _make_hybrid_kv_cache_config() -> KVCacheConfig:
    """One full-attention group + one sliding-window group (Gemma-like)."""
    full_spec = AttentionSpec(
        block_size=16, num_kv_heads=4, head_size=64, dtype=torch.float16
    )
    sw_spec = sliding_window_layer(
        block_size=16,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
        sliding_window=32,
    )
    num_blocks = 2
    page = full_spec.page_size_bytes
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * num_blocks * page,
                layers=["full0", "sw0"],
                layer_stride=num_blocks * page,
                block_stride=page,
            )
        ],
        kv_cache_groups=[
            make_kv_cache_group(["full0"], full_spec),
            make_kv_cache_group(["sw0"], sw_spec),
        ],
    )


def _make_sliding_window_only_kv_cache_config() -> KVCacheConfig:
    """A uniform sliding-window model (e.g. Mistral-7B): the single group is a
    sliding-window group, so HMA is not required once hybrid management is
    disabled, yet the spec guard still applies."""
    sw_spec = sliding_window_layer(
        block_size=16,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
        sliding_window=32,
    )
    num_blocks = 2
    page = sw_spec.spec.page_size_bytes
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * page,
                layers=["sw0"],
                layer_stride=num_blocks * page,
                block_stride=page,
            )
        ],
        kv_cache_groups=[
            make_kv_cache_group(["sw0"], sw_spec),
        ],
    )


def _read_scheduler(
    kv_cache_config: KVCacheConfig, disable_hma: bool = False
) -> MoRIIOConnectorScheduler:
    vllm_config = create_vllm_config(role="kv_producer", read_mode=True)
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = disable_hma
    with set_current_vllm_config(vllm_config):
        connector = MoRIIOConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )
    assert connector.connector_scheduler is not None
    return connector.connector_scheduler


def test_hma_blocks_per_sw_two_groups():
    """A Full + SlidingWindow config runs with HMA and computes block budgets
    correctly"""
    scheduler = _read_scheduler(_make_hybrid_kv_cache_config())
    assert scheduler._is_hma_required is True
    # cdiv(32, 16) + 1 == 3 for the sliding-window group, 0 for full attention.
    assert scheduler.blocks_per_sw == [0, 3]


@pytest.mark.parametrize(
    "swa_enabled, disable_hma, expected_is_hma",
    [
        (True, False, True),  # sliding-window group present, HMA enabled
        (True, True, False),  # sliding-window group present but HMA disabled
        (False, False, False),  # full-attention only, HMA not needed
    ],
)
def test_is_hma_required(swa_enabled, disable_hma, expected_is_hma):
    """_is_hma_required tracks both the KV cache groups and the
    --disable-hybrid-kv-cache-manager flag. When HMA is off,
    get_exchange_clipped_blocks must be a no-op."""
    config = (
        _make_hybrid_kv_cache_config() if swa_enabled else _make_test_kv_cache_config()
    )
    scheduler = _read_scheduler(config, disable_hma=disable_hma)
    assert scheduler._is_hma_required is expected_is_hma
    if not expected_is_hma:
        blocks = [[1, 2, 3, 4, 5]]
        assert scheduler.get_exchange_clipped_blocks(blocks) == blocks


def test_transfer_disabled_hybrid_group_is_ignored():
    config = _make_hybrid_kv_cache_config()
    config.kv_cache_groups[1].enable_kv_transfer = False
    scheduler = _read_scheduler(config)

    assert scheduler._is_hma_required is False
    assert scheduler.get_exchange_clipped_blocks([[1, 2, 3], [20, 21, 22]]) == [
        [1, 2, 3]
    ]


def test_non_sliding_window_hybrid_is_rejected():
    """A hybrid group that is not sliding-window (e.g. chunked-local
    attention) must fail closed rather than be silently mistransferred."""
    full_spec = AttentionSpec(
        block_size=16, num_kv_heads=4, head_size=64, dtype=torch.float16
    )
    local_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
    )
    num_blocks = 2
    page = full_spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * num_blocks * page,
                layers=["full0", "local0"],
                layer_stride=num_blocks * page,
                block_stride=page,
            )
        ],
        kv_cache_groups=[
            make_kv_cache_group(["full0"], full_spec),
            make_kv_cache_group(
                ["local0"],
                local_spec,
                ChunkedLocalAttentionManager,
                ChunkedLocalAttentionManager.config(attention_chunk_size=32),
            ),
        ],
    )
    with pytest.raises(NotImplementedError, match="sliding-window hybrid"):
        _read_scheduler(config)


def test_get_exchange_clipped_blocks_clips_only_sw_group():
    """get_exchange_clipped_blocks keeps the full attn group intact and clips the
    sliding-window group to its window tail."""
    scheduler = _read_scheduler(_make_hybrid_kv_cache_config())
    full = [10, 11, 12, 13, 14]
    sw = [20, 21, 22, 23, 24]
    clipped = scheduler.get_exchange_clipped_blocks([full, sw])
    assert clipped[0] == full
    assert clipped[1] == [22, 23, 24]


def test_metadata_hma_block_ids_preserved_per_group():
    """add_new_req stores per-group (BlockIds) block lists unchanged for both
    read and write, so the hybrid group structure is retained."""
    metadata = MoRIIOConnectorMetadata()

    # Assume:
    # - Full-attention group (6 blocks) +
    # - sliding-window group already clipped to its window tail (3 blocks).
    fa_blocks = [0, 1, 2, 3, 4, 5]
    sw_blocks = [10, 11, 12]
    local_block_ids = [fa_blocks, sw_blocks]
    remote_block_ids = [[100, 101, 102, 103, 104, 105], [200, 201, 202]]

    base_params = {
        "remote_engine_id": "remote-engine",
        "remote_host": "127.0.0.1",
        "remote_handshake_port": 6301,
        "remote_notify_port": 61005,
        "remote_block_ids": remote_block_ids,
    }

    # Read mode: both local and remote ids stay per-group.
    metadata.add_new_req(
        request_id="recv-req",
        local_block_ids=local_block_ids,
        kv_transfer_params={**base_params, "transfer_id": "recv-req"},
    )
    recv_meta = metadata.reqs_to_recv["recv-req"]
    assert recv_meta.local_block_ids == [fa_blocks, sw_blocks]
    assert recv_meta.remote_block_ids == remote_block_ids

    # Write mode: the decode peer allocates its own blocks, so #remote_block_ids may
    # be empty, Local group structure is kept.
    metadata.add_new_req(
        request_id="save-req",
        local_block_ids=local_block_ids,
        kv_transfer_params={
            **base_params,
            "transfer_id": "save-req",
            "remote_block_ids": [],
        },
        write_mode=True,
    )
    save_meta = metadata.reqs_to_save["save-req"]
    assert save_meta.local_block_ids == [fa_blocks, sw_blocks]
    assert save_meta.remote_block_ids == []


def test_single_group_path_unchanged():
    """A full attn config does not enable HMA and never clips blocks."""
    scheduler = _read_scheduler(_make_test_kv_cache_config())
    assert scheduler._is_hma_required is False
    assert scheduler.blocks_per_sw == [0]
    blocks = [[1, 2, 3, 4, 5]]
    assert scheduler.get_exchange_clipped_blocks(blocks) == blocks


def _fake_speculative_config(num_speculative_tokens: int = 1) -> SimpleNamespace:
    """Minimal speculative_config stand-in, enough for
    VllmConfig.num_lookahead_tokens."""
    return SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        speculator_config=SimpleNamespace(num_lookahead_tokens=num_speculative_tokens),
    )


def _spec_vllm_config() -> VllmConfig:
    vllm_config = create_vllm_config(role="kv_producer", read_mode=False)
    vllm_config.speculative_config = _fake_speculative_config()
    # HMA off: the path a uniform sliding-window model takes.
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = True
    return vllm_config


def test_spec_decode_allowed_with_sliding_window_groups_without_mamba():
    """Without Mamba, the WRITE-mode prompt-block clamp cuts sliding-window
    groups to the same span on both peers, so MoRIIO + speculative decoding
    no longer fails closed on sliding-window models (uniform SWA model with
    HMA disabled here). The Mamba hybrid case still fails closed:
    test_moriio_write_spec_swa.py::test_write_spec_swa_still_rejected_with_mamba."""
    vllm_config = _spec_vllm_config()
    with set_current_vllm_config(vllm_config):
        connector = MoRIIOConnector(
            vllm_config,
            KVConnectorRole.SCHEDULER,
            _make_sliding_window_only_kv_cache_config(),
        )
    assert connector.connector_scheduler is not None


def test_spec_decode_allowed_with_full_attention_only():
    """Full-attention-only models (e.g. GLM) do not trip the spec guard."""
    vllm_config = _spec_vllm_config()
    with set_current_vllm_config(vllm_config):
        connector = MoRIIOConnector(
            vllm_config,
            KVConnectorRole.SCHEDULER,
            _make_test_kv_cache_config(),
        )
    assert connector.connector_scheduler is not None


def test_spec_decode_allowed_with_sliding_window_in_read_mode():
    """The spec guard is WRITE-mode only; READ mode is unaffected."""
    vllm_config = create_vllm_config(role="kv_consumer", read_mode=True)
    vllm_config.speculative_config = _fake_speculative_config()
    with set_current_vllm_config(vllm_config):
        connector = MoRIIOConnector(
            vllm_config,
            KVConnectorRole.SCHEDULER,
            _make_hybrid_kv_cache_config(),
        )
    assert connector.connector_scheduler is not None


def test_hybrid_write_mode_accepts_sliding_window():
    """WRITE takes a sliding-window group without MLA (Gemma-like)."""
    vllm_config = create_vllm_config(role="kv_producer", read_mode=False)
    with set_current_vllm_config(vllm_config):
        connector = MoRIIOConnector(
            vllm_config,
            KVConnectorRole.SCHEDULER,
            _make_hybrid_kv_cache_config(),
        )
    assert connector.connector_scheduler._is_hma_required


@pytest.mark.parametrize("role", ["kv_consumer", "kv_producer"])
def test_write_sliding_window_stops_one_token_short(role):
    """D recomputes the last prompt token. With a 47-token prompt, a 32-token
    window and 16-token blocks, token 46 reads from position 15: loading 47
    tokens would leave block 0 a null slot. D loads 46 and P transfers 46."""
    vllm_config = create_vllm_config(role=role, read_mode=False)
    kv_cache_config = _make_sliding_window_only_kv_cache_config()
    kv_cache_config.hash_block_size = 16
    with set_current_vllm_config(vllm_config):
        connector = MoRIIOConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )
    scheduler = connector.connector_scheduler
    if role == "kv_producer":
        request = create_request(num_tokens=47, do_remote_decode=True)
        scheduler.on_new_request(request)
        assert request.num_prompt_tokens == 47
        assert scheduler._write_prompt_tokens(request) == 46
    else:
        request = create_request(num_tokens=47, do_remote_prefill=True)
        assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 46


def test_worker_layer_to_group_routing(mock_parallel_groups):
    """The worker maps every layer to its KV cache group correctly."""
    vllm_config = create_vllm_config(role="kv_consumer", read_mode=True)
    # Building the worker directly bypasses MoRIIOConnector._set_port_defaults,
    # so provide the ports manually.
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_connector_extra_config.update(
        {
            "http_port": 12346,
            "handshake_port": 12347,
            "notify_port": 12348,
        }
    )
    with set_current_vllm_config(vllm_config):
        worker = FakeMoRIIOConnectorWorker(
            vllm_config,
            "engine0",
            hand_shake_latency=0,
            kv_cache_config=_make_hybrid_kv_cache_config(),
        )
    assert worker.layer_to_group == {"full0": 0, "sw0": 1}


@pytest.mark.parametrize("read_mode", [False, True], ids=["write", "read"])
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_worker_accepts_decode_context_parallelism(
    mock_parallel_groups, monkeypatch, role, read_mode
):
    """Prefill and decode instances with the same DCP size start in either mode."""
    # The test model has no attention backend with DCP; an MLA model's would.
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector."
        "get_current_attn_backends",
        lambda vllm_config: [SimpleNamespace(get_name=lambda: "ROCM_AITER_MLA")],
    )
    vllm_config = create_vllm_config(role=role, read_mode=read_mode)
    vllm_config.parallel_config.decode_context_parallel_size = 2
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_connector_extra_config.update(
        {
            "http_port": _find_free_port(),
            "handshake_port": _find_free_port(),
            "notify_port": _find_free_port(),
        }
    )
    with set_current_vllm_config(vllm_config):
        worker = FakeMoRIIOConnectorWorker(vllm_config, "engine0", hand_shake_latency=0)
    assert (worker.dcp_size, worker.cp_kv_cache_interleave_size) == (2, 1)


def _pp_producer_config(pp_size: int, kv_cache_layout: str = "LBNHC") -> VllmConfig:
    vllm_config = create_vllm_config(role="kv_producer")
    vllm_config.parallel_config.pipeline_parallel_size = pp_size
    vllm_config.cache_config.kv_cache_layout = kv_cache_layout
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_connector_extra_config.update(
        {"http_port": 12346, "handshake_port": 12347, "notify_port": 12348}
    )
    return vllm_config


@pytest.mark.parametrize("pp_rank", [0, 2])
def test_pipeline_stage_has_its_own_engine_and_ports(mock_parallel_groups, pp_rank):
    """Stages of a PP producer must not share ports or a MoRI engine name."""
    vllm_config = _pp_producer_config(pp_size=4)
    with (
        set_current_vllm_config(vllm_config),
        patch.multiple(
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common",
            get_pipeline_model_parallel_rank=MagicMock(return_value=pp_rank),
            # mock_parallel_groups reports a TP size of 0; each stage here is TP1.
            get_tensor_model_parallel_world_size=MagicMock(return_value=1),
        ),
    ):
        worker = FakeMoRIIOConnectorWorker(vllm_config, "engine0", hand_shake_latency=0)

    # One TP rank per stage, so stage s sits at offset s.
    assert worker.side_channel_port == 12347 + pp_rank
    assert worker.notify_port == 12348 + pp_rank
    assert worker.moriio_engine is not None
    assert worker.moriio_engine.get_engine_desc().key.endswith(f":tp0:dp0:pp{pp_rank}")


@pytest.mark.parametrize(
    ("role", "read_mode"),
    [("kv_consumer", False), ("kv_producer", True), ("kv_both", False)],
)
def test_pipeline_parallel_only_on_a_write_producer(role, read_mode):
    vllm_config = create_vllm_config(role=role, read_mode=read_mode)
    vllm_config.parallel_config.pipeline_parallel_size = 2
    with (
        set_current_vllm_config(vllm_config),
        pytest.raises(NotImplementedError, match="pipeline_parallel_size > 1"),
    ):
        MoRIIOConnector(
            vllm_config, KVConnectorRole.SCHEDULER, _make_test_kv_cache_config()
        )


def test_pipeline_parallel_producer_runs_on_one_node():
    """The decode reaches every stage at the one host the instance advertises."""
    vllm_config = create_vllm_config(role="kv_producer")
    vllm_config.parallel_config.pipeline_parallel_size = 2
    vllm_config.parallel_config.nnodes = 2
    with (
        set_current_vllm_config(vllm_config),
        pytest.raises(NotImplementedError, match="one node"),
    ):
        MoRIIOConnector(
            vllm_config, KVConnectorRole.SCHEDULER, _make_test_kv_cache_config()
        )


def test_pipeline_stage_with_block_outermost_layout_needs_peer_strides(
    mock_parallel_groups,
):
    """A stage's packed block is smaller than the decode's, so it addresses the
    decode's blocks by the stride the decode advertises, and refuses a peer
    that does not advertise one."""
    vllm_config = _pp_producer_config(pp_size=2, kv_cache_layout="BLHNC")
    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common."
            "get_pipeline_model_parallel_rank",
            return_value=1,
        ),
    ):
        worker = FakeMoRIIOConnectorWorker(vllm_config, "engine0", hand_shake_latency=0)
    assert worker._block_stride_differs_from_peer
    peer = SimpleNamespace(attention_block_strides={"layer": 4096})
    assert worker._peer_block_stride("layer", peer) == 4096
    with pytest.raises(MoRIIOError, match="needs the peer's block stride"):
        worker._peer_block_stride("other", peer)


def test_dcp1_producer_follows_the_peers_dcp_sharding():
    """A DCP=1 producer cannot tell from its own specs which layers the decode
    shards: a draft that runs without DCP under a DCP target is replicated
    there, so it is written as plain blocks and is no non-MLA DCP layer."""
    mla = SimpleNamespace(dcp_sharded=True)
    draft = SimpleNamespace(dcp_sharded=True)
    worker = SimpleNamespace(
        layer_to_spec={"mla": mla, "draft": draft},
        kv_caches={"mla": None, "draft": None},
        _is_mla_cache_layer=lambda name: name == "mla",
    )
    worker._peer_shards_layer = lambda name, meta: (
        MoRIIOConnectorWorker._peer_shards_layer(worker, name, meta)
    )
    old_peer = SimpleNamespace(dcp_replicated_layers=[])
    new_peer = SimpleNamespace(dcp_replicated_layers=["draft"])
    assert MoRIIOConnectorWorker._non_mla_dcp_layer(worker, old_peer) == "draft"
    assert MoRIIOConnectorWorker._non_mla_dcp_layer(worker, new_peer) is None
    assert worker._peer_shards_layer("mla", new_peer)
    assert not worker._peer_shards_layer("draft", new_peer)
