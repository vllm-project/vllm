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
from vllm._aiter_ops import rocm_aiter_ops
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
    resolve_connector_config,
    resolve_worker_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config_report import (
    validate_settings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    BlockCopy,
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
    TransferPlan,
    TransferRegion,
    _build_pending_block_slice,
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
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.tent_config import (
    build_tent_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    _coalesce_copies,
    _contiguous_runs,
    _normalize_paired_block_order,
)
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionBackend
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    KVCacheTensor,
    KVCacheViews,
    MambaSpec,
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


def _single_layer_cache(layer=0):
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    group = make_kv_cache_group([f"model.layers.{layer}.self_attn"], spec)
    return _allocate_kv_caches([group], num_blocks=32)


def _single_layer_worker(vllm_config, layer=0):
    config, caches = _single_layer_cache(layer)
    with mooncake_register_worker(config, vllm_config=vllm_config) as (worker, _):
        worker.register_kv_caches(caches)
    return worker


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


def test_peer_layout_requires_unique_layer_names():
    worker = _packed_mla_worker([0])
    meta = worker._build_xfer_metadata({}, include_regions=True)
    meta.regions = meta.regions * 2
    for prepare in (worker._prepare_push_plan, worker._prepare_pull_plan):
        with pytest.raises(ValueError, match="Duplicate layer"):
            prepare(meta)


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


def test_plan_writes_separates_prefill_pp_layers():
    """Each PP stage writes only its columns of each wider destination row."""
    decoder = _packed_mla_worker([0, 1, 2, 3])
    meta = decoder._build_xfer_metadata({"d": ("x", [[1, 2]])}, include_regions=True)
    meta.remote_pp_size = 2
    for indices in ([0, 1], [2, 3]):
        producer = _packed_mla_worker(indices)
        plan = producer._prepare_push_plan(meta)
        send = SendBlockMeta("p", "x", [[2, 3]], asyncio.Event())
        src, dst, lengths, errors, msg = producer._plan_writes(
            [("d", send)], meta, plan
        )
        assert not errors and msg is None
        name = _layer_name(indices[0])
        source = producer.device_kv_caches[name]
        target = decoder.device_kv_caches[name]
        assert src.tolist() == [source[b].data_ptr() for b in (2, 3)]
        assert dst.tolist() == [target[b].data_ptr() for b in (1, 2)]
        assert lengths.tolist() == [2 * source[0].nbytes] * 2


@pytest.mark.asyncio
async def test_send_kv_to_decode_aligns_consumer_regions_by_layer_metadata(
    monkeypatch,
):
    """Producer sends its PP layer shard to the matching consumer layer address."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    vllm_config = _make_worker_vllm_config("kv_producer")

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        prefill_worker = _single_layer_worker(vllm_config, layer=1)
        (region,) = prefill_worker.registered_regions
        block_len = region.page_size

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
                msgspec.structs.replace(
                    region, base_addr=0xA000, layer_name="model.layers.0.self_attn"
                ),
                msgspec.structs.replace(region, base_addr=0xB000),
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
        np.testing.assert_array_equal(src_ptrs, [region.base_addr + 10 * block_len])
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

    assert tuple(req_meta.local_block_ids) == scheduler.kv_cache_manager.get_block_ids(
        request_id
    )


@pytest.mark.parametrize(
    ("extra_config", "may_load_foreign_kv"),
    [
        (None, True),
        ({"canonical_kv": True}, False),
        # Only a JSON true opts in; a string is not parsed.
        ({"canonical_kv": "false"}, True),
        ({"canonical_kv": 1}, True),
        ({"canonical_kv": "true"}, True),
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
def patch_worker_dependencies(*, launch_bootstrap=False):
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
            side_effect=should_launch_bootstrap_server if launch_bootstrap else None,
            return_value=False,
        ),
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
            "mock_make_zmq": mock_make_zmq,
            "mock_socket_object": mock_socket_object,
            "mock_async_client": mock_async_client,
            "mock_http_client": mock_http_client_instance,
        }


def _region(
    base: int,
    *,
    block_stride: int = 256,
    page_size: int | None = None,
    layer_name: str = "layer",
    group_index: int = 0,
    row_offset: int = 0,
) -> TransferRegion:
    return TransferRegion(
        layer_name,
        base,
        block_stride,
        page_size or block_stride,
        group_index,
        row_offset,
    )


def _test_plan(local, remote, splits=(1,), mamba=()):
    copies = _coalesce_copies(
        [
            (src, dst, [BlockCopy.from_range(src, dst, (0, 0, src.page_size))])
            for src, dst in zip(local, remote, strict=True)
        ],
    )
    return TransferPlan(copies, tuple(splits), frozenset(mamba))


def _xfer_meta(
    regions: list[TransferRegion],
    req_blocks: dict,
) -> MooncakeXferMetadata:
    return MooncakeXferMetadata(
        remote_hostname="consumer-host",
        remote_port=54321,
        remote_tp_size=1,
        remote_tp_rank=0,
        physical_blocks_per_group=[1]
        * (max((r.group_index for r in regions), default=-1) + 1),
        req_blocks=req_blocks,
        regions=regions,
    )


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


@pytest.mark.parametrize("array_api", ["available", "missing", "not_callable"])
@pytest.mark.parametrize("base_addr", [0x1000, 0xFF00000000200000])
def test_transfer_arrays_and_legacy_list_fallback(monkeypatch, array_api, base_addr):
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
            src, dst, lengths, errors, error = worker._plan_writes(
                [("d-array", meta)], xfer, _test_plan(local_regions, remote_regions)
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
            empty = worker._plan_writes([], xfer, TransferPlan({}, ()))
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
        assert worker._layout.splits == [ratio]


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

        assert worker._layout.splits == [2, 1]
        assert [r.page_size for r in worker.registered_regions] == [
            spec.page_size_bytes // 2,
            spec.page_size_bytes,
        ]
        assert worker.registered_regions[1].block_stride == spec.page_size_bytes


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
        config.parallel_config.pipeline_parallel_size = local_pp_size
        worker = _single_layer_worker(config)
        (region,) = worker.registered_regions
        try:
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
                    remote = msgspec.structs.replace(
                        region,
                        base_addr=0x2000,
                        layer_name=f"model.layers.{pp_rank}.self_attn",
                    )
                    metadata = msgspec.structs.replace(
                        _xfer_meta([remote], {"d-req": ("transfer", [[2]])}),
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
                        [region.base_addr + region.block_stride],
                        [0x2000 + 2 * region.block_stride],
                        [region.page_size],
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
            assert [r.layer_name for r in worker.registered_regions] == [name]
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
            meta = msgspec.structs.replace(
                _xfer_meta([], {"d-req": ("transfer", [[1]])}),
                remote_pcp_size=size,
                remote_pcp_rank=rank,
            )
            with pytest.raises(ValueError, match="Invalid remote PCP topology"):
                await worker.send_kv_to_decode(b"consumer", AsyncMock(), meta)
            assert not worker.reqs_need_send
        finally:
            worker.shutdown()


@pytest.mark.asyncio
async def test_kv_producer(monkeypatch, caplog):
    """Simulates a Producer Worker (Prefiller) receiving a transfer request
    from a Consumer (Decoder).

    Verifies memory offset calculation: ptr = base_addr + block_id * block_len.
    """
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    caplog.set_level("WARNING", logger=mooncake_connector.__name__)
    vllm_config = _make_worker_vllm_config("kv_producer")

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        prefill_worker = _single_layer_worker(vllm_config)
        (region,) = prefill_worker.registered_regions
        block_len = region.page_size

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
            [msgspec.structs.replace(region, base_addr=0x2000)],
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
            src, dst, lens = expected_transfers(
                region.base_addr, 0x2000, [10, 11], [20, 21]
            )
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
            src, dst, lens = expected_transfers(region.base_addr, 0x2000, [11], [20])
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
            xfer_meta.pull_id = 17
            xfer_meta.req_blocks["d-req-1"] = (transfer_id, [[20, 21]])
            # Worker processes the consumer's request
            await prefill_worker.send_kv_to_decode(identity, mock_socket, xfer_meta)
            # This should not be called because timeout.
            mock_send_blocks.assert_not_called()
            mock_socket.send_multipart.assert_called_once()
            _, sent_payload = mock_socket.send_multipart.call_args[0][0]
            response = prefill_worker._xfer_resp_decoder.decode(sent_payload)
            assert response.err_msg == "Timeout waiting for P side ready."
            assert response.pull_id == xfer_meta.pull_id
            assert response.err_reqs == ["d-req-1"]
            assert any(
                "Timeout waiting for P side ready" in record.getMessage()
                and "d-req-1" in record.getMessage()
                and transfer_id in record.getMessage()
                and "p-req-1" in record.getMessage()
                for record in caplog.records
            )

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
@pytest.mark.parametrize(
    ("local_block_ids", "expected_failed_recvs"),
    [([], 0), ([[]], 0), ([[7]], 1)],
)
async def test_failed_pull_counts_only_transfers_with_blocks(
    caplog, local_block_ids, expected_failed_recvs
):
    """A failed release-only pull must not pollute num_failed_recvs."""
    with mooncake_register_worker(_make_test_kv_cache_config()) as (worker, _):
        try:
            with caplog.at_level("DEBUG", logger=mooncake_connector.__name__):
                meta = PullReqMeta(
                    d_req_id="d-req-1",
                    transfer_id="xfer-1",
                    local_block_ids=local_block_ids,
                    remote_engine_id="p-engine",
                    remote_bootstrap_addr="http://bootstrap:33333",
                    pull_tasks_count=1,
                )
                worker._handle_failed_recv(
                    {meta.d_req_id: meta},
                    [meta.d_req_id],
                    "KV expired on P side before the pull.",
                )

            assert meta.failed
            assert meta.pull_tasks_count == 0
            assert worker.finished_recving_reqs == (
                {"d-req-1"} if expected_failed_recvs else set()
            )
            assert worker.get_block_ids_with_load_errors() == (
                {7} if expected_failed_recvs else set()
            )
            if expected_failed_recvs:
                stats = worker.get_kv_connector_stats()
                assert stats is not None
                assert stats.reduce()["Num failed recvs"] == expected_failed_recvs
                assert any(
                    record.levelname == "ERROR"
                    and "d-req-1" in record.getMessage()
                    and "xfer-1" in record.getMessage()
                    for record in caplog.records
                )
            else:
                assert worker.get_kv_connector_stats() is None
                assert "d-req-1" in caplog.text
                assert "xfer-1" in caplog.text
                assert not any(
                    "pulling kv_caches" in record.getMessage()
                    for record in caplog.records
                )
        finally:
            worker.shutdown()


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
    config, caches = _single_layer_cache()
    with mooncake_register_worker(config, kv_role="kv_producer") as (producer, _):
        try:
            producer.register_kv_caches(caches)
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
                producer.registered_regions,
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
        config, caches = _single_layer_cache()
        decode_connector = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, config
        )
        decode_worker = decode_connector.connector_worker
        assert decode_worker is not None
        decode_worker.register_kv_caches(caches)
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
        assert sent_meta.regions == decode_worker.registered_regions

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
            pull = msgspec.structs.replace(
                _xfer_meta([_region(0x2000)], {"d-req-1": ("xfer-1", [[1]])}),
                remote_tp_rank=1,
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
async def test_pull_after_expiry_fails_without_waiting(with_live_req, caplog):
    """A pull for KV that P already freed must not wait for a prefill."""
    caplog.set_level("WARNING", logger=mooncake_connector.__name__)
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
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
        assert any(
            "p-req-expired" in record.getMessage()
            and "xfer-expired" in record.getMessage()
            for record in caplog.records
        )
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
        metadata = _xfer_meta(producer.registered_regions, req_blocks)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("p_side_state", ["unregistered", "expired", "placeholder"])
async def test_release_only_pull_acks_without_waiting_for_prefill(
    monkeypatch, caplog, p_side_state
):
    """A zero-block release-only pull must not wait on ready for 480s."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with (
        set_current_vllm_config(vllm_config),
        patch_worker_dependencies(),
        caplog.at_level("DEBUG", logger=mooncake_connector.__name__),
    ):
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            if p_side_state == "expired":
                producer._expired_transfer_ids["xfer-1"] = time.perf_counter()
            elif p_side_state == "placeholder":
                producer.reqs_need_send["xfer-1"] = SendBlockMeta(
                    p_req_id="",
                    transfer_id="xfer-1",
                    local_block_ids=[],
                    ready=asyncio.Event(),
                )
            metadata = _xfer_meta(
                producer.registered_regions, {"d-req-1": ("xfer-1", [])}
            )
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with patch.object(producer, "_send_blocks") as mock_send:
                await asyncio.wait_for(
                    producer.send_kv_to_decode(b"consumer", sock, metadata),
                    timeout=2,
                )
            mock_send.assert_not_called()
            sock.send_multipart.assert_awaited_once()
            _, payload = sock.send_multipart.call_args.args[0]
            response = producer._xfer_resp_decoder.decode(payload)
            assert response.status == MooncakeXferResponseStatus.FINISH
            assert response.ok_reqs == ["d-req-1"]
            assert not response.err_reqs
            if p_side_state == "expired":
                assert "xfer-1" not in producer.reqs_need_send
            else:
                pending = producer.reqs_need_send["xfer-1"]
                assert pending.p_req_id == ""
                assert pending.sent == 1
                assert pending.need_send == 1
                assert pending.expire_time < float("inf")
                assert pending.expire_time <= (
                    time.perf_counter() + producer.worker_config.abort_request_timeout
                )
                pending.expire_time = time.perf_counter() - 1
                producer._expire_sends()
                assert "xfer-1" not in producer.reqs_need_send
                assert producer.get_kv_connector_stats() is None
            assert "Acknowledging release-only pull for d-req-1" in caplog.text
            assert "transfer_id=xfer-1" in caplog.text
        finally:
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
async def test_release_only_pull_before_registration_releases_when_ready(monkeypatch):
    """A late prefiller registration releases blocks acked release-only."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            metadata = _xfer_meta(
                producer.registered_regions, {"d-req-1": ("xfer-1", [])}
            )
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with patch.object(producer, "_send_blocks") as mock_send:
                await asyncio.wait_for(
                    producer.send_kv_to_decode(b"consumer", sock, metadata),
                    timeout=2,
                )
                pending = producer.reqs_need_send["xfer-1"]
                assert pending.sent == 1
                # The prefiller request finishes after the release-only ack.
                send_metadata = MooncakeConnectorMetadata()
                send_metadata.reqs_to_send["p-req-1"] = ("xfer-1", [[1]])
                await producer.record_send_reqs(send_metadata)
            mock_send.assert_not_called()
            assert "xfer-1" not in producer.reqs_need_send
            assert producer.finished_sending_reqs == {"p-req-1"}
        finally:
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
async def test_release_only_pull_counts_early_acks_with_other_peers(monkeypatch):
    """An early release-only peer still counts when another peer pulls data."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            empty_meta = _xfer_meta(
                producer.registered_regions, {"d-req-1": ("xfer-1", [])}
            )
            empty_meta.remote_pcp_size = 2
            empty_meta.remote_pcp_rank = 0
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with patch.object(producer, "_send_blocks", return_value=None) as mock_send:
                await asyncio.wait_for(
                    producer.send_kv_to_decode(b"consumer-a", sock, empty_meta),
                    timeout=2,
                )
                pending = producer.reqs_need_send["xfer-1"]
                assert pending.sent == 1
                assert pending.need_send == 2

                data_meta = _xfer_meta(
                    producer.registered_regions, {"d-req-2": ("xfer-1", [[2]])}
                )
                data_meta.remote_pcp_size = 2
                data_meta.remote_pcp_rank = 1
                data_sock = AsyncMock(
                    spec=zmq.asyncio.Socket, send_multipart=AsyncMock()
                )
                task = asyncio.create_task(
                    producer.send_kv_to_decode(b"consumer-b", data_sock, data_meta)
                )
                await asyncio.sleep(0.05)
                assert not task.done()

                send_metadata = MooncakeConnectorMetadata()
                send_metadata.reqs_to_send["p-req-1"] = ("xfer-1", [[1]])
                await producer.record_send_reqs(send_metadata)
                await asyncio.wait_for(task, timeout=2)
            mock_send.assert_called_once()
            _, payload = data_sock.send_multipart.call_args.args[0]
            response = producer._xfer_resp_decoder.decode(payload)
            assert response.ok_reqs == ["d-req-2"]
            assert "xfer-1" not in producer.reqs_need_send
            assert producer.finished_sending_reqs == {"p-req-1"}
        finally:
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
async def test_release_only_pull_dedupes_peers(monkeypatch):
    """Repeated release-only pulls from one peer count once."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            send_meta = SendBlockMeta(
                p_req_id="p-req-1",
                transfer_id="xfer-1",
                local_block_ids=[[1]],
                ready=asyncio.Event(),
                expire_time=time.perf_counter() + 100,
            )
            send_meta.ready.set()
            producer.reqs_need_send["xfer-1"] = send_meta
            meta_a = _xfer_meta(
                producer.registered_regions, {"d-req-1": ("xfer-1", [])}
            )
            meta_a.remote_pcp_size = 2
            meta_a.remote_pcp_rank = 0
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            for _ in range(2):
                await asyncio.wait_for(
                    producer.send_kv_to_decode(b"peer-a", sock, meta_a), timeout=2
                )
                assert producer.reqs_need_send["xfer-1"] is send_meta
                assert send_meta.sent == 1
            assert producer.finished_sending_reqs == set()

            meta_b = _xfer_meta(
                producer.registered_regions, {"d-req-2": ("xfer-1", [])}
            )
            meta_b.remote_pcp_size = 2
            meta_b.remote_pcp_rank = 1
            sock_b = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            await asyncio.wait_for(
                producer.send_kv_to_decode(b"peer-b", sock_b, meta_b), timeout=2
            )
            assert send_meta.sent == 2
            assert "xfer-1" not in producer.reqs_need_send
            assert producer.finished_sending_reqs == {"p-req-1"}
        finally:
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
async def test_release_only_then_data_pull_from_same_peer_rejected(monkeypatch):
    """A peer already served release-only cannot pull data for the transfer."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            send_meta = SendBlockMeta(
                p_req_id="p-req-1",
                transfer_id="xfer-1",
                local_block_ids=[[1]],
                ready=asyncio.Event(),
                expire_time=time.perf_counter() + 100,
            )
            send_meta.ready.set()
            producer.reqs_need_send["xfer-1"] = send_meta
            meta_a = _xfer_meta(
                producer.registered_regions, {"d-req-1": ("xfer-1", [])}
            )
            meta_a.remote_pcp_size = 2
            meta_a.remote_pcp_rank = 0
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            await asyncio.wait_for(
                producer.send_kv_to_decode(b"peer-a", sock, meta_a), timeout=2
            )
            assert send_meta.sent == 1
            assert "xfer-1" in producer.reqs_need_send

            data_meta = _xfer_meta(
                producer.registered_regions, {"d-req-2": ("xfer-1", [[2]])}
            )
            data_meta.remote_pcp_size = 2
            data_meta.remote_pcp_rank = 0
            data_sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with patch.object(producer, "_send_blocks") as mock_send:
                await asyncio.wait_for(
                    producer.send_kv_to_decode(b"peer-a", data_sock, data_meta),
                    timeout=2,
                )
            mock_send.assert_not_called()
            _, payload = data_sock.send_multipart.call_args.args[0]
            response = producer._xfer_resp_decoder.decode(payload)
            assert response.err_reqs == ["d-req-2"]
            assert "Duplicate pull" in (response.err_msg or "")
            assert send_meta.sent == 1
            assert "xfer-1" in producer.reqs_need_send
        finally:
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
async def test_orphan_expiry_tombstones_late_registration(monkeypatch):
    """An expired release-only marker must not be reactivated by a late P request."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            metadata = _xfer_meta(
                producer.registered_regions, {"d-req-1": ("xfer-1", [])}
            )
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            await asyncio.wait_for(
                producer.send_kv_to_decode(b"consumer", sock, metadata), timeout=2
            )
            pending = producer.reqs_need_send["xfer-1"]
            assert pending.expire_time < float("inf")
            pending.expire_time = time.perf_counter() - 1
            producer._expire_sends()
            assert "xfer-1" not in producer.reqs_need_send
            assert "xfer-1" in producer._expired_transfer_ids
            assert producer.get_kv_connector_stats() is None

            repeat = _xfer_meta(
                producer.registered_regions, {"d-req-2": ("xfer-1", [])}
            )
            sock2 = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            await asyncio.wait_for(
                producer.send_kv_to_decode(b"consumer", sock2, repeat), timeout=2
            )
            assert "xfer-1" not in producer.reqs_need_send
            _, payload = sock2.send_multipart.call_args.args[0]
            response = producer._xfer_resp_decoder.decode(payload)
            assert response.ok_reqs == ["d-req-2"]
            assert not response.err_reqs

            late_pull = _xfer_meta(
                producer.registered_regions, {"d-req-3": ("xfer-1", [[2]])}
            )
            sock3 = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            await asyncio.wait_for(
                producer.send_kv_to_decode(b"consumer", sock3, late_pull), timeout=2
            )
            _, payload = sock3.send_multipart.call_args.args[0]
            response = producer._xfer_resp_decoder.decode(payload)
            assert response.err_reqs == ["d-req-3"]

            send_metadata = MooncakeConnectorMetadata()
            send_metadata.reqs_to_send["p-req-1"] = ("xfer-1", [[1]])
            await producer.record_send_reqs(send_metadata)
            assert "xfer-1" not in producer.reqs_need_send
            assert producer.finished_sending_reqs == {"p-req-1"}
        finally:
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
async def test_mixed_batch_release_only_and_data_pull_share_rpc(monkeypatch):
    """One RPC with release-only and data pulls acks early with CONTINUE."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            send_meta = SendBlockMeta(
                p_req_id="p-req-data",
                transfer_id="xfer-data",
                local_block_ids=[[1]],
                ready=asyncio.Event(),
                expire_time=time.perf_counter() + 100,
            )
            producer.reqs_need_send["xfer-data"] = send_meta
            metadata = _xfer_meta(
                producer.registered_regions,
                {
                    "d-rel": ("xfer-rel", []),
                    "d-data": ("xfer-data", [[2]]),
                },
            )
            metadata.pull_id = 42
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with patch.object(producer, "_send_blocks", return_value=None) as mock_send:
                task = asyncio.create_task(
                    producer.send_kv_to_decode(b"consumer", sock, metadata)
                )
                deadline = time.monotonic() + 5
                while (
                    sock.send_multipart.await_count == 0 and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.01)
                assert sock.send_multipart.await_count == 1
                assert not task.done()
                first = producer._xfer_resp_decoder.decode(
                    sock.send_multipart.call_args_list[0].args[0][1]
                )
                assert first.status == MooncakeXferResponseStatus.CONTINUE
                assert first.pull_id == metadata.pull_id
                assert first.ok_reqs == ["d-rel"]
                assert not first.err_reqs
                # Release-only got a bounded marker; the data pull waits.
                assert producer.reqs_need_send["xfer-rel"].sent == 1
                assert producer.reqs_need_send["xfer-data"] is send_meta

                send_metadata = MooncakeConnectorMetadata()
                send_metadata.reqs_to_send["p-req-data"] = ("xfer-data", [[1]])
                await producer.record_send_reqs(send_metadata)
                await asyncio.wait_for(task, timeout=2)

            mock_send.assert_called_once()
            assert sock.send_multipart.await_count == 2
            second = producer._xfer_resp_decoder.decode(
                sock.send_multipart.call_args_list[1].args[0][1]
            )
            assert second.status == MooncakeXferResponseStatus.FINISH
            assert second.pull_id == metadata.pull_id
            assert second.ok_reqs == ["d-data"]
            assert "xfer-data" not in producer.reqs_need_send
            assert producer.finished_sending_reqs == {"p-req-data"}
        finally:
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
async def test_release_only_pull_cannot_release_inflight_data_transfer(monkeypatch):
    """An in-flight data send keeps its blocks even if a release-only arrives."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        started, release = threading.Event(), threading.Event()

        def blocking_send(*_):
            started.set()
            assert release.wait(5)

        try:
            send_meta = SendBlockMeta(
                p_req_id="p-req-1",
                transfer_id="xfer-1",
                local_block_ids=[[1]],
                ready=asyncio.Event(),
                expire_time=time.perf_counter() + 100,
            )
            send_meta.ready.set()
            producer.reqs_need_send["xfer-1"] = send_meta
            data_meta = _xfer_meta(
                producer.registered_regions, {"d-data": ("xfer-1", [[2]])}
            )
            rel_meta = _xfer_meta(
                producer.registered_regions, {"d-rel": ("xfer-1", [])}
            )
            rel_meta.remote_port = 54322
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            rel_sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with patch.object(producer, "_send_blocks", side_effect=blocking_send):
                data_task = asyncio.create_task(
                    producer.send_kv_to_decode(b"peer-a", sock, data_meta)
                )
                try:
                    for _ in range(500):
                        if started.is_set():
                            break
                        await asyncio.sleep(0.01)
                    assert started.is_set()
                    assert send_meta.sending == 1
                    await asyncio.wait_for(
                        producer.send_kv_to_decode(b"peer-b", rel_sock, rel_meta),
                        timeout=2,
                    )
                    assert send_meta.sent == 0
                    assert "xfer-1" in producer.reqs_need_send
                    assert producer.finished_sending_reqs == set()
                    _, payload = rel_sock.send_multipart.call_args.args[0]
                    response = producer._xfer_resp_decoder.decode(payload)
                    assert response.ok_reqs == ["d-rel"]
                finally:
                    release.set()
                await asyncio.wait_for(data_task, timeout=5)
            assert send_meta.sending == 0
            assert send_meta.sent == 1
            assert "xfer-1" not in producer.reqs_need_send
            assert producer.finished_sending_reqs == {"p-req-1"}
        finally:
            release.set()
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("settled_by", ["ready", "abort"])
async def test_release_only_pull_acks_registered_without_waiting(
    monkeypatch, settled_by
):
    """A registered release-only pull acks at once and releases later."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            send_meta = SendBlockMeta(
                p_req_id="p-req-1",
                transfer_id="xfer-1",
                local_block_ids=[[1]],
                ready=asyncio.Event(),
                expire_time=time.perf_counter() + 100,
            )
            producer.reqs_need_send["xfer-1"] = send_meta
            metadata = _xfer_meta(
                producer.registered_regions, {"d-req-1": ("xfer-1", [])}
            )
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with patch.object(producer, "_send_blocks") as mock_send:
                await asyncio.wait_for(
                    producer.send_kv_to_decode(b"consumer", sock, metadata),
                    timeout=2,
                )
                mock_send.assert_not_called()
                _, payload = sock.send_multipart.call_args.args[0]
                response = producer._xfer_resp_decoder.decode(payload)
                assert response.status == MooncakeXferResponseStatus.FINISH
                assert response.ok_reqs == ["d-req-1"]
                # The in-flight prefill keeps its blocks until it is ready.
                assert "xfer-1" in producer.reqs_need_send
                assert producer.finished_sending_reqs == set()
                if settled_by == "ready":
                    send_metadata = MooncakeConnectorMetadata()
                    send_metadata.reqs_to_send["p-req-1"] = ("xfer-1", [[1]])
                    await producer.record_send_reqs(send_metadata)
                else:
                    abort_meta = MooncakeConnectorMetadata()
                    abort_meta.reqs_not_processed = {"xfer-1"}
                    await producer.record_send_reqs(abort_meta)
            assert "xfer-1" not in producer.reqs_need_send
            if settled_by == "ready":
                assert producer.finished_sending_reqs == {"p-req-1"}
            else:
                assert producer.finished_sending_reqs == set()
        finally:
            producer.sender_loop = origin_sender_loop
            producer.shutdown()


@pytest.mark.asyncio
async def test_release_only_pull_releases_ready_registered_transfer(monkeypatch):
    """A ready transfer is freed at once by a release-only pull."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "30")
    vllm_config = _make_worker_vllm_config("kv_producer")
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        producer = _single_layer_worker(vllm_config)
        origin_sender_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()
        try:
            send_meta = SendBlockMeta(
                p_req_id="p-req-1",
                transfer_id="xfer-1",
                local_block_ids=[[1]],
                ready=asyncio.Event(),
                expire_time=time.perf_counter() + 100,
                kv_checksums=b"checksums",
            )
            send_meta.ready.set()
            producer.reqs_need_send["xfer-1"] = send_meta
            metadata = _xfer_meta(
                producer.registered_regions, {"d-req-1": ("xfer-1", [])}
            )
            metadata.pull_id = 13
            sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())
            with patch.object(producer, "_send_blocks") as mock_send:
                await asyncio.wait_for(
                    producer.send_kv_to_decode(b"consumer", sock, metadata),
                    timeout=2,
                )
            mock_send.assert_not_called()
            _, payload = sock.send_multipart.call_args.args[0]
            response = producer._xfer_resp_decoder.decode(payload)
            assert response.ok_reqs == ["d-req-1"]
            assert response.pull_id == metadata.pull_id
            assert response.kv_checksums == {"d-req-1": b"checksums"}
            assert "xfer-1" not in producer.reqs_need_send
            assert producer.finished_sending_reqs == {"p-req-1"}
        finally:
            producer.sender_loop = origin_sender_loop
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

        page_stride = tensor1.stride(0) * tensor1.element_size()
        assert [r.base_addr for r in worker.registered_regions] == [
            tensor1.data_ptr(),
            tensor2.data_ptr(),
        ]
        assert [r.block_stride for r in worker.registered_regions] == [
            page_stride,
            page_stride,
        ]
        assert [r.page_size for r in worker.registered_regions] == [
            spec.page_size_bytes
        ] * 2
        assert [r.layer_name for r in worker.registered_regions] == list(kv_caches)
        meta = worker._build_xfer_metadata({}, include_regions=True)
        plan = worker._prepare_push_plan(meta)
        copies = plan.by_group[((0, 0),)]
        assert all(
            c.src + (tensor1.size(0) - 1) * c.src_stride + c.size
            <= raw.data_ptr() + raw.nbytes
            for c in copies
        )
        if layout == KVCacheLayout.LHBNC:
            assert [c.src for c in copies] == [
                head.data_ptr() for cache in kv_caches.values() for head in cache[0]
            ]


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
    assert [r.block_stride for r in worker.registered_regions] == [
        mla.page_size_bytes,
        eagle.page_size_bytes,
    ]
    assert [r.layer_name for r in worker.registered_regions] == [
        "model.layers.0.mla_attn",
        "model.layers.1.eagle_attn",
    ]
    assert len(worker.registered_regions) == 2


# A nonzero tail is the ROCm page padding of the shared allocation; it must not
# change the registered layout, or P and D ranks can disagree on it.
@pytest.mark.parametrize("tail", [0, 512])
@pytest.mark.parametrize("transfer_mode", ["request", "layerwise"])
def test_register_kv_caches_shared_mla_storage(transfer_mode, tail):
    """Registration preserves all writers until each layer has been sliced."""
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
    assert [r.base_addr for r in worker.registered_regions] == [raw.data_ptr()] * 2
    assert [r.block_stride for r in worker.registered_regions] == [packed_row] * 2
    assert [r.page_size for r in worker.registered_regions] == [packed_row] * 2
    assert [r.layer_name for r in worker.registered_regions] == list(caches)
    assert [r.group_index for r in worker.registered_regions] == [0, 1]
    meta = worker._build_pull_metadata({}, include_layout=True)
    if transfer_mode == "request":
        plan = worker._prepare_push_plan(meta)
        assert list(plan.by_group) == [((0, 0), (1, 1))]
    else:
        layers = worker._prepare_layerwise_regions(meta)
        assert [layer.remote_group for layer in layers.values()] == [0, 1]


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
    assert committed_worker.registered_regions == single_worker.registered_regions


@pytest.mark.parametrize("groups", [1, 2])
def test_plan_writes_sends_packed_region_once(groups):
    """Overlaid groups can share a contiguous run of block IDs."""
    config = _make_packed_mla_kv_cache_config(4, num_groups=groups)
    config, caches = _allocate_kv_caches(config.kv_cache_groups, 4, KVCacheLayout.BLNHC)
    with mooncake_register_worker(config) as (worker, _):
        worker.register_kv_caches(caches)
        ids = [[i + 1] for i in range(groups)]
        meta = worker._build_xfer_metadata({"d": ("x", ids)}, include_regions=True)
        plan = worker._prepare_push_plan(meta)
        send = SendBlockMeta("p", "x", ids, asyncio.Event())
        src, dst, sizes, errors, msg = worker._plan_writes([("d", send)], meta, plan)
        assert not errors and msg is None
        first = meta.regions[0]
        assert src.tolist() == dst.tolist() == [first.base_addr + first.block_stride]
        assert sizes.tolist() == [groups * first.block_stride]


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


@pytest.mark.parametrize("kv_block_len", [256, 128])
def test_plan_writes_fragmented_block_ids(kv_block_len):
    """Fragmented ids give one copy per contiguous run per layer, in layer order.

    A kv_block_len shorter than the block row cannot be merged across blocks.
    """
    block_len = 256
    local_regions, remote_regions = (
        [
            _region(
                base + layer * 0x10000,
                block_stride=block_len,
                page_size=kv_block_len,
                row_offset=0,
                layer_name=f"model.layers.{layer}.self_attn",
            )
            for layer in range(2)
        ]
        for base in (0x100000, 0xA00000)
    )
    request = mooncake_connector.TransferRequest("d", [[3, 4, 9, 6]], [[7, 8, 2, 5]])
    src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = (
        mooncake_connector.plan_transfer_descriptors(
            [request], _test_plan(local_regions, remote_regions)
        )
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


@pytest.mark.parametrize("src_gap,dst_gap", [(0, 0), (24, 0), (0, 24), (24, 24)])
def test_coalesce_only_adjacent_bytes(src_gap, dst_gap):
    """A gap in either row may contain a different shard or layer."""

    def pages(base, gap):
        return [
            _region(base + offset, block_stride=2560, page_size=1000, row_offset=offset)
            for offset in (0, 1000 + gap)
        ]

    plan = _test_plan(pages(0, src_gap), pages(5000, dst_gap))
    sizes = [copy.size for copy in plan.by_group[((0, 0),)]]
    assert sizes == ([1000, 1000] if src_gap or dst_gap else [2000])


def test_only_the_consumer_can_require_draft_kv_from_its_peer():
    worker = _packed_mla_worker([0])
    peer = worker._build_xfer_metadata({}, include_regions=True)
    peer.requires_draft_context_kv = True
    with pytest.raises(ValueError, match="Configure the same drafter"):
        worker._prepare_push_plan(peer)
    assert worker._prepare_pull_plan(peer).by_group


def test_registration_invalidates_peer_plans():
    worker = _packed_mla_worker([0, 1], kv_role="kv_consumer")
    meta = worker._build_xfer_metadata({}, include_regions=True)
    plan = worker._prepare_push_plan(meta)
    steady = worker._build_xfer_metadata({}, include_regions=False)
    assert not steady.regions and not steady.physical_blocks_per_group
    assert worker._lookup_peer_layout(steady) is plan
    _, caches = _allocate_packed_mla([0, 1])
    with patch.object(FakeMooncakeWrapper, "batch_register_memory", return_value=0):
        worker.register_kv_caches(caches)
    assert worker._lookup_peer_layout(meta) is None
    (copy,) = worker._prepare_pull_plan(meta).by_group[((0, 0),)]
    assert copy.src == meta.regions[0].base_addr
    assert copy.dst == caches.memory.base_tensors[0].data_ptr()


def _tp_worker(groups, layout, tp, rank=0, *, kv_role="kv_consumer"):
    config, caches = _allocate_kv_caches(groups, num_blocks=8, layout=layout)
    with mooncake_register_worker(
        config, kv_role=kv_role, tp_size=tp, tp_rank=rank
    ) as (worker, _):
        worker.register_kv_caches(caches)
    return worker


def _tp_plan(producer, decoder):
    def metadata(sender, receiver):
        meta = sender._build_xfer_metadata({}, include_regions=True)
        return receiver._xfer_meta_decoder.decode(sender._encoder.encode(meta))

    plan = producer._prepare_push_plan(metadata(decoder, producer))
    remote = metadata(producer, decoder)
    assert decoder._prepare_pull_plan(remote) == plan
    return plan


def _gqa_worker(tp, rank=0, *, head_size=128, kv_role="kv_consumer"):
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=max(1, 4 // tp),
        head_size=head_size,
        dtype=torch.bfloat16,
    )
    group = make_kv_cache_group(["model.layers.0.self_attn"], spec)
    return _tp_worker([group], KVCacheLayout.LBHNC, tp, rank, kv_role=kv_role)


@pytest.mark.cpu_test
@pytest.mark.parametrize("p_tp,d_tp", [(8, 1), (8, 2), (1, 8), (2, 8), (4, 8)])
def test_replicated_gqa(p_tp, d_tp):
    """Each of four KV heads has exactly one writer per decode replica."""
    name = "model.layers.0.self_attn"
    producers = [_gqa_worker(p_tp, rank) for rank in range(p_tp)]
    for rank in range(d_tp):
        decoder = _gqa_worker(d_tp, rank)
        copies = []
        for peer in decoder.transfer_topo.handshake_target_ranks(p_tp):
            plan = _tp_plan(producers[peer], decoder)
            copies.extend(plan.by_group.get(((0, 0),), []))

        expected = []
        for i, dst in enumerate(decoder.device_kv_caches[name][0]):
            head = rank * 4 // d_tp + i
            source = producers[head * p_tp // 4].device_kv_caches[name]
            src = source[0, head % source.size(1)]
            expected.append((src.data_ptr(), dst.data_ptr(), dst.nbytes))
        assert [(c.src, c.dst, c.size) for c in copies] == expected


@pytest.mark.cpu_test
@pytest.mark.parametrize("p_tp,d_tp", [(8, 1), (1, 8)])
def test_replicated_gqa_rejects_incompatible_heads(p_tp, d_tp):
    workers = {1: _gqa_worker(1), 8: _gqa_worker(8, head_size=256)}
    with pytest.raises(NotImplementedError, match="do not shard"):
        _tp_plan(workers[p_tp], workers[d_tp])


@pytest.mark.cpu_test
def test_equal_tp_rejects_different_page_sizes():
    with pytest.raises(ValueError, match="length mismatch"):
        _tp_plan(_gqa_worker(1), _gqa_worker(1, head_size=64))


def _shuffle_spec(heads):
    with patch.object(rocm_aiter_ops, "is_shuffle_kv_cache_enabled", return_value=True):
        return AiterFlashAttentionBackend.customize_spec(
            AttentionSpec(
                block_size=16, num_kv_heads=heads, head_size=64, dtype=torch.float16
            )
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "layout", [KVCacheLayout.LHBNC, KVCacheLayout.LBHNC], ids=["split-kv", "mla"]
)
@pytest.mark.parametrize(
    "p_tp,p_rank,d_tp,d_rank,copy",
    [(2, 0, 4, 1, True), (4, 2, 2, 1, True), (4, 3, 2, 1, False)],
)
def test_replicated_tp_regions(layout, p_tp, p_rank, d_tp, d_rank, copy):
    """Replicated layers have one writer per D rank, including separate K and V."""
    name = "model.layers.0.self_attn"
    if layout == KVCacheLayout.LHBNC:
        spec = _shuffle_spec(1)
    else:
        spec = MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=512, dtype=torch.float16
        )

    groups = [make_kv_cache_group([name], spec)]
    producer = _tp_worker(groups, layout, p_tp, p_rank)
    decoder = _tp_worker(groups, layout, d_tp, d_rank)
    plan = _tp_plan(producer, decoder)
    copies = plan.by_group.get(((0, 0),), [])
    for side, worker in (("src", producer), ("dst", decoder)):
        expected = [head.data_ptr() for head in worker.device_kv_caches[name][0]]
        assert [getattr(c, side) for c in copies] == (expected if copy else [])
    assert sum(c.size for c in copies) == (spec.page_size_bytes if copy else 0)


def _shared_mla_groups():
    return [
        make_kv_cache_group(
            [_layer_name(i)],
            MLAAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=size,
                dtype=torch.uint8,
                alignment=1024,
            ),
        )
        for i, size in enumerate((32, 64))
    ]


@pytest.mark.cpu_test
@pytest.mark.parametrize("p_tp,d_tp", [(1, 2), (2, 1)])
def test_tp_shared_mla_copies_largest_payload(p_tp, d_tp):
    """The first group's padding holds live bytes in the second group."""
    groups = _shared_mla_groups()
    producer = _tp_worker(groups, KVCacheLayout.LBNHC, p_tp)
    # Different strides on the singleton head still address the same bytes.
    decoder = _tp_worker(groups, KVCacheLayout.LBHNC, d_tp)
    plan = _tp_plan(producer, decoder)
    assert list(plan.by_group) == [((0, 0), (1, 1))]
    assert [c.size for c in next(iter(plan.by_group.values()))] == [1024]


@pytest.mark.cpu_test
def test_partial_shard_and_replica_keep_separate_block_ids():
    """A partial copy cannot use the IDs of a group that copies the full row."""
    src, dst = _region(0, block_stride=1024), _region(4096, block_stride=1024)
    shard = BlockCopy(512, 4096, 512, 1024, 1024)
    replica = BlockCopy(0, 4096, 1024, 1024, 1024)
    copies = _coalesce_copies(
        [
            (src, dst, [shard]),
            (
                msgspec.structs.replace(src, group_index=1),
                msgspec.structs.replace(dst, group_index=1),
                [replica],
            ),
        ],
    )
    assert copies == {((0, 0),): [shard], ((1, 1),): [replica]}


@pytest.mark.cpu_test
def test_tp_shared_mla_rejects_missing_layer():
    producer = _tp_worker(_shared_mla_groups(), KVCacheLayout.LBNHC, 1)
    decoder = _tp_worker(_shared_mla_groups()[:1], KVCacheLayout.LBNHC, 2, 1)
    for prepare, peer in (
        (producer._prepare_push_plan, decoder),
        (decoder._prepare_pull_plan, producer),
    ):
        meta = peer._build_xfer_metadata({}, include_regions=True)
        with pytest.raises(ValueError, match="No matching"):
            prepare(meta)


@pytest.mark.cpu_test
@pytest.mark.parametrize("p_tp,d_tp", [(1, 2), (2, 1), (2, 4), (4, 2)])
@pytest.mark.parametrize("layout", [KVCacheLayout.LHBNC, KVCacheLayout.LBHNC])
def test_tp_split_kv_planes(p_tp, d_tp, layout):
    """Each K/V plane transfers the last rank's heads independently."""
    name = _layer_name(0)

    def register(tp):
        spec = _shuffle_spec(4 // tp)
        return _tp_worker([make_kv_cache_group([name], spec)], layout, tp, tp - 1)

    producer, decoder = register(p_tp), register(d_tp)
    copies = _tp_plan(producer, decoder).by_group[((0, 0),)]
    size = 4 // max(p_tp, d_tp) * 16 * 128
    for side, worker in (("src", producer), ("dst", decoder)):
        planes = worker.device_kv_caches[name][0]
        assert [(getattr(c, side), c.size) for c in copies] == [
            (plane.data_ptr() + plane.nbytes - size, size) for plane in planes
        ]


@pytest.mark.cpu_test
@pytest.mark.parametrize("p_tp,d_tp", [(1, 2), (2, 1), (1, 1)])
@pytest.mark.parametrize(
    "heads,head_size,window,p_layout,d_layout",
    [
        (2, 128, None, KVCacheLayout.BHLNC, KVCacheLayout.BHLNC),
        (8, 64, 128, KVCacheLayout.BHLNC, KVCacheLayout.BHLNC),
        (8, 128, None, KVCacheLayout.LBHNC, KVCacheLayout.LBNHC),
        (8, 64, 128, KVCacheLayout.LHBNC, KVCacheLayout.LHBNC),
    ],
    ids=["qwen2.5-1.5b", "gpt-oss-20b", "qwen3-8b-cross-layout", "gpt-oss-20b-split"],
)
def test_tp_transfers_heads_across_layers(
    p_tp, d_tp, heads, head_size, window, p_layout, d_layout
):
    """Every group reads the right heads from its own block IDs."""
    cfg = create_vllm_config(
        kv_connector="MooncakeConnector", disable_hybrid_kv_cache_manager=False
    )

    def register(tp, layout):
        spec = AttentionSpec(
            block_size=16,
            num_kv_heads=heads // tp,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        layers = {
            f"model.layers.{i}.self_attn": (
                SlidingWindowManager.layer_config(spec, sliding_window=window)
                if window and i % 2 == 0
                else FullAttentionManager.layer_config(spec)
            )
            for i in range(4)
        }
        groups = get_kv_cache_groups(cfg, layers)
        assert len(groups) == (2 if window else 1)
        return _tp_worker(groups, layout, tp, tp - 1)

    def shard(caches, address, size):
        (buf,) = caches.memory.base_tensors
        return buf.narrow(0, int(address) - buf.data_ptr(), int(size))

    producer, decoder = register(p_tp, p_layout), register(d_tp, d_layout)
    plan = _tp_plan(producer, decoder)
    source = producer.device_kv_caches
    target = decoder.device_kv_caches
    groups = producer.kv_cache_config.transfer_group_index_by_layer
    for i, name in enumerate(source):
        block_id = groups[name] + 1
        for head, data in enumerate(source[name][block_id]):
            data.fill_(10 * i + head + 1)
    specs = producer.kv_cache_config.transfer_groups
    src_ids = [[i + 1] for i in range(len(specs))]
    dst_ids = [[i + 4] for i in range(len(specs))]
    x, y, sizes, errors, msg = mooncake_connector.plan_transfer_descriptors(
        [mooncake_connector.TransferRequest("req", src_ids, dst_ids)],
        plan=plan,
    )
    assert not errors and msg is None
    if p_layout == KVCacheLayout.BHLNC:
        # Consecutive full rows can also merge across groups.
        assert len(sizes) == (1 if p_tp == d_tp else len(specs))
    for left, right, size in zip(x, y, sizes, strict=True):
        shard(target, right, size).copy_(shard(source, left, size))
    # Groups can overlay the same storage, including untouched pages.
    expected = allocate_kv_cache(decoder.kv_cache_config, torch.device("cpu"), d_layout)
    n = heads // max(p_tp, d_tp)
    for name, group in groups.items():
        expected[name][dst_ids[group][0], -n:] = source[name][src_ids[group][0], -n:]
    assert torch.equal(target.memory.base_tensors[0], expected.memory.base_tensors[0])


@pytest.mark.cpu_test
def test_layerwise_bhlnc_keeps_each_writer_separate():
    """Adjacent layers become ready independently in layerwise mode."""
    names = ["layers.0", "layers.1"]
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
    )
    config, caches = _allocate_kv_caches(
        [make_kv_cache_group(names, spec)], layout=KVCacheLayout.BHLNC
    )
    with mooncake_register_worker(config, transfer_mode="layerwise") as (worker, _):
        worker.register_kv_caches(caches)
        meta = worker._build_pull_metadata({}, include_layout=True)
        layers = worker._prepare_layerwise_regions(meta)
    assert list(layers) == names
    for name in names:
        assert [(c.src, c.dst, c.size) for c in layers[name].copies] == [
            (head.data_ptr(), head.data_ptr(), head.nbytes) for head in caches[name][0]
        ]


@pytest.mark.cpu_test
def test_packed_bhlnc_partial_pp_copies_only_common_layers():
    """A smaller PP stage can address its layers within a wider peer row."""
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
    )
    names = ["layers.0", "layers.1", "layers.2"]
    layout = KVCacheLayout.BHLNC
    producer = _tp_worker([make_kv_cache_group(names[1:], spec)], layout, 1)
    decoder = _tp_worker([make_kv_cache_group(names, spec)], layout, 1)
    meta = producer._build_xfer_metadata({}, include_regions=True)
    meta.remote_pp_size = 2
    copies = decoder._prepare_pull_plan(meta).by_group[((0, 0),)]
    for side, worker in (("src", producer), ("dst", decoder)):
        layer = worker.device_kv_caches[names[1]]
        assert [getattr(c, side) for c in copies] == [h.data_ptr() for h in layer[0]]
        assert [c.size for c in copies] == [spec.page_size_bytes] * 2


@pytest.mark.cpu_test
@pytest.mark.parametrize("d_tp,head_size", [(1, 64), (2, 64), (2, 56)])
def test_tp_packed_mla_coalesces_blocks(d_tp, head_size):
    """A replicated packed row still moves as one contiguous block run."""
    spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=head_size,
        dtype=torch.uint8,
        alignment=1024,
    )
    groups = [make_kv_cache_group([_layer_name(i) for i in range(8)], spec)]
    producer = _tp_worker(groups, KVCacheLayout.BLNHC, 1)
    decoder = _tp_worker(groups, KVCacheLayout.BLNHC, d_tp)
    plan = _tp_plan(producer, decoder)
    send = SendBlockMeta("p", "x", [[1, 2, 3, 4]], asyncio.Event())
    meta = decoder._build_xfer_metadata(
        {"d": ("x", [[3, 4, 5, 6]])}, include_regions=True
    )
    src, dst, sizes, errors, message = producer._plan_writes([("d", send)], meta, plan)
    assert not errors and message is None
    assert src.tolist() == [producer.device_kv_caches[_layer_name(0)][1].data_ptr()]
    assert dst.tolist() == [decoder.device_kv_caches[_layer_name(0)][3].data_ptr()]
    assert sizes.tolist() == [4 * 8 * 1024]


@pytest.mark.parametrize("remote_tp_size", [1, 2])
def test_tp_slicing_validates_peer_views_before_copy(remote_tp_size):
    name = "model.layers.0.self_attn"
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=32, dtype=torch.float16
    )
    worker = _tp_worker([make_kv_cache_group([name], spec)], KVCacheLayout.LHBNC, 1)
    meta = worker._build_xfer_metadata({}, include_regions=True)
    meta.remote_tp_size = remote_tp_size
    assert worker._prepare_push_plan(meta).by_group
    (region,) = meta.regions
    _, second = region.span_offsets
    for prepare in (worker._prepare_push_plan, worker._prepare_pull_plan):
        meta.regions = [msgspec.structs.replace(region, views={})]
        with pytest.raises(ValueError, match="Missing or incompatible TP views"):
            prepare(meta)
        views = {"": (second + region.block_stride, (1, 1), (1, 1))}
        meta.regions = [msgspec.structs.replace(region, views=views)]
        with pytest.raises(ValueError, match="Invalid TP view"):
            prepare(meta)

        # The second head starts in the gap before its advertised span.
        meta.regions = [msgspec.structs.replace(region, span_offsets=(0, second + 1))]
        with pytest.raises(ValueError, match="outside page spans"):
            prepare(meta)


def test_transfer_plan_validates_kernel_splits():
    """Peer splits are checked per aligned region for push, pull, and region maps."""
    worker = _packed_mla_worker([0, 1])
    base_meta = worker._build_xfer_metadata({}, include_regions=True)
    for bad_splits in ([2], []):
        bad_meta = msgspec.structs.replace(
            base_meta, physical_blocks_per_group=bad_splits
        )
        with pytest.raises(ValueError, match="kernel block split"):
            worker._prepare_push_plan(bad_meta)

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
        ok_meta = _xfer_meta(
            [
                msgspec.structs.replace(
                    region, base_addr=0x1000 + i * page, group_index=0
                )
                for i, region in enumerate(decoder.registered_regions)
            ],
            {},
        )
        plan = decoder._prepare_pull_plan(ok_meta)
        assert set(plan.by_group) == {((0, 0),), ((0, 1),)}
        split_meta = msgspec.structs.replace(ok_meta, physical_blocks_per_group=[2])
        with pytest.raises(ValueError, match="kernel block split"):
            decoder._prepare_pull_plan(split_meta)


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
    kwargs = {
        "source": tuple(range(10, 20)),
        "destination": (100, 101, 102, 103, 104, 105),
        "token_start": token_start,
        "token_end": 159,
        "block_size": 16,
        "final": False,
    }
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
        regions=[_region(4096, block_stride=1024)] if include_layout else [],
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
        regions=[],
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
        regions=[
            TransferRegion(name, i, 4096, 3000, i % 5) for i, name in enumerate(names)
        ],
    )
    steady = MooncakeXferMetadata(
        remote_hostname="h",
        remote_port=1,
        remote_tp_size=4,
        remote_tp_rank=0,
        layout_id=1,
        req_blocks=req_blocks,
        regions=[],
    )
    encoder = msgspec.msgpack.Encoder()
    full_bytes = len(encoder.encode(full))
    steady_bytes = len(encoder.encode(steady))
    assert steady_bytes < full_bytes * 0.2

    worker = _packed_mla_worker([0, 1])

    def handshake(layout_id: int) -> MooncakeXferMetadata:
        return msgspec.structs.replace(
            worker._build_xfer_metadata(req_blocks, include_regions=True),
            remote_hostname="peer",
            remote_port=9,
            layout_id=layout_id,
        )

    plan = worker._prepare_push_plan(handshake(1))
    assert worker._lookup_peer_layout(_short_xfer_meta(worker, 1, req_blocks)) is plan

    sock = MagicMock()
    sock.send_multipart = AsyncMock()
    await worker.send_kv_to_decode(b"d", sock, _short_xfer_meta(worker, 5, req_blocks))
    _, payload = sock.send_multipart.call_args[0][0]
    response = worker._xfer_resp_decoder.decode(payload)
    assert response.status == MooncakeXferResponseStatus.LAYOUT_MISS


@pytest.mark.asyncio
async def test_peer_layouts_evict_least_recently_used(monkeypatch):
    """Stale layout ids are bounded, and an evicted peer is asked to resend."""
    monkeypatch.setattr(mooncake_connector, "_MAX_PEER_LAYOUTS", 2)
    worker = _packed_mla_worker([0])
    req_blocks = {"d": ("xfer", [[1]])}

    def handshake(layout_id: int) -> MooncakeXferMetadata:
        return msgspec.structs.replace(
            worker._build_xfer_metadata(req_blocks, include_regions=True),
            remote_hostname="peer",
            remote_port=9,
            layout_id=layout_id,
        )

    worker._prepare_push_plan(handshake(1))
    worker._prepare_push_plan(handshake(3))
    assert worker._lookup_peer_layout(_short_xfer_meta(worker, 1, req_blocks))
    worker._prepare_push_plan(handshake(5))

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
    worker = _packed_mla_worker([0])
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
    worker = _packed_mla_worker([0])
    addr = "tcp://old-peer:1"
    finish = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.FINISH, ok_reqs=["d"]
    )
    first = await _pull_once(worker, addr, [finish])
    assert addr not in worker._acked_layout_peers
    second = await _pull_once(worker, addr, [finish])
    assert len(second[0]) == len(first[0])


def test_coalesce_keeps_rows_separate():
    rows = [_region(base, block_stride=1024) for base in (0, 1024)]
    plan = _test_plan(rows, rows)
    assert [c.size for c in plan.by_group[((0, 0),)]] == [1024, 1024]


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


def _layer_name(idx: int) -> str:
    return f"model.layers.{idx}.mla_attn"


def _allocate_packed_mla(layer_idxs):
    spec = MLAAttentionSpec(
        block_size=maybe_update_block_size(16),
        num_kv_heads=1,
        head_size=64,
        dtype=torch.uint8,
    )
    group = make_kv_cache_group([_layer_name(i) for i in layer_idxs], spec)
    return _allocate_kv_caches([group], num_blocks=4, layout=KVCacheLayout.BLNHC)


def _packed_mla_worker(layer_idxs, *, kv_role="kv_producer"):
    config, caches = _allocate_packed_mla(layer_idxs)
    with mooncake_register_worker(config, kv_role=kv_role) as (worker, _):
        worker.register_kv_caches(caches)
    return worker


def test_sliced_packed_mla_registers_each_layer_view():
    """Each column of a packed MLA row stays its own view, in row order."""
    kv_cache_config, kv_caches = _allocate_packed_mla([0, 1])
    page = kv_caches[_layer_name(0)][0].nbytes
    (backing,) = kv_caches.memory.base_tensors
    with mooncake_register_worker(kv_cache_config, kv_role="kv_producer") as (
        worker,
        reg,
    ):
        worker.register_kv_caches(kv_caches)
    reg.assert_called_once()
    assert reg.call_args[0][0] == [backing.data_ptr()]
    assert [r.row_offset for r in worker.registered_regions] == [0, page]


@pytest.mark.cpu_test
@pytest.mark.parametrize("d_tp,ranks", [(1, [0]), (4, [0, 1])])
def test_kv_producer_heterogeneous_tp(d_tp, ranks):
    """TP2 rank 0 must serve every paired decoder before releasing its blocks."""
    producer = _gqa_worker(2, kv_role="kv_producer")
    name = "model.layers.0.self_attn"
    source = producer.device_kv_caches[name]
    send = SendBlockMeta("p", "x", [[1, 2]], asyncio.Event())
    send.ready.set()
    producer.reqs_need_send["x"] = send

    with (
        patch.object(mooncake_connector.current_platform, "set_device"),
        patch.object(
            FakeMooncakeWrapper, "batch_transfer_sync_write", return_value=0
        ) as write,
    ):
        for rank in ranks:
            decoder = _gqa_worker(d_tp, rank)
            target = decoder.device_kv_caches[name]
            blocks = [3 + 2 * rank, 4 + 2 * rank]
            meta = decoder._build_xfer_metadata(
                {"d": ("x", [blocks])}, include_regions=True
            )
            sock = AsyncMock()
            producer.sender_loop.run_until_complete(
                producer.send_kv_to_decode(b"consumer", sock, meta)
            )

            write.assert_called_once_with(
                f"{meta.remote_hostname}:{meta.remote_port}",
                [source[b, rank].data_ptr() for b in (1, 2)],
                [target[b].data_ptr() for b in blocks],
                [min(source[0].nbytes, target[0].nbytes)] * 2,
            )
            write.reset_mock()
            sock.send_multipart.assert_awaited_once()
            _, payload = sock.send_multipart.call_args.args[0]
            response = decoder._xfer_resp_decoder.decode(payload)
            assert response.status == MooncakeXferResponseStatus.FINISH
            assert response.ok_reqs == ["d"]
            assert ("x" in producer.reqs_need_send) == (rank != ranks[-1])

    assert producer.finished_sending_reqs == {"p"}
    producer.shutdown()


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
    worker._expired_transfer_ids = {}
    worker.finished_sending_reqs = set()
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.handshake_target_ranks.return_value = [0]
    worker._prepare_push_plan = lambda _meta: TransferPlan({}, ())
    worker._plan_writes = MagicMock(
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
        [_region(0x2000, layer_name="layer.0")],
        {"d-ready": ("t-ready", [[1]]), "d-pending": ("t-pending", [[2]])},
    )
    sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())

    with pytest.raises(RuntimeError, match="engine error"):
        await worker.send_kv_to_decode(b"consumer", sock, meta)

    assert ready_meta.sending == 0
    assert pending_meta.sending == 0
    await asyncio.sleep(0)
    other_tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert other_tasks == []


def _resolve_settings(extra, *, pool=True, register=True):
    kv = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        kv_connector_extra_config=extra,
    )
    return resolve_worker_config(
        extra,
        uses_worker_pool=pool,
        connector=resolve_connector_config(kv),
        engine_sources=resolve_transfer_engine_with_sources(extra, {}).sources,
        needs_bootstrap_registration=register,
        tent_default_timeout_s=DEFAULT_TRANSFER_TIMEOUT_S,
        get_typed=lambda name: getattr(envs, name),
        is_set=envs.is_set,
        get_raw=os.environ.get,
    )


def _attach_test_worker_config(worker, *, extra=None, register=True):
    worker.worker_config, _ = _resolve_settings(
        extra or {}, pool=register, register=register
    )
    worker.connector_config = worker.worker_config.connector


@pytest.mark.parametrize("switch,expected", [(None, True), ("0", False), ("1", False)])
def test_sleep_mode_checks_switch_presence(monkeypatch, switch, expected):
    for name in ("MC_FORCE_MNNVL", "MC_INTRANODE_NVLINK", "MC_USE_TENT", "MC_USE_TEV1"):
        monkeypatch.delenv(name, raising=False)
    if switch is not None:
        monkeypatch.setenv("MC_USE_TENT", switch)
    kv = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"kv_lease_duration": -1, "transfer_engine": "tent"},
    )
    assert MooncakeConnector.supports_sleep_mode(kv) is expected


def test_tent_config_rejects_conflicting_protocol_and_devices():
    with pytest.raises(RuntimeError, match="mooncake_protocol.*device_name"):
        build_tent_config(
            hostname="127.0.0.1",
            protocol="rdma",
            protocol_explicit=True,
            device_name="mlx5_0",
            overrides={
                "transports": {"rdma": {"enable": False}},
                "topology/rdma_whitelist": ["mlx5_1"],
            },
        )


@pytest.mark.parametrize("explicit", [True, False])
def test_config_report_forced_tcp_only_fails_explicit_rdma(explicit):
    extra = {"transfer_engine": "tent"}
    if explicit:
        extra["mooncake_protocol"] = "rdma"
    cfg, _ = _resolve_settings(extra)
    # MC_FORCE_TCP already disabled RDMA during resolution.
    settings = {
        "mooncake.tent.transports.rdma.enable": {"resolved": False, "effective": False},
        "mooncake.tent.transports.force_tcp": {"effective": True},
    }
    result = validate_settings(cfg, settings, caller_sources={}, rdma_whitelist=[])
    (conflict,) = result["errors" if explicit else "warnings"]
    assert not result["warnings" if explicit else "errors"]
    assert conflict["key"] == "vllm.mooncake_protocol"
    assert {item["key"] for item in conflict["evidence"]} == set(settings)


def test_config_report_warns_once_for_overridden_and_clipped_queue_depth():
    cfg, _ = _resolve_settings(
        {
            "transfer_engine": "tent",
            "tent_config": {"transports/rdma/endpoint/max_qp_wr": 4096},
        }
    )
    key = "mooncake.tent.transports.rdma.endpoint.max_qp_wr"
    settings = {
        key: {
            "source": "MC_MAX_WR",
            "history": [{"source": "caller_config", "value": 4096}],
            "resolved": 65536,
            "effective": 32768,
            "reason": "device_limit",
        }
    }
    result = validate_settings(cfg, settings, caller_sources={}, rdma_whitelist=[])
    assert not result["errors"]
    (warning,) = result["warnings"]
    assert warning["key"] == key
    assert warning["changes"] == ["input_override", "effective_change"]


def test_config_sources_and_scope():
    extra = {
        "transfer_mode": "request",
        "layerwise_transfer_interval": [],
        "kv_lease_duration": None,
        "canonical_kv": 1,
        "mamba_checkpoint_backoff": [1],
        "mooncake_protocol": "future_protocol",
        "device_name": None,
        "transfer_timeout_s": -1,
    }
    cfg, _ = _resolve_settings(extra)
    extra.clear()
    shared = cfg.connector
    source = "kv_connector_extra_config"
    assert shared.sources["transfer_mode"] == (
        ConfigSource("connector_default", "request"),
        ConfigSource(source, "request"),
    )
    assert shared.is_active("kv_lease_duration")
    assert shared.sources["kv_lease_duration"][-1] == ConfigSource(source, None)
    assert cfg.kv_retention_timeout == cfg.abort_request_timeout
    assert shared.sources["canonical_kv"][-1] == ConfigSource(source, False, 1)
    assert shared.sources["mamba_checkpoint_backoff"][-1] == ConfigSource(
        source, True, ConfigMarker.OPAQUE
    )
    assert shared.inactive_keys == {"layerwise_transfer_interval"}
    assert shared.sources["layerwise_transfer_interval"][0].value is ConfigMarker.OPAQUE
    assert cfg.inactive_keys == {"tent_config", "transfer_timeout_s"}
    assert cfg.transfer_timeout_s is None
    assert cfg.sources["transfer_timeout_s"] == (ConfigSource(source, -1),)
    assert cfg.device_name is None and cfg.mooncake_protocol == "future_protocol"
    with pytest.raises(KeyError):
        cfg.is_active("transfer_mode")
    with pytest.raises(AttributeError):
        cfg.device_name = "other"
    with pytest.raises(TypeError):
        operator.setitem(cfg.sources, "device_name", ())


@pytest.mark.parametrize("value,expected", [(True, 1.0), ("30", 30.0), (2.5, 2.5)])
def test_config_lease_source(value, expected):
    cfg, _ = _resolve_settings({"kv_lease_duration": value})
    source = cfg.connector.sources["kv_lease_duration"][-1]
    assert type(source.value) is float
    assert source.value == cfg.kv_retention_timeout == expected
    assert source.raw_value == (ConfigMarker.UNSET if type(value) is float else value)


@pytest.mark.parametrize(
    "key,value",
    [("transfer_mode", None), ("kv_lease_duration", 0), ("kv_lease_duration", -1)],
)
def test_config_rejects_invalid_shared_values(key, value):
    with pytest.raises(ValueError, match=key):
        _resolve_settings({key: value})


@pytest.mark.parametrize("extra", [{}, {"num_workers": None}, {"num_workers": []}])
def test_config_inactive_decode_pool(extra):
    cfg, _ = _resolve_settings(extra, pool=False, register=False)
    assert cfg.num_workers is None and not cfg.is_active("num_workers")
    if extra:
        expected = None if extra["num_workers"] is None else ConfigMarker.OPAQUE
        assert cfg.sources["num_workers"][0].value is expected
    else:
        assert "num_workers" not in cfg.sources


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
    expected = (ConfigSource("kv_connector_extra_config", marker),) if extra else ()
    assert cfg.sources.get("tent_config", ()) == expected


@pytest.mark.parametrize("extra", [{}, {"transfer_timeout_s": None}])
def test_config_tent_timeout_default(extra):
    cfg, _ = _resolve_settings(dict(extra, transfer_engine="tent"))
    assert cfg.transfer_timeout_s == DEFAULT_TRANSFER_TIMEOUT_S
    assert cfg.sources["transfer_timeout_s"] == (
        ConfigSource("adapter_default", DEFAULT_TRANSFER_TIMEOUT_S),
    )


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
    "address,register,port",
    [
        ("host:9001", True, "9100"),
        ("host:9001", True, "invalid"),
        ("", True, None),
        (None, False, "invalid"),
    ],
)
def test_config_inactive_port(monkeypatch, address, register, port):
    name = "VLLM_MOONCAKE_BOOTSTRAP_PORT"
    if port is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, port)
    cfg, _ = _resolve_settings({"bootstrap_server_address": address}, register=register)
    assert cfg.bootstrap_port is None and not cfg.is_active("bootstrap_port")
    assert cfg.needs_bootstrap_registration is register
    assert cfg.sources.get("bootstrap_port", ()) == (
        () if port is None else (ConfigSource(name, port),)
    )


@contextlib.contextmanager
def _config_worker(
    config, cls=MooncakeConnector, *, cache=None, launch_bootstrap=False
):
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies(launch_bootstrap=launch_bootstrap) as mocks,
    ):
        connector = cls(
            config, KVConnectorRole.WORKER, cache or _make_test_kv_cache_config()
        )
        worker = connector.connector_worker
        assert worker is not None
        try:
            assert worker.worker_config.connector is connector.connector_config
            yield worker, mocks
        finally:
            worker.shutdown()


@pytest.mark.parametrize(
    "cls", [MooncakeConnector, mooncake_pull_connector.MooncakePullConnector]
)
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer", "kv_both"])
def test_config_worker_pools(cls, role):
    sender = role != "kv_consumer"
    reader = (
        cls is mooncake_pull_connector.MooncakePullConnector and role != "kv_producer"
    )
    count = 2 if sender or reader else None
    config = _make_worker_vllm_config(role, {"num_workers": count})
    config.kv_transfer_config.kv_connector = cls.__name__
    with _config_worker(config, cls) as (worker, _):
        assert hasattr(worker, "_sender_executor") == sender
        assert hasattr(worker, "_reader_executor") == reader
        assert worker.worker_config.is_active("num_workers") == (sender or reader)
        assert worker.worker_config.num_workers == count


@pytest.mark.asyncio
async def test_config_per_instance(monkeypatch):
    config = _make_worker_vllm_config("kv_producer", {"transfer_engine": "invalid"})
    extra = config.kv_transfer_config.kv_connector_extra_config
    sched = MooncakeConnector(
        config, KVConnectorRole.SCHEDULER, _make_test_kv_cache_config()
    )
    assert sched.connector_scheduler.connector_config is sched.connector_config

    extra.update(transfer_engine="te", kv_lease_duration=11, tent_config=123)
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "7")
    with _config_worker(config) as (worker, _):
        cfg = worker.worker_config
        assert sched.connector_config.kv_lease_duration is None
        assert cfg.connector.kv_lease_duration == 11
        extra.update(transfer_engine="invalid", kv_lease_duration=0)
        monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "invalid")
        meta = MooncakeConnectorMetadata()
        meta.reqs_to_send = {"p": ("xfer", [[1]])}
        now = time.perf_counter()
        await worker.record_send_reqs(meta)
        worker._expire_sends()
        assert worker.reqs_need_send["xfer"].expire_time >= now + 11
        assert cfg.abort_request_timeout == 7


@pytest.mark.parametrize("value", [None, "0", "1", "false"])
def test_config_peermem_observation(monkeypatch, value):
    name = "WITH_NVIDIA_PEERMEM"
    # Track setdefault's write even when the variable was initially absent.
    monkeypatch.setenv(name, value or "0")
    if value is None:
        monkeypatch.delenv(name)
    config = _make_worker_vllm_config("kv_consumer")
    config.cache_config.enable_extensible_kv_cache = True
    enabled = value not in (None, "0")
    driver = MagicMock(spec=mooncake_connector.CudaVmmDriver)
    driver.supports_gpudirect_rdma_with_vmm.return_value = True
    with (
        patch.object(mooncake_connector, "get_vmm_driver", return_value=driver),
        _config_worker(config) as (worker, _),
    ):
        source = "adapter_default" if value is None else "preexisting"
        assert worker._peermem_env_observation == PeermemEnvObservation(source, enabled)
        assert os.environ[name] == (value or "0")
        assert driver.supports_gpudirect_rdma_with_vmm.called == enabled


def test_config_rejects_unsupported_rdma_with_vmm(monkeypatch):
    monkeypatch.setenv("WITH_NVIDIA_PEERMEM", "1")
    config = _make_worker_vllm_config("kv_consumer")
    config.cache_config.enable_extensible_kv_cache = True
    with (
        patch.object(mooncake_connector, "get_vmm_driver", return_value=None),
        pytest.raises(RuntimeError, match="GPUDirect RDMA"),
        _config_worker(config),
    ):
        pass


def test_bootstrap_owner_shutdown_uses_local_resources(monkeypatch):
    config = _make_worker_vllm_config("kv_producer")
    monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", "0")
    with _config_worker(config, launch_bootstrap=True) as (worker, mocks):
        port = worker.bootstrap_server.port
        assert port > 0
        # Parallel groups may already be gone by shutdown.
        mocks["get_pp_group"].side_effect = AssertionError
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
    with patch.object(mooncake_connector, "get_pcp_group") as group:
        group.return_value.rank_in_group = rank
        group.return_value.broadcast_object.return_value = "pcp-engine"
        with _config_worker(config, cache=cache) as (worker, _):
            assert not worker.worker_config.is_active("bootstrap_port")
            assert worker.worker_config.needs_bootstrap_registration == (rank == 0)
            if rank:
                assert worker.engine_id == "pcp-engine"
                worker.register_kv_caches(kv)
                assert worker.side_channel_port == 0
            elif mode == "layerwise":
                with pytest.raises(ValueError, match="host and port"):
                    worker.register_kv_caches(kv)
            else:
                with pytest.raises(RuntimeError, match="exited before becoming ready"):
                    worker.register_kv_caches(kv)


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
        producer = _single_layer_worker(vllm_config)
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
            remote_regions = producer.registered_regions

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
        producer = _single_layer_worker(vllm_config)
        origin_loop = producer.sender_loop
        producer.sender_loop = asyncio.get_running_loop()

        meta = SendBlockMeta(
            "p-q", "xfer-q", [[1]], asyncio.Event(), expire_time=time.perf_counter() - 1
        )
        meta.ready.set()
        producer.reqs_need_send["xfer-q"] = meta
        regions = producer.registered_regions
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


def _far_mc_sched(
    num_blocks: int = 10000, async_sched: bool = False, conn: str = "MooncakeConnector"
):
    cfg = create_vllm_config(kv_connector=conn, kv_role="kv_producer")
    cfg.scheduler_config.async_scheduling = async_sched
    cuda = MagicMock(is_cuda_alike=MagicMock(return_value=True))
    with patch.object(mooncake_connector, "current_platform", cuda):
        return create_scheduler(cfg, num_blocks=num_blocks)


def _far_mc_req(rid: int, num_tokens: int):
    req = create_request(request_id=rid, num_tokens=num_tokens, do_remote_decode=True)
    assert req.kv_transfer_params is not None
    req.kv_transfer_params["transfer_id"] = f"xfer-{rid}"
    return req


def test_far_scheduler_and_guards():
    from vllm.distributed.kv_transfer.kv_connector.utils import ForwardAnchoredSends
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    sched = _far_mc_sched()
    r_chunk = _far_mc_req(1, 150)
    sched.add_request(r_chunk)
    # Unarmed prefill chunk (1 of 3) must not block prefix-cache reset.
    assert r_chunk.request_id in sched.schedule().num_scheduled_tokens
    assert sched.connector.can_preempt(r_chunk.request_id)
    assert sched.reset_prefix_cache(reset_running_requests=True)
    metas = [sched.schedule().kv_connector_metadata for _ in range(3)]
    assert metas[0].reqs_to_send == {"id-1": ("xfer-1", [])}
    assert [m.reqs_to_arm for m in metas[:2]] == [{}, {}]
    assert len(metas[2].reqs_to_arm["id-1"][1][0]) == 10
    assert not sched.connector.can_preempt("id-1")
    with pytest.raises(RuntimeError):
        sched.reset_prefix_cache(reset_running_requests=True)

    r_ok, r_ab = _far_mc_req(2, 20), _far_mc_req(3, 20)
    sched.add_request(r_ok)
    sched.add_request(r_ab)
    out = sched.schedule()
    assert set(out.kv_connector_metadata.reqs_to_arm) == {"id-2", "id-3"}
    sched.finish_requests(r_ab.request_id, RequestStatus.FINISHED_ABORTED)
    sched.update_from_output(out, create_model_runner_output([r_ok]))
    meta = sched.schedule().kv_connector_metadata
    assert meta.reqs_to_commit == {"xfer-2"} and meta.reqs_not_processed == {"xfer-3"}
    assert meta.reqs_to_send == {} and {"id-2", "id-3"} <= set(sched.requests)

    # Async scheduling leaves defer_block_free off for non-FAR requests while
    # scoping preemption & prefix-cache reset guards to armed requests.
    fenced = _far_mc_sched(num_blocks=5, async_sched=True)
    assert not fenced.defer_block_free
    r_decode = create_request(request_id=1, num_tokens=16, max_tokens=8)
    fenced.add_request(r_decode)
    assert r_decode.request_id in fenced.schedule().num_scheduled_tokens
    assert fenced.connector.can_preempt(r_decode.request_id)
    assert fenced.reset_prefix_cache(reset_running_requests=True)

    pf = _far_mc_req(2, 48)
    fenced.add_request(pf)
    assert fenced.schedule().kv_connector_metadata.reqs_to_arm
    assert not fenced.connector.can_preempt(pf.request_id)
    with pytest.raises(RuntimeError):
        fenced.reset_prefix_cache(reset_running_requests=True)
    assert not fenced.schedule().num_scheduled_tokens
    assert pf.status == RequestStatus.RUNNING

    # Pull connector & HiSparse disable FAR; arm() clips DCP/SWA & skips sync/checksum.
    pull = _far_mc_sched(conn="MooncakePullConnector")
    pull.add_request(_far_mc_req(4, 20))
    assert not pull.connector.connector_scheduler.far.enabled
    assert pull.schedule().kv_connector_metadata.reqs_to_arm == {}
    assert not ForwardAnchoredSends(
        SimpleNamespace(hisparse_host_num_blocks=16), True
    ).enabled

    far = ForwardAnchoredSends(SimpleNamespace(hisparse_host_num_blocks=None), True)
    r_clip, r_chk, r_sync = (
        _far_mc_req(10, 128),
        _far_mc_req(11, 128),
        _far_mc_req(12, 32),
    )
    for r in (r_clip, r_chk):
        far.track(r)
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    group = make_kv_cache_group(
        ["swa"], SlidingWindowManager.layer_config(spec, sliding_window=64)
    )
    kv = KVCacheManager(
        KVCacheConfig(16, [], [group]),
        max_model_len=128,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=False,
    )
    assert kv.allocate_slots(r_clip, 128) is not None
    original = kv.get_block_ids(r_clip.request_id)
    o = SimpleNamespace(
        has_sync_kv_loads=False,
        kv_checksum_scheduled=SimpleNamespace(reqs_to_send={r_chk.request_id: None}),
        num_scheduled_tokens={r_clip.request_id: 128, r_chk.request_id: 128},
    )
    assert far.arm(o, kv) == [(r_clip, ([0, 0, 0, 0, *original[0][4:]],))]
    assert kv.get_block_ids(r_clip.request_id) == original
    assert far.finish(r_clip) and not far.finish(r_chk)
    for o_sync in (
        SimpleNamespace(
            has_sync_kv_loads=True,
            kv_checksum_scheduled=None,
            num_scheduled_tokens={r_sync.request_id: 32},
        ),
        SimpleNamespace(
            has_sync_kv_loads=False,
            kv_connector_block_state=SimpleNamespace(has_inflight_sync_kv_loads=True),
            kv_checksum_scheduled=None,
            num_scheduled_tokens={r_sync.request_id: 32},
        ),
    ):
        far.track(r_sync)
        assert far.arm(o_sync, kv) == [] and not far.finish(r_sync)


@contextlib.contextmanager
def _far_mc_worker(remote_tp_size: int = 1):
    cuda = MagicMock(is_cuda_alike=MagicMock(return_value=True), set_device=MagicMock())
    started, release = threading.Event(), threading.Event()

    def block(*_: object) -> None:
        started.set()
        assert release.wait(5)

    with patch.object(mooncake_connector, "current_platform", cuda):
        w = _gqa_worker(1, kv_role="kv_producer")
        decoder = _gqa_worker(remote_tp_size, kv_role="kv_consumer")
        (reg,) = decoder.registered_regions
        decoder.shutdown()
        orig_loop, w.sender_loop = w.sender_loop, asyncio.get_running_loop()
        sock = AsyncMock(spec=zmq.asyncio.Socket, send_multipart=AsyncMock())

        def make_pull(rid: str = "d-req-1", rank: int = 0, port: int = 54321):
            return msgspec.structs.replace(
                _xfer_meta([reg], {rid: ("xfer-1", [[20, 21]])}),
                remote_port=port,
                remote_tp_size=remote_tp_size,
                remote_tp_rank=rank,
            )

        def last_resp() -> MooncakeXferResponse:
            return w._xfer_resp_decoder.decode(sock.send_multipart.call_args.args[0][1])

        async def wait_pull(meta: MooncakeXferMetadata) -> asyncio.Task[None]:
            waiting, orig = asyncio.Event(), mooncake_connector.SendBlockMeta

            class _WaitEvent(asyncio.Event):
                async def wait(self):
                    waiting.set()
                    return await super().wait()

            with patch.object(
                mooncake_connector,
                "SendBlockMeta",
                lambda *a, **kw: orig(*a, **{**kw, "ready": _WaitEvent()}),
            ):
                task = asyncio.create_task(w.send_kv_to_decode(b"d", sock, meta))
                await asyncio.wait_for(waiting.wait(), timeout=5)
            return task

        try:
            yield SimpleNamespace(
                w=w,
                sock=sock,
                pull=make_pull,
                resp=last_resp,
                wait_pull=wait_pull,
                started=started,
                release=release,
                block=block,
            )
        finally:
            release.set()
            w.sender_loop = orig_loop
            w.shutdown()


@pytest.mark.asyncio
async def test_far_worker_send_dedup_and_commit():
    order: list[str] = []
    reqs = {"p-req-1": ("xfer-1", [[10, 11]])}
    arm_m, commit = MooncakeConnectorMetadata(), MooncakeConnectorMetadata()
    arm_m.reqs_to_arm, commit.reqs_to_commit = reqs, {"xfer-1"}

    with _far_mc_worker(remote_tp_size=2) as h:
        pull_r0, pull_r1 = h.pull("d-r0", 0), h.pull("d-r1", 1)
        ev = SimpleNamespace(
            record=lambda: order.append("record"),
            synchronize=lambda: order.append("sync"),
        )

        def send_and_block(*_: object) -> None:
            order.append("send")
            h.block()

        with (
            patch("torch.cuda.Event", return_value=ev),
            patch.object(h.w, "_send_blocks", side_effect=send_and_block),
        ):
            pull = await h.wait_pull(pull_r0)
            h.w.wait_for_save(arm_m)
            assert await asyncio.to_thread(h.started.wait, 5)
            await h.w.send_kv_to_decode(b"r0-dup-inflight", h.sock, pull_r0)
            assert h.resp().err_reqs == ["d-r0"] and not h.resp().ok_reqs
            assert h.resp().err_msg == "Duplicate pull from consumer worker on P side."
            h.release.set()
            await asyncio.wait_for(pull, timeout=5)
            assert order == ["record", "sync", "send"] and h.w.get_finished()[0] is None

        # Post-completion duplicate from rank 0 cannot starve rank 1.
        with patch.object(h.w, "_send_blocks") as mock_send:
            await h.w.send_kv_to_decode(b"r0-dup-after", h.sock, pull_r0)
            assert h.resp().err_reqs == ["d-r0"] and not h.resp().ok_reqs
            mock_send.assert_not_called()
            assert "xfer-1" in h.w.reqs_need_send

        # Failed rank 1 releases its claim so retry succeeds; excess peer rejected.
        with patch.object(h.w, "_send_blocks", return_value="rdma error"):
            await h.w.send_kv_to_decode(b"r1-fail", h.sock, pull_r1)
            assert h.resp().err_reqs == ["d-r1"] and "xfer-1" in h.w.reqs_need_send
        with patch.object(h.w, "_send_blocks", return_value=None):
            await h.w.send_kv_to_decode(b"r1-retry", h.sock, pull_r1)
            assert h.resp().ok_reqs == ["d-r1"] and h.w.get_finished()[0] is None
            await h.w.send_kv_to_decode(b"extra", h.sock, h.pull("d-extra", 1, 54322))
            assert h.resp().err_reqs == ["d-extra"]
            assert h.resp().err_msg == "Transfer already satisfied on P side."
        await h.w.record_send_reqs(commit)
        assert h.w.get_finished()[0] == {"p-req-1"}


@pytest.mark.asyncio
async def test_far_worker_cancel_and_error_settlement():
    reqs = {"p-req-1": ("xfer-1", [[10, 11]])}
    commit, cancel = MooncakeConnectorMetadata(), MooncakeConnectorMetadata()
    commit.reqs_to_commit, cancel.reqs_not_processed = {"xfer-1"}, {"xfer-1"}

    # 1) Commit before forward sync defers lease expiry until ready.
    with _far_mc_worker() as h:
        arm = asyncio.create_task(
            h.w._arm_send_reqs(reqs, SimpleNamespace(synchronize=h.block))
        )
        assert await asyncio.to_thread(h.started.wait, 5)
        await h.w.record_send_reqs(commit)
        assert h.w.reqs_need_send["xfer-1"].expire_time == float("inf")
        h.release.set()
        await asyncio.wait_for(arm, timeout=5)
        assert h.w.reqs_need_send["xfer-1"].expire_time < float("inf")

    # 2) Cancel before event wakes waiting D & guards transfer_id reuse.
    with _far_mc_worker() as h, patch.object(h.w, "_send_blocks") as mock_send:
        pull = await h.wait_pull(h.pull())
        arm = asyncio.create_task(
            h.w._arm_send_reqs(reqs, SimpleNamespace(synchronize=h.block))
        )
        assert await asyncio.to_thread(h.started.wait, 5)
        await h.w.record_send_reqs(cancel)
        retry = SendBlockMeta("p-retry", "xfer-1", [[30, 31]], asyncio.Event())
        h.w.reqs_need_send["xfer-1"] = retry
        await asyncio.wait_for(pull, timeout=5)
        h.release.set()
        await asyncio.wait_for(arm, timeout=5)
        mock_send.assert_not_called()
        assert h.resp().err_reqs == ["d-req-1"] and not retry.ready.is_set()
        assert h.w.get_finished()[0] == {"p-req-1"}

    # 3) Cancel while in-flight isolates transfer_id reuse & defers free until exit.
    with _far_mc_worker() as h, patch.object(h.w, "_send_blocks", side_effect=h.block):
        await h.w._arm_send_reqs(reqs, MagicMock())
        pull = asyncio.create_task(h.w.send_kv_to_decode(b"d", h.sock, h.pull()))
        assert await asyncio.to_thread(h.started.wait, 5)
        assert "xfer-1" not in h.w._expired_transfer_ids
        await h.w.record_send_reqs(cancel)
        assert "xfer-1" in h.w._expired_transfer_ids and h.w.get_finished()[0] is None
        await h.w._arm_send_reqs({"p-retry": ("xfer-1", [[30, 31]])}, MagicMock())
        retry = h.w.reqs_need_send["xfer-1"]
        h.release.set()
        await asyncio.wait_for(pull, timeout=5)
        assert h.w.get_finished()[0] == {"p-req-1"}
        assert h.w.reqs_need_send.get("xfer-1") is retry and not retry.cancelled

    # 4) Forward sync error wakes waiting D & releases on commit.
    with _far_mc_worker() as h:
        pull = await h.wait_pull(h.pull())
        await h.w._arm_send_reqs(
            reqs, SimpleNamespace(synchronize=MagicMock(side_effect=RuntimeError))
        )
        await asyncio.wait_for(pull, timeout=5)
        assert h.resp().err_reqs == ["d-req-1"]
        assert h.resp().err_msg == "Request cancelled on P side."
        await h.w.record_send_reqs(commit)
        assert h.w.get_finished()[0] == {"p-req-1"}


@pytest.mark.asyncio
async def test_far_release_only_before_ready_settles_on_ready():
    """FAR commit -> release-only -> ready must still settle once ready."""
    with _far_mc_worker() as h:
        reqs = {"p-req-1": ("xfer-1", [[10, 11]])}
        commit = MooncakeConnectorMetadata()
        commit.reqs_to_commit = {"xfer-1"}
        release = msgspec.structs.replace(
            h.pull("d-req-1", 0), req_blocks={"d-req-1": ("xfer-1", [])}
        )
        sync_started = threading.Event()

        def sync() -> None:
            sync_started.set()
            assert h.release.wait(5)

        arm = asyncio.create_task(
            h.w._arm_send_reqs(reqs, SimpleNamespace(synchronize=sync))
        )
        assert await asyncio.to_thread(sync_started.wait, 5)

        # Commit and release-only arrive while kv_ready is still pending.
        await h.w.record_send_reqs(commit)
        await asyncio.wait_for(h.w.send_kv_to_decode(b"d", h.sock, release), timeout=2)
        assert h.resp().ok_reqs == ["d-req-1"]
        send_meta = h.w.reqs_need_send["xfer-1"]
        assert not send_meta.awaiting_commit and not send_meta.ready.is_set()
        assert h.w.get_finished()[0] is None

        # Once kv_ready fires, the armed send must settle immediately instead
        # of staying pinned until kv_retention_timeout.
        h.release.set()
        await asyncio.wait_for(arm, timeout=5)
        assert "xfer-1" not in h.w.reqs_need_send
        assert h.w.get_finished()[0] == {"p-req-1"}


@pytest.mark.asyncio
@pytest.mark.parametrize("settled_by", ["commit", "cancel"])
async def test_far_natural_orphan_expiry_settles_late_arm_and_retry(settled_by):
    with _far_mc_worker() as h:
        release = msgspec.structs.replace(
            h.pull("d-req-1", 0), req_blocks={"d-req-1": ("xfer-1", [])}
        )
        await asyncio.wait_for(h.w.send_kv_to_decode(b"d", h.sock, release), timeout=2)
        assert h.resp().ok_reqs == ["d-req-1"]
        pending = h.w.reqs_need_send["xfer-1"]
        assert pending.p_req_id == "" and pending.expire_time < float("inf")
        assert "xfer-1" not in h.w._expired_transfer_ids

        # Natural orphan expiry creates the tombstone without manual seeding.
        pending.expire_time = time.perf_counter() - 1
        h.w._expire_sends()
        assert "xfer-1" not in h.w.reqs_need_send
        assert "xfer-1" in h.w._expired_transfer_ids
        assert "xfer-1" in h.w._orphan_expired_transfers
        assert h.w.get_kv_connector_stats() is None

        # A late arm after expiry is settled and frees blocks on commit/cancel.
        await h.w._arm_send_reqs({"p-req-1": ("xfer-1", [[10, 11]])}, MagicMock())
        armed = h.w.reqs_need_send["xfer-1"]
        assert armed.cancelled and armed.awaiting_commit
        assert h.w.get_finished()[0] is None
        settled = MooncakeConnectorMetadata()
        if settled_by == "commit":
            settled.reqs_to_commit = {"xfer-1"}
        else:
            settled.reqs_not_processed = {"xfer-1"}
        await h.w.record_send_reqs(settled)
        assert "xfer-1" not in h.w.reqs_need_send
        assert h.w.get_finished()[0] == {"p-req-1"}

        # Retrying the same transfer_id inside the tombstone window is also
        # settled immediately instead of reactivating the transfer.
        await h.w._arm_send_reqs({"p-req-2": ("xfer-1", [[12, 13]])}, MagicMock())
        retried = h.w.reqs_need_send["xfer-1"]
        assert retried.cancelled and retried.awaiting_commit
        commit = MooncakeConnectorMetadata()
        commit.reqs_to_commit = {"xfer-1"}
        await h.w.record_send_reqs(commit)
        assert "xfer-1" not in h.w.reqs_need_send
        assert h.w.get_finished()[0] == {"p-req-2"}

        # Once the tombstone window passes, the id can be armed normally.
        h.w._expired_transfer_ids["xfer-1"] = time.perf_counter() - (
            h.w.worker_config.abort_request_timeout + 1
        )
        h.w._expire_sends()
        assert "xfer-1" not in h.w._expired_transfer_ids
        assert "xfer-1" not in h.w._orphan_expired_transfers
        await h.w._arm_send_reqs({"p-req-3": ("xfer-1", [[14, 15]])}, MagicMock())
        reused = h.w.reqs_need_send["xfer-1"]
        assert reused.p_req_id == "p-req-3" and not reused.cancelled


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("enable_prefix_caching", "mamba_bs_mult", "checkpoint_backoff"),
    [(True, 1, False), (True, 4, True), (False, 0, False)],
    ids=[
        "prefix-cache-aligned",
        "coarser-mamba-checkpoint-backoff",
        "no-prefix-cache",
    ],
)
def test_far_hybrid_mamba_arms_and_settles(
    enable_prefix_caching: bool, mamba_bs_mult: int, checkpoint_backoff: bool
):
    extra = {"mamba_checkpoint_backoff": True} if checkpoint_backoff else None
    cfg = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        kv_connector_extra_config=extra,
    )
    cfg.cache_config.enable_prefix_caching = enable_prefix_caching
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    bs = cfg.cache_config.block_size
    mamba_bs = bs * mamba_bs_mult if mamba_bs_mult else cfg.model_config.max_model_len
    kv_cfg = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["mla.0"],
                MLAAttentionSpec(
                    block_size=bs, num_kv_heads=1, head_size=64, dtype=torch.float16
                ),
            ),
            make_kv_cache_group(
                ["kda.0"],
                MambaSpec(
                    shapes=((4, 3), (2, 8, 8)),
                    dtypes=(torch.float16, torch.float32),
                    block_size=mamba_bs,
                ),
                manager_config=MambaManager.config(
                    enable_prefix_caching=enable_prefix_caching
                ),
            ),
        ],
        hash_block_size=bs,
    )
    cuda = MagicMock(is_cuda_alike=MagicMock(return_value=True))
    with patch.object(mooncake_connector, "current_platform", cuda):
        sched = create_scheduler(
            cfg,
            num_blocks=10000,
            kv_cache_config=kv_cfg,
            hash_block_size=bs,
            scheduler_block_size=mamba_bs,
        )
    assert isinstance(sched.connector, MooncakeConnector)
    assert sched.connector.connector_scheduler is not None
    assert sched.connector.connector_scheduler.far.enabled

    req = _far_mc_req(4, 150)
    sched.add_request(req)
    expected_prompt = (
        sched.kv_cache_manager.get_state_checkpoint_tokens(150)
        if checkpoint_backoff
        else 149
    )
    assert req.num_prompt_tokens == expected_prompt

    metas: list[MooncakeConnectorMetadata] = []
    for _ in range(10):
        out = sched.schedule()
        assert isinstance(out.kv_connector_metadata, MooncakeConnectorMetadata)
        metas.append(out.kv_connector_metadata)
        if req.num_computed_tokens >= req.num_prompt_tokens:
            break
        assert out.kv_connector_metadata.reqs_to_arm == {}
        mro = create_model_runner_output([req])
        mro.sampled_token_ids = [[]]
        sched.update_from_output(out, mro)
    else:
        pytest.fail("Request did not finish prefill within bounded steps")

    assert len(metas) >= 2 and metas[0].reqs_to_send == {"id-4": ("xfer-4", [])}
    armed_xfer_id, armed_blocks = metas[-1].reqs_to_arm[req.request_id]
    assert armed_xfer_id == "xfer-4"
    mamba_armed = armed_blocks[1]
    assert mamba_armed[-1] != 0
    if enable_prefix_caching:
        assert mamba_armed[:-1] == [0] * (len(mamba_armed) - 1)
    else:
        assert len(mamba_armed) == 1

    sched.update_from_output(out, create_model_runner_output([req]))
    post_finish_blocks = [
        list(b)
        for b in sched.kv_cache_manager.get_block_ids_for_computed_tokens(
            req.request_id, req.num_prompt_tokens
        )
    ]
    assert armed_blocks == post_finish_blocks

    meta = sched.schedule().kv_connector_metadata
    assert isinstance(meta, MooncakeConnectorMetadata)
    assert meta.reqs_to_commit == {"xfer-4"} and meta.reqs_to_send == {}


@pytest.mark.asyncio
async def test_peer_channel_multiplexes_400_concurrent_pulls_and_heartbeats():
    """Over 341 concurrent pulls must reuse one DEALER channel without EMFILE."""
    ctx = zmq.asyncio.Context()
    router = ctx.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    addr = f"tcp://127.0.0.1:{port}"
    encoder = msgspec.msgpack.Encoder()
    meta_dec = msgspec.msgpack.Decoder(MooncakeXferMetadata)
    hb_dec = msgspec.msgpack.Decoder(MooncakeLeaseHeartbeat)

    async def router_server():
        delayed: list[tuple[bytes, MooncakeXferMetadata]] = []
        while True:
            try:
                ident, payload = await router.recv_multipart()
            except (asyncio.CancelledError, zmq.ContextTerminated):
                return
            hb = hb_dec.decode(payload)
            if hb.lease_transfer_ids:
                resp = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.FINISH, pull_id=hb.pull_id
                )
                await router.send_multipart((ident, encoder.encode(resp)))
                continue
            meta = meta_dec.decode(payload)
            if "probe" in meta.req_blocks:
                resp = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.FINISH,
                    ok_reqs=list(meta.req_blocks),
                    layout_id=meta.layout_id,
                    pull_id=meta.pull_id,
                )
                await router.send_multipart((ident, encoder.encode(resp)))
            else:
                delayed.append((ident, meta))
                # Release all 400 pulls out-of-order once all have arrived!
                if len(delayed) == 400:
                    for c_ident, c_meta in reversed(delayed):
                        resp = MooncakeXferResponse(
                            status=MooncakeXferResponseStatus.FINISH,
                            ok_reqs=list(c_meta.req_blocks),
                            layout_id=c_meta.layout_id,
                            pull_id=c_meta.pull_id,
                        )
                        await router.send_multipart((c_ident, encoder.encode(resp)))
                    delayed.clear()

    srv_task = asyncio.create_task(router_server())
    vllm_config = _make_worker_vllm_config(
        "kv_consumer", kv_connector_extra_config={"kv_lease_duration": 30.0}
    )
    socket_opens = 0
    orig_make = make_zmq_socket

    @contextlib.contextmanager
    def counting_make_zmq_socket(*args, **kwargs):
        nonlocal socket_opens
        socket_opens += 1
        with orig_make(*args, **kwargs) as s:
            yield s

    try:
        with (
            set_current_vllm_config(vllm_config),
            patch_worker_dependencies(),
            patch.object(
                mooncake_connector, "make_zmq_socket", counting_make_zmq_socket
            ),
        ):
            worker = MooncakeConnector(
                vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
            ).connector_worker
            assert worker is not None
            # 1) Probe pull negotiates mux support.
            probe = {
                "probe": PullReqMeta(
                    d_req_id="probe",
                    transfer_id="tx-probe",
                    local_block_ids=[[1]],
                    remote_engine_id="p0",
                    remote_bootstrap_addr="http://bootstrap:1",
                    pull_tasks_count=1,
                )
            }
            await worker.receive_kv_from_single_worker(addr, probe)
            assert addr in worker._mux_peers

            # 2) Launch 400 concurrent pulls (> 1023/3=341 default ZMQ limit)
            # plus 5 lease heartbeats all over ONE persistent _PeerChannel!
            pulls = [
                {
                    f"r-{i}": PullReqMeta(
                        d_req_id=f"r-{i}",
                        transfer_id=f"tx-{i}",
                        local_block_ids=[[i + 1]],
                        remote_engine_id="p0",
                        remote_bootstrap_addr="http://bootstrap:1",
                        pull_tasks_count=1,
                    )
                }
                for i in range(400)
            ]
            tasks = [
                asyncio.create_task(worker.receive_kv_from_single_worker(addr, p))
                for p in pulls
            ]
            hb_tasks = [
                asyncio.create_task(worker._send_heartbeat_to_worker(addr, [f"tx-{i}"]))
                for i in range(5)
            ]
            await asyncio.wait_for(asyncio.gather(*tasks, *hb_tasks), timeout=15)

            # Exactly 2 DEALER sockets opened total: 1 probe + 1 persistent mux channel.
            assert socket_opens == 2
            assert list(worker._peer_channels) == [addr]
            assert len(worker.finished_recving_reqs) == 401
            assert worker.get_block_ids_with_load_errors() == set()
            worker.shutdown()
    finally:
        srv_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await srv_task
        router.close(linger=0)
        ctx.term()


@pytest.mark.asyncio
async def test_peer_channel_handles_layout_miss_and_peer_disconnect():
    """LAYOUT_MISS retries on the same channel; peer drop fails all waiters."""
    ctx = zmq.asyncio.Context()
    router = ctx.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    addr = f"tcp://127.0.0.1:{port}"
    encoder = msgspec.msgpack.Encoder()
    meta_dec = msgspec.msgpack.Decoder(MooncakeXferMetadata)
    miss_sent = False
    drop_waiters_ready = asyncio.Event()
    dropped_received = 0

    async def router_server():
        nonlocal miss_sent, dropped_received
        while True:
            try:
                ident, payload = await router.recv_multipart()
            except (asyncio.CancelledError, zmq.ContextTerminated):
                return
            meta = meta_dec.decode(payload)
            req_id = next(iter(meta.req_blocks))
            if req_id == "r-miss" and not miss_sent:
                miss_sent = True
                resp = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.LAYOUT_MISS,
                    pull_id=meta.pull_id,
                )
                await router.send_multipart((ident, encoder.encode(resp)))
            elif req_id.startswith("r-drop"):
                dropped_received += 1
                if dropped_received == 2:
                    drop_waiters_ready.set()
            else:
                resp = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.FINISH,
                    ok_reqs=list(meta.req_blocks),
                    layout_id=meta.layout_id,
                    pull_id=meta.pull_id,
                )
                await router.send_multipart((ident, encoder.encode(resp)))

    srv_task = asyncio.create_task(router_server())
    vllm_config = _make_worker_vllm_config("kv_consumer")
    try:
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
            worker._kv_layout_id = 0xBEEF
            worker._mux_peers.add(addr)
            worker._acked_layout_peers.add(addr)
            worker._remote_agents = {"p0": {0: {0: addr}}}

            # 1) LAYOUT_MISS retries with layout on the same multiplexed channel.
            m_miss = {
                "r-miss": PullReqMeta(
                    d_req_id="r-miss",
                    transfer_id="tx-miss",
                    local_block_ids=[[10]],
                    remote_engine_id="p0",
                    remote_bootstrap_addr="http://bootstrap:1",
                    pull_tasks_count=1,
                )
            }
            await asyncio.wait_for(
                worker.receive_kv_from_single_worker(addr, m_miss), timeout=5
            )
            assert miss_sent
            assert "r-miss" in worker.finished_recving_reqs
            assert addr in worker._acked_layout_peers

            # 2) Two concurrent pulls are in-flight when peer closes -> both fail.
            d1 = {
                "r-drop-1": PullReqMeta(
                    d_req_id="r-drop-1",
                    transfer_id="tx-d1",
                    local_block_ids=[[21]],
                    remote_engine_id="p0",
                    remote_bootstrap_addr="http://bootstrap:1",
                    pull_tasks_count=1,
                )
            }
            d2 = {
                "r-drop-2": PullReqMeta(
                    d_req_id="r-drop-2",
                    transfer_id="tx-d2",
                    local_block_ids=[[22]],
                    remote_engine_id="p0",
                    remote_bootstrap_addr="http://bootstrap:1",
                    pull_tasks_count=1,
                )
            }
            t1 = asyncio.create_task(worker.receive_kv_from_single_worker(addr, d1))
            t2 = asyncio.create_task(worker.receive_kv_from_single_worker(addr, d2))
            await asyncio.wait_for(drop_waiters_ready.wait(), timeout=5)
            srv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await srv_task
            router.close(linger=0)

            await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5)
            assert worker.get_block_ids_with_load_errors() == {21, 22}
            assert addr not in worker._peer_channels
            assert addr not in worker._mux_peers
            assert addr not in worker._acked_layout_peers
            assert "p0" not in worker._remote_agents
            worker.shutdown()
    finally:
        if not srv_task.done():
            srv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await srv_task
        if not router.closed:
            router.close(linger=0)
        ctx.term()


@pytest.mark.asyncio
async def test_peer_channel_fallback_for_legacy_producer_without_pull_id():
    """A producer returning pull_id=0 never promotes the peer to mux mode."""
    worker = _packed_mla_worker([0])
    addr = "tcp://legacy-peer:1"
    finish = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.FINISH, ok_reqs=["d"], pull_id=0
    )
    await _pull_once(worker, addr, [finish])
    assert addr not in worker._mux_peers
    assert addr not in worker._peer_channels


@pytest.mark.asyncio
async def test_peer_channel_response_timeout_evicts_and_rebuilds_channel():
    """Response/heartbeat timeouts abort the channel so later requests rebuild."""
    ctx = zmq.asyncio.Context()
    router = ctx.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    addr = f"tcp://127.0.0.1:{port}"
    encoder = msgspec.msgpack.Encoder()
    meta_dec = msgspec.msgpack.Decoder(MooncakeXferMetadata)
    hb_dec = msgspec.msgpack.Decoder(MooncakeLeaseHeartbeat)

    async def router_server():
        while True:
            try:
                ident, payload = await router.recv_multipart()
            except (asyncio.CancelledError, zmq.ContextTerminated):
                return
            hb = hb_dec.decode(payload)
            if hb.lease_transfer_ids:
                if "tx-hang" in hb.lease_transfer_ids:
                    continue
                resp = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.FINISH, pull_id=hb.pull_id
                )
                await router.send_multipart((ident, encoder.encode(resp)))
                continue
            meta = meta_dec.decode(payload)
            if "r-timeout" in meta.req_blocks:
                # Drop response to trigger client-side timeout.
                continue
            resp = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                ok_reqs=list(meta.req_blocks),
                layout_id=meta.layout_id,
                pull_id=meta.pull_id,
            )
            await router.send_multipart((ident, encoder.encode(resp)))

    def _pull(req_id: str, block_id: int) -> dict[str, PullReqMeta]:
        return {
            req_id: PullReqMeta(
                d_req_id=req_id,
                transfer_id=f"tx-{req_id}",
                local_block_ids=[[block_id]],
                remote_engine_id="p0",
                remote_bootstrap_addr="http://bootstrap:1",
                pull_tasks_count=1,
            )
        }

    srv_task = asyncio.create_task(router_server())
    vllm_config = _make_worker_vllm_config(
        "kv_consumer", kv_connector_extra_config={"kv_lease_duration": 1.2}
    )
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
            worker._remote_agents = {"p0": {0: {0: addr}}}

            # 1) Probe negotiates mux; second pull creates channel ch1.
            await asyncio.wait_for(
                worker.receive_kv_from_single_worker(addr, _pull("r-probe", 1)),
                timeout=5,
            )
            assert addr in worker._mux_peers
            await asyncio.wait_for(
                worker.receive_kv_from_single_worker(addr, _pull("r-ok-1", 2)),
                timeout=5,
            )
            ch1 = worker._peer_channels[addr]
            assert not ch1.closed

            # 2) Response timeout aborts and evicts ch1 and clears _mux_peers.
            orig_worker_config = worker.worker_config
            worker.worker_config = replace(
                orig_worker_config, abort_request_timeout=-59
            )
            await asyncio.wait_for(
                worker.receive_kv_from_single_worker(addr, _pull("r-timeout", 3)),
                timeout=5,
            )
            worker.worker_config = orig_worker_config
            assert ch1.closed
            assert ch1._pending == {}
            assert addr not in worker._peer_channels
            assert addr not in worker._mux_peers
            assert worker.get_block_ids_with_load_errors() == {3}

            # 3) Next pull succeeds on a fresh socket (re-adds _mux_peers), and
            #    the pull after that builds a brand-new _PeerChannel.
            await asyncio.wait_for(
                worker.receive_kv_from_single_worker(addr, _pull("r-reprobe", 4)),
                timeout=5,
            )
            assert addr in worker._mux_peers
            await asyncio.wait_for(
                worker.receive_kv_from_single_worker(addr, _pull("r-ok-2", 5)),
                timeout=5,
            )
            ch2 = worker._peer_channels[addr]
            assert ch2 is not ch1
            assert not ch2.closed
            assert {"r-reprobe", "r-ok-2"} <= worker.finished_recving_reqs

            # 4) Stale abort of ch1 must not evict the newly registered ch2.
            worker._abort_peer_channel(addr, ch1)
            assert worker._peer_channels.get(addr) is ch2
            assert addr in worker._mux_peers

            # 5) Heartbeat timeout on ch2 also aborts and evicts ch2.
            await asyncio.wait_for(
                worker._send_heartbeat_to_worker(addr, ["tx-hang"]),
                timeout=5,
            )
            assert ch2.closed
            assert ch2._pending == {}
            assert addr not in worker._peer_channels
            assert addr not in worker._mux_peers
            worker.shutdown()
    finally:
        srv_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await srv_task
        router.close(linger=0)
        ctx.term()


@pytest.mark.asyncio
async def test_peer_channel_send_timeout_aborts_and_evicts_channel():
    """A blocked send or _send_lock times out and aborts the channel."""
    ctx = zmq.asyncio.Context()
    router = ctx.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    addr = f"tcp://127.0.0.1:{port}"
    vllm_config = _make_worker_vllm_config("kv_consumer")
    try:
        with (
            set_current_vllm_config(vllm_config),
            patch_worker_dependencies(),
            patch.object(mooncake_connector, "make_zmq_socket", make_zmq_socket),
            patch.object(mooncake_connector, "_PEER_SEND_TIMEOUT_S", 0.1),
        ):
            worker = MooncakeConnector(
                vllm_config, KVConnectorRole.WORKER, _make_test_kv_cache_config()
            ).connector_worker
            assert worker is not None

            # Case A: sock.send blocks until send timeout fires.
            worker._mux_peers.add(addr)
            ch1 = worker._get_or_create_peer_channel(addr)
            assert ch1._sock.getsockopt(zmq.SNDTIMEO) == 100
            never_send = asyncio.Event()

            async def _hanging_send(_payload: bytes) -> None:
                await never_send.wait()

            ch1._sock.send = _hanging_send
            with pytest.raises(TimeoutError):
                await ch1.start_pull(1, b"payload")
            assert ch1.closed
            assert ch1._pending == {}
            assert addr not in worker._peer_channels
            assert addr not in worker._mux_peers

            # Case B: _send_lock is held by another coroutine -> send timeout.
            worker._mux_peers.add(addr)
            ch2 = worker._get_or_create_peer_channel(addr)
            assert ch2 is not ch1
            await ch2._send_lock.acquire()
            try:
                with pytest.raises(TimeoutError):
                    await ch2.request_single(2, b"payload", timeout=0.1)
            finally:
                ch2._send_lock.release()
            assert ch2.closed
            assert ch2._pending == {}
            assert addr not in worker._peer_channels
            assert addr not in worker._mux_peers
            worker.shutdown()
    finally:
        router.close(linger=0)
        ctx.term()


@pytest.mark.asyncio
async def test_peer_channel_cancel_waiting_send_lock_cleans_pending():
    """Cancelling while waiting on _send_lock drops _pending and keeps channel."""
    ctx = zmq.asyncio.Context()
    router = ctx.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    addr = f"tcp://127.0.0.1:{port}"
    encoder = msgspec.msgpack.Encoder()
    meta_dec = msgspec.msgpack.Decoder(MooncakeXferMetadata)

    async def router_server():
        while True:
            try:
                ident, payload = await router.recv_multipart()
            except (asyncio.CancelledError, zmq.ContextTerminated):
                return
            meta = meta_dec.decode(payload)
            resp = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                ok_reqs=list(meta.req_blocks),
                layout_id=meta.layout_id,
                pull_id=meta.pull_id,
            )
            await router.send_multipart((ident, encoder.encode(resp)))

    srv_task = asyncio.create_task(router_server())
    vllm_config = _make_worker_vllm_config("kv_consumer")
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
            worker._mux_peers.add(addr)
            ch = worker._get_or_create_peer_channel(addr)

            # Hold _send_lock so start_pull blocks before sending.
            await ch._send_lock.acquire()
            try:
                task = asyncio.create_task(ch.start_pull(99, b"never-sent"))
                # Let the task register _pending[99] and wait on _send_lock.
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert 99 in ch._pending
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert ch._pending == {}
                assert not ch.closed
                assert worker._peer_channels.get(addr) is ch
            finally:
                ch._send_lock.release()

            # Channel remains healthy and serves subsequent pulls.
            pull = {
                "r-after-cancel": PullReqMeta(
                    d_req_id="r-after-cancel",
                    transfer_id="tx-after",
                    local_block_ids=[[7]],
                    remote_engine_id="p0",
                    remote_bootstrap_addr="http://bootstrap:1",
                    pull_tasks_count=1,
                )
            }
            await asyncio.wait_for(
                worker.receive_kv_from_single_worker(addr, pull), timeout=5
            )
            assert "r-after-cancel" in worker.finished_recving_reqs
            assert worker._peer_channels.get(addr) is ch
            assert ch._pending == {}
            worker.shutdown()
    finally:
        srv_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await srv_task
        router.close(linger=0)
        ctx.term()
