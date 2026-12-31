# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Mooncake pull connector.

The transfer engine is the only thing simulated: `FakeCopyEngine` copies bytes
between the very descriptor arrays the connector hands it and keeps one memory
registration table per engine, so a descriptor that points at memory the reader
or its peer never registered fails the test instead of moving wrong bytes.
"""

import asyncio
import contextlib
import ctypes
import inspect
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, cast
from unittest.mock import patch

import msgspec
import numpy as np
import pytest
import torch

from vllm import envs
from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnectorMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullReqMeta,
    SendBlockMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_pull_connector import (  # noqa: E501
    MooncakePullConnector,
    MooncakePullConnectorWorker,
    MooncakePullRequest,
    ReadLeases,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    MooncakeBootstrapServer,
)
from vllm.utils.network_utils import get_open_port, make_zmq_path
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheViews

from .utils import allocate_kv_caches, create_vllm_config, make_kv_cache_group

BASE_WORKER = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.base_worker"
CONTROL_MOD = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.control"
KV_LAYOUT_MOD = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.kv_layout"
LAYER = "model.layers.0.self_attn"
MAMBA_LAYER = "model.layers.1.linear_attn"
BLOCK_SIZE = 16
HEAD_SIZE = 64
KV_HEADS = 4


class FakeCopyEngine:
    """Mooncake TransferEngine stand-in that copies between registered buffers.

    Every instance owns the memory it registered, and instances find each other
    by the session string a read targets, so a reader can only touch memory its
    peer really registered.
    """

    _engines: dict[str, "FakeCopyEngine"] = {}
    _next_port = 20000

    def __init__(self, *args, **kwargs):
        self.registered: list[tuple[int, int]] = []
        self.reads: list[tuple[str, list[int], list[int], list[int]]] = []
        self.fail_reads = 0
        # A gate blocks one read until the test releases it, and `read_started`
        # says when the engine is inside that read.
        self.read_gates: list[threading.Event | None] = []
        self.read_started: list[threading.Event] = []
        self.port = 0

    @classmethod
    def reset(cls) -> None:
        cls._engines.clear()
        cls._next_port = 20000

    def initialize(self, local_hostname, metadata_server, protocol, device_name) -> int:
        self.port = FakeCopyEngine._next_port
        FakeCopyEngine._next_port += 1
        FakeCopyEngine._engines[f"{local_hostname}:{self.port}"] = self
        return 0

    def get_rpc_port(self) -> int:
        return self.port

    def batch_register_memory(self, buffer_addresses, capacities) -> int:
        self.registered.extend(
            (base, base + capacity)
            for base, capacity in zip(buffer_addresses, capacities, strict=True)
        )
        return 0

    def batch_unregister_memory(self, buffer_addresses) -> int:
        removed = set(buffer_addresses)
        self.registered = [
            (base, limit) for base, limit in self.registered if base not in removed
        ]
        return 0

    @staticmethod
    def _check_registered(
        table: list[tuple[int, int]], addr: int, length: int, owner: str
    ) -> None:
        end = addr + length
        assert any(base <= addr and end <= limit for base, limit in table), (
            f"descriptor [{addr}, {end}) is not inside {owner} registered "
            f"memory {table}"
        )

    def batch_transfer_sync_read(
        self, target_hostname, buffers, peer_buffer_addresses, lengths
    ) -> int:
        index = len(self.reads)
        self.reads.append(
            (target_hostname, list(buffers), list(peer_buffer_addresses), list(lengths))
        )
        peer = FakeCopyEngine._engines.get(target_hostname)
        assert peer is not None, f"no fake engine is listening at {target_hostname}"
        started = threading.Event()
        started.set()
        self.read_started.append(started)
        if index < len(self.read_gates):
            gate = self.read_gates[index]
            if gate is not None:
                gate.wait()
        if self.fail_reads:
            self.fail_reads -= 1
            return -1
        for local, remote, length in zip(
            buffers, peer_buffer_addresses, lengths, strict=True
        ):
            self._check_registered(peer.registered, remote, length, "the peer's")
            self._check_registered(self.registered, local, length, "the reader's")
            ctypes.memmove(local, remote, length)
        return 0


@pytest.fixture(autouse=True)
def _reset_fake_engines():
    FakeCopyEngine.reset()
    yield
    FakeCopyEngine.reset()


@pytest.fixture(autouse=True)
def _cpu_device():
    """Keep device selection valid for worker threads on CPU-only hosts."""
    with (
        patch("torch.accelerator.current_device_index", return_value=0),
        patch(f"{BASE_WORKER}.current_platform.set_device"),
    ):
        yield


@contextlib.contextmanager
def patch_pull_worker_dependencies(
    tp_size: int = 1, tp_ranks: list[int] | None = None
) -> Generator[None, None, None]:
    """Patch everything a pull worker needs from the distributed runtime."""
    rank_patch = (
        patch(f"{BASE_WORKER}.get_tensor_model_parallel_rank", side_effect=tp_ranks)
        if tp_ranks is not None
        else patch(f"{BASE_WORKER}.get_tensor_model_parallel_rank", return_value=0)
    )
    with (
        pytest.MonkeyPatch.context() as env,
        patch(f"{BASE_WORKER}._load_transfer_engine", return_value=FakeCopyEngine),
        patch(f"{BASE_WORKER}.get_ip", return_value="127.0.0.1"),
        patch(f"{BASE_WORKER}.get_current_attn_backends", return_value=[]),
        patch(
            "vllm.v1.hisparse.runtime.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        rank_patch,
        patch(
            f"{BASE_WORKER}.get_tensor_model_parallel_world_size",
            return_value=tp_size,
        ),
        patch(f"{BASE_WORKER}.get_pp_group") as mock_pp,
        patch(f"{CONTROL_MOD}.should_launch_bootstrap_server", return_value=False),
    ):
        env.delenv("MC_USE_TENT", raising=False)
        env.delenv("MC_USE_TEV1", raising=False)
        mock_pp.return_value.rank_in_group = 0
        yield


@pytest.fixture
def bootstrap_server():
    """Bootstrap server the prefiller registers with and the decoder queries."""
    port = get_open_port()
    server = MooncakeBootstrapServer("127.0.0.1", port)
    server.start()
    yield server
    server.shutdown()


def make_kv_cache_config(
    block_size: int = BLOCK_SIZE,
    num_kv_heads: int = KV_HEADS,
    page_size_padded: int | None = None,
    host_resident: bool = False,
) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                [LAYER],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=num_kv_heads,
                    head_size=HEAD_SIZE,
                    dtype=torch.float16,
                    page_size_padded=page_size_padded,
                ),
                host_resident=host_resident,
            )
        ],
    )


def page_bytes(num_kv_heads: int = KV_HEADS, block_size: int = BLOCK_SIZE) -> int:
    """Bytes of one KV page: K and V for every KV head this rank holds."""
    return block_size * num_kv_heads * HEAD_SIZE * torch.float16.itemsize * 2


def make_worker(
    vllm_config,
    kv_cache_config: KVCacheConfig,
) -> MooncakePullConnectorWorker:
    with set_current_vllm_config(vllm_config):
        connector = MooncakePullConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )
    worker = connector.connector_worker
    assert isinstance(worker, MooncakePullConnectorWorker)
    return worker


def transfer_engine(worker: MooncakePullConnectorWorker) -> FakeCopyEngine:
    """The FakeCopyEngine standing in for the worker's transfer engine."""
    return cast(Any, worker.transfer_backend).engine


def allocate_layer(
    vllm_config, kv_cache_config: KVCacheConfig, num_blocks: int
) -> tuple[KVCacheConfig, KVCacheViews]:
    """`kv_cache_config`'s groups placed as the engine core does and allocated
    on the CPU, each page one block apart."""
    vllm_config.cache_config.kv_cache_layout = "LBHNC"
    return allocate_kv_caches(
        vllm_config, list(kv_cache_config.kv_cache_groups), num_blocks, device="cpu"
    )


def layer_pages(kv_caches: KVCacheViews, num_blocks: int) -> torch.Tensor:
    """`LAYER`'s pages as `[num_blocks, page bytes]`."""
    (span,) = kv_caches.memory.layer_spans[LAYER]
    return kv_caches.memory.span_view(span, num_blocks)


def run_on(loop: asyncio.AbstractEventLoop, coro) -> asyncio.Future:
    return asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))


async def wait_for(predicate, timeout: float = 10.0):
    """Poll a sync or async predicate until it returns a truthy result."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if inspect.isawaitable(result):
            result = await result
        if result:
            return result
        await asyncio.sleep(0.02)
    raise AssertionError("timed out waiting for the transfer to finish")


def finished_recved(worker: MooncakePullConnectorWorker) -> set[str]:
    return worker.get_finished()[1] or set()


def finished_sent(worker: MooncakePullConnectorWorker) -> set[str]:
    return worker.get_finished()[0] or set()


async def wait_read_start(engine: FakeCopyEngine, index: int) -> None:
    await wait_for(lambda: len(engine.read_started) > index)


def register_ready_transfer(
    worker: MooncakePullConnectorWorker,
    transfer_id: str,
    p_req_id: str,
    block_ids: list[list[int]],
    ready: bool = True,
    kv_checksums: bytes | None = None,
) -> SendBlockMeta:
    """Stand in for the prefiller's scheduler having finished a request."""
    send_meta = SendBlockMeta(
        p_req_id=p_req_id,
        transfer_id=transfer_id,
        local_block_ids=block_ids,
        ready=asyncio.Event(),
        kv_checksums=kv_checksums,
    )
    if ready:
        send_meta.ready.set()
    worker.reqs_need_send[transfer_id] = send_meta
    return send_meta


def send_metadata(
    p_req_id: str,
    transfer_id: str,
    block_ids: list[list[int]] | None = None,
    *,
    kv_checksums: bytes | None = None,
) -> MooncakeConnectorMetadata:
    """Scheduler metadata for a prefiller request that just finished."""
    metadata = MooncakeConnectorMetadata()
    metadata.reqs_to_send[p_req_id] = (transfer_id, block_ids or [])
    if kv_checksums is not None:
        metadata.kv_checksums[p_req_id] = kv_checksums
    return metadata


async def mark_producer_ready(
    send_meta: SendBlockMeta, timeout: float | None = None
) -> None:
    """Let the prefiller's request finish, from the loop that owns the event."""
    send_meta.expire_time = time.perf_counter() + (
        envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT if timeout is None else timeout
    )
    send_meta.ready.set()


def pull_meta(
    d_req_id: str,
    transfer_id: str,
    block_ids: list[list[int]],
    remote_engine_id: str,
    port: int,
) -> PullReqMeta:
    return PullReqMeta(
        d_req_id=d_req_id,
        transfer_id=transfer_id,
        local_block_ids=block_ids,
        remote_engine_id=remote_engine_id,
        remote_bootstrap_addr=f"http://127.0.0.1:{port}",
    )


@contextlib.contextmanager
def decoder_worker() -> Generator[MooncakePullConnectorWorker, None, None]:
    vllm_config = create_vllm_config(
        kv_connector="MooncakePullConnector", kv_role="kv_consumer"
    )
    with patch_pull_worker_dependencies():
        config, caches = allocate_layer(
            vllm_config, make_kv_cache_config(num_kv_heads=1), 12
        )
        worker = make_worker(vllm_config, config)
        worker.register_kv_caches(caches)
        try:
            yield worker
        finally:
            worker.shutdown()


@dataclass
class Pair:
    """A producer and a decoder over fake engines, caches registered."""

    producer: MooncakePullConnectorWorker
    decoder: MooncakePullConnectorWorker
    producer_kv: torch.Tensor
    decoder_kv: torch.Tensor
    producer_block_bytes: int
    decoder_block_bytes: int
    port: int

    @property
    def engine(self) -> FakeCopyEngine:
        return transfer_engine(self.decoder)

    def fill(self, start: int = 0, stop: int = 8) -> None:
        for block_id in range(start, stop):
            self.producer_kv[block_id].fill_(block_id + 1)

    def ready(
        self,
        transfer_id: str,
        p_req_id: str,
        block_ids: list[list[int]],
        *,
        ready: bool = True,
        kv_checksums: bytes | None = None,
    ) -> SendBlockMeta:
        return register_ready_transfer(
            self.producer,
            transfer_id,
            p_req_id,
            block_ids,
            ready=ready,
            kv_checksums=kv_checksums,
        )

    def read(self, requests: dict[str, tuple[str, list[list[int]]]]) -> None:
        """Start a read of the given local block ids per request."""
        metas = {
            d_req_id: pull_meta(
                d_req_id,
                transfer_id,
                block_ids,
                self.producer.engine_id,
                self.port,
            )
            for d_req_id, (transfer_id, block_ids) in requests.items()
        }
        asyncio.run_coroutine_threadsafe(
            self.decoder._start_load_kv({self.producer.engine_id: metas}),
            self.decoder.receiver_loop,
        )


@contextlib.contextmanager
def pair_factory(
    *,
    bootstrap_port: int,
    producer_lease: float | None = None,
    producer_block_size: int = BLOCK_SIZE,
    decoder_block_size: int = BLOCK_SIZE,
    producer_kv_heads: int = KV_HEADS,
    decoder_kv_heads: int = KV_HEADS,
    producer_page_size_padded: int | None = None,
    producer_tp_size: int = 1,
    producer_tp_ranks: list[int] | None = None,
    num_producer_blocks: int = 8,
    num_decoder_blocks: int = 32,
) -> Generator[Pair, None, None]:
    """Build a registered producer/decoder pair and tear every worker down."""
    producer_page = page_bytes(producer_kv_heads, producer_block_size)
    decoder_page = page_bytes(decoder_kv_heads, decoder_block_size)

    producer_config = create_vllm_config(
        kv_connector="MooncakePullConnector",
        kv_role="kv_producer",
        block_size=producer_block_size,
        kv_connector_extra_config=(
            {"kv_lease_duration": producer_lease}
            if producer_lease is not None
            else None
        ),
    )
    decoder_config = create_vllm_config(
        kv_connector="MooncakePullConnector",
        kv_role="kv_consumer",
        block_size=decoder_block_size,
    )

    producer_cache_config, producer_caches = allocate_layer(
        producer_config,
        make_kv_cache_config(
            block_size=producer_block_size,
            num_kv_heads=producer_kv_heads,
            page_size_padded=producer_page_size_padded,
        ),
        num_producer_blocks,
    )
    decoder_cache_config, decoder_caches = allocate_layer(
        decoder_config,
        make_kv_cache_config(
            block_size=decoder_block_size, num_kv_heads=decoder_kv_heads
        ),
        num_decoder_blocks,
    )

    with patch_pull_worker_dependencies(producer_tp_size, producer_tp_ranks):
        producer = make_worker(producer_config, producer_cache_config)
        producer.register_kv_caches(producer_caches)
        producer_kv = layer_pages(producer_caches, num_producer_blocks)

    with patch_pull_worker_dependencies():
        decoder = make_worker(decoder_config, decoder_cache_config)
        decoder.register_kv_caches(decoder_caches)
        decoder_kv = layer_pages(decoder_caches, num_decoder_blocks)

    try:
        yield Pair(
            producer,
            decoder,
            producer_kv,
            decoder_kv,
            producer_page,
            decoder_page,
            bootstrap_port,
        )
    finally:
        # A failing test may leave a read parked on its gate; release it so the
        # reader thread can exit instead of keeping the process alive.
        for gate in transfer_engine(decoder).read_gates:
            if gate is not None:
                gate.set()
        with patch_pull_worker_dependencies():
            decoder.shutdown()
        with patch_pull_worker_dependencies(producer_tp_size, producer_tp_ranks):
            producer.shutdown()


@pytest.fixture
def producer_lease(request):
    return getattr(request, "param", None)


@pytest.fixture
def pair(monkeypatch, bootstrap_server, request, producer_lease):
    """A registered producer/decoder pair, torn down with the test."""
    monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", str(bootstrap_server.port))
    monkeypatch.setenv(
        "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", str(getattr(request, "param", 5))
    )
    with pair_factory(
        bootstrap_port=bootstrap_server.port, producer_lease=producer_lease
    ) as workers:
        yield workers


@pytest.mark.parametrize(
    "resolved_ids, expected_remote, expected_lengths",
    [
        ([[2, 3]], [0x1000 + 2 * 4096], [2 * 4096]),
        ([[1, 2, 3, 4]], [0x1000 + 3 * 4096], [2 * 4096]),
    ],
    ids=["coalesced", "trimmed-tail"],
)
def test_plan_reads_addresses_producer_and_local_blocks(
    resolved_ids, expected_remote, expected_lengths
):
    block_len = 4096
    pull_metas = {"d-req": pull_meta("d-req", "xfer", [[10, 11]], "p-engine", 1)}
    with decoder_worker() as worker:
        meta = worker._build_xfer_metadata({}, include_regions=True)
        (region,) = meta.regions
        meta.regions = [msgspec.structs.replace(region, base_addr=0x1000)]
        layout, error = worker._resolve_peer_layout("producer", meta, None)
        assert error is None and layout is not None
        local_ptrs, remote_ptrs, lengths, err_reqs, err_msg = worker._plan_reads(
            pull_metas,
            {"d-req": ("xfer", resolved_ids)},
            layout.plan,
        )

    assert (err_reqs, err_msg) == ([], None)
    np.testing.assert_array_equal(remote_ptrs, expected_remote)
    np.testing.assert_array_equal(local_ptrs, [region.base_addr + 10 * block_len])
    np.testing.assert_array_equal(lengths, expected_lengths)


def test_hisparse_pull_reads_only_the_host_groups_this_rank_owns():
    """A non-leader rank never hands the shared host group to a read."""
    host_group = make_kv_cache_group(
        [LAYER],
        AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=torch.float16,
        ),
    )
    device_group = make_kv_cache_group(
        [MAMBA_LAYER],
        AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=torch.float16,
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[host_group, device_group],
    )
    vllm_config = create_vllm_config(
        kv_connector="MooncakePullConnector", kv_role="kv_consumer"
    )
    with (
        patch_pull_worker_dependencies(tp_size=2, tp_ranks=[1]),
        patch(f"{KV_LAYOUT_MOD}.get_hisparse_host_leader_rank", return_value=0),
        set_current_vllm_config(vllm_config),
    ):
        config, caches = allocate_layer(vllm_config, kv_cache_config, 8)
        config.kv_cache_groups[0].host_resident = True
        config.hisparse_shared_host_pool = True
        worker = make_worker(vllm_config, config)
        worker.register_kv_caches(caches)
        try:
            block_ids = [[1, 2], [3, 4]]
            assert worker._filter_host_block_ids(block_ids) == [[], [3, 4]]

            meta = worker._build_xfer_metadata({}, include_regions=True)
            host_region, device_region = meta.regions
            meta.regions = [
                msgspec.structs.replace(host_region, base_addr=0x1000),
                msgspec.structs.replace(device_region, base_addr=0x200000),
            ]
            layout, error = worker._resolve_peer_layout("producer", meta, None)
            assert error is None and layout is not None

            req_meta = {"d-req": pull_meta("d-req", "xfer", block_ids, "p-engine", 1)}
            local_ptrs, remote_ptrs, lengths, err_reqs, err_msg = worker._plan_reads(
                req_meta,
                {"d-req": ("xfer", [[5, 6], [1, 2]])},
                layout.plan,
            )
            block_len = page_bytes()
            assert (err_reqs, err_msg) == ([], None)
            np.testing.assert_array_equal(remote_ptrs, [0x200000 + block_len])
            np.testing.assert_array_equal(
                local_ptrs, [device_region.base_addr + 3 * block_len]
            )
            np.testing.assert_array_equal(lengths, [2 * block_len])
        finally:
            worker.shutdown()


@pytest.mark.asyncio
async def test_pull_reads_and_reuses_a_validated_layout(pair):
    """The decoder reads bytes, caches the layout, and drops it on a restart."""
    producer = pair.producer
    decoder = pair.decoder
    seen: list[MooncakePullRequest] = []
    original = producer._handle_pull_request

    async def spy(identity, sock, request):
        seen.append(request)
        await original(identity, sock, request)

    producer._handle_pull_request = spy  # type: ignore[method-assign]

    pair.fill()
    pair.ready("xfer-1", "p-req-1", [[2, 3]])
    pair.read({"d-req-1": ("xfer-1", [[10, 11]])})
    assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-1"}
    assert pair.decoder_kv[10].tolist() == [3] * pair.decoder_block_bytes
    assert pair.decoder_kv[11].tolist() == [4] * pair.decoder_block_bytes

    worker_addr = make_zmq_path("tcp", producer.hostname, producer.side_channel_port)
    layout = decoder._peer_layouts[worker_addr]
    assert layout.layout_id

    pair.ready("xfer-2", "p-req-2", [[4]])
    pair.read({"d-req-2": ("xfer-2", [[12]])})
    assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-2"}
    assert pair.decoder_kv[12].tolist() == [5] * pair.decoder_block_bytes

    # The prefiller comes back with another layout, so the cached one is stale.
    producer._kv_layout_id += 1
    pair.ready("xfer-3", "p-req-3", [[5]])
    pair.read({"d-req-3": ("xfer-3", [[13]])})
    assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-3"}
    assert decoder.get_block_ids_with_load_errors() == {13}
    assert worker_addr not in decoder._peer_layouts

    pair.ready("xfer-4", "p-req-4", [[6]])
    pair.read({"d-req-4": ("xfer-4", [[14]])})
    assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-4"}
    assert pair.decoder_kv[14].tolist() == [7] * pair.decoder_block_bytes
    assert [request.want_regions for request in seen] == [True, False, False, True]


@pytest.mark.asyncio
async def test_pull_releases_the_producer_on_a_local_prefix_hit(pair):
    """A full local hit releases the producer without a duplicate done."""
    producer = pair.producer
    decoder = pair.decoder

    # The producer's scheduler has not registered the transfer yet, so the
    # reader's completion has to be accounted for once it does.
    pair.read({"d-req-hit": ("xfer-hit", [])})
    assert await wait_for(
        lambda: run_on(producer.sender_loop, has_read_done(producer, "xfer-hit"))
    )
    assert finished_recved(decoder) == set()
    assert pair.engine.reads == []

    await run_on(
        producer.sender_loop,
        producer.record_send_reqs(send_metadata("p-req-hit", "xfer-hit", [[2]])),
    )
    assert await wait_for(lambda: finished_sent(producer)) == {"p-req-hit"}
    assert "xfer-hit" not in producer.reqs_need_send
    assert pair.decoder_kv[2].sum().item() == 0

    # A prefill still in progress must not be released by an early full hit.
    in_flight = pair.ready("xfer-hit-2", "p-req-hit-2", [[3]], ready=False)
    pair.read({"d-req-hit-2": ("xfer-hit-2", [])})
    assert await wait_for(
        lambda: run_on(producer.sender_loop, has_read_done(producer, "xfer-hit-2"))
    )
    assert "p-req-hit-2" not in finished_sent(producer)
    assert "xfer-hit-2" in producer.reqs_need_send
    assert not in_flight.ready.is_set()

    await run_on(
        producer.sender_loop,
        producer.record_send_reqs(send_metadata("p-req-hit-2", "xfer-hit-2", [[3]])),
    )
    assert await wait_for(lambda: finished_sent(producer)) == {"p-req-hit-2"}
    assert "xfer-hit-2" not in producer.reqs_need_send
    assert pair.engine.reads == []


@pytest.mark.asyncio
async def test_expired_aborted_and_orphan_transfers_forget_leases(pair):
    """Every way a transfer leaves the producer also drops its leases."""
    producer = pair.producer
    reader = ("d-engine", 0, 0)
    timeout = producer._read_lease_timeout()

    expired = pair.ready("xfer-expired", "p-req-expired", [[2]])
    expired.expire_time = time.perf_counter() - 1
    producer._leases.hand_out(
        "xfer-expired", reader, now=time.perf_counter() - timeout - 1
    )

    aborted = pair.ready("xfer-aborted", "p-req-aborted", [], ready=False)
    producer._leases.hand_out("xfer-aborted", reader)

    orphan = SendBlockMeta(
        p_req_id="",
        transfer_id="xfer-orphan",
        local_block_ids=[],
        ready=asyncio.Event(),
        expire_time=time.perf_counter() - 1,
    )
    producer.reqs_need_send["xfer-orphan"] = orphan
    producer._leases.hand_out(
        "xfer-orphan", reader, now=time.perf_counter() - timeout - 1
    )

    metadata = MooncakeConnectorMetadata()
    metadata.reqs_not_processed = {"xfer-aborted"}
    await run_on(producer.sender_loop, producer.record_send_reqs(metadata))

    async def expire_sends() -> None:
        producer._expire_sends()

    await run_on(producer.sender_loop, expire_sends())

    assert aborted.aborted.is_set()
    assert not producer.reqs_need_send
    assert finished_sent(producer) == {"p-req-expired"}
    assert not producer._leases


@pytest.mark.parametrize("pair", [10], indirect=True)
@pytest.mark.parametrize("producer_lease", [1.0], indirect=True)
@pytest.mark.asyncio
async def test_a_slow_second_wave_is_kept_alive_by_lease_renewal(pair):
    """A later wave stays alive even when the producer lease is shorter than D's."""
    producer = pair.producer
    pair.producer_kv[2].fill_(7)
    pair.producer_kv[3].fill_(9)
    gates = [threading.Event(), threading.Event()]
    pair.engine.read_gates = gates
    send_metas = [
        pair.ready("xfer-1", "p-req-1", [[2]], ready=False),
        pair.ready("xfer-2", "p-req-2", [[3]], ready=False),
    ]
    pair.read({"d-req-1": ("xfer-1", [[10]]), "d-req-2": ("xfer-2", [[11]])})
    await run_on(producer.sender_loop, mark_producer_ready(send_metas[0], timeout=1.0))
    await wait_read_start(pair.engine, 0)
    # The second response is handed out while wave 1 is still blocked on gate 0;
    # renewals must keep both wave 1 and the queued wave 2 alive past timeout.
    await run_on(producer.sender_loop, mark_producer_ready(send_metas[1], timeout=1.0))
    await wait_for(lambda: bool(producer._leases.holders("xfer-2")))
    await asyncio.sleep(1.2)

    async def expire_sends() -> None:
        producer._expire_sends()

    await run_on(producer.sender_loop, expire_sends())
    assert "p-req-1" not in finished_sent(producer)
    assert "p-req-2" not in finished_sent(producer)
    assert "xfer-2" in producer.reqs_need_send

    gates[0].set()
    await wait_read_start(pair.engine, 1)
    gates[1].set()
    await wait_for(lambda: pair.decoder.finished_recving_reqs == {"d-req-1", "d-req-2"})
    assert finished_recved(pair.decoder) == {"d-req-1", "d-req-2"}
    assert pair.decoder_kv[10].tolist() == [7] * pair.decoder_block_bytes
    assert pair.decoder_kv[11].tolist() == [9] * pair.decoder_block_bytes
    await wait_for(lambda: producer.finished_sending_reqs >= {"p-req-1", "p-req-2"})
    assert finished_sent(producer) == {"p-req-1", "p-req-2"}


@pytest.mark.asyncio
async def test_cancelled_read_reports_only_after_the_engine_returns(
    monkeypatch, bootstrap_server
):
    """A cancelled receiver cannot free the blocks the engine is still writing."""
    monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", str(bootstrap_server.port))
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "10")
    with pair_factory(bootstrap_port=bootstrap_server.port) as pair:
        producer = pair.producer
        decoder = pair.decoder
        gate = threading.Event()
        transfer_engine(decoder).read_gates = [gate]
        producer_kv = pair.producer_kv
        producer_kv[4].fill_(5)
        register_ready_transfer(producer, "xfer-cancel", "p-req-cancel", [[4]])
        metas = {
            "d-req-cancel": pull_meta(
                "d-req-cancel",
                "xfer-cancel",
                [[10]],
                producer.engine_id,
                bootstrap_server.port,
            )
        }
        metas["d-req-cancel"].pull_tasks_count = 1
        worker_addr = make_zmq_path(
            "tcp", producer.hostname, producer.side_channel_port
        )

        async def read_then_cancel():
            task = asyncio.create_task(
                decoder.receive_kv_from_single_worker(worker_addr, metas)
            )
            await wait_read_start(transfer_engine(decoder), 0)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        await run_on(decoder.receiver_loop, read_then_cancel())

        # The engine thread runs on after the cancellation, so reporting the
        # request now would let the scheduler hand block 10 to another request.
        assert finished_recved(decoder) == set()
        assert producer._leases.holders("xfer-cancel")
        gate.set()

        assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-cancel"}
        assert decoder.get_block_ids_with_load_errors() == {10}
        assert await wait_for(lambda: finished_sent(producer)) == {"p-req-cancel"}


@pytest.mark.asyncio
async def test_shutdown_waits_for_inflight_read_before_backend_teardown(pair):
    """The transfer backend outlives the reader executor's last read."""
    decoder = pair.decoder
    gate = threading.Event()
    transfer_engine(decoder).read_gates = [gate]
    pair.fill()
    pair.ready("xfer-stop", "p-req-stop", [[2]])
    pair.read({"d-req-stop": ("xfer-stop", [[10]])})
    await wait_read_start(transfer_engine(decoder), 0)

    teardown_saw_read: list[bool] = []
    original_shutdown = decoder.transfer_backend.shutdown

    def shutdown_backend() -> None:
        teardown_saw_read.append(gate.is_set())
        original_shutdown()

    decoder.transfer_backend.shutdown = shutdown_backend  # type: ignore[method-assign]
    shutdown_thread = threading.Thread(target=decoder.shutdown)
    shutdown_thread.start()
    try:
        await wait_for(lambda: decoder.receiver_loop.is_closed())
        assert shutdown_thread.is_alive()
        assert teardown_saw_read == []
    finally:
        gate.set()
    await asyncio.to_thread(shutdown_thread.join, 10)
    decoder.transfer_backend.shutdown = original_shutdown  # type: ignore[method-assign]

    assert not shutdown_thread.is_alive()
    assert teardown_saw_read == [True]


@pytest.mark.parametrize("pair", [30], indirect=True)
@pytest.mark.asyncio
async def test_abort_before_pull_fails_at_once_without_a_placeholder(pair):
    """An aborted transfer has a tombstone, so a later pull does not wait."""
    producer = pair.producer
    metadata = MooncakeConnectorMetadata()
    metadata.reqs_not_processed = {"xfer-gone"}
    await run_on(producer.sender_loop, producer.record_send_reqs(metadata))
    assert "xfer-gone" in producer._expired_transfer_ids

    pair.read({"d-req-gone": ("xfer-gone", [[10]])})
    # The abort timeout is 30 s, so only the tombstone can answer this fast.
    assert await wait_for(lambda: finished_recved(pair.decoder), timeout=3.0) == {
        "d-req-gone"
    }
    assert pair.decoder.get_block_ids_with_load_errors() == {10}
    assert "xfer-gone" not in producer.reqs_need_send


async def has_read_done(producer: MooncakePullConnectorWorker, transfer_id: str):
    return producer._leases.reported(transfer_id) > 0


@pytest.mark.parametrize(
    "factory_kwargs,hands_out_blocks",
    [
        pytest.param(
            {"producer_block_size": BLOCK_SIZE, "decoder_block_size": BLOCK_SIZE * 2},
            True,
            id="block-size",
        ),
        pytest.param(
            {
                "producer_kv_heads": 2,
                "decoder_kv_heads": 2,
                "producer_page_size_padded": 2 * 16 * 64 * 2 * 2 + 64,
                "producer_tp_size": 2,
                "producer_tp_ranks": [0],
            },
            False,
            id="padded-heads",
        ),
    ],
)
@pytest.mark.asyncio
async def test_decoder_rejects_an_unaddressable_layout(
    monkeypatch, bootstrap_server, factory_kwargs, hands_out_blocks
):
    """A layout whose regions cannot describe this cache fails the request."""
    monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", str(bootstrap_server.port))
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    with pair_factory(bootstrap_port=bootstrap_server.port, **factory_kwargs) as pair:
        producer = pair.producer
        decoder = pair.decoder
        register_ready_transfer(producer, "xfer-size", "p-req-size", [[2]])
        pair.read({"d-req-size": ("xfer-size", [[10]])})

        assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-size"}
        assert decoder.get_block_ids_with_load_errors() == {10}
        assert pair.engine.reads == []
        assert not decoder._peer_layouts
        if hands_out_blocks:
            # Rejecting the layout has to release the blocks it handed out.
            assert await wait_for(lambda: finished_sent(producer)) == {"p-req-size"}
            assert "xfer-size" not in producer.reqs_need_send
            assert not producer._leases.holders("xfer-size")


def test_read_leases_do_not_reopen_reported_readers():
    leases = ReadLeases()
    reader = ("d-engine", 0, 0)
    assert leases.hand_out("xfer", reader)
    leases.report("xfer", reader)
    assert not leases.hand_out("xfer", reader)
    # A transfer known only from its report still needs forgetting.
    assert leases
    leases.forget("xfer")
    assert not leases


@pytest.mark.asyncio
async def test_concurrent_layout_eviction_does_not_fail_inflight_waves(pair):
    """A validated batch layout survives eviction, and a stale batch keeps a new one."""
    producer = pair.producer
    decoder = pair.decoder
    engine = pair.engine
    worker_addr = make_zmq_path("tcp", producer.hostname, producer.side_channel_port)
    pair.fill()
    gate = threading.Event()
    engine.read_gates = [gate]

    send_metas = {
        suffix: pair.ready(
            f"xfer-{suffix}", f"p-req-{suffix}", [[2 + index]], ready=False
        )
        for index, suffix in enumerate(("a", "b", "c"))
    }
    pair.read(
        {
            f"d-req-{suffix}": (f"xfer-{suffix}", [[10 + index]])
            for index, suffix in enumerate(("a", "b", "c"))
        }
    )

    await run_on(producer.sender_loop, mark_producer_ready(send_metas["a"]))
    await wait_read_start(engine, 0)
    decoder._peer_layouts.pop(worker_addr)

    # Wave B must reuse the layout wave A validated even without the dict entry.
    await run_on(producer.sender_loop, mark_producer_ready(send_metas["b"]))
    gate.set()
    await wait_for(
        lambda: pair.decoder_kv[11].tolist() == [4] * pair.decoder_block_bytes
    )
    assert worker_addr not in decoder._peer_layouts

    # A concurrent pull stores the restarted producer's new layout.
    producer._kv_layout_id += 1
    pair.ready("xfer-new", "p-req-new", [[5]])
    pair.read({"d-req-new": ("xfer-new", [[13]])})
    await wait_for(
        lambda: pair.decoder_kv[13].tolist() == [6] * pair.decoder_block_bytes
    )
    assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-new"}
    new_layout = decoder._peer_layouts[worker_addr]
    assert new_layout.layout_id == producer._kv_layout_id

    # Wave C's old batch must report the mismatch without evicting new_layout.
    await run_on(producer.sender_loop, mark_producer_ready(send_metas["c"]))
    assert await wait_for(lambda: finished_recved(decoder)) == {
        "d-req-a",
        "d-req-b",
        "d-req-c",
    }
    assert decoder.get_block_ids_with_load_errors() == {12}
    assert decoder._peer_layouts[worker_addr] is new_layout
    assert pair.decoder_kv[10].tolist() == [3] * pair.decoder_block_bytes
    assert pair.decoder_kv[11].tolist() == [4] * pair.decoder_block_bytes
    assert await wait_for(
        lambda: (
            not any(
                producer._leases.holders(transfer_id)
                for transfer_id in ("xfer-a", "xfer-b", "xfer-c")
            )
        )
    )


@pytest.mark.asyncio
async def test_wave_error_drains_remaining_waves_and_preserves_completed_wave(pair):
    """A failed wave fails only itself; the later wave still reads."""
    producer = pair.producer
    decoder = pair.decoder
    engine = pair.engine
    pair.fill()

    send_metas = {
        suffix: pair.ready(
            f"xfer-{suffix}", f"p-req-{suffix}", [[2 + index]], ready=False
        )
        for index, suffix in enumerate(("a", "b", "c"))
    }
    pair.read(
        {
            f"d-req-{suffix}": (f"xfer-{suffix}", [[10 + index]])
            for index, suffix in enumerate(("a", "b", "c"))
        }
    )

    real_read = decoder._transfer_blocks
    calls = 0

    def fail_second_wave(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("wave 2 failed")
        return real_read(*args)

    decoder._transfer_blocks = fail_second_wave  # type: ignore[method-assign]

    await run_on(producer.sender_loop, mark_producer_ready(send_metas["a"]))
    await wait_read_start(engine, 0)
    await run_on(producer.sender_loop, mark_producer_ready(send_metas["b"]))
    await wait_for(lambda: calls >= 2)
    await run_on(producer.sender_loop, mark_producer_ready(send_metas["c"]))
    await wait_read_start(engine, 1)

    assert await wait_for(lambda: finished_recved(decoder)) == {
        "d-req-a",
        "d-req-b",
        "d-req-c",
    }
    assert decoder.get_block_ids_with_load_errors() == {11}
    assert pair.decoder_kv[10].tolist() == [3] * pair.decoder_block_bytes
    assert pair.decoder_kv[12].tolist() == [5] * pair.decoder_block_bytes
    assert await wait_for(
        lambda: (
            not any(
                producer._leases.holders(transfer_id)
                for transfer_id in ("xfer-a", "xfer-b", "xfer-c")
            )
        )
    )
    assert await wait_for(lambda: finished_sent(producer)) == {
        "p-req-a",
        "p-req-b",
        "p-req-c",
    }


@pytest.mark.asyncio
async def test_finish_without_resolving_a_request_fails_it(pair):
    producer = pair.producer
    decoder = pair.decoder

    async def finish_early(identity, sock, request):
        response = MooncakeXferResponse(
            status=MooncakeXferResponseStatus.FINISH,
            layout_id=producer._kv_layout_id,
            metadata=producer._build_xfer_metadata({}, include_regions=True),
        )
        await sock.send_multipart((identity, producer._encoder.encode(response)))

    producer._handle_pull_request = finish_early  # type: ignore[method-assign]
    pair.ready("xfer-missing", "p-req-missing", [[2]])
    pair.read({"d-req-missing": ("xfer-missing", [[10]])})

    assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-missing"}
    assert decoder.get_block_ids_with_load_errors() == {10}


@pytest.mark.parametrize(
    ("local_block_ids", "expected_failed_recvs"),
    [([], 0), ([[]], 0), ([[10]], 1)],
)
def test_failed_pull_counts_only_transfers_with_blocks(
    caplog, local_block_ids, expected_failed_recvs
):
    """A failed release-only pull must not pollute num_failed_recvs."""
    with decoder_worker() as worker:
        with caplog.at_level("DEBUG", logger=BASE_WORKER):
            meta = pull_meta("d-req-1", "xfer-1", local_block_ids, "p-engine", 1234)
            worker._fail_requests(
                {meta.d_req_id: meta},
                [meta.d_req_id],
                "The prefiller released this request before handing out its blocks.",
            )
        assert meta.failed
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
            assert "Release-only KV pull for" in caplog.text
            assert "d-req-1" in caplog.text
            assert "transfer_id=xfer-1" in caplog.text
            assert not any(
                "pulling kv_caches" in record.getMessage() for record in caplog.records
            )


def test_read_leases_rejects_expired_renew_and_report():
    leases = ReadLeases()
    reader = ("d-engine", 0, 0)

    assert leases.hand_out("xfer-renew", reader, now=10.0)
    assert leases.renew("xfer-renew", reader, timeout=1.0, now=10.5)
    assert not leases.renew("xfer-renew", reader, timeout=1.0, now=12.0)
    assert not leases.holders("xfer-renew")
    assert not leases.report("xfer-renew", reader, timeout=1.0, now=12.1)

    assert leases.hand_out("xfer-late", reader, now=10.0)
    assert not leases.report("xfer-late", reader, timeout=1.0, now=11.5)

    assert leases.hand_out("xfer-live", reader, now=10.0)
    assert leases.report("xfer-live", reader, timeout=1.0, now=10.5)


@pytest.mark.parametrize("producer_lease", [0.2], indirect=True)
@pytest.mark.asyncio
@pytest.mark.parametrize("kv_checksums", [None, b"cs-stale"])
async def test_expired_read_lease_fails_instead_of_accepting_overwritten_kv(
    pair, kv_checksums
):
    """Overwritten KV read after lease expiry is invalidated by DoneAck."""
    producer = pair.producer
    decoder = pair.decoder
    pair.producer_kv[2].fill_(7)

    gate = threading.Event()
    pair.engine.read_gates = [gate]

    async def no_renew(*args, **kwargs) -> None:
        return None

    decoder._hold_read_lease = no_renew  # type: ignore[method-assign]
    send_meta = pair.ready(
        "xfer-stale", "p-req-stale", [[2]], kv_checksums=kv_checksums
    )
    send_meta.expire_time = time.perf_counter() + 0.2
    pair.read({"d-req-stale": ("xfer-stale", [[10]])})
    await wait_read_start(pair.engine, 0)

    early = decoder.get_transfer_results()
    assert not early.finished_recving
    expected = {} if kv_checksums is None else {"d-req-stale": kv_checksums}
    assert early.kv_checksums == expected

    async def expired() -> bool:
        producer._expire_sends()
        return "xfer-stale" not in producer.reqs_need_send

    await wait_for(lambda: run_on(producer.sender_loop, expired()))
    assert finished_sent(producer) == {"p-req-stale"}
    assert "xfer-stale" not in producer.reqs_need_send

    # Simulate the prefiller reusing block 2 before the delayed read copies.
    pair.producer_kv[2].fill_(99)
    gate.set()

    assert await wait_for(lambda: finished_recved(decoder)) == {"d-req-stale"}
    assert decoder.get_block_ids_with_load_errors() == {10}
    assert not decoder.get_transfer_results().kv_checksums


@pytest.mark.parametrize("producer_lease", [0.2], indirect=True)
@pytest.mark.asyncio
async def test_missing_done_ack_fails_unconfirmed_request_within_timeout(pair):
    """Without DoneAck from the prefiller, the decoder fails within the bound."""
    producer = pair.producer
    decoder = pair.decoder
    pair.producer_kv[2].fill_(7)

    async def drop_ack(identity, sock, message) -> None:
        return None

    producer._handle_read_done = drop_ack  # type: ignore[method-assign]
    pair.ready("xfer-no-ack", "p-req-no-ack", [[2]])
    pair.read({"d-req-no-ack": ("xfer-no-ack", [[10]])})

    assert await wait_for(lambda: finished_recved(decoder), timeout=3.0) == {
        "d-req-no-ack"
    }
    assert decoder.get_block_ids_with_load_errors() == {10}


@pytest.mark.asyncio
async def test_pull_delivers_kv_checksums_across_waves(pair):
    """Each wave reports its checksums once, without waiting for DoneAck."""
    producer = pair.producer
    decoder = pair.decoder
    pair.fill()
    gate = threading.Event()
    pair.engine.read_gates = [gate]

    pair.ready("xfer-1", "p-req-1", [[2]], kv_checksums=b"checksum-1")
    pair.read(
        {
            "d-req-1": ("xfer-1", [[10]]),
            "d-req-2": ("xfer-2", [[11]]),
        }
    )
    await wait_read_start(pair.engine, 0)
    early = decoder.get_transfer_results()
    assert not early.finished_recving
    assert early.kv_checksums == {"d-req-1": b"checksum-1"}
    gate.set()

    meta_wave2 = send_metadata("p-req-2", "xfer-2", [[3]], kv_checksums=b"checksum-2")
    await run_on(producer.sender_loop, producer.record_send_reqs(meta_wave2))

    await wait_for(lambda: decoder.finished_recving_reqs == {"d-req-1", "d-req-2"})
    results = decoder.get_transfer_results()
    assert results.finished_recving == {"d-req-1", "d-req-2"}
    assert results.kv_checksums == {"d-req-2": b"checksum-2"}
    assert pair.decoder_kv[10].tolist() == [3] * pair.decoder_block_bytes
    assert pair.decoder_kv[11].tolist() == [4] * pair.decoder_block_bytes
    await wait_for(lambda: producer.finished_sending_reqs >= {"p-req-1", "p-req-2"})
    assert finished_sent(producer) == {"p-req-1", "p-req-2"}


@pytest.mark.asyncio
async def test_pull_reports_kv_checksums_even_if_read_fails(pair):
    """Receiving checksums does not mask a read failure or affect its sibling."""
    producer = pair.producer
    decoder = pair.decoder
    pair.fill()

    # Wave 1 fails while Wave 2 succeeds within the same batch.
    pair.engine.fail_reads = 1
    pair.ready("xfer-fail", "p-req-fail", [[2]], kv_checksums=b"cs-fail")
    ok_meta = pair.ready(
        "xfer-ok", "p-req-ok", [[3]], ready=False, kv_checksums=b"cs-ok"
    )
    pair.read({"d-req-fail": ("xfer-fail", [[10]]), "d-req-ok": ("xfer-ok", [[11]])})
    await wait_read_start(pair.engine, 0)
    await run_on(producer.sender_loop, mark_producer_ready(ok_meta))

    await wait_for(lambda: decoder.finished_recving_reqs == {"d-req-fail", "d-req-ok"})
    results = decoder.get_transfer_results()
    assert results.finished_recving == {"d-req-fail", "d-req-ok"}
    assert decoder.get_block_ids_with_load_errors() == {10}
    assert results.kv_checksums == {"d-req-fail": b"cs-fail", "d-req-ok": b"cs-ok"}
    await wait_for(lambda: producer.finished_sending_reqs >= {"p-req-fail", "p-req-ok"})
    assert finished_sent(producer) == {"p-req-fail", "p-req-ok"}


@pytest.mark.parametrize("role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER])
@pytest.mark.parametrize(
    ("extra_config", "pcp_size", "match"),
    [
        (
            {"transfer_mode": "layerwise"},
            1,
            "does not support transfer_mode='layerwise'",
        ),
        (None, 2, "prefill_context_parallel_size > 1"),
    ],
    ids=["layerwise", "pcp"],
)
def test_pull_connector_rejects_unsupported_modes(role, extra_config, pcp_size, match):
    """MooncakePullConnector must fail closed on unsupported modes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
        resolve_connector_config,
    )

    cfg = create_vllm_config(
        kv_connector="MooncakePullConnector",
        kv_role="kv_producer",
        kv_connector_extra_config=extra_config,
    )
    cfg.parallel_config.prefill_context_parallel_size = pcp_size
    kv_cfg = make_kv_cache_config()
    with pytest.raises(ValueError, match=match):
        MooncakePullConnector(cfg, role, kv_cfg)
    if role == KVConnectorRole.WORKER:
        assert cfg.kv_transfer_config is not None
        conn_cfg = resolve_connector_config(cfg.kv_transfer_config)
        with pytest.raises(ValueError, match=match):
            MooncakePullConnectorWorker(cfg, "eng-0", kv_cfg, connector_config=conn_cfg)


def test_read_leases_rejects_duplicate_grant_and_unsolicited_report():
    """Duplicate hand_out to an active reader is rejected, and an unsolicited
    report from a non-holder cannot advance reported count or evict holders."""
    leases = ReadLeases()
    reader_a = ("d0", 0, 0)
    reader_b = ("d0", 1, 0)

    assert leases.hand_out("xfer-1", reader_a, now=10.0)
    assert not leases.hand_out("xfer-1", reader_a, now=10.1)
    assert not leases.skip("xfer-1", reader_a)
    assert leases.holders("xfer-1") == [reader_a]

    assert not leases.report("xfer-1", reader_b, timeout=5.0, now=10.2)
    assert leases.reported("xfer-1") == 0
    assert leases.holders("xfer-1") == [reader_a]

    assert leases.skip("xfer-1", reader_b)
    assert leases.reported("xfer-1") == 1

    assert leases.report("xfer-1", reader_a, timeout=5.0, now=10.3)
    assert leases.reported("xfer-1") == 2
    assert not leases.holders("xfer-1")


def test_pull_does_not_cache_zero_layout_id():
    """layout_id == 0 means the peer sends its layout on every pull."""
    with decoder_worker() as worker:
        meta = msgspec.structs.replace(
            worker._build_xfer_metadata({}, include_regions=True), layout_id=0
        )
        layout, err = worker._resolve_peer_layout("tcp://p:1", meta, None)
        assert err is None
        assert layout is not None
        assert "tcp://p:1" not in worker._peer_layouts


def test_pull_does_not_complete_while_another_reader_holds_lease():
    """A zero-byte skip from another reader must not release source blocks
    while an active reader still holds a read lease on the same transfer."""
    worker = MooncakePullConnectorWorker.__new__(MooncakePullConnectorWorker)
    worker._leases = ReadLeases()
    worker.reqs_need_send = {}
    worker.finished_sending_reqs = set()
    worker._expired_transfer_ids = {}

    send_meta = SendBlockMeta(
        transfer_id="xfer-shared",
        p_req_id="p-req-1",
        local_block_ids=[[1]],
        ready=asyncio.Event(),
        need_send=1,
    )
    send_meta.ready.set()
    worker.reqs_need_send["xfer-shared"] = send_meta

    reader_active = ("d0", 0, 0)
    reader_zero = ("d1", 0, 0)
    assert worker._leases.hand_out("xfer-shared", reader_active, now=10.0)
    assert worker._mark_reader_skipped(send_meta, reader_zero)

    # Even though reported == need_send (1), reader_active still holds a lease.
    assert "xfer-shared" in worker.reqs_need_send
    assert "p-req-1" not in worker.finished_sending_reqs
    assert worker._leases.holders("xfer-shared") == [reader_active]

    # Once reader_active reports completion, the transfer can finish safely.
    assert worker._leases.report("xfer-shared", reader_active, now=10.5)
    worker._complete_transfer_if_read_by_all(send_meta)
    assert "xfer-shared" not in worker.reqs_need_send
    assert "p-req-1" in worker.finished_sending_reqs
