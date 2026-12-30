# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fake-agent tests for the NIXL copy engine.

The engine takes an injected NIXL agent, so these tests exercise prepped
descriptor lists, region routing, request splitting, the compute fence and the
failure contract without a NIC.
"""

import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyShutdownError
from vllm.v1.kv_offload.cpu.engines.nixl import (
    NixlAgent,
    NixlCopyEngine,
    NixlEngineConfig,
    NixlRegion,
)

PEER_A_BASE = 0x1000_0000
PEER_B_BASE = 0x2000_0000


class FakeAgent:
    """NIXL agent stand-in that copies bytes between registered buffers."""

    def __init__(self) -> None:
        self.prepped: list[dict] = []
        self.xfers: list[dict] = []
        self.released: list[dict] = []
        self.released_dlists: list[dict] = []
        self.mem_types: list[str] = []
        self.polls_until_done = 1
        self.fail_check = False
        self.fail_setup = False
        self.raise_check = False
        self.transfer_state = "PROC"
        self.block: threading.Event | None = None
        self.buffers: list[tuple[int, np.ndarray]] = []
        self.blocked_peers: set[str] = set()
        self.faulted_peers: set[str] = set()
        self.removed_agents: list[str] = []
        # Keep faulted peers' requests in PROC to exercise unresolved closes.
        self.ignore_faults = False
        # Runs at the start of each `transfer` call, on the posting thread.
        self.on_transfer: Callable[[dict], None] | None = None

    def register(self, array: np.ndarray) -> None:
        self.buffers.append((array.ctypes.data, array))

    def _slice(self, address: int, size: int) -> np.ndarray | None:
        for base, array in self.buffers:
            if base <= address and address + size <= base + array.nbytes:
                offset = address - base
                return array[offset : offset + size]
        return None

    def get_xfer_descs(self, descs, mem_type):
        self.mem_types.append(mem_type)
        return list(descs)

    def prep_xfer_dlist(self, agent_name, xfer):
        handle = {"agent": agent_name, "descs": list(xfer)}
        self.prepped.append(handle)
        return handle

    def release_dlist_handle(self, handle):
        self.released_dlists.append(handle)

    def remove_remote_agent(self, agent_name):
        self.removed_agents.append(agent_name)
        self.faulted_peers.add(agent_name)

    def make_prepped_xfer(
        self, op, local_handle, local_ids, remote_handle, remote_ids, notif_msg=None
    ):
        if self.fail_setup:
            raise RuntimeError("setup boom")
        handle = {
            "op": op,
            "agent": remote_handle["agent"],
            "local_ids": list(local_ids),
            "remote_ids": list(remote_ids),
            "local": [local_handle["descs"][i] for i in local_ids],
            "remote": [remote_handle["descs"][i] for i in remote_ids],
            "polls": self.polls_until_done,
            "notif": notif_msg,
        }
        self.xfers.append(handle)
        return handle

    def transfer(self, handle):
        if self.on_transfer is not None:
            self.on_transfer(handle)
        for (local_addr, local_size, _), (remote_addr, remote_size, _) in zip(
            handle["local"], handle["remote"]
        ):
            local = self._slice(local_addr, local_size)
            remote = self._slice(remote_addr, remote_size)
            if local is None or remote is None:
                continue
            if handle["op"] == "WRITE":
                remote[:] = local
            else:
                local[:] = remote
        return self.transfer_state

    def check_xfer_state(self, handle):
        if self.raise_check:
            raise RuntimeError("state boom")
        if self.fail_check:
            return "ERR"
        if handle["agent"] in self.faulted_peers and not self.ignore_faults:
            return "ERR"
        if self.block is not None and not self.block.is_set():
            return "PROC"
        if handle["agent"] in self.blocked_peers:
            return "PROC"
        if handle["polls"] > 0:
            handle["polls"] -= 1
            return "PROC"
        return "DONE"

    def release_xfer_handle(self, handle):
        self.released.append(handle)


class FakeFence:
    def __init__(self, ready: bool = True, raise_error: bool = False) -> None:
        self._released = threading.Event()
        self._raise = raise_error
        if ready:
            self._released.set()

    def ready(self) -> bool:
        if self._raise:
            raise RuntimeError("fence boom")
        return self._released.is_set()

    def release(self) -> None:
        self._released.set()


def _local(array: np.ndarray, count: int = 1) -> NixlRegion:
    size = array.nbytes // count
    return NixlRegion(
        base=array.ctypes.data,
        stride=size,
        entry_size=size,
        count=count,
        mem_type="VRAM",
    )


def _remote(array: np.ndarray, peer: str, base: int, count: int = 1) -> NixlRegion:
    size = array.nbytes // count
    return NixlRegion(
        base=base,
        stride=size,
        entry_size=size,
        count=count,
        mem_type="DRAM",
        peer=peer,
        remote_base=array.ctypes.data,
    )


def _engine(
    agent: FakeAgent,
    regions: list[NixlRegion],
    *,
    device_to_cpu: bool,
    fence: FakeFence | None = None,
    timeout_s: float = 1.0,
    max_request_bytes: int = 1 << 20,
    max_descriptors: int = 8192,
) -> NixlCopyEngine:
    return NixlCopyEngine(
        NixlEngineConfig(
            agent=NixlAgent(agent=agent, lock=threading.Lock()),
            regions=tuple(regions),
            record_compute_fence=lambda: fence or FakeFence(),
            timeout_s=timeout_s,
            max_request_bytes=max_request_bytes,
            max_descriptors=max_descriptors,
        ),
        device_to_cpu=device_to_cpu,
    )


def _batch(src: list[int] | int, dst: list[int] | int, sizes: list[int] | int):
    if isinstance(src, int):
        assert isinstance(dst, int) and isinstance(sizes, int)
        src, dst, sizes = [src], [dst], [sizes]
    return CopyBatch(
        src_ptrs=np.array(src, dtype=np.uint64),
        dst_ptrs=np.array(dst, dtype=np.uint64),
        sizes=np.array(sizes, dtype=np.int64),
    )


def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition did not become true")
        time.sleep(0.001)


def test_write_moves_device_to_host() -> None:
    agent = FakeAgent()
    device = np.arange(64, dtype=np.uint8)
    host = np.zeros(64, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 64), 1)
    stream.synchronize()

    np.testing.assert_array_equal(host, device)
    assert agent.xfers[0]["op"] == "WRITE"
    assert agent.xfers[0]["agent"] == "peer"
    assert [p["agent"] for p in agent.prepped] == ["NIXL_INIT_AGENT", "peer"]
    assert agent.mem_types == ["VRAM", "DRAM"]
    assert agent.released == agent.xfers
    assert stream.done()
    elapsed = stream.elapsed_seconds()
    assert elapsed is not None and elapsed >= 0


def test_read_moves_host_to_device() -> None:
    agent = FakeAgent()
    device = np.zeros(64, dtype=np.uint8)
    host = np.arange(64, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=False,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(PEER_A_BASE, device.ctypes.data, 64), 1)
    stream.synchronize()

    np.testing.assert_array_equal(device, host)
    assert agent.xfers[0]["op"] == "READ"


def test_submit_does_not_wait_for_the_compute_fence() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    fence = FakeFence(ready=False)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
        fence=fence,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    submitted = threading.Event()

    def submit() -> None:
        stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
        submitted.set()

    thread = threading.Thread(target=submit)
    thread.start()
    assert submitted.wait(1.0)
    thread.join()

    assert not stream.done()
    assert agent.xfers == []
    fence.release()
    stream.synchronize()
    assert agent.xfers


def test_stream_is_reusable() -> None:
    agent = FakeAgent()
    device = np.arange(16, dtype=np.uint8)
    first = np.zeros(8, dtype=np.uint8)
    second = np.zeros(8, dtype=np.uint8)
    for array in (device, first, second):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(first, "a", PEER_A_BASE),
            _remote(second, "b", PEER_B_BASE),
        ],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    stream.synchronize()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data + 8, PEER_B_BASE, 8), 1)
    stream.synchronize()

    np.testing.assert_array_equal(first, device[:8])
    np.testing.assert_array_equal(second, device[8:])


def test_submit_after_close_raises() -> None:
    from vllm.v1.kv_offload.cpu.engines.base import CopyShutdownError

    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    engine.close()

    stream = engine.new_stream()
    stream.wait_for_compute()
    with pytest.raises(CopyShutdownError, match="closed"):
        stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)


def test_abort_before_posting_skips_the_transfer() -> None:
    agent = FakeAgent()
    agent.block = threading.Event()
    device = np.arange(16, dtype=np.uint8)
    host_a = np.zeros(8, dtype=np.uint8)
    host_b = np.zeros(8, dtype=np.uint8)
    for array in (device, host_a, host_b):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(host_a, "a", PEER_A_BASE),
            _remote(host_b, "b", PEER_B_BASE),
        ],
        device_to_cpu=True,
    )
    first = engine.new_stream()
    first.wait_for_compute()
    first.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    _wait_until(lambda: len(agent.xfers) == 1)

    second = engine.new_stream()
    second.wait_for_compute()
    second.submit(_batch(device.ctypes.data + 8, PEER_B_BASE, 8), 1)
    second.abort()

    agent.block.set()
    first.synchronize()
    with pytest.raises(RuntimeError, match="aborted"):
        second.synchronize()
    # The queued job was never posted, and the first job was released.
    assert [x["agent"] for x in agent.xfers] == ["a"]
    assert agent.released == agent.xfers


def test_abort_in_flight_drains_and_releases() -> None:
    agent = FakeAgent()
    agent.block = threading.Event()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    _wait_until(lambda: len(agent.xfers) == 1)

    stream.abort()
    agent.block.set()
    with pytest.raises(RuntimeError, match="aborted"):
        stream.synchronize()
    assert agent.released == agent.xfers


def test_compute_fence_timeout_is_fatal() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
        fence=FakeFence(ready=False),
        timeout_s=0.01,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    with pytest.raises(TimeoutError, match="compute fence"):
        stream.synchronize()


def test_done_while_posting_is_incomplete() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    entered = threading.Event()
    release = threading.Event()
    original = agent.make_prepped_xfer

    def blocked(*args, **kwargs):
        entered.set()
        release.wait()
        return original(*args, **kwargs)

    agent.make_prepped_xfer = blocked  # type: ignore[method-assign]
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    assert entered.wait(1.0)
    assert not stream.done()
    release.set()
    stream.synchronize()


def test_batch_splits_by_remote_region() -> None:
    agent = FakeAgent()
    device = np.zeros(16, dtype=np.uint8)
    host_a = np.zeros(8, dtype=np.uint8)
    host_b = np.zeros(8, dtype=np.uint8)
    for array in (device, host_a, host_b):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(host_a, "a", PEER_A_BASE),
            _remote(host_b, "b", PEER_B_BASE),
        ],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data, device.ctypes.data + 8],
            [PEER_A_BASE, PEER_B_BASE],
            [8, 8],
        ),
        2,
    )
    stream.synchronize()

    assert [x["agent"] for x in agent.xfers] == ["a", "b"]
    assert [x["local_ids"] for x in agent.xfers] == [[0], [1]]
    assert [x["remote_ids"] for x in agent.xfers] == [[0], [0]]


def test_batch_splits_by_descriptor_bound() -> None:
    agent = FakeAgent()
    device = np.zeros(40, dtype=np.uint8)
    host = np.zeros(40, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device, count=5), _remote(host, "peer", PEER_A_BASE, count=5)],
        device_to_cpu=True,
        max_descriptors=2,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data + i * 8 for i in range(5)],
            [PEER_A_BASE + i * 8 for i in range(5)],
            [8] * 5,
        ),
        5,
    )
    stream.synchronize()

    assert [len(x["local_ids"]) for x in agent.xfers] == [2, 2, 1]


def test_batch_splits_by_byte_bound() -> None:
    agent = FakeAgent()
    device = np.zeros(24, dtype=np.uint8)
    host = np.zeros(24, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device, count=3), _remote(host, "peer", PEER_A_BASE, count=3)],
        device_to_cpu=True,
        max_request_bytes=16,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data + i * 8 for i in range(3)],
            [PEER_A_BASE + i * 8 for i in range(3)],
            [8] * 3,
        ),
        3,
    )
    stream.synchronize()

    assert [len(x["local_ids"]) for x in agent.xfers] == [2, 1]


def test_jobs_run_one_at_a_time_in_submission_order() -> None:
    agent = FakeAgent()
    agent.block = threading.Event()
    device = np.arange(16, dtype=np.uint8)
    first = np.zeros(8, dtype=np.uint8)
    second = np.zeros(8, dtype=np.uint8)
    for array in (device, first, second):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(first, "a", PEER_A_BASE),
            _remote(second, "b", PEER_B_BASE),
        ],
        device_to_cpu=True,
    )
    first_stream = engine.new_stream()
    first_stream.wait_for_compute()
    first_stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    second_stream = engine.new_stream()
    second_stream.wait_for_compute()
    second_stream.submit(_batch(device.ctypes.data + 8, PEER_B_BASE, 8), 1)

    # The second job is not posted while the first one is in flight.
    _wait_until(lambda: len(agent.xfers) == 1)
    assert [x["agent"] for x in agent.xfers] == ["a"]

    agent.block.set()
    first_stream.synchronize()
    _wait_until(lambda: len(agent.xfers) == 2)
    assert [x["agent"] for x in agent.xfers] == ["a", "b"]
    second_stream.synchronize()
    np.testing.assert_array_equal(first, device[:8])
    np.testing.assert_array_equal(second, device[8:])


def test_error_state_is_a_failed_job() -> None:
    agent = FakeAgent()
    agent.fail_check = True
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    with pytest.raises(RuntimeError, match="NIXL transfer failed"):
        stream.synchronize()
    assert len(agent.released) == 1


def test_setup_error_is_a_failed_job_and_the_engine_continues() -> None:
    agent = FakeAgent()
    agent.fail_setup = True
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )

    failed = engine.new_stream()
    failed.wait_for_compute()
    failed.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    with pytest.raises(RuntimeError, match="NIXL transfer setup failed"):
        failed.synchronize()

    agent.fail_setup = False
    healthy = engine.new_stream()
    healthy.wait_for_compute()
    healthy.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    healthy.synchronize()
    np.testing.assert_array_equal(host, device)


def test_state_error_is_retried_then_fails_the_request() -> None:
    agent = FakeAgent()
    agent.raise_check = True
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
        timeout_s=0.05,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    # Repeated state errors are the engine's fault, so the peer is not faulted.
    with pytest.raises(RuntimeError, match="transfer failed"):
        stream.synchronize()
    assert agent.removed_agents == []
    assert agent.released == agent.xfers

    agent.raise_check = False
    later = engine.new_stream()
    later.wait_for_compute()
    later.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    later.synchronize()


def test_stuck_transfer_faults_its_peer_and_releases() -> None:
    agent = FakeAgent()
    agent.polls_until_done = 1 << 30
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
        timeout_s=0.01,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    with pytest.raises(RuntimeError, match="transfer failed"):
        stream.synchronize()
    assert agent.removed_agents == ["peer"]
    assert agent.released == agent.xfers


def test_address_outside_every_region_is_fatal() -> None:
    agent = FakeAgent()
    host = np.zeros(8, dtype=np.uint8)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(host), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    with pytest.raises(ValueError, match="outside every NIXL region"):
        stream.submit(_batch(0, PEER_B_BASE, 8), 1)


def test_invalid_regions_are_rejected() -> None:
    agent = FakeAgent()
    host = np.zeros(8, dtype=np.uint8)
    overlapping = [
        NixlRegion(
            base=host.ctypes.data, stride=8, entry_size=8, count=2, mem_type="VRAM"
        ),
        NixlRegion(
            base=host.ctypes.data + 8,
            stride=8,
            entry_size=8,
            count=1,
            mem_type="VRAM",
        ),
        _remote(host, "peer", PEER_A_BASE),
    ]
    with pytest.raises(ValueError, match="overlap"):
        _engine(agent, overlapping, device_to_cpu=True)
    missing_remote_base = NixlRegion(
        base=PEER_A_BASE, stride=8, entry_size=8, count=1, mem_type="DRAM", peer="p"
    )
    with pytest.raises(ValueError, match="remote_base"):
        _engine(agent, [_local(host), missing_remote_base], device_to_cpu=True)


def test_large_batch_uses_the_vector_path() -> None:
    agent = FakeAgent()
    count = 65
    device = np.arange(count * 8, dtype=np.uint8)
    host = np.zeros(count * 8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [
            _local(device, count=count),
            _remote(host, "peer", PEER_A_BASE, count=count),
        ],
        device_to_cpu=True,
        max_descriptors=32,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data + i * 8 for i in range(count)],
            [PEER_A_BASE + i * 8 for i in range(count)],
            [8] * count,
        ),
        count,
    )
    stream.synchronize()

    np.testing.assert_array_equal(host, device)
    assert [len(x["local_ids"]) for x in agent.xfers] == [32, 32, 1]


def test_large_batch_maps_two_remote_regions() -> None:
    agent = FakeAgent()
    count = 65
    device = np.arange(count * 8, dtype=np.uint8)
    host_a = np.zeros(33 * 8, dtype=np.uint8)
    host_b = np.zeros(32 * 8, dtype=np.uint8)
    for array in (device, host_a, host_b):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=count),
            _remote(host_a, "a", PEER_A_BASE, count=33),
            _remote(host_b, "b", PEER_B_BASE, count=32),
        ],
        device_to_cpu=True,
        max_descriptors=32,
    )
    remote_addresses = [
        (PEER_A_BASE if i % 2 == 0 else PEER_B_BASE) + (i // 2) * 8
        for i in range(count)
    ]
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data + i * 8 for i in range(count)],
            remote_addresses,
            [8] * count,
        ),
        count,
    )
    stream.synchronize()

    assert [x["agent"] for x in agent.xfers] == ["a", "a", "b"]
    assert [len(x["local_ids"]) for x in agent.xfers] == [32, 1, 32]


def test_zero_ops_completes_immediately() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(0, PEER_A_BASE, 0), 0)
    stream.synchronize()
    assert stream.done()
    assert stream.elapsed_seconds() is not None


def test_close_stops_the_poster_and_releases_prepped_lists() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    stream.synchronize()
    thread = engine._poster._thread
    assert thread is not None

    engine.close()
    engine.close()

    assert not thread.is_alive()
    assert len(agent.released_dlists) == 2


def test_make_compute_wait_blocks_until_completion() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    stream.make_compute_wait()

    assert stream.done()


def test_prep_failure_releases_prepared_descriptors() -> None:
    from vllm.v1.kv_offload.cpu.engines.nixl.planning import RegionIndex

    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    original = agent.prep_xfer_dlist
    calls: list[str] = []

    def prep(agent_name, xfer):
        calls.append(agent_name)
        if len(calls) == 2:
            raise RuntimeError("prep failed")
        return original(agent_name, xfer)

    agent.prep_xfer_dlist = prep  # type: ignore[method-assign]
    regions = (_local(device), _remote(host, "peer", PEER_A_BASE))

    with pytest.raises(RuntimeError, match="prep failed"):
        RegionIndex(
            regions,
            NixlAgent(agent=agent, lock=threading.Lock()),
            1 << 20,
            64,
        )

    assert len(agent.released_dlists) == 1


def test_close_during_fence_wait_posts_nothing() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
        fence=FakeFence(ready=False),
        timeout_s=0.05,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    engine.close()

    assert not agent.xfers
    assert agent.released_dlists


def test_close_keeps_descriptors_until_unresolved_handles_settle() -> None:
    agent = FakeAgent()
    agent.block = threading.Event()
    agent.ignore_faults = True
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
        timeout_s=0.05,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    _wait_until(lambda: len(agent.xfers) == 1)

    with pytest.raises(CopyShutdownError, match="abandoned"):
        stream.synchronize()
    with pytest.raises(CopyShutdownError, match="unresolved"):
        engine.close()
    assert not agent.released_dlists

    agent.ignore_faults = False
    engine.close()
    assert len(agent.released_dlists) == 2
    assert agent.released == agent.xfers


def test_close_after_a_fatal_reports_it_and_keeps_the_descriptors() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
        fence=FakeFence(ready=False),
        timeout_s=0.05,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    with pytest.raises(TimeoutError, match="compute fence"):
        stream.synchronize()
    # A close must not pass a poster that died on its own error as quiesced.
    with pytest.raises(CopyShutdownError, match="stopped on an error"):
        engine.close()
    assert not agent.released_dlists

    # Nothing was posted, so a retried close releases the descriptor lists.
    engine.close()
    assert len(agent.released_dlists) == 2


def test_posting_thread_error_fails_the_job_fatally() -> None:
    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
        fence=FakeFence(raise_error=True),
        timeout_s=0.05,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    with pytest.raises(CopyShutdownError, match="posting failed: RuntimeError"):
        stream.synchronize()
    assert len(engine._poster._unresolved) == 1
    with pytest.raises(CopyShutdownError, match="stopped on an error"):
        engine.close()
    assert not agent.released_dlists

    # The fatal is reported once; the job posted nothing, so a retried close
    # releases the descriptor lists.
    engine.close()
    assert len(agent.released_dlists) == 2


def test_multi_peer_stall_does_not_block_a_healthy_peer() -> None:
    agent = FakeAgent()
    agent.blocked_peers = {"a"}
    device = np.arange(16, dtype=np.uint8)
    host_a = np.zeros(8, dtype=np.uint8)
    host_b = np.zeros(8, dtype=np.uint8)
    for array in (device, host_a, host_b):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(host_a, "a", PEER_A_BASE),
            _remote(host_b, "b", PEER_B_BASE),
        ],
        device_to_cpu=True,
        timeout_s=0.05,
    )
    first = engine.new_stream()
    first.wait_for_compute()
    first.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    second = engine.new_stream()
    second.wait_for_compute()
    second.wait_for(first)
    second.submit(_batch(device.ctypes.data + 8, PEER_B_BASE, 8), 1)

    with pytest.raises(RuntimeError, match="transfer failed"):
        first.synchronize()
    second.synchronize()

    assert second.done()
    assert agent.removed_agents == ["a"]
    assert [x["agent"] for x in agent.xfers] == ["a", "b"]


def test_stall_faults_only_the_unresponsive_peer_of_a_job() -> None:
    agent = FakeAgent()
    agent.blocked_peers = {"a"}
    device = np.arange(16, dtype=np.uint8)
    host_a = np.zeros(8, dtype=np.uint8)
    host_b = np.zeros(8, dtype=np.uint8)
    for array in (device, host_a, host_b):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(host_a, "a", PEER_A_BASE),
            _remote(host_b, "b", PEER_B_BASE),
        ],
        device_to_cpu=True,
        timeout_s=0.05,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data, device.ctypes.data + 8],
            [PEER_A_BASE, PEER_B_BASE],
            [8, 8],
        ),
        2,
    )

    # B reaches DONE before A's deadline; only A's peer is faulted.
    with pytest.raises(RuntimeError, match="transfer failed"):
        stream.synchronize()

    assert agent.removed_agents == ["a"]
    assert agent.released == agent.xfers


def test_stop_between_requests_fails_the_job() -> None:
    agent = FakeAgent()
    device = np.arange(16, dtype=np.uint8)
    host_a = np.zeros(8, dtype=np.uint8)
    host_b = np.zeros(8, dtype=np.uint8)
    for array in (device, host_a, host_b):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(host_a, "a", PEER_A_BASE),
            _remote(host_b, "b", PEER_B_BASE),
        ],
        device_to_cpu=True,
    )

    def stop_after_the_first(_handle: dict) -> None:
        agent.on_transfer = None
        engine._poster.stop(CopyShutdownError("NIXL engine closed"))

    agent.on_transfer = stop_after_the_first
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data, device.ctypes.data + 8],
            [PEER_A_BASE, PEER_B_BASE],
            [8, 8],
        ),
        2,
    )

    # The unposted request must not be reported as a completed transfer.
    with pytest.raises(RuntimeError, match="NIXL engine closed"):
        stream.synchronize()

    assert [x["agent"] for x in agent.xfers] == ["a"]
    assert agent.released == agent.xfers


def test_transfer_error_after_a_post_keeps_the_descriptors() -> None:
    agent = FakeAgent()
    agent.block = threading.Event()
    agent.polls_until_done = 0
    device = np.arange(16, dtype=np.uint8)
    host_a = np.zeros(8, dtype=np.uint8)
    host_b = np.zeros(8, dtype=np.uint8)
    for array in (device, host_a, host_b):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(host_a, "a", PEER_A_BASE),
            _remote(host_b, "b", PEER_B_BASE),
        ],
        device_to_cpu=True,
        timeout_s=0.05,
    )

    def raise_on_second(handle: dict) -> None:
        if handle["agent"] == "b":
            raise RuntimeError("transfer boom")

    agent.on_transfer = raise_on_second
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data, device.ctypes.data + 8],
            [PEER_A_BASE, PEER_B_BASE],
            [8, 8],
        ),
        2,
    )

    # The first request may still be in flight, so close must keep its handle
    # and the prepped descriptor lists.
    with pytest.raises(TimeoutError, match="post state is unknown"):
        stream.synchronize()
    with pytest.raises(CopyShutdownError, match="stopped on an error"):
        engine.close()
    with pytest.raises(CopyShutdownError, match="unresolved"):
        engine.close()
    assert not agent.released_dlists
    assert agent.released == []

    agent.block.set()
    engine.close()
    assert len(agent.released_dlists) == 3
    assert agent.released == agent.xfers


def test_make_compute_wait_does_not_raise_for_a_failed_job() -> None:
    agent = FakeAgent()
    agent.fail_check = True
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    engine = _engine(
        agent,
        [_local(device), _remote(host, "peer", PEER_A_BASE)],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)

    stream.make_compute_wait()

    with pytest.raises(RuntimeError, match="transfer failed"):
        stream.done()


def test_row_structured_remote_region() -> None:
    agent = FakeAgent()
    device = np.arange(4 * 8, dtype=np.uint8)
    host = np.zeros(4 * 8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    regions = [
        _local(device, count=4),
        NixlRegion(
            base=PEER_A_BASE,
            stride=8,
            entry_size=8,
            count=4,
            mem_type="DRAM",
            peer="peer",
            remote_base=host.ctypes.data,
            row_stride=16,
            entries_per_row=2,
        ),
    ]
    engine = _engine(agent, regions, device_to_cpu=True)
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data + i * 8 for i in range(4)],
            [PEER_A_BASE + i * 8 for i in range(4)],
            [8] * 4,
        ),
        4,
    )
    stream.synchronize()

    np.testing.assert_array_equal(host, device)
    assert agent.xfers[0]["remote_ids"] == [0, 1, 2, 3]


def test_row_structured_region_vector_path() -> None:
    agent = FakeAgent()
    count, per_row, row_stride = 66, 2, 16
    device = np.arange(count * 8, dtype=np.uint8)
    host = np.zeros(count * 8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    regions = [
        _local(device, count=count),
        NixlRegion(
            base=PEER_A_BASE,
            stride=8,
            entry_size=8,
            count=count,
            mem_type="DRAM",
            peer="peer",
            remote_base=host.ctypes.data,
            row_stride=row_stride,
            entries_per_row=per_row,
        ),
    ]
    engine = _engine(agent, regions, device_to_cpu=True, max_descriptors=64)
    remote = [
        PEER_A_BASE + row * row_stride + entry * 8
        for row in range(count // per_row)
        for entry in range(per_row)
    ]
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data + i * 8 for i in range(count)],
            remote,
            [8] * count,
        ),
        count,
    )
    stream.synchronize()

    np.testing.assert_array_equal(host, device)
    assert [len(x["remote_ids"]) for x in agent.xfers] == [64, 2]


def test_invalid_row_region_is_rejected() -> None:
    agent = FakeAgent()
    host = np.zeros(8, dtype=np.uint8)
    agent.register(host)
    with pytest.raises(ValueError, match="per row"):
        _engine(
            agent,
            [
                _local(host),
                NixlRegion(
                    base=PEER_A_BASE,
                    stride=8,
                    entry_size=8,
                    count=5,
                    mem_type="DRAM",
                    peer="peer",
                    remote_base=host.ctypes.data,
                    row_stride=16,
                    entries_per_row=2,
                ),
            ],
            device_to_cpu=True,
        )


def test_row_region_with_a_padded_entry_stride() -> None:
    """A padded page is addressed by its padded stride but copied at its
    usable size."""
    agent = FakeAgent()
    device = np.arange(4 * 8, dtype=np.uint8)
    host = np.zeros(4 * 16, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    regions = [
        _local(device, count=4),
        NixlRegion(
            base=PEER_A_BASE,
            stride=16,
            entry_size=8,
            count=4,
            mem_type="DRAM",
            peer="peer",
            remote_base=host.ctypes.data,
            row_stride=32,
            entries_per_row=2,
            entry_stride=16,
        ),
    ]
    engine = _engine(agent, regions, device_to_cpu=True)
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data + i * 8 for i in range(4)],
            [PEER_A_BASE + i * 16 for i in range(4)],
            [8] * 4,
        ),
        4,
    )
    stream.synchronize()

    np.testing.assert_array_equal(host.reshape(4, 16)[:, :8], device.reshape(4, 8))
    assert not host.reshape(4, 16)[:, 8:].any()


def test_row_region_with_padding_between_rows() -> None:
    """Rows repeat every row_stride, so addresses are not contiguous."""
    agent = FakeAgent()
    device = np.arange(4 * 8, dtype=np.uint8)
    host = np.zeros(4 * 32, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    regions = [
        _local(device, count=4),
        NixlRegion(
            base=PEER_A_BASE,
            stride=8,
            entry_size=8,
            count=4,
            mem_type="DRAM",
            peer="peer",
            remote_base=host.ctypes.data,
            row_stride=32,
            entries_per_row=1,
        ),
    ]
    engine = _engine(agent, regions, device_to_cpu=True)
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(
        _batch(
            [device.ctypes.data + i * 8 for i in range(4)],
            [PEER_A_BASE + i * 32 for i in range(4)],
            [8] * 4,
        ),
        4,
    )
    stream.synchronize()

    np.testing.assert_array_equal(host.reshape(4, 32)[:, :8], device.reshape(4, 8))
    assert not host.reshape(4, 32)[:, 8:].any()


def test_shared_index_survives_one_engine_close() -> None:
    from vllm.v1.kv_offload.cpu.engines.nixl.planning import RegionIndex

    agent = FakeAgent()
    device = np.arange(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    regions = (_local(device), _remote(host, "peer", PEER_A_BASE))
    nixl_agent = NixlAgent(agent=agent, lock=threading.Lock())
    index = RegionIndex(regions, nixl_agent, 32 << 20, 8192)
    config = NixlEngineConfig(
        agent=nixl_agent, regions=regions, record_compute_fence=FakeFence
    )
    first = NixlCopyEngine(config, device_to_cpu=True, index=index)
    second = NixlCopyEngine(config, device_to_cpu=True, index=index)

    first.close()
    assert not agent.released_dlists

    stream = second.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    stream.synchronize()
    np.testing.assert_array_equal(host, device)
    second.close()
    index.close()
    assert agent.released_dlists


def test_two_row_peers_are_two_address_spaces() -> None:
    """Row regions of different peers may share a base; each peer is its own
    address space."""
    agent = FakeAgent()
    device = np.arange(16, dtype=np.uint8)
    host_a = np.zeros(16, dtype=np.uint8)
    host_b = np.zeros(16, dtype=np.uint8)
    for array in (device, host_a, host_b):
        agent.register(array)
    engine = _engine(
        agent,
        [
            _local(device, count=2),
            _remote(host_a, "a", PEER_A_BASE, count=2),
            _remote(host_b, "b", PEER_B_BASE, count=2),
        ],
        device_to_cpu=True,
    )
    stream = engine.new_stream()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)
    stream.synchronize()
    stream.wait_for_compute()
    stream.submit(_batch(device.ctypes.data + 8, PEER_B_BASE, 8), 1)
    stream.synchronize()

    np.testing.assert_array_equal(host_a[:8], device[:8])
    np.testing.assert_array_equal(host_b[:8], device[8:])


def test_row_regions_with_padded_scalar_and_vector_paths() -> None:
    """The padded stride survives both the scalar (<=64 ops) and vector
    (>64 ops) lookup paths."""
    for count in (4, 66):
        agent = FakeAgent()
        device = np.arange(count * 8, dtype=np.uint8)
        host = np.zeros(count * 16, dtype=np.uint8)
        agent.register(device)
        agent.register(host)
        regions = [
            _local(device, count=count),
            NixlRegion(
                base=PEER_A_BASE,
                stride=8,
                entry_size=8,
                count=count,
                mem_type="DRAM",
                peer="peer",
                remote_base=host.ctypes.data,
                row_stride=32,
                entries_per_row=2,
                entry_stride=16,
            ),
        ]
        engine = _engine(agent, regions, device_to_cpu=True)
        stream = engine.new_stream()
        stream.wait_for_compute()
        stream.submit(
            _batch(
                [device.ctypes.data + i * 8 for i in range(count)],
                [PEER_A_BASE + i * 16 for i in range(count)],
                [8] * count,
            ),
            count,
        )
        stream.synchronize()

        np.testing.assert_array_equal(
            host.reshape(count, 16)[:, :8], device.reshape(count, 8)
        )


def test_closed_shared_index_rejects_planning() -> None:
    from vllm.v1.kv_offload.cpu.engines.base import CopyShutdownError
    from vllm.v1.kv_offload.cpu.engines.nixl.planning import RegionIndex

    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    regions = (_local(device), _remote(host, "peer", PEER_A_BASE))
    index = RegionIndex(
        regions, NixlAgent(agent=agent, lock=threading.Lock()), 32 << 20, 8192
    )
    engine = NixlCopyEngine(
        NixlEngineConfig(
            agent=NixlAgent(agent=agent, lock=threading.Lock()),
            regions=regions,
            record_compute_fence=FakeFence,
        ),
        device_to_cpu=True,
        index=index,
    )
    index.close()

    with pytest.raises(CopyShutdownError, match="index closed"):
        engine.plan(_batch(device.ctypes.data, PEER_A_BASE, 8), 1)


def test_shared_index_rejects_other_regions() -> None:
    from vllm.v1.kv_offload.cpu.engines.nixl.planning import RegionIndex

    agent = FakeAgent()
    device = np.zeros(8, dtype=np.uint8)
    host = np.zeros(8, dtype=np.uint8)
    agent.register(device)
    agent.register(host)
    regions = (_local(device), _remote(host, "peer", PEER_A_BASE))
    nixl_agent = NixlAgent(agent=agent, lock=threading.Lock())
    index = RegionIndex(regions, nixl_agent, 1 << 20, 64)
    config = NixlEngineConfig(
        agent=nixl_agent,
        regions=(_local(device),),
        record_compute_fence=FakeFence,
    )

    with pytest.raises(ValueError, match="other regions or bounds"):
        NixlCopyEngine(config, device_to_cpu=True, index=index)


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ({"row_stride": 16, "entries_per_row": None}, "positive entries_per_row"),
        ({"row_stride": 0, "entries_per_row": 2}, "positive row_stride"),
        (
            {"row_stride": 16, "entries_per_row": 2, "entry_stride": 4},
            "smaller than its entry size",
        ),
        (
            {"row_stride": 16, "entries_per_row": 2, "entry_stride": 16},
            "more than its row_stride",
        ),
    ],
)
def test_invalid_row_region_rules(row, match) -> None:
    agent = FakeAgent()
    host = np.zeros(64, dtype=np.uint8)
    agent.register(host)
    regions = [
        _local(host),
        NixlRegion(
            base=PEER_A_BASE,
            stride=8,
            entry_size=8,
            count=4,
            mem_type="DRAM",
            peer="peer",
            remote_base=host.ctypes.data,
            **row,
        ),
    ]

    with pytest.raises(ValueError, match=match):
        _engine(agent, regions, device_to_cpu=True)


def test_plain_region_rejects_row_fields() -> None:
    agent = FakeAgent()
    host = np.zeros(64, dtype=np.uint8)
    agent.register(host)

    with pytest.raises(ValueError, match="row fields need a row_stride"):
        _engine(
            agent,
            [
                _local(host),
                NixlRegion(
                    base=PEER_A_BASE,
                    stride=8,
                    entry_size=8,
                    count=4,
                    mem_type="DRAM",
                    peer="peer",
                    remote_base=host.ctypes.data,
                    entries_per_row=2,
                ),
            ],
            device_to_cpu=True,
        )
