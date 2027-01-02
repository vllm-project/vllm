# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for IPv4/IPv6 socket binding in stateless DP port allocation."""

import socket
import threading

import pytest
import torch

from vllm.config.parallel import ParallelConfig
from vllm.distributed.utils import (
    StatelessProcessGroup,
    allocate_group_ports,
    create_tcp_store,
    fetch_group_ports,
    get_cached_tcp_store_client,
)

pytestmark = pytest.mark.cpu_test


def _has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


def _get_free_port(host: str, family: socket.AddressFamily) -> int:
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


@pytest.mark.parametrize(
    ("host", "expected_family"),
    [
        ("127.0.0.1", socket.AF_INET),
        ("::1", socket.AF_INET6),
    ],
)
def test_allocate_group_ports_socket_family(
    host: str, expected_family: socket.AddressFamily
):
    if expected_family == socket.AF_INET6 and not _has_ipv6_loopback():
        pytest.skip("IPv6 loopback is not available on this host")

    store = torch.distributed.HashStore()
    socks: list[socket.socket] = []
    try:
        ports, socks = allocate_group_ports(store, "group_ports", host, count=2)
        assert len(ports) == 2
        assert len(socks) == 2
        assert all(p > 0 for p in ports)
        assert all(s.family == expected_family for s in socks)
        assert [s.getsockname()[1] for s in socks] == ports
        assert fetch_group_ports(store, "group_ports", 2) == ports
    finally:
        for sock in socks:
            sock.close()


def test_stateless_process_group_create_ipv6():
    if not _has_ipv6_loopback():
        pytest.skip("IPv6 loopback is not available on this host")

    port = _get_free_port("::1", socket.AF_INET6)
    results: list[object | None] = [None, None]
    errors: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            pg = StatelessProcessGroup.create(
                host="::1",
                port=port,
                rank=rank,
                world_size=2,
                store_timeout=10,
            )
            results[rank] = pg.broadcast_obj("ipv6-ok" if rank == 0 else None, src=0)
            pg.barrier(timeout=10.0)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(rank,)) for rank in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
        assert not t.is_alive(), "StatelessProcessGroup IPv6 worker thread timed out"

    assert not errors, f"Worker failed: {errors!r}"
    assert results == ["ipv6-ok", "ipv6-ok"]


@pytest.mark.parametrize(
    ("host", "expected_family"),
    [
        ("127.0.0.1", socket.AF_INET),
        ("::1", socket.AF_INET6),
    ],
)
def test_pick_stateless_dp_port_socket_family(
    host: str, expected_family: socket.AddressFamily
):
    if expected_family == socket.AF_INET6 and not _has_ipv6_loopback():
        pytest.skip("IPv6 loopback is not available on this host")

    coord_store = create_tcp_store(
        host, 0, is_master=True, world_size=-1, wait_for_workers=False
    )
    listen_sock: socket.socket | None = None
    try:
        rank0 = ParallelConfig(
            data_parallel_size=2,
            data_parallel_rank=0,
            data_parallel_master_ip=host,
        )
        rank0._coord_store_port = coord_store.port
        port, listen_sock = rank0._pick_stateless_dp_port()

        assert listen_sock is not None
        assert listen_sock.family == expected_family
        assert port > 0
        assert listen_sock.getsockname()[1] == port
        assert int(coord_store.get("dp_master_port").decode()) == port

        rank1 = ParallelConfig(
            data_parallel_size=2,
            data_parallel_rank=1,
            data_parallel_master_ip=host,
        )
        rank1._coord_store_port = coord_store.port
        r1_port, r1_sock = rank1._pick_stateless_dp_port()
        assert r1_port == port
        assert r1_sock is None
    finally:
        if listen_sock is not None:
            listen_sock.close()
        get_cached_tcp_store_client.cache_clear()
