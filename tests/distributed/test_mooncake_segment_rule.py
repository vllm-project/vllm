# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-host Mooncake segment rule: ``master_host_global_segment_size`` applies
only on the host whose interface addresses include the master's IP."""

import json
import socket

import pytest

from vllm.distributed import mooncake_store as ms

pytestmark = pytest.mark.cpu_test

GiB = 1024**3
BASE = {
    "metadata_server": "P2PHANDSHAKE",
    "master_server_address": "192.0.2.21:8700",
    "protocol": "rdma",
    "device_name": "",
    "global_segment_size": "250GB",
}


def test_no_key_unchanged():
    # No key: plain global_segment_size, interfaces never consulted.
    assert ms._resolve_global_segment_size(dict(BASE), local_addrs=set()) == 250 * GiB
    assert (
        ms._resolve_global_segment_size(dict(BASE), local_addrs={"192.0.2.21"})
        == 250 * GiB
    )


def test_hit_on_master_host():
    cfg = dict(BASE, master_host_global_segment_size="225GB")
    got = ms._resolve_global_segment_size(
        cfg, local_addrs={"198.51.100.5", "192.0.2.21"}
    )
    assert got == 225 * GiB == 241591910400


def test_miss_on_other_host():
    cfg = dict(BASE, master_host_global_segment_size="225GB")
    got = ms._resolve_global_segment_size(
        cfg, local_addrs={"192.0.2.22", "127.0.0.1"}
    )
    assert got == 250 * GiB == 268435456000


def test_hostname_master(monkeypatch):
    def fake_getaddrinfo(host, port, *a, **k):
        assert host == "kv-master-0"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.21", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    cfg = dict(
        BASE,
        master_server_address="kv-master-0:8700",
        master_host_global_segment_size="225GB",
    )
    resolve = ms._resolve_global_segment_size
    assert resolve(cfg, local_addrs={"192.0.2.21"}) == 225 * GiB
    assert resolve(cfg, local_addrs={"192.0.2.30"}) == 250 * GiB


def test_unresolvable_master_falls_back(monkeypatch):
    def boom(*a, **k):
        raise socket.gaierror("no such host")

    monkeypatch.setattr(socket, "getaddrinfo", boom)
    cfg = dict(
        BASE,
        master_server_address="nohost:8700",
        master_host_global_segment_size="225GB",
    )
    resolve = ms._resolve_global_segment_size
    assert resolve(cfg, local_addrs={"192.0.2.21"}) == 250 * GiB


@pytest.mark.parametrize(
    "addr,ips",
    [
        ("192.0.2.21:8700", {"192.0.2.21"}),
        ("192.0.2.21", {"192.0.2.21"}),
        ("[::1]:8700", {"::1"}),
    ],
)
def test_master_ips_parse(addr, ips):
    assert ms._master_ips(addr) == ips


def test_from_file_applies_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "_local_interface_addresses", lambda: {"192.0.2.21"})
    p = tmp_path / "store.json"
    p.write_text(json.dumps(dict(BASE, master_host_global_segment_size="225GB")))
    assert ms.MooncakeStoreConfig.from_file(str(p)).global_segment_size == 225 * GiB
    monkeypatch.setattr(ms, "_local_interface_addresses", lambda: {"192.0.2.40"})
    assert ms.MooncakeStoreConfig.from_file(str(p)).global_segment_size == 250 * GiB
