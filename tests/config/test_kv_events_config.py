# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for KV/EC event publisher DP port collision and overflow validation."""

import argparse
import socket

import pytest
from zmq.error import ZMQError

from vllm.config import (
    DeviceConfig,
    ECEventsConfig,
    KVEventsConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.distributed.kv_events import EventPublisherFactory
from vllm.entrypoints.launchers.dp_supervisor import (
    validate_multi_port_external_lb_args,
)

pytestmark = pytest.mark.cpu_test


def _find_contiguous_free_ports(count: int) -> int:
    """Find a contiguous block of free TCP ports across all interfaces."""
    for base in range(32000, 60000, count + 5):
        sockets: list[socket.socket] = []
        try:
            for port in range(base, base + count):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sockets.append(sock)
                sock.bind(("0.0.0.0", port))
            return base
        except OSError:
            continue
        finally:
            for sock in sockets:
                sock.close()
    raise RuntimeError(f"Could not find {count} contiguous free ports")


@pytest.mark.parametrize("config_cls", [KVEventsConfig, ECEventsConfig])
@pytest.mark.parametrize(
    ("endpoint", "replay_endpoint", "dp_size", "dp_local"),
    [
        # Documented 5557/5558 pair collides at DP=2 (rank 1 pub == rank 0 replay).
        ("tcp://*:5557", "tcp://*:5558", 2, 2),
        # Reversed ordering collides symmetrically.
        ("tcp://*:5558", "tcp://*:5557", 2, 2),
        # Gap of local_dp_size - 1 still overlaps across local ranks.
        ("tcp://*:5557", "tcp://*:5560", 4, 4),
        # Multi-node DP: local_dp_size=4 on one host still collides at gap 3.
        ("tcp://*:5557", "tcp://*:5560", 8, 4),
        # Identical port collides even with DP=1 or API-only local=0.
        ("tcp://*:5557", "tcp://*:5557", 1, 1),
        ("tcp://*:5557", "tcp://*:5557", 2, 0),
        # IPv6 wildcards, non-canonical forms, and IPv4-mapped IPv6 collisions.
        ("tcp://[::]:5557", "tcp://[::]:5558", 2, 2),
        ("tcp://[::1]:5557", "tcp://[::1]:5558", 2, 2),
        ("tcp://[::1]:5557", "tcp://[0:0::1]:5558", 2, 2),
        ("tcp://[0::0]:5557", "tcp://[::1]:5558", 2, 2),
        ("tcp://[::ffff:127.0.0.1]:5557", "tcp://127.0.0.1:5558", 2, 2),
        ("tcp://*:5557", "tcp://127.0.0.1:5558", 2, 2),
        # Identical inproc/ipc endpoints collide within the same process.
        ("inproc://events", "inproc://events", 1, 1),
        ("ipc:///tmp/vllm-events", "ipc:///tmp/vllm-events", 1, 1),
    ],
)
def test_rejects_colliding_event_publisher_endpoints(
    config_cls,
    endpoint: str,
    replay_endpoint: str,
    dp_size: int,
    dp_local: int,
):
    toggle = (
        {"enable_kv_cache_events": True}
        if config_cls is KVEventsConfig
        else {"enable_ec_cache_events": True}
    )
    cfg = config_cls(**toggle, endpoint=endpoint, replay_endpoint=replay_endpoint)
    parallel = ParallelConfig(
        data_parallel_size=dp_size, data_parallel_size_local=dp_local
    )
    with pytest.raises(ValueError, match="collide|distinct"):
        cfg.verify_with_parallel_config(parallel)


@pytest.mark.parametrize("config_cls", [KVEventsConfig, ECEventsConfig])
@pytest.mark.parametrize(
    ("endpoint", "replay_endpoint", "dp_size", "dp_local"),
    [
        # Exact boundary: gap == local_dp_size is disjoint.
        ("tcp://*:5557", "tcp://*:5559", 2, 2),
        ("tcp://*:5559", "tcp://*:5557", 2, 2),
        ("tcp://*:5557", "tcp://*:5561", 4, 4),
        # Multi-node DP: 1 rank per host never collides locally with gap 1.
        ("tcp://*:5557", "tcp://*:5558", 4, 1),
        ("tcp://*:5557", "tcp://*:5561", 8, 4),
        # Ephemeral port 0 lets the OS assign distinct ports per socket.
        ("tcp://*:0", "tcp://*:0", 4, 4),
        ("tcp://*:0", "tcp://*:5558", 4, 4),
        ("tcp://*:5557", "tcp://*:0", 4, 4),
        # Connect-mode pub endpoint does not bind locally.
        ("tcp://10.0.0.5:5557", "tcp://*:5558", 4, 4),
        ("tcp://10.0.0.5:5557", "tcp://*:5557", 1, 1),
        # Disjoint address families (IPv6 loopback vs IPv4 wildcard) and hosts.
        ("tcp://[::1]:5557", "tcp://0.0.0.0:5558", 2, 2),
        ("tcp://[::1]:5557", "tcp://[2001:db8::1]:5558", 2, 2),
        # No replay endpoint or distinct non-TCP endpoints (including colons/spaces).
        # Each DP rank runs in its own OS process/ZMQ context, so distinct inproc
        # names do not collide across DP processes.
        ("tcp://*:5557", None, 4, 4),
        ("inproc://events", "inproc://events-replay", 2, 2),
        ("inproc://events", "inproc://events_dp1", 2, 2),
        ("inproc://events_dp1", "inproc://events", 2, 2),
        ("inproc://kv:events", "inproc://kv:replay", 2, 2),
        ("inproc://kv events", "inproc://kv replay", 1, 1),
        ("ipc:///tmp/vllm-events-pub", "ipc:///tmp/vllm-events-replay", 1, 1),
    ],
)
def test_accepts_non_colliding_event_publisher_endpoints(
    config_cls,
    endpoint: str,
    replay_endpoint: str | None,
    dp_size: int,
    dp_local: int,
):
    toggle = (
        {"enable_kv_cache_events": True}
        if config_cls is KVEventsConfig
        else {"enable_ec_cache_events": True}
    )
    cfg = config_cls(**toggle, endpoint=endpoint, replay_endpoint=replay_endpoint)
    parallel = ParallelConfig(
        data_parallel_size=dp_size, data_parallel_size_local=dp_local
    )
    cfg.verify_with_parallel_config(parallel)


@pytest.mark.parametrize(
    ("endpoint", "replay_endpoint", "dp_size", "dp_local"),
    [
        ("tcp://*:65535", None, 2, 2),
        ("tcp://*:65535", "tcp://*:5557", 2, 2),
        ("tcp://*:5557", "tcp://*:65535", 2, 2),
        ("tcp://*:65534", "tcp://*:5557", 3, 3),
    ],
)
def test_rejects_tcp_port_overflow_across_dp_ranks(
    endpoint: str,
    replay_endpoint: str | None,
    dp_size: int,
    dp_local: int,
):
    cfg = KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint=endpoint,
        replay_endpoint=replay_endpoint,
    )
    parallel = ParallelConfig(
        data_parallel_size=dp_size, data_parallel_size_local=dp_local
    )
    with pytest.raises(ValueError, match="overflows TCP port 65535"):
        cfg.verify_with_parallel_config(parallel)


def test_high_port_collision_does_not_suggest_overflowing_replay_port():
    cfg = KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint="tcp://*:65533",
        replay_endpoint="tcp://*:65534",
    )
    parallel = ParallelConfig(data_parallel_size=2, data_parallel_size_local=2)
    with pytest.raises(ValueError, match="collide") as exc_info:
        cfg.verify_with_parallel_config(parallel)
    assert "65535" not in str(exc_info.value)


def test_rejects_ipc_endpoints_when_data_parallel_size_gt_1():
    parallel = ParallelConfig(data_parallel_size=2, data_parallel_size_local=2)
    with pytest.raises(ValueError, match="does not support ipc://"):
        KVEventsConfig(
            enable_kv_cache_events=True,
            endpoint="ipc:///tmp/vllm-events-pub",
            replay_endpoint="ipc:///tmp/vllm-events-replay",
        ).verify_with_parallel_config(parallel)


def test_offline_spmd_parallel_config_uses_local_rank_bound():
    # Offline SPMD sets data_parallel_rank_local>=1 while leaving
    # data_parallel_size_local at its default of 1.
    spmd_rank1 = ParallelConfig(
        data_parallel_size=2,
        data_parallel_size_local=1,
        data_parallel_rank=1,
        data_parallel_rank_local=1,
        is_moe_model=True,
    )
    with pytest.raises(ValueError, match="collide"):
        KVEventsConfig(
            enable_kv_cache_events=True,
            endpoint="tcp://*:5557",
            replay_endpoint="tcp://*:5558",
        ).verify_with_parallel_config(spmd_rank1)
    KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint="tcp://*:5557",
        replay_endpoint="tcp://*:5559",
    ).verify_with_parallel_config(spmd_rank1)

    # Unset VLLM_DP_RANK_LOCAL=-1 sentinel must not inflate local_dp_size.
    sentinel_local = ParallelConfig(
        data_parallel_size=2,
        data_parallel_size_local=1,
        data_parallel_rank=0,
        data_parallel_rank_local=-1,
        is_moe_model=True,
    )
    KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint="tcp://*:5557",
        replay_endpoint="tcp://*:5558",
    ).verify_with_parallel_config(sentinel_local)


def test_skips_validation_when_events_disabled_or_null_publisher():
    parallel = ParallelConfig(data_parallel_size=2, data_parallel_size_local=2)
    # Disabled toggle (defaults to null publisher).
    KVEventsConfig(
        enable_kv_cache_events=False,
        endpoint="tcp://*:5557",
        replay_endpoint="tcp://*:5558",
    ).verify_with_parallel_config(parallel)
    # Explicit null publisher even with toggle enabled.
    KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="null",
        endpoint="tcp://*:5557",
        replay_endpoint="tcp://*:5558",
    ).verify_with_parallel_config(parallel)
    ECEventsConfig(
        enable_ec_cache_events=False,
        endpoint="tcp://*:6558",
        replay_endpoint="tcp://*:6559",
    ).verify_with_parallel_config(parallel)


def test_vllm_config_fails_fast_on_colliding_kv_and_ec_event_ports():
    parallel = ParallelConfig(data_parallel_size=2, data_parallel_size_local=2)
    device = DeviceConfig(device="cpu")
    with pytest.raises(ValueError, match="replay_endpoint port >= 5559"):
        VllmConfig(
            device_config=device,
            parallel_config=parallel,
            kv_events_config=KVEventsConfig(
                enable_kv_cache_events=True,
                endpoint="tcp://*:5557",
                replay_endpoint="tcp://*:5558",
            ),
        )
    with pytest.raises(ValueError, match="replay_endpoint port >= 6560"):
        VllmConfig(
            device_config=device,
            parallel_config=parallel,
            ec_events_config=ECEventsConfig(
                enable_ec_cache_events=True,
                endpoint="tcp://*:6558",
                replay_endpoint="tcp://*:6559",
            ),
        )


def test_multi_port_external_lb_supervisor_validates_event_ports():
    def _make_args(**overrides) -> argparse.Namespace:
        defaults = dict(
            grpc=False,
            uds=None,
            ssl_keyfile=None,
            ssl_certfile=None,
            api_server_count=1,
            data_parallel_rank=None,
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            data_parallel_size=4,
            data_parallel_size_local=4,
            data_parallel_start_rank=0,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            numa_bind_nodes=None,
            numa_bind_cpus=None,
            port=8000,
            data_parallel_supervisor_port=9000,
            kv_events_config=None,
            ec_events_config=None,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    with pytest.raises(ValueError, match="collide"):
        validate_multi_port_external_lb_args(
            _make_args(
                kv_events_config=KVEventsConfig(
                    enable_kv_cache_events=True,
                    endpoint="tcp://*:5557",
                    replay_endpoint="tcp://*:5558",
                )
            )
        )

    with pytest.raises(ValueError, match="collide"):
        validate_multi_port_external_lb_args(
            _make_args(
                ec_events_config={
                    "enable_ec_cache_events": True,
                    "endpoint": "tcp://*:6558",
                    "replay_endpoint": "tcp://*:6560",
                }
            )
        )

    validate_multi_port_external_lb_args(
        _make_args(
            kv_events_config=KVEventsConfig(
                enable_kv_cache_events=True,
                endpoint="tcp://*:5557",
                replay_endpoint="tcp://*:5561",
            ),
            ec_events_config=ECEventsConfig(
                enable_ec_cache_events=True,
                endpoint="tcp://*:6558",
                replay_endpoint="tcp://*:6562",
            ),
        )
    )


def test_colliding_ports_fail_in_real_zmq_while_validated_gap_binds():
    """Confirm the rejected gap=1 config hits ZMQError and gap=dp_size binds."""
    base = _find_contiguous_free_ports(8)
    good_base = base + 4
    parallel = ParallelConfig(data_parallel_size=2, data_parallel_size_local=2)

    bad_cfg = KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint=f"tcp://*:{base}",
        replay_endpoint=f"tcp://*:{base + 1}",
    )
    with pytest.raises(ValueError, match="collide"):
        bad_cfg.verify_with_parallel_config(parallel)

    # Confirm the exact ZMQ bind collision on rank 1 without config guard.
    pub0 = EventPublisherFactory.create(bad_cfg, data_parallel_rank=0)
    try:
        with pytest.raises(ZMQError):
            EventPublisherFactory.create(bad_cfg, data_parallel_rank=1)
    finally:
        pub0.shutdown()

    # Validated gap == dp_size binds both ranks cleanly on a fresh port block.
    good_cfg = KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint=f"tcp://*:{good_base}",
        replay_endpoint=f"tcp://*:{good_base + 2}",
    )
    good_cfg.verify_with_parallel_config(parallel)
    pubs = []
    try:
        for rank in (0, 1):
            pubs.append(EventPublisherFactory.create(good_cfg, data_parallel_rank=rank))
        assert pubs[0].get_publisher_config().endpoint == f"tcp://*:{good_base}"
        assert (
            pubs[0].get_publisher_config().replay_endpoint == f"tcp://*:{good_base + 2}"
        )
        assert pubs[1].get_publisher_config().endpoint == f"tcp://*:{good_base + 1}"
        assert (
            pubs[1].get_publisher_config().replay_endpoint == f"tcp://*:{good_base + 3}"
        )
    finally:
        for pub in pubs:
            pub.shutdown()
