# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer pod hosts from the serve config when the router sends none."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.moriio import moriio_common
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    MoRIIOConfig,
    MoRIIOMode,
    fill_remote_pod_from_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    MoRIIOConnectorScheduler,
)

from ..utils import create_request
from .test_moriio_hma_scheduler import _attn_group, _gate_vllm_config

pytestmark = pytest.mark.cpu_test

_EXTRA = {"remote_hosts": ["10.0.0.1", "10.0.0.2"], "remote_dp_size_local": 8}


@pytest.mark.parametrize(
    ("params", "is_producer", "leader"),
    [
        ({"remote_dp_rank": 3, "remote_dp_size": 16}, False, True),
        ({"remote_dp_size": 16}, False, None),
        ({"remote_dp_size": 1}, False, True),
        ({"remote_dp_rank": 3}, True, None),
        ({"remote_dp_rank": 3, "is_request_leader": False}, False, False),
    ],
    ids=["pinned", "unpinned", "single-rank-peer", "producer", "preset"],
)
def test_fill_marks_the_leader_only_when_unambiguous(params, is_producer, leader):
    fill_remote_pod_from_config(params, _EXTRA, is_producer)
    assert params["remote_hosts"] == _EXTRA["remote_hosts"]
    assert params["remote_dp_size_local"] == 8
    assert params.get("is_request_leader") == leader


def test_router_hosts_win_over_serve_config():
    params = {"remote_hosts": ["10.9.9.9"], "remote_dp_rank": 3}
    fill_remote_pod_from_config(params, _EXTRA, is_producer=False)
    assert params == {"remote_hosts": ["10.9.9.9"], "remote_dp_rank": 3}


@pytest.mark.parametrize("finished_before_alloc", [True, False])
@pytest.mark.parametrize(
    ("dp_rank", "host", "port"), [(3, "10.0.0.1", 7006), (9, "10.0.0.2", 7002)]
)
def test_release_reaches_the_peer_pod(finished_before_alloc, dp_rank, host, port):
    """The router sent only the master's address; global DP rank 9 is local
    rank 1 on the second pod. Either path releases every prefill TP rank."""
    scheduler = MoRIIOConnectorScheduler.__new__(MoRIIOConnectorScheduler)
    scheduler.mode = MoRIIOMode.WRITE
    scheduler.is_producer = False
    scheduler.kv_transfer_config = SimpleNamespace(kv_connector_extra_config=_EXTRA)
    scheduler.tp_size = 2
    scheduler._has_mamba = False
    scheduler._is_kv_master = False
    scheduler._reqs_need_recv = {}
    scheduler._write_recvs_in_flight = {}
    scheduler.transfer_id_to_request_id = {}
    scheduler.request_id_to_transfer_id = {}
    released = []
    scheduler._send_transfer_release = lambda transfer_id, host, port: (  # type: ignore[method-assign]
        released.append((transfer_id, host, port))
    )
    request = create_request(request_id=7, do_remote_prefill=True)
    request.kv_transfer_params = {
        "do_remote_prefill": True,
        "transfer_id": "xfer-7",
        "remote_dp_rank": dp_rank,
        "remote_dp_size": 16,
        "remote_host": "10.0.0.1",
        "remote_notify_port": 7000,
    }

    if finished_before_alloc:
        scheduler.request_finished(request, block_ids=[])
    else:
        # A full local prefix hit leaves nothing to write, so the leader releases.
        scheduler.update_state_after_alloc(request, MagicMock(), 0)

    assert released == [("xfer-7", host, port), ("xfer-7", host, port + 1)]


def _per_rank_engine(
    dp_rank: int,
    dp_size_local: int,
    engine_dp_size_local: int = 1,
    pp_rank: int = 0,
    pp_size: int = 1,
) -> MoRIIOConfig:
    """One rank of a DP16 deployment with 8 ranks per pod, run by
    --data-parallel-multi-port-external-lb as an engine of its own."""
    vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "host_ip": f"10.0.0.{dp_rank // 8 + 1}",
                "http_port": 8000,
                "handshake_port": 6301,
                "notify_port": 7000,
                "dp_size_local": dp_size_local,
            }
        ),
        parallel_config=SimpleNamespace(
            data_parallel_rank=dp_rank,
            data_parallel_size=16,
            data_parallel_size_local=engine_dp_size_local,
            pipeline_parallel_size=pp_size,
        ),
    )
    with patch.multiple(
        moriio_common,
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_pipeline_model_parallel_rank=lambda: pp_rank,
    ):
        return MoRIIOConfig.from_vllm_config(vllm_config)


def test_per_rank_engines_bind_where_peers_dial():
    """Every rank must bind the notify port that the decode dials for it when
    the prefill advertises remote_dp_size_local=8."""
    released = []
    scheduler = SimpleNamespace(
        tp_size=1,
        _send_transfer_release=lambda transfer_id, host, port: released.append(
            (host, port)
        ),
    )
    bound = []
    for rank in range(16):
        config = _per_rank_engine(rank, dp_size_local=8)
        bound.append((config.local_ip, config.notify_port))
        MoRIIOConnectorScheduler._release_write_prefill_blocks(
            scheduler,  # type: ignore[arg-type]
            f"req-{rank}",
            {
                "transfer_id": f"xfer-{rank}",
                "remote_dp_rank": rank,
                "remote_dp_size_local": 8,
                "remote_hosts": ["10.0.0.1", "10.0.0.2"],
                "remote_host": "10.0.0.1",
                "remote_notify_port": 7000,
            },
        )

    assert len(set(bound)) == 16
    assert released == bound


def test_per_rank_pipeline_stages_bind_distinct_ports():
    stages = {
        (rank, pp_rank): _per_rank_engine(rank, 8, pp_rank=pp_rank, pp_size=2)
        for rank in range(8)
        for pp_rank in range(2)
    }
    assert len({config.notify_port for config in stages.values()}) == 16
    for rank in range(8):
        assert stages[rank, 0].later_stage_notify_ports() == [
            stages[rank, 1].notify_port
        ]


@pytest.mark.parametrize(("dp_size_local", "engine_dp_size_local"), [(6, 1), (8, 8)])
def test_dp_size_local_needs_one_rank_per_engine_and_whole_pods(
    dp_size_local, engine_dp_size_local
):
    with pytest.raises(ValueError, match="dp_size_local"):
        _per_rank_engine(9, dp_size_local, engine_dp_size_local)


@pytest.mark.parametrize(("dp_rank", "notifies"), [(3, True), (11, False)])
def test_unpinned_notify_comes_from_first_pod_ranks(dp_rank, notifies):
    """Without a router leader pin, a per-rank engine notifies exactly when the
    same rank of a shared-port pod would: only on the first pod."""
    vllm_config = _gate_vllm_config(read_mode=False)
    vllm_config.kv_transfer_config.kv_connector_extra_config["dp_size_local"] = 8
    vllm_config.parallel_config.data_parallel_rank = dp_rank
    vllm_config.parallel_config.data_parallel_size = 16
    kv_cache_config = SimpleNamespace(kv_cache_groups=[_attn_group()])
    kv_cache_config.transfer_groups = tuple(kv_cache_config.kv_cache_groups)
    scheduler = MoRIIOConnectorScheduler(vllm_config, "engine", kv_cache_config)
    released = []
    scheduler._send_transfer_release = lambda transfer_id, host, port: (  # type: ignore[method-assign]
        released.append(port)
    )
    request = create_request(request_id=7, do_remote_prefill=True)
    request.kv_transfer_params = {
        "do_remote_prefill": True,
        "transfer_id": "xfer-7",
        "remote_dp_rank": 3,
        "remote_dp_size": 16,
        "remote_host": "10.0.0.1",
        "remote_notify_port": 7000,
    }

    scheduler.update_state_after_alloc(request, MagicMock(), 0)

    assert bool(released) == notifies
