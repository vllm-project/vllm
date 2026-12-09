# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from dataclasses import replace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import KVEventsConfig, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import (
    PeerL1Config,
    kv_events_endpoint,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.connector import (
    PeerL1Connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import (
    RangePlan,
    Run,
    expand_geometry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
    memory_descriptor,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "role,enabled",
    [("full", None), ("decode", False), ("full", True), ("decode", True)],
)
def test_peer_replay_opt_in_is_accepted_for_readers_and_decode_owners(role, enabled):
    options = {"role": role}
    if enabled is not None:
        options["rebuild_sliding_window"] = enabled
    config = KVTransferConfig(
        kv_connector="PeerL1Connector",
        kv_role="kv_both",
        kv_connector_extra_config=options,
    )
    assert PeerL1Config.from_options(options).role == role
    assert PeerL1Connector.requests_sliding_window_replay(config) is (enabled is True)


@pytest.mark.parametrize(
    "options,message",
    [
        (
            {"rebuild_sliding_window": "false"},
            "rebuild_sliding_window must be a JSON boolean",
        ),
        (
            {"rebuild_sliding_window": 1},
            "rebuild_sliding_window must be a JSON boolean",
        ),
        ({"role": "unknown"}, "role must be full or decode"),
        (
            {"role": "decode", "protected_cap_blocks": -1},
            "protected_cap_blocks must be nonnegative",
        ),
        ({"unexpected": 1}, "does not support the following options: unexpected"),
        (
            {"shared_secret": "plain-text-secret"},
            "does not support the following options: shared_secret",
        ),
        ({"read_timeout_s": 0}, "read_timeout_s must be finite and positive"),
        (
            {"read_timeout_s": float("inf")},
            "read_timeout_s must be finite and positive",
        ),
        ({"rdma_transport": "missing"}, "rdma_transport='missing' is unknown"),
        (
            {
                "instance_id": "instance",
                "kv_compatibility_id": "geometry",
                "control_host": "127.0.0.1",
                "control_port": 28500,
            },
            "control_host requires shared_secret_env",
        ),
        (
            {
                "instance_id": "instance",
                "kv_compatibility_id": "geometry",
                "control_host": "2001:db8::1",
                "control_port": 28500,
                "shared_secret_env": "PEER_L1_TEST_SECRET",
            },
            "control_host must be IPv4",
        ),
    ],
    ids=[
        None,
        None,
        None,
        None,
        "options4-does not support the following options: unexpected",
        "options5-does not support the following options: shared_secret",
        "options6-read_timeout_s must be finite and positive",
        "options7-read_timeout_s must be finite and positive",
        "options8-rdma_transport='missing' is unknown",
        "options9-control_host requires shared_secret_env",
        "ipv6-control-host",
    ],
)
def test_peer_options_reject_invalid_settings(options, message, monkeypatch):
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "deployment secret")
    with pytest.raises(ValueError, match=message):
        PeerL1Config.from_options(options)
    if "rebuild_sliding_window" in options:
        config = KVTransferConfig(
            kv_connector="PeerL1Connector",
            kv_role="kv_both",
            kv_connector_extra_config=options,
        )
        with pytest.raises(ValueError, match=message):
            PeerL1Connector.requests_sliding_window_replay(config)


def test_control_ports_are_consecutive_through_last_tcp_port(monkeypatch):
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "deployment secret")
    config = PeerL1Config.from_options(
        dict(
            instance_id="a",
            kv_compatibility_id="layout",
            control_host="127.0.0.1",
            control_port=65534,
            shared_secret_env="PEER_L1_TEST_SECRET",
        )
    )
    assert config.endpoint(1) == "tcp://127.0.0.1:65535"
    with pytest.raises(ValueError, match="control_port"):
        config.endpoint(2)


def test_peer_requires_a_dialable_kv_events_publisher(peer_config):
    config = peer_config.vllm_config
    config.parallel_config.data_parallel_index = 3
    config.kv_events_config = KVEventsConfig(enable_kv_cache_events=True)
    assert kv_events_endpoint(config, "") == "tcp://127.0.0.1:5560"
    for settings in (
        KVEventsConfig(),
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        KVEventsConfig(enable_kv_cache_events=True, endpoint="tcp://127.0.0.1:5557"),
        KVEventsConfig(enable_kv_cache_events=True, endpoint="tcp://*:0"),
    ):
        config.kv_events_config = settings
        with pytest.raises(ValueError, match="--kv-events-config"):
            kv_events_endpoint(config, "")


@pytest.mark.parametrize("block_first", [True, False])
def test_group_byte_regions_exclude_overlaid_group_padding(block_first, peer_config):
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    page = spec.page_size_bytes
    layer_stride, block_stride = (page, page * 3) if block_first else (page * 8, page)
    tensors = [
        KVCacheTensor(page * 24, ["a", "b"], layer_stride, block_stride),
        KVCacheTensor(page * 24, ["c"], layer_stride, block_stride),
    ]
    cache = KVCacheConfig(
        8,
        tensors,
        [new_kv_cache_group(["a", "b"], spec), new_kv_cache_group(["c"], spec)],
    )
    layout = KVCacheLayout.BLHNC if block_first else KVCacheLayout.LBNHC
    cache.kv_cache_layout = layout.name
    views = allocate_kv_cache(cache, torch.device("cpu"), layout)
    member = memory_descriptor(peer_config.vllm_config, cache, views)
    geometry = member.geometry
    assert expand_geometry(geometry, layout, 8, page * 24) == (
        (Run(0, 0, 0, block_stride, page), Run(1, 0, layer_stride, block_stride, page)),
        (Run(0, 0, 0, block_stride, page),),
    )
    with pytest.raises(ValueError, match="backing allocation"):
        expand_geometry(geometry, layout, 8, page)
    with pytest.raises(ValueError, match="byte ranges overlap"):
        expand_geometry(((geometry[0][0], geometry[0][0]),), layout, 8, page * 24)
    short = replace(member, geometry=(geometry[0], (((0, block_stride, page - 1),),)))
    with pytest.raises(ValueError, match="logical KV runs differ"):
        RangePlan.pair(short, member)
