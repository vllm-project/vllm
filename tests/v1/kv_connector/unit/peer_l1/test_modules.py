# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import PeerL1Config
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.connector import (
    PeerL1Connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import TensorGeometry
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import (
    Run,
    cache_geometry,
    expand_geometry,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout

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
    ],
)
def test_peer_options_reject_invalid_settings(options, message):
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


@pytest.mark.parametrize("block_first", [True, False])
def test_group_byte_regions_exclude_overlaid_group_padding(block_first):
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
    geometry = cache_geometry(cache, layout)
    assert expand_geometry(geometry, layout, 8, page * 24) == (
        (Run(0, 0, 0, block_stride, page), Run(1, 0, layer_stride, block_stride, page)),
        (Run(0, 0, 0, block_stride, page),),
    )
    with pytest.raises(ValueError, match="backing allocation"):
        expand_geometry(geometry, layout, 8, page)
    with pytest.raises(ValueError, match="layer ordinals must be dense and unique"):
        expand_geometry(((geometry[0][0], geometry[0][0]),), layout, 8, page * 24)


def test_advertised_runs_must_cover_the_page():
    tensor = TensorGeometry((0,), 0, 8, 4, ((0, 1), (2, 1)), page_bytes=3)
    with pytest.raises(ValueError, match="runs do not cover the page"):
        expand_geometry(((tensor,),), KVCacheLayout.BLHNC, 2, 8)
