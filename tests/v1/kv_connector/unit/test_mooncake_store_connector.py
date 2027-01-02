# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import zmq

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    circular_buffer_layer,
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.test_multi_connector import _lookahead_connector_config
from vllm import SamplingParams
from vllm.config import KVEventsConfig, set_current_vllm_config
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    connector as mooncake_store_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    protocol,
    scheduler,
    worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    ExternalCachedBlockPool,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    TailKeyBoundary,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import (
    MooncakeStoreConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import (
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import (
    as_single_stage,
    create_scheduler,
    create_vllm_config,
    kv_cache_views,
    set_mtp_config,
)


def _make_vllm_config():
    return create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
    )


@pytest.mark.parametrize(
    "extra_config",
    [
        {"store_tp_size": 4},
        {"enable_store_tp_lcm": True, "prefill_tp_sizes": [6, 4]},
        {"prefill_tp_sizes": [4, 2]},
        {"enable_store_tp_lcm": True, "prefill_tp_sizes": [4, 0]},
        None,
    ],
)
def test_store_tp_does_not_override_backend_kv_cache_layout(extra_config):
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )

    assert (
        mooncake_store_connector.MooncakeStoreConnector.get_required_kvcache_layout(
            vllm_config
        )
        is None
    )


def _make_kv_cache_config() -> KVCacheConfig:
    """Single-group full-attention KVCacheConfig — enough for the connector
    constructor's validate() pass."""
    spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=8192,
                layers=["layer0"],
                layer_stride=8192,
                block_stride=2048,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(["layer0"], spec)],
    )
    return as_single_stage(kv_cache_config)


def _make_qsa_hybrid_kv_cache_config(enable_prefix_caching: bool):
    full_spec = AttentionSpec(block_size=800, num_kv_heads=8, head_size=64, dtype=None)
    qsa_spec = circular_buffer_layer(
        block_size=8,
        num_kv_heads=1,
        head_size=64,
        head_size_v=0,
        dtype=torch.float16,
    )
    mamba_spec = mamba_layer(
        block_size=800,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=enable_prefix_caching,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["full"], full_spec),
            make_kv_cache_group(["qsa"], qsa_spec),
            make_kv_cache_group(["mamba"], mamba_spec),
        ],
    )
    return as_single_stage(kv_cache_config)


def test_validation_accepts_aligned_mamba_after_block_size_rewrite():
    vllm_config = _make_vllm_config()
    vllm_config.cache_config.block_size = 8

    mooncake_store_connector.MooncakeStoreConnector._validate_kv_cache_config(
        vllm_config, _make_qsa_hybrid_kv_cache_config(enable_prefix_caching=True)
    )


def test_validation_rejects_mamba_without_prefix_caching():
    vllm_config = _make_vllm_config()
    vllm_config.cache_config.block_size = 800

    with pytest.raises(ValueError, match="Mamba without prefix caching"):
        mooncake_store_connector.MooncakeStoreConnector._validate_kv_cache_config(
            vllm_config, _make_qsa_hybrid_kv_cache_config(enable_prefix_caching=False)
        )


def _make_mamba_no_prefix_caching_kv_cache_config(
    attention_block_size: int | None, mamba_block_size: int
) -> KVCacheConfig:
    groups = [
        make_kv_cache_group(
            ["mamba"],
            mamba_layer(
                block_size=mamba_block_size,
                shapes=((1, 1),),
                dtypes=(torch.float32,),
            ),
        )
    ]
    if attention_block_size is not None:
        # Kimi K3 layout without prefix caching: the LCM hash unit exceeds both
        # group block sizes, so no lookup coordinator can be built.
        groups.insert(
            0,
            make_kv_cache_group(
                ["attention"],
                AttentionSpec(
                    block_size=attention_block_size,
                    num_kv_heads=8,
                    head_size=64,
                    dtype=torch.float32,
                ),
            ),
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups
    )
    return as_single_stage(kv_cache_config)


def _make_role_vllm_config(kv_role: str, enable_lookup: bool, save_decode_cache: bool):
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role=kv_role,
        kv_connector_extra_config={
            "enable_lookup": enable_lookup,
            "save_decode_cache": save_decode_cache,
        },
    )
    vllm_config.cache_config.enable_prefix_caching = False
    return vllm_config


_MAMBA_NO_PREFIX_CACHING_LAYOUTS = pytest.mark.parametrize(
    "attention_block_size,mamba_block_size",
    [(None, 16), (1_048_576, 6_400)],
    ids=["mamba-only", "hybrid-no-prefix"],
)


@_MAMBA_NO_PREFIX_CACHING_LAYOUTS
@pytest.mark.parametrize(
    "kv_role,enable_lookup,save_decode_cache",
    [
        ("kv_consumer", True, False),
        ("kv_consumer", False, True),
        ("kv_producer", False, False),
        ("kv_both", False, False),
    ],
)
def test_scheduler_requires_prefix_caching_for_mamba_kv_transfer(
    kv_role, enable_lookup, save_decode_cache, attention_block_size, mamba_block_size
):
    vllm_config = _make_role_vllm_config(kv_role, enable_lookup, save_decode_cache)
    kv_cache_config = _make_mamba_no_prefix_caching_kv_cache_config(
        attention_block_size, mamba_block_size
    )

    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "scheduler.LookupKeyClient"
        ),
        pytest.raises(AssertionError, match="requires prefix caching for Mamba"),
    ):
        scheduler.MooncakeStoreScheduler(vllm_config, kv_cache_config)


@_MAMBA_NO_PREFIX_CACHING_LAYOUTS
def test_capacity_only_scheduler_allows_mamba_without_prefix_caching(
    attention_block_size, mamba_block_size
):
    """Capacity-only consumers transfer no KV, so Mamba needs no prefix caching."""
    vllm_config = _make_role_vllm_config(
        "kv_consumer", enable_lookup=False, save_decode_cache=False
    )
    kv_cache_config = _make_mamba_no_prefix_caching_kv_cache_config(
        attention_block_size, mamba_block_size
    )

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient"
    ) as mock_client:
        connector = KVConnectorFactory.create_connector(
            vllm_config,
            KVConnectorRole.SCHEDULER,
            kv_cache_config,
        )
        assert isinstance(connector, mooncake_store_connector.MooncakeStoreConnector)
        store_scheduler = connector.connector_scheduler
        assert store_scheduler is not None
        assert store_scheduler.get_num_new_matched_tokens(MagicMock(), 0) == (0, False)
        meta = store_scheduler.build_connector_meta(SchedulerOutput.make_empty())

    mock_client.return_value.lookup.assert_not_called()
    assert isinstance(meta, MooncakeStoreConnectorMetadata)
    assert meta.requests == []


def _make_block_stored(
    block_hash: bytes = b"hash", group_idx: int | None = None
) -> BlockStored:
    return BlockStored(
        block_hashes=[block_hash],
        parent_block_hash=None,
        token_ids=[1, 2, 3],
        block_size=16,
        lora_id=None,
        medium="cpu",
        lora_name=None,
        group_idx=group_idx,
    )


def test_scheduler_role_initializes_store_scheduler_only():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ) as mock_scheduler,
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )

    mock_scheduler.assert_called_once_with(vllm_config, kv_cache_config)
    mock_worker.assert_not_called()
    assert connector.connector_scheduler is mock_scheduler.return_value
    assert connector.connector_worker is None
    kv_cache_manager = MagicMock()

    connector.bind_kv_cache_manager(kv_cache_manager)
    assert isinstance(mock_scheduler.return_value, MagicMock)
    mock_scheduler.return_value.bind_kv_cache_manager.assert_called_once_with(
        kv_cache_manager
    )


def test_scheduler_reports_mooncake_cache_source():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ),
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )

    # Mooncake Store is an external cache service. Its internal memory and
    # local-storage policy is intentionally hidden behind that stable label.
    assert connector.get_external_cache_hit_sources(
        None,
        32,
    ) == {CacheHitSource.EXTERNAL_UNSPECIFIED: 32}


def test_worker_methods_delegate_to_store_worker():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()
    kv_caches = kv_cache_views(kv_cache_config, {"layer0": MagicMock()})
    metadata = MooncakeStoreConnectorMetadata(set(), set())
    finished_req_ids = {"req-1"}

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker_cls,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    worker = mock_worker_cls.return_value
    worker.get_finished.return_value = ({"req-1"}, {"req-2"})
    worker.get_block_ids_with_load_errors.return_value = {3, 4}
    connector.bind_connector_metadata(metadata)

    connector.register_kv_caches(kv_caches)
    connector.start_load_kv(MagicMock())
    connector.wait_for_save()
    result = connector.get_finished(finished_req_ids)
    invalid_block_ids = connector.get_block_ids_with_load_errors()

    worker.register_kv_caches.assert_called_once_with(kv_caches)
    worker.start_load_kv.assert_called_once_with(metadata)
    worker.wait_for_save.assert_called_once_with(metadata)
    worker.get_finished.assert_called_once_with(finished_req_ids, metadata)
    assert result == ({"req-1"}, {"req-2"})
    worker.get_block_ids_with_load_errors.assert_called_once_with()
    assert invalid_block_ids == {3, 4}


def test_get_transfer_results_delegates_to_store_worker():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()
    metadata = MooncakeStoreConnectorMetadata(set(), set())
    finished_req_ids = {"req-1"}

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker_cls,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    worker = mock_worker_cls.return_value
    transfer_results = KVConnectorTransferResults(
        finished_sending={"req-1"},
        finished_recving={"req-2"},
        failed_recving={"req-3"},
    )
    worker.get_transfer_results.return_value = transfer_results
    connector.bind_connector_metadata(metadata)

    result = connector.get_transfer_results(finished_req_ids)

    worker.get_transfer_results.assert_called_once_with(finished_req_ids, metadata)
    assert result is transfer_results

    # Polls between steps have no metadata.
    connector.clear_connector_metadata()
    assert connector.get_transfer_results(set()) is transfer_results
    worker.get_transfer_results.assert_called_with(set(), None)


def test_get_kv_connector_kv_cache_events_returns_none_when_disabled():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker_cls,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    mock_worker_cls.return_value.enable_kv_events = False
    assert connector.get_kv_connector_kv_cache_events() is None


def test_get_kv_connector_stats_delegates_to_worker():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()
    expected_stats = MooncakeStoreConnectorStats()
    expected_stats.record_operation("save_put", 0.01, 2, num_bytes=1024)

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker_cls,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    mock_worker_cls.return_value.get_kv_connector_stats.return_value = expected_stats
    stats = connector.get_kv_connector_stats()

    assert stats is expected_stats
    mock_worker_cls.return_value.get_kv_connector_stats.assert_called_once_with()


def test_build_kv_connector_stats_reconstructs_mooncake_stats():
    stats = mooncake_store_connector.MooncakeStoreConnector.build_kv_connector_stats(
        {
            "save_put": [
                {
                    "duration_seconds": 0.02,
                    "num_keys": 4,
                    "num_bytes": 2048,
                    "status": "ok",
                    "num_failed_keys": 0,
                }
            ]
        }
    )

    assert isinstance(stats, MooncakeStoreConnectorStats)
    assert stats.data["save_put"][0]["num_bytes"] == 2048


def test_get_kv_connector_kv_cache_events_wraps_worker_events():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()
    event = _make_block_stored()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker_cls,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    mock_worker_cls.return_value.get_kv_events.return_value = [event]
    mock_worker_cls.return_value.enable_kv_events = True
    mock_worker_cls.return_value.kv_send_thread = MagicMock()
    mock_worker_cls.return_value.group_tp_replication_factors = (1,)
    kv_events = connector.get_kv_connector_kv_cache_events()

    assert isinstance(kv_events, mooncake_store_connector.MooncakeStoreKVEvents)
    assert kv_events.get_number_of_workers() == 1
    assert kv_events.get_all_events() == [event]


def test_get_kv_connector_kv_cache_events_keeps_empty_worker_contribution():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker_cls,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    worker = mock_worker_cls.return_value
    worker.enable_kv_events = True
    worker.kv_send_thread = MagicMock()
    worker.group_tp_replication_factors = (2,)
    worker.get_kv_events.return_value = []

    kv_events = connector.get_kv_connector_kv_cache_events()

    assert isinstance(kv_events, mooncake_store_connector.MooncakeStoreKVEvents)
    assert kv_events.get_number_of_workers() == 1
    assert kv_events.get_all_events() == []


def _aggregate_store_events(
    worker_events: list[list[BlockStored]],
    replication_factors: tuple[int, ...],
) -> list[BlockStored]:
    combined = mooncake_store_connector.MooncakeStoreKVEvents(
        num_workers=1,
        group_tp_replication_factors=replication_factors,
    )
    combined.add_events(worker_events[0])
    for events in worker_events[1:]:
        combined.add_events(events)
        combined.increment_workers()
    combined.aggregate()
    return combined.get_all_events()


def test_gqa_store_events_follow_tp_replica_striping():
    block_a = _make_block_stored(b"a", group_idx=0)
    block_b = _make_block_stored(b"b", group_idx=0)

    events = _aggregate_store_events(
        [[block_a], [block_b], [block_a], [block_b]],
        replication_factors=(2,),
    )

    assert events == [block_a, block_b]


def test_mqa_store_events_require_one_replica():
    blocks = [_make_block_stored(bytes([index]), group_idx=0) for index in range(4)]

    events = _aggregate_store_events(
        [[block] for block in blocks],
        replication_factors=(4,),
    )

    assert events == blocks


def test_store_events_require_every_non_replicated_worker():
    complete = _make_block_stored(b"complete", group_idx=0)
    incomplete = _make_block_stored(b"incomplete", group_idx=0)

    events = _aggregate_store_events(
        [
            [complete, incomplete],
            [complete],
            [complete],
            [complete],
        ],
        replication_factors=(1,),
    )

    assert events == [complete]


def test_store_events_reject_incomplete_replica_coverage():
    complete = _make_block_stored(b"complete", group_idx=0)
    incomplete = _make_block_stored(b"incomplete", group_idx=0)

    events = _aggregate_store_events(
        [[complete, incomplete], [complete], [], []],
        replication_factors=(2,),
    )

    assert events == [complete]


def test_store_events_use_each_groups_replication_factor():
    full_attention = _make_block_stored(b"full", group_idx=0)
    replicated_attention = _make_block_stored(b"replicated", group_idx=1)

    events = _aggregate_store_events(
        [
            [full_attention, replicated_attention],
            [full_attention],
            [full_attention, replicated_attention],
            [full_attention],
        ],
        replication_factors=(1, 2),
    )

    assert events == [full_attention, replicated_attention]


def test_update_connector_output_and_take_events():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()
    event = _make_block_stored()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ),
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )

    kv_events = mooncake_store_connector.MooncakeStoreKVEvents(num_workers=1)
    kv_events.add_events([event])
    output = KVConnectorOutput(kv_cache_events=kv_events)
    connector.update_connector_output(output)

    assert connector._kv_cache_events is kv_events
    assert isinstance(connector.connector_scheduler, MagicMock)
    connector.connector_scheduler.update_connector_output.assert_called_once_with(
        output
    )
    assert list(connector.take_events()) == [event]
    assert connector._kv_cache_events is None


def test_store_events_persist_across_polls():
    connector = object.__new__(mooncake_store_connector.MooncakeStoreConnector)
    connector.connector_scheduler = MagicMock()
    connector._kv_cache_events = None
    complete = _make_block_stored(b"complete", group_idx=0)
    pending = _make_block_stored(b"pending", group_idx=0)

    def poll(worker_events: list[BlockStored]) -> list[BlockStored]:
        events = mooncake_store_connector.MooncakeStoreKVEvents(
            num_workers=4,
            group_tp_replication_factors=(2,),
        )
        events.add_events(worker_events)
        connector.update_connector_output(KVConnectorOutput(kv_cache_events=events))
        return list(connector.take_events())

    assert poll([complete, pending]) == []
    assert poll([complete]) == [complete]
    assert poll([pending, pending]) == [pending]
    assert connector._kv_cache_events is None


# ============================================================
# reset_cache() — RL hard-reset path via typed LookupKey protocol
# ============================================================


def test_reset_cache_scheduler_role_delegates_to_reset_store():
    """SCHEDULER role reset_cache() routes to scheduler.reset_store()."""
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ) as mock_scheduler_cls,
    ):
        conn = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )

    mock_scheduler_cls.return_value.reset_store.return_value = True
    assert conn.reset_cache() is True
    mock_scheduler_cls.return_value.reset_store.assert_called_once_with()


def test_reset_cache_scheduler_role_propagates_failure():
    """SCHEDULER role surfaces False when scheduler.reset_store() fails."""
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ) as mock_scheduler_cls,
    ):
        conn = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )

    mock_scheduler_cls.return_value.reset_store.return_value = False
    assert conn.reset_cache() is False


def test_reset_cache_worker_role_returns_none():
    """WORKER role reset_cache() is a no-op; reset is driven via ZMQ admin."""
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ),
    ):
        conn = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    assert conn.reset_cache() is None


def test_scheduler_reset_store_returns_client_reset_result():
    """MooncakeStoreScheduler.reset_store() returns LookupKeyClient.reset()."""
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "scheduler.LookupKeyClient"
        ) as mock_client_cls,
    ):
        sched = scheduler.MooncakeStoreScheduler(vllm_config, kv_cache_config)

    mock_client_cls.return_value.reset.return_value = True
    assert sched.reset_store() is True
    mock_client_cls.return_value.reset.assert_called_once_with()


def test_scheduler_reset_store_handles_rpc_exception():
    """Exceptions from the ZMQ reset RPC convert to False, not raise."""
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "scheduler.LookupKeyClient"
        ) as mock_client_cls,
    ):
        sched = scheduler.MooncakeStoreScheduler(vllm_config, kv_cache_config)

    mock_client_cls.return_value.reset.side_effect = RuntimeError("rpc timed out")
    assert sched.reset_store() is False


def test_lookup_key_client_lookup_prepends_typed_tag():
    """LookupKeyClient.lookup() puts LOOKUP_MSG tag at frame 0."""
    vllm_config = _make_vllm_config()

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "worker.make_zmq_socket"
    ) as mock_make_socket:
        client = worker.LookupKeyClient(vllm_config)

    fake_socket = mock_make_socket.return_value
    fake_socket.recv.return_value = (5).to_bytes(4, "big")

    # Blocking lookup (non_block defaults to False) runs on the executor and
    # returns the resolved hit length.
    result = client.lookup("req0", num_tokens=128, block_hashes=[])
    assert result is not None
    assert result.hit_length == 5

    sent_frames = fake_socket.send_multipart.call_args[0][0]
    assert sent_frames[0] == protocol.LOOKUP_MSG
    assert int.from_bytes(sent_frames[1], "big") == 128


def test_lookup_key_client_reset_uses_typed_protocol():
    """LookupKeyClient.reset() sends RESET_MSG and parses RESP_OK / RESP_ERR."""
    vllm_config = _make_vllm_config()

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "worker.make_zmq_socket"
    ) as mock_make_socket:
        client = worker.LookupKeyClient(vllm_config)

    fake_socket = mock_make_socket.return_value

    # ACK path: server returns RESP_OK -> client returns True.
    fake_socket.recv.return_value = protocol.RESP_OK
    assert client.reset() is True
    assert fake_socket.send_multipart.call_args[0][0] == (protocol.RESET_MSG,)

    # NACK path: server returns RESP_ERR -> client returns False.
    fake_socket.recv.return_value = protocol.RESP_ERR
    assert client.reset() is False


def _poll_lookup(client, req_id, num_tokens=128, block_hashes=(), timeout=5.0):
    """Drive non-blocking lookup until the executor completes it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = client.lookup(req_id, num_tokens, list(block_hashes), non_block=True)
        if result is not None:
            return result.hit_length
        time.sleep(0.005)
    return None


def _gated_recv(gate: threading.Event, value: int):
    """Mock recv side-effect that blocks until `gate` is set, so the
    executor's lookup can be held pending deterministically."""

    def recv(flags: int = 0) -> bytes:
        gate.wait()
        return value.to_bytes(4, "big")

    return recv


def test_admission_lookup_retains_completed_result_until_scheduled():
    """A lookup started by on_new_request is reused, not consumed or
    submitted again, by the scheduler's probes."""
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"lookup_async": True, "lookup_prefetch_limit": 1},
    )
    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "worker.make_zmq_socket"
        ) as mock_make_socket,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, _make_kv_cache_config()
        )
    request = SimpleNamespace(
        request_id="req1",
        num_tokens=48,
        block_hashes=[b"h0", b"h1", b"h2"],
        skip_reading_external_kv=False,
    )
    mock_make_socket.return_value.recv.return_value = (32).to_bytes(4, "big")
    try:
        connector.on_new_request(request)
        sched = connector.connector_scheduler
        assert sched is not None
        future = sched.client._lookups[request.request_id].future
        assert future.result(timeout=5).hit_length == 32
        assert sched.load_specs == {}
        assert connector.get_num_new_matched_tokens(request, 16) == (16, True)
        assert sched.client._lookups[request.request_id].future is future
        assert mock_make_socket.return_value.send_multipart.call_count == 1
        assert connector.get_num_new_matched_tokens(request, 16) == (16, True)
        assert mock_make_socket.return_value.send_multipart.call_count == 1
        # Once allocated, a reschedule (e.g. after a failed load) looks up anew.
        connector.update_state_after_alloc(request, MagicMock(), 16)
        assert request.request_id not in sched.client._lookups
    finally:
        connector.shutdown()


@pytest.mark.parametrize("all_groups", [False, True])
def test_finished_request_cancels_queued_lookup_before_next_step(all_groups):
    """An aborted request's lookup queued behind a slow RPC must never run,
    even if the executor frees up before the next build_connector_meta."""
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"lookup_async": True},
    )
    with (
        set_current_vllm_config(vllm_config),
        patch.object(worker, "make_zmq_socket") as make_socket,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, _make_kv_cache_config()
        )
    sched = connector.connector_scheduler
    assert sched is not None
    client = sched.client
    sock = make_socket.return_value
    gate, started = threading.Event(), threading.Event()
    sock.send_multipart.side_effect = lambda *args, **kwargs: started.set()
    sock.recv.side_effect = _gated_recv(gate, 32)
    request = SimpleNamespace(request_id="dead")
    try:
        assert client.lookup("busy", 48, [], non_block=True) is None
        assert started.wait(5)
        assert client.lookup(request.request_id, 48, [], non_block=True) is None

        if all_groups:
            finished = connector.request_finished_all_groups(request, ([],))
        else:
            finished = connector.request_finished(request, [])
        assert finished == (False, None)

        gate.set()
        result = client.lookup("busy", 48, [])
        assert result is not None
        assert result.hit_length == 32
        client.executor.submit(lambda: None).result(timeout=5)
        assert sock.send_multipart.call_count == 1
        assert request.request_id not in client._lookups
    finally:
        gate.set()
        connector.shutdown()


def _make_lookup_client(extra_config=None):
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "worker.make_zmq_socket"
    ) as make_socket:
        client = worker.LookupKeyClient(vllm_config)
    return client, make_socket.return_value


@pytest.mark.parametrize("reply_ready", [True, False])
def test_lookup_waits_for_current_reply_after_stale_reply(reply_ready):
    client, sock = _make_lookup_client()
    # REQ_CORRELATE drops the stale reply in recv(), after POLLIN.
    sock.poll.side_effect = [zmq.POLLOUT, zmq.POLLIN, zmq.POLLIN if reply_ready else 0]
    sock.recv.side_effect = [zmq.Again(), (32).to_bytes(4, "big")]
    try:
        result = client.lookup("req", 48, [])
        assert result is not None
        assert result.hit_length == (32 if reply_ready else 0)
        assert sock.send_multipart.call_count == 1
    finally:
        client.close()


@pytest.mark.parametrize("limit", [None, 0, 1])
def test_lookup_prefetch_cap_bounds_in_flight_prefetches(limit):
    client, sock = _make_lookup_client(
        {} if limit is None else {"lookup_prefetch_limit": limit}
    )
    gate = threading.Event()
    sock.recv.side_effect = _gated_recv(gate, 32)
    try:
        assert client.prefetch("first", 48, []) == bool(limit)
        assert client.prefetch("second", 48, []) is False
        assert "second" not in client._lookups
        # Scheduler probes bypass the cap.
        assert client.lookup("next", 48, [], non_block=True) is None
        assert "next" in client._lookups
        if limit:
            gate.set()
            client._lookups["first"].future.result(timeout=5)
            deadline = time.monotonic() + 5.0
            while not client.prefetch("later", 48, []):
                assert time.monotonic() < deadline
                time.sleep(0.005)
            client._lookups["later"].future.result(timeout=5)
    finally:
        gate.set()
        client.close()


def _wait_completed(state: worker.LookupState) -> None:
    """result() returns before done callbacks run; wait for the TTL stamp."""
    state.future.result(timeout=5)
    for _ in range(1000):
        if state.completed_at is not None:
            return
        time.sleep(0.005)
    raise AssertionError("completion was never stamped")


@pytest.mark.parametrize("change", ["tokens", "hash", "expired", "cached_expired"])
def test_lookup_client_refreshes_changed_or_expired_query(monkeypatch, change):
    client, sock = _make_lookup_client({"lookup_prefetch_limit": 1})
    sock.recv.return_value = (32).to_bytes(4, "big")
    clock = [0.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    num_tokens, hashes = 48, [b"h0", b"h1", b"h2"]
    try:
        assert client.prefetch("req", num_tokens, hashes)
        state = client._lookups["req"]
        first = state.future
        _wait_completed(state)
        assert first.result().hit_length == 32
        if change == "expired":
            # Prefetched long before the scheduler's first probe.
            clock[0] = 3.0
        else:
            assert client.lookup("req", num_tokens, hashes, non_block=True) is not None
            if change == "tokens":
                num_tokens += 1
            elif change == "hash":
                hashes[-1] = b"different-tail"
            else:
                clock[0] = 3.0

        client.lookup("req", num_tokens, hashes, non_block=True)
        refreshed = client._lookups["req"].future
        assert refreshed is not first
        assert refreshed.result(timeout=5).hit_length == 32
        assert client.lookup("req", num_tokens, hashes, non_block=True).hit_length == 32
        assert sock.send_multipart.call_count == 2
    finally:
        client.close()


@pytest.mark.parametrize("prefetched", [False, True])
def test_pending_lookup_is_not_restarted_by_ttl(monkeypatch, prefetched):
    """A lookup still queued past the TTL is kept, not resubmitted behind
    the backlog it is waiting on."""
    # Keep the RPC deadline beyond the clock advance that expires the result TTL.
    client, sock = _make_lookup_client(
        {"lookup_prefetch_limit": 1, "lookup_timeout_s": 5.0}
    )
    gate = threading.Event()
    sock.recv.side_effect = _gated_recv(gate, 32)
    clock = [0.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    try:
        if prefetched:
            assert client.prefetch("req", 48, [])
        else:
            assert client.lookup("req", 48, [], non_block=True) is None
        first = client._lookups["req"].future
        clock[0] = 3.0
        assert client.lookup("req", 48, [], non_block=True) is None
        assert client._lookups["req"].future is first
        gate.set()
        assert first.result(timeout=5).hit_length == 32
        assert client.lookup("req", 48, [], non_block=True).hit_length == 32
        assert sock.send_multipart.call_count == 1
    finally:
        gate.set()
        client.close()


def test_prefetch_after_close_starts_nothing():
    client, _ = _make_lookup_client({"lookup_prefetch_limit": 1})
    client.close()
    assert client.prefetch("req", 48, []) is False
    assert client._lookups == {}
    assert client._prefetch_slots.acquire(blocking=False)


def test_reset_clears_cached_async_results():
    client, sock = _make_lookup_client()
    sock.recv.return_value = (32).to_bytes(4, "big")
    try:
        client.lookup("req", 48, [], non_block=True)
        assert client._lookups["req"].future.result(timeout=5).hit_length == 32
        sock.recv.return_value = protocol.RESP_OK
        assert client.reset() is True
        assert client._lookups == {}
    finally:
        client.close()


def test_lookup_key_client_non_block_lookup_async():
    """Non-blocking lookup defers to the executor: None first, hit once the
    Future resolves."""
    vllm_config = _make_vllm_config()

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "worker.make_zmq_socket"
    ) as mock_make_socket:
        client = worker.LookupKeyClient(vllm_config)

    fake_socket = mock_make_socket.return_value
    # Hold the executor's lookup pending until we release the gate.
    gate = threading.Event()
    fake_socket.recv.side_effect = _gated_recv(gate, 7)

    # First query submits the lookup and returns None while it is in flight.
    assert client.lookup("req1", 128, [], non_block=True) is None
    # Release the executor; a later poll returns the hit length.
    gate.set()
    assert _poll_lookup(client, "req1") == 7
    # Repeated reads reuse the completed result until expiry or discard.
    assert _poll_lookup(client, "req1") == 7
    assert fake_socket.send_multipart.call_count == 1
    client.close()


def test_lookup_key_client_discard_clears_state():
    """discard() drops a completed lookup Future so it is not served stale."""
    vllm_config = _make_vllm_config()

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "worker.make_zmq_socket"
    ) as mock_make_socket:
        client = worker.LookupKeyClient(vllm_config)

    fake_socket = mock_make_socket.return_value
    gate = threading.Event()
    fake_socket.recv.side_effect = _gated_recv(gate, 9)

    # Submit while gated so the call returns None and the Future stays in
    # the client once it resolves.
    assert client.lookup("req2", 128, [], non_block=True) is None
    gate.set()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if client._lookups["req2"].future.done():
            break
        time.sleep(0.005)
    # discard() drops the completed result before any lookup consumes it.
    client.discard("req2")
    assert "req2" not in client._lookups
    # A fresh query re-submits rather than returning a stale value: hold the
    # gate so the resubmitted lookup stays in flight.
    gate.clear()
    assert client.lookup("req2", 128, [], non_block=True) is None
    gate.set()  # release the executor so the worker thread can drain


def test_get_num_new_matched_tokens_async_defers_then_reports():
    """Async lookup returns (None, False) until ready, then the hit count."""
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"lookup_async": True},
    )
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "scheduler.LookupKeyClient"
        ) as mock_client_cls,
    ):
        sched = scheduler.MooncakeStoreScheduler(vllm_config, kv_cache_config)

    assert sched.lookup_async is True
    mock_client = mock_client_cls.return_value

    block_size = sched._block_size
    request = Request(
        "r1", list(range(4 * block_size)), SamplingParams(max_tokens=1), None
    )

    # Lookup not ready -> defer.
    mock_client.lookup.return_value = None
    assert sched.get_num_new_matched_tokens(request, 0) == (None, False)
    assert "r1" not in sched.load_specs

    # Lookup ready with a hit -> report need_to_allocate + async-load flag.
    hit = 3 * block_size
    boundary = TailKeyBoundary(group_id=0, num_tokens=4 * block_size)
    mock_client.lookup.return_value = MooncakeLookupResult(hit, (boundary,))
    need, load_async = sched.get_num_new_matched_tokens(request, 0)
    assert need == hit
    assert load_async == sched.load_async
    assert sched.load_specs["r1"].kvpool_cached_tokens == hit
    assert sched.load_specs["r1"].tail_key_boundaries == (boundary,)


def test_protocol_tags_are_distinct_and_non_empty():
    """Protocol tags must be unique and non-empty to avoid collision."""
    tags = {protocol.LOOKUP_MSG, protocol.RESET_MSG}
    assert len(tags) == 2
    for tag in tags:
        assert isinstance(tag, bytes)
        assert len(tag) > 0
    assert protocol.RESP_OK != protocol.RESP_ERR


def test_lookup_response_round_trip_preserves_tail_keys():
    result = MooncakeLookupResult(
        hit_length=20,
        tail_key_boundaries=(
            TailKeyBoundary(group_id=0, num_tokens=24),
            TailKeyBoundary(group_id=1, num_tokens=20),
        ),
    )

    assert protocol.decode_lookup_response(protocol.encode_lookup_response(result)) == (
        result
    )


def test_scheduler_reset_connector_cache_invokes_connector_reset():
    """Cascade test: Scheduler.reset_prefix_cache(reset_connector=True)
    cascades into MooncakeStoreConnector.reset_cache without dragging in
    the heavy KVCacheManager fixtures.
    """
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ) as mock_scheduler_cls,
    ):
        conn = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )

    mock_scheduler_cls.return_value.reset_store.return_value = True

    class _StubScheduler:
        def __init__(self, c):
            self.connector = c

        def reset_connector_cache(self):
            return self.connector.reset_cache() is not False

    sched = _StubScheduler(conn)
    assert sched.reset_connector_cache() is True
    mock_scheduler_cls.return_value.reset_store.assert_called_once_with()

    mock_scheduler_cls.return_value.reset_store.reset_mock()
    mock_scheduler_cls.return_value.reset_store.return_value = False
    assert sched.reset_connector_cache() is False


def test_reset_cache_scheduler_role_clears_local_state():
    """SCHEDULER reset_cache() must clear scheduler-side state that points
    at master keys we're about to wipe -- pending load_specs and
    accumulated _kv_cache_events both reference keys whose blobs are
    about to be remove_all'd, so reading them after reset would surface
    stale references to wiped keys.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
        LoadSpec,
    )

    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ) as mock_scheduler_cls,
    ):
        conn = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )

    # Seed both sentinel pieces of stale-reference state.
    sched_inst = mock_scheduler_cls.return_value
    sched_inst.load_specs = {
        "req-A": LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=128, can_load=True)
    }
    conn._kv_cache_events = mooncake_store_connector.MooncakeStoreKVEvents(
        num_workers=1
    )
    sched_inst.reset_store.return_value = True

    assert conn.reset_cache() is True

    # Both stale references must be cleared by the time reset_store is
    # invoked downstream (load_specs flushed dict, events nulled).
    assert sched_inst.load_specs == {}
    assert conn._kv_cache_events is None


def test_lookup_key_server_reset_drains_send_queue_before_remove_all():
    """LookupKeyServer RESET handler must drain the send thread's
    request_queue BEFORE calling store.remove_all -- otherwise stale
    puts that were already in flight when the caller paused generation
    can land on the master AFTER remove_all and silently repopulate it
    with KV hashed against the previous-policy weights.
    """
    # Exercise the handler logic directly with mocks for the send thread
    # and store. We assert (a) join() is called, (b) remove_all is called,
    # and (c) join() comes BEFORE remove_all in the call order. The full
    # LookupKeyServer is heavy (binds a real ZMQ REP socket), so we drive
    # just the dispatch branch here via a stub equivalent.
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        protocol,
    )

    call_order: list[str] = []

    fake_send_queue = MagicMock()
    fake_send_queue.join.side_effect = lambda: call_order.append("join")

    fake_store = MagicMock()
    fake_store.remove_all.side_effect = lambda force: call_order.append(
        f"remove_all(force={force})"
    )

    fake_send_thread = MagicMock()
    fake_send_thread.request_queue = fake_send_queue

    fake_store_worker = MagicMock()
    fake_store_worker.kv_send_thread = fake_send_thread
    fake_store_worker.store = fake_store

    fake_socket = MagicMock()
    sent: list[bytes] = []
    fake_socket.send.side_effect = lambda frame: sent.append(frame)

    # Mirror the body of LookupKeyServer.process_request RESET_MSG branch.
    # Keeping this inline (instead of importing the closure) keeps the
    # test independent of the live thread lifecycle.
    msg_type = protocol.RESET_MSG
    if msg_type == protocol.RESET_MSG:
        try:
            if fake_store_worker.kv_send_thread is not None:
                fake_store_worker.kv_send_thread.request_queue.join()
            fake_store_worker.store.remove_all(force=True)
            fake_socket.send(protocol.RESP_OK)
        except Exception:
            fake_socket.send(protocol.RESP_ERR)

    # Drain must happen before remove_all.
    assert call_order == ["join", "remove_all(force=True)"]
    # Worker reported success.
    assert sent == [protocol.RESP_OK]


def test_lookup_key_server_reset_skips_drain_when_no_send_thread():
    """When the worker has no send thread (e.g. consumer-only role
    configurations), the RESET handler must still call remove_all
    instead of dereferencing a None send thread.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        protocol,
    )

    call_order: list[str] = []
    fake_store = MagicMock()
    fake_store.remove_all.side_effect = lambda force: call_order.append("remove_all")

    fake_store_worker = MagicMock()
    fake_store_worker.kv_send_thread = None
    fake_store_worker.store = fake_store

    fake_socket = MagicMock()
    sent: list[bytes] = []
    fake_socket.send.side_effect = lambda frame: sent.append(frame)

    msg_type = protocol.RESET_MSG
    if msg_type == protocol.RESET_MSG:
        try:
            if fake_store_worker.kv_send_thread is not None:
                fake_store_worker.kv_send_thread.request_queue.join()
            fake_store_worker.store.remove_all(force=True)
            fake_socket.send(protocol.RESP_OK)
        except Exception:
            fake_socket.send(protocol.RESP_ERR)

    assert call_order == ["remove_all"]
    assert sent == [protocol.RESP_OK]


def test_shutdown_closes_worker_store():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker_cls,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    worker = mock_worker_cls.return_value
    connector.shutdown()

    worker.close.assert_called_once_with()


def test_del_invokes_shutdown_and_closes_store():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreWorker"
        ) as mock_worker_cls,
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

    worker = mock_worker_cls.return_value
    # __del__ is the GC backstop; it must route through shutdown() -> close().
    connector.__del__()

    worker.close.assert_called_once_with()


def test_shutdown_scheduler_role_is_noop():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()

    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ),
    ):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )

    # Scheduler role holds no store handle, so shutdown must be a safe no-op.
    assert connector.connector_worker is None
    connector.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("kv_role", "save_decode_cache"),
    [("kv_both", False), ("kv_both", True), ("kv_consumer", True)],
)
@pytest.mark.parametrize("in_flight_tokens", [0, 12])
def test_finish_during_prefill_saves_only_completed_kv(
    kv_role, save_decode_cache, in_flight_tokens
):
    """Known prompt hashes must not publish uncomputed or in-flight KV."""
    config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role=kv_role,
        kv_connector_extra_config={"save_decode_cache": save_decode_cache},
    )
    set_mtp_config(config)
    with patch.object(scheduler, "LookupKeyClient"):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            config, KVConnectorRole.SCHEDULER, _make_kv_cache_config()
        )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    kv_mgr: Any = SimpleNamespace(
        touch_block_ids=lambda ids: pool.touch([pool.blocks[bid] for bid in ids]),
        free_block_ids=lambda ids: pool.free_blocks(pool.blocks[bid] for bid in ids),
    )
    connector.bind_kv_cache_manager(kv_mgr)
    owned = pool.get_new_blocks(2)
    block_ids = ([b.block_id for b in owned],)
    init_none_hash(sha256)
    request = Request(
        "abort-prefill",
        list(range(64)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(16, sha256, 1),
    )
    connector.update_state_after_alloc(request, KVCacheBlocks((owned,)), 0)
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [
        NewRequestData.from_request(request, block_ids, request.prefill_token_ids)
    ]
    out.num_scheduled_tokens = {request.request_id: 20}
    out.total_num_scheduled_tokens = 20
    out.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id}, lambda _: block_ids, {}
    )
    metadata = connector.build_connector_meta(out)
    assert isinstance(metadata, MooncakeStoreConnectorMetadata)
    jobs = metadata.requests
    request.num_computed_tokens = 20

    if in_flight_tokens:
        out = SchedulerOutput.make_empty()
        cached = out.scheduled_cached_reqs
        cached.req_ids = [request.request_id]
        cached.new_block_ids = [None]
        cached.num_computed_tokens = [20]
        cached.num_output_tokens = [0]
        out.num_scheduled_tokens = {request.request_id: in_flight_tokens}
        out.total_num_scheduled_tokens = in_flight_tokens
        out.kv_connector_block_state = KVConnectorBlockState(
            {request.request_id}, lambda _: block_ids, {}
        )
        metadata = connector.build_connector_meta(out)
        assert isinstance(metadata, MooncakeStoreConnectorMetadata)
        jobs.extend(metadata.requests)
        request.num_computed_tokens += in_flight_tokens
        request.num_in_flight_tokens = in_flight_tokens

    request.status = RequestStatus.FINISHED_ABORTED
    connector.request_finished_all_groups(request, block_ids)
    pool.free_blocks(owned)
    out = SchedulerOutput.make_empty()
    out.finished_req_ids = {request.request_id}
    final = connector.build_connector_meta(out)
    # The producer already scheduled this prefix; the consumer has not.
    assert isinstance(final, MooncakeStoreConnectorMetadata)
    assert [m.token_len_chunk for m in final.requests] == (
        [16] if kv_role == "kv_consumer" else []
    )
    assert all(m.completed_token_len == 20 for m in final.requests)
    jobs.extend(final.requests)
    completed_saves: dict[int, int] = {}
    for job in jobs:
        assert job.store_job_id is not None
        completed_saves[job.store_job_id] = 1
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                completed_saves=completed_saves,
            ),
        )
    )
    assert [b.ref_cnt for b in owned] == [0, 0]
    empty_metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(empty_metadata, MooncakeStoreConnectorMetadata)
    assert empty_metadata.requests == []


@pytest.mark.cpu_test
@pytest.mark.parametrize("tail_first", [False, True])
@pytest.mark.parametrize("tail_completes_first", [False, True])
@pytest.mark.parametrize("stale_in_flight_tokens", [0, 2])
def test_finish_preserves_both_store_jobs_and_releases_their_own_blocks(
    tail_first, tail_completes_first, stale_in_flight_tokens
):
    """One request can finish with both a checkpoint and newly hashed KV."""
    config = _make_vllm_config()
    config.cache_config.prefix_match_unit = 4
    set_mtp_config(config)
    kv_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        cache_hit_alignment_tokens=4,
        kv_cache_groups=[
            make_kv_cache_group(
                ["attn"],
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["mamba"],
                mamba_layer(
                    block_size=16,
                    shapes=((1,),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )
    with patch.object(scheduler, "LookupKeyClient"):
        connector = mooncake_store_connector.MooncakeStoreConnector(
            config,
            KVConnectorRole.SCHEDULER,
            kv_config,
        )
    pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=4)
    kv_mgr: Any = SimpleNamespace(
        touch_block_ids=lambda ids: pool.touch([pool.blocks[bid] for bid in ids]),
        free_block_ids=lambda ids: pool.free_blocks(pool.blocks[bid] for bid in ids),
    )
    connector.bind_kv_cache_manager(kv_mgr)
    owned = pool.get_new_blocks(3)
    block_ids = ([b.block_id for b in owned[:2]], [owned[2].block_id])
    init_none_hash(sha256)
    request = Request(
        "finish",
        list(range(32)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(4, sha256, 1),
        resumable=bool(stale_in_flight_tokens),
    )
    connector.update_state_after_alloc(
        request,
        KVCacheBlocks((owned[:2], owned[2:])),
        0,
    )
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [
        NewRequestData.from_request(request, block_ids, request.prefill_token_ids)
    ]
    out.num_scheduled_tokens = {request.request_id: 32}
    out.total_num_scheduled_tokens = 32
    out.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id},
        lambda _: block_ids,
        {},
    )
    initial = connector.build_connector_meta(out)
    assert isinstance(initial, MooncakeStoreConnectorMetadata)
    assert len(initial.requests) == 1
    assert initial.requests[0].token_len_chunk == 16
    initial_job_id = initial.requests[0].store_job_id
    assert initial_job_id is not None
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                completed_saves={initial_job_id: 1},
            ),
        )
    )
    request.num_computed_tokens = 32
    request.append_output_token_ids(32)
    assert len(request.block_hashes) == 8
    # A streaming turn has already rolled back its stale in-flight work.
    request.num_in_flight_tokens = stale_in_flight_tokens
    request.num_stale_output_tokens = stale_in_flight_tokens

    def finish_tail():
        connector.register_finished_partial_tail(
            request,
            block_ids,
            [(1, owned[2].block_id, 28)],
        )

    if tail_first:
        finish_tail()
    connector.request_finished_all_groups(request, block_ids)
    if not tail_first:
        finish_tail()
    pool.free_blocks(owned)
    assert [b.ref_cnt for b in owned] == [1, 2, 1]

    out = SchedulerOutput.make_empty()
    out.finished_req_ids = {request.request_id}
    final = connector.build_connector_meta(out)
    assert isinstance(final, MooncakeStoreConnectorMetadata)
    assert sorted(m.token_len_chunk for m in final.requests) == [0, 32]
    assert len({m.store_job_id for m in final.requests}) == 2
    tail_job = next(m for m in final.requests if m.token_len_chunk == 0)
    full_job = next(m for m in final.requests if m.token_len_chunk == 32)
    first_job, second_job = (
        (tail_job, full_job) if tail_completes_first else (full_job, tail_job)
    )
    assert first_job.store_job_id is not None
    assert second_job.store_job_id is not None
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                completed_saves={first_job.store_job_id: 1},
            ),
        )
    )
    assert [b.ref_cnt for b in owned] == (
        [1, 1, 0] if tail_completes_first else [0, 1, 1]
    )
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                completed_saves={second_job.store_job_id: 1},
            ),
        )
    )
    assert [b.ref_cnt for b in owned] == [0, 0, 0]
    empty_metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(empty_metadata, MooncakeStoreConnectorMetadata)
    assert empty_metadata.requests == []


@pytest.mark.cpu_test
@pytest.mark.parametrize("all_supported", [False, True])
def test_store_uses_multi_connectors_final_hash_protocol(all_supported):
    num_lookahead = 2
    config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        disable_hybrid_kv_cache_manager=True,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_both",
                }
                if all_supported
                else _lookahead_connector_config(False),
            ]
        },
    )
    set_mtp_config(config, num_lookahead)
    kv_config = _make_kv_cache_config()
    with patch.object(scheduler, "LookupKeyClient"):
        connector = KVConnectorFactory.create_connector(
            config,
            KVConnectorRole.SCHEDULER,
            kv_config,
        )
    assert isinstance(connector, MultiConnector)
    store_connector = connector.sub_connectors[0]
    assert isinstance(store_connector, mooncake_store_connector.MooncakeStoreConnector)
    assert store_connector.connector_scheduler is not None
    coord = store_connector.connector_scheduler._store_coord
    assert coord is not None
    # An unsupported sibling only warns; the lookahead stays.
    assert coord.num_hash_lookahead_tokens == num_lookahead
    hashes = [bytes([i]) for i in range(4)]
    cached = ExternalCachedBlockPool(16, {(0, h) for h in hashes})
    _, hit = coord.find_longest_cache_hit(hashes, 64, cached)
    assert hit == 64
    assert coord.load_mask(hashes, hit) == ([True] * 4,)


@pytest.mark.cpu_test
def test_lookahead_hashed_prefix_is_retried_without_new_blocks():
    config = _make_role_vllm_config(
        "kv_both", enable_lookup=True, save_decode_cache=True
    )
    config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True, publisher="null"
    )
    config.scheduler_config.async_scheduling = False
    set_mtp_config(config)
    with patch.object(scheduler, "LookupKeyClient") as lookup:
        lookup.return_value.lookup.return_value = MooncakeLookupResult(0)
        engine_scheduler = create_scheduler(config, num_blocks=16)
    init_none_hash(sha256)
    request = Request(
        "lookahead",
        list(range(32)),
        SamplingParams(max_tokens=2),
        None,
        block_hasher=get_request_block_hasher(16, sha256, 1),
    )
    engine_scheduler.add_request(request)
    first = engine_scheduler.schedule()
    assert isinstance(first.kv_connector_metadata, MooncakeStoreConnectorMetadata)
    assert [m.token_len_chunk for m in first.kv_connector_metadata.requests] == [16]
    engine_scheduler.update_from_output(
        first,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[32]],
        ),
    )
    second = engine_scheduler.schedule()
    assert second.scheduled_cached_reqs.new_block_ids == [None]
    assert isinstance(second.kv_connector_metadata, MooncakeStoreConnectorMetadata)
    assert [m.token_len_chunk for m in second.kv_connector_metadata.requests] == [32]
    (meta,) = second.kv_connector_metadata.requests
    assert meta.num_hash_lookahead_tokens == 1
    assert meta.token_ids is not None
    assert meta.token_ids[-1] == 32


@pytest.mark.cpu_test
def test_reset_running_requests_resumes_in_reporting_step():
    with patch.object(scheduler, "LookupKeyClient") as lookup:
        lookup.return_value.lookup.return_value = MooncakeLookupResult(0)
        engine_scheduler = create_scheduler(_make_vllm_config(), num_blocks=64)
    init_none_hash(sha256)
    engine_scheduler.add_request(
        Request(
            "req-0",
            list(range(32)),
            SamplingParams(max_tokens=8),
            None,
            block_hasher=get_request_block_hasher(16, sha256, 1),
        )
    )
    engine_scheduler.schedule()
    # The in-flight save fails the reset, but only after the preemption.
    with pytest.raises(RuntimeError):
        engine_scheduler.reset_prefix_cache(reset_running_requests=True)

    resumed = engine_scheduler.schedule()
    assert resumed.preempted_req_ids == {"req-0"}
    assert isinstance(resumed.kv_connector_metadata, MooncakeStoreConnectorMetadata)
    (meta,) = resumed.kv_connector_metadata.requests
    assert meta.can_save


def _make_hybrid_swa_vllm_and_kv_config(
    *,
    kv_role: str = "kv_both",
    save_decode_cache: bool = True,
    enable_kv_events: bool = False,
    full_block_size: int = 64,
    swa_block_size: int = 4,
    sliding_window: int = 128,
    num_blocks: int = 1024,
) -> tuple:
    from tests.v1.kv_connector.unit.offloading_connector.utils import (
        sliding_window_layer,
    )

    config = _make_role_vllm_config(
        kv_role, enable_lookup=True, save_decode_cache=save_decode_cache
    )
    config.cache_config.block_size = full_block_size
    config.cache_config.prefix_match_unit = swa_block_size
    config.cache_config.enable_prefix_caching = True
    if enable_kv_events:
        config.kv_events_config = KVEventsConfig(
            enable_kv_cache_events=True, publisher="null"
        )
    full_spec = AttentionSpec(
        block_size=full_block_size, num_kv_heads=2, head_size=64, dtype=torch.float16
    )
    swa_spec = sliding_window_layer(
        block_size=swa_block_size,
        sliding_window=sliding_window,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
    )
    kv_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        cache_hit_alignment_tokens=swa_block_size,
        kv_cache_groups=[
            make_kv_cache_group(["full"], full_spec),
            make_kv_cache_group(["swa"], swa_spec),
        ],
    )
    return config, as_single_stage(kv_config)


def _bind_block_pool(
    connector: mooncake_store_connector.MooncakeStoreConnector,
    pool: BlockPool,
) -> None:
    kv_mgr: Any = SimpleNamespace(
        touch_block_ids=lambda ids: pool.touch([pool.blocks[bid] for bid in ids]),
        free_block_ids=lambda ids: pool.free_blocks(pool.blocks[bid] for bid in ids),
    )
    connector.bind_kv_cache_manager(kv_mgr)


def _make_connector_pair(
    config,
    kv_config: KVCacheConfig,
    store: MagicMock,
):
    """Build real scheduler & worker MooncakeStoreConnectors with fake store SDK."""
    import sys
    import types

    store.setup.return_value = 0
    fake_mooncake_store = types.SimpleNamespace(
        MooncakeDistributedStore=lambda: store,
        ReplicateConfig=MagicMock,
    )
    with (
        patch.object(scheduler, "LookupKeyClient"),
        patch.dict(sys.modules, {"mooncake.store": fake_mooncake_store}),
        patch.object(worker, "MooncakeStoreConfig") as mock_cfg,
        patch.object(worker, "LookupKeyServer"),
        patch.object(worker, "get_pp_group"),
        patch.object(worker, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(worker, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(worker, "get_pcp_group") as mock_pcp,
        patch.object(worker, "get_dcp_group") as mock_dcp,
        patch.object(worker, "get_ip", return_value="127.0.0.1"),
    ):
        sc = mock_cfg.load_from_config.return_value
        sc.metadata_server = ""
        sc.global_segment_size = 1 << 20
        sc.local_buffer_size = 1 << 20
        sc.protocol = "tcp"
        sc.device_name = ""
        sc.device_name_per_gpu = None
        sc.master_server_address = ""
        sc.mode = "embedded"
        sc.enable_offload = False
        sc.tenant_id = ""
        mock_pcp.return_value.world_size = 1
        mock_dcp.return_value.world_size = 1
        sched_conn = mooncake_store_connector.MooncakeStoreConnector(
            config, KVConnectorRole.SCHEDULER, kv_config
        )
        worker_conn = mooncake_store_connector.MooncakeStoreConnector(
            config, KVConnectorRole.WORKER, kv_config
        )
    return sched_conn, worker_conn


class _CountingRemoteSocket:
    def __init__(self, socket):
        self._socket = socket
        self.last_bytes = 0

    def send_multipart(self, buffers, *args, **kwargs):
        self.last_bytes = sum(len(b) for b in buffers)
        return self._socket.send_multipart(buffers, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._socket, name)


class _MessageQueueWire:
    """Loopback `MessageQueue` remote-reader pair measuring exact wire bytes."""

    def __init__(self) -> None:
        from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

        self._writer = MessageQueue(
            n_reader=1, n_local_reader=0, connect_ip="127.0.0.1"
        )
        self._reader = MessageQueue.create_from_handle(
            self._writer.export_handle(), rank=1
        )
        t = threading.Thread(target=self._reader.wait_until_ready, daemon=True)
        t.start()
        self._writer.wait_until_ready()
        t.join(timeout=5.0)
        assert not t.is_alive()
        self._counting = _CountingRemoteSocket(self._writer.remote_socket)
        self._writer.remote_socket = self._counting

    def roundtrip(
        self, meta: MooncakeStoreConnectorMetadata
    ) -> tuple[int, MooncakeStoreConnectorMetadata]:
        self._writer.enqueue(meta)
        return self._counting.last_bytes, self._reader.dequeue(timeout=5.0)

    def __enter__(self) -> "_MessageQueueWire":
        return self

    def __exit__(self, *args) -> None:
        self._reader.shutdown()


@pytest.fixture
def mq_wire():
    with _MessageQueueWire() as wire:
        yield wire


@pytest.mark.cpu_test
def test_decode_save_metadata_wire_size_stays_bounded(mq_wire: _MessageQueueWire):
    """Subsequent decode-boundary saves send only incremental hashes and
    block-table deltas rather than resending the full request history."""
    config, kv_config = _make_hybrid_swa_vllm_and_kv_config(
        full_block_size=64, swa_block_size=4, sliding_window=128, num_blocks=4096
    )
    sched_conn, worker_conn = _make_connector_pair(config, kv_config, MagicMock())
    pool = BlockPool(num_gpu_blocks=4096, enable_caching=True, hash_block_size=4)
    _bind_block_pool(sched_conn, pool)
    init_none_hash(sha256)

    prompt_len = 8192
    request = Request(
        "long-decode",
        list(range(prompt_len)),
        SamplingParams(max_tokens=256),
        None,
        block_hasher=get_request_block_hasher(4, sha256, 0),
    )
    # Full group: 128 blocks; SWA group (bs=4, window=128): 2016 NULLs + 32 live.
    full_blocks = pool.get_new_blocks(prompt_len // 64)
    swa_live = pool.get_new_blocks(32)
    full_ids = [b.block_id for b in full_blocks]
    swa_ids = [0] * (prompt_len // 4 - 32) + [b.block_id for b in swa_live]
    sched_conn.update_state_after_alloc(
        request, KVCacheBlocks((full_blocks, swa_live)), 0
    )

    out1 = SchedulerOutput.make_empty()
    out1.scheduled_new_reqs = [
        NewRequestData.from_request(
            request, (full_ids.copy(), swa_ids.copy()), request.prefill_token_ids
        )
    ]
    out1.num_scheduled_tokens = {request.request_id: prompt_len}
    out1.total_num_scheduled_tokens = prompt_len
    out1.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id}, lambda _: (full_ids, swa_ids), {}
    )
    meta1 = sched_conn.build_connector_meta(out1)
    assert isinstance(meta1, MooncakeStoreConnectorMetadata)
    wire1, recv1 = mq_wire.roundtrip(meta1)
    worker_conn.bind_connector_metadata(recv1)
    assert len(recv1.requests) == 1
    assert list(recv1.requests[0].block_hashes) == request.block_hashes
    assert recv1.requests[0].block_ids == (full_ids, swa_ids)

    # Advance decode by one 64-token save boundary; SWA retires 16 old blocks to NULL.
    request.num_computed_tokens = prompt_len
    request.append_output_token_ids(list(range(prompt_len, prompt_len + 64)))
    new_full = pool.get_new_blocks(1)
    new_swa = pool.get_new_blocks(16)
    next_full_ids = full_ids + [b.block_id for b in new_full]
    next_swa_ids = (
        [0] * (prompt_len // 4 - 16)
        + swa_ids[prompt_len // 4 - 16 :]
        + [b.block_id for b in new_swa]
    )
    out2 = SchedulerOutput.make_empty()
    out2.scheduled_cached_reqs.req_ids = [request.request_id]
    out2.scheduled_cached_reqs.new_block_ids = [
        ([b.block_id for b in new_full], [b.block_id for b in new_swa])
    ]
    out2.scheduled_cached_reqs.num_computed_tokens = [prompt_len]
    out2.scheduled_cached_reqs.num_output_tokens = [64]
    out2.num_scheduled_tokens = {request.request_id: 64}
    out2.total_num_scheduled_tokens = 64
    out2.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id}, lambda _: (next_full_ids, next_swa_ids), {}
    )
    meta2 = sched_conn.build_connector_meta(out2)
    assert isinstance(meta2, MooncakeStoreConnectorMetadata)
    wire2, recv2 = mq_wire.roundtrip(meta2)
    worker_conn.bind_connector_metadata(recv2)

    assert len(recv2.requests) == 1
    assert list(recv2.requests[0].block_hashes) == request.block_hashes
    assert recv2.requests[0].block_ids == (next_full_ids, next_swa_ids)
    # 16 new 32B hashes (~512B) + 17 block IDs (~100B) vs full 2064 hashes (~66 KiB).
    assert wire2 < 4096
    assert wire2 * 10 < wire1


@pytest.mark.cpu_test
def test_incremental_wire_metadata_handles_retry_swa_retirement_and_cow(
    mq_wire: _MessageQueueWire,
):
    """After a failed save, the next incremental update reconstructs the full
    hash prefix and current SWA/CoW block table so retry skips retired NULL
    blocks and reads the updated CoW block."""
    from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
        _make_store_sending_thread,
        _run_store_req,
    )

    config, kv_config = _make_hybrid_swa_vllm_and_kv_config(
        full_block_size=16,
        swa_block_size=4,
        sliding_window=16,
        enable_kv_events=True,
        num_blocks=256,
    )
    store = MagicMock()
    sched_conn, worker_conn = _make_connector_pair(config, kv_config, store)
    pool = BlockPool(num_gpu_blocks=256, enable_caching=True, hash_block_size=4)
    _bind_block_pool(sched_conn, pool)
    init_none_hash(sha256)

    request = Request(
        "retry-req",
        list(range(32)),
        SamplingParams(max_tokens=16),
        None,
        block_hasher=get_request_block_hasher(4, sha256, 0),
    )
    full_blocks = pool.get_new_blocks(2)
    swa_blocks = pool.get_new_blocks(8)
    full_ids_1 = [full_blocks[0].block_id]
    swa_ids_1 = [b.block_id for b in swa_blocks[:4]]
    sched_conn.update_state_after_alloc(
        request, KVCacheBlocks((full_blocks[:1], swa_blocks[:4])), 0
    )

    # Step 1: chunked prefill [0..16). Store PUT fails so worker _saved_offset stays 0.
    out1 = SchedulerOutput.make_empty()
    out1.scheduled_new_reqs = [
        NewRequestData.from_request(
            request, (full_ids_1.copy(), swa_ids_1.copy()), request.prefill_token_ids
        )
    ]
    out1.num_scheduled_tokens = {request.request_id: 16}
    out1.total_num_scheduled_tokens = 16
    out1.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id}, lambda _: (full_ids_1, swa_ids_1), {}
    )
    meta1 = sched_conn.build_connector_meta(out1)
    assert isinstance(meta1, MooncakeStoreConnectorMetadata)
    _, recv1 = mq_wire.roundtrip(meta1)
    worker_conn.bind_connector_metadata(recv1)
    # Chunked prefill only transmits hashes up to token_len_chunk (16 -> 4 hashes).
    assert len(recv1.requests[0].block_hashes) == 4

    # Step 2: chunked prefill [16..32); block 0 of full group replaced via CoW,
    # and SWA retires blocks 0..3 to NULL_BLOCK_ID.
    cow_full = pool.get_new_blocks(1)[0]
    full_ids_2 = [cow_full.block_id, full_blocks[1].block_id]
    swa_ids_2 = [0, 0, 0, 0] + [b.block_id for b in swa_blocks[4:]]
    out2 = SchedulerOutput.make_empty()
    out2.scheduled_cached_reqs.req_ids = [request.request_id]
    out2.scheduled_cached_reqs.new_block_ids = [
        ([full_blocks[1].block_id], [b.block_id for b in swa_blocks[4:]])
    ]
    out2.scheduled_cached_reqs.num_computed_tokens = [16]
    out2.scheduled_cached_reqs.num_output_tokens = [0]
    out2.num_scheduled_tokens = {request.request_id: 16}
    out2.total_num_scheduled_tokens = 16
    out2.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id}, lambda _: (full_ids_2, swa_ids_2), {}
    )
    meta2 = sched_conn.build_connector_meta(out2)
    assert isinstance(meta2, MooncakeStoreConnectorMetadata)
    _, recv2 = mq_wire.roundtrip(meta2)
    worker_conn.bind_connector_metadata(recv2)

    req2 = recv2.requests[0]
    assert list(req2.block_hashes) == request.block_hashes
    assert req2.block_ids == (full_ids_2, swa_ids_2)

    # Execute both steps on a real KVCacheStoreSendingThread: step 1 fails,
    # step 2 retries from offset 0 using the CoW full block and skipping SWA NULLs.
    w = worker_conn.connector_worker
    assert w is not None
    full_buf = torch.zeros(256, 256, dtype=torch.int8)
    swa_buf = torch.zeros(256, 256, dtype=torch.int8)
    for group_tensors, db in zip(([full_buf], [swa_buf]), w.token_dbs, strict=True):
        db.store_layout.register_kv_caches(
            group_tensors,
            256,
            layer_names=list(
                kv_config.kv_cache_groups[db.metadata.group_id].layer_names
            ),
        )
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    put_calls: list[tuple[list[str], list[list[int]]]] = []

    def fake_put(keys, addrs, sizes, *_args, **_kwargs):
        put_calls.append((list(keys), list(addrs)))
        if len(put_calls) == 1:
            return [-1] * len(keys)
        return [0] * len(keys)

    store.batch_put_from_multi_buffers.side_effect = fake_put
    send_thread = _make_store_sending_thread(
        store,
        coord=w.coord,
        token_databases=w.token_dbs,
        block_size=w.block_size,
        enable_kv_event=True,
    )
    _run_store_req(send_thread, recv1.requests[0])
    assert send_thread._saved_offset.get(request.request_id, 0) == 0
    _run_store_req(send_thread, req2)

    # Step 1 failed; step 2 emits partial-tail boundary puts plus positional retry.
    assert len(put_calls) == 3
    retry_keys, retry_addrs = put_calls[-1]
    full_base = full_buf.data_ptr()
    swa_base = swa_buf.data_ptr()
    # Full group retried block 0 using the CoW block_id (not the original block 0).
    assert [full_base + cow_full.block_id * 256] in retry_addrs
    assert [full_base + full_blocks[0].block_id * 256] not in retry_addrs
    # Retired SWA blocks 0..3 (NULL_BLOCK_ID) were skipped, never read from block 0.
    assert [swa_base] not in retry_addrs
    assert len(retry_keys) == 6  # 2 full blocks + 4 live SWA blocks
    from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

    events = send_thread.get_kv_events()
    # Second full block event still has the exact parent hash from chunk 1.
    full_block1_events = [
        e
        for e in events
        if e.group_idx == 0
        and e.block_hashes == [maybe_convert_block_hash(request.block_hashes[7])]
    ]
    assert len(full_block1_events) == 1
    assert full_block1_events[0].parent_block_hash == maybe_convert_block_hash(
        request.block_hashes[3]
    )


@pytest.mark.cpu_test
def test_incremental_wire_metadata_resets_and_evicts_on_lifecycle(
    mq_wire: _MessageQueueWire,
):
    """Preemption (including same-step re-admission) and hash truncation cleanly
    reset wire state; request finish decodes final handoffs and evicts state."""
    config = _make_role_vllm_config(
        "kv_both", enable_lookup=True, save_decode_cache=True
    )
    config.cache_config.block_size = 16
    config.cache_config.enable_prefix_caching = True
    kv_config = _make_kv_cache_config()
    kv_config.num_blocks = 128
    sched_conn, worker_conn = _make_connector_pair(config, kv_config, MagicMock())
    pool = BlockPool(num_gpu_blocks=128, enable_caching=True, hash_block_size=16)
    _bind_block_pool(sched_conn, pool)
    init_none_hash(sha256)

    request = Request(
        "lifecycle-req",
        list(range(32)),
        SamplingParams(max_tokens=32),
        None,
        block_hasher=get_request_block_hasher(16, sha256, 0),
    )
    b1 = pool.get_new_blocks(2)
    ids1 = [b.block_id for b in b1]
    sched_conn.update_state_after_alloc(request, KVCacheBlocks((b1,)), 0)

    out1 = SchedulerOutput.make_empty()
    out1.scheduled_new_reqs = [
        NewRequestData.from_request(request, (ids1,), request.prefill_token_ids)
    ]
    out1.num_scheduled_tokens = {request.request_id: 32}
    out1.total_num_scheduled_tokens = 32
    out1.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id}, lambda _: (ids1,), {}
    )
    _, recv1 = mq_wire.roundtrip(sched_conn.build_connector_meta(out1))
    worker_conn.bind_connector_metadata(recv1)
    assert list(recv1.requests[0].block_hashes) == request.block_hashes

    # Same-step preemption + re-admission with brand new block IDs.
    b2 = pool.get_new_blocks(2)
    ids2 = [b.block_id for b in b2]
    sched_conn.update_state_after_alloc(request, KVCacheBlocks((b2,)), 0)
    out2 = SchedulerOutput.make_empty()
    out2.preempted_req_ids = {request.request_id}
    out2.scheduled_new_reqs = [
        NewRequestData.from_request(request, (ids2,), request.prefill_token_ids)
    ]
    out2.num_scheduled_tokens = {request.request_id: 32}
    out2.total_num_scheduled_tokens = 32
    out2.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id}, lambda _: (ids2,), {}
    )
    meta2 = sched_conn.build_connector_meta(out2)
    assert isinstance(meta2, MooncakeStoreConnectorMetadata)
    assert meta2.requests[0].block_hashes_start == 0
    _, recv2 = mq_wire.roundtrip(meta2)
    worker_conn.bind_connector_metadata(recv2)
    assert list(recv2.requests[0].block_hashes) == request.block_hashes
    assert recv2.requests[0].block_ids == (ids2,)

    # Simulate hash truncation + replacement (e.g., streaming rollback), then advance.
    request.append_output_token_ids(list(range(32, 48)))
    request.block_hashes[:] = [bytes([i + 10]) * 32 for i in range(3)]
    b3 = pool.get_new_blocks(1)
    ids3 = ids2 + [b3[0].block_id]
    out3 = SchedulerOutput.make_empty()
    out3.scheduled_cached_reqs.req_ids = [request.request_id]
    out3.scheduled_cached_reqs.new_block_ids = [([b3[0].block_id],)]
    out3.scheduled_cached_reqs.num_computed_tokens = [32]
    out3.scheduled_cached_reqs.num_output_tokens = [16]
    out3.num_scheduled_tokens = {request.request_id: 16}
    out3.total_num_scheduled_tokens = 16
    out3.kv_connector_block_state = KVConnectorBlockState(
        {request.request_id}, lambda _: (ids3,), {}
    )
    meta3 = sched_conn.build_connector_meta(out3)
    assert isinstance(meta3, MooncakeStoreConnectorMetadata)
    assert meta3.requests[0].block_hashes_start == 0
    _, recv3 = mq_wire.roundtrip(meta3)
    worker_conn.bind_connector_metadata(recv3)
    assert list(recv3.requests[0].block_hashes) == request.block_hashes[:3]
    assert recv3.requests[0].block_ids == (ids3,)

    # Finish the request and verify both scheduler and worker evict wire state.
    out4 = SchedulerOutput.make_empty()
    out4.finished_req_ids = {request.request_id}
    meta4 = sched_conn.build_connector_meta(out4)
    assert isinstance(meta4, MooncakeStoreConnectorMetadata)
    assert meta4.evicted_req_ids == (request.request_id,)
    _, recv4 = mq_wire.roundtrip(meta4)
    worker_conn.bind_connector_metadata(recv4)
    assert sched_conn.connector_scheduler._wire_state == {}
    assert worker_conn.connector_worker._wire_state == {}


@pytest.mark.cpu_test
def test_load_reuses_wire_state_for_save_and_load_only_consumer_stays_stateless(
    mq_wire: _MessageQueueWire,
):
    """`kv_both` carries wire state from a load into subsequent saves, while a
    load-only `kv_consumer` slices hashes to the hit length without caching."""
    init_none_hash(sha256)

    # 1) kv_both: load 32 tokens of a 64-token prompt, then save remaining 32 tokens.
    both_cfg = _make_role_vllm_config(
        "kv_both", enable_lookup=True, save_decode_cache=True
    )
    both_cfg.cache_config.block_size = 16
    both_cfg.cache_config.enable_prefix_caching = True
    kv_cfg = _make_kv_cache_config()
    kv_cfg.num_blocks = 128
    sched_conn, worker_conn = _make_connector_pair(both_cfg, kv_cfg, MagicMock())
    pool = BlockPool(num_gpu_blocks=128, enable_caching=True, hash_block_size=16)
    _bind_block_pool(sched_conn, pool)
    sched_conn.connector_scheduler.client.lookup.return_value = MooncakeLookupResult(32)

    req = Request(
        "load-then-save",
        list(range(64)),
        SamplingParams(max_tokens=16),
        None,
        block_hasher=get_request_block_hasher(16, sha256, 0),
    )
    matched, _ = sched_conn.get_num_new_matched_tokens(req, 0)
    assert matched == 32
    blks = pool.get_new_blocks(4)
    all_ids = [b.block_id for b in blks]
    sched_conn.update_state_after_alloc(req, KVCacheBlocks((blks[:2],)), 32)

    out_load = SchedulerOutput.make_empty()
    meta_load = sched_conn.build_connector_meta(out_load)
    assert isinstance(meta_load, MooncakeStoreConnectorMetadata)
    assert len(meta_load.requests) == 1
    assert len(meta_load.requests[0].block_hashes) == 2  # only 32 hit tokens, not 64
    _, recv_load = mq_wire.roundtrip(meta_load)
    worker_conn.bind_connector_metadata(recv_load)
    assert list(recv_load.requests[0].block_hashes) == req.block_hashes[:2]

    req.num_computed_tokens = 32
    out_save = SchedulerOutput.make_empty()
    out_save.scheduled_new_reqs = [
        NewRequestData.from_request(req, (all_ids,), req.prefill_token_ids)
    ]
    out_save.num_scheduled_tokens = {req.request_id: 32}
    out_save.total_num_scheduled_tokens = 32
    out_save.kv_connector_block_state = KVConnectorBlockState(
        {req.request_id}, lambda _: (all_ids,), {}
    )
    meta_save = sched_conn.build_connector_meta(out_save)
    assert isinstance(meta_save, MooncakeStoreConnectorMetadata)
    assert meta_save.requests[0].block_hashes_start == 2
    assert len(meta_save.requests[0].block_hashes) == 2
    _, recv_save = mq_wire.roundtrip(meta_save)
    worker_conn.bind_connector_metadata(recv_save)
    assert list(recv_save.requests[0].block_hashes) == req.block_hashes
    assert recv_save.requests[0].block_ids == (all_ids,)

    # 2) kv_consumer (save_decode_cache=False): stateless load retains zero wire state.
    cons_cfg = _make_role_vllm_config(
        "kv_consumer", enable_lookup=True, save_decode_cache=False
    )
    cons_cfg.cache_config.block_size = 16
    cons_cfg.cache_config.enable_prefix_caching = True
    c_sched, c_worker = _make_connector_pair(cons_cfg, kv_cfg, MagicMock())
    c_sched.connector_scheduler.client.lookup.return_value = MooncakeLookupResult(32)
    req2 = Request(
        "consumer-load",
        list(range(64)),
        SamplingParams(max_tokens=16),
        None,
        block_hasher=get_request_block_hasher(16, sha256, 0),
    )
    assert c_sched.get_num_new_matched_tokens(req2, 0)[0] == 32
    c_sched.update_state_after_alloc(req2, KVCacheBlocks((blks[:2],)), 32)
    meta_cons = c_sched.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(meta_cons, MooncakeStoreConnectorMetadata)
    assert meta_cons.track_wire_state is False
    assert len(meta_cons.requests[0].block_hashes) == 2
    _, recv_cons = mq_wire.roundtrip(meta_cons)
    c_worker.bind_connector_metadata(recv_cons)
    assert c_sched.connector_scheduler._wire_state == {}
    assert c_worker.connector_worker._wire_state == {}
