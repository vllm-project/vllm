# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pickle
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    circular_buffer_layer,
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.test_multi_connector import _lookahead_connector_config
from vllm import SamplingParams
from vllm.config import KVEventsConfig, set_current_vllm_config
from vllm.distributed.kv_events import AllBlocksCleared, BlockStored, KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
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
    BlockKey,
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    StoreResidency,
    TailKeyBoundary,
    store_block_key,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    PoolKey,
    RankLocalStoreLayout,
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

from .utils import create_scheduler, create_vllm_config, set_mtp_config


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
    return KVCacheConfig(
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
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["full"], full_spec),
            make_kv_cache_group(["qsa"], qsa_spec),
            make_kv_cache_group(["mamba"], mamba_spec),
        ],
    )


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
    return KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)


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
    block_pool = MagicMock()

    connector.bind_gpu_block_pool(block_pool)
    assert isinstance(mock_scheduler.return_value, MagicMock)
    mock_scheduler.return_value.bind_gpu_block_pool.assert_called_once_with(block_pool)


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
    kv_caches = {"layer0": MagicMock()}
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


def test_binding_a_newer_residency_epoch_retires_what_the_wipe_missed():
    """The epoch stamp is how a wipe reaches the ranks rank-0's channel cannot,
    and a rank applies it once, before that step's lookups."""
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
    connector.bind_connector_metadata(MooncakeStoreConnectorMetadata(set(), set()))
    worker.begin_residency_epoch.assert_not_called()

    wiped = MooncakeStoreConnectorMetadata(set(), set(), residency_epoch=1)
    connector.bind_connector_metadata(wiped)
    worker.begin_residency_epoch.assert_called_once_with()
    assert connector._get_connector_metadata() is wiped

    connector.bind_connector_metadata(wiped)
    worker.begin_residency_epoch.assert_called_once_with()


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


def _make_scheduler_connector() -> mooncake_store_connector.MooncakeStoreConnector:
    vllm_config = _make_vllm_config()
    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
            "connector.MooncakeStoreScheduler"
        ),
    ):
        return mooncake_store_connector.MooncakeStoreConnector(
            vllm_config, KVConnectorRole.SCHEDULER, _make_kv_cache_config()
        )


def _namespace(
    group_idx: int = 0,
    *,
    tp_rank: int = 0,
    pcp_rank: int = 0,
    dcp_rank: int = 0,
    pp_rank: int = 0,
) -> str:
    """A Store key namespace, spelled the way the lookup table spells it."""
    return PoolKey.build_prefix(
        KeyMetadata(
            "test-model", tp_rank, pcp_rank, dcp_rank, pp_rank, group_id=group_idx
        )
    )


def _rank_local_required(
    group_idx: int, *rank_namespaces: tuple[int, int, int, int]
) -> tuple[str, ...]:
    """The namespaces a lookup probes for a rank-local group."""
    layout = RankLocalStoreLayout(
        KeyMetadata("test-model", 0, 0, 0, 0, group_id=group_idx), 16, 16
    )
    return layout.lookup_key_prefixes(rank_namespaces)


def _residency(
    events: list[BlockStored],
    covered: dict[BlockKey, list[str] | tuple[str, ...] | frozenset[str]],
) -> StoreResidency:
    """The blocks one rank reports for one poll."""
    return StoreResidency(
        events=list(events),
        covered={key: frozenset(names) for key, names in covered.items()},
    )


def _worker_container(
    residency: StoreResidency,
    required: dict[int, list[str] | tuple[str, ...] | frozenset[str]],
) -> mooncake_store_connector.MooncakeStoreKVEvents:
    """What a worker's connector polls for one engine step."""
    container = mooncake_store_connector.MooncakeStoreKVEvents(num_workers=1)
    container.add_residency(
        residency, {group: frozenset(names) for group, names in required.items()}
    )
    return container


def _clear_container() -> mooncake_store_connector.MooncakeStoreKVEvents:
    container = mooncake_store_connector.MooncakeStoreKVEvents(num_workers=1)
    container.add_events([AllBlocksCleared()])
    return container


def _step_output(
    container: mooncake_store_connector.MooncakeStoreKVEvents | None,
) -> ModelRunnerOutput:
    """One worker's step output; None is a worker that reported no output."""
    if container is None:
        return ModelRunnerOutput(req_ids=[], kv_connector_output=KVConnectorOutput())
    return ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(kv_cache_events=container)
    )


def _run_engine_step(
    connector: mooncake_store_connector.MooncakeStoreConnector,
    *containers: mooncake_store_connector.MooncakeStoreKVEvents | None,
) -> list[KVCacheEvent]:
    """Push one engine step through the real aggregation hops.

    Every worker polls a container of its own, ``KVOutputAggregator`` merges
    them into the step's accumulator, and the scheduler connector folds that
    into the accumulator it keeps for the connector's lifetime before draining
    whatever is ready.
    """
    outputs = [_step_output(container) for container in containers]
    aggregator = KVOutputAggregator(expected_finished_count=len(outputs))
    aggregated = aggregator.aggregate(outputs)
    assert aggregated is not None
    assert aggregated.kv_connector_output is not None
    connector.update_connector_output(aggregated.kv_connector_output)
    return list(connector.take_events())


def _contribute(
    connector: mooncake_store_connector.MooncakeStoreConnector,
    event: BlockStored,
    namespaces: list[str] | tuple[str, ...],
    required: dict[int, list[str] | tuple[str, ...]],
) -> list[KVCacheEvent]:
    """Run one step in which a single rank covers ``namespaces`` of ``event``."""
    return _run_engine_step(
        connector,
        _worker_container(
            _residency([event], {store_block_key(event): namespaces}),
            required,
        ),
    )


def test_get_kv_connector_kv_cache_events_wraps_worker_events():
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()
    event = _make_block_stored(group_idx=0)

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

    mock_worker_cls.return_value.enable_kv_events = True
    mock_worker_cls.return_value.kv_send_thread = MagicMock()
    mock_worker_cls.return_value.lookup_key_prefixes = {0: (_namespace(),)}
    mock_worker_cls.return_value.drain_residency.return_value = _residency(
        [event],
        {store_block_key(event): [_namespace()]},
    )
    kv_events = connector.get_kv_connector_kv_cache_events()

    assert isinstance(kv_events, mooncake_store_connector.MooncakeStoreKVEvents)
    assert kv_events.get_number_of_workers() == 1
    assert kv_events.get_all_events() == [event]


def test_get_kv_connector_kv_cache_events_checks_coverage_against_the_lookup_table():
    """A rank's reported coverage is checked against the namespaces a lookup
    probes for its group, which the worker's own table supplies."""
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()
    event = _make_block_stored(group_idx=0)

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

    mock_worker_cls.return_value.enable_kv_events = True
    mock_worker_cls.return_value.kv_send_thread = MagicMock()
    mock_worker_cls.return_value.lookup_key_prefixes = {0: (_namespace(),)}
    mock_worker_cls.return_value.drain_residency.return_value = _residency(
        [event],
        {store_block_key(event): [_namespace(tp_rank=1)]},
    )

    with pytest.raises(ValueError, match="never probes"):
        connector.get_kv_connector_kv_cache_events()


def test_get_kv_connector_kv_cache_events_returns_none_for_an_empty_poll():
    """A rank that reports no block carries no container: the coverage it
    already contributed is in the accumulator, and an empty poll neither
    completes nor resets another rank's contribution.
    """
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
    worker.lookup_key_prefixes = {0: (_namespace(),)}
    worker.drain_residency.return_value = _residency([], {})

    assert connector.get_kv_connector_kv_cache_events() is None


def test_block_waits_for_every_lookup_namespace_across_engine_steps():
    """Two ranks completing the same block in different steps announce it once,
    when the last of the group's lookup namespaces reports."""
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)
    first, second = _namespace(0, tp_rank=0), _namespace(0, tp_rank=1)
    required = {0: [first, second]}

    assert _contribute(connector, event, [first], required) == []
    assert _contribute(connector, event, [second], required) == [event]
    # A further report of the same block adds nothing once it is announced.
    assert _contribute(connector, event, [first], required) == []
    assert _contribute(connector, event, list(required[0]), required) == []


def test_repeated_namespace_report_does_not_cover_another_namespace():
    """One namespace reporting twice is still one namespace."""
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)
    first, second = _namespace(0, tp_rank=0), _namespace(0, tp_rank=1)
    required = {0: [first, second]}

    for _ in range(3):
        assert _contribute(connector, event, [first], required) == []

    assert _contribute(connector, event, [second], required) == [event]


def test_empty_poll_neither_completes_nor_resets_pending_coverage():
    """A worker with nothing to report, or no connector output at all, leaves
    the coverage another rank already reported untouched."""
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)
    first, second = _namespace(0, tp_rank=0), _namespace(0, tp_rank=1)
    required = {0: [first, second]}

    assert _contribute(connector, event, [first], required) == []

    assert _run_engine_step(connector, None) == []
    assert (
        _run_engine_step(connector, _worker_container(_residency([], {}), required))
        == []
    )
    assert _run_engine_step(connector, _worker_container(_residency([], {}), {})) == []

    assert _contribute(connector, event, [second], required) == [event]


@pytest.mark.parametrize(
    "rank_namespaces",
    [
        # Replicated GQA: four ranks in two byte-identical replicas each, so a
        # lookup probes one namespace per shard rank.
        pytest.param(tuple((shard, 0, 0, 0) for shard in range(2)), id="replicated"),
        # Rank-specific bytes: a lookup needs every rank's namespace.
        pytest.param(tuple((rank, 0, 0, 0) for rank in range(4)), id="rank-specific"),
        # PCP splits a sequence across ranks, each with its own namespace.
        pytest.param(tuple((0, pcp, 0, 0) for pcp in range(2)), id="pcp"),
        # PP: a lookup needs every pipeline stage's objects.
        pytest.param(tuple((0, 0, 0, pp) for pp in range(3)), id="pp"),
    ],
)
def test_block_needs_every_namespace_its_group_lookup_probes(rank_namespaces):
    """A block is announced only once every namespace a lookup probes for its
    group has reported, and draining between those reports releases nothing."""
    required = {0: list(_rank_local_required(0, *rank_namespaces))}
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)

    for namespace in required[0][:-1]:
        assert _contribute(connector, event, [namespace], required) == []

    assert _contribute(connector, event, required[0][-1:], required) == [event]
    # Draining again without a contribution yields nothing.
    assert list(connector.take_events()) == []


def test_groups_require_their_own_namespaces():
    """Per-group coverage follows each group's lookup prefixes: a replicated
    attention group completes on fewer reports than a rank-specific one."""
    connector = _make_scheduler_connector()
    replicated = _make_block_stored(b"replicated", group_idx=0)
    rank_specific = _make_block_stored(b"rank-specific", group_idx=1)
    required = {
        0: list(_rank_local_required(0, *((shard, 0, 0, 0) for shard in range(2)))),
        1: list(_rank_local_required(1, *((rank, 0, 0, 0) for rank in range(4)))),
    }

    # Rank 0 and rank 1 cover shard 0 and shard 1: enough for group 0 only.
    events = _run_engine_step(
        connector,
        _worker_container(
            _residency(
                [replicated, rank_specific],
                {
                    store_block_key(replicated): [required[0][0]],
                    store_block_key(rank_specific): [required[1][0]],
                },
            ),
            required,
        ),
        _worker_container(
            _residency(
                [replicated, rank_specific],
                {
                    store_block_key(replicated): [required[0][1]],
                    store_block_key(rank_specific): [required[1][1]],
                },
            ),
            required,
        ),
    )

    assert events == [replicated]

    # The two remaining ranks complete the rank-specific group.
    events = _run_engine_step(
        connector,
        _worker_container(
            _residency(
                [rank_specific],
                {store_block_key(rank_specific): required[1][2:]},
            ),
            required,
        ),
    )

    assert events == [rank_specific]


def test_residency_outside_the_lookup_namespaces_is_rejected():
    container = mooncake_store_connector.MooncakeStoreKVEvents(num_workers=1)
    event = _make_block_stored(b"block", group_idx=0)

    with pytest.raises(ValueError, match="never probes"):
        container.add_residency(
            _residency([event], {store_block_key(event): [_namespace(0, tp_rank=7)]}),
            {0: frozenset({_namespace(0, tp_rank=0)})},
        )


def test_ranks_must_agree_on_a_groups_lookup_namespaces():
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)
    namespaces = [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]

    _contribute(connector, event, namespaces[:1], {0: namespaces})

    with pytest.raises(ValueError, match="lookup namespaces differ between ranks"):
        _contribute(connector, event, namespaces[:1], {0: namespaces[:1]})


def test_one_block_is_announced_once_with_the_first_payload():
    """A rank's retry covers the token range of an earlier failed attempt, so
    the two reports of a block can carry different payloads; the block is still
    one block, announced once, with the payload seen first.
    """
    connector = _make_scheduler_connector()
    first = _make_block_stored(b"block", group_idx=0)
    retried = BlockStored(
        block_hashes=[b"block"],
        parent_block_hash=None,
        token_ids=[1, 2, 3, 4, 5, 6],
        block_size=16,
        lora_id=None,
        medium="cpu",
        lora_name=None,
        group_idx=0,
    )
    required = {0: [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]}

    assert _contribute(connector, first, required[0][:1], required) == []
    assert _contribute(connector, retried, required[0][1:], required) == [first]


def test_completed_block_leaves_no_pending_state_behind():
    """A step container that completes a block's coverage arrives with the event
    already released; folding it in must also drop the partial coverage an
    earlier step left, and announce the payload that step saw — the container's
    own copy can be a report with no token ids.
    """
    accumulator = mooncake_store_connector.MooncakeStoreKVEvents()
    event = _make_block_stored(b"block", group_idx=0)
    without_tokens = BlockStored(
        block_hashes=[b"block"],
        parent_block_hash=None,
        token_ids=[],
        block_size=16,
        lora_id=None,
        medium="cpu",
        lora_name=None,
        group_idx=0,
    )
    required = [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]

    accumulator.add_residency(
        _residency([event], {store_block_key(event): required[:1]}),
        {0: frozenset(required)},
    )
    assert accumulator.pop_ready_events() == []

    completed = _worker_container(
        _residency([without_tokens], {store_block_key(event): required}), {0: required}
    )
    assert completed.get_all_events() == [without_tokens]

    accumulator.merge(completed)

    assert accumulator.pop_ready_events() == [event]
    # Neither the partial payload nor a released copy is held any more, and a
    # further report of the announced block is not counted again.
    assert accumulator.get_all_events() == []
    accumulator.merge(
        _worker_container(
            _residency([event], {store_block_key(event): required}), {0: required}
        )
    )
    assert accumulator.pop_ready_events() == []


def test_tokens_from_a_later_report_replace_a_tokenless_payload():
    """A rank can store a block before its request's token ids are known and
    report it first. The report that completes the block's coverage carries the
    tokens, and the announcement must use them so a consumer can match the
    block to tokens.
    """
    connector = _make_scheduler_connector()
    without_tokens = BlockStored(
        block_hashes=[b"block"],
        parent_block_hash=None,
        token_ids=[],
        block_size=16,
        lora_id=None,
        medium="cpu",
        lora_name=None,
        group_idx=0,
    )
    with_tokens = _make_block_stored(b"block", group_idx=0)
    required = {0: [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]}

    assert _contribute(connector, without_tokens, required[0][:1], required) == []
    assert _contribute(connector, with_tokens, required[0][1:], required) == [
        with_tokens
    ]


def test_a_completing_report_with_tokens_replaces_a_tokenless_payload():
    """A step container that completes a block's coverage arrives with the event
    already released; when the payload an earlier step held has no token ids,
    the container's own copy must be announced.
    """
    connector = _make_scheduler_connector()
    without_tokens = BlockStored(
        block_hashes=[b"block"],
        parent_block_hash=None,
        token_ids=[],
        block_size=16,
        lora_id=None,
        medium="cpu",
        lora_name=None,
        group_idx=0,
    )
    with_tokens = _make_block_stored(b"block", group_idx=0)
    required = {0: [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]}

    assert _contribute(connector, without_tokens, required[0][:1], required) == []
    assert _contribute(connector, with_tokens, required[0], required) == [with_tokens]


def test_pending_coverage_is_capped_and_drops_the_oldest_block(monkeypatch):
    """A block whose coverage never completes must not pin its payload for the
    process lifetime: at the ceiling the oldest waiting block is dropped without
    an announcement, which is the direction that keeps the accumulator bounded.
    """
    monkeypatch.setattr(mooncake_store_connector, "_MAX_PENDING_BLOCKS", 2)
    accumulator = mooncake_store_connector.MooncakeStoreKVEvents()
    first = _namespace(0, tp_rank=0)
    required = {0: frozenset([first, _namespace(0, tp_rank=1)])}
    blocks = [_make_block_stored(name, group_idx=0) for name in (b"a", b"b", b"c")]

    for block in blocks:
        accumulator.add_residency(
            _residency([block], {store_block_key(block): [first]}), required
        )

    assert accumulator.get_all_events() == blocks[1:]
    assert accumulator.pop_ready_events() == []
    assert "dropped_pending=1" in repr(accumulator)


def test_released_ledger_is_capped_and_forgets_the_oldest_block(monkeypatch):
    """The released ledger is what suppresses a second announcement; at its
    ceiling the oldest block is forgotten, so storing it again is announced once
    more instead of its key being pinned for the process lifetime.
    """
    monkeypatch.setattr(mooncake_store_connector, "_MAX_RELEASED_BLOCKS", 2)
    accumulator = mooncake_store_connector.MooncakeStoreKVEvents()
    required = {0: frozenset([_namespace(0, tp_rank=0)])}
    blocks = [_make_block_stored(name, group_idx=0) for name in (b"a", b"b", b"c")]

    for block in blocks:
        accumulator.add_residency(
            _residency([block], {store_block_key(block): required[0]}), required
        )

    assert accumulator.pop_ready_events() == blocks

    # The newest block is still remembered, so reporting it again is silent.
    accumulator.add_residency(
        _residency([blocks[2]], {store_block_key(blocks[2]): required[0]}), required
    )
    assert accumulator.pop_ready_events() == []

    # The oldest block fell out of the ledger and is a new announcement.
    accumulator.add_residency(
        _residency([blocks[0]], {store_block_key(blocks[0]): required[0]}), required
    )
    assert accumulator.pop_ready_events() == [blocks[0]]
    assert "dropped_released=2" in repr(accumulator)


def test_worker_container_survives_the_engine_transport_pickle():
    """Worker containers are pickled into the engine's step output, so their
    state must survive the trip and stay mergeable on the engine side.
    """
    event = _make_block_stored(b"block", group_idx=0)
    required = [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]

    container = _worker_container(
        _residency([event], {store_block_key(event): required[:1]}), {0: required}
    )
    restored = pickle.loads(pickle.dumps(container))

    assert restored.get_all_events() == [event]
    accumulator = mooncake_store_connector.MooncakeStoreKVEvents()
    accumulator.merge(restored)
    accumulator.merge(
        _worker_container(
            _residency([event], {store_block_key(event): required[1:]}), {0: required}
        )
    )
    assert accumulator.pop_ready_events() == [event]


def test_clear_event_retires_pending_coverage():
    """Coverage reported before the Store was wiped cannot complete a block."""
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)
    required = {0: [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]}

    assert _contribute(connector, event, required[0][:1], required) == []
    assert _run_engine_step(connector, _clear_container()) == [AllBlocksCleared()]

    # The first namespace was reported before the clear, so it is gone: the
    # second one alone does not complete the block.
    assert _contribute(connector, event, required[0][1:], required) == []
    # Both namespaces reporting after the clear do announce it.
    assert _contribute(connector, event, required[0][:1], required) == [event]


def test_clear_event_lets_an_announced_block_be_announced_again():
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)
    required = {0: [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]}

    assert _contribute(connector, event, required[0], required) == [event]
    assert _contribute(connector, event, required[0], required) == []

    assert _run_engine_step(connector, _clear_container()) == [AllBlocksCleared()]

    # A block stored again after the reset is announced again.
    assert _contribute(connector, event, required[0], required) == [event]


def test_block_released_before_a_clear_is_published_before_it():
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)
    required = {0: [_namespace(0, tp_rank=0), _namespace(0, tp_rank=1)]}

    assert _run_engine_step(
        connector,
        _worker_container(
            _residency([event], {store_block_key(event): required[0]}), required
        ),
        _clear_container(),
    ) == [event, AllBlocksCleared()]


def test_update_connector_output_and_take_events():
    connector = _make_scheduler_connector()
    event = _make_block_stored(b"block", group_idx=0)
    required = {0: [_namespace(0, tp_rank=0)]}

    container = _worker_container(
        _residency([event], {store_block_key(event): required[0]}), required
    )
    output = KVConnectorOutput(kv_cache_events=container)
    connector.update_connector_output(output)

    connector.connector_scheduler.update_connector_output.assert_called_once_with(
        output
    )
    assert list(connector.take_events()) == [event]
    # The accumulator is kept for the connector's lifetime so a block whose
    # coverage completes in a later step can still be announced.
    assert isinstance(
        connector._kv_cache_events, mooncake_store_connector.MooncakeStoreKVEvents
    )
    assert connector._kv_cache_events.get_all_events() == []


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


def test_scheduler_metadata_carries_the_epoch_a_wipe_advanced():
    """Every rank learns about a successful wipe from the metadata it binds;
    a failed wipe leaves the Store in the old epoch."""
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
        empty = SchedulerOutput.make_empty()
        assert sched.build_connector_meta(empty).residency_epoch == 0

        mock_client_cls.return_value.reset.return_value = True
        assert sched.reset_store() is True
        assert sched.build_connector_meta(empty).residency_epoch == 1

        mock_client_cls.return_value.reset.return_value = False
        assert sched.reset_store() is False
        assert sched.build_connector_meta(empty).residency_epoch == 1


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
    request = MagicMock()
    request.request_id = "r1"
    request.num_tokens = 4 * block_size
    request.block_hashes = []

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
    at master keys we're about to wipe -- pending load_specs and the
    accumulated Store residency both reference keys whose blobs are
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

    # Both stale references must be cleared (load_specs flushed dict, residency
    # accumulator dropped) so nothing learned before the wipe survives it.
    assert sched_inst.load_specs == {}
    assert conn._kv_cache_events is None


def test_successful_store_reset_starts_a_new_residency_epoch():
    """A block stored again after a successful reset is announced again."""
    conn = _make_scheduler_connector()
    conn.connector_scheduler.reset_store.return_value = True
    event = _make_block_stored(b"block", group_idx=0)
    required = {0: [_namespace(0, tp_rank=0)]}

    assert _contribute(conn, event, required[0], required) == [event]
    assert _contribute(conn, event, required[0], required) == []

    assert conn.reset_cache() is True

    assert _contribute(conn, event, required[0], required) == [event]


def test_failed_store_reset_keeps_what_it_announced():
    """A reset that failed leaves the Store holding what it announced, so the
    residency ledger must survive it and no block may be announced twice."""
    conn = _make_scheduler_connector()
    conn.connector_scheduler.reset_store.return_value = False
    event = _make_block_stored(b"block", group_idx=0)
    required = {0: [_namespace(0, tp_rank=0)]}

    assert _contribute(conn, event, required[0], required) == [event]

    assert conn.reset_cache() is False

    assert _contribute(conn, event, required[0], required) == []


def _make_lookup_key_server_for_reset(
    send_thread: MagicMock | None,
) -> tuple[worker.LookupKeyServer, list[str]]:
    """A LookupKeyServer with mocked store objects, ready for _reset_store().

    Bypasses __init__ so the test drives the handler the RESET message reaches
    instead of binding a real ZMQ REP socket.
    """
    call_order: list[str] = []

    store = MagicMock()
    store.remove_all.side_effect = lambda force: call_order.append(
        f"remove_all(force={force})"
    )

    if send_thread is not None:
        send_thread.request_queue.join.side_effect = lambda: call_order.append("join")

    store_worker = MagicMock()
    store_worker.kv_send_thread = send_thread
    store_worker.store = store
    store_worker.retire_residency.side_effect = lambda: call_order.append(
        "retire_residency"
    )

    server = object.__new__(worker.LookupKeyServer)
    server.store_worker = store_worker
    return server, call_order


def test_reset_drains_puts_then_wipes_then_retires_reports():
    """RESET must drain in-flight puts before remove_all, and drop the reports
    buffered for the objects it wipes before this rank's next poll reports
    them as residency of the fresh Store.
    """
    server, call_order = _make_lookup_key_server_for_reset(MagicMock())

    assert server._reset_store() == protocol.RESP_OK
    assert call_order == ["join", "remove_all(force=True)", "retire_residency"]


def test_reset_skips_drain_when_no_send_thread():
    """A worker with no send thread (e.g. consumer-only) still wipes the store."""
    server, call_order = _make_lookup_key_server_for_reset(None)

    assert server._reset_store() == protocol.RESP_OK
    assert call_order == ["remove_all(force=True)", "retire_residency"]


def test_failed_reset_keeps_buffered_reports():
    """A wipe that failed leaves the Store holding what it held, so the reports
    buffered for those objects stay valid and must not be dropped.
    """
    server, call_order = _make_lookup_key_server_for_reset(MagicMock())
    server.store_worker.store.remove_all.side_effect = RuntimeError("master down")

    assert server._reset_store() == protocol.RESP_ERR
    assert call_order == ["join"]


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
    connector.bind_gpu_block_pool(pool)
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
    connector.bind_gpu_block_pool(pool)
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
