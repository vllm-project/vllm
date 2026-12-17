# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UMBP with pipeline parallelism: a KV cache group whose layers sit on some
pipeline stages only (a drafter on the last stage) has objects there only."""

from dataclasses import replace

import pytest
import torch

from tests.v1.kv_connector.umbp_test_utils import (
    _kv_cache_config,
    _vllm_config,
    _WorkerHandle,
    install_memory_runtime,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockLoadBatch,
    BlockTransferPlan,
    KVLayoutPlanner,
    KVRegion,
    RankTopology,
    UMBPHandshakeMetadata,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.worker import (
    UMBPStoreConnectorWorker,
)


def test_rank_topology_limits_namespaces_to_pp_ranks():
    topology = RankTopology(tp_size=2, pp_size=4, pp_rank=1)
    last = RankTopology(tp_size=2, pp_size=4, pp_rank=1, pp_ranks=(3,))

    assert topology.rank_count == 8
    assert last.all_namespaces() == ((0, 0, 0, 3), (1, 0, 0, 3))
    assert last.rank_count == 2


def _stage_worker() -> UMBPStoreConnectorWorker:
    """A stage holding group 0 only."""
    planner = KVLayoutPlanner((KVRegion("attention", 0, 32, 32, 0, 16),))
    planner.register_kv_caches({"attention": torch.empty((8, 16), dtype=torch.float16)})
    return UMBPStoreConnectorWorker(_WorkerHandle(), planner)


def test_worker_drops_plans_of_groups_on_other_stages():
    worker = _stage_worker()
    plans = [
        BlockTransferPlan("attn-key", 2, group_id=0),
        BlockTransferPlan("draft-key", 3, group_id=1),
    ]
    batch = BlockLoadBatch(
        keys=["attn-key", "draft-key"],
        block_ids=[2, 3],
        group_ids=[0, 1],
        request_id="req",
    )

    assert worker.local_group_ids == (0,)
    assert [plan.key for plan in worker._select_local(plans)] == ["attn-key"]
    local = worker._select_local(batch)
    assert (local.keys, local.block_ids, local.group_ids) == (["attn-key"], [2], [0])


@pytest.mark.parametrize("key_namespace", ["auto", "explicit"])
def test_scheduler_looks_a_group_up_only_on_its_stages(monkeypatch, key_namespace):
    install_memory_runtime(monkeypatch)
    vllm_config = _vllm_config(
        {"mode": "embedded", "key_namespace": key_namespace},
        pipeline_parallel_size=2,
        world_size=2,
    )
    scheduler = UMBPStoreConnector(
        vllm_config, KVConnectorRole.SCHEDULER, _kv_cache_config()
    )
    try:
        namespace = "ns"
        scheduler.set_xfer_handshake_metadata(
            {
                0: UMBPHandshakeMetadata(namespace, pp_rank=0, group_ids=(0,)),
                1: UMBPHandshakeMetadata(namespace, pp_rank=1, group_ids=(0, 1)),
            }
        )
        connector_scheduler = scheduler.connector_scheduler

        assert connector_scheduler._topology_for(0).rank_count == 2
        assert connector_scheduler._topology_for(1).all_namespaces() == ((0, 0, 0, 1),)
    finally:
        scheduler.shutdown()


def test_stages_agree_on_replicated_groups_they_hold(monkeypatch):
    """A group held by some stages only is replicated if its holders say so."""
    install_memory_runtime(monkeypatch)
    vllm_config = _vllm_config(
        {"mode": "embedded"}, pipeline_parallel_size=2, world_size=2
    )
    scheduler = UMBPStoreConnector(
        vllm_config, KVConnectorRole.SCHEDULER, _kv_cache_config()
    )

    def report(pp_rank, group_ids, replicated):
        return UMBPHandshakeMetadata("ns", replicated, pp_rank, group_ids)

    try:
        scheduler.set_xfer_handshake_metadata(
            {0: report(0, (0,), ()), 1: report(1, (0, 1), (1,))}
        )
        assert scheduler._replicated_groups == frozenset({1})
        with pytest.raises(ValueError, match="disagree"):
            scheduler.set_xfer_handshake_metadata(
                {0: report(0, (0, 1), ()), 1: report(1, (0, 1), (1,))}
            )
    finally:
        scheduler.shutdown()


def _pp_vllm_config():
    vllm_config = _vllm_config(
        {"mode": "embedded"}, pipeline_parallel_size=2, world_size=2
    )
    vllm_config.model_config.get_total_num_hidden_layers = lambda: 4
    return vllm_config


def test_layer_partition_changes_the_namespace(monkeypatch):
    """Stage keys name a stage, so engines that split the layers differently
    must not share objects."""
    namespaces = set()
    for partition in ("2,2", "3,1"):
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
        namespaces.add(
            UMBPNamespace.from_vllm_config(_pp_vllm_config(), _kv_cache_config())
        )
    assert len(namespaces) == 2


def test_pipeline_stages_derive_one_namespace():
    """Each stage sees only its own layers; the namespace must still agree."""
    vllm_config = _pp_vllm_config()
    first = _kv_cache_config()
    last = replace(
        first,
        kv_cache_groups=[
            replace(group, layer_names=[f"{name}.last" for name in group.layer_names])
            for group in first.kv_cache_groups
        ],
    )

    assert UMBPNamespace.from_vllm_config(
        vllm_config, first
    ) == UMBPNamespace.from_vllm_config(vllm_config, last)
