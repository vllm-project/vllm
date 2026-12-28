# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.core.test_prefix_caching import (
    HISPARSE_BLOCK_SIZE,
    _allocate_scheduled,
    _build_transfer_command,
    _host_manager,
    _publish_hisparse_pages,
    make_hisparse_kv_cache_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorWorkerMetadata,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
)
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.request import RequestStatus

from .test_per_group_prefix_coverage import (
    _drain_and_assert_empty,
    _make_multi_connector,
    _make_per_group_connector,
    _make_req,
    _PerGroupTestConnector,
)
from .utils import (
    create_model_runner_output,
    create_scheduler,
    create_vllm_config,
)

pytestmark = pytest.mark.cpu_test

_PG_MOD = "tests.v1.kv_connector.unit.test_per_group_prefix_coverage"


def _make_hisparse_scheduler(
    *,
    num_blocks: int = 128,
    host_num_blocks: int = 64,
    max_num_batched_tokens: int = 512,
    kv_load_failure_policy: str = "recompute",
    scheduler_reserve_full_isl: bool = False,
):
    init_none_hash(sha256)
    kv_cfg = make_hisparse_kv_cache_config(num_blocks, host_num_blocks)
    vllm_config = create_vllm_config(
        block_size=HISPARSE_BLOCK_SIZE,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_load_failure_policy=kv_load_failure_policy,
    )
    vllm_config.scheduler_config.scheduler_reserve_full_isl = scheduler_reserve_full_isl
    scheduler = create_scheduler(
        vllm_config,
        num_blocks=num_blocks,
        kv_cache_config=kv_cfg,
        hash_block_size=HISPARSE_BLOCK_SIZE,
        scheduler_block_size=HISPARSE_BLOCK_SIZE,
    )
    get_hisparse_coordinator(scheduler.kv_cache_manager)
    return scheduler


def _make_hisparse_mc(
    scheduler,
    targets: dict[str, tuple[int | None, bool]],
    *,
    legacy_matched: dict[str, tuple[int | None, bool]] | None = None,
):
    children = [
        {
            "kv_connector": "HiSparseConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {},
        }
    ]
    if legacy_matched is not None:
        children.append(
            {
                "kv_connector": "_LegacyScalarTestConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": _PG_MOD,
                "kv_connector_extra_config": {"matched": legacy_matched},
            }
        )
    children.append(
        {
            "kv_connector": "_PerGroupTestConnector",
            "kv_role": "kv_both",
            "kv_connector_module_path": _PG_MOD,
            "kv_connector_extra_config": {"targets": targets},
        }
    )
    mc = _make_multi_connector(
        scheduler.kv_cache_config, children, block_size=HISPARSE_BLOCK_SIZE
    )
    mc.bind_kv_cache_manager(scheduler.kv_cache_manager)
    return mc


def _drain_hisparse_transfers(coordinator):
    tids = list(coordinator.pending_transfers)
    if tids:
        counts = dict.fromkeys(tids, 1)
        coordinator.update_transfers(counts, counts)


def _prime_hisparse_prefix(scheduler, tokens: list[int], req_id: str = "primer"):
    manager = scheduler.kv_cache_manager
    primer = _make_req(req_id, tokens, HISPARSE_BLOCK_SIZE)
    assert _allocate_scheduled(manager, primer, num_new_tokens=len(tokens)) is not None
    _publish_hisparse_pages(manager)
    host_blks, idx_blks, _, _ = manager.get_blocks(primer.request_id).blocks
    host_ids = [b.block_id for b in host_blks]
    idx_ids = [b.block_id for b in idx_blks]
    manager.free(primer)
    return host_ids, idx_ids


def test_hisparse_polymorphic_contracts_and_auxiliary_sync_start():
    """Verify HiSparse manager contracts:
    1) Only HiSparseHostManager is downward-closed; auxiliary managers are not.
    2) HiSparseDeviceManager & HiSparseHotManager delegate local_hit_group_id
       to host_group_id, and get_block_ids_from_tokens uses it."""
    assert HiSparseHostManager.is_downward_closed is True
    assert HiSparseDeviceManager.is_downward_closed is False
    assert HiSparseHotManager.is_downward_closed is False

    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler()
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    host_gid = coordinator.host_group_id
    assert host_gid == 0

    host_mgr, idx_mgr, dev_mgr, hot_mgr = manager.coordinator.single_type_managers
    assert host_mgr.local_hit_group_id == 0
    assert idx_mgr.local_hit_group_id == 1
    assert dev_mgr.local_hit_group_id == host_gid
    assert hot_mgr.local_hit_group_id == host_gid

    tokens = list(range(6 * B))
    req = _make_req("aux_start", tokens, B)
    assert manager.allocate_slots(req, len(tokens)) is not None
    all_ids = manager.get_block_ids(req.request_id)
    assert len(all_ids[2]) == 6
    # Start tokens: Host=2*B, Indexer=3*B, Device=0 (aux), Hot=0 (aux).
    # Device group must start at page 2 (host's start), not page 0.
    from_tokens = manager.get_block_ids_from_tokens(
        req.request_id, (2 * B, 3 * B, 0, 0)
    )
    assert from_tokens[0] == all_ids[0][2:]
    assert from_tokens[1] == all_ids[1][3:]
    assert from_tokens[2] == all_ids[2][2:]
    manager.free(req)
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("async_load", [True, False])
def test_hisparse_host_miss_indexer_partial_reuses_shared_apc(async_load):
    """Host=0, Indexer=[0,3*B) local; external fills Host=[0,7*B) and
    Indexer=[3*B,7*B) under MultiConnector([HiSparseConnector, PerGroup])."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler()
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    tokens = list(range(8 * B))

    host_ids, idx_ids = _prime_hisparse_prefix(scheduler, tokens)
    _host_manager(manager).block_pool.evict_blocks({host_ids[0]})
    manager.block_pool.evict_blocks({idx_ids[3]})

    shared_idx = [manager.block_pool.blocks[bid] for bid in idx_ids[:3]]
    manager.block_pool.touch(shared_idx)

    req = _make_req("host_miss", tokens, B)
    mc = _make_hisparse_mc(scheduler, {req.request_id: (7 * B, async_load)})
    pg = mc._connectors[1]
    scheduler.connector = mc
    scheduler.add_request(req)

    so = scheduler.schedule()
    assert pg.per_group_calls == [(req.request_id, 0, (0, 3 * B, 0, 0))]

    host, indexer, device, hot = manager.get_blocks(req.request_id).blocks
    assert [b.block_id for b in indexer[:3]] == idx_ids[:3]
    assert all(b.ref_cnt == 2 for b in shared_idx)
    assert all(b.ref_cnt == 1 for b in indexer[3:7])
    assert len(hot) == 2

    if async_load:
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(host) == len(indexer) == len(device) == 7
        assert all(b.is_null for b in device[:6]) and not device[6].is_null
        assert coordinator._pending_import_tokens[req.request_id] == 7 * B

        # update_from_output invokes HiSparseConnector.update_connector_output ->
        # finish_host_import -> restores tail page 6 on device.
        scheduler.update_from_output(
            so, create_model_runner_output([], finished_recving={req.request_id})
        )
        so2 = scheduler.schedule()
        assert so2.num_scheduled_tokens[req.request_id] == B
        _drain_hisparse_transfers(coordinator)
        scheduler.update_from_output(
            so2, create_model_runner_output([req], use_eos=True)
        )
    else:
        assert req.status == RequestStatus.RUNNING
        assert so.num_scheduled_tokens[req.request_id] == B
        assert len(host) == len(indexer) == len(device) == 8
        assert all(b.is_null for b in device[:7]) and not device[7].is_null
        assert req.request_id not in coordinator._pending_import_tokens
        assert (
            coordinator.request_states[req.request_id].num_host_synced_prefix_pages == 7
        )
        _drain_hisparse_transfers(coordinator)
        scheduler.update_from_output(
            so, create_model_runner_output([req], use_eos=True)
        )

    assert all(b.ref_cnt == 1 for b in shared_idx)
    manager.block_pool.free_blocks(shared_idx)
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("async_load", [True, False])
def test_hisparse_host_longer_indexer_completed_and_reservation_enforced(async_load):
    """Host=[0,7*B) local, Indexer=[0,3*B) local; external completes
    Indexer=[3*B,7*B). Host imports 0 blocks, skips pending import, and
    commits a full-sequence host reservation that gates competing async loads."""
    B = HISPARSE_BLOCK_SIZE
    # Tight host pool (12 blocks) so 8-page reservation gates a competing import.
    scheduler = _make_hisparse_scheduler(num_blocks=128, host_num_blocks=12)
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    tokens = list(range(8 * B))

    host_ids, idx_ids = _prime_hisparse_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({idx_ids[3]})

    req = _make_req("host_longer", tokens, B)
    competing = _make_req("competing_async", list(range(1000, 1000 + 8 * B)), B)
    mc = _make_hisparse_mc(
        scheduler,
        {
            req.request_id: (7 * B, async_load),
            competing.request_id: (4 * B, True),
        },
    )
    pg = mc._connectors[1]
    scheduler.connector = mc
    scheduler.add_request(req)

    so = scheduler.schedule()
    assert pg.per_group_calls == [(req.request_id, 3 * B, (7 * B, 3 * B, 0, 0))]

    host, indexer, device, hot = manager.get_blocks(req.request_id).blocks
    assert [b.block_id for b in host[:7]] == host_ids[:7]
    assert [b.block_id for b in indexer[:3]] == idx_ids[:3]
    assert req.request_id not in coordinator._pending_import_tokens
    assert len(hot) == 2

    if async_load:
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(host) == len(indexer) == len(device) == 7
        assert all(b.is_null for b in device[:7])
        assert req.request_id in coordinator._import_pages
        assert coordinator.reserved_import_pages == 1

        # With 7 held + 1 reserved = 8 host blocks committed out of 11 usable
        # (block 0 is null), only 3 remain; competing 8-page async import is gated.
        scheduler.add_request(competing)
        so_gate = scheduler.schedule()
        assert competing.status == RequestStatus.WAITING
        assert so_gate.total_num_scheduled_tokens == 0
        scheduler.finish_requests(
            [competing.request_id], RequestStatus.FINISHED_ABORTED
        )

        scheduler.update_from_output(
            so, create_model_runner_output([], finished_recving={req.request_id})
        )
        assert not coordinator.pending_transfers
        so2 = scheduler.schedule()
        assert so2.num_scheduled_tokens[req.request_id] == B
        _drain_hisparse_transfers(coordinator)
        scheduler.update_from_output(
            so2, create_model_runner_output([req], use_eos=True)
        )
    else:
        assert req.status == RequestStatus.RUNNING
        assert so.num_scheduled_tokens[req.request_id] == B
        assert len(host) == len(device) == 8
        assert all(b.is_null for b in device[:7]) and not device[7].is_null
        _drain_hisparse_transfers(coordinator)
        scheduler.update_from_output(
            so, create_model_runner_output([req], use_eos=True)
        )

    assert coordinator.reserved_import_pages == 0
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize(
    "pages,async_load", [(3, True), (6, True), (6, False), (7, True)]
)
def test_hisparse_partial_target_respects_longer_local_host(pages, async_load):
    """Only an external tail beyond the local Host hit can be written."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler()
    manager = scheduler.kv_cache_manager
    tokens = list(range(8 * B))
    host_ids, idx_ids = _prime_hisparse_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({idx_ids[3]})
    host_pool = _host_manager(manager).block_pool
    shared = [host_pool.blocks[bid] for bid in host_ids[:7]]
    host_pool.touch(shared)
    target = pages * B + B // 4
    end = target if pages == 7 else pages * B
    req = _make_req("partial_target", tokens, B)
    scheduler.connector = _make_hisparse_mc(
        scheduler, {req.request_id: (target, async_load)}
    )
    loader = scheduler.connector.sub_connectors[1]
    scheduler.add_request(req)

    step = scheduler.schedule()
    assert loader.per_group_calls == [(req.request_id, 3 * B, (7 * B, 3 * B, 0, 0))]
    assert loader.alloc_calls[0][2] == end - 3 * B
    host, indexer, _, _ = manager.get_block_ids(req.request_id)
    assert host[:pages] == host_ids[:pages]
    assert indexer[:3] == idx_ids[:3]
    if async_load and end > 3 * B:
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == end
        scheduler.update_from_output(
            step, create_model_runner_output([], finished_recving={req.request_id})
        )
        step = scheduler.schedule()
    assert step.num_scheduled_tokens[req.request_id] == len(tokens) - end
    written = manager.get_block_ids(req.request_id)[0][pages:]
    assert set(written).isdisjoint(host_ids[pages:7])
    _drain_hisparse_transfers(get_hisparse_coordinator(manager))
    scheduler.update_from_output(step, create_model_runner_output([req], use_eos=True))
    assert all(block.ref_cnt == 1 for block in shared)
    host_pool.free_blocks(shared)
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("async_load", [True, False])
def test_hisparse_partial_host_local_plus_partial_host_external(async_load):
    """Host=[0,3*B) local, Indexer=0 local; external fills Host=[3*B,7*B) and
    Indexer=[0,7*B) under MultiConnector([HiSparseConnector, PerGroup])."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler()
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    tokens = list(range(8 * B))

    host_ids, idx_ids = _prime_hisparse_prefix(scheduler, tokens)
    _host_manager(manager).block_pool.evict_blocks({host_ids[3]})
    manager.block_pool.evict_blocks({idx_ids[0]})

    host_pool = _host_manager(manager).block_pool
    shared_host = [host_pool.blocks[bid] for bid in host_ids[:3]]
    host_pool.touch(shared_host)

    req = _make_req(f"partial_host_{async_load}", tokens, B)
    scheduler.connector = _make_hisparse_mc(
        scheduler, {req.request_id: (7 * B, async_load)}
    )
    scheduler.add_request(req)

    so = scheduler.schedule()
    host, indexer, device, _ = manager.get_blocks(req.request_id).blocks
    assert [b.block_id for b in host[:3]] == host_ids[:3]
    assert all(b.ref_cnt == 2 for b in shared_host)

    if async_load:
        assert len(host) == len(indexer) == 7 and not device[6].is_null
        assert coordinator._pending_import_tokens[req.request_id] == 7 * B
        scheduler.update_from_output(
            so, create_model_runner_output([], finished_recving={req.request_id})
        )
        so2 = scheduler.schedule()
        _drain_hisparse_transfers(coordinator)
        scheduler.update_from_output(
            so2, create_model_runner_output([req], use_eos=True)
        )
    else:
        assert len(host) == len(indexer) == len(device) == 8
        assert all(b.is_null for b in device[:7]) and not device[7].is_null
        assert req.request_id not in coordinator._pending_import_tokens
        state = coordinator.request_states[req.request_id]
        assert state.num_host_synced_prefix_pages == 7
        assert state.gpu_copies_recorded_up_to == 7
        _drain_hisparse_transfers(coordinator)
        scheduler.update_from_output(
            so, create_model_runner_output([req], use_eos=True)
        )

    host_pool.free_blocks(shared_host)
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("case", ["host_miss", "host_partial_local"])
def test_hisparse_full_prompt_async_handoff_tail_page_and_replay(case):
    """Full-prompt async handoff (target == num_tokens): local lookup caps at
    num_tokens - 1 (7*B), so both host-miss and host-local cases import the
    final page externally, allocate a writable device tail page 7, and run a
    1-token decode-side replay after finish_host_import."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler()
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    tokens = list(range(8 * B))

    host_ids, idx_ids = _prime_hisparse_prefix(scheduler, tokens)
    if case == "host_miss":
        _host_manager(manager).block_pool.evict_blocks({host_ids[0]})
    manager.block_pool.evict_blocks({idx_ids[3]})

    req = _make_req(f"full_handoff_{case}", tokens, B)
    scheduler.connector = _make_hisparse_mc(scheduler, {req.request_id: (8 * B, True)})
    scheduler.add_request(req)
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    host, _, device, _ = manager.get_blocks(req.request_id).blocks
    assert len(host) == len(device) == 8
    assert all(b.is_null for b in device[:7]) and not device[7].is_null
    assert coordinator._pending_import_tokens[req.request_id] == 8 * B

    scheduler.update_from_output(
        so, create_model_runner_output([], finished_recving={req.request_id})
    )
    so2 = scheduler.schedule()
    assert so2.num_scheduled_tokens[req.request_id] == 1
    _drain_hisparse_transfers(coordinator)
    scheduler.update_from_output(so2, create_model_runner_output([req], use_eos=True))
    _drain_and_assert_empty(scheduler)


def test_hisparse_scalar_sync_legacy_winner_stays_host_backed_and_synced():
    """Scalar synchronous external loads on HiSparse (including a legacy scalar
    child winning inside MultiConnector) must use synchronous host import:
    no uninitialized device tail page, no pending host import, and no spurious
    async import reservation."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler(scheduler_reserve_full_isl=True)
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    tokens = list(range(8 * B))

    req = _make_req("legacy_sync_winner", tokens, B)
    mc = _make_hisparse_mc(
        scheduler,
        targets={req.request_id: (7 * B, False)},
        legacy_matched={req.request_id: (4 * B, False)},
    )
    scheduler.connector = mc
    scheduler.add_request(req)
    so = scheduler.schedule()

    assert mc.uses_per_group_local_hits(req) is False
    assert req.status == RequestStatus.RUNNING
    assert so.num_scheduled_tokens[req.request_id] == 4 * B
    host, _, device, _ = manager.get_blocks(req.request_id).blocks
    assert len(host) == len(device) == 8
    # Imported pages [0..3] stay host-backed (no uninitialized GPU tail page 3).
    assert all(b.is_null for b in device[:4])
    assert all(not b.is_null for b in device[4:8])
    assert req.request_id not in coordinator._pending_import_tokens
    assert coordinator.reserved_import_pages == 0
    assert coordinator.request_states[req.request_id].num_host_synced_prefix_pages == 4

    _drain_hisparse_transfers(coordinator)
    scheduler.update_from_output(so, create_model_runner_output([req], use_eos=True))
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_hisparse_sync_failure_never_republishes_poisoned_host_block(policy):
    """Under MultiConnector([HiSparseConnector, PerGroupSync]), sync load
    failure must not publish corrupt page 7 into the Host prefix cache."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler(kv_load_failure_policy=policy)
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    tokens = list(range(8 * B))

    host_ids, idx_ids = _prime_hisparse_prefix(scheduler, tokens)
    _host_manager(manager).block_pool.evict_blocks({host_ids[0]})
    manager.block_pool.evict_blocks({idx_ids[3]})

    req = _make_req(f"hisparse_sync_fail_{policy}", tokens, B)
    mc = _make_hisparse_mc(scheduler, {req.request_id: (7 * B, False)})
    scheduler.connector = mc
    scheduler.add_request(req)
    so = scheduler.schedule()

    host_blks, _, _, _ = manager.get_blocks(req.request_id).blocks
    page7_host_id = host_blks[7].block_id
    if not coordinator.pending_transfers:
        _build_transfer_command(manager)
    transfer_ids = list(coordinator.pending_transfers)
    assert transfer_ids, "expected in-flight page-7 write-back transfer"
    transfer_counts = dict.fromkeys(transfer_ids, 1)

    scheduler.update_from_output(
        so,
        create_model_runner_output([req], failed_sync_recving={req.request_id}),
    )
    coordinator.update_transfers(transfer_counts, transfer_counts)

    assert _host_manager(manager).block_pool.blocks[page7_host_id].block_hash is None
    if policy == "fail":
        assert req.status == RequestStatus.FINISHED_ERROR
        probe = _make_req("probe_after_fail", tokens, B)
        _, _, by_group, _ = manager.get_computed_blocks_per_group(probe)
        assert by_group[0] == 0
    else:
        assert req.status == RequestStatus.PREEMPTED
        pg_child = mc.sub_connectors[1]
        assert isinstance(pg_child, _PerGroupTestConnector)
        pg_child.targets[req.request_id] = (0, False)
        so2 = scheduler.schedule()
        scheduler.update_from_output(
            so2, create_model_runner_output([req], use_eos=True)
        )
        _drain_hisparse_transfers(coordinator)

    _drain_and_assert_empty(scheduler)


class _DelayedFreePerGroupConnector(_PerGroupTestConnector):
    """Per-group connector whose request_finished delays block freeing."""

    def request_finished_all_groups(self, request, block_ids):
        return True, None


def test_hisparse_sync_failure_bystander_delay_free_blocks_never_publishes():
    """When sync failure fails a same-step bystander with delay_free_blocks=True,
    completing the bystander's write-back transfer must not publish its
    poisoned host page into host_pool."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler(kv_load_failure_policy="fail")
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    host_pool = _host_manager(manager).block_pool
    tokens_a = list(range(8 * B))
    tokens_b = tokens_a[: 7 * B] + [999] * B

    req_1 = _make_req("sync_loader_1", tokens_a, B)
    req_2 = _make_req("bystander_2", tokens_b, B)
    mc = _make_multi_connector(
        scheduler.kv_cache_config,
        [
            {
                "kv_connector": "HiSparseConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {},
            },
            {
                "kv_connector": "_DelayedFreePerGroupConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": __name__,
                "kv_connector_extra_config": {
                    "targets": {req_1.request_id: (7 * B, False)}
                },
            },
        ],
        block_size=B,
    )
    mc.bind_kv_cache_manager(manager)
    scheduler.connector = mc
    scheduler.add_request(req_1)
    scheduler.add_request(req_2)
    so = scheduler.schedule()

    req2_host_blks = manager.get_blocks(req_2.request_id).blocks[0]
    req2_page7_id = req2_host_blks[7].block_id
    if not coordinator.pending_transfers:
        _build_transfer_command(manager)
    counts = dict.fromkeys(coordinator.pending_transfers, 1)
    assert counts, "expected in-flight write-back transfers"

    mro = create_model_runner_output(
        [req_1, req_2], failed_sync_recving={req_1.request_id}
    )
    assert mro.kv_connector_output is not None
    mro.kv_connector_output.kv_connector_worker_meta = MultiKVConnectorWorkerMetadata(
        metadata=(
            HiSparseConnectorWorkerMetadata(
                enqueued_transfer_counts=counts,
                completed_transfer_counts=counts,
                completed_host_cow_dst_ids=(),
            ),
            None,
        )
    )
    scheduler.update_from_output(so, mro)

    assert req_1.status == RequestStatus.FINISHED_ERROR
    assert req_2.status == RequestStatus.FINISHED_ERROR
    # Poisoned page 7 of bystander req_2 MUST NOT be published into host_pool.
    assert host_pool.blocks[req2_page7_id].block_hash is None

    # Release delayed blocks cleanly via finished_sending.
    so_drain = scheduler.schedule()
    scheduler.update_from_output(
        so_drain,
        create_model_runner_output(
            [], finished_sending={req_1.request_id, req_2.request_id}
        ),
    )
    _drain_and_assert_empty(scheduler)


def test_hisparse_midflight_abort_then_sync_failure_cancels_deferred_publish():
    """Mid-flight FINISHED_ABORTED followed by failed_sync_recving + transfer
    completion through Scheduler.update_from_output must cancel deferred host
    publication without publishing corrupt page 7 or leaking touched host
    blocks, while keeping shared local prefix blocks intact for bystanders."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler(kv_load_failure_policy="fail")
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    host_pool = _host_manager(manager).block_pool
    tokens = list(range(8 * B))

    host_ids, idx_ids = _prime_hisparse_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({idx_ids[3]})  # Host=7*B, Indexer=3*B

    # Pin shared Host[0..6] and Indexer[0..2] as active bystander references.
    shared_host = [host_pool.blocks[bid] for bid in host_ids[:7]]
    shared_idx = [manager.block_pool.blocks[bid] for bid in idx_ids[:3]]
    host_pool.touch(shared_host)
    manager.block_pool.touch(shared_idx)

    req = _make_req("midflight_abort_sync_fail", tokens, B)
    mc = _make_hisparse_mc(scheduler, {req.request_id: (7 * B, False)})
    scheduler.connector = mc
    scheduler.add_request(req)
    so = scheduler.schedule()

    host_blks, _, _, _ = manager.get_blocks(req.request_id).blocks
    page7_host_id = host_blks[7].block_id
    transfer_ids = list(coordinator.pending_transfers)
    assert transfer_ids, "expected in-flight page-7 write-back transfer"
    counts = dict.fromkeys(transfer_ids, 1)

    # Client aborts mid-flight before step output arrives -> arms deferred pub.
    scheduler.finish_requests([req.request_id], RequestStatus.FINISHED_ABORTED)
    assert req.request_id not in coordinator.request_states

    # Worker output reports BOTH failed_sync_recving AND completed write-back
    # through the real Scheduler.update_from_output path.
    mro = create_model_runner_output([req], failed_sync_recving={req.request_id})
    assert mro.kv_connector_output is not None
    mro.kv_connector_output.kv_connector_worker_meta = MultiKVConnectorWorkerMetadata(
        metadata=(
            HiSparseConnectorWorkerMetadata(
                enqueued_transfer_counts=counts,
                completed_transfer_counts=counts,
                completed_host_cow_dst_ids=(),
            ),
            None,
        )
    )
    scheduler.update_from_output(so, mro)

    # Corrupt page 7 MUST NOT be published; shared local prefixes stay intact.
    assert host_pool.blocks[page7_host_id].block_hash is None
    assert all(b.block_hash is not None and b.ref_cnt == 1 for b in shared_host)
    assert all(b.block_hash is not None and b.ref_cnt == 1 for b in shared_idx)

    host_pool.free_blocks(shared_host)
    manager.block_pool.free_blocks(shared_idx)
    _drain_and_assert_empty(scheduler)


def test_hisparse_unaligned_sync_host_import_raises_and_oom_leaves_no_leak():
    """Verify:
    1) Non-page-aligned synchronous HiSparse host import raises ValueError
       before mutating any Phase-1 state (python -O safe, zero leaks).
    2) Rejected HiSparse admission on host OOM does not record _sized_import
       or leak host reservations."""
    B = HISPARSE_BLOCK_SIZE
    scheduler = _make_hisparse_scheduler(num_blocks=128, host_num_blocks=6)
    manager = scheduler.kv_cache_manager
    coordinator = get_hisparse_coordinator(manager)
    host_pool = _host_manager(manager).block_pool
    tokens = list(range(8 * B))

    # 1. Host OOM rejection leaves reserved_import_pages == 0 and no stale size.
    r_oom = _make_req("oom_req", tokens, B)
    scheduler.connector = _make_per_group_connector(
        scheduler.kv_cache_config, {r_oom.request_id: (4 * B, True)}, block_size=B
    )
    scheduler.add_request(r_oom)
    so = scheduler.schedule()
    assert so.total_num_scheduled_tokens == 0
    assert coordinator.reserved_import_pages == 0
    assert coordinator._sized_import is None
    scheduler.finish_requests([r_oom.request_id], RequestStatus.FINISHED_ABORTED)

    # 2. Non-page-aligned sync import raises ValueError before Phase-1 mutation.
    gpu_free_before = manager.block_pool.get_num_free_blocks()
    host_free_before = host_pool.get_num_free_blocks()
    r_unaligned = _make_req("unaligned_sync", list(range(3 * B)), B)
    with pytest.raises(ValueError, match="page-aligned"):
        manager.allocate_slots(
            r_unaligned,
            num_new_tokens=B,
            num_external_computed_tokens=B + 4,
            is_async_external_load=False,
        )
    assert r_unaligned.request_id not in coordinator.request_states
    assert manager.block_pool.get_num_free_blocks() == gpu_free_before
    assert host_pool.get_num_free_blocks() == host_free_before
    _drain_and_assert_empty(scheduler)
