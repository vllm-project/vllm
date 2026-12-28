# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import pytest
import torch

from tests.v1.core.test_prefix_caching import (
    HISPARSE_BLOCK_SIZE,
    make_hisparse_kv_cache_config,
    make_kv_cache_manager,
)
from tests.v1.core.utils import mamba_layer, new_kv_cache_group, sliding_window_layer
from vllm.config import KVEventsConfig, KVTransferConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    AuxOutputSchedulerConnector,
)
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.prefix_lm_scheduler import (
    PREFIX_LM_LEN,
    PrefixLMScheduler,
    prefix_lm_salt,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from .utils import (
    EOS_TOKEN_ID,
    as_single_stage,
    assert_scheduler_empty,
    create_model_runner_output,
    create_scheduler,
    create_vllm_config,
)

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16


class _DummyMetadata(KVConnectorMetadata):
    pass


class _CapZeroAuxConnector(AuxOutputSchedulerConnector):
    """Minimal real AuxOutputSchedulerConnector that caps external hits to 0."""

    def __init__(self, kv_cache_manager):
        super().__init__(kv_cache_manager)
        self.cap_calls = 0

    def build_connector_meta(self, scheduler_output, requests):
        return AuxOutputConnectorMetadata(
            generation=0, requests={}, block_hashes={}, finished_requests={}
        )

    def max_cache_hit(self, request):
        return request.num_tokens - 1

    def cap_external_hit(self, request, num_local, num_external):
        self.cap_calls += 1
        return 0

    def request_loading(self, request, num_tokens):
        pass

    def take_output(self, request, output):
        return None

    def request_finished(self, request):
        pass

    def objects_dropped(self, keys):
        pass

    def loads_failed(self, request_ids):
        pass


class _PerGroupTestConnector(KVConnectorBase_V1, SupportsHMA):
    """Per-group external prefix planner connector for scheduler unit tests."""

    supports_per_group_prefix_lookup = True

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        extra = (
            vllm_config.kv_transfer_config.kv_connector_extra_config
            if vllm_config.kv_transfer_config is not None
            else {}
        )
        # req_id -> (target_tokens_or_None, async_load)
        self.targets: dict[str, tuple[int | None, bool]] = dict(
            extra.get("targets", {})
        )
        self.per_group_calls: list[tuple[str, int, tuple[int, ...]]] = []
        self.scalar_calls: list[tuple[str, int]] = []
        self.alloc_calls: list[tuple[str, tuple[list[int], ...], int]] = []

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        self.scalar_calls.append((request.request_id, num_computed_tokens))
        entry = self.targets.get(request.request_id)
        if entry is None:
            return (0, False)
        target, is_async = entry
        if target is None:
            return (None, False)
        delta = max(target - num_computed_tokens, 0)
        return (delta, is_async and delta > 0)

    def get_num_new_matched_tokens_per_group(
        self,
        request: Request,
        num_computed_tokens: int,
        local_computed_tokens_by_group: tuple[int, ...],
    ) -> tuple[int | None, bool]:
        self.per_group_calls.append(
            (request.request_id, num_computed_tokens, local_computed_tokens_by_group)
        )
        entry = self.targets.get(request.request_id)
        if entry is None:
            return (0, False)
        target, is_async = entry
        if target is None:
            return (None, False)
        delta = max(target - num_computed_tokens, 0)
        return (delta, is_async and delta > 0)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.alloc_calls.append(
            (request.request_id, blocks.get_block_ids(), num_external_tokens)
        )

    def build_connector_meta(self, scheduler_output):
        return _DummyMetadata()

    def request_finished(self, request, block_ids):
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


class _LegacyScalarTestConnector(KVConnectorBase_V1, SupportsHMA):
    """Legacy scalar-only connector (supports_per_group_prefix_lookup = False)."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        extra = (
            vllm_config.kv_transfer_config.kv_connector_extra_config
            if vllm_config.kv_transfer_config is not None
            else {}
        )
        self.matched: dict[str, tuple[int | None, bool]] = dict(
            extra.get("matched", {})
        )
        self.alloc_calls: list[tuple[str, tuple[list[int], ...], int]] = []

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        return self.matched.get(request.request_id, (0, False))

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.alloc_calls.append(
            (request.request_id, blocks.get_block_ids(), num_external_tokens)
        )

    def build_connector_meta(self, scheduler_output):
        return _DummyMetadata()

    def request_finished(self, request, block_ids):
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


def _make_req(
    request_id: str,
    prompt_token_ids: list[int],
    block_size: int = BLOCK_SIZE,
    *,
    max_tokens: int = 16,
    skip_reading_prefix_cache: bool = False,
) -> Request:
    sp = SamplingParams(
        max_tokens=max_tokens,
        skip_reading_prefix_cache=skip_reading_prefix_cache,
    )
    sp.update_from_generation_config({}, eos_token_id=EOS_TOKEN_ID)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=sp,
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


def _make_two_full_attn_scheduler(
    *,
    block_size: int = BLOCK_SIZE,
    num_blocks: int = 128,
    max_num_batched_tokens: int = 512,
    kv_load_failure_policy: str = "recompute",
    enable_kv_cache_events: bool = False,
    bounded_replay_window: int | None = None,
):
    init_none_hash(sha256)
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    groups = [
        new_kv_cache_group(["layer_a"], spec),
        new_kv_cache_group(["layer_b"], spec),
    ]
    if bounded_replay_window is not None:
        groups.append(
            new_kv_cache_group(
                ["swa_replay"],
                SlidingWindowManager.layer_config(
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                    sliding_window=bounded_replay_window,
                    bounded_replay=True,
                ),
            )
        )
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_load_failure_policy=kv_load_failure_policy,
    )
    if enable_kv_cache_events:
        vllm_config.kv_events_config = KVEventsConfig(
            enable_kv_cache_events=True, publisher="null"
        )
    return create_scheduler(
        vllm_config,
        num_blocks=num_blocks,
        kv_cache_config=kv_cfg,
        hash_block_size=block_size,
        scheduler_block_size=block_size,
    )


def _make_per_group_connector(
    kv_cache_config: KVCacheConfig,
    targets: dict[str, tuple[int | None, bool]],
    *,
    block_size: int = BLOCK_SIZE,
) -> _PerGroupTestConnector:
    vllm_config = create_vllm_config(block_size=block_size)
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="_PerGroupTestConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"targets": targets},
    )
    return _PerGroupTestConnector(
        vllm_config, KVConnectorRole.SCHEDULER, as_single_stage(kv_cache_config)
    )


def _make_multi_connector(
    kv_cache_config: KVCacheConfig,
    children: list[dict[str, Any]],
    *,
    load_policy: str | None = None,
    block_size: int = BLOCK_SIZE,
) -> MultiConnector:
    extra: dict[str, Any] = {"connectors": children}
    if load_policy is not None:
        extra["load_policy"] = load_policy
    vllm_config = create_vllm_config(block_size=block_size)
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )
    return MultiConnector(
        vllm_config, KVConnectorRole.SCHEDULER, as_single_stage(kv_cache_config)
    )


def _prime_two_group_prefix(
    scheduler, tokens: list[int], req_id: str = "primer", block_size: int = BLOCK_SIZE
):
    manager = scheduler.kv_cache_manager
    primer = _make_req(req_id, tokens, block_size)
    assert manager.allocate_slots(primer, len(tokens)) is not None
    blocks = manager.get_blocks(primer.request_id).blocks
    g0_ids = [b.block_id for b in blocks[0]]
    g1_ids = [b.block_id for b in blocks[1]]
    manager.free(primer)
    manager.new_step_starts()
    return g0_ids, g1_ids


def _drain_and_assert_empty(scheduler):
    if scheduler.finished_req_ids:
        so = scheduler.schedule()
        assert so.total_num_scheduled_tokens == 0
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("async_load", [True, False])
def test_asymmetric_two_group_reuses_shared_apc_and_loads_missing_suffix(async_load):
    """When group 0 has 0 local hit and group 1 has 3*B local hit, an external
    connector targeting 7*B preserves group 1's shared APC [0..2] (ref_cnt==2)
    and allocates only the missing suffix per group."""
    B = BLOCK_SIZE
    scheduler = _make_two_full_attn_scheduler()
    manager = scheduler.kv_cache_manager
    tokens = list(range(8 * B))

    g0_ids, g1_ids = _prime_two_group_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({g0_ids[0], g1_ids[3]})

    # Pin group 1 blocks [0..2] to simulate a concurrent bystander sharing APC.
    shared_g1 = [manager.block_pool.blocks[bid] for bid in g1_ids[:3]]
    manager.block_pool.touch(shared_g1)

    req = _make_req("asym", tokens, B)
    conn = _make_per_group_connector(
        scheduler.kv_cache_config, {req.request_id: (7 * B, async_load)}
    )
    scheduler.connector = conn
    scheduler.add_request(req)

    so = scheduler.schedule()
    assert conn.per_group_calls == [(req.request_id, 0, (0, 3 * B))]
    assert conn.scalar_calls == []

    g0, g1 = manager.get_blocks(req.request_id).blocks
    assert [b.block_id for b in g1[:3]] == g1_ids[:3]
    assert all(b.ref_cnt == 2 for b in shared_g1)
    assert all(b.ref_cnt == 1 for b in g1[3:7])
    assert all(b.ref_cnt == 1 for b in g0[:7])

    if async_load:
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(g0) == 7 and len(g1) == 7
        scheduler.update_from_output(
            so, create_model_runner_output([], finished_recving={req.request_id})
        )
        so2 = scheduler.schedule()
        assert so2.num_scheduled_tokens[req.request_id] == B
        scheduler.update_from_output(
            so2, create_model_runner_output([req], use_eos=True)
        )
    else:
        assert req.status == RequestStatus.RUNNING
        assert so.num_scheduled_tokens[req.request_id] == B
        assert len(g0) == 8 and len(g1) == 8
        scheduler.update_from_output(
            so, create_model_runner_output([req], use_eos=True)
        )

    assert all(b.ref_cnt == 1 for b in shared_g1)
    manager.block_pool.free_blocks(shared_g1)
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize(
    "mode",
    ["ext_zero", "skip_external", "aux_cap_zero", "prefix_replay_zero"],
)
def test_fallback_truncation_drops_extra_per_group_local_blocks(mode):
    """When external load does not happen, extra per-group local blocks must
    be dropped so local recompute never overwrites shared APC blocks."""
    B = BLOCK_SIZE
    scheduler = _make_two_full_attn_scheduler(
        bounded_replay_window=8 * B if mode == "prefix_replay_zero" else None
    )
    manager = scheduler.kv_cache_manager
    tokens = list(range(8 * B))

    g0_ids, g1_ids = _prime_two_group_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({g0_ids[0], g1_ids[3]})

    shared_g1 = [manager.block_pool.blocks[bid] for bid in g1_ids[:3]]
    manager.block_pool.touch(shared_g1)

    req = _make_req(f"fallback_{mode}", tokens, B)
    if mode == "ext_zero":
        target = (0, False)
    elif mode == "skip_external":
        req.has_failed_kv_load = True
        assert req.skip_reading_external_kv is True
        target = (7 * B, True)
    elif mode == "aux_cap_zero":
        scheduler.aux_output_connector = _CapZeroAuxConnector(manager)
        target = (7 * B, True)
    else:
        target = (4 * B, False)

    conn = _make_per_group_connector(
        scheduler.kv_cache_config, {req.request_id: target}
    )
    scheduler.connector = conn
    scheduler.add_request(req)

    so = scheduler.schedule()
    expected_local = (0, 3 * B, 0) if mode == "prefix_replay_zero" else (0, 3 * B)
    assert conn.per_group_calls == [(req.request_id, 0, expected_local)]
    assert req.status == RequestStatus.RUNNING
    assert so.num_scheduled_tokens[req.request_id] == len(tokens)
    req_g1 = manager.get_blocks(req.request_id).blocks[1]
    assert all(b.block_id not in g1_ids[:3] for b in req_g1)
    assert all(b.ref_cnt == 1 for b in shared_g1)

    scheduler.update_from_output(so, create_model_runner_output([req], use_eos=True))
    manager.block_pool.free_blocks(shared_g1)
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("replay", [False, True])
def test_sync_load_failure_protects_bystander_sharing_local_group_apc(replay):
    """Sync load failure on a per-group load evicts only each group's external
    suffix, keeping a bystander's shared local APC blocks intact."""
    B = BLOCK_SIZE
    scheduler = _make_two_full_attn_scheduler(
        kv_load_failure_policy="fail", bounded_replay_window=2 * B if replay else None
    )
    manager = scheduler.kv_cache_manager
    tokens = list(range(8 * B))

    g0_ids, g1_ids = _prime_two_group_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({g0_ids[0], g1_ids[3]})

    bystander = _make_req("bystander", tokens[: 3 * B] + [999] * B, B)
    conn = _make_per_group_connector(
        scheduler.kv_cache_config, {bystander.request_id: (3 * B, False)}
    )
    scheduler.connector = conn
    scheduler.add_request(bystander)
    so0 = scheduler.schedule()
    by_g0, by_g1 = manager.get_blocks(bystander.request_id).blocks[:2]
    assert [b.block_id for b in by_g1[:3]] == g1_ids[:3]
    scheduler.update_from_output(
        so0, create_model_runner_output([bystander], token_id=7)
    )

    # Evict bystander's cached group-0 block 0 so loader starts with (0, 3*B).
    manager.block_pool.evict_blocks({by_g0[0].block_id})

    loader = _make_req("loader", tokens, B)
    conn.targets[loader.request_id] = ((4 if replay else 7) * B, False)
    scheduler.add_request(loader)
    so1 = scheduler.schedule()
    starts = (0, 3 * B, 0) if replay else (0, 3 * B)
    assert conn.per_group_calls[-1] == (loader.request_id, 0, starts)
    if replay:
        # Compute rewinds into the third local block, but the load cannot
        # have overwritten that block in the full-attention group.
        assert loader.replay_start == 2 * B
    loader_g0, loader_g1 = manager.get_blocks(loader.request_id).blocks[:2]
    assert [b.block_id for b in loader_g1[:3]] == g1_ids[:3]
    loaded_g0_ids = [b.block_id for b in loader_g0[:7]]
    loaded_g1_tail_ids = [b.block_id for b in loader_g1[3:7]]

    scheduler.update_from_output(
        so1,
        create_model_runner_output(
            [bystander, loader],
            token_id=8,
            failed_sync_recving={loader.request_id},
        ),
    )

    assert loader.status == RequestStatus.FINISHED_ERROR
    assert all(
        manager.block_pool.blocks[bid].block_hash is None
        for bid in (*loaded_g0_ids, *loaded_g1_tail_ids)
    )
    assert bystander.status == RequestStatus.RUNNING
    assert bystander.num_preemptions == 0
    assert all(
        manager.block_pool.blocks[bid].block_hash is not None for bid in g1_ids[:3]
    )

    so2 = scheduler.schedule()
    scheduler.update_from_output(
        so2, create_model_runner_output([bystander], use_eos=True)
    )
    _drain_and_assert_empty(scheduler)


def test_multi_connector_routing_nested_pending_and_legacy_winner_truncation():
    """Verify MultiConnector range_aware opt-out, legacy-winner APC truncation,
    per-group winner reuse, nested MultiConnector propagation, and pending None
    cleanup."""
    B = BLOCK_SIZE
    scheduler = _make_two_full_attn_scheduler()
    manager = scheduler.kv_cache_manager
    tokens = list(range(8 * B))

    g0_ids, g1_ids = _prime_two_group_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({g0_ids[0], g1_ids[3]})
    shared_g1 = [manager.block_pool.blocks[bid] for bid in g1_ids[:3]]
    manager.block_pool.touch(shared_g1)

    mc_range = _make_multi_connector(
        scheduler.kv_cache_config,
        [
            {
                "kv_connector": "_PerGroupTestConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": __name__,
                "kv_connector_extra_config": {},
            }
        ],
        load_policy="range_aware",
    )
    assert mc_range.supports_per_group_prefix_lookup is False

    req_legacy = _make_req("legacy_wins", tokens, B)
    req_pg = _make_req("pg_wins", tokens, B)
    mc = _make_multi_connector(
        scheduler.kv_cache_config,
        [
            {
                "kv_connector": "_LegacyScalarTestConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": __name__,
                "kv_connector_extra_config": {
                    "matched": {
                        req_legacy.request_id: (4 * B, False),
                        req_pg.request_id: (0, False),
                    }
                },
            },
            {
                "kv_connector": "MultiConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "connectors": [
                        {
                            "kv_connector": "_PerGroupTestConnector",
                            "kv_role": "kv_both",
                            "kv_connector_module_path": __name__,
                            "kv_connector_extra_config": {
                                "targets": {
                                    req_legacy.request_id: (7 * B, False),
                                    req_pg.request_id: (None, True),
                                }
                            },
                        }
                    ]
                },
            },
        ],
    )
    assert mc.supports_per_group_prefix_lookup is True
    scheduler.connector = mc

    # 1. Legacy scalar child wins -> extra per-group blocks truncated.
    scheduler.add_request(req_legacy)
    so1 = scheduler.schedule()
    assert mc.uses_per_group_local_hits(req_legacy) is False
    _, g1_legacy = manager.get_blocks(req_legacy.request_id).blocks
    assert all(b.block_id not in g1_ids[:3] for b in g1_legacy)
    assert all(b.ref_cnt == 1 for b in shared_g1)
    scheduler.update_from_output(
        so1, create_model_runner_output([req_legacy], use_eos=True)
    )
    manager.block_pool.evict_blocks(
        {
            b.block_id
            for b in manager.block_pool.blocks
            if b.block_hash is not None and get_group_id(b.block_hash) == 0
        }
    )

    # 2. Nested per-group child returns None (pending) -> clean skip, no selection.
    scheduler.add_request(req_pg)
    so_pend = scheduler.schedule()
    assert so_pend.total_num_scheduled_tokens == 0
    assert mc.uses_per_group_local_hits(req_pg) is False

    # 3. Nested per-group child settles -> shared APC reused (ref_cnt==2).
    inner = mc.sub_connectors[1]
    assert isinstance(inner, MultiConnector)
    assert inner.uses_per_group_local_hits(req_pg) is False
    pg_child = inner.sub_connectors[0]
    assert isinstance(pg_child, _PerGroupTestConnector)
    pg_child.targets[req_pg.request_id] = (7 * B, False)
    so2 = scheduler.schedule()
    assert mc.uses_per_group_local_hits(req_pg) is True
    _, g1_pg = manager.get_blocks(req_pg.request_id).blocks
    assert [b.block_id for b in g1_pg[:3]] == g1_ids[:3]
    assert all(b.ref_cnt == 2 for b in shared_g1)
    scheduler.update_from_output(
        so2, create_model_runner_output([req_pg], use_eos=True)
    )

    manager.block_pool.free_blocks(shared_g1)
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("second_kind", ["mamba", "swa"])
def test_non_downward_closed_hybrid_reconciled_and_unmaterialized_deferred(second_kind):
    """In FullAttn + Mamba/SWA hybrid, non-downward-closed group stays at
    reconciled common hit while FullAttn keeps its deeper per-group hit, and
    unmaterialized hits are detected cleanly."""
    init_none_hash(sha256)
    B = BLOCK_SIZE
    full_spec = AttentionSpec(
        block_size=B, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    second_group = (
        new_kv_cache_group(
            ["mamba"],
            mamba_layer(
                MambaSpec(block_size=B, shapes=((1, 1),), dtypes=(torch.float32,)),
                enable_prefix_caching=True,
            ),
        )
        if second_kind == "mamba"
        else new_kv_cache_group(["swa"], sliding_window_layer(full_spec, 2 * B))
    )
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["full"], full_spec), second_group],
    )
    scheduler = create_scheduler(
        create_vllm_config(block_size=B, max_num_batched_tokens=256),
        num_blocks=64,
        kv_cache_config=kv_cfg,
        hash_block_size=B,
        scheduler_block_size=B,
    )
    manager = scheduler.kv_cache_manager
    tokens = list(range(6 * B))

    primer = _make_req("primer", tokens, B)
    assert manager.allocate_slots(primer, 4 * B) is not None
    primer.num_computed_tokens = 4 * B
    assert manager.allocate_slots(primer, 2 * B) is not None
    primer.num_computed_tokens = 6 * B
    _, g1_blks = manager.get_blocks("primer").blocks
    evict_ids = (
        {g1_blks[3].block_id}
        if second_kind == "mamba"
        else {
            b.block_id
            for b in manager.block_pool.blocks
            if b.block_hash is not None and get_group_id(b.block_hash) == 1
        }
    )
    manager.free(primer)
    manager.block_pool.evict_blocks(evict_ids)

    probe = _make_req("probe", tokens, B)
    blocks, common, by_group, _ = manager.get_computed_blocks_per_group(probe)
    assert common == 0 and by_group == (5 * B, 0)
    assert len(blocks.blocks[0]) == 5 and len(blocks.blocks[1]) == 0
    assert any(manager.is_block_unmaterialized(b.block_id) for b in blocks.blocks[0])

    manager.new_step_starts()
    blocks2, common2, by_group2, _ = manager.get_computed_blocks_per_group(probe)
    assert common2 == 0 and by_group2 == (5 * B, 0)
    assert not any(
        manager.is_block_unmaterialized(b.block_id) for b in blocks2.blocks[0]
    )
    _drain_and_assert_empty(scheduler)


def test_partial_hash_hits_trim_tail_midblock_truncation_and_aux_cap_order():
    """With enable_partial_hash_hits=True:
    1) Extending past a partial local tail trims the partial block cleanly.
    2) Mid-block truncation works for downward-closed groups and raises for Mamba.
    3) aux_output_connector capping ext_tokens to 0 preserves Mamba's partial tail."""
    init_none_hash(sha256)
    hash_bs, group_bs = 16, 32
    full_spec = AttentionSpec(
        block_size=group_bs, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    mamba_spec = mamba_layer(
        MambaSpec(block_size=group_bs, shapes=((2, 2),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["full_a"], full_spec),
            new_kv_cache_group(["full_b"], full_spec),
            new_kv_cache_group(["mamba"], mamba_spec),
        ],
        prefix_cache_retention_interval=0,
    )
    scheduler = create_scheduler(
        create_vllm_config(block_size=hash_bs, max_num_batched_tokens=256),
        num_blocks=64,
        kv_cache_config=kv_cfg,
        hash_block_size=hash_bs,
        scheduler_block_size=group_bs,
    )
    manager = scheduler.kv_cache_manager
    assert manager.enable_partial_hash_hits is True

    # Part A: Mamba partial checkpoint at 48 (block 0 null) kept when aux caps to 0.
    prefix_48 = list(range(48))
    p48 = _make_req("p48", prefix_48 + [555] * 16, hash_bs)
    assert manager.allocate_slots(p48, 48) is not None
    p48.num_computed_tokens = 48
    assert manager.allocate_slots(p48, 16) is not None
    p48.num_computed_tokens = 64
    manager.free(p48)
    manager.new_step_starts()

    req_aux = _make_req("mamba_cap0", prefix_48 + [999] * 80, hash_bs)
    aux = _CapZeroAuxConnector(manager)
    scheduler.connector = _make_per_group_connector(
        kv_cfg, {req_aux.request_id: (96, True)}, block_size=hash_bs
    )
    scheduler.aux_output_connector = aux
    scheduler.add_request(req_aux)
    so_aux = scheduler.schedule()
    assert aux.cap_calls == 1
    assert so_aux.scheduled_new_reqs[0].num_computed_tokens == 48
    assert not manager.get_blocks(req_aux.request_id).blocks[2][1].is_null
    scheduler.update_from_output(
        so_aux, create_model_runner_output([req_aux], use_eos=True)
    )
    scheduler.aux_output_connector = None
    manager.block_pool.reset_prefix_cache()

    # Part B: Per-group partial hit (32, 48, 32) -> mid-block truncate & CoW-safe trim.
    p64 = _make_req("p64", prefix_48 + [777] * 16, hash_bs)
    assert manager.allocate_slots(p64, 32) is not None
    p64.num_computed_tokens = 32
    assert manager.allocate_slots(p64, 32) is not None
    p64.num_computed_tokens = 64
    g0_blks, g1_blks, g2_blks = manager.get_blocks("p64").blocks
    g0_b1, g1_b0, g1_b1, g2_b1 = (
        g0_blks[1].block_id,
        g1_blks[0].block_id,
        g1_blks[1].block_id,
        g2_blks[1].block_id,
    )
    manager.free(p64)
    manager.new_step_starts()
    manager.block_pool.evict_blocks({g0_b1, g2_b1})

    req = _make_req("r_partial", prefix_48 + list(range(100, 180)), hash_bs)
    blocks, common, by_group, _ = manager.get_computed_blocks_per_group(req)
    assert common == 32 and by_group == (32, 48, 32)

    trunc_32, eff_32 = manager.truncate_computed_blocks_for_target(
        blocks, 32, by_group, block_hashes=req.block_hashes
    )
    assert eff_32 == (32, 32, 32) and all(len(b) == 1 for b in trunc_32.blocks)

    exact_req = _make_req("r_exact", prefix_48 + [777] * 16 + [888] * 64, hash_bs)
    b64, c64, bg64, _ = manager.get_computed_blocks_per_group(exact_req)
    assert c64 == 32 and bg64 == (32, 64, 32)
    t48, eff48 = manager.truncate_computed_blocks_for_target(
        b64, 48, bg64, block_hashes=exact_req.block_hashes
    )
    assert eff48 == (32, 48, 32) and len(t48.blocks[1]) == 2

    with pytest.raises(AssertionError, match="Non-downward-closed group"):
        manager.truncate_computed_blocks_for_target(
            blocks, 16, by_group, block_hashes=req.block_hashes
        )

    shared_g1_b1 = manager.block_pool.blocks[g1_b1]
    manager.block_pool.touch([shared_g1_b1])
    conn = _make_per_group_connector(
        kv_cfg, {req.request_id: (96, False)}, block_size=hash_bs
    )
    scheduler.connector = conn
    scheduler.add_request(req)
    so = scheduler.schedule()
    assert conn.per_group_calls == [(req.request_id, 32, (32, 32, 32))]
    _, req_g1, _ = manager.get_blocks(req.request_id).blocks
    assert req_g1[0].block_id == g1_b0
    assert req_g1[1].block_id != g1_b1 and shared_g1_b1.ref_cnt == 1

    scheduler.update_from_output(so, create_model_runner_output([req], use_eos=True))
    manager.block_pool.free_blocks([shared_g1_b1])
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("case", ["per_group_hit", "ext_zero", "legacy_winner"])
def test_full_report_mode_emits_block_stored_events_without_drops_or_dups(case):
    """kv_cache_report_mode='full' emits BlockStored on per-group hits and
    fallback paths without dropping or duplicating events."""
    B = BLOCK_SIZE
    scheduler = _make_two_full_attn_scheduler(enable_kv_cache_events=True)
    manager = scheduler.kv_cache_manager

    tokens = list(range(8 * B))
    g0_ids, g1_ids = _prime_two_group_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({g1_ids[3]})  # g0=7*B, g1=3*B, common=3*B
    manager.take_events()

    req = _make_req(f"evt_{case}", tokens, B)
    req.kv_cache_report_mode = "full"

    if case == "legacy_winner":
        conn = _make_multi_connector(
            scheduler.kv_cache_config,
            [
                {
                    "kv_connector": "_LegacyScalarTestConnector",
                    "kv_role": "kv_both",
                    "kv_connector_module_path": __name__,
                    "kv_connector_extra_config": {
                        "matched": {req.request_id: (2 * B, False)}
                    },
                },
                {
                    "kv_connector": "_PerGroupTestConnector",
                    "kv_role": "kv_both",
                    "kv_connector_module_path": __name__,
                    "kv_connector_extra_config": {
                        "targets": {req.request_id: (7 * B, False)}
                    },
                },
            ],
        )
    else:
        target = (7 * B, False) if case == "per_group_hit" else (0, False)
        conn = _make_per_group_connector(
            scheduler.kv_cache_config, {req.request_id: target}
        )

    scheduler.connector = conn
    scheduler.add_request(req)
    so = scheduler.schedule()

    events = [e for e in manager.take_events() if isinstance(e, BlockStored)]
    assert len(events) == 4
    hashes_by_event = [len(e.block_hashes) for e in events]
    if case == "per_group_hit":
        # Deferred full-mode reused prefix: g0=7, g1=3; newly cached: g0=1, g1=5.
        assert sorted(hashes_by_event) == [1, 3, 5, 7]
    else:
        # Scalar fallback (ext_zero / legacy_winner): reused g0=3, g1=3; new g0=5, g1=5.
        assert sorted(hashes_by_event) == [3, 3, 5, 5]
    # All 8 prompt block hashes are emitted once per KV cache group (16 total).
    all_hashes = [h for e in events for h in e.block_hashes]
    assert len(all_hashes) == 16 and len(set(all_hashes)) == 8
    assert all(all_hashes.count(h) == 2 for h in set(all_hashes))

    scheduler.update_from_output(so, create_model_runner_output([req], use_eos=True))
    _drain_and_assert_empty(scheduler)


def test_non_hybrid_full_report_mode_does_not_double_emit():
    """Non-hybrid get_computed_blocks_per_group defers full-mode events until
    allocate_slots without duplicating BlockStored events."""
    init_none_hash(sha256)
    B = BLOCK_SIZE
    spec = AttentionSpec(block_size=B, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["layer0"], spec)],
    )
    manager = make_kv_cache_manager(
        kv_cfg,
        max_model_len=256,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=B,
    )
    tokens = list(range(4 * B))
    p = _make_req("p_nh", tokens, B)
    assert manager.allocate_slots(p, len(tokens)) is not None
    manager.free(p)
    manager.take_events()

    q = _make_req("q_nh", tokens, B)
    q.kv_cache_report_mode = "full"
    blocks, common, by_group, _ = manager.get_computed_blocks_per_group(q)
    assert common == 3 * B and by_group == (3 * B,)
    assert manager.take_events() == []
    assert (
        manager.allocate_slots(
            q,
            B,
            num_new_computed_tokens=common,
            new_computed_blocks=blocks,
            num_local_computed_tokens_by_group=by_group,
            emit_cached_block_events=True,
        )
        is not None
    )
    stored = [e for e in manager.take_events() if isinstance(e, BlockStored)]
    assert [len(e.block_hashes) for e in stored] == [3, 1]
    manager.free(q)


def test_host_resident_layout_enabled_and_allocate_slots_contract():
    """Verify host-resident layout per-group support and allocate_slots invariants:
    1) Host-resident tiered layouts use per-group prefix lookup cleanly.
    2) allocate_slots asserts request.num_computed_tokens == 0 when
       num_local_computed_tokens_by_group is passed."""
    init_none_hash(sha256)
    B = BLOCK_SIZE

    # 1. Host-resident tiered layout is now enabled for per-group lookup.
    hb = HISPARSE_BLOCK_SIZE
    host_cfg = make_hisparse_kv_cache_config(64, 32)
    assert host_cfg.host_group_ids
    host_sched = create_scheduler(
        create_vllm_config(block_size=hb, max_num_batched_tokens=256),
        num_blocks=64,
        kv_cache_config=host_cfg,
        hash_block_size=hb,
        scheduler_block_size=hb,
    )
    get_hisparse_coordinator(host_sched.kv_cache_manager)
    assert host_sched.kv_cache_manager.supports_per_group_prefix_allocation is True
    req_h = _make_req("host_enabled", list(range(4 * hb)), hb)
    conn_h = _make_per_group_connector(
        host_cfg, {req_h.request_id: (0, False)}, block_size=hb
    )
    host_sched.connector = conn_h
    host_sched.add_request(req_h)
    so_h = host_sched.schedule()
    assert conn_h.per_group_calls == [(req_h.request_id, 0, (0, 0, 0, 0))]
    assert conn_h.scalar_calls == []
    host_sched.update_from_output(
        so_h, create_model_runner_output([req_h], use_eos=True)
    )
    _drain_and_assert_empty(host_sched)

    # 2. Non-zero request.num_computed_tokens assertion on generic layout.
    gen_sched = _make_two_full_attn_scheduler()
    req_g = _make_req("nonzero_comp", list(range(4 * B)), B)
    req_g.num_computed_tokens = B
    with pytest.raises(AssertionError, match="initial allocation"):
        gen_sched.kv_cache_manager.allocate_slots(
            req_g,
            B,
            num_local_computed_tokens_by_group=(B, B),
        )


def test_dcp_scaled_alignment_and_get_block_ids_from_tokens():
    """With dcp_world_size=2 and mixed group block sizes, alignment and
    get_block_ids_from_tokens respect each manager's effective block size."""
    init_none_hash(sha256)
    hash_bs, dcp = 16, 2
    sharded_bs = hash_bs * dcp
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["target"],
                AttentionSpec(
                    block_size=hash_bs,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    dcp_sharded=True,
                ),
            ),
            new_kv_cache_group(
                ["draft"],
                AttentionSpec(
                    block_size=hash_bs,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    dcp_sharded=False,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cfg,
        max_model_len=512,
        enable_caching=True,
        hash_block_size=hash_bs,
        scheduler_block_size=sharded_bs,
        dcp_world_size=dcp,
    )
    assert manager.align_local_computed_tokens_per_group((48, 48), 32) == (32, 48)
    req = _make_req("dcp_req", list(range(96)), hash_bs)
    assert manager.allocate_slots(req, 96) is not None
    all_ids = manager.get_block_ids("dcp_req")
    assert len(all_ids[0]) == 3 and len(all_ids[1]) == 6
    assert manager.get_block_ids_from_tokens("dcp_req", (32, 48)) == (
        all_ids[0][1:],
        all_ids[1][3:],
    )
    manager.free(req)


@pytest.mark.parametrize("async_load", [True, False])
def test_target_shorter_than_longer_local_group_truncates_and_allows_subblock(
    async_load,
):
    """When target < local_g (including non-hash-block-aligned targets),
    the longer downward-closed group truncates cleanly to target while
    reusing its kept prefix."""
    B = BLOCK_SIZE
    scheduler = _make_two_full_attn_scheduler()
    manager = scheduler.kv_cache_manager
    tokens = list(range(8 * B))

    g0_ids, g1_ids = _prime_two_group_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({g0_ids[0], g1_ids[5]})  # g0=0, g1=5*B
    shared_g1 = [manager.block_pool.blocks[bid] for bid in g1_ids[:5]]
    manager.block_pool.touch(shared_g1)

    # Target = 3*B < local_g1 = 5*B.
    req = _make_req("shorter_target", tokens, B)
    scheduler.connector = _make_per_group_connector(
        scheduler.kv_cache_config, {req.request_id: (3 * B, async_load)}
    )
    scheduler.add_request(req)
    so = scheduler.schedule()

    g0, g1 = manager.get_blocks(req.request_id).blocks
    assert [b.block_id for b in g1[:3]] == g1_ids[:3]
    assert all(b.ref_cnt == 2 for b in shared_g1[:3])
    assert all(b.ref_cnt == 1 for b in shared_g1[3:])

    if async_load:
        scheduler.update_from_output(
            so, create_model_runner_output([], finished_recving={req.request_id})
        )
        so2 = scheduler.schedule()
        assert so2.num_scheduled_tokens[req.request_id] == 5 * B
        scheduler.update_from_output(
            so2, create_model_runner_output([req], use_eos=True)
        )
    else:
        assert so.num_scheduled_tokens[req.request_id] == 5 * B
        scheduler.update_from_output(
            so, create_model_runner_output([req], use_eos=True)
        )

    # Direct sub-hash-block target (20 tokens < local_g1) must not crash.
    manager.block_pool.evict_blocks(
        {
            b.block_id
            for b in manager.block_pool.blocks
            if b.block_hash is not None and get_group_id(b.block_hash) == 0
        }
    )
    probe = _make_req("subblock_target", tokens, B)
    blocks, _, by_group, _ = manager.get_computed_blocks_per_group(probe)
    assert by_group[0] == 0 and by_group[1] >= 5 * B
    assert manager.align_external_prefix_target(20, by_group) == 20
    trunc, eff = manager.truncate_computed_blocks_for_target(
        blocks, 20, by_group, block_hashes=probe.block_hashes
    )
    assert eff == (0, 20) and len(trunc.blocks[1]) == 2

    manager.block_pool.free_blocks(shared_g1)
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("mode", ["sync_recompute", "async_fail"])
def test_per_group_load_failure_recompute_and_async_recovery(mode):
    """Per-group sync failure under policy='recompute' and async failure via
    failed_recving both preserve healthy bystanders and leave zero leaks."""
    B = BLOCK_SIZE
    scheduler = _make_two_full_attn_scheduler(kv_load_failure_policy="recompute")
    manager = scheduler.kv_cache_manager
    tokens = list(range(8 * B))

    g0_ids, g1_ids = _prime_two_group_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({g0_ids[0], g1_ids[3]})
    shared_g1 = [manager.block_pool.blocks[bid] for bid in g1_ids[:3]]
    manager.block_pool.touch(shared_g1)

    req = _make_req(f"fail_{mode}", tokens, B)
    is_async = mode == "async_fail"
    conn = _make_per_group_connector(
        scheduler.kv_cache_config, {req.request_id: (7 * B, is_async)}
    )
    scheduler.connector = conn
    scheduler.add_request(req)
    so1 = scheduler.schedule()

    if is_async:
        scheduler.update_from_output(
            so1,
            create_model_runner_output(
                [], finished_recving={req.request_id}, failed_recving={req.request_id}
            ),
        )
        # Async load failure transitions on the next schedule() step.
        so2 = scheduler.schedule()
        assert req.status == RequestStatus.RUNNING
        assert so2.num_scheduled_tokens[req.request_id] == len(tokens)
    else:
        scheduler.update_from_output(
            so1,
            create_model_runner_output(
                [req], token_id=9, failed_sync_recving={req.request_id}
            ),
        )
        assert req.status == RequestStatus.PREEMPTED
        so2 = scheduler.schedule()
        assert so2.num_scheduled_tokens[req.request_id] == len(tokens)
    assert all(b.ref_cnt == 1 and b.block_hash is not None for b in shared_g1)

    scheduler.update_from_output(so2, create_model_runner_output([req], use_eos=True))
    manager.block_pool.free_blocks(shared_g1)
    _drain_and_assert_empty(scheduler)


def test_multi_connector_child0_hit_child1_pending_cleans_selection_and_swa_mamba():
    """Verify:
    1) MultiConnector pops _requests_to_connector if child 0 hits and child 1
       returns pending (None).
    2) SWA+Mamba hybrid without FullAttention reconciles cleanly."""
    init_none_hash(sha256)
    B = BLOCK_SIZE
    full_spec = AttentionSpec(
        block_size=B, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["swa"], sliding_window_layer(full_spec, 2 * B)),
            new_kv_cache_group(
                ["mamba"],
                mamba_layer(
                    MambaSpec(block_size=B, shapes=((1, 1),), dtypes=(torch.float32,)),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )
    scheduler = create_scheduler(
        create_vllm_config(block_size=B, max_num_batched_tokens=256),
        num_blocks=64,
        kv_cache_config=kv_cfg,
        hash_block_size=B,
        scheduler_block_size=B,
    )
    tokens = list(range(6 * B))
    req = _make_req("pend_c1", tokens, B)
    mc = _make_multi_connector(
        kv_cfg,
        [
            {
                "kv_connector": "_LegacyScalarTestConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": __name__,
                "kv_connector_extra_config": {
                    "matched": {req.request_id: (4 * B, False)}
                },
            },
            {
                "kv_connector": "_PerGroupTestConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": __name__,
                "kv_connector_extra_config": {
                    "targets": {req.request_id: (None, True)}
                },
            },
        ],
    )
    scheduler.connector = mc
    scheduler.add_request(req)
    so = scheduler.schedule()
    assert so.total_num_scheduled_tokens == 0
    assert mc.uses_per_group_local_hits(req) is False

    # Verify SWA+Mamba coordinator with empty _downward_closed_groups works.
    blocks, common, by_group, _ = (
        scheduler.kv_cache_manager.get_computed_blocks_per_group(req)
    )
    assert common == 0 and by_group == (0, 0)
    assert all(len(b) == 0 for b in blocks.blocks)
    scheduler.finish_requests([req.request_id], RequestStatus.FINISHED_ABORTED)
    _drain_and_assert_empty(scheduler)


def test_prefix_lm_scheduler_caps_per_group_lookup_and_pins_boundary():
    """PrefixLMScheduler must cap per-group local hits at prefix_lm_len and
    pin shared_prefix_boundary instead of bypassing PrefixLM constraints."""
    init_none_hash(sha256)
    B = BLOCK_SIZE
    full_spec = AttentionSpec(
        block_size=B, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["full"], full_spec),
            new_kv_cache_group(["swa"], sliding_window_layer(full_spec, 2 * B)),
        ],
    )
    vllm_config = create_vllm_config(block_size=B, max_num_batched_tokens=256)
    vllm_config.cache_config.num_gpu_blocks = 64
    scheduler = PrefixLMScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cfg,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=B,
    )
    prefix_len = 2 * B
    shared_prefix = list(range(prefix_len))
    shared_suffix = list(range(100, 100 + 3 * B))
    salt = prefix_lm_salt(shared_prefix, None)

    def _make_plm_req(req_id: str, tail_token: int) -> Request:
        sp = SamplingParams(max_tokens=1, extra_args={PREFIX_LM_LEN: prefix_len})
        sp.update_from_generation_config({}, eos_token_id=EOS_TOKEN_ID)
        return Request(
            request_id=req_id,
            prompt_token_ids=shared_prefix + shared_suffix + [tail_token] * B,
            sampling_params=sp,
            pooling_params=None,
            cache_salt=salt,
            block_hasher=get_request_block_hasher(B, sha256),
        )

    conn = _make_per_group_connector(kv_cfg, {})
    scheduler.connector = conn

    # Request 1 populates blocks well past prefix_len (all 6*B tokens).
    req1 = _make_plm_req("plm_1", tail_token=500)
    scheduler.add_request(req1)
    so1 = scheduler.schedule()
    scheduler.update_from_output(so1, create_model_runner_output([req1], use_eos=True))

    # Request 2 shares prefix_len + 3*B tokens past prefix_len, with a different
    # final tail. Per-group lookup MUST be capped at prefix_len = 2*B (never 5*B)
    # and shared_prefix_boundary MUST be pinned at prefix_len.
    req2 = _make_plm_req("plm_2", tail_token=600)
    scheduler.add_request(req2)
    so2 = scheduler.schedule()
    assert conn.per_group_calls[-1] == (
        req2.request_id,
        prefix_len,
        (prefix_len, prefix_len),
    )
    assert req2.shared_prefix_boundary == prefix_len
    assert so2.scheduled_new_reqs[0].num_computed_tokens == prefix_len
    scheduler.update_from_output(so2, create_model_runner_output([req2], use_eos=True))
    _drain_and_assert_empty(scheduler)


def test_concurrent_sync_loader_failure_protects_bystander_shared_apc():
    """When loader_B hits loader_A's failed sync-loaded group-0 blocks AND a
    bystander's valid local group-1 APC blocks in the same step, failing
    loader_A must evict loader_B's suffix without evicting bystander's APC."""
    B = BLOCK_SIZE
    scheduler = _make_two_full_attn_scheduler(
        kv_load_failure_policy="fail", max_num_batched_tokens=512
    )
    manager = scheduler.kv_cache_manager
    tokens = list(range(8 * B))

    g0_ids, g1_ids = _prime_two_group_prefix(scheduler, tokens)
    manager.block_pool.evict_blocks({*g0_ids, *g1_ids[3:]})
    bystander = _make_req("bystander", tokens[: 3 * B] + [999] * B, B)
    conn = _make_per_group_connector(
        scheduler.kv_cache_config, {bystander.request_id: (3 * B, False)}
    )
    scheduler.connector = conn
    scheduler.add_request(bystander)
    so0 = scheduler.schedule()
    by_g0, by_g1 = manager.get_blocks(bystander.request_id).blocks
    assert [b.block_id for b in by_g1[:3]] == g1_ids[:3]
    scheduler.update_from_output(
        so0, create_model_runner_output([bystander], token_id=7)
    )
    manager.block_pool.evict_blocks({by_g0[0].block_id})

    # Same step: loader_A loads (0, 3*B) -> 4*B and caches g0[0..3] & g1[3];
    # loader_B immediately hits loader_A's g0[0..3] + bystander's g1[0..2] +
    # loader_A's g1[3] -> (4*B, 4*B), then sync-loads [4*B..7*B) to reach 7*B.
    loader_a = _make_req("loader_a", tokens[: 4 * B] + [777] * B, B)
    loader_b = _make_req("loader_b", tokens[: 7 * B] + [888] * B, B)
    conn.targets[loader_a.request_id] = (4 * B, False)
    conn.targets[loader_b.request_id] = (7 * B, False)
    scheduler.add_request(loader_a)
    scheduler.add_request(loader_b)
    so1 = scheduler.schedule()
    assert conn.per_group_calls[-2] == (loader_a.request_id, 0, (0, 3 * B))
    assert conn.per_group_calls[-1] == (loader_b.request_id, 4 * B, (4 * B, 4 * B))

    _, b_g1 = manager.get_blocks(loader_b.request_id).blocks
    b_g1_tail_ids = [b.block_id for b in b_g1[4:7]]

    # Only loader_a reports failed_sync_recving; loader_b is tainted via g0[0..6].
    scheduler.update_from_output(
        so1,
        create_model_runner_output(
            [bystander, loader_a, loader_b],
            token_id=8,
            failed_sync_recving={loader_a.request_id},
        ),
    )

    assert loader_a.status == RequestStatus.FINISHED_ERROR
    assert loader_b.status == RequestStatus.FINISHED_ERROR
    assert all(
        manager.block_pool.blocks[bid].block_hash is None for bid in b_g1_tail_ids
    )
    # Bystander's shared group-1 APC blocks [0..2] MUST remain intact.
    assert bystander.status == RequestStatus.RUNNING
    assert all(
        manager.block_pool.blocks[bid].block_hash is not None for bid in g1_ids[:3]
    )

    so2 = scheduler.schedule()
    scheduler.update_from_output(
        so2, create_model_runner_output([bystander], use_eos=True)
    )
    _drain_and_assert_empty(scheduler)
