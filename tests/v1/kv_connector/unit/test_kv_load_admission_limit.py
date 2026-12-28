# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import ECTransferConfig, KVTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
    resolve_max_recompute_tokens,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MLAAttentionSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from .utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)

pytestmark = pytest.mark.cpu_test


class _DummyMetadata(KVConnectorMetadata):
    pass


class _DummyECMetadata(ECConnectorMetadata):
    pass


class _StubECConnector(ECConnectorBase):
    """Minimal ECConnectorBase recording ensure_cache_available calls."""

    def __init__(self, vllm_config):
        super().__init__(vllm_config, ECConnectorRole.SCHEDULER)
        self.checked_request_ids: list[str] = []

    def start_load_caches(self, encoder_cache, **kwargs):
        pass

    def save_caches(self, encoder_cache, mm_hash, **kwargs):
        pass

    def has_cache_item(self, identifier: str) -> bool:
        return True

    def ensure_cache_available(
        self, request: Request, num_computed_tokens: int
    ) -> bool:
        self.checked_request_ids.append(request.request_id)
        return True

    def update_state_after_alloc(self, request: Request, index: int):
        pass

    def build_connector_meta(self, scheduler_output) -> ECConnectorMetadata:
        return _DummyECMetadata()


class _LimitConnector(KVConnectorBase_V1, SupportsHMA):
    """Minimal KVConnectorBase_V1 subclass for admission-limit tests."""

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
        self.limits: dict[str, Any] = dict(extra.get("limits", {}))
        self.default_limit: Any = extra.get("default_limit", None)
        self.loaded_groups: tuple[int, ...] = tuple(extra.get("loaded_groups", (0,)))
        self.clear_matched_on_alloc: bool = bool(
            extra.get("clear_matched_on_alloc", False)
        )
        self.lookup_calls: list[tuple[str, int]] = []
        self.alloc_calls: list[tuple[str, int]] = []
        self.finished_calls: list[tuple[str, RequestStatus]] = []

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        self.lookup_calls.append((request.request_id, num_computed_tokens))
        return self.matched.get(request.request_id, (0, False))

    def get_max_recompute_tokens(self, request: Request) -> int | None:
        return self.limits.get(request.request_id, self.default_limit)

    def get_loaded_kv_cache_group_ids_for_prefix(
        self, request: Request, end_token: int
    ) -> tuple[int, ...]:
        return self.loaded_groups

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.alloc_calls.append((request.request_id, num_external_tokens))
        if self.clear_matched_on_alloc:
            self.matched.pop(request.request_id, None)

    def build_connector_meta(self, scheduler_output):
        return _DummyMetadata()

    def request_finished(self, request, block_ids):
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(self, request, block_ids):
        self.finished_calls.append((request.request_id, request.status))
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


def _make_limit_connector(
    *,
    matched: dict[str, tuple[int | None, bool]] | None = None,
    limits: dict[str, Any] | None = None,
    default_limit: Any = None,
    loaded_groups: tuple[int, ...] = (0,),
    clear_matched_on_alloc: bool = False,
    block_size: int = 16,
) -> _LimitConnector:
    vllm_config = create_vllm_config(block_size=block_size)
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="_LimitConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "matched": matched or {},
            "limits": limits or {},
            "default_limit": default_limit,
            "loaded_groups": loaded_groups,
            "clear_matched_on_alloc": clear_matched_on_alloc,
        },
    )
    kv_cfg = make_kv_cache_config(block_size=block_size, num_blocks=20)
    return _LimitConnector(vllm_config, KVConnectorRole.SCHEDULER, kv_cfg)


def _make_multi_connector(
    children_extra: list[dict[str, Any]],
    *,
    load_policy: str | None = None,
    block_size: int = 16,
) -> MultiConnector:
    module_path = _LimitConnector.__module__
    extra_config: dict[str, Any] = {
        "connectors": [
            {
                "kv_connector": "_LimitConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": module_path,
                "kv_connector_extra_config": child,
            }
            for child in children_extra
        ]
    }
    if load_policy is not None:
        extra_config["load_policy"] = load_policy
    vllm_config = create_vllm_config(block_size=block_size)
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    kv_cfg = make_kv_cache_config(block_size=block_size, num_blocks=20)
    return MultiConnector(vllm_config, KVConnectorRole.SCHEDULER, kv_cfg)


def _create_test_scheduler(
    *,
    async_scheduling: bool = False,
    kv_load_failure_policy: str = "recompute",
    block_size: int = 16,
    num_blocks: int = 20,
    max_num_seqs: int = 8,
):
    vllm_config = create_vllm_config(
        block_size=block_size,
        kv_load_failure_policy=kv_load_failure_policy,
        max_num_seqs=max_num_seqs,
    )
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    if async_scheduling:
        vllm_config.cache_config.num_gpu_blocks = num_blocks
        kv_cfg = make_kv_cache_config(block_size=block_size, num_blocks=num_blocks)
        return AsyncScheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cfg,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=block_size,
        )
    return create_scheduler(vllm_config, num_blocks=num_blocks)


def _create_swa_replay_scheduler(*, window: int, block_size: int = 16) -> Scheduler:
    vllm_config = create_vllm_config(block_size=block_size)
    vllm_config.cache_config.num_gpu_blocks = 32
    kv_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                SlidingWindowManager.layer_config(
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                    sliding_window=window,
                    bounded_replay=True,
                ),
            ),
        ],
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cfg,
        block_size=block_size,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    assert scheduler.prefix_replay_tokens == window
    return scheduler


def _drain_and_assert_empty(scheduler):
    if scheduler.finished_req_ids:
        so = scheduler.schedule()
        assert so.total_num_scheduled_tokens == 0
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("limit", [None, 0, 1, 16, 1024])
def test_resolve_max_recompute_tokens_valid(limit):
    req = create_request(request_id=0, num_tokens=32)
    conn = _make_limit_connector(default_limit=limit)
    assert resolve_max_recompute_tokens(conn, req) == limit


@pytest.mark.parametrize("bad_limit", [True, False, -1, 1.5, "8", object()])
def test_resolve_max_recompute_tokens_invalid_raises(bad_limit):
    req = create_request(request_id=0, num_tokens=32)
    conn = _make_limit_connector(default_limit=bad_limit)
    with pytest.raises(ValueError, match="get_max_recompute_tokens"):
        resolve_max_recompute_tokens(conn, req)


def test_multi_connector_max_recompute_aggregation_and_validation():
    req = create_request(request_id=0, num_tokens=64)

    mc_none = _make_multi_connector([{"default_limit": None}, {"default_limit": None}])
    assert mc_none.get_max_recompute_tokens(req) is None

    mc_min = _make_multi_connector(
        [{"default_limit": None}, {"default_limit": 16}, {"default_limit": 4}]
    )
    assert mc_min.get_max_recompute_tokens(req) == 4
    assert mc_min.get_num_new_matched_tokens(req, 0) == (0, False)
    assert mc_min.get_max_recompute_tokens(req) == 4

    # Invalid child value must not be masked by a tighter 0 from another child.
    for bad_child in (True, -1, "4"):
        mc_bad = _make_multi_connector(
            [{"default_limit": bad_child}, {"default_limit": 0}]
        )
        with pytest.raises(ValueError, match="get_max_recompute_tokens"):
            mc_bad.get_max_recompute_tokens(req)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_admission_rejects_miss_and_short_coverage_without_alloc(async_scheduling):
    """Requests exceeding max_recompute_tokens fail cleanly with zero block alloc."""
    scheduler = _create_test_scheduler(async_scheduling=async_scheduling)
    r_miss = create_request(request_id=1, num_tokens=64, max_tokens=1)
    r_short = create_request(request_id=2, num_tokens=64, max_tokens=1)
    r_exact = create_request(request_id=3, num_tokens=64, max_tokens=1)
    r_opt = create_request(request_id=4, num_tokens=64, max_tokens=1)

    conn = _make_limit_connector(
        matched={
            r_miss.request_id: (0, False),
            r_short.request_id: (32, True),  # 64 - 32 = 32 > 16 -> reject
            r_exact.request_id: (48, True),  # 64 - 48 = 16 <= 16 -> admit
            r_opt.request_id: (0, False),  # limit=None -> admit
        },
        limits={
            r_miss.request_id: 16,
            r_short.request_id: 16,
            r_exact.request_id: 16,
            r_opt.request_id: None,
        },
    )
    scheduler.connector = conn
    pool = scheduler.kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()

    for req in (r_miss, r_short, r_exact, r_opt):
        scheduler.add_request(req)

    so = scheduler.schedule()
    assert r_miss.request_id not in so.num_scheduled_tokens
    assert r_short.request_id not in so.num_scheduled_tokens
    assert (r_miss.request_id, 0) not in conn.alloc_calls
    assert (r_short.request_id, 32) not in conn.alloc_calls
    assert r_exact.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r_opt.request_id in so.num_scheduled_tokens

    # Under async scheduling, a second schedule() before update_from_output()
    # must not re-query the connector for already-rejected requests.
    so2 = scheduler.schedule() if async_scheduling else None
    if async_scheduling:
        assert [rid for rid, _ in conn.lookup_calls if rid == r_miss.request_id] == [
            r_miss.request_id
        ]
        assert [rid for rid, _ in conn.lookup_calls if rid == r_short.request_id] == [
            r_short.request_id
        ]

    eco = scheduler.update_from_output(
        so,
        create_model_runner_output(
            [r_opt], use_eos=True, finished_recving={r_exact.request_id}
        ),
    )
    outs = {o.request_id: o for o in eco[0].outputs}
    for rid in (r_miss.request_id, r_short.request_id):
        assert outs[rid].finish_reason == FinishReason.ERROR
        assert outs[rid].new_token_ids == []
        assert outs[rid].error is not None
        assert outs[rid].error.code == "kv_recompute_limit_exceeded"
        assert outs[rid].error.retryable is True
        assert (rid, RequestStatus.FINISHED_ERROR) in conn.finished_calls
    assert outs[r_opt.request_id].finish_reason == FinishReason.STOP

    if so2 is not None:
        scheduler.update_from_output(so2, create_model_runner_output([]))

    so3 = scheduler.schedule()
    assert r_exact.request_id in so3.num_scheduled_tokens
    eco3 = scheduler.update_from_output(
        so3, create_model_runner_output([r_exact], use_eos=True)
    )
    assert eco3[0].outputs[0].finish_reason == FinishReason.STOP
    assert pool.get_num_free_blocks() == free_before
    _drain_and_assert_empty(scheduler)


def test_pending_lookup_waits_then_rejects_zero_token_step():
    """Pending lookup (ext_tokens=None) waits; once settled as a miss, a
    0-token step rejects with zero block allocation."""
    scheduler = _create_test_scheduler()
    req = create_request(request_id=0, num_tokens=64, max_tokens=1)
    conn = _make_limit_connector(
        matched={req.request_id: (None, False)}, limits={req.request_id: 16}
    )
    scheduler.connector = conn
    pool = scheduler.kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    scheduler.add_request(req)

    so1 = scheduler.schedule()
    assert so1.total_num_scheduled_tokens == 0
    assert pool.get_num_free_blocks() == free_before
    eco1 = scheduler.update_from_output(so1, create_model_runner_output([]))
    assert not eco1[0].outputs if 0 in eco1 else True

    conn.matched[req.request_id] = (0, False)
    so2 = scheduler.schedule()
    assert so2.total_num_scheduled_tokens == 0
    assert pool.get_num_free_blocks() == free_before
    assert conn.alloc_calls == []
    eco2 = scheduler.update_from_output(so2, create_model_runner_output([]))
    out = eco2[0].outputs[0]
    assert out.finish_reason == FinishReason.ERROR
    assert out.error is not None
    assert out.error.code == "kv_recompute_limit_exceeded"
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("num_tokens", [1, 64])
def test_full_prompt_async_handoff_limit_zero_succeeds_after_logit_rewind(num_tokens):
    """Full-prompt async handoff with limit=0 survives the 1-token logit rewind,
    including 1-token prompts where rewind brings num_computed_tokens to 0."""
    scheduler = _create_test_scheduler()
    req = create_request(request_id=0, num_tokens=num_tokens, max_tokens=1)
    conn = _make_limit_connector(
        matched={req.request_id: (num_tokens, True)},
        limits={req.request_id: 0},
        clear_matched_on_alloc=True,
    )
    scheduler.connector = conn
    scheduler.add_request(req)

    so1 = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    scheduler.update_from_output(
        so1, create_model_runner_output([], finished_recving={req.request_id})
    )
    so2 = scheduler.schedule()
    assert so2.num_scheduled_tokens.get(req.request_id) == 1

    eco2 = scheduler.update_from_output(
        so2, create_model_runner_output([req], use_eos=True)
    )
    assert eco2[0].outputs[0].finish_reason == FinishReason.STOP
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize(
    ("limit", "expect_error", "async_scheduling"),
    [(16, True, False), (48, False, False), (16, True, True)],
)
def test_partial_async_load_failure_enforces_max_recompute(
    limit, expect_error, async_scheduling
):
    """Partial async failure leaving a valid prefix re-checks max_recompute_tokens."""
    scheduler = _create_test_scheduler(
        async_scheduling=async_scheduling, kv_load_failure_policy="recompute"
    )
    req = create_request(request_id=0, num_tokens=64, max_tokens=1)
    conn = _make_limit_connector(
        matched={req.request_id: (48, True)}, limits={req.request_id: limit}
    )
    scheduler.connector = conn
    pool = scheduler.kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    scheduler.add_request(req)

    so1 = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    req_blocks = scheduler.kv_cache_manager.get_block_ids(req.request_id)[0]
    scheduler.update_from_output(
        so1,
        create_model_runner_output(
            [], finished_recving={req.request_id}, invalid_block_ids={req_blocks[1]}
        ),
    )
    assert req.num_computed_tokens == 16

    so2 = scheduler.schedule()
    if expect_error:
        assert req.request_id not in so2.num_scheduled_tokens
        so3 = scheduler.schedule() if async_scheduling else None
        eco2 = scheduler.update_from_output(so2, create_model_runner_output([]))
        out = eco2[0].outputs[0]
        assert out.finish_reason == FinishReason.ERROR
        assert out.error is not None
        assert out.error.code == "kv_recompute_limit_exceeded"
        if so3 is not None:
            scheduler.update_from_output(so3, create_model_runner_output([]))
    else:
        assert so2.num_scheduled_tokens.get(req.request_id) == 48
        eco2 = scheduler.update_from_output(
            so2, create_model_runner_output([req], use_eos=True)
        )
        assert eco2[0].outputs[0].finish_reason == FinishReason.STOP
    assert pool.get_num_free_blocks() == free_before
    _drain_and_assert_empty(scheduler)


def test_real_preemption_reentry_counts_decoded_tokens_against_limit():
    """After real block-pressure preemption + cache miss, remaining tokens
    include previously decoded output tokens."""
    # 7 usable blocks (block 0 is null): req_holder (running[0]) + req_victim
    # (running[1]) fill all 7 blocks, and req_victim's next decode token
    # triggers real FCFS preemption of req_victim.
    scheduler = _create_test_scheduler(block_size=16, num_blocks=8)
    req_holder = create_request(request_id=0, num_tokens=48, max_tokens=5)
    req_victim = create_request(request_id=1, num_tokens=48, max_tokens=5)
    conn = _make_limit_connector(
        matched={req_holder.request_id: (0, False), req_victim.request_id: (32, True)},
        limits={req_holder.request_id: None, req_victim.request_id: 16},
    )
    scheduler.connector = conn
    scheduler.add_request(req_holder)
    scheduler.add_request(req_victim)

    # Step 1: req_holder prefills (3 blocks, +1 decoded -> 49 tokens);
    # req_victim starts async recv (2 blocks) and finishes transfer.
    so1 = scheduler.schedule()
    assert req_victim.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(
        so1,
        create_model_runner_output(
            [req_holder], token_id=42, finished_recving={req_victim.request_id}
        ),
    )

    # Step 2: req_holder allocates 4th block; req_victim prefills last 16 tokens
    # (3 blocks, 4 + 3 = 7) and emits 1 token -> req_victim.num_tokens == 49.
    so2 = scheduler.schedule()
    assert so2.num_scheduled_tokens.get(req_victim.request_id) == 16
    scheduler.update_from_output(
        so2, create_model_runner_output([req_holder, req_victim], token_id=99)
    )
    assert req_victim.num_tokens == 49

    # Step 3: req_victim needs a 4th block (4 + 4 = 8 > 7) -> real preemption.
    conn.matched[req_victim.request_id] = (0, False)
    so3 = scheduler.schedule()
    assert req_victim.status == RequestStatus.PREEMPTED
    scheduler.update_from_output(
        so3, create_model_runner_output([req_holder], use_eos=True)
    )

    # Step 4: local cache evicted + remote miss -> 49 > 16 -> rejected.
    scheduler.kv_cache_manager.reset_prefix_cache()
    so4 = scheduler.schedule()
    assert req_victim.request_id not in so4.num_scheduled_tokens
    eco4 = scheduler.update_from_output(so4, create_model_runner_output([]))
    out = eco4[0].outputs[0]
    assert out.finish_reason == FinishReason.ERROR
    assert out.error is not None
    assert "49 tokens" in out.error.message
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize(
    ("window", "matched_tokens", "loaded_groups", "limit", "expect_error"),
    [
        # 48 matched, replay=16, window NOT loaded -> effective=32 -> rem=32 > 16.
        (16, 48, (0,), 16, True),
        # 48 matched, replay=16, window IS loaded -> effective=48 -> rem=16 <= 16.
        (16, 48, (0, 1), 16, False),
        # 16 matched <= replay=32, window NOT loaded -> hit dropped -> rem=64 > 48.
        (32, 16, (0,), 48, True),
    ],
)
def test_swa_bounded_replay_counted_against_max_recompute(
    window, matched_tokens, loaded_groups, limit, expect_error
):
    """Real SlidingWindowManager(bounded_replay=True) replay rewind reduces
    effective_computed_tokens (or drops short hits) before enforcing the limit."""
    scheduler = _create_swa_replay_scheduler(window=window)
    req = create_request(request_id=0, num_tokens=64, max_tokens=1)
    conn = _make_limit_connector(
        matched={req.request_id: (matched_tokens, False)},
        limits={req.request_id: limit},
        loaded_groups=loaded_groups,
    )
    scheduler.connector = conn
    scheduler.add_request(req)

    so = scheduler.schedule()
    if expect_error:
        assert req.request_id not in so.num_scheduled_tokens
        eco = scheduler.update_from_output(so, create_model_runner_output([]))
        assert eco[0].outputs[0].finish_reason == FinishReason.ERROR
    else:
        assert so.num_scheduled_tokens.get(req.request_id) == 16
        eco = scheduler.update_from_output(
            so, create_model_runner_output([req], use_eos=True)
        )
        assert eco[0].outputs[0].finish_reason == FinishReason.STOP
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("load_policy", [None, "range_aware"])
def test_multi_connector_miss_enforces_required_child_limit(load_policy):
    """Strictest child limit rejects even when another child has a partial hit."""
    scheduler = _create_test_scheduler()
    req = create_request(request_id=0, num_tokens=64, max_tokens=1)
    mc = _make_multi_connector(
        [
            {"matched": {req.request_id: (0, False)}, "limits": {req.request_id: 16}},
            {"matched": {req.request_id: (32, True)}, "limits": {req.request_id: None}},
        ],
        load_policy=load_policy,
    )
    scheduler.connector = mc
    pool = scheduler.kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    scheduler.add_request(req)

    so = scheduler.schedule()
    assert req.request_id not in so.num_scheduled_tokens
    assert pool.get_num_free_blocks() == free_before
    eco = scheduler.update_from_output(so, create_model_runner_output([]))
    assert eco[0].outputs[0].finish_reason == FinishReason.ERROR
    _drain_and_assert_empty(scheduler)


def test_abort_before_error_drain_leaves_no_stale_error():
    """Aborting a rejected request before update_from_output emits no stale error."""
    scheduler = _create_test_scheduler(async_scheduling=True)
    req = create_request(request_id=0, num_tokens=64, max_tokens=1)
    conn = _make_limit_connector(
        matched={req.request_id: (0, False)}, limits={req.request_id: 1}
    )
    scheduler.connector = conn
    scheduler.add_request(req)

    so = scheduler.schedule()
    scheduler.finish_requests([req.request_id], RequestStatus.FINISHED_ABORTED)
    eco = scheduler.update_from_output(so, create_model_runner_output([]))
    assert not eco[0].outputs if 0 in eco else True
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("has_local_prefix", [False, True])
def test_full_async_failure_reentry_uses_local_cache_or_rejects(has_local_prefix):
    """Full async load failure falls back to local prefix cache before checking."""
    scheduler = _create_test_scheduler(kv_load_failure_policy="recompute")
    if has_local_prefix:
        primer = create_request(
            request_id=10, num_tokens=64, common_prefix_len=48, max_tokens=1
        )
        scheduler.connector = _make_limit_connector()
        scheduler.add_request(primer)
        so_p = scheduler.schedule()
        scheduler.update_from_output(
            so_p, create_model_runner_output([primer], use_eos=True)
        )
        if scheduler.finished_req_ids:
            scheduler.schedule()

    req = create_request(
        request_id=11, num_tokens=64, common_prefix_len=48, max_tokens=1
    )
    ext_delta = 16 if has_local_prefix else 48
    scheduler.connector = _make_limit_connector(
        matched={req.request_id: (ext_delta, True)}, limits={req.request_id: 16}
    )
    scheduler.add_request(req)

    so1 = scheduler.schedule()
    scheduler.update_from_output(
        so1,
        create_model_runner_output(
            [], finished_recving={req.request_id}, failed_recving={req.request_id}
        ),
    )
    so2 = scheduler.schedule()
    if has_local_prefix:
        assert so2.num_scheduled_tokens.get(req.request_id) == 16
        eco2 = scheduler.update_from_output(
            so2, create_model_runner_output([req], use_eos=True)
        )
        assert eco2[0].outputs[0].finish_reason == FinishReason.STOP
    else:
        assert req.request_id not in so2.num_scheduled_tokens
        eco2 = scheduler.update_from_output(so2, create_model_runner_output([]))
        assert eco2[0].outputs[0].finish_reason == FinishReason.ERROR
    _drain_and_assert_empty(scheduler)


@pytest.mark.parametrize("report_by", ["request", "block"])
def test_sync_load_failure_preemption_reentry_enforces_limit(report_by):
    """Sync KV load failure preempts with skip_reading_external_kv; re-entry
    rejects when local cache alone cannot satisfy max_recompute_tokens."""
    scheduler = _create_test_scheduler(kv_load_failure_policy="recompute")
    req = create_request(request_id=0, num_tokens=64, max_tokens=1)
    scheduler.connector = _make_limit_connector(
        matched={req.request_id: (48, False)}, limits={req.request_id: 16}
    )
    scheduler.add_request(req)

    so1 = scheduler.schedule()
    assert so1.num_scheduled_tokens.get(req.request_id) == 16
    req_blocks = scheduler.kv_cache_manager.get_block_ids(req.request_id)[0]
    mro1 = (
        create_model_runner_output([req], failed_sync_recving={req.request_id})
        if report_by == "request"
        else create_model_runner_output([req], invalid_block_ids={req_blocks[0]})
    )
    scheduler.update_from_output(so1, mro1)
    assert req.status == RequestStatus.PREEMPTED

    so2 = scheduler.schedule()
    assert req.request_id not in so2.num_scheduled_tokens
    eco2 = scheduler.update_from_output(so2, create_model_runner_output([]))
    assert eco2[0].outputs[0].finish_reason == FinishReason.ERROR
    _drain_and_assert_empty(scheduler)


def test_rejected_multimodal_request_skips_ec_transfer_while_admitted_checks_ec():
    """Rejected multimodal requests fail before _ec_transfer_pending."""
    scheduler = _create_test_scheduler()
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=64)
    r_reject = create_request(request_id=20, num_tokens=64, max_tokens=1)
    r_admit = create_request(request_id=21, num_tokens=64, max_tokens=1)
    for idx, req in enumerate((r_reject, r_admit)):
        req.mm_features = [
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=PlaceholderRange(offset=0, length=4),
                identifier=f"mm-{idx}",
                modality="image",
            )
        ]

    scheduler.connector = _make_limit_connector(
        matched={r_reject.request_id: (0, False), r_admit.request_id: (48, True)},
        limits={r_reject.request_id: 16, r_admit.request_id: 16},
    )
    scheduler.vllm_config.ec_transfer_config = ECTransferConfig(
        ec_connector="_StubECConnector",
        ec_role="ec_consumer",
    )
    ec_connector = _StubECConnector(scheduler.vllm_config)
    scheduler.ec_connector = ec_connector
    scheduler.add_request(r_reject)
    scheduler.add_request(r_admit)

    so = scheduler.schedule()
    assert ec_connector.checked_request_ids == [r_admit.request_id]
    assert r_admit.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    eco = scheduler.update_from_output(
        so, create_model_runner_output([], finished_recving={r_admit.request_id})
    )
    assert eco[0].outputs[0].request_id == r_reject.request_id
    assert eco[0].outputs[0].finish_reason == FinishReason.ERROR

    so2 = scheduler.schedule()
    eco2 = scheduler.update_from_output(
        so2, create_model_runner_output([r_admit], use_eos=True)
    )
    assert eco2[0].outputs[0].finish_reason == FinishReason.STOP
    _drain_and_assert_empty(scheduler)
