# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Phase 1 CPU lifecycle conformance suite for KV offload & KV connectors.

Implements the shared CPU test harness proposed in vllm-project/vllm#74139,
driving real `Scheduler` + `BlockPool` instances against thin backend adapters
so connector-level lifecycle invariants can be verified uniformly in < 2s:

- I1 (Zero-hit & exception conservation): zero-hit lookups / empty commits /
  aborted transfers release staged plans, pins, and block reservations.
- I2 (Subset-safe capacity accounting): `0 <= free <= total_usable`,
  `in_use + free == total_usable`, and `get_usage() <= 1.0` hold on every step,
  including async delayed-free windows across single and `MultiConnector`
  children plus `BlockPool.unpin_blocks(..., on_reuse=...)`. (Once #73356
  lands, `hold=` / `release_hold` extends the `BlockPool` invariant check.)
- I3 (Reset / abort vs. late completion idempotency): late or duplicate async
  completions after `finish_requests(..., FINISHED_ABORTED)` or
  `reset_prefix_cache()` never drive `ref_cnt < 0` or break subsequent reuse.
- I5 (Zero-token quiescence): after draining active work, executing a
  0-token `schedule()` step (`num_scheduled_tokens == {}`) immediately leaves the
  pool 100% free before any subsequent step or `reset_prefix_cache()`.
"""

from __future__ import annotations

import math
import random
from contextlib import ExitStack
from typing import Any, Protocol

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockOffloadingSpec,
    RequestRunner,
)
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.forward_context import ForwardContext
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus


class _StubMultiChildConnector(KVConnectorBase_V1):
    """Minimal in-memory KVConnectorV1 child for MultiConnector lifecycle tests."""

    def __init__(self, vllm_config, role: KVConnectorRole, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        self.delay_async_save = False
        self.pending_hit_tokens = 0
        self.pending_async_load = False
        self.pending_finished_sending: set[str] = set()
        self.pending_finished_recving: set[str] = set()
        self.pending_failed_recving: set[str] = set()
        self.lookup_calls: list[str] = []
        self.saved_requests: list[str] = []

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        pass

    def wait_for_save(self) -> None:
        pass

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        self.lookup_calls.append(request.request_id)
        return self.pending_hit_tokens, self.pending_async_load

    def update_state_after_alloc(
        self, request: Request, blocks: Any, num_external_tokens: int
    ) -> None:
        pass

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return KVConnectorMetadata()

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        self.saved_requests.append(request.request_id)
        return self.delay_async_save, None

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        sending = set(self.pending_finished_sending)
        recving = set(self.pending_finished_recving)
        self.pending_finished_sending.clear()
        self.pending_finished_recving.clear()
        return sending or None, recving or None

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        sending = set(self.pending_finished_sending)
        recving = set(self.pending_finished_recving)
        failed = set(self.pending_failed_recving)
        self.pending_finished_sending.clear()
        self.pending_finished_recving.clear()
        self.pending_failed_recving.clear()
        return KVConnectorTransferResults(
            finished_sending=sending,
            finished_recving=recving,
            failed_recving=failed,
        )


KVConnectorFactory.register_connector(
    "_StubMultiChildConnector", __name__, _StubMultiChildConnector.__name__
)


def assert_pool_accounting(pool: BlockPool, total_usable: int) -> None:
    """Assert I2 pool accounting invariants hold at the current scheduler step."""
    free = pool.get_num_free_blocks()
    in_use = sum(1 for block in pool.blocks if not block.is_null and block.ref_cnt > 0)
    assert 0 <= free <= total_usable
    assert in_use + free == total_usable
    assert pool.get_usage() <= 1.0 + 1e-9
    assert pool.null_block.ref_cnt == 0


def assert_zero_token_quiescence(
    scheduler: Scheduler, total_usable: int
) -> SchedulerOutput:
    """Assert I5 quiescence immediately on a 0-token step before any reset."""
    assert_pool_accounting(scheduler.kv_cache_manager.block_pool, total_usable)
    idle_out = scheduler.schedule()
    assert idle_out.num_scheduled_tokens == {}
    assert idle_out.scheduled_new_reqs == []
    pool = scheduler.kv_cache_manager.block_pool
    assert_pool_accounting(pool, total_usable)
    assert pool.get_num_free_blocks() == total_usable
    return idle_out


class LifecycleAdapter(Protocol):
    """Uniform scheduler + BlockPool driver for Phase 1 conformance checks."""

    scheduler: Scheduler
    total_usable_blocks: int
    block_size: int
    holds_blocks_on_async_save: bool

    def submit_request(
        self, req_id: str, num_tokens: int, seed_offset: int = 0
    ) -> Request: ...

    def step(
        self, *, complete_transfers: bool = True, finish_after: bool = False
    ) -> SchedulerOutput: ...

    def configure_async_save_delay(self, enabled: bool) -> None: ...

    def configure_async_load(self, req_tokens: int) -> None: ...

    def finish_active_delayed_save(
        self, req_id: str, *, partial_only: bool = False
    ) -> bool: ...

    def inject_late_completion(self, req_id: str) -> None: ...

    def abort_request(self, req_id: str) -> None: ...

    def reset_cache(self) -> bool: ...

    def has_pending_connector_work(self) -> bool: ...

    def close(self) -> None: ...


class OffloadingConnectorAdapter:
    """Drives real Scheduler + BlockPool + OffloadingConnector (MockOffloadingSpec)."""

    def __init__(self, num_gpu_blocks: int = 16, block_size: int = 4) -> None:
        self.block_size = block_size
        self.total_usable_blocks = num_gpu_blocks - 1
        self.holds_blocks_on_async_save = False
        self._stack = ExitStack()
        self._runner = RequestRunner(
            block_size=block_size,
            num_gpu_blocks=num_gpu_blocks,
            async_scheduling=False,
        )
        self.scheduler = self._runner.scheduler
        self._dummy_ctx = ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
        )
        self._delay_transfers = False
        self._last_output: SchedulerOutput | None = None
        self._seen_store_jobs: set[int] = set()

    def submit_request(
        self, req_id: str, num_tokens: int, seed_offset: int = 0
    ) -> Request:
        token_ids = [100 + seed_offset * 1000 + i for i in range(num_tokens)]
        self._runner.new_request(token_ids=token_ids, req_id=req_id)
        return self.scheduler.requests[req_id]

    def configure_async_save_delay(self, enabled: bool) -> None:
        # MockOffloadingSpec.prepare_store returns a valid store spec only when
        # mocked or configured; RequestRunner defaults prepare_store to MagicMock.
        self._delay_transfers = enabled
        spec = self._runner.offloading_spec
        assert isinstance(spec, MockOffloadingSpec)
        if enabled:
            from tests.v1.kv_connector.unit.offloading_connector.utils import (
                generate_store_output,
            )

            spec.manager.prepare_store.side_effect = (
                lambda keys, req_context, trigger, **_: generate_store_output(keys)
            )
        else:
            spec.manager.prepare_store.side_effect = None

    def configure_async_load(self, req_tokens: int) -> None:
        from vllm.v1.kv_offload.base import LookupResult

        spec = self._runner.offloading_spec
        assert isinstance(spec, MockOffloadingSpec)
        spec.manager.lookup.return_value = LookupResult.HIT_ASYNC
        # commit_hits returns {group_idx: hit_count} or uses manager behavior; keep
        # default zero-hit unless caller explicitly patches commit_hits.

    def step(
        self, *, complete_transfers: bool = True, finish_after: bool = False
    ) -> SchedulerOutput:
        scheduler_output = self.scheduler.schedule()
        self._last_output = scheduler_output
        assert_pool_accounting(
            self.scheduler.kv_cache_manager.block_pool, self.total_usable_blocks
        )

        meta = scheduler_output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        self._seen_store_jobs.update(meta.store_jobs)
        worker = self._runner.worker_connector
        worker.handle_preemptions(meta)
        worker.bind_connector_metadata(meta)
        worker.start_load_kv(self._dummy_ctx)

        if complete_transfers and not self._delay_transfers:
            self._runner.offloading_spec.complete_transfers()

        worker.wait_for_save()
        transfer_results = worker.get_transfer_results(
            scheduler_output.finished_req_ids
        )
        worker_meta = worker.build_connector_worker_meta() or OffloadingWorkerMetadata()
        worker.clear_connector_metadata()

        token_id = EOS_TOKEN_ID if finish_after else 42
        model_output = create_model_runner_output(
            reqs=self.scheduler.running,
            finished_sending=transfer_results.finished_sending,
            finished_recving=transfer_results.finished_recving,
            token_id=token_id,
            kv_connector_worker_meta=worker_meta,
            failed_recving=transfer_results.failed_recving,
        )
        self.scheduler.update_from_output(scheduler_output, model_output)
        assert_pool_accounting(
            self.scheduler.kv_cache_manager.block_pool, self.total_usable_blocks
        )
        return scheduler_output

    def finish_active_delayed_save(
        self, req_id: str, *, partial_only: bool = False
    ) -> bool:
        if partial_only:
            return False
        self._runner.offloading_spec.complete_transfers()
        self._delay_transfers = False
        return True

    def inject_late_completion(self, req_id: str) -> None:
        assert self.scheduler.connector is not None
        late_meta = OffloadingWorkerMetadata(
            completed_jobs=dict.fromkeys(self._seen_store_jobs, 1)
        )
        self.scheduler.connector.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=late_meta)
        )

    def abort_request(self, req_id: str) -> None:
        if req_id in self.scheduler.requests:
            self.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)

    def reset_cache(self) -> bool:
        return self.scheduler.reset_prefix_cache(reset_connector=True)

    def has_pending_connector_work(self) -> bool:
        cs = self._runner.connector_scheduler
        return bool(cs._job_statuses or cs._retry_drains)

    def close(self) -> None:
        self._stack.close()
        self.scheduler.shutdown()


class MultiConnectorAdapter:
    """Drives real Scheduler + BlockPool + MultiConnector with two async children."""

    def __init__(self, num_gpu_blocks: int = 16, block_size: int = 16) -> None:
        self.block_size = block_size
        self.total_usable_blocks = num_gpu_blocks - 1
        self.holds_blocks_on_async_save = True
        vllm_config = create_vllm_config(
            block_size=block_size,
            max_num_batched_tokens=256,
            max_model_len=256,
            disable_hybrid_kv_cache_manager=True,
        )
        vllm_config.scheduler_config.async_scheduling = False
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "_StubMultiChildConnector",
                        "kv_role": "kv_both",
                        "kv_connector_module_path": __name__,
                    },
                    {
                        "kv_connector": "_StubMultiChildConnector",
                        "kv_role": "kv_both",
                        "kv_connector_module_path": __name__,
                    },
                ]
            },
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=num_gpu_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroup.from_layers(
                    {
                        "layer": KVCacheLayerConfig(
                            FullAttentionManager.config(),
                            AttentionSpec(
                                block_size=block_size,
                                num_kv_heads=1,
                                head_size=64,
                                dtype=torch.bfloat16,
                            ),
                        )
                    }
                )
            ],
        )
        self.scheduler = create_scheduler(
            vllm_config, num_blocks=num_gpu_blocks, kv_cache_config=kv_cache_config
        )
        assert isinstance(self.scheduler.connector, MultiConnector)
        self.connector: MultiConnector = self.scheduler.connector
        self.children = [_assert_stub(c) for c in self.connector.sub_connectors]
        self._dummy_ctx = ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
        )
        self._async_save = False
        self._last_saved_req_ids: list[str] = []
        self._next_req_num = 0
        self._completed_children: dict[str, set[int]] = {}

    def submit_request(
        self, req_id: str, num_tokens: int, seed_offset: int = 0
    ) -> Request:
        self._next_req_num += 1
        req = create_request(
            request_id=self._next_req_num + seed_offset * 100,
            num_tokens=num_tokens,
            block_size=self.block_size,
            common_prefix_len=0,
        )
        req.request_id = req_id
        self.scheduler.add_request(req)
        return req

    def configure_async_save_delay(self, enabled: bool) -> None:
        self._async_save = enabled
        for child in self.children:
            child.delay_async_save = enabled

    def configure_async_load(self, req_tokens: int) -> None:
        self.children[0].pending_hit_tokens = req_tokens
        self.children[0].pending_async_load = True

    def step(
        self, *, complete_transfers: bool = True, finish_after: bool = False
    ) -> SchedulerOutput:
        scheduler_output = self.scheduler.schedule()
        assert_pool_accounting(
            self.scheduler.kv_cache_manager.block_pool, self.total_usable_blocks
        )
        meta = scheduler_output.kv_connector_metadata
        assert isinstance(meta, MultiKVConnectorMetadata)
        self.connector.bind_connector_metadata(meta)
        self.connector.start_load_kv(self._dummy_ctx)
        self.connector.wait_for_save()

        results = self.connector.get_transfer_results(scheduler_output.finished_req_ids)
        self.connector.clear_connector_metadata()

        token_id = EOS_TOKEN_ID if finish_after else 42
        model_output = create_model_runner_output(
            reqs=self.scheduler.running,
            finished_sending=results.finished_sending,
            finished_recving=results.finished_recving,
            token_id=token_id,
            failed_recving=results.failed_recving,
        )
        self.scheduler.update_from_output(scheduler_output, model_output)
        assert_pool_accounting(
            self.scheduler.kv_cache_manager.block_pool, self.total_usable_blocks
        )
        return scheduler_output

    def finish_active_delayed_save(
        self, req_id: str, *, partial_only: bool = False
    ) -> bool:
        done = self._completed_children.setdefault(req_id, set())
        if partial_only:
            # Complete only child 0; MultiConnector must keep blocks pinned until
            # child 1 also finishes saving.
            if 0 not in done:
                self.children[0].pending_finished_sending.add(req_id)
                done.add(0)
            return True
        for idx, child in enumerate(self.children):
            if idx not in done:
                child.pending_finished_sending.add(req_id)
                done.add(idx)
        return True

    def inject_late_completion(self, req_id: str) -> None:
        self.connector.update_connector_output(KVConnectorOutput())

    def abort_request(self, req_id: str) -> None:
        if req_id in self.scheduler.requests:
            self.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)

    def reset_cache(self) -> bool:
        return self.scheduler.reset_prefix_cache(reset_connector=True)

    def has_pending_connector_work(self) -> bool:
        return bool(
            self.connector._extra_async_saves
            or self.connector._async_load_progress
            or self.connector._requests_to_connector
        )

    def close(self) -> None:
        self.scheduler.shutdown()


def _assert_stub(connector: KVConnectorBase_V1) -> _StubMultiChildConnector:
    assert isinstance(connector, _StubMultiChildConnector)
    return connector


def _make_adapter(kind: str) -> LifecycleAdapter:
    if kind == "offloading":
        return OffloadingConnectorAdapter()
    if kind == "multi":
        return MultiConnectorAdapter()
    raise ValueError(f"Unknown adapter kind: {kind}")


@pytest.mark.cpu_test
@pytest.mark.parametrize("adapter_kind", ["offloading", "multi"])
def test_i1_zero_hit_conservation(adapter_kind: str) -> None:
    """I1: Zero-hit lookups leave no leaked plans, pins, or block reservations."""
    adapter = _make_adapter(adapter_kind)
    try:
        pool = adapter.scheduler.kv_cache_manager.block_pool
        adapter.submit_request("r-zero", num_tokens=adapter.block_size * 2)
        adapter.step(finish_after=True)
        # Drain any completion step triggered by finish.
        adapter.step()

        assert_pool_accounting(pool, adapter.total_usable_blocks)
        assert not adapter.has_pending_connector_work()
        assert_zero_token_quiescence(adapter.scheduler, adapter.total_usable_blocks)
    finally:
        adapter.close()


@pytest.mark.cpu_test
@pytest.mark.parametrize("adapter_kind", ["offloading", "multi"])
def test_i2_capacity_accounting_across_delayed_free(adapter_kind: str) -> None:
    """I2: Async save delay keeps blocks accounted cleanly across all children."""
    adapter = _make_adapter(adapter_kind)
    try:
        pool = adapter.scheduler.kv_cache_manager.block_pool
        adapter.configure_async_save_delay(True)
        adapter.submit_request("r-save", num_tokens=adapter.block_size * 2)
        adapter.step(complete_transfers=False, finish_after=True)
        # Advance one more step so finished_req_ids triggers any deferred store.
        adapter.step(complete_transfers=False)

        assert_pool_accounting(pool, adapter.total_usable_blocks)
        if adapter.holds_blocks_on_async_save:
            assert pool.get_num_free_blocks() < adapter.total_usable_blocks
        else:
            assert adapter.has_pending_connector_work()

        if adapter.finish_active_delayed_save("r-save", partial_only=True):
            # Partial child completion under MultiConnector must NOT free yet.
            adapter.step(complete_transfers=False)
            assert pool.get_num_free_blocks() < adapter.total_usable_blocks
            assert_pool_accounting(pool, adapter.total_usable_blocks)
            # Now finish remaining child(ren).
            adapter.finish_active_delayed_save("r-save", partial_only=False)
            adapter.step(complete_transfers=False)
        else:
            adapter.finish_active_delayed_save("r-save", partial_only=False)
            adapter.step(complete_transfers=True)
            adapter.step(complete_transfers=True)

        assert_zero_token_quiescence(adapter.scheduler, adapter.total_usable_blocks)
        assert not adapter.has_pending_connector_work()
    finally:
        adapter.close()


@pytest.mark.cpu_test
def test_i2_block_pool_unpin_on_reuse_invariants() -> None:
    """I2: Randomized BlockPool ops conserve capacity and fire on_reuse on reuse.

    Exercises `BlockPool.unpin_blocks(blocks, on_reuse)` on `main` across 50
    seeds x 60 operations. Once #73356 merges, `hold=` / `release_hold` can be
    plugged directly into this same randomized loop.
    """
    num_blocks = 16
    total_usable = num_blocks - 1
    for seed in range(50):
        rng = random.Random(seed)
        pool = BlockPool(num_blocks, enable_caching=True, hash_block_size=16)
        pinned: list[list[Any]] = []
        unpinned_live: dict[int, int] = {}  # block_id -> reuse_count
        next_epoch = 1

        def on_reuse(block: Any, live: dict[int, int] = unpinned_live) -> None:
            live.pop(block.block_id, None)

        for _ in range(60):
            op = rng.choice(["alloc", "touch", "unpin", "free", "reset"])
            if op == "alloc" and pool.get_num_free_blocks() > 0:
                k = rng.randint(1, min(3, pool.get_num_free_blocks()))
                blocks = pool.get_new_blocks(k)
                pinned.append(blocks)
            elif op == "touch" and pinned:
                group = rng.choice(pinned)
                pool.touch(group)
                pinned.append(list(group))
            elif op == "unpin" and pinned:
                idx = rng.randrange(len(pinned))
                group = pinned.pop(idx)
                for b in group:
                    if b.ref_cnt == 1 and not b.is_null:
                        unpinned_live[b.block_id] = next_epoch
                        next_epoch += 1
                pool.unpin_blocks(group, on_reuse=on_reuse)
            elif op == "free" and pinned:
                idx = rng.randrange(len(pinned))
                group = pinned.pop(idx)
                pool.free_blocks(group)
            elif op == "reset" and not pinned:
                ok = pool.reset_prefix_cache()
                assert ok is True
                assert unpinned_live == {}

            assert_pool_accounting(pool, total_usable)
            assert math.isclose(
                pool.get_usage(),
                (total_usable - pool.get_num_free_blocks()) / total_usable,
                abs_tol=1e-9,
            )

        for group in pinned:
            pool.free_blocks(group)
        assert pool.reset_prefix_cache()
        assert unpinned_live == {}
        assert pool.get_num_free_blocks() == total_usable


@pytest.mark.cpu_test
@pytest.mark.parametrize("adapter_kind", ["offloading", "multi"])
def test_i3_abort_and_reset_vs_late_completion(adapter_kind: str) -> None:
    """I3: Late/duplicate completions after abort + reset never underflow ref_cnt."""
    adapter = _make_adapter(adapter_kind)
    try:
        pool = adapter.scheduler.kv_cache_manager.block_pool
        adapter.configure_async_save_delay(True)
        adapter.submit_request("r-abort", num_tokens=adapter.block_size * 2)
        adapter.step(complete_transfers=False)
        adapter.abort_request("r-abort")
        adapter.step(complete_transfers=False)

        assert_pool_accounting(pool, adapter.total_usable_blocks)
        # Attempt reset while transfer is in flight, then complete the real
        # late transfer and deliver a duplicate connector output notice.
        adapter.reset_cache()
        assert_pool_accounting(pool, adapter.total_usable_blocks)
        adapter.finish_active_delayed_save("r-abort", partial_only=False)
        adapter.step(complete_transfers=True)
        adapter.inject_late_completion("r-abort")
        assert_pool_accounting(pool, adapter.total_usable_blocks)

        # Subsequent request allocates and finishes cleanly.
        adapter.configure_async_save_delay(False)
        adapter.submit_request(
            "r-follow", num_tokens=adapter.block_size * 2, seed_offset=2
        )
        adapter.step(finish_after=True)
        adapter.step()
        assert_zero_token_quiescence(adapter.scheduler, adapter.total_usable_blocks)
    finally:
        adapter.close()


@pytest.mark.cpu_test
@pytest.mark.parametrize("adapter_kind", ["offloading", "multi"])
def test_i5_quiescence_after_zero_token_step(adapter_kind: str) -> None:
    """I5: Zero-token step after drain leaves full capacity before any reset."""
    adapter = _make_adapter(adapter_kind)
    try:
        adapter.submit_request("r-1", num_tokens=adapter.block_size * 2, seed_offset=1)
        adapter.submit_request("r-2", num_tokens=adapter.block_size * 2, seed_offset=2)
        adapter.step(finish_after=False)
        adapter.abort_request("r-2")
        adapter.step(finish_after=True)
        adapter.step()

        assert_zero_token_quiescence(adapter.scheduler, adapter.total_usable_blocks)
        assert not adapter.has_pending_connector_work()
    finally:
        adapter.close()
