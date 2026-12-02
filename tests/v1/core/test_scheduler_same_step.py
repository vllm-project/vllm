# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV-connector scheduler hooks: same-step loads (a connector load that lands
before the step's forward lets a prefill-only request compute the rest of its
prompt in its admission step), deferred finished loads, and the settled
allocation clock. All are off for connectors that do not opt in."""

import pytest

from tests.v1.kv_connector.unit.utils import MockKVConnector
from vllm.v1.core.block_pool import BlockFreeClock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

pytestmark = pytest.mark.cpu_test

BLOCK = 16
# 96-token prompt, 64 tokens loaded, 32 left to compute.
PROMPT, HIT = 96, 64


def _scheduler(mnbt: int = 8192, same_step: bool = True, **kw) -> Scheduler:
    scheduler = create_scheduler(
        max_num_batched_tokens=mnbt,
        max_model_len=1024,
        block_size=BLOCK,
        use_kv_connector=mock_kv(matched_tokens=HIT, is_async=False),
        **kw,
    )
    scheduler.connector.confirmed = []
    if same_step:
        scheduler.connector.load_lands_before_step = lambda request: True
    scheduler.connector.confirm_load_before_step = (
        lambda request: scheduler.connector.confirmed.append(request.request_id)
    )
    return scheduler


def _requests(ids: list[str], max_tokens: int = 1) -> list[Request]:
    return create_requests(
        num_requests=len(ids),
        num_tokens=PROMPT,
        max_tokens=max_tokens,
        block_size=BLOCK,
        req_ids=ids,
    )


def _step(scheduler: Scheduler, out: SchedulerOutput, **kv_output) -> dict:
    ids = list(out.num_scheduled_tokens)
    return scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[[1] for _ in ids],
            kv_connector_output=KVConnectorOutput(**kv_output),
        ),
    )


def test_default_sync_load_is_stock():
    """A connector that does not opt in keeps the stock synchronous load."""
    scheduler = _scheduler(same_step=False)
    (r0,) = _requests(["r0"])
    scheduler.add_request(r0)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"r0": PROMPT - HIT}
    assert scheduler.connector.confirmed == []
    assert not scheduler._same_step_loads
    assert scheduler.block_free_clock is None


def test_same_step_load_computes_in_its_admission_step():
    """The workers' finished_recving for the load is not a remote-KV
    completion of a RUNNING request."""
    scheduler = _scheduler()
    (r0,) = _requests(["r0"])
    scheduler.add_request(r0)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"r0": PROMPT - HIT}
    assert out.has_sync_kv_loads
    assert r0.status == RequestStatus.RUNNING
    assert scheduler.connector.confirmed == ["r0"]

    _step(scheduler, out, finished_recving={"r0"})
    assert r0.is_finished()
    assert not scheduler._same_step_loads and not scheduler._same_step_landed


def test_same_step_load_reported_before_its_step_output():
    """A worker that reports the load in an earlier output (e.g. a between-step
    poll) is not a remote-KV completion either, and is not expected again."""
    scheduler = _scheduler()
    (r0,) = _requests(["r0"])
    scheduler.add_request(r0)
    out = scheduler.schedule()
    scheduler._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={"r0"}))
    assert r0.status == RequestStatus.RUNNING
    _step(scheduler, out)
    assert r0.is_finished()
    assert not scheduler._same_step_landed and not scheduler._same_step_reported


@pytest.mark.parametrize(
    "max_tokens, mnbt", [(2, 8192), (1, BLOCK)], ids=["decode", "chunk"]
)
def test_same_step_load_falls_back_to_async(max_tokens, mnbt):
    """A request that would not finish its prompt in its admission step (it
    decodes, or its prompt is chunked) loads async instead."""
    scheduler = _scheduler(mnbt)
    (r0,) = _requests(["r0"], max_tokens=max_tokens)
    scheduler.add_request(r0)
    out = scheduler.schedule()
    assert "r0" not in out.num_scheduled_tokens
    assert r0.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.connector.confirmed == []


def test_same_step_load_without_budget_is_not_confirmed():
    """A same-step candidate met after the step's token budget is spent is not
    computed or confirmed in that step."""
    scheduler = _scheduler(PROMPT - HIT)
    r0, r1 = _requests(["r0", "r1"])
    scheduler.add_request(r0)
    scheduler.add_request(r1)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"r0": PROMPT - HIT}
    assert r1.status != RequestStatus.RUNNING
    assert scheduler.connector.confirmed == ["r0"]


def test_aborted_same_step_load_skips_its_finished_report():
    """A same-step request aborted before its step output frees its blocks
    once: the workers' finished_recving for its load is skipped."""
    scheduler = _scheduler()
    num_free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    (r0,) = _requests(["r0"])
    scheduler.add_request(r0)
    out = scheduler.schedule()
    scheduler.finish_requests("r0", RequestStatus.FINISHED_ABORTED)

    _step(scheduler, out, finished_recving={"r0"})
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == num_free
    assert not scheduler._same_step_landed


def test_failed_same_step_load_preempts():
    """A failed same-step load drops its step's output; with the recompute
    policy the request is preempted and admitted again as a new request, once
    its workers have dropped it (its workers computed it to the end of its
    prompt, so it cannot continue from its local hit as a running request)."""
    scheduler = _scheduler()
    scheduler.recompute_kv_load_failures = True
    num_free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    (r0,) = _requests(["r0"])
    scheduler.add_request(r0)
    out = scheduler.schedule()

    outputs = _step(scheduler, out, finished_recving={"r0"}, failed_recving={"r0"})
    assert not any(
        o.request_id == "r0" for outs in outputs.values() for o in outs.outputs
    )
    out = scheduler.schedule()
    # The workers drop it before it is admitted again.
    assert r0.status == RequestStatus.PREEMPTED
    assert out.preempted_req_ids == {"r0"}
    assert out.num_scheduled_tokens == {}
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == num_free
    assert not scheduler._same_step_landed
    _step(scheduler, out)

    out = scheduler.schedule()
    assert [new.req_id for new in out.scheduled_new_reqs] == ["r0"]
    assert out.num_scheduled_tokens == {"r0": PROMPT - HIT}
    _step(scheduler, out, finished_recving={"r0"})
    assert r0.is_finished()


def test_same_step_load_caches_its_blocks_when_it_finishes():
    """A prefill-only same-step request finishes in its admission step, so it
    never allocates again: its loaded and computed blocks must still be cached,
    or the next turn of the conversation loses the hit."""
    scheduler = _scheduler(enable_prefix_caching=True)
    (r0,) = _requests(["r0"])
    scheduler.add_request(r0)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"r0": PROMPT - HIT}
    _step(scheduler, out, finished_recving={"r0"})
    assert r0.is_finished()
    # A later request with the same prompt hits every full block r0 held but
    # the one holding the last token (always recomputed).
    (r1,) = _requests(["r1"])
    _, num_local_hit = scheduler.kv_cache_manager.get_computed_blocks(r1)[:2]
    assert num_local_hit == PROMPT - BLOCK


@pytest.fixture
def settled_connector(monkeypatch):
    monkeypatch.setattr(
        MockKVConnector,
        "wants_settled_allocation",
        property(lambda self: True),
        raising=False,
    )


def test_block_free_clock_only_when_asked():
    scheduler = create_scheduler(
        block_size=BLOCK, use_kv_connector=mock_kv(matched_tokens=0, is_async=False)
    )
    assert scheduler.block_free_clock is None
    assert scheduler.kv_cache_manager.block_pool.free_clock is None


def test_block_free_clock_installed_for_settled_connector(settled_connector):
    scheduler = create_scheduler(
        block_size=BLOCK,
        async_scheduling=True,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    clock = scheduler.block_free_clock
    assert isinstance(clock, BlockFreeClock) and clock.depth == 2
    assert scheduler.kv_cache_manager.block_pool.free_clock is clock
    (r0,) = _requests(["r0"], max_tokens=4)
    scheduler.add_request(r0)
    epoch = clock.epoch
    scheduler.schedule()
    # Ticked at the start, and once more for the non-empty step built.
    assert clock.epoch == epoch + 2


def test_block_free_clock_refused_beyond_two_batches(settled_connector):
    scheduler = create_scheduler(
        block_size=BLOCK,
        pipeline_parallel_size=3,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    assert scheduler.block_free_clock is None
    assert scheduler.kv_cache_manager.block_pool.free_clock is None
