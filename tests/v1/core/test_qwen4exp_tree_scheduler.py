# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput


@pytest.fixture
def tiny_model(tmp_path):
    config = OPTConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=1,
        ffn_dim=128,
        max_position_embeddings=256,
    )
    config.architectures = ["OPTForCausalLM"]
    config.save_pretrained(tmp_path)
    return str(tmp_path)


def scheduler_for(model, *, async_scheduling=False, tree=True, limit=32, policy="fcfs"):
    scheduler = create_scheduler(
        model=model,
        skip_tokenizer_init=True,
        async_scheduling=async_scheduling,
        max_num_seqs=4,
        max_num_batched_tokens=limit,
        max_model_len=128,
        scheduling_policy=policy,
        speculative_method="ngram_gpu",
        num_speculative_tokens=3,
    )
    # Use a tiny local model. The tree constraint runs on real request queues,
    # cache allocation, scheduling and results, independent of model weights.
    if tree:
        scheduler._tree_drafts_per_request = 3
    return scheduler


def add(sched, req_id, n_prompt=4):
    (request,) = create_requests(
        1, req_ids=[req_id], num_tokens=n_prompt, max_tokens=100
    )
    sched.add_request(request)
    return request


def complete(sched, step):
    ids = list(step.num_scheduled_tokens)
    assert ids
    sched.update_from_output(
        step, ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[4] for _ in ids])
    )


def propose(sched, *requests):
    sched.update_draft_token_ids(
        DraftTokenIds(list(requests), [[9, 8, 7] for _ in requests])
    )


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_separate_tree_and_waiting_with_progress(tiny_model, async_scheduling):
    sched = scheduler_for(tiny_model, async_scheduling=async_scheduling)
    a = add(sched, "a")
    b = add(sched, "b")
    complete(sched, sched.schedule())
    propose(sched, "a", "b")
    # A one-token admission used to be padded to [-1]*3, without a tree.
    add(sched, "new", 1)
    first = sched.schedule()
    assert first.num_scheduled_tokens == {"a": 4, "b": 4}
    assert set(first.scheduled_spec_decode_tokens) == {"a", "b"}
    assert not first.scheduled_new_reqs
    complete(sched, first)
    propose(sched, "a", "b")
    plain = sched.schedule()
    assert plain.num_scheduled_tokens == {"a": 1, "new": 1}
    assert not plain.scheduled_spec_decode_tokens
    assert b.spec_token_ids == [9, 8, 7]  # deferred intact
    if async_scheduling:
        assert a.num_output_placeholders == 1
    complete(sched, plain)
    propose(sched, "a", "b", "new")
    resumed = sched.schedule()
    assert resumed.num_scheduled_tokens == {"a": 4, "b": 4, "new": 4}
    assert set(resumed.scheduled_spec_decode_tokens) == {"a", "b", "new"}


@pytest.mark.parametrize("cap", ["step", "input", "context", "short", "committed"])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_incomplete_tree_allocates_only_committed_rows(
    tiny_model, monkeypatch, cap, async_scheduling
):
    sched = scheduler_for(tiny_model, async_scheduling=async_scheduling)
    request = add(sched, "a")
    complete(sched, sched.schedule())
    propose(sched, "a")
    if cap == "step":
        sched.max_num_scheduled_tokens = 3
    if cap == "input":
        sched.scheduler_config.max_num_batched_tokens = 3
    if cap == "context":
        sched.max_model_len = request.num_computed_tokens + 4
    if cap == "short":
        request.spec_token_ids = [9, 8]
    if cap == "committed":
        request.append_output_token_ids(5)
    allocations = []
    original = sched.kv_cache_manager.allocate_slots

    def capture(r, n, **kwargs):
        allocations.append((r.request_id, n))
        return original(r, n, **kwargs)

    monkeypatch.setattr(sched.kv_cache_manager, "allocate_slots", capture)
    out = sched.schedule()
    committed = 2 if cap == "committed" else 1
    assert out.num_scheduled_tokens == {"a": committed}
    assert allocations == [("a", committed)]
    assert not out.scheduled_spec_decode_tokens
    if async_scheduling:
        assert request.num_output_placeholders == 1


def test_mixed_running_and_budget_preserve_deferred_requests(tiny_model):
    sched = scheduler_for(tiny_model)
    add(sched, "a")
    b = add(sched, "b")
    complete(sched, sched.schedule())
    propose(sched, "a", "b")
    b.spec_token_ids = [7]
    full = sched.schedule()
    assert full.num_scheduled_tokens == {"a": 4}
    assert b.spec_token_ids == [7]
    complete(sched, full)
    propose(sched, "a")
    normal = sched.schedule()
    assert normal.num_scheduled_tokens == {"a": 1, "b": 1}
    assert not normal.scheduled_spec_decode_tokens


def test_non_tree_still_allows_partial_speculation(tiny_model):
    sched = scheduler_for(tiny_model, tree=False)
    add(sched, "a")
    complete(sched, sched.schedule())
    propose(sched, "a")
    sched.max_num_scheduled_tokens = 3
    out = sched.schedule()
    assert out.num_scheduled_tokens == {"a": 3}
    assert out.scheduled_spec_decode_tokens == {"a": [9, 8]}


def test_async_inflight_committed_anchor(tiny_model):
    sched = scheduler_for(tiny_model, async_scheduling=True)
    request = add(sched, "a")
    prefill = sched.schedule()
    assert request.num_output_placeholders == 1
    sched.max_num_scheduled_tokens = 2
    next_step = sched.schedule()
    assert next_step.num_scheduled_tokens == {"a": 1}
    assert not next_step.scheduled_spec_decode_tokens
    assert request.num_output_placeholders == 2
    complete(sched, prefill)
    complete(sched, next_step)
    assert request.num_output_placeholders == 0


def test_priority_preemption_removes_tree_row(tiny_model, monkeypatch):
    from vllm.v1.request import RequestStatus

    sched = scheduler_for(tiny_model, policy="priority")
    first = add(sched, "first")
    add(sched, "second")
    plain = add(sched, "plain")
    complete(sched, sched.schedule())
    propose(sched, "first", "second", "plain")
    first.priority = 10
    plain.spec_token_ids = [9]
    # Real KV allocation succeeds after one priority preemption. Force the
    # first allocation of the second row to simulate an exhausted cache.
    original = sched.kv_cache_manager.allocate_slots
    failed = False

    def allocate(req, n, **kw):
        nonlocal failed
        if req.request_id == "second" and not failed:
            failed = True
            return None
        return original(req, n, **kw)

    monkeypatch.setattr(sched.kv_cache_manager, "allocate_slots", allocate)
    out = sched.schedule()
    assert failed and first.status == RequestStatus.PREEMPTED
    assert out.num_scheduled_tokens == {"second": 4}
    assert set(out.scheduled_spec_decode_tokens) == {"second"}
    assert plain.spec_token_ids == [9]


def test_chunked_prefill_advances_between_full_trees(tiny_model):
    sched = scheduler_for(tiny_model, limit=8)
    add(sched, "a")
    complete(sched, sched.schedule())
    propose(sched, "a")
    prompt = add(sched, "long", 19)
    modes = []
    chunks = []
    for _ in range(8):
        step = sched.schedule()
        assert step.num_scheduled_tokens
        if step.scheduled_spec_decode_tokens:
            assert set(step.num_scheduled_tokens) == set(
                step.scheduled_spec_decode_tokens
            )
            modes.append("tree")
        else:
            modes.append("plain")
            if "long" in step.num_scheduled_tokens:
                chunks.append(step.num_scheduled_tokens["long"])
        ids = list(step.num_scheduled_tokens)
        samples = [[] if sched.requests[r].is_prefill_chunk else [4] for r in ids]
        sched.update_from_output(
            step, ModelRunnerOutput(req_ids=ids, sampled_token_ids=samples)
        )
        propose(sched, "a")
        if not prompt.is_prefill_chunk and prompt.num_computed_tokens >= 19:
            break
    assert modes[:2] == ["tree", "plain"]
    assert len(chunks) > 1 and sum(chunks) == 19


def test_blocked_admission_allows_anchor_progress(tiny_model, monkeypatch):
    sched = scheduler_for(tiny_model)
    add(sched, "a")
    complete(sched, sched.schedule())
    propose(sched, "a")
    add(sched, "blocked", 7)
    monkeypatch.setattr(sched, "_handle_blocked_waiting_request", lambda _: False)
    for expected in [4, 1, 4, 1]:
        step = sched.schedule()
        assert step.num_scheduled_tokens == {"a": expected}
        assert bool(step.scheduled_spec_decode_tokens) == (expected == 4)
        complete(sched, step)
        propose(sched, "a")
