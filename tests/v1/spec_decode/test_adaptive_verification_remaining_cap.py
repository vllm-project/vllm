# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.spec_decode.test_adaptive_verification import (
    make_manager,
    single_rank_tp_group,  # noqa: F401
)
from vllm.config.compilation import CompilationConfig, CUDAGraphMode
from vllm.config.parallel import ParallelGroup
from vllm.config.vllm import VllmConfig
from vllm.v1.worker.gpu.sample.prompt_logprob import (
    PromptLogprobsWorker,
    get_prompt_logprobs_token_ids,
)
from vllm.v1.worker.gpu.spec_decode import adaptive_verification as adaptive_module


def test_remaining_output_cap_prevents_tail_budget_stealing(monkeypatch):
    """Finishing requests must not steal limited draft budget from active ones."""
    # Req "finishing" has high confidence (0.99) but only 1 output token left
    # (cap = 0 useful drafts because the bonus token completes max_tokens).
    # Req "active" has lower confidence (0.80) and 64 output tokens left.
    confidences = np.array(
        [[0.99, 0.99, 0.99, 0.99], [0.80, 0.80, 0.80, 0.80]], dtype=np.float32
    )
    # Verify costs allow 4 drafts cleanly (total 6 tokens) then cliff sharply.
    verify_cost_ms = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
    manager = make_manager(confidences, verify_cost_ms)
    manager.req_states.req_id_to_index = {"finishing": 0, "active": 1}
    manager.req_states.prompt_len = SimpleNamespace(
        np=np.array([10, 10], dtype=np.int32)
    )
    manager.req_states.max_seq_len = np.array([20, 84], dtype=np.int32)
    manager.req_states.min_num_output_tokens = np.array([9, 10], dtype=np.int32)

    num_tokens = manager.get_num_tokens(
        np.array([5, 5], dtype=np.int32),
        np.array([4, 4], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [0, 4]
    assert manager._batch_budget.num_non_draft_tokens.tolist() == [1, 1]
    assert manager._batch_budget.draft_budget == 4
    assert num_tokens == 6

    # Reallocation keeps finishing at 0 and grants all 4 slots to active, while
    # returning CPU-known admitted counts for batch-sharded sampling with ZERO
    # D2H copy or event synchronization when all eligible drafts are admitted.
    manager._confidence_probs = torch.from_numpy(confidences)
    manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
    manager._cu_num_logits = torch.empty(3, dtype=torch.int32)
    manager.query_start_loc = torch.empty(3, dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = True
    manager._admitted_drafts_cpu = torch.empty(2, dtype=torch.int32)

    def _forbid_sync():
        raise AssertionError("Unexpected GPU sync when CPU-known eligible drafts fit")

    manager._admitted_drafts_event = SimpleNamespace(
        record=_forbid_sync, synchronize=_forbid_sync
    )
    manager._copy_stream = SimpleNamespace(wait_stream=lambda s: _forbid_sync())
    manager.req_states.device = torch.device("cpu")
    monkeypatch.setattr(
        adaptive_module,
        "async_tensor_h2d",
        lambda array, *, out: out.copy_(torch.from_numpy(array)),
    )

    cu_num_logits, query_start_loc, total_drafts, admitted = manager.reallocate_drafts(
        torch.arange(2)
    )
    assert total_drafts == 4
    assert cu_num_logits.tolist() == [0, 1, 6]
    assert query_start_loc.tolist() == [0, 1, 6]
    assert admitted is not None
    assert admitted.wait().tolist() == [0, 4]


@pytest.mark.parametrize(
    ("remaining_output", "expected_cap"),
    [(1, 0), (2, 1), (3, 2), (5, 4), (10, 4)],
)
def test_remaining_output_cap_exact_boundaries(remaining_output, expected_cap):
    """Per-request draft eligibility matches clamp(remaining - bonus, 0, K)."""
    confidences = np.array([[0.95, 0.95, 0.95, 0.95]], dtype=np.float32)
    verify_cost_ms = np.ones(10)
    manager = make_manager(confidences, verify_cost_ms)
    manager.req_states.req_id_to_index = {"req": 0}
    manager.req_states.prompt_len = SimpleNamespace(np=np.array([16], dtype=np.int32))
    manager.req_states.max_seq_len = np.array(
        [16 + 10], dtype=np.int32
    )  # max_tokens = 10
    manager.req_states.min_num_output_tokens = np.array(
        [10 - remaining_output], dtype=np.int32
    )

    num_tokens = manager.get_num_tokens(
        np.array([5], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([0], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [expected_cap]
    assert manager._batch_budget.num_non_draft_tokens.tolist() == [1]
    assert manager._batch_budget.draft_budget == expected_cap
    assert num_tokens == 1 + expected_cap


def test_scheduler_min_num_output_tokens_conservative_under_async():
    """Async placeholders count only guaranteed bonus tokens, not optimistic drafts."""
    from vllm.v1.core.sched.scheduler import Scheduler

    sched = Scheduler.__new__(Scheduler)
    sched.num_sampled_tokens_per_step = 1

    # Synchronous: no placeholders -> exact confirmed output count.
    sync_req = SimpleNamespace(
        num_output_tokens=4,
        num_output_placeholders=0,
        num_output_placeholder_steps=0,
        max_tokens=10,
    )
    assert sched._min_num_output_tokens(sync_req) == 4

    # Async with 1 in-flight step of K=5 (6 optimistic placeholders): even if
    # all 5 drafts are rejected, at least 1 bonus token is guaranteed -> 4+1=5
    # (NOT optimistic 4+6=10 which would falsely zero out the next step's cap).
    async_req = SimpleNamespace(
        num_output_tokens=4,
        num_output_placeholders=6,
        num_output_placeholder_steps=1,
        max_tokens=10,
    )
    assert sched._min_num_output_tokens(async_req) == 5
    # Remaining conservative output is 10 - 5 = 5 -> max useful drafts = 4.
    assert not sched._drafts_unused(
        SimpleNamespace(
            num_tokens=20,
            num_output_tokens=4,
            num_output_placeholders=6,
            num_output_placeholder_steps=1,
            max_tokens=10,
        ),
        num_computed_tokens=20,
        num_new_tokens=6,
    )


def test_remaining_output_cap_prefix_cache_resume_and_stop_tokens():
    """Prefix caching, preemption resume, and stop tokens preserve exact caps."""
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    # Fresh prefix-cached request: 8/10 prompt tokens cached, 0 outputs so far,
    # max_tokens=3 -> remaining=3 -> max useful drafts=2.
    req_states.add_request(
        req_id="prefix_hit",
        prompt_len=10,
        all_token_ids=list(range(10)),
        num_computed_tokens=8,
        max_tokens=3,
    )
    # Preempted/resumed request: 10 prompt + 6 already-emitted outputs,
    # max_tokens=8 -> remaining=2 -> max useful drafts=1.
    req_states.add_request(
        req_id="resumed",
        prompt_len=10,
        all_token_ids=list(range(16)),
        num_computed_tokens=0,
        max_tokens=8,
    )
    assert (
        req_states.min_num_output_tokens[req_states.req_id_to_index["prefix_hit"]] == 0
    )
    assert req_states.min_num_output_tokens[req_states.req_id_to_index["resumed"]] == 6

    confidences = np.full((4, 4), 0.95, dtype=np.float32)
    verify_cost_ms = np.ones(32)
    manager = make_manager(confidences, verify_cost_ms)
    manager.req_states = req_states
    req_states.num_computed_tokens_np[req_states.req_id_to_index["prefix_hit"]] = 10
    req_states.num_computed_tokens_np[req_states.req_id_to_index["resumed"]] = 16

    # Unverified draft token IDs (e.g., EOS/stop tokens like 2) must never
    # pre-truncate the verification budget; only deterministic max_tokens caps it.
    slots = np.array(
        [
            req_states.req_id_to_index["prefix_hit"],
            req_states.req_id_to_index["resumed"],
        ],
        dtype=np.int32,
    )
    num_tokens = manager.get_num_tokens(
        np.array([5, 5], dtype=np.int32),
        np.array([4, 4], dtype=np.int32),
        slots,
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [2, 1]
    assert manager._batch_budget.num_non_draft_tokens.tolist() == [1, 1]
    assert manager._batch_budget.draft_budget == 3
    assert num_tokens == 5


def test_max_seq_len_clamps_max_model_len_and_int32_overflow():
    """Large max_tokens clamps to max_model_len without int32 overflow."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.states import RequestState

    sp = SamplingParams(max_tokens=(1 << 31) - 1, ignore_eos=True, stop_token_ids=[2])
    req_states = RequestState(
        max_num_reqs=2,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    req_states.add_request(
        req_id="long_req",
        prompt_len=32,
        all_token_ids=list(range(32)),
        num_computed_tokens=32,
        max_tokens=sp.max_tokens,
    )
    idx = req_states.req_id_to_index["long_req"]
    assert int(req_states.max_seq_len[idx]) == 64

    confidences = np.full((2, 4), 0.95, dtype=np.float32)
    manager = make_manager(confidences, np.ones(16))
    manager.req_states = req_states

    # Well before max_model_len: stop_token_ids=[2] in drafts must not truncate.
    req_states.min_num_output_tokens[idx] = 10
    manager.get_num_tokens(
        np.array([5], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([idx], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [4]

    # 2 tokens remaining before max_model_len=64 -> max useful drafts = 1.
    req_states.min_num_output_tokens[idx] = 30
    manager.get_num_tokens(
        np.array([5], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([idx], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [1]


def test_e2e_cached_request_data_to_runner_update_and_av_cap(monkeypatch):
    """CachedRequestData.min_num_output_tokens propagates from Scheduler to AV."""
    from vllm.v1.core.sched.output import CachedRequestData
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.states import RequestState

    sched = Scheduler.__new__(Scheduler)
    sched.num_sampled_tokens_per_step = 1
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    req_states.add_request(
        req_id="r0",
        prompt_len=10,
        all_token_ids=list(range(10)),
        num_computed_tokens=10,
        max_tokens=10,
    )

    # Async step with 7 confirmed outputs + 1 in-flight step (5 optimistic
    # placeholders): conservative min_num_output_tokens = 8 (remaining=2 -> cap=1).
    async_req = SimpleNamespace(
        num_output_tokens=7,
        num_output_placeholders=5,
        num_output_placeholder_steps=1,
        max_tokens=10,
    )
    min_out = sched._min_num_output_tokens(async_req)
    assert min_out == 8

    cached = CachedRequestData(
        req_ids=["r0"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[18],
        num_output_tokens=[7],
        min_num_output_tokens=[min_out],
    )
    assert "min_num_output_tokens=[8]" in cached.anon_repr()

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.req_states = req_states
    runner.block_tables = SimpleNamespace(append_block_ids=lambda *a, **kw: None)
    runner.kv_block_zeroer = None
    sched_out = SimpleNamespace(
        scheduled_cached_reqs=cached,
        new_block_ids_to_zero=[],
        kv_cache_block_copies=None,
    )
    runner.update_requests(sched_out)
    assert int(req_states.min_num_output_tokens[req_states.req_id_to_index["r0"]]) == 8

    manager = make_manager(np.full((4, 4), 0.95, dtype=np.float32), np.ones(16))
    manager.req_states = req_states
    r0_slot = np.array([req_states.req_id_to_index["r0"]], dtype=np.int32)
    num_tokens = manager.get_num_tokens(
        np.array([5], dtype=np.int32), np.array([4], dtype=np.int32), r0_slot
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [1]
    assert num_tokens == 2

    # Next step after all 4 drafts rejected: confirmed=8, 0 in-flight -> min_out=8,
    # still conservative and accurate.
    cached_next = CachedRequestData(
        req_ids=["r0"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[18],
        num_output_tokens=[8],
        min_num_output_tokens=[8],
    )
    runner.update_requests(
        SimpleNamespace(
            scheduled_cached_reqs=cached_next,
            new_block_ids_to_zero=[],
            kv_cache_block_copies=None,
        )
    )
    assert (
        manager.get_num_tokens(
            np.array([5], dtype=np.int32), np.array([4], dtype=np.int32), r0_slot
        )
        == 2
    )


def test_compact_batch_respects_eligible_draft_caps_and_preserves_logits_bound():
    """compact_batch must never assign proxy draft tokens to finishing requests
    capped to 0 remaining drafts, nor exceed any request's eligible cap, while
    preserving raw cu_num_logits_np whenever draft_budget > 0 for BatchSharder."""
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    # r0: remaining = 1 -> eligible cap = 0 (finishing);
    # r1: remaining = 2 -> eligible cap = 1;
    # r2: remaining = 10 -> eligible cap = 4.
    for req_id, max_toks, min_out in (("r0", 5, 4), ("r1", 6, 4), ("r2", 14, 4)):
        req_states.add_request(
            req_id=req_id,
            prompt_len=4,
            all_token_ids=[1, 2, 3, 4],
            num_computed_tokens=4,
            max_tokens=max_toks,
        )
        idx = req_states.req_id_to_index[req_id]
        req_states.min_num_output_tokens[idx] = min_out

    # Steep verify cost after budget 3 forces draft_budget = 3 < eligible_total (5).
    verify_costs = np.array(
        [
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
        ],
        dtype=np.float64,
    )
    manager = make_manager(np.full((4, 4), 0.95, dtype=np.float32), verify_costs)
    manager.req_states = req_states
    slots = np.array(
        [req_states.req_id_to_index[r] for r in ("r0", "r1", "r2")], dtype=np.int32
    )
    num_scheduled = np.array([5, 5, 5], dtype=np.int32)
    num_drafts = np.array([4, 4, 4], dtype=np.int32)
    raw_cu_logits = np.array([0, 5, 10, 15], dtype=np.int32)

    num_tokens = manager.get_num_tokens(num_scheduled, num_drafts, slots)
    assert num_tokens == 6  # 3 non-draft + 3 budget
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [0, 1, 4]
    assert manager._batch_budget.draft_budget == 3

    compacted, cu_logits = manager.compact_batch(
        num_drafts, num_scheduled, raw_cu_logits
    )
    # r0 gets 0 drafts (1 total), r1 capped at 1 (2 total), r2 gets 2 (3 total).
    assert compacted.tolist() == [1, 2, 3]
    assert np.array_equal(cu_logits, raw_cu_logits)


def test_prefill_placeholder_drafts_excluded_from_eligible_budget():
    """Fresh 1-token prompts padded with placeholder drafts for FULL graphs
    must have 0 eligible drafts so CPU proxy query_start_loc matches GPU
    admission and never aliases rows across adjacent requests."""
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=2,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    # A (slot 0): finishing decode (remaining=1 -> cap=0).
    # B (slot 1), C (slot 2): fresh 1-token prompts (computed=0 < prefill=1)
    # with scheduler-padded placeholder drafts scheduled_drafts=[2, 2, 2].
    req_states.add_request(
        "A",
        prompt_len=4,
        all_token_ids=[1, 2, 3, 4],
        num_computed_tokens=4,
        max_tokens=5,
    )
    req_states.min_num_output_tokens[req_states.req_id_to_index["A"]] = 4
    req_states.add_request(
        "B", prompt_len=1, all_token_ids=[5], num_computed_tokens=0, max_tokens=16
    )
    req_states.add_request(
        "C", prompt_len=1, all_token_ids=[6], num_computed_tokens=0, max_tokens=16
    )

    verify_costs = np.ones(16, dtype=np.float64)
    manager = make_manager(np.full((4, 2), 0.95, dtype=np.float32), verify_costs)
    manager.req_states = req_states
    slots = np.array(
        [req_states.req_id_to_index[r] for r in ("A", "B", "C")], dtype=np.int32
    )
    num_scheduled = np.array([3, 3, 3], dtype=np.int32)
    num_drafts = np.array([2, 2, 2], dtype=np.int32)
    raw_cu_logits = np.array([0, 3, 6, 9], dtype=np.int32)

    num_tokens = manager.get_num_tokens(num_scheduled, num_drafts, slots)
    assert num_tokens == 3
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [0, 0, 0]
    assert manager._batch_budget.draft_budget == 0
    compacted, cu_logits = manager.compact_batch(
        num_drafts, num_scheduled, raw_cu_logits
    )
    assert compacted.tolist() == [1, 1, 1]
    assert cu_logits.tolist() == [0, 1, 2, 3]


def test_padded_fresh_prefill_upper_bound_is_exact_under_av(monkeypatch):
    """P0-A: Stripped -1 placeholder drafts on a fresh 1-token prompt must not
    inflate num_scheduled_tokens / seq_lens_cpu_upper_bound above query_lens_cpu,
    which would make Mamba2 see has_prior_state=True on num_computed_tokens=0."""
    import vllm.v1.worker.gpu.model_runner as mr_module
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadataBuilder
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    # "A": running decode with 16 computed tokens and 4 real drafts.
    # "B": fresh 1-token prompt (num_computed_tokens == 0) padded with [-1]*4.
    req_states.add_request(
        "A",
        prompt_len=8,
        all_token_ids=list(range(8)),
        num_computed_tokens=16,
        max_tokens=32,
    )
    req_states.add_request(
        "B", prompt_len=1, all_token_ids=[42], num_computed_tokens=0, max_tokens=32
    )

    # Verify costs admit all 4 of A's real drafts while B's 4 placeholders are stripped
    # (total batch tokens = 2 non-draft + 4 = 6).
    verify_costs = np.array(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0, 100.0],
        dtype=np.float64,
    )
    confidences = np.full((4, 4), 0.95, dtype=np.float32)
    manager = make_manager(confidences, verify_costs)
    manager.req_states = req_states
    manager._confidence_probs = torch.from_numpy(confidences)
    manager._batch_draft_capacity = torch.empty(4, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(4, dtype=torch.int32)
    manager._cu_num_logits = torch.empty(5, dtype=torch.int32)
    manager.query_start_loc = torch.empty(5, dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = False

    monkeypatch.setattr(
        adaptive_module,
        "async_tensor_h2d",
        lambda array, *, out: out.copy_(torch.from_numpy(array)),
    )
    monkeypatch.setattr(
        adaptive_module,
        "assign_draft_token_budget",
        lambda probs, idx, caps, budget, survival: caps.clamp_(max=budget),
    )
    monkeypatch.setattr(
        mr_module,
        "async_tensor_h2d",
        lambda array, *, device=None, dtype=None, out=None: (
            out.copy_(torch.as_tensor(array))
            if out is not None
            else torch.as_tensor(array, dtype=dtype)
        ),
    )
    monkeypatch.setattr(
        mr_module,
        "expand_idx_mapping",
        lambda idx, total_logits, cu_logits, max_q: (
            torch.zeros(total_logits, dtype=torch.int64),
            torch.zeros(total_logits, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(mr_module, "prepare_prefill_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(
        mr_module,
        "prepare_pos_seq_lens",
        lambda idx, qsl, comp, pos, seq_lens: seq_lens[: idx.shape[0]].copy_(
            comp[idx] + qsl[1 : idx.shape[0] + 1] - qsl[: idx.shape[0]]
        ),
    )
    monkeypatch.setattr(
        mr_module,
        "combine_sampled_and_draft_tokens",
        lambda *a, **kw: torch.arange(a[8], dtype=torch.int64),
    )

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.req_states = req_states
    runner.decode_query_len = 5
    runner.max_num_reqs = 4
    runner.device = torch.device("cpu")
    runner.adaptive_verification = manager
    runner.pcp_manager = None
    runner.use_pp = False
    runner.fast_prefill = None
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)
    runner.input_buffers = SimpleNamespace(
        is_padding=torch.zeros(64, dtype=torch.bool),
        query_start_loc=torch.zeros(5, dtype=torch.int32),
        input_ids=torch.zeros(64, dtype=torch.int32),
        positions=torch.zeros(64, dtype=torch.int64),
        seq_lens=torch.zeros(4, dtype=torch.int32),
    )

    sched_out = SimpleNamespace(
        num_scheduled_tokens={"A": 5, "B": 5},
        total_num_scheduled_tokens=10,
        scheduled_spec_decode_tokens={"A": [10, 11, 12, 13], "B": [-1, -1, -1, -1]},
        has_structured_output_requests=False,
        mamba_prefill_checkpoints=None,
    )
    batch_state, uniform_tok_count = runner.gather_batch_req_state(sched_out, False)
    assert batch_state is not None
    assert uniform_tok_count is None
    assert batch_state.req_ids == ["A", "B"]
    assert manager.get_scheduled_tokens_upper_bound().tolist() == [5, 1]
    assert manager.get_scheduled_tokens_upper_bound().dtype == np.int32

    batch_desc = BatchExecutionDescriptor(
        cg_mode=adaptive_module.CUDAGraphMode.NONE,
        num_tokens=batch_state.num_tokens,
        num_reqs=None,
    )
    input_batch = runner.prepare_inputs(sched_out, batch_state, batch_desc, 0)

    # Raw scheduled counts stay intact on InputBatch while seq_lens_cpu_upper_bound
    # uses the tight AV bound (excluding B's stripped placeholders).
    assert input_batch.num_scheduled_tokens.tolist() == [5, 5]
    assert input_batch.seq_lens_cpu_upper_bound.tolist() == [21, 1]
    query_lens_cpu = torch.diff(torch.from_numpy(input_batch.query_start_loc_np))
    assert query_lens_cpu.tolist() == [5, 1]
    has_prior_state = input_batch.seq_lens_cpu_upper_bound > query_lens_cpu
    assert has_prior_state.tolist() == [True, False]

    # Verify Mamba-style decode/prefill split keeps B as a clean 0-context prefill.
    cm = CommonAttentionMetadata(
        query_start_loc=input_batch.query_start_loc,
        query_start_loc_cpu=torch.from_numpy(input_batch.query_start_loc_np),
        seq_lens=input_batch.seq_lens,
        seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
        max_seq_len=21,
        num_reqs=2,
        num_actual_tokens=input_batch.num_tokens,
        max_query_len=input_batch.max_query_len or 5,
        block_table_tensor=torch.zeros(2, 1, dtype=torch.int32),
        slot_mapping=torch.zeros(input_batch.num_tokens, dtype=torch.int64),
        is_prefilling=torch.from_numpy(input_batch.is_prefilling_np),
    )
    assert split_decodes_and_prefills(
        cm, decode_threshold=5, treat_short_extends_as_decodes=False
    ) == (1, 1, 5, 1)
    num_computed_p_cpu, qsl_p_cpu = (
        BaseMambaAttentionMetadataBuilder._prefill_cpu_metadata(None, cm, 2, 1, 5)  # type: ignore[arg-type]
    )
    assert num_computed_p_cpu.tolist() == [0]
    assert qsl_p_cpu.tolist() == [0, 1]

    # When draft_budget < eligible_drafts (budget=2 < 4), tight upper bound also
    # clamps per-request drafts to draft_budget ([1+2, 1+0] = [3, 1]).
    manager.cost_tables = (
        np.zeros(5),
        np.array(
            [1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            dtype=np.float64,
        ),
    )
    batch_state_clamped, _ = runner.gather_batch_req_state(sched_out, False)
    assert batch_state_clamped is not None
    assert manager.get_scheduled_tokens_upper_bound().tolist() == [3, 1]
    input_batch_clamped = runner.prepare_inputs(
        sched_out,
        batch_state_clamped,
        BatchExecutionDescriptor(
            cg_mode=adaptive_module.CUDAGraphMode.NONE,
            num_tokens=batch_state_clamped.num_tokens,
            num_reqs=None,
        ),
        0,
    )
    assert input_batch_clamped.num_scheduled_tokens.tolist() == [5, 5]
    assert input_batch_clamped.seq_lens_cpu_upper_bound.tolist() == [19, 1]


def test_all_zero_eligible_drafts_preserves_full_cudagraph_max_query_len(monkeypatch):
    """P0-C: When all decode rows cap eligible_drafts=0, FULL CUDA-graph replay
    must preserve batch_desc.max_query_len (1 + K) while eager uses tight 1."""
    import vllm.v1.worker.gpu.model_runner as mr_module
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    for req_id in ("d0", "d1"):
        req_states.add_request(
            req_id,
            prompt_len=8,
            all_token_ids=list(range(8)),
            num_computed_tokens=16,
            max_tokens=9,
        )
        req_states.min_num_output_tokens[req_states.req_id_to_index[req_id]] = 8

    confidences = np.full((4, 4), 0.95, dtype=np.float32)
    manager = make_manager(confidences, np.ones(16, dtype=np.float64))
    manager.req_states = req_states
    manager._confidence_probs = torch.from_numpy(confidences)
    manager._batch_draft_capacity = torch.empty(4, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(4, dtype=torch.int32)
    manager._cu_num_logits = torch.empty(5, dtype=torch.int32)
    manager.query_start_loc = torch.empty(5, dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = False

    monkeypatch.setattr(
        adaptive_module,
        "async_tensor_h2d",
        lambda array, *, out: out.copy_(torch.from_numpy(array)),
    )
    monkeypatch.setattr(
        mr_module,
        "async_tensor_h2d",
        lambda array, *, device=None, dtype=None, out=None: (
            out.copy_(torch.as_tensor(array))
            if out is not None
            else torch.as_tensor(array, dtype=dtype)
        ),
    )
    monkeypatch.setattr(
        mr_module,
        "expand_idx_mapping",
        lambda idx, total_logits, cu_logits, max_q: (
            torch.zeros(total_logits, dtype=torch.int64),
            torch.zeros(total_logits, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        mr_module,
        "prepare_pos_seq_lens",
        lambda idx, qsl, comp, pos, seq_lens: seq_lens[: idx.shape[0]].copy_(
            comp[idx] + qsl[1 : idx.shape[0] + 1] - qsl[: idx.shape[0]]
        ),
    )
    monkeypatch.setattr(
        mr_module,
        "combine_sampled_and_draft_tokens",
        lambda *a, **kw: torch.arange(a[8], dtype=torch.int64),
    )

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.req_states = req_states
    runner.decode_query_len = 5
    runner.max_num_reqs = 4
    runner.device = torch.device("cpu")
    runner.adaptive_verification = manager
    runner.pcp_manager = None
    runner.use_pp = False
    runner.fast_prefill = None
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)
    runner.input_buffers = SimpleNamespace(
        is_padding=torch.zeros(64, dtype=torch.bool),
        query_start_loc=torch.zeros(5, dtype=torch.int32),
        input_ids=torch.zeros(64, dtype=torch.int32),
        positions=torch.zeros(64, dtype=torch.int64),
        seq_lens=torch.zeros(4, dtype=torch.int32),
    )

    sched_out = SimpleNamespace(
        num_scheduled_tokens={"d0": 5, "d1": 5},
        total_num_scheduled_tokens=10,
        scheduled_spec_decode_tokens={"d0": [1, 2, 3, 4], "d1": [5, 6, 7, 8]},
        has_structured_output_requests=False,
        mamba_prefill_checkpoints=None,
    )

    # Varlen FULL CUDA graph with max_query_len = 1 + K = 5.
    state_full, _ = runner.gather_batch_req_state(sched_out, False)
    assert state_full is not None
    assert state_full.decode_graph_eligible
    assert manager.get_scheduled_tokens_upper_bound().tolist() == [1, 1]
    batch_full = runner.prepare_inputs(
        sched_out,
        state_full,
        BatchExecutionDescriptor(
            cg_mode=adaptive_module.CUDAGraphMode.FULL,
            num_tokens=10,
            num_reqs=2,
            max_query_len=5,
        ),
        0,
    )
    assert batch_full.num_scheduled_tokens.tolist() == [5, 5]
    assert batch_full.seq_lens_cpu_upper_bound.tolist() == [17, 17]
    assert batch_full.max_query_len == 5

    # Eager (CUDAGraphMode.NONE): max_query_len tightens to 1.
    state_eager, _ = runner.gather_batch_req_state(sched_out, False)
    assert state_eager is not None
    batch_eager = runner.prepare_inputs(
        sched_out,
        state_eager,
        BatchExecutionDescriptor(
            cg_mode=adaptive_module.CUDAGraphMode.NONE,
            num_tokens=state_eager.num_tokens,
            num_reqs=None,
        ),
        0,
    )
    assert batch_eager.num_scheduled_tokens.tolist() == [5, 5]
    assert batch_eager.seq_lens_cpu_upper_bound.tolist() == [17, 17]
    assert batch_eager.max_query_len == 1


def test_padded_prefills_sort_after_partial_decodes_under_av(monkeypatch):
    """P0-B: Under AV, neither a padded fresh 1-token prompt nor a padded
    1-token prompt tail may interleave between full-width and partial-width
    verification decodes and desynchronize CPU/GPU prefill split offsets."""
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=256,
        max_num_batched_tokens=256,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    req_states.add_request(
        "A",
        prompt_len=16,
        all_token_ids=list(range(16)),
        num_computed_tokens=16,
        max_tokens=64,
    )
    req_states.add_request(
        "B", prompt_len=1, all_token_ids=[7], num_computed_tokens=0, max_tokens=64
    )
    req_states.add_request(
        "tail",
        prompt_len=129,
        all_token_ids=list(range(129)),
        num_computed_tokens=128,
        max_tokens=64,
    )
    req_states.add_request(
        "D",
        prompt_len=20,
        all_token_ids=list(range(20)),
        num_computed_tokens=20,
        max_tokens=64,
    )

    # Steep cliff after 6 total tokens (4 non-draft + budget 2) -> draft_budget = 2.
    verify_costs = np.array(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        dtype=np.float64,
    )
    confidences = np.zeros((4, 4), dtype=np.float32)
    confidences[req_states.req_id_to_index["A"]] = 0.99
    confidences[req_states.req_id_to_index["D"]] = 0.40
    manager = make_manager(confidences, verify_costs)
    manager.req_states = req_states

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.req_states = req_states
    runner.decode_query_len = 5
    runner.adaptive_verification = manager
    runner.pcp_manager = None
    runner.use_pp = False

    # Input dict intentionally puts padded prefill B and padded tail ahead of D.
    sched_out = SimpleNamespace(
        num_scheduled_tokens={"A": 5, "B": 5, "tail": 5, "D": 3},
        total_num_scheduled_tokens=18,
        scheduled_spec_decode_tokens={
            "A": [1, 2, 3, 4],
            "B": [-1, -1, -1, -1],
            "tail": [-1, -1, -1, -1],
            "D": [5, 6],
        },
    )
    state, _ = runner.gather_batch_req_state(sched_out, False)
    assert state is not None
    assert state.req_ids == ["A", "D", "tail", "B"]
    assert state.num_tokens == 6  # 4 non-draft + 2 budget

    assert state.num_draft_tokens_np is not None
    raw_cu_logits = np.array([0, 5, 8, 13, 18], dtype=np.int32)
    compacted_cpu, _ = manager.compact_batch(
        state.num_draft_tokens_np, state.num_scheduled_tokens, raw_cu_logits
    )
    # CPU evenly splits budget=2 across [A, D] -> [2, 2, 1, 1];
    # GPU awards budget=2 to high-confidence A -> [3, 1, 1, 1].
    assert compacted_cpu.tolist() == [2, 2, 1, 1]
    qsl_cpu = torch.tensor([0, 2, 4, 5, 6], dtype=torch.int32)
    qsl_gpu = torch.tensor([0, 3, 4, 5, 6], dtype=torch.int32)

    # Both DefaultModelState (is_prefilling=[F, F, T, T]) and MambaHybridModelState
    # (is_prefilling=[F, F, F, T]) see identical CPU and GPU split offsets!
    for is_pref_list, expected_decodes, expected_toks in (
        ([False, False, True, True], 2, 4),
        ([False, False, False, True], 3, 5),
    ):
        cm = CommonAttentionMetadata(
            query_start_loc=qsl_gpu,
            query_start_loc_cpu=qsl_cpu,
            seq_lens=torch.tensor([19, 21, 129, 1], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([21, 23, 129, 1], dtype=torch.int32),
            max_seq_len=129,
            num_reqs=4,
            num_actual_tokens=6,
            max_query_len=5,
            block_table_tensor=torch.zeros(4, 1, dtype=torch.int32),
            slot_mapping=torch.zeros(6, dtype=torch.int64),
            is_prefilling=torch.tensor(is_pref_list, dtype=torch.bool),
        )
        num_d, num_p, num_d_toks, _ = split_decodes_and_prefills(
            cm, decode_threshold=5, treat_short_extends_as_decodes=False
        )
        assert num_d == expected_decodes
        assert num_d_toks == expected_toks
        qsl_p = qsl_gpu[-num_p - 1 :] - num_d_toks
        assert qsl_p[0].item() == 0


def test_validate_adaptive_verification_rejects_ubatch_pcp_and_empty_decode():
    """Config validation rejects ubatching, PCP/Q_PROJ, empty decode, enc-dec."""

    def _make_cfg(**overrides):
        return SimpleNamespace(
            speculative_config=SimpleNamespace(enable_adaptive_verification=True),
            compilation_config=CompilationConfig(
                cudagraph_mode=overrides.get("cudagraph_mode", CUDAGraphMode.FULL),
                decode_cudagraph_capture_request_sizes=overrides.get("decode_sizes"),
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=overrides.get("pp", 1),
                prefill_context_parallel_size=overrides.get("pcp", 1),
                prefill_context_parallel_group_sizes=overrides.get("pcp_groups", {}),
                use_ubatching=overrides.get("use_ubatching", False),
                num_ubatches=overrides.get("num_ubatches", 1),
            ),
            model_config=SimpleNamespace(
                is_encoder_decoder=overrides.get("is_encoder_decoder", False)
            ),
        )

    with pytest.raises(ValueError, match="decode_cudagraph_capture_request_sizes"):
        VllmConfig._validate_adaptive_verification(
            _make_cfg(cudagraph_mode=CUDAGraphMode.FULL, decode_sizes=[])
        )
    with pytest.raises(ValueError, match="prefill context parallelism"):
        VllmConfig._validate_adaptive_verification(_make_cfg(pcp=2))
    with pytest.raises(ValueError, match="prefill context parallelism"):
        VllmConfig._validate_adaptive_verification(
            _make_cfg(pcp_groups={ParallelGroup.Q_PROJ: 2})
        )
    with pytest.raises(ValueError, match="microbatching"):
        VllmConfig._validate_adaptive_verification(
            _make_cfg(use_ubatching=True, num_ubatches=2)
        )
    with pytest.raises(ValueError, match="encoder-decoder"):
        VllmConfig._validate_adaptive_verification(_make_cfg(is_encoder_decoder=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_padded_one_token_prompt_logprobs_emits_zero_rows_and_masks_stale_tail():
    """Padded 1-token prefill must emit zero prompt logprob rows and never read
    stale token IDs left in a reused request slot's suffix."""
    from vllm.sampling_params import SamplingParams

    device = torch.device("cuda")
    worker = PromptLogprobsWorker(max_num_reqs=4, device=device)
    worker.add_request("req_1tok_padded", 0, SamplingParams(prompt_logprobs=2))

    # Slot 0 holds a 1-token prompt (id 42), padded to 1 + K = 5 tokens.
    # Trailing positions 1..4 contain sentinel IDs from a previous occupant.
    all_token_ids = torch.zeros((4, 16), dtype=torch.int32, device=device)
    all_token_ids[0, 0] = 42
    all_token_ids[0, 1:5] = torch.tensor([9001, 9002, 9003, 9004], device=device)
    num_computed = torch.zeros(4, dtype=torch.int32, device=device)
    prompt_lens_np = np.array([1, 0, 0, 0], dtype=np.int32)
    prompt_lens_gpu = torch.tensor(prompt_lens_np, dtype=torch.int32, device=device)

    qsl_np = np.array([0, 5], dtype=np.int32)
    idx_np = np.array([0], dtype=np.int32)
    input_batch = SimpleNamespace(
        req_ids=["req_1tok_padded"],
        num_tokens=5,
        idx_mapping_np=idx_np,
        idx_mapping=torch.tensor(idx_np, dtype=torch.int32, device=device),
        query_start_loc_np=qsl_np,
        query_start_loc=torch.tensor(qsl_np, dtype=torch.int32, device=device),
        num_scheduled_tokens=np.array([5], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([1], dtype=np.int32),
    )

    masked_ids = get_prompt_logprobs_token_ids(
        5,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        num_computed,
        all_token_ids,
        prompt_lens=prompt_lens_gpu,
    )
    assert masked_ids.tolist() == [0, 0, 0, 0, 0]

    hidden = torch.zeros((5, 8), dtype=torch.float32, device=device)
    result = worker.compute_prompt_logprobs(
        logits_fn=lambda h: torch.zeros((h.shape[0], 64), device=device),
        hidden_states=hidden,
        input_batch=input_batch,
        all_token_ids=all_token_ids,
        num_computed_tokens=num_computed,
        prompt_lens=prompt_lens_np,
        prompt_lens_gpu=prompt_lens_gpu,
    )
    assert result == {}
