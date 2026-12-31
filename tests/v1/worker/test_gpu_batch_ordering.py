# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch ordering and classification in Model Runner V2 (vllm.v1.worker.gpu).

split_decodes_and_prefills assumes decode -> short_extend -> prefill request
ordering. With spec decode (decode_query_len > 1), a shorter chunked-prefill
tail sorted in front of the uniform decodes misclassifies every decode as a
prefill.

Conversely, a prompt chunk of exactly decode_query_len tokens has a decode
batch's shape, and must not be classified as a uniform decode batch.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu import pcp_manager as pcp
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_runner import GPUModelRunner, sort_batch_req_ids
from vllm.v1.worker.utils import get_uniform_decode_token_count


def _make_common_attn_metadata(query_lens: list[int]) -> CommonAttentionMetadata:
    num_reqs = len(query_lens)
    num_tokens = sum(query_lens)
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32)
    torch.cumsum(
        torch.tensor(query_lens, dtype=torch.int32), 0, out=query_start_loc[1:]
    )
    seq_lens = torch.tensor([1000 + q for q in query_lens], dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        max_seq_len=int(seq_lens.max()),
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=max(query_lens),
        block_table_tensor=torch.zeros(num_reqs, 1, dtype=torch.int32),
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64),
    )


def _make_runner(
    req_states: dict[str, tuple[int, int]], decode_query_len: int = 8
) -> Any:
    """Build a runner stub from {req_id: (num_computed_tokens, prefill_len)}."""
    prefill_lens = np.array([s[1] for s in req_states.values()], dtype=np.int32)
    num_computed = np.array([s[0] for s in req_states.values()], dtype=np.int32)
    runner: Any = GPUModelRunner.__new__(GPUModelRunner)
    runner.decode_query_len = decode_query_len
    runner.adaptive_verification = None
    runner.pcp_manager = None
    runner.use_pp = False
    runner.req_states = SimpleNamespace(
        req_id_to_index={req_id: i for i, req_id in enumerate(req_states)},
        # The runner keeps this as min(num_computed_tokens, prefill_len).
        num_computed_prefill_tokens=np.minimum(num_computed, prefill_lens),
        prefill_len=SimpleNamespace(np=prefill_lens),
    )
    return runner


def _uniform_token_count(
    req_states: dict[str, tuple[int, int]],
    query_len: int,
    dummy_run: bool = False,
) -> int | None:
    """Classify via the runner's pre-dispatch gather, as execute_model does."""
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={req_id: query_len for req_id in req_states},
        total_num_scheduled_tokens=query_len * len(req_states),
        scheduled_spec_decode_tokens={},
    )
    runner = _make_runner(req_states, decode_query_len=query_len)
    _, uniform_tok_count = runner.gather_batch_req_state(scheduler_output, dummy_run)
    return uniform_tok_count


def test_spec_decode_batch_is_uniform_decode():
    # decode_query_len == 8 (K=7): every request past its prefill.
    decodes = {f"d{i}": (16, 16) for i in range(6)}
    assert _uniform_token_count(decodes, 8) == 8


def test_adaptive_verification_sizes_only_batches_with_drafts():
    decodes = {"d0": (16, 16), "d1": (16, 16)}
    runner = _make_runner(decodes, decode_query_len=8)
    manager = SimpleNamespace(
        get_num_tokens=lambda scheduled, drafts, slots: int((scheduled - drafts).sum())
    )
    runner.adaptive_verification = manager
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={req_id: 8 for req_id in decodes},
        total_num_scheduled_tokens=16,
        scheduled_spec_decode_tokens={},
    )

    state, uniform_tok_count = runner.gather_batch_req_state(scheduler_output, False)
    assert state is not None
    assert state.num_tokens == 16
    assert uniform_tok_count == 8

    scheduler_output.scheduled_spec_decode_tokens = {
        req_id: [1, 2] for req_id in decodes
    }
    state, uniform_tok_count = runner.gather_batch_req_state(scheduler_output, False)
    assert state is not None
    assert state.num_tokens == 12
    assert uniform_tok_count is None


def test_prompt_chunk_of_decode_query_len_is_not_uniform_decode():
    # Two prompt chunks whose query length coincides with the K+1 spec-decode
    # query length must reject the batch (issue #49918).
    batch = {f"d{i}": (16, 16) for i in range(6)}
    batch.update({f"p{i}": (8, 40) for i in range(2)})
    assert _uniform_token_count(batch, 8) is None

    # Same collision without spec decoding: 1-token prompt vs 1-token decode.
    assert _uniform_token_count({"p0": (0, 1)}, 1) is None

    # A fresh prompt of exactly decode_query_len tokens.
    assert _uniform_token_count({"p0": (0, 8)}, 8) is None


def test_one_new_prompt_token_over_context_runs_as_decode():
    # A prompt tail padded with placeholder drafts and a one-token mid-prompt
    # chunk both compute like decodes. A fresh one-token prompt and a real
    # multi-token chunk don't.
    batch = {"d0": (16, 16), "tail": (128, 129), "mid": (64, 129)}
    batch.update({"fresh": (0, 1), "chunk": (120, 129)})
    runner = _make_runner(batch, decode_query_len=4)
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"d0": 4, "tail": 4, "mid": 1, "fresh": 1, "chunk": 4},
        total_num_scheduled_tokens=14,
        scheduled_spec_decode_tokens={"d0": [1, 2, 3], "tail": [-1] * 3},
    )
    state, _ = runner.gather_batch_req_state(scheduler_output, False)
    assert state is not None
    runs_as_decode = dict(zip(state.req_ids, state.prefill_runs_as_decode_np))
    assert runs_as_decode == {
        "d0": False,
        "tail": True,
        "mid": True,
        "fresh": False,
        "chunk": False,
    }


def test_one_token_prompt_tail_with_prior_context_is_uniform_decode():
    # Replaying the last prompt token over existing context (full prefix-cache
    # hit or P/D KV import) computes exactly like a decode.
    batch = {"d0": (16, 16), "d1": (16, 16), "p0": (128, 129)}
    assert _uniform_token_count(batch, 1) == 1

    # A fresh 1-token prompt alongside it has no prior state.
    batch["p1"] = (0, 1)
    assert _uniform_token_count(batch, 1) is None

    # Only one-token tails qualify, not K+1 chunks with prior context.
    assert _uniform_token_count({"d0": (16, 16), "p0": (120, 129)}, 8) is None


def test_padded_prompt_tail_with_prior_context_is_uniform_decode():
    # The scheduler pads a one-token prompt tail with K placeholder drafts to
    # keep the K+1 spec-decode shape; it verifies like any other decode.
    batch = {"d0": (16, 16), "d1": (16, 16), "p0": (128, 129)}
    runner = _make_runner(batch, decode_query_len=4)
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={req_id: 4 for req_id in batch},
        total_num_scheduled_tokens=12,
        scheduled_spec_decode_tokens={req_id: [-1] * 3 for req_id in batch},
    )
    state, uniform_tok_count = runner.gather_batch_req_state(scheduler_output, False)
    assert state.has_prefill and state.decode_graph_eligible
    assert uniform_tok_count == 4

    # Without the placeholder drafts, it is a real 4-token prompt chunk.
    del scheduler_output.scheduled_spec_decode_tokens["p0"]
    state, uniform_tok_count = runner.gather_batch_req_state(scheduler_output, False)
    assert not state.decode_graph_eligible
    assert uniform_tok_count is None


def _prepare_pcp_step(requests, width, drafts, dcp_size, rank=0):
    """Gather equal-width requests and prepare the CPU inputs for partitioning."""
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = dict.fromkeys(requests, width)
    output.total_num_scheduled_tokens = width * len(requests)
    output.scheduled_spec_decode_tokens = drafts
    device = torch.device("cpu")
    capacity = max(2, len(requests))  # Include a padded graph row for a single tail.
    manager = pcp.PCPManager(
        pcp_world_size=2,
        pcp_rank=rank,
        device=device,
        shard_decode_requests=dcp_size == 1,
        dcp_world_size=dcp_size,
        dcp_rank=rank % dcp_size,
        max_num_reqs=capacity,
        max_num_tokens=capacity * width,
    )
    runner = _make_runner(requests, decode_query_len=width)
    runner.pcp_manager = manager
    state, uniform = runner.gather_batch_req_state(output, False)
    dispatch_tokens = manager.get_num_tokens_for_dispatch(
        state.num_scheduled_tokens, pcp.get_prefill_mask(state)
    )
    batch = InputBatch.make_dummy(
        len(state.req_ids),
        state.num_tokens,
        InputBuffers(len(state.req_ids), state.num_tokens, device),
        is_padding=False,
        is_prefill=True,
    )
    batch.req_ids = state.req_ids
    batch.prefill_len_np = state.prefill_len_np
    batch.num_computed_tokens_np = state.num_computed_prefill_tokens_np
    batch.num_computed_prefill_tokens_np = state.num_computed_prefill_tokens_np
    batch.is_prefilling_np = state.is_prefilling_np
    batch.has_prefill = state.has_prefill
    batch.prefill_runs_as_decode_np = state.prefill_runs_as_decode_np
    batch.decode_graph_eligible = state.decode_graph_eligible
    context = torch.from_numpy(batch.num_computed_tokens_np)
    batch.positions += context.repeat_interleave(width)
    batch.seq_lens_cpu_upper_bound += context
    return manager, batch, uniform, dispatch_tokens


@pytest.mark.parametrize("dcp_size", [1, 2])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("drafts", [0, 3, 5])
@pytest.mark.parametrize("with_decode", [False, True])
def test_pcp_prompt_tail_decode_layout(dcp_size, rank, drafts, with_decode):
    """The whole tail follows decode ownership, replicated when DCP shards KV."""
    requests = {"decode": (16, 16)} if with_decode else {}
    requests["tail"] = (4096, 4097)
    width = 1 + drafts
    spec_tokens = {}
    if drafts:
        spec_tokens["tail"] = [-1] * drafts
        if with_decode:
            spec_tokens["decode"] = list(range(drafts))

    manager, batch, uniform, dispatch_tokens = _prepare_pcp_step(
        requests, width, spec_tokens, dcp_size, rank
    )
    assert batch.has_prefill and batch.decode_graph_eligible
    assert uniform == width
    assert dispatch_tokens == (width if dcp_size == 1 else batch.num_tokens)

    capacity = 1 if dcp_size == 1 and with_decode else 2
    desc = BatchExecutionDescriptor(
        CUDAGraphMode.FULL, capacity * width, capacity, width
    )
    local = manager.partition_batch(batch, desc)
    expected = batch.req_ids[rank::2] if dcp_size == 1 else batch.req_ids
    assert local.num_scheduled_tokens.tolist() == ([width] * len(expected) or [0])
    if expected:
        assert local.req_ids == expected
    assert not local.is_prefilling_np.any()
    assert local.num_reqs_after_padding == capacity
    assert local.max_query_len == width
    assert manager.global_batch.is_prefilling_np[batch.req_ids.index("tail")]


@pytest.mark.parametrize("dcp_size", [1, 2])
def test_pcp_prompt_tail_mixed_with_true_prefills(dcp_size):
    # All queries have the same shape, but only the tail can run as decode.
    requests = {"fresh": (0, 1), "tail": (32, 33), "two": (32, 34)}
    drafts = {"tail": [-1] * 3, "fresh": [-1] * 3, "two": [-1] * 2}
    manager, batch, uniform, dispatch_tokens = _prepare_pcp_step(
        requests, 4, drafts, dcp_size
    )
    assert not batch.decode_graph_eligible and uniform is None
    assert batch.prefill_runs_as_decode_np is not None
    mask = dict(zip(batch.req_ids, batch.prefill_runs_as_decode_np))
    assert mask == {"tail": True, "fresh": False, "two": False}
    assert dispatch_tokens == 8
    local = manager.partition_batch(
        batch,
        BatchExecutionDescriptor(CUDAGraphMode.NONE, dispatch_tokens, len(requests)),
    )
    assert local.req_ids[0] == "tail"
    assert local.num_scheduled_tokens.tolist() == [4, 1, 1, 1, 1]
    assert local.is_prefilling_np.tolist() == [False, True, True, True, True]

    # Backend reordering must carry the mask with the request rows.
    batch.prefill_runs_as_decode_np = np.array([True])
    with pytest.raises(ValueError, match="request phase mask"):
        pcp.get_prefill_mask(batch)


def test_dummy_batches_stay_uniform_decode():
    # Dummy batches have no request state to consult and must stay classified
    # by shape alone; rejecting them would make capture and replay disagree.
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={f"_dummy_req_{i}": 8 for i in range(4)},
        total_num_scheduled_tokens=32,
    )
    state, uniform_tok_count = _make_runner({}).gather_batch_req_state(
        scheduler_output, True
    )
    assert state is None
    assert uniform_tok_count == 8


def test_sort_batch_req_ids_no_spec():
    # decode_query_len == 1: plain ascending order (decodes first).
    num_tokens_per_req = {"p1": 100, "d1": 1, "p2": 7, "d2": 1}
    assert sort_batch_req_ids(num_tokens_per_req, {}, 1) == ["d1", "d2", "p2", "p1"]


def test_sort_batch_req_ids_spec_decode():
    # decode_query_len == 2 (MTP k=1): uniform decodes lead, then the 1-token
    # chunked-prefill tail, then longer prefills.
    num_tokens_per_req = {"tail": 1, "d1": 2, "p1": 100, "d2": 2}
    assert sort_batch_req_ids(num_tokens_per_req, {}, 2) == ["d1", "d2", "tail", "p1"]


def test_spec_decodes_lead_short_prefill_tail():
    # With the fixed ordering, split_decodes_and_prefills classifies the
    # uniform 2-token decodes as decodes even when a 1-token prefill tail is
    # in the batch (indexer-style: require_uniform, threshold=1+k).
    num_tokens_per_req = {"tail": 1, **{f"d{i}": 2 for i in range(8)}}
    req_ids = sort_batch_req_ids(num_tokens_per_req, {}, 2)
    query_lens = [num_tokens_per_req[r] for r in req_ids]
    assert query_lens == [2] * 8 + [1]

    num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
        split_decodes_and_prefills(
            _make_common_attn_metadata(query_lens),
            decode_threshold=2,
            require_uniform=True,
        )
    )
    assert (num_decodes, num_prefills) == (8, 1)
    assert (num_decode_tokens, num_prefill_tokens) == (16, 1)


def test_uniform_decode_uses_state_index_not_batch_position():
    """The gather must read each request's own state, not its batch slot.

    Batch position and state index diverge as requests come and go; here the
    only prefilling request sits at state index 0, so a gather keyed on batch
    position would read its row and wrongly reject the two decodes.
    """
    runner: Any = GPUModelRunner.__new__(GPUModelRunner)
    runner.decode_query_len = 8
    runner.adaptive_verification = None
    runner.pcp_manager = None
    runner.use_pp = False
    # State arrays in state-index order: a prefilling request, then two decodes.
    runner.req_states = SimpleNamespace(
        req_id_to_index={"prefilling": 0, "decode_a": 1, "decode_b": 2},
        num_computed_prefill_tokens=np.array([8, 16, 16], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([40, 16, 16], dtype=np.int32)),
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"decode_a": 8, "decode_b": 8},
        total_num_scheduled_tokens=16,
        scheduled_spec_decode_tokens={},
    )

    state, uniform_tok_count = runner.gather_batch_req_state(scheduler_output, False)
    assert not state.has_prefill
    assert uniform_tok_count == 8

    # Scheduling the prefilling request alongside them must reject the batch.
    scheduler_output.num_scheduled_tokens = {
        "decode_a": 8,
        "prefilling": 8,
        "decode_b": 8,
    }
    scheduler_output.total_num_scheduled_tokens = 24
    state, uniform_tok_count = runner.gather_batch_req_state(scheduler_output, False)
    assert state.has_prefill
    assert uniform_tok_count is None


def test_uniform_decode_predicate():
    # Shape and decode-graph eligibility must both pass.
    assert get_uniform_decode_token_count(2, 16, 8, True) == 8
    assert get_uniform_decode_token_count(2, 16, 8, False) is None
    # 12 tokens over 2 requests is no shared query length.
    assert get_uniform_decode_token_count(2, 12, 8, True) is None


def test_no_speculator_dispatches_on_query_length_alone():
    """No speculator may pick its cudagraph from a shape-only test.

    Written over the whole package because speculators are added by copying an
    existing one: the shape-only call already reappeared verbatim in a
    speculator added after the original call sites were fixed.
    """
    import vllm.v1.worker.gpu.spec_decode as spec_decode

    shape_only = {"get_uniform_token_count", "is_uniform_query_len"}
    root = Path(spec_decode.__file__).parent
    offenders = []
    for path in sorted(root.rglob("speculator.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name in shape_only:
                offenders.append(f"{path.relative_to(root)}:{node.lineno} {name}")

    assert not offenders, (
        "these speculators classify a decode batch by query length alone; use "
        f"get_uniform_decode_token_count instead: {offenders}"
    )
