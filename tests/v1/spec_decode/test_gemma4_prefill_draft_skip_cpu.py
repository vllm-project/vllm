# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU control-flow tests for the one-token proposal bypass.

The existing prompt-lookup suite requires CUDA. Execute the actual class with
its inference parent and lookup kernel replaced by spies, so these tests check
routing and tensor-state changes without loading the CUDA serving stack.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def make_speculator():
    path = Path(__file__).resolve().parents[3] / (
        "vllm/v1/worker/gpu/spec_decode/gemma4/prompt_lookup.py"
    )
    tree = ast.parse(path.read_text()).body
    cls = next(
        node
        for node in tree
        if isinstance(node, ast.ClassDef)
        and node.name == "Gemma4PromptLookupSpeculator"
    )
    scratch_fn = next(
        node
        for node in tree
        if isinstance(node, ast.FunctionDef) and node.name == "new_lookup_scratch"
    )

    class Parent:
        def __init__(self, config, device):
            self.vllm_config = config
            self.model_state = SimpleNamespace(
                supports_mm_inputs=False, prompt_embeds_state=None
            )
            self.max_num_reqs = 4
            self.num_speculative_steps = 15
            self.speculative_config = config.speculative_config
            self.enable_adaptive_verification = config.adaptive
            self.pcp_manager = None
            self.draft_watermarker = config.watermarker
            self.q_only_draft = config.q_only_draft
            self.draft_tokens = torch.full((4, 15), 7, device=device)
            self.calls = []
            self.row_mappings = []
            self.subset_calls = []
            self.compact_row_indices = torch.empty(4, dtype=torch.int64)
            self.prefill_req_indices = torch.empty(4, dtype=torch.int64)
            self.idx_mapping = torch.empty(4, dtype=torch.int64)

        def propose(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            mapping = getattr(self, "q_only_row_idx_mapping", None)
            self.row_mappings.append(None if mapping is None else mapping.tolist())
            self.before_proposal = self.draft_tokens.clone()
            self.draft_tokens[: args[0].num_reqs].fill_(7)
            return self.draft_tokens[: args[0].num_reqs]

        def propose_for_active_requests(self, batch, rows, *args):
            self.subset_calls.append(rows.copy())
            self.subset_steps = args[-1]
            count = len(rows)
            self.compact_row_indices[:count].copy_(torch.from_numpy(rows))
            self.idx_mapping[:count].copy_(
                batch.idx_mapping.index_select(0, self.compact_row_indices[:count])
            )
            self.draft_tokens[:count].fill_(7)
            return self.draft_tokens[:count]

    class RowPool:
        """Stands in for pinned host memory the GPU reads."""

        def __init__(self, size, dtype, max_concurrency=None):
            self.size, self.dtype = size, dtype
            self.max_concurrency = max_concurrency

        def copy_to_whole_uva(self, x):
            assert len(x) <= self.size
            whole = torch.full((self.size,), 99, dtype=self.dtype)
            whole[: len(x)] = torch.as_tensor(np.asarray(x), dtype=self.dtype)
            return whole

    lookup = Mock(side_effect=lambda *args, **kwargs: args[4].fill_(13))
    namespace = {
        "Gemma4Speculator": Parent,
        "torch": torch,
        "np": np,
        "MTP_DRAFT_STEPS": 9,
        "PROMPT_LOOKUP_MIN": 1,
        "PROMPT_LOOKUP_MAX": 8,
        "STATS": tuple(range(6)),
        "logger": Mock(),
        "prompt_lookup": lookup,
        "envs": SimpleNamespace(VLLM_GEMMA4_DRAFT_ROW_SKIP=False),
        "UvaBufferPool": RowPool,
        "LOG_EVERY": 4096,
        "Any": Any,
    }
    helper_path = path.with_name("prefill.py")
    policy = next(
        node
        for node in ast.parse(helper_path.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "can_compact_gemma4_prefill"
    )
    exec(
        compile(ast.Module(body=[policy], type_ignores=[]), str(helper_path), "exec"),
        namespace,
    )
    exec(
        compile(ast.Module(body=[scratch_fn, cls], type_ignores=[]), str(path), "exec"),
        namespace,
    )

    def make(
        limits=(1, 1, 1, 1),
        indices=(0, 1),
        attach=True,
        parallel=None,
        adaptive=False,
        q_only_draft=False,
        watermarker=None,
        max_concurrent_batches=2,
    ):
        topology = dict.fromkeys(
            (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            ),
            1,
        )
        topology.update(parallel or {})
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(**topology),
            model_config=SimpleNamespace(enable_prompt_embeds=False),
            adaptive=adaptive,
            q_only_draft=q_only_draft,
            watermarker=watermarker,
            max_concurrent_batches=max_concurrent_batches,
            speculative_config=SimpleNamespace(draft_sample_method="greedy"),
        )
        spec = namespace["Gemma4PromptLookupSpeculator"](config, torch.device("cpu"))
        prompt_len = np.array([100, 200, 300, 400], dtype=np.int32)
        states = SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=torch.zeros(4, 1)),
            total_len=SimpleNamespace(gpu=torch.zeros(4)),
            prompt_len=SimpleNamespace(np=prompt_len),
            max_seq_len=prompt_len + np.array(limits, dtype=np.int32),
        )
        if attach:
            spec.attach_request_states(states)
        spec.lookup_drafts.fill_(99)
        spec.lookup_extended.fill_(1)
        batch = SimpleNamespace(
            num_reqs=len(indices),
            idx_mapping_np=np.array(indices, dtype=np.int64),
            idx_mapping=torch.tensor(indices, dtype=torch.int64),
            positions=torch.zeros(len(indices), dtype=torch.int64),
        )
        return spec, batch, states, lookup

    return make


def propose(spec, batch, sampled=1, **kwargs):
    per_req = torch.full((batch.num_reqs,), sampled, dtype=torch.int32)
    return spec.propose(
        batch,
        {},
        {},
        torch.zeros(batch.num_reqs, 1),
        None,
        per_req,
        torch.zeros_like(per_req),
        torch.zeros(4, 1),
        torch.zeros(1, 4),
        torch.ones(4),
        torch.zeros(4),
        **kwargs,
    )


@pytest.mark.parametrize("indices", [(0,), (3, 1)])
def test_one_token_batch_skips_mtp_and_lookup_and_clears_drafts(
    make_speculator, indices
):
    spec, batch, _, lookup = make_speculator(indices=indices)
    result = propose(spec, batch)
    assert result.shape == (len(indices), 15)
    assert not result.any() and not spec.draft_tokens[: len(indices)].any()
    assert spec.lookup_extended.tolist() == [0 if i in indices else 1 for i in range(4)]
    assert spec.calls == [] and spec.steps == 0
    lookup.assert_not_called()


def test_explicit_prefill_bypasses_drafting_independently_of_output_sentinel(
    make_speculator,
):
    spec, batch, states, lookup = make_speculator(limits=(20, 20, 20, 20))
    states.prefill_only = np.array([True, False, False, False])
    spec.attach_request_states(states)
    result = propose(spec, batch, sampled=0)
    assert spec.subset_calls[0].tolist() == [1]
    assert result.tolist() == [[0] * 15, [13] * 15]
    assert lookup.call_args.args[2].tolist() == [1]


def test_homogeneous_explicit_prefill_skips_drafts(make_speculator):
    spec, batch, states, lookup = make_speculator()
    states.prefill_only = np.array([True, True, False, False])
    spec.attach_request_states(states)
    assert not propose(spec, batch, sampled=0).any()
    assert spec.calls == []
    lookup.assert_not_called()


def test_explicit_prefill_never_falls_back_to_unsupported_proposal(make_speculator):
    spec, batch, states, lookup = make_speculator(adaptive=True)
    states.prefill_only = np.array([True, False, False, False])
    spec.attach_request_states(states)
    with pytest.raises(RuntimeError, match="cannot enter draft proposal"):
        propose(spec, batch, sampled=0)
    assert spec.calls == []
    lookup.assert_not_called()


@pytest.mark.parametrize(
    "options,kwargs,uses_lookup",
    [
        ({"limits": (2, 2, 1, 1)}, {}, True),
        ({"attach": False}, {}, False),
        ({}, {"dummy_run": True}, False),
        ({}, {"is_profile": True}, False),
        ({"adaptive": True}, {}, True),
        ({}, {"dp_sync_state": object()}, True),
        ({}, {"mm_inputs": ([], torch.zeros(2))}, True),
        *[
            ({"parallel": {name: 2}}, {}, True)
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        ],
        ({"indices": (-1, 1)}, {}, True),
        ({"indices": (4, 1)}, {}, True),
        ({"indices": ()}, {}, True),
    ],
)
def test_ordinary_and_unsupported_batches_keep_original_path(
    make_speculator,
    options,
    kwargs,
    uses_lookup,
):
    spec, batch, _, lookup = make_speculator(**options)
    result = propose(spec, batch, **kwargs)
    assert len(spec.calls) == 1
    assert spec.calls[0][0][0] is batch
    assert result.tolist() == [[13 if uses_lookup else 7] * 15] * batch.num_reqs
    assert lookup.call_count == int(uses_lookup)


@pytest.mark.parametrize("attribute", ["pcp_manager", "draft_watermarker"])
def test_late_bound_optional_features_keep_original_path(make_speculator, attribute):
    spec, batch, _, lookup = make_speculator()
    setattr(spec, attribute, object())
    propose(spec, batch)
    assert len(spec.calls) == 1
    lookup.assert_called_once()


@pytest.mark.parametrize("attribute", ["prompt_len_np", "max_seq_len_np"])
def test_short_cpu_metadata_keeps_original_path(make_speculator, attribute):
    spec, batch, _, lookup = make_speculator()
    setattr(spec, attribute, getattr(spec, attribute)[:1])
    propose(spec, batch)
    assert len(spec.calls) == 1
    lookup.assert_called_once()


def test_incomplete_cpu_mapping_keeps_original_path(make_speculator):
    spec, batch, _, lookup = make_speculator(indices=(0,))
    batch.num_reqs = 2
    propose(spec, batch)
    assert len(spec.calls) == 1
    lookup.assert_called_once()


def test_chunked_prefill_and_reused_slot_do_not_leave_stale_state(make_speculator):
    spec, batch, states, lookup = make_speculator(indices=(3,))
    # Non-final and final prompt chunks cannot need drafts for max_tokens=1.
    for sampled in (0, 0, 1):
        spec.draft_tokens.fill_(8)
        result = propose(spec, batch, sampled=sampled)
        assert not result.any() and spec.calls == []
    # RequestState updates these same CPU arrays when the slot is reused.
    states.max_seq_len[3] = states.prompt_len.np[3] + 128
    result = propose(spec, batch)
    assert result.tolist() == [[13] * 15]
    assert not spec.before_proposal[0].any()
    assert len(spec.calls) == 1 and lookup.call_count == 1


def test_mixed_batch_only_drafts_normal_requests_and_restores_output_order(
    make_speculator,
):
    spec, batch, _, lookup = make_speculator(
        limits=(128, 1, 128, 1), indices=(3, 0, 1, 2)
    )
    result = propose(spec, batch)
    assert spec.calls == []
    assert len(spec.subset_calls) == 1
    assert spec.subset_calls[0].tolist() == [1, 3]
    assert result.tolist() == [[0] * 15, [13] * 15, [0] * 15, [13] * 15]
    assert lookup.call_args.args[2].tolist() == [0, 2]
    assert spec.lookup_extended.tolist() == [1, 0, 1, 0]
    assert spec.steps == 1


@pytest.mark.parametrize("budget,mtp_steps", [(1, 1), (3, 3), (15, 9)])
def test_dynamic_draft_budget_reaches_native_and_compact_paths(
    make_speculator, budget, mtp_steps
):
    spec, batch, _, lookup = make_speculator(limits=(1, 128, 1, 1))
    propose(spec, batch, num_speculative_tokens=budget)
    assert spec.subset_steps == mtp_steps
    assert lookup.call_args.args[9] == mtp_steps

    spec, batch, _, lookup = make_speculator(limits=(128, 128, 1, 1))
    propose(spec, batch, num_speculative_tokens=budget)
    assert spec.calls[0][1]["num_speculative_tokens"] == mtp_steps
    assert lookup.call_args.args[9] == mtp_steps


def test_zero_dynamic_budget_skips_lookup_and_drafting(make_speculator):
    spec, batch, _, lookup = make_speculator(limits=(1, 128, 1, 1))
    result = propose(spec, batch, num_speculative_tokens=0)
    assert result.tolist() == [[-1] * 15] * 2
    assert spec.lookup_extended.tolist() == [0, 0, 1, 1]
    assert not spec.calls and not spec.subset_calls
    lookup.assert_not_called()


def test_zero_dynamic_budget_keeps_distributed_base_path(make_speculator):
    spec, batch, _, lookup = make_speculator()
    sync = object()
    propose(spec, batch, dp_sync_state=sync, num_speculative_tokens=0)
    assert spec.calls[0][1]["dp_sync_state"] is sync
    assert spec.calls[0][1]["num_speculative_tokens"] == 0
    lookup.assert_not_called()


@pytest.mark.parametrize(
    "unsupported",
    [
        "missing_state",
        "multimodal",
        "prompt_state",
        "prompt_config",
        "multiaxis_positions",
        "fast_prefill",
    ],
)
def test_mixed_compaction_requires_known_text_only_token_inputs(
    make_speculator,
    unsupported,
):
    spec, batch, _, lookup = make_speculator(limits=(1, 128, 1, 1))
    if unsupported == "missing_state":
        spec.model_state = None
    elif unsupported == "multimodal":
        spec.model_state.supports_mm_inputs = True
    elif unsupported == "prompt_state":
        spec.model_state.prompt_embeds_state = object()
    elif unsupported == "prompt_config":
        spec.vllm_config.model_config.enable_prompt_embeds = True
    elif unsupported == "multiaxis_positions":
        batch.positions = torch.zeros(2, 2)
    else:
        batch.fast_prefill = object()
    result = propose(spec, batch)
    assert len(spec.calls) == 1 and not spec.subset_calls
    assert result.tolist() == [[13] * 15] * batch.num_reqs
    lookup.assert_called_once()
    assert lookup.call_args.kwargs["scratch"] is spec.lookup_scratch
    assert spec.lookup_scratch.shape == (4, 2)
    assert spec.lookup_scratch.dtype == torch.int64
    assert spec.lookup_scratch[:, 0].eq(-1).all()
    assert spec.lookup_scratch[:, 1].eq(0).all()


def _mark_rows(spec, batch, computed=None, scheduled=None, prefill_len=None):
    """A Q-only drafter with row marking on, and the batch's prefill progress."""
    spec.q_only_draft = True
    spec.draft_row_skip = True
    n = batch.num_reqs
    batch.has_prefill = computed is not None
    batch.num_computed_tokens_np = np.array(computed or [0] * n, dtype=np.int32)
    batch.num_scheduled_tokens = np.array(scheduled or [1] * n, dtype=np.int32)
    batch.prefill_len_np = np.array(prefill_len or [0] * n, dtype=np.int32)


def test_marked_rows_stay_in_the_batch_with_negative_request_rows(make_speculator):
    spec, batch, _, lookup = make_speculator(
        limits=(128, 1, 128, 1), indices=(3, 0, 1, 2), q_only_draft=True
    )
    _mark_rows(spec, batch)
    result = propose(spec, batch)
    # One proposal over the whole batch, no compaction, no extra copies.
    assert len(spec.calls) == 1 and spec.calls[0][0][0] is batch
    assert spec.subset_calls == []
    assert [m[:4] for m in spec.row_mappings] == [[-1, 0, -1, 2]]
    assert spec.q_only_row_idx_mapping is None
    assert spec.last_draft_skipped_rows == 2
    assert lookup.call_args.args[2][:4].tolist() == [-1, 0, -1, 2]
    # Lookup flags are left to the lookup kernel, which skips marked rows.
    assert spec.lookup_extended.tolist() == [1, 1, 1, 1]
    assert result.shape == (4, 15) and spec.steps == 1


def test_non_final_prefill_chunks_are_marked(make_speculator):
    spec, batch, _, lookup = make_speculator(
        limits=(128, 128, 128, 128), indices=(0, 1, 2), q_only_draft=True
    )
    # Row 0 decodes, row 1 prefills a non-final chunk, row 2 its last chunk.
    _mark_rows(
        spec,
        batch,
        computed=[400, 64, 64],
        scheduled=[1, 64, 236],
        prefill_len=[100, 400, 300],
    )
    propose(spec, batch)
    assert [m[:3] for m in spec.row_mappings] == [[0, -1, 2]]
    assert spec.last_draft_skipped_rows == 1
    assert lookup.call_args.args[2][:3].tolist() == [0, -1, 2]


def test_batch_of_unread_rows_skips_drafting(make_speculator):
    spec, batch, states, lookup = make_speculator(
        limits=(128, 128, 128, 128), q_only_draft=True
    )
    states.prefill_only = np.array([True, False, False, False])
    spec.attach_request_states(states)
    _mark_rows(spec, batch, computed=[0, 0], scheduled=[64, 64], prefill_len=[64, 300])
    result = propose(spec, batch, sampled=0)
    assert not result.any()
    assert spec.calls == [] and spec.subset_calls == []
    assert spec.last_draft_skipped_rows == 2
    assert spec.lookup_extended.tolist() == [0, 0, 1, 1]
    lookup.assert_not_called()


@pytest.mark.parametrize(
    "change",
    ["switch_off", "not_q_only", "no_pool", "decode_only", "dummy_run"],
)
def test_row_marking_keeps_the_original_proposal_otherwise(make_speculator, change):
    spec, batch, _, lookup = make_speculator(
        limits=(128, 128, 128, 128), indices=(0, 1), q_only_draft=True
    )
    _mark_rows(
        spec, batch, computed=[400, 64], scheduled=[1, 64], prefill_len=[100, 400]
    )
    kwargs = {}
    if change == "switch_off":
        spec.draft_row_skip = False
    elif change == "not_q_only":
        spec.q_only_draft = False
    elif change == "no_pool":
        spec.row_idx_mapping_pool = None
    elif change == "decode_only":
        batch.has_prefill = False
    else:
        kwargs["dummy_run"] = True
    propose(spec, batch, **kwargs)
    assert spec.row_mappings == [None] and spec.subset_calls == []
    assert spec.last_draft_skipped_rows == (0 if change == "decode_only" else None)
    if change != "dummy_run":
        assert lookup.call_args.args[2] is not None
        assert lookup.call_args.args[2].tolist() == [0, 1]


def test_row_mapping_is_cleared_when_the_proposal_raises(make_speculator):
    spec, batch, _, _ = make_speculator(
        limits=(128, 1, 128, 1), indices=(0, 1), q_only_draft=True
    )
    _mark_rows(spec, batch)
    spec.propose_error = RuntimeError("boom")
    parent = type(spec).__mro__[1]

    def failing(self, *args, **kwargs):
        raise self.propose_error

    original = parent.propose
    parent.propose = failing
    try:
        with pytest.raises(RuntimeError, match="boom"):
            propose(spec, batch)
    finally:
        parent.propose = original
    assert spec.q_only_row_idx_mapping is None


def test_row_pool_depth_covers_post_copy_event_async_steps_and_gates_support(
    make_speculator,
):
    spec_async, *_ = make_speculator(q_only_draft=True, max_concurrent_batches=2)
    assert spec_async.row_idx_mapping_pool is not None
    assert spec_async.row_idx_mapping_pool.max_concurrency == 3

    spec_sync, *_ = make_speculator(q_only_draft=True, max_concurrent_batches=1)
    assert spec_sync.row_idx_mapping_pool is not None
    assert spec_sync.row_idx_mapping_pool.max_concurrency == 2

    spec_not_q, *_ = make_speculator(q_only_draft=False)
    assert spec_not_q.row_idx_mapping_pool is None

    spec_watermarked, *_ = make_speculator(q_only_draft=True, watermarker=object())
    assert spec_watermarked.row_idx_mapping_pool is None


def test_worker_draft_row_skip_rpc_dev_mode_and_validation(monkeypatch):
    from vllm import envs
    from vllm.v1.worker.gpu_worker import Worker

    worker = object.__new__(Worker)
    spec = SimpleNamespace(
        draft_row_skip=False,
        row_idx_mapping_pool=object(),
        q_only_draft=True,
    )
    worker.model_runner = SimpleNamespace(speculator=spec)

    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", False)
    with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
        worker.get_draft_row_skip()
    with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
        worker.set_draft_row_skip(True)

    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", True)
    assert worker.get_draft_row_skip() == {
        "enabled": False,
        "supported": True,
        "applies_from_recorder_step": None,
    }
    with pytest.raises(ValueError, match="bool"):
        worker.set_draft_row_skip(1)  # type: ignore[arg-type]
    assert worker.set_draft_row_skip(True)["enabled"] is True
    assert spec.draft_row_skip is True

    spec.row_idx_mapping_pool = None
    assert worker.get_draft_row_skip()["supported"] is False
