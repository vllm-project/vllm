# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for row counts and collective order outside forward()."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm.v1.worker.gpu.model_runner as runner_module
from vllm.config import ParallelConfig
from vllm.model_executor.layers.logits_processor import get_lmhead_step_capacity
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.xpress.config import XPressSpeculatorConfig
from vllm.v1.worker.gpu.vocab_parallel import (
    draft_vocab_context,
    embedding_capacity,
    needs_extra_dp_counts,
    vocab_capacity_context,
)


def _parallel_config():
    return ParallelConfig(
        distributed_executor_backend="mp",
        prefill_context_parallel_size=2,
        tensor_parallel_size=2,
        data_parallel_size=2,
        tensor_parallel_group_sizes={"embed_tokens": 8, "lm_head": 8},
    )


def _sync():
    return DPSyncState(
        num_tokens_across_dp=torch.tensor([1, 9], dtype=torch.int32),
        uniform_token_count=None,
        max_query_len=None,
        eager=True,
        num_reqs=2,
        vocab_num_reqs=3,
        vocab_logits_across_dp=torch.tensor([0, 5], dtype=torch.int32),
    )


def test_vocab_capacity_reuses_existing_dp_agreement():
    pc = ParallelConfig(
        distributed_executor_backend="mp",
        data_parallel_size=4,
        tensor_parallel_group_sizes={"lm_head": 4, "embed_tokens": 2},
    )
    assert not needs_extra_dp_counts(pc, draft_steps=0)
    assert needs_extra_dp_counts(pc, draft_steps=2)
    assert needs_extra_dp_counts(_parallel_config(), draft_steps=0)
    sync = DPSyncState(
        num_tokens_across_dp=torch.tensor([1, 1, 11, 7], dtype=torch.int32),
        uniform_token_count=None,
        max_query_len=None,
        eager=True,
        num_reqs=3,
    )
    runner = SimpleNamespace(parallel_config=pc, decode_query_len=1)
    assert GPUModelRunner._get_lmhead_dp_step_capacity(runner, sync) == 3
    assert embedding_capacity(pc, sync, 1) == 1


@pytest.mark.parametrize("dummy", [False, True])
def test_vocab_capacity_counts_each_scheduled_draft_once(monkeypatch, dummy):
    runner = Mock(
        _sync_vocab_counts=True,
        lora_config=None,
        aux_output_connector=None,
        encoder_cache=None,
        pcp_manager=None,
        is_encoder_decoder=False,
        model_state=SimpleNamespace(num_new_sampled_tokens_per_step=1),
    )
    runner.gather_batch_req_state.return_value = (
        SimpleNamespace(
            num_tokens=9,
            decode_graph_eligible=False,
            num_draft_tokens_np=None if dummy else np.array([0, 2, 0], dtype=np.int32),
        ),
        None,
    )
    scheduler = SchedulerOutput.make_empty()
    scheduler.num_scheduled_tokens = {"a": 5, "b": 3, "c": 1}
    scheduler.total_num_scheduled_tokens = 9
    scheduler.num_spec_tokens_to_schedule = 4
    dispatch = Mock(side_effect=RuntimeError("stop before forward"))
    monkeypatch.setattr(runner_module, "dispatch_cg_and_sync_dp", dispatch)
    with pytest.raises(RuntimeError, match="stop before forward"):
        GPUModelRunner.execute_model(runner, scheduler, dummy_run=dummy)
    votes = dispatch.call_args.kwargs
    assert votes["vocab_num_reqs"] == 3
    assert votes["vocab_num_logits"] == (0 if dummy else 5)


@pytest.mark.parametrize(
    ("cls", "rows"),
    [(SpeculatorConfig, 3), (DFlashSpeculatorConfig, 12), (XPressSpeculatorConfig, 15)],
)
def test_vocab_capacity_eager_and_graph(cls, rows):
    parallel = _parallel_config()
    sync = _sync()
    spec = cls(SimpleNamespace(num_speculative_tokens=4))
    assert embedding_capacity(parallel, sync, 1) == 9
    draft, tokens = DraftModelSpeculator._build_uniform_batch_dp_sync(
        None, sync, num_reqs=3, num_query_per_req=5
    )
    assert tokens == 15
    assert draft.num_reqs == 3
    assert draft.num_tokens_across_dp.tolist() == [15, 15]
    with draft_vocab_context(parallel, sync, spec.logits_per_request, 5):
        assert get_lmhead_step_capacity() == rows
        with vocab_capacity_context(40, 8 * spec.logits_per_request, graph=True):
            assert get_lmhead_step_capacity() == 8 * spec.logits_per_request
        assert get_lmhead_step_capacity() == rows
    assert get_lmhead_step_capacity() is None


def test_vocab_capacity_empty_pcp_lookup():
    model = Mock()
    model.embed_input_ids.return_value = torch.empty(0, 8)
    state = DefaultModelState.__new__(DefaultModelState)
    state.model = model
    state.vllm_config = SimpleNamespace(parallel_config=_parallel_config())
    state.supports_mm_inputs = False
    state.inputs_embeds = torch.ones(3, 8)
    batch = SimpleNamespace(
        num_tokens=0, num_tokens_after_padding=3, input_ids=torch.zeros(3)
    )
    result = state.prepare_inputs_embeds({}, batch, None)
    model.embed_input_ids.assert_called_once()
    assert model.embed_input_ids.call_args.args[0].numel() == 0
    torch.testing.assert_close(result, torch.zeros(3, 8))


def test_vocab_capacity_idle_rank_scores_target_before_draft():
    order = []

    def score(hidden):
        order.append(("target", hidden.shape[0], get_lmhead_step_capacity()))

    def propose(**kwargs):
        order.append(
            ("draft", kwargs["num_speculative_tokens"], get_lmhead_step_capacity())
        )

    batch = SimpleNamespace(
        num_reqs=1, num_tokens=1, logits_indices=torch.tensor([0]), pcp=None
    )
    state = ExecuteModelState(
        input_batch=batch,
        attn_metadata=None,
        slot_mappings_by_layer={},
        hidden_states=torch.ones(1, 8),
        aux_hidden_states=None,
        dp_sync_state=_sync(),
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=4,
    )
    runner = Mock(
        parallel_config=_parallel_config(),
        max_num_reqs=16,
        max_num_tokens=64,
        max_model_len=64,
        num_speculative_steps=4,
        _draft_logits_per_request=4,
        speculator=SimpleNamespace(
            num_query_per_req=5, supports_mm_inputs=False, propose=propose
        ),
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=0),
        model_state=SimpleNamespace(compute_sample_logits=score),
        model=torch.nn.Identity(),
        device=torch.device("cpu"),
        is_first_pp_rank=True,
        is_last_pp_rank=True,
        execute_model_state=state,
        lora_config=None,
        pcp_manager=None,
        pooling_runner=None,
        draft_context=nullcontext,
        maybe_dummy_run_with_lora=lambda *args, **kwargs: nullcontext(),
    )
    runner._get_lmhead_dp_step_capacity = (
        GPUModelRunner._get_lmhead_dp_step_capacity.__get__(runner)
    )
    runner._draft_vocab_context = GPUModelRunner._draft_vocab_context.__get__(runner)
    GPUModelRunner._dummy_run(
        runner, num_tokens=1, allow_skip_drafts=True, join_dp_sampling=True
    )
    assert order == [("target", 0, 5), ("draft", 4, 12)]
    assert get_lmhead_step_capacity() is None
