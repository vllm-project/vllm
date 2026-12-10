# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import Mock

import pytest
import torch

from tests.v1.worker.test_gpu_warmup_blocks import _attention_group, _make_runner
from vllm.v1.worker.gpu import warmup
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.tree import parse_tree_spec


@pytest.mark.parametrize(
    "width", [None, 8, 16, 32, 64], ids=["linear", "V8", "V16", "V32", "V64"]
)
def test_scheduler_realistic_tree_warmup(monkeypatch, width):
    """Both MRV2 warmup paths may schedule full trees or ordinary decoding."""
    n = width - 1 if width is not None else 7
    runner = _make_runner([_attention_group()], n, num_spec_steps=n)
    runner.spec_tree = parse_tree_spec(f"dynamic:{n}:7:2") if width else None
    runner.speculator = Mock()
    runner.pooling_runner = None
    active = set()
    runner._remove_request = active.remove
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    batches = []
    cleanups = []

    def execute(step):
        for req in step.scheduled_new_reqs:
            assert req.req_id not in active
            active.add(req.req_id)
        if step.finished_req_ids:
            assert step.finished_req_ids == active
            cleanups.append(set(active))
        GPUModelRunner.finish_requests(runner, step)
        counts = tuple(
            len(step.scheduled_spec_decode_tokens.get(req, []))
            for req in step.num_scheduled_tokens
        )
        if counts:
            if width is not None:
                assert set(counts) in ({0}, {n})
            batches.append(counts)

    warmup.warmup_kernels(runner, execute, lambda grammar: None)
    assert not active
    assert len(cleanups) == runner.speculator.reset_state.call_count == 2
    assert (n,) in batches and (0,) in batches and (0, 0) in batches
    assert ((n, n) if width else (n, 0)) in batches

    batches.clear()
    assert warmup.run_mixed_prefill_decode_warmup(
        runner, execute, lambda grammar: None, num_tokens=128
    )
    assert batches == [(0,), (0, 0) if width else (n, 0)]
    assert not active and len(cleanups) == 3
    assert runner.speculator.on_requests_finished.call_count == 3


@pytest.mark.parametrize(
    "drafts,width,dp_size,expected_width,eager,ubatching",
    [
        ([1] * 7, 8, 1, 8, False, False),
        ([1] * 7, 8, 2, 8, True, False),
        ([1] * 7, None, 1, None, True, False),
        ([], 8, 1, None, False, True),
        ([], 1, 2, 1, False, True),
    ],
)
def test_tree_forward_dispatch(
    monkeypatch, drafts, width, dp_size, expected_width, eager, ubatching
):
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu import model_runner

    runner = Mock(
        spec_tree=parse_tree_spec("dynamic:7:7:2"),
        lora_config=None,
        pcp_manager=None,
        encoder_cache=None,
        aux_output_connector=None,
        is_encoder_decoder=False,
        dp_rank=0,
        dp_size=dp_size,
        decode_query_len=8,
    )
    step = SchedulerOutput.make_empty()
    step.num_scheduled_tokens = {"req": 8}
    step.total_num_scheduled_tokens = 8
    step.scheduled_spec_decode_tokens = {"req": drafts}
    runner.gather_batch_req_state.return_value = (
        Mock(num_tokens=8, decode_graph_eligible=True),
        width,
    )

    class ReachedDispatch(Exception):
        pass

    dispatch = Mock(side_effect=ReachedDispatch)
    monkeypatch.setattr(model_runner, "dispatch_cg_and_sync_dp", dispatch)
    with pytest.raises(ReachedDispatch):
        GPUModelRunner.execute_model(runner, step)
    assert dispatch.call_args.args[3] == expected_width
    assert dispatch.call_args.kwargs["need_eager"] is eager
    assert dispatch.call_args.kwargs["allow_ubatching"] is ubatching
