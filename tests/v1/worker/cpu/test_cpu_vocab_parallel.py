# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config import ParallelConfig
from vllm.model_executor.layers.logits_processor import get_lmhead_step_capacity
from vllm.model_executor.layers.vocab_parallel_embedding import _step_embedding_capacity
from vllm.v1.worker import dp_utils
from vllm.v1.worker.cpu import standalone_model_runner as cpu


@pytest.mark.parametrize(
    "head,embed,host", [(1, 1, False), (2, 2, True), (2, 4, False)]
)
def test_idle_cpu_vocab_sync(monkeypatch, head, embed, host):
    """The idle worker runs one dummy token and scores zero requests."""
    runner = object.__new__(cpu.StandaloneCPUModelRunner)
    runner.parallel_config = ParallelConfig(
        distributed_executor_backend="mp",
        data_parallel_size=4,
        data_parallel_rank=2,
        tensor_parallel_group_sizes={"embed_tokens": embed, "lm_head": head},
        disable_nccl_for_dp_synchronization=host,
    )
    dp = SimpleNamespace(
        device=torch.device("cpu"), cpu_group=object(), device_group=object()
    )
    monkeypatch.setattr(dp_utils, "get_dp_group", lambda: dp)

    def reduce(counts, group):
        assert group is (dp.cpu_group if host else dp.device_group)
        assert counts.device.type == "cpu" and counts.dtype == torch.int32
        if head > 1:
            assert counts[:, 2].tolist() == [1, 0]
            counts.copy_(torch.tensor([[15, 8, 1, 7], [9, 4, 0, 3]]))
        else:
            assert counts[:, 2].tolist() == [1, 1, 0, 0]

    collective = Mock(side_effect=reduce)
    monkeypatch.setattr(torch.distributed, "all_reduce", collective)
    monkeypatch.setattr(cpu, "set_forward_context", lambda *a, **kw: nullcontext())
    runner.max_num_tokens = runner.max_num_reqs = runner.decode_query_len = 1
    runner.is_first_pp_rank = runner.is_last_pp_rank = runner.uses_inputs_embeds = True
    runner.is_encoder_decoder = False
    runner.pooling_runner = runner.lora_config = None
    runner.input_buffers = cpu.InputBuffers(1, 1, dp.device)
    runner.maybe_dummy_run_with_lora = Mock(return_value=nullcontext())
    runner.prepare_dummy_attn = Mock(return_value=((), ()))
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.kv_connector = cpu.NO_OP_KV_CONNECTOR
    runner.req_states = runner.vllm_config = Mock()
    runner.attn_groups = []
    runner.model_state = Mock()
    runner.model_state.prepare_inputs.return_value = {}
    runner.model = Mock(return_value=torch.ones(1, 4))
    calls = []
    runner.model.embed_input_ids.side_effect = lambda ids: calls.append(
        ("embedding", len(ids), _step_embedding_capacity.get())
    )
    runner.model.compute_logits.side_effect = lambda x: calls.append(
        ("head", len(x), get_lmhead_step_capacity())
    )

    runner._dummy_run(
        1, uniform_decode=True, allow_skip_drafts=True, join_dp_sampling=True
    )
    collective.assert_called_once()
    expected = [("embedding", 1, 7 if embed == 2 else 15), ("head", 0, 3)]
    assert calls == (expected if head > 1 else [])
    assert get_lmhead_step_capacity() is None and _step_embedding_capacity.get() is None
