# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm DeepSeek-V3.2 decoder leaves its MoE output to the TP all-reduce of
the next fused norm, so the outputs of the TP ranks must add up to the MoE output
exactly once, with and without sequence-parallel MoE. With sequence
parallelism each TP rank keeps only its own rows, with no all-gather, for any
token count. The aux hidden states for EAGLE3-style drafts hold that full state
on every TP rank."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from vllm.distributed import parallel_state
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.models import deepseek_v2
from vllm.model_executor.models.utils import sequence_parallel_chunk_impl
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.deepseek_v32.amd import model as amd_model
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.cpu_test

HIDDEN = 8
TP = 2


class _Attention(nn.Module):
    """Row-parallel output: the TP ranks' parts add up to `2 * hidden_states`."""

    def __init__(self, **kwargs) -> None:
        super().__init__()

    def forward(self, positions, hidden_states):
        return hidden_states * 2 / TP


class _Norm(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def forward(self, hidden_states, residual=None):
        if residual is None:
            return hidden_states
        return hidden_states + residual, hidden_states + residual


class _Experts(nn.Module):
    """Computes `3 * hidden_states` the way the all-gather/reduce-scatter path
    does: every rank of the MoE group adds its experts' share for all gathered
    rows, and with sequence parallelism the sum of its own rows comes back."""

    def __init__(self, moe_parallel_config: FusedMoEParallelConfig) -> None:
        super().__init__()
        self.moe_config = SimpleNamespace(
            moe_parallel_config=moe_parallel_config, skip_final_all_reduce=False
        )

    def forward(self, hidden_states, router_logits):
        world_size = dist.get_world_size()
        if not self.moe_config.moe_parallel_config.is_sequence_parallel:
            # TP-sharded experts: un-reduced, as the decoder asked for.
            assert self.moe_config.skip_final_all_reduce
            return hidden_states * 3 / world_size
        rows = [torch.empty_like(hidden_states) for _ in range(world_size)]
        dist.all_gather(rows, hidden_states)
        output = torch.cat(rows) * 3 / world_size
        dist.all_reduce(output)
        return output.chunk(world_size)[dist.get_rank()]


def _no_all_gather(*args, **kwargs):
    raise AssertionError("the decoder keeps its own rows without an all-gather")


def _run_decoder(rank: int, dp_size: int, num_tokens: int, port: int) -> None:
    world_size = TP * dp_size
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    tp_group = parallel_state._TP = parallel_state.GroupCoordinator(
        [list(range(i, i + TP)) for i in range(0, world_size, TP)],
        local_rank=rank,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        group_name="tp",
    )
    # Keep the group's collectives on gloo; the custom ops may be GPU-only.
    tp_group.device_communicator = DeviceCommunicatorBase(
        tp_group.cpu_group, torch.device("cpu"), tp_group.device_group
    )
    tp_group.use_custom_op_call = False

    sequence_parallel = dp_size > 1
    moe_parallel_config = FusedMoEParallelConfig(
        tp_size=1 if sequence_parallel else TP,
        tp_rank=0 if sequence_parallel else rank,
        pcp_size=1,
        pcp_rank=0,
        dp_size=dp_size,
        dp_rank=rank // TP,
        ep_size=world_size if sequence_parallel else 1,
        ep_rank=rank if sequence_parallel else 0,
        sp_size=TP if sequence_parallel else 1,
        use_ep=sequence_parallel,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )

    def make_moe(**kwargs) -> deepseek_v2.DeepseekV2MoE:
        moe = deepseek_v2.DeepseekV2MoE.__new__(deepseek_v2.DeepseekV2MoE)
        nn.Module.__init__(moe)
        moe.is_sequence_parallel = sequence_parallel
        moe.experts = _Experts(moe_parallel_config)
        return moe

    config = SimpleNamespace(
        hidden_size=HIDDEN,
        n_routed_experts=8,
        first_k_dense_replace=0,
        rms_norm_eps=1e-5,
    )
    with (
        patch.object(amd_model, "DeepseekV32MLAAttention", _Attention),
        patch.object(amd_model, "DeepseekV2MoE", make_moe),
        patch.object(amd_model, "RMSNorm", _Norm),
        patch.object(
            deepseek_v2, "sequence_parallel_chunk", sequence_parallel_chunk_impl
        ),
        patch.object(
            amd_model, "sequence_parallel_chunk", sequence_parallel_chunk_impl
        ),
        patch.object(deepseek_v2, "tensor_model_parallel_all_gather", _no_all_gather),
    ):
        layer = amd_model.DeepseekV32DecoderLayer(
            SimpleNamespace(quant_config=None, parallel_config=None),
            prefix="model.layers.0",
            config=config,
        )

        # Each DP rank runs its own batch; its TP ranks hold the same rows.
        torch.manual_seed(rank // TP)
        x = torch.randn(num_tokens, HIDDEN)
        hidden_states, residual = layer(torch.arange(num_tokens), x, None)

        model = amd_model.DeepseekV32Model.__new__(amd_model.DeepseekV32Model)
        nn.Module.__init__(model)
        model.start_layer, model.end_layer = 0, 2
        model.layers = nn.ModuleList([layer, layer])
        model.norm = _Norm()
        model.aux_hidden_state_layers = (1,)
        pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        with patch.object(amd_model, "get_pp_group", lambda: pp_group):
            _, (aux,) = model(None, torch.arange(num_tokens), inputs_embeds=x)
    _, residual = fused_allreduce_rms_norm(hidden_states, residual, _Norm())

    after_attention = x + 2 * x
    torch.testing.assert_close(residual, after_attention + 3 * after_attention)
    torch.testing.assert_close(aux, after_attention + 3 * after_attention)
    dist.destroy_process_group()


# 1 token: the last rank's rows are padding only; 5: not a multiple of TP.
@pytest.mark.parametrize("num_tokens", [1, 5, 6])
@pytest.mark.parametrize("dp_size", [1, 2], ids=["tp2", "tp2-dp2-ep4"])
def test_moe_output_is_counted_once(dp_size: int, num_tokens: int) -> None:
    mp.spawn(
        _run_decoder,
        args=(dp_size, num_tokens, get_open_port()),
        nprocs=TP * dp_size,
    )
