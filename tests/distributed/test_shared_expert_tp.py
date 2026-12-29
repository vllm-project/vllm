# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared expert weight shards must return results to the original token owners."""

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from transformers import DeepseekV2Config

from tests.config_utils import create_test_vllm_config
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    ParallelConfig,
    SchedulerConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    amax_for_tp_weight_quant,
)
from vllm.model_executor.model_loader import ShardedStateLoader
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from vllm.model_executor.models.glm4_moe import Glm4MoeMLP
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port


def _check_expert(config, rank, shards):
    pc = config.parallel_config
    sp = pc.use_sequence_parallel_moe
    block = DeepseekV2MoE(
        config.model_config.hf_config, pc, prefix="model.layers.0.mlp"
    )
    runner = block.experts
    _compare_to_dense(config, runner, block.shared_experts, rank, shards)
    if shards is not None:
        common = dict(reduce_results=False, is_shared_expert=True)
        if shards > pc.tensor_parallel_size:
            with pytest.raises(ValueError, match="across PCP or DP"):
                ShardedStateLoader._render_default_pattern(part=0)
        with pytest.raises(ValueError, match="must divide"):
            DeepseekV2MLP(32, 31, "silu", **common)
        if not sp:
            glm = Glm4MoeMLP(32, 32, "silu", **common)
            _compare_to_dense(config, runner, glm, rank, shards)
        gate = ReplicatedLinear(32, 1, bias=False)
        weight = torch.arange(32).reshape(1, 32).float() / 64
        gate.weight.weight_loader(gate.weight, weight)
        gate.quant_method.process_weights_after_loading(gate)
        qwen = Qwen3MoeMLP(
            32, 32, "silu", expert_gate=gate, is_sequence_parallel=sp, **common
        )
        _compare_to_dense(config, runner, qwen, rank, shards, weight)


def _compare_to_dense(config, runner, layer, rank, shards, gate_weight=None):
    pc = config.parallel_config
    sp = pc.use_sequence_parallel_moe
    if shards and isinstance(layer, DeepseekV2MLP):
        shared = runner.shared_experts
    else:
        shared = SharedExperts(
            layer,
            runner.moe_config,
            enable_dbo=False,
            mk_can_overlap_shared_experts=lambda: True,
        )
    gate_up, down = layer.gate_up_proj.weight, layer.down_proj.weight
    torch.manual_seed(42 + (rank // shards if shards else 0))
    w1, w3 = torch.randn(2, 32, 32) / 8
    w2 = torch.randn(32, 32) / 8
    gate_up.weight_loader(gate_up, w1, 0)
    gate_up.weight_loader(gate_up, w3, 1)
    down.weight_loader(down, w2)
    partitions = shards or (1 if sp else pc.tensor_parallel_size)
    shard = rank % partitions
    torch.testing.assert_close(
        gate_up, torch.cat([w1.chunk(partitions)[shard], w3.chunk(partitions)[shard]])
    )
    torch.testing.assert_close(down, w2.chunk(partitions, dim=1)[shard])
    # Online quantization needs the maximum across exactly these shards.
    if partitions > 1:
        amax = amax_for_tp_weight_quant(
            down.abs().amax(dim=1), True, layer=layer.down_proj
        )
        torch.testing.assert_close(amax, w2.abs().amax(dim=1))
    for proj in (layer.gate_up_proj, layer.down_proj):
        proj.quant_method.process_weights_after_loading(proj)

    for reduced, sizes in (
        (False, [3, 5, 2, 1]),
        (True, [0, 3, 4, 0]),
        (True, [0, 0, 4, 3]),
    ):
        counts = torch.tensor(sizes[: pc.data_parallel_size], device="cpu")
        rows = sizes[pc.data_parallel_rank]
        owner = rank if sp else rank // pc.tensor_parallel_size
        local_rows = (rows + runner.moe_config.sp_size - 1) // runner.moe_config.sp_size
        # Keep the scale fixed across owners and TP replicas identical.
        torch.manual_seed(100 + owner)
        x = torch.randn(local_rows, 32)
        with set_forward_context(
            None, config, num_tokens=rows, num_tokens_across_dp=counts
        ):
            order = (
                SharedExpertsOrder.NO_OVERLAP
                if shards
                else SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
            )
            shared(x, order)
            # Exercise the runner's early and late TP reductions. SP skips both.
            output = runner._maybe_reduce_shared_expert_output(shared.output, reduced)
            routed = x if reduced or sp else x / pc.tensor_parallel_size
            result = runner._maybe_reduce_final_output(output + routed, None, reduced)
        expected = F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w3), w2)
        if gate_weight is not None:
            expected *= torch.sigmoid(F.linear(x, gate_weight))
        torch.testing.assert_close(result, expected + x)


def _worker(rank, port, tp, pcp, dp, ep, shards):
    device = current_platform.device_type or "cpu"
    backend = current_platform.dist_backend or "gloo"
    if device != "cpu":
        torch.accelerator.set_device_index(rank)
    config = create_test_vllm_config(
        DeepseekV2Config(
            architectures=["DeepseekV2ForCausalLM"],
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=4,
            moe_intermediate_size=32,
            n_group=1,
            topk_group=1,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
        ),
        model_config_kwargs={"max_model_len": 64, "enforce_eager": True},
        device_config=DeviceConfig(device=device),
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            data_parallel_size=dp,
            data_parallel_rank=rank // (tp * pcp),
            distributed_executor_backend="mp",
            enable_expert_parallel=ep,
            all2all_backend="allgather_reducescatter",
            tensor_parallel_group_sizes={"shared_expert": shards} if shards else {},
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_batched_tokens=64,
            max_num_seqs=8,
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, custom_ops=["none"]
        ),
    )
    init_distributed_environment(
        world_size=tp * pcp * dp,
        rank=rank,
        local_rank=rank,
        backend=backend,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
    )
    try:
        with (
            set_current_vllm_config(config),
            torch.device(device),
            torch.inference_mode(),
        ):
            initialize_model_parallel(
                tp, prefill_context_model_parallel_size=pcp, backend=backend
            )
            _check_expert(config, rank, shards)
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.parametrize(
    "tp,pcp,dp,ep,shards",
    [
        (2, 1, 2, False, 4),
        (2, 1, 2, True, 4),
        (2, 1, 2, True, 2),
        (2, 1, 2, True, None),
        (2, 2, 2, False, 8),
        (2, 2, 2, True, 8),
        (1, 1, 4, False, 2),
        (2, 1, 4, False, 4),
        (2, 2, 1, False, 4),
    ],
)
def test_shared_expert_tp(tp, pcp, dp, ep, shards):
    world = tp * pcp * dp
    if current_platform.device_type not in ("cpu", "") and (
        torch.accelerator.device_count() < world
    ):
        pytest.skip(f"Requires {world} accelerator devices")
    mp.spawn(_worker, args=(get_open_port(), tp, pcp, dp, ep, shards), nprocs=world)
