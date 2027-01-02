# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate MegaMoE layouts on CPU and CUDA graph replay on a shared IMEX fabric."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.device_communicators.checkpoint_buffer import CheckpointBuffer
from vllm.distributed.parallel_state import (
    checkpoint_prepare_distributed_state,
    checkpoint_restore_distributed_state,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_ep_group,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_NVFP4,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
)
from vllm.utils.extensible_tensor import uint8_tensor_from_ptr

from .eplb_utils import distributed_run, set_env_vars_and_device


def _check_peer_graph(env, world_size):
    env["VLLM_MEGAMOE_CHECKPOINT"] = "1"
    set_env_vars_and_device(env, timeout=timedelta(seconds=90))
    config = VllmConfig()
    config.parallel_config.data_parallel_size = world_size
    config.parallel_config.enable_expert_parallel = True
    with set_current_vllm_config(config):
        ensure_model_parallel_initialized(1, 1)
        ep = get_ep_group()
        rank = ep.rank_in_group
        peer = 1 - rank
        for i, fmt in enumerate((MEGA_MOE_NVFP4, MEGA_MOE_BF16)):
            # The worker builds the buffer under inference mode. Checkpoint
            # RPCs run outside inference mode.
            with torch.inference_mode(), torch.device("cuda"):
                layer = DeepGemmMegaMoEExperts(
                    config,
                    num_experts=world_size * 8,
                    num_local_experts=8,
                    experts_start_idx=rank * 8,
                    top_k=2,
                    hidden_size=512,
                    intermediate_size=256,
                    max_num_tokens=48,
                    activation=MegaMoEActivation(),
                    weight_format=fmt,
                    prefix=f"model.layers.{i}.mlp",
                )
                buf = layer.get_symm_buffer()
            addresses = list(buf.handle.buffer_ptrs)
            assert addresses[rank] == buf.buffer.data_ptr()
            remote = uint8_tensor_from_ptr(
                addresses[peer], 64, torch.accelerator.current_device_index()
            )
            out = torch.empty_like(remote)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out.copy_(remote)

            for phase in range(3):
                if phase:
                    checkpoint_prepare_distributed_state()
                    checkpoint_restore_distributed_state()
                    assert list(layer.get_symm_buffer().handle.buffer_ptrs) == addresses
                    assert torch.count_nonzero(buf.buffer).item() == 0
                with torch.inference_mode():
                    buf.buffer[:64].fill_(10 * phase + rank + 1)
                torch.accelerator.synchronize()
                dist.barrier(group=ep.cpu_group)
                graph.replay()
                assert out.eq(10 * phase + peer + 1).all().item()
                dist.barrier(group=ep.cpu_group)
        destroy_model_parallel()


def test_megamoe_checkpoint_peer_graph():
    """A pre-checkpoint graph must see fresh peer bytes after every remap."""
    distributed_run(_check_peer_graph, 2)


def _check_layout_mismatch(env, world_size):
    rank = int(env["RANK"])
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{env['MASTER_PORT']}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    group = dist.group.WORLD
    cpu = dist.new_group(backend="gloo")
    subset = dist.new_group([0], backend="gloo")
    try:
        with pytest.raises(ValueError, match="checkpoint setting"):
            DeepGemmMegaMoEExperts._check_buffer_layout(cpu, (8, "nvfp4"), bool(rank))
        # A local rejection must reach both ranks before any CUDA allocation.
        with pytest.raises(RuntimeError, match="describe failed on rank 0"):
            CheckpointBuffer(group if rank else subset, cpu, (), lambda: 1024)
        with pytest.raises(ValueError, match="allocation sizes"):
            CheckpointBuffer(group, cpu, (), lambda: 1024 + rank)
        # Equal byte lengths do not guarantee compatible scatter offsets.
        with torch.inference_mode(), pytest.raises(ValueError, match="layout"):
            CheckpointBuffer(group, cpu, (2 + rank, "nvfp4"), lambda: 1024)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_test
def test_megamoe_checkpoint_rejects_incompatible_layouts():
    distributed_run(_check_layout_mismatch, 2)
