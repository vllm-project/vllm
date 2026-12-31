# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor-parallel validation for Molmo3PoolingAttention (CPU, gloo).

`MergedColumnParallelLinear` shards the merged KV output width by TP; it does
not replicate KV heads. A configuration with fewer KV heads than TP ranks
must be rejected at construction instead of crashing on the first forward.
"""

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.utils import ensure_current_vllm_config
from vllm.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models.molmo3 import Molmo3PoolingAttention
from vllm.transformers_utils.configs.molmo3 import Molmo3AdapterConfig
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.cpu_test

INPUT_DIM = 16
NUM_Q_HEADS = 16
HEAD_DIM = 72
HIDDEN_SIZE = NUM_Q_HEADS * HEAD_DIM


def _init_tp(rank: int, world_size: int, port: int) -> None:
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="gloo",
    )
    with ensure_current_vllm_config():
        initialize_model_parallel(tensor_model_parallel_size=world_size, backend="gloo")


def _adapter_config(num_key_value_heads: int) -> Molmo3AdapterConfig:
    return Molmo3AdapterConfig(
        num_attention_heads=NUM_Q_HEADS,
        num_key_value_heads=num_key_value_heads,
        head_dim=HEAD_DIM,
        attention_bias=False,
    )


def _reject_worker(rank: int, world_size: int, port: int) -> None:
    _init_tp(rank, world_size, port)
    try:
        with ensure_current_vllm_config():
            with pytest.raises(ValueError, match="num_key_value_heads"):
                Molmo3PoolingAttention(
                    INPUT_DIM, _adapter_config(num_key_value_heads=1), prefix="pooling"
                )
    finally:
        cleanup_dist_env_and_memory()


def test_kv_heads_fewer_than_tp_rejected():
    """TP=2 with one KV head is unsupported and must fail at construction."""
    mp.spawn(_reject_worker, args=(2, get_open_port()), nprocs=2, join=True)


def _forward_worker(rank: int, world_size: int, port: int) -> None:
    _init_tp(rank, world_size, port)
    try:
        n_kv = 2
        with ensure_current_vllm_config():
            layer = Molmo3PoolingAttention(
                INPUT_DIM, _adapter_config(num_key_value_heads=n_kv), prefix="pooling"
            )
            generator = torch.Generator().manual_seed(0)
            wq = torch.randn(HIDDEN_SIZE, INPUT_DIM, generator=generator)
            wkv = torch.randn(2 * n_kv * HEAD_DIM, INPUT_DIM, generator=generator)
            layer.q_proj.weight_loader(layer.q_proj.weight, wq)
            layer.merged_kv.weight_loader(layer.merged_kv.weight, wkv)
            layer.q_proj.quant_method.process_weights_after_loading(layer.q_proj)
            layer.merged_kv.quant_method.process_weights_after_loading(layer.merged_kv)
            inputs_q = torch.randn(1, 1, INPUT_DIM, generator=generator)
            inputs_kv = torch.randn(1, 4, INPUT_DIM, generator=generator)

            out = layer(inputs_q, inputs_kv)

            xq = inputs_q @ wq.T
            xk, xv = (inputs_kv @ wkv.T).split(n_kv * HEAD_DIM, dim=-1)
            q = xq.view(1, 1, NUM_Q_HEADS, HEAD_DIM).transpose(1, 2)
            k = xk.view(1, 4, n_kv, HEAD_DIM).transpose(1, 2)
            v = xv.view(1, 4, n_kv, HEAD_DIM).transpose(1, 2)
            ref = F.scaled_dot_product_attention(
                q, k, v, scale=HEAD_DIM**-0.5, enable_gqa=True
            )
            ref = ref.transpose(1, 2).reshape(1, 1, HIDDEN_SIZE)
            assert out.shape == (1, 1, HIDDEN_SIZE)
            torch.testing.assert_close(out, ref)
    finally:
        cleanup_dist_env_and_memory()


def test_kv_heads_divisible_by_tp_forward():
    """A supported GQA config still constructs and matches full-weight math."""
    mp.spawn(_forward_worker, args=(2, get_open_port()), nprocs=2, join=True)
