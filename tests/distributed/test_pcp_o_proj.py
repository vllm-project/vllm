# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import LlamaConfig

from vllm.config import ModelConfig, ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    get_pcp_group,
    get_tp_group,
    get_world_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.pcp_o_proj import PCPOProj
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.utils.network_utils import get_file_store_init_method

pytestmark = pytest.mark.distributed(num_gpus=4)
_HIDDEN, _FEATURES = 512, 2048


@pytest.fixture
def model_config_path(tmp_path):
    LlamaConfig(
        hidden_size=_HIDDEN,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=8,
        vocab_size=64,
        architectures=["LlamaForCausalLM"],
    ).save_pretrained(tmp_path)
    return str(tmp_path)


def _worker(rank, rendezvous, model_path, fp8_loader_only):
    torch.accelerator.set_device_index(rank)
    torch.set_default_dtype(torch.bfloat16)
    device = torch.device("cuda", rank)
    config = VllmConfig(
        model_config=ModelConfig(
            model=model_path, dtype="bfloat16", skip_tokenizer_init=True
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2, prefill_context_parallel_size=2
        ),
    )
    with set_current_vllm_config(config):
        try:
            init_distributed_environment(
                world_size=4,
                rank=rank,
                local_rank=rank,
                distributed_init_method=rendezvous,
                timeout=timedelta(seconds=180),
            )
            initialize_model_parallel(
                tensor_model_parallel_size=2,
                prefill_context_model_parallel_size=2,
            )
            tp, pcp = get_tp_group(), get_pcp_group()
            assert pcp.ranks == [tp.rank_in_group, tp.rank_in_group + 2]
            quant = Fp8Config(weight_block_size=[128, 128]) if fp8_loader_only else None
            with torch.device(device):
                candidate = PCPOProj(
                    _FEATURES, _HIDDEN, quant_config=quant, prefix="o_proj"
                )
                reference = RowParallelLinear(
                    _FEATURES,
                    _HIDDEN,
                    bias=False,
                    reduce_results=False,
                    quant_config=quant,
                    prefix="o_proj",
                )
            if fp8_loader_only:
                weight = (
                    torch.arange(_HIDDEN * _FEATURES)
                    .reshape(_HIDDEN, _FEATURES)
                    .remainder(17)
                    .sub(8)
                    .to(torch.float8_e4m3fn)
                )
                scales = (
                    torch.arange(_HIDDEN // 128 * (_FEATURES // 128))
                    .reshape(_HIDDEN // 128, _FEATURES // 128)
                    .float()
                    .add(1)
                    .mul(0.125)
                )
                checkpoint = {"weight": weight, "weight_scale_inv": scales}
            else:
                # Four integer contributions per row stay exactly representable.
                weight = torch.zeros(_HIDDEN, _FEATURES, dtype=torch.bfloat16)
                for shard in range(4):
                    weight[torch.arange(_HIDDEN), shard * 512 + torch.arange(512)] = (
                        shard + 1
                    )
                checkpoint = {"weight": weight}
            for layer in (reference, candidate):
                for name, full_weight in checkpoint.items():
                    parameter = getattr(layer, name)
                    parameter.weight_loader(parameter, full_weight)
                    width = parameter.shape[1]
                    expected = full_weight[:, layer.tp_rank * width :][:, :width]
                    torch.testing.assert_close(
                        parameter.cpu().view(torch.uint8),
                        expected.contiguous().view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )
                    assert (parameter.tp_rank, parameter.tp_size) == (
                        layer.tp_rank,
                        layer.tp_size,
                    )
            assert candidate.tp_rank == tp.rank_in_group * 2 + pcp.rank_in_group
            assert candidate.weight.shape == (_HIDDEN, _FEATURES // 4)
            if fp8_loader_only:
                assert candidate.weight_scale_inv.shape == (_HIDDEN // 128, 4)
                return

            for layer in (reference, candidate):
                layer.quant_method.process_weights_after_loading(layer)
            for rows in (1, 17):
                for ownership in ("distinct", "replicated", "padding"):
                    owner = 0 if ownership == "replicated" else pcp.rank_in_group
                    full_input = (
                        (torch.arange(rows * _FEATURES) + owner * 7)
                        .reshape(rows, _FEATURES)
                        .remainder(13)
                        .sub(6)
                        .to(torch.bfloat16)
                    )
                    if ownership == "padding" and pcp.rank_in_group == 1:
                        full_input[rows // 2 :] = 0
                    x = (
                        full_input.chunk(2, dim=1)[tp.rank_in_group]
                        .contiguous()
                        .to(device)
                    )
                    with set_forward_context(None, config, num_tokens=rows):
                        expected = tp.all_reduce(reference(x)[0])
                        actual = tp.all_reduce(candidate(x)[0])
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        dist.barrier(group=get_world_group().cpu_group)
                        with graph_capture(device) as context:
                            for _ in range(3):
                                tp.all_reduce(candidate(x)[0])
                            context.stream.synchronize()
                            dist.barrier(group=get_world_group().cpu_group)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, stream=context.stream):
                                output = tp.all_reduce(candidate(x)[0])
                        x.neg_()
                        graph.replay()
                        torch.accelerator.synchronize()
                        torch.testing.assert_close(output, -expected, rtol=0, atol=0)
        finally:
            cleanup_dist_env_and_memory()


def test_pcp_o_proj_bf16_preserves_token_ownership(model_config_path):
    """Noncontiguous PCP groups preserve owner rows before and during graph replay."""
    mp.spawn(
        _worker,
        args=(get_file_store_init_method(), model_config_path, False),
        nprocs=4,
    )


def test_pcp_o_proj_fp8_loads_weight_and_scale_partitions(model_config_path):
    """The combined TP/PCP rank shards both real FP8 parameter types identically."""
    mp.spawn(
        _worker,
        args=(get_file_store_init_method(), model_config_path, True),
        nprocs=4,
    )
