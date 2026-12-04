# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from datetime import timedelta

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.model_executor.determinism.four_leaf import (
    _matmul,
    _rank_fold,
    four_leaf_unsupported_reason,
)

_DTYPE = torch.bfloat16
_TP_SIZES = (1, 2, 4)


def _assert_bits(actual, expected):
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({}, None),
        ({"unquantized": False}, "unquantized"),
        ({"reduce_results": False}, "reduce_results"),
        ({"tp_size": 3}, "TP size"),
        ({"global_k": 0}, "global K"),
        ({"global_k": 128}, "global K"),
        ({"local_k": 512}, "dimensions"),
    ],
)
def test_admission(override, reason):
    with FakeTensorMode():
        x = torch.empty((2, 128), device="cuda", dtype=_DTYPE)
        weight = torch.empty((7, 128), device="cuda", dtype=_DTYPE)
    kwargs = dict(
        unquantized=True, reduce_results=True, tp_size=2, global_k=256, local_k=128
    )
    result = four_leaf_unsupported_reason(x, weight, **(kwargs | override))
    if reason is None:
        assert result is None
    else:
        assert result is not None and reason in result


@pytest.mark.parametrize(
    ("dtype", "reason"), [(torch.float32, "BF16"), (_DTYPE, "CUDA")]
)
def test_admission_cpu(dtype, reason):
    x = torch.empty((2, 256), dtype=dtype)
    weight = torch.empty((7, 256), dtype=_DTYPE)
    result = four_leaf_unsupported_reason(
        x,
        weight,
        unquantized=True,
        reduce_results=True,
        tp_size=1,
        global_k=256,
        local_k=256,
    )
    assert result is not None and reason in result


def test_fake():
    with FakeTensorMode():
        x = torch.empty((5, 128), device="cuda", dtype=_DTYPE)
        w = torch.empty((129, 128), device="cuda", dtype=_DTYPE)
        partial = _matmul(x, w, 2)
        gathered = torch.cat([partial, partial])
        result = _rank_fold(gathered, 2)
    assert result.shape == (5, 129)
    assert result.dtype == _DTYPE and result.device == x.device


def test_meta():
    x = torch.empty((0, 128), device="meta", dtype=_DTYPE)
    w = torch.empty((129, 128), device="meta", dtype=_DTYPE)
    result = _rank_fold(_matmul(x, w, 2), 2)
    assert result.shape == (0, 129)
    assert result.dtype == _DTYPE and result.is_meta


def _inputs(device):
    rng = torch.Generator().manual_seed(731)
    x = torch.randn((69, 512), generator=rng, dtype=_DTYPE, device="cpu")
    w = torch.randn((129, 512), generator=rng, dtype=_DTYPE, device="cpu")
    bias = torch.randn((129,), generator=rng, dtype=_DTYPE, device="cpu")
    x[0].zero_()
    x[1].fill_(-0.0)
    x[2].fill_(torch.finfo(_DTYPE).tiny / 2)
    x[3].zero_()
    x[3, ::128] = torch.tensor([256, 1, -256, 1], dtype=_DTYPE, device="cpu")
    w[0].zero_()
    w[0, ::128] = 1
    return x.to(device), w.to(device), bias.to(device)


def _simulated(x, weight, tp_size):
    local = [
        _matmul(x_part, w_part, tp_size)
        for x_part, w_part in zip(
            x.chunk(tp_size, dim=-1), weight.chunk(tp_size, dim=-1), strict=True
        )
    ]
    return local[0] if tp_size == 1 else _rank_fold(torch.cat(local), tp_size)


def test_simulated_tp_and_batch():
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    x, weight, _ = _inputs("cuda")
    expected = _simulated(x, weight, 1)
    assert expected[3, 0].item() == 1
    assert x[3, ::128].float().sum().item() == 2
    perm = torch.arange(len(x) - 1, -1, -1, device=x.device)
    for tp_size in _TP_SIZES:
        _assert_bits(_simulated(x[perm], weight, tp_size), expected[perm])
        for m in (1, 4, 16, 17, 64, 65):
            _assert_bits(_simulated(x[:m], weight, tp_size), expected[:m])


def _distributed_worker(rank, tp_size, rendezvous):
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.linear import RowParallelLinear

    os.environ["VLLM_TP_INVARIANT"] = "1"
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp_size, distributed_executor_backend="mp"
        )
    )
    try:
        with set_current_vllm_config(config), torch.inference_mode():
            init_distributed_environment(
                world_size=tp_size,
                rank=rank,
                local_rank=rank,
                distributed_init_method=rendezvous,
                backend="nccl",
                timeout=timedelta(minutes=2),
            )
            initialize_model_parallel(tensor_model_parallel_size=tp_size)
            x, weight, bias = _inputs(device)
            expected = _simulated(x, weight, 1) + bias
            with torch.device(device):
                layer = RowParallelLinear(
                    512, 129, input_is_parallel=False, params_dtype=_DTYPE
                )
            layer.weight.copy_(weight.chunk(tp_size, dim=-1)[rank])
            layer.bias.copy_(bias)
            result, returned_bias = layer(x.reshape(3, 23, 512))
            assert returned_bias is None
            _assert_bits(result.reshape_as(expected), expected)

            layer.input_is_parallel = True
            layer.skip_bias_add = True
            sharded_x = x.chunk(tp_size, dim=-1)[rank].contiguous()
            result, returned_bias = layer(sharded_x)
            assert returned_bias is layer.bias
            _assert_bits(result, _simulated(x, weight, 1))
            layer.skip_bias_add = False
            layer.return_bias = False
            compiled = torch.compile(layer, backend="inductor", fullgraph=True)
            static = sharded_x.clone()
            warmup = torch.cuda.Stream()
            warmup.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup):
                result = compiled(static)
            torch.cuda.current_stream().wait_stream(warmup)
            _assert_bits(result, expected)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = compiled(static)
            fresh_x = x.roll(1, dims=-1)
            fresh_expected = _simulated(fresh_x, weight, 1) + bias
            static.copy_(fresh_x.chunk(tp_size, dim=-1)[rank])
            graph.replay()
            _assert_bits(result, fresh_expected)
            static.copy_(sharded_x)
            graph.replay()
            _assert_bits(result, expected)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("tp_size", _TP_SIZES)
@pytest.mark.distributed
def test_real_tp_inductor_and_cuda_graph(tp_size, tmp_path):
    if (
        torch.version.cuda is None
        or not torch.cuda.is_available()
        or torch.accelerator.device_count() < tp_size
    ):
        pytest.skip(f"requires {tp_size} CUDA devices")
    torch.multiprocessing.spawn(
        _distributed_worker,
        args=(tp_size, (tmp_path / "rendezvous").as_uri()),
        nprocs=tp_size,
        join=True,
    )
