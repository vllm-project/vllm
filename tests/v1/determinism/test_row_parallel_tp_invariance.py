# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from datetime import timedelta

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm import envs
from vllm.model_executor.determinism.tp_invariant import (
    _fold_leaves,
    _leaf_matmul,
    _matmul,
    _rank_fold,
)
from vllm.triton_utils import triton

_DTYPE = torch.bfloat16
_TP_SIZES = (1, 2, 4, 8)


def _assert_bits(actual, expected):
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("global_k", "kwargs", "reason"),
    [
        (512, {"quant_config": object()}, "unquantized"),
        (512, {"reduce_results": False}, "reduce_results"),
        (512, {"params_dtype": torch.float32}, "BF16 weights"),
        (0, {}, "global K"),
        (256, {}, "global K"),
    ],
)
def test_constructor_rejects_unsupported(device, global_k, kwargs, reason, monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import RowParallelLinear

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setenv("VLLM_TP_INVARIANT", "1")
    kwargs = {"params_dtype": _DTYPE} | kwargs
    with (
        set_current_vllm_config(VllmConfig()),
        torch.device(device),
        pytest.raises(ValueError, match=f"VLLM_TP_INVARIANT: .*{reason}"),
    ):
        RowParallelLinear(global_k, 7, disable_tp=True, **kwargs)


@pytest.mark.parametrize("tp_size", [3, 8])
def test_constructor_tp_size(tp_size, monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    monkeypatch.setenv("VLLM_TP_INVARIANT", "1")
    for module in (linear, parameter):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    with set_current_vllm_config(VllmConfig()):
        if tp_size == 3:
            with pytest.raises(ValueError, match="VLLM_TP_INVARIANT: .*TP size"):
                linear.RowParallelLinear(512, 7, params_dtype=_DTYPE)
        else:
            layer = linear.RowParallelLinear(512, 7, params_dtype=_DTYPE)
            assert layer.weight.shape == (7, 64)


def test_constructor_skips_missing_tower(monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.models.utils import StageMissingLayer, no_init_weights

    monkeypatch.setenv("VLLM_TP_INVARIANT", "1")
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    model = torch.nn.Module()
    with set_current_vllm_config(VllmConfig()):
        with no_init_weights(model, lambda layer: StageMissingLayer("v", layer)):
            model.p = RowParallelLinear(64, 64, disable_tp=True, params_dtype=_DTYPE)
        assert isinstance(model.p, StageMissingLayer)
        assert model.p.weight.is_meta
        # A plain meta allocation may later be materialized and used.
        with (
            torch.device("meta"),
            pytest.raises(ValueError, match="VLLM_TP_INVARIANT: .*global K"),
        ):
            RowParallelLinear(64, 64, disable_tp=True, params_dtype=_DTYPE)


def test_disabled_fullgraph(monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter
    from vllm.model_executor.layers.linear import RowParallelLinear

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setenv("VLLM_TP_INVARIANT", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        with torch.device("cuda"):
            layer = RowParallelLinear(256, 7, disable_tp=True, return_bias=False)
            x = torch.ones((2, 256))
        layer.weight.fill_(0.25)
        layer.bias.zero_()
        expected = layer(x)
        actual = torch.compile(layer, backend="inductor", fullgraph=True)(x)
        torch.testing.assert_close(actual, expected)


def test_fake():
    with FakeTensorMode():
        x = torch.empty((5, 64), device="cuda", dtype=_DTYPE)
        w = torch.empty((129, 64), device="cuda", dtype=_DTYPE)
        partial = _matmul(x, w, 8)
        assert partial.dtype == torch.float32
        gathered = torch.cat([partial] * 8)
        result = _rank_fold(gathered, 8)
    assert result.shape == (5, 129)
    assert result.dtype == _DTYPE and result.device == x.device


def test_meta():
    x = torch.empty((0, 128), device="meta", dtype=_DTYPE)
    w = torch.empty((129, 128), device="meta", dtype=_DTYPE)
    result = _rank_fold(_matmul(x, w, 2), 2)
    assert result.shape == (0, 129)
    assert result.dtype == _DTYPE and result.is_meta
    assert _matmul(x, w, 1).dtype == _DTYPE


def _inputs(device):
    rng = torch.Generator().manual_seed(731)
    x = torch.randn((69, 512), generator=rng, dtype=_DTYPE, device="cpu")
    w = torch.randn((129, 512), generator=rng, dtype=_DTYPE, device="cpu")
    bias = torch.randn((129,), generator=rng, dtype=_DTYPE, device="cpu")
    x[0].zero_()
    x[1].fill_(-0.0)
    x[2].fill_(torch.finfo(_DTYPE).tiny / 2)
    x[3].zero_()
    x[3, :256:64] = torch.tensor([2**24, 1, 1, -(2**24)], dtype=_DTYPE, device="cpu")
    w[0].zero_()
    w[0, ::64] = 1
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
    x = x.repeat(15, 1)[:1024]
    partials = x.new_empty((8, len(x), weight.shape[0]), dtype=torch.float32)
    _leaf_matmul[(triton.cdiv(len(x), 16), triton.cdiv(weight.shape[0], 64), 8)](
        x,
        weight,
        partials,
        len(x),
        weight.shape[0],
        64,
        *x.stride(),
        *weight.stride(),
        16,
        64,
        64,
        num_warps=4,
        num_stages=3,
    )
    expected = _fold_leaves(partials, final=True)
    assert expected[3, 0].item() == 1
    sequential = 0.0
    for leaf in partials[:, 3, 0]:
        sequential = sequential + leaf
    assert sequential.item() == 0
    perm = torch.arange(len(x) - 1, -1, -1, device=x.device)
    for tp_size in _TP_SIZES:
        _assert_bits(_simulated(x[perm], weight, tp_size), expected[perm])
        for m in (1, 10, 63, 64, 255, 256, 1024):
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


@pytest.mark.parametrize("tp_size", (1, 2, 4))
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
