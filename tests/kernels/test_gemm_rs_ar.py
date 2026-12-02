# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.utils.system_utils import update_environment_variables

_SHAPES = (
    (129, 512),
    (129, 768),
    (257, 768),
    (1023, 4224),
    (1024, 4224),
    (8191, 4224),
)
_N = 512


def _reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    world_size: int,
    group: dist.ProcessGroup,
    all_reduce: bool,
) -> torch.Tensor:
    M = x.shape[0]
    padded_M = (M + world_size - 1) // world_size * world_size
    partial = torch.empty(
        (padded_M, weight.shape[0]),
        dtype=x.dtype,
        device=x.device,
    )
    if weight_scale is None:
        torch.mm(x, weight.T, out=partial[:M])
    else:
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )

        x_q, x_sf = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
        partial[:M] = torch._scaled_mm(
            x_q,
            weight.T,
            x_sf.view(torch.float8_e8m0fnu),
            weight_scale.view(torch.float8_e8m0fnu),
            out_dtype=x.dtype,
        )
    if padded_M > M:
        partial[M:].zero_()

    if all_reduce:
        dist.all_reduce(partial, group=group)
        return partial[:M]

    output = torch.empty(
        (padded_M // world_size, weight.shape[0]),
        dtype=x.dtype,
        device=x.device,
    )
    dist.reduce_scatter_single(output, partial, group=group)
    return output


def _assert_valid_rows_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    M: int,
    rank: int,
    all_reduce: bool,
) -> None:
    if all_reduce:
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=4.0)
        return
    rank_start = rank * actual.shape[0]
    valid_rows = min(max(M - rank_start, 0), actual.shape[0])
    torch.testing.assert_close(
        actual[:valid_rows],
        expected[:valid_rows],
        rtol=5e-2,
        atol=4.0,
    )
    # Sequence-parallel callers may pass an unpadded M and read the padding
    # rows back (they flow through per-token kernels before being dropped),
    # so RS must leave them zero like ``sp_reduce_scatter`` does.
    assert not actual[valid_rows:].any()


def _run_mode(
    *,
    all_reduce: bool,
    device: torch.device,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    weights: dict[int, torch.Tensor],
    backend: str,
) -> None:
    # cute_dsl is unavailable off CUDA, so import it only inside the GPU worker.
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import GemmRsAr

    gemm_rs_ar = GemmRsAr(
        max_M=max(M for M, _ in _SHAPES),
        N=_N,
        all_reduce=all_reduce,
    )
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    quant_config = (
        None
        if backend == "bf16"
        else OnlineQuantizationConfig(QuantizationConfigArgs(linear="mxfp8"))
    )
    projections = {}
    operands = {}
    for K, w in weights.items():
        with torch.device(device):
            linear = RowParallelLinear(
                K * world_size,
                _N,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
            )
        # Select the fused path before online quantization replaces meta weights.
        assert gemm_rs_ar.can_run(linear)
        linear.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
        linear.quant_method.process_weights_after_loading(linear)
        projections[K] = linear
        weight = linear.weight
        if backend == "flashinfer_cutedsl":
            weight = weight.t()
        operands[K] = (weight, getattr(linear, "weight_scale", None))

    input_generator = torch.Generator(device=device)

    # Alternating shapes exercise producer-flag reuse across different grids
    # and CTA-group choices.
    for M, K in (*_SHAPES, *_SHAPES[::-1]):
        input_generator.manual_seed(2000 + M + K)
        x = torch.randn(
            M,
            K,
            dtype=torch.bfloat16,
            device=device,
            generator=input_generator,
        )
        expected = _reference(x, *operands[K], world_size, group, all_reduce)
        actual = gemm_rs_ar.apply(x, projections[K])
        torch.accelerator.synchronize(device)
        _assert_valid_rows_close(actual, expected, M, rank, all_reduce)

        if quant_config is not None:
            # Producers that already emit MXFP8 (e.g. MiniMax-M3's fused dense
            # GEMM1) hand in a QuantizedActivation, which skips re-quantization.
            from vllm.model_executor.layers.fusion.quant_activation import (
                QuantizedActivation,
            )
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                kMxfp8Dynamic,
            )

            x_q, x_sf = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            x_qa = QuantizedActivation(
                data=x_q,
                scale=x_sf,
                orig_dtype=x.dtype,
                orig_shape=x.shape,
                quant_key=kMxfp8Dynamic,
            )
            actual = gemm_rs_ar.apply(x_qa, projections[K])
            torch.accelerator.synchronize(device)
            _assert_valid_rows_close(actual, expected, M, rank, all_reduce)

    if all_reduce:
        # AR outputs must remain valid after the symmetric workspace is reused.
        lifetime_M, lifetime_K = 257, 768
        input_generator.manual_seed(2500)
        lifetime_x = torch.randn(
            lifetime_M,
            lifetime_K,
            dtype=torch.bfloat16,
            device=device,
            generator=input_generator,
        )
        first_output = gemm_rs_ar.apply(lifetime_x, projections[lifetime_K])
        first_snapshot = first_output.clone()
        second_output = gemm_rs_ar.apply(-lifetime_x, projections[lifetime_K])
        torch.accelerator.synchronize(device)
        assert first_output.data_ptr() != second_output.data_ptr()
        torch.testing.assert_close(first_output, first_snapshot, rtol=0, atol=0)

    graph_M, graph_K = 1025, 4224
    input_generator.manual_seed(3000)
    graph_x = torch.randn(
        graph_M,
        graph_K,
        dtype=torch.bfloat16,
        device=device,
        generator=input_generator,
    )
    graph_expected = _reference(
        graph_x,
        *operands[graph_K],
        world_size,
        group,
        all_reduce,
    )
    graph_output = torch.empty_like(graph_expected)

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        for _ in range(3):
            graph_output.copy_(gemm_rs_ar.apply(graph_x, projections[graph_K]))
    capture_stream.synchronize()
    dist.barrier(group=group)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        graph_output.copy_(gemm_rs_ar.apply(graph_x, projections[graph_K]))
    torch.cuda.current_stream().wait_stream(capture_stream)
    dist.barrier(group=group)

    for _ in range(3):
        graph.replay()
        torch.accelerator.synchronize(device)
        _assert_valid_rows_close(
            graph_output,
            graph_expected,
            graph_M,
            rank,
            all_reduce,
        )

    dist.barrier(group=group)
    del gemm_rs_ar, capture_stream, graph, graph_output


def _worker(local_rank: int, world_size: int, master_port: int, backend: str) -> None:
    # This module pulls in cute_dsl, which is unavailable off CUDA, so importing
    # it at module level would fail collection. Import it where it is used, as
    # `kda.py` does.

    device = torch.device("cuda", local_rank)
    torch.accelerator.set_device_index(device)
    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": str(master_port),
        }
    )

    init_distributed_environment()
    config = VllmConfig()
    config.model_config = ModelConfig(dtype="bfloat16")
    config.kernel_config.linear_backend = "auto" if backend == "bf16" else backend
    with set_current_vllm_config(config):
        initialize_model_parallel(tensor_model_parallel_size=world_size)

    group = dist.group.WORLD
    rank = dist.get_rank(group)

    weight_generator = torch.Generator(device=device)
    weights = {}
    for K in {K for _, K in _SHAPES}:
        weight_generator.manual_seed(1000 + rank * 10 + K)
        weights[K] = torch.randn(
            _N,
            K,
            dtype=torch.bfloat16,
            device=device,
            generator=weight_generator,
        )

    # Production binds one mode per worker; exercise both mode-bound instances
    # sequentially in this test without implying that both are initialized.
    with set_current_vllm_config(config):
        for all_reduce in (False, True):
            _run_mode(
                all_reduce=all_reduce,
                device=device,
                group=group,
                rank=rank,
                world_size=world_size,
                weights=weights,
                backend=backend,
            )
    cleanup_dist_env_and_memory()


@pytest.mark.parametrize(
    "backend", ["bf16", "flashinfer_cutlass", "flashinfer_cutedsl"]
)
@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="GEMM-RS/AR requires SM100",
)
def test_gemm_rs_ar(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    world_size = 2
    if torch.accelerator.device_count() < world_size:
        pytest.skip("GEMM-RS/AR requires two GPUs")

    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")
    monkeypatch.setenv("NCCL_NVLS_ENABLE", "1")
    try:
        mp.spawn(
            _worker,
            args=(world_size, get_open_port(), backend),
            nprocs=world_size,
        )
    finally:
        cleanup_dist_env_and_memory()


# BF16 tile variants: every (cta_group, BN) the dispatcher can pick, on shapes
# whose row shards are not tile aligned (units straddling tiles and shards),
# from a single partial wave (plain raster) to many waves (shard-interleaved
# band raster, dynamic unit queue).
_TILE_N = 2048
_TILE_SHAPES = ((128, 512), (1024, 512), (4097, 768), (8191, 1536))
_TILE_VARIANTS = ((1, 128), (2, 128), (2, 256))


def _tile_worker(local_rank: int, world_size: int, master_port: int) -> None:
    device = torch.device("cuda", local_rank)
    torch.accelerator.set_device_index(device)
    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": str(master_port),
        }
    )
    init_distributed_environment()
    config = VllmConfig()
    config.model_config = ModelConfig(dtype="bfloat16")
    with set_current_vllm_config(config):
        initialize_model_parallel(tensor_model_parallel_size=world_size)
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import GemmRsAr

    group = dist.group.WORLD
    rank = dist.get_rank(group)
    gen = torch.Generator(device=device)
    for all_reduce in (False, True):
        op = GemmRsAr(
            max_M=max(M for M, _ in _TILE_SHAPES), N=_TILE_N, all_reduce=all_reduce
        )
        # Twice over, in alternating order: flags and the unit queue must come
        # back clean after every launch, whatever the previous grid was.
        for M, K in (*_TILE_SHAPES, *_TILE_SHAPES[::-1]):
            gen.manual_seed(4000 + rank * 10 + M + K)
            x = torch.randn(M, K, dtype=torch.bfloat16, device=device, generator=gen)
            w = torch.randn(
                _TILE_N, K, dtype=torch.bfloat16, device=device, generator=gen
            )
            residual, row0 = None, 0
            if all_reduce:
                rows = M // world_size
                row0 = rank * rows
                residual = torch.randn(
                    rows, _TILE_N, dtype=torch.bfloat16, device=device, generator=gen
                )
            expected = _reference(x, w, None, world_size, group, all_reduce)
            if residual is not None:
                # The residual joins this rank's partial before the reduction.
                partial = torch.zeros((M, _TILE_N), dtype=torch.bfloat16, device=device)
                partial[row0 : row0 + residual.shape[0]] = residual
                dist.all_reduce(partial, group=group)
                expected = expected + partial
            outputs = {}
            for cta_group, BN in _TILE_VARIANTS:
                out = op._launch(
                    x,
                    w,
                    None,
                    None,
                    residual,
                    row0,
                    True,
                    "bf16",
                    cta_group,
                    BN,
                )
                torch.accelerator.synchronize(device)
                _assert_valid_rows_close(out, expected, M, rank, all_reduce)
                outputs[(cta_group, BN)] = out.clone()
            # The wider tile changes neither the K order of the MMA nor the
            # reduction, so both 2-CTA tilings agree bitwise.
            torch.testing.assert_close(
                outputs[(2, 128)], outputs[(2, 256)], rtol=0, atol=0
            )
        dist.barrier(group=group)
        del op
    cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="GEMM-RS/AR requires SM100",
)
@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(2, marks=pytest.mark.distributed(num_gpus=2)),
        # R=4 exercises the shard-interleaved band order, the per-rank unit
        # queue across several owners and the AR stage cap at a real TP width.
        pytest.param(4, marks=pytest.mark.distributed(num_gpus=4)),
        # R=8: the C256 TP8 width (two 4-GPU nodes on VR200 need a multi-node
        # launcher; runs on any single host with 8 GPUs).
        pytest.param(8, marks=pytest.mark.distributed(num_gpus=8)),
    ],
)
def test_gemm_rs_ar_tile_variants(
    monkeypatch: pytest.MonkeyPatch, world_size: int
) -> None:
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"GEMM-RS/AR tile variants need {world_size} GPUs")
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")
    monkeypatch.setenv("NCCL_NVLS_ENABLE", "1")
    try:
        mp.spawn(_tile_worker, args=(world_size, get_open_port()), nprocs=world_size)
    finally:
        cleanup_dist_env_and_memory()
