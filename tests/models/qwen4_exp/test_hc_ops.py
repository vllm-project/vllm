# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import set_forward_context
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
    hc_up_gate_mix_small_m,
)
from vllm.models.qwen4_exp.nvidia.ops.hc import (
    GatedSharedMoEOutput,
    PartialBlockOutput,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_down_silu_sm100,
    hc_down_silu_triton,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_tcgen05,
    hc_up_gate_mix_triton,
)
from vllm.models.qwen4_exp.nvidia.ops.hc_allreduce import HcAllReduce
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not HAS_TRITON,
    reason="HC kernels require CUDA and Triton",
)

HC = 4
HIDDEN_SIZE = 2560
HYPER_HIDDEN_SIZE = HC * HIDDEN_SIZE
EPS = 1e-6
LORA_RANK = 320
DOWN_N = LORA_RANK + HC + 12  # merged down+inject weight, 16-row padded


def _check_hc_allreduce(rank: int, rendezvous: str) -> None:
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=2,
            rank=rank,
            distributed_init_method=rendezvous,
            local_rank=rank,
        )
        ensure_model_parallel_initialized(2, 1)

    try:
        workspace = HcAllReduce()
        hidden = workspace.hidden_size
        generator = torch.Generator(device=device).manual_seed(23 + rank)
        replicated = torch.Generator(device=device).manual_seed(24)

        def bf16(shape, rng=replicated):
            return torch.randn(
                shape, device=device, dtype=torch.bfloat16, generator=rng
            )

        for tokens in (1, 4, 16, 17, workspace.max_tokens, workspace.max_tokens + 1):
            partial = bf16((tokens, hidden), generator)
            residual = bf16((tokens, HC * hidden))
            weight = bf16((HC * hidden,))
            # Match the non-contiguous view returned from the HC down projection.
            injection = bf16((tokens, 16))[:, :HC] if tokens != 4 else None
            reduced = tensor_model_parallel_all_reduce(partial)
            expected = hc_combine_norm(residual, reduced, injection, weight, EPS, HC)
            pending = PartialBlockOutput(partial, workspace)
            torch.testing.assert_close(
                hc_combine(residual, pending, injection, HC),
                hc_combine(residual, reduced, injection, HC),
                atol=0,
                rtol=0,
            )
            with set_forward_context(None, config):
                fallback = hc_combine_norm(
                    residual, pending, injection, weight, EPS, HC
                )
            for actual, reference in zip(fallback, expected, strict=True):
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)

            with set_forward_context(
                None,
                config,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                num_tokens=tokens,
            ):
                assert workspace.supports(partial, residual, weight) == (
                    tokens <= workspace.max_tokens
                )
                graph = torch.cuda.CUDAGraph()
                # Warm up on both ranks before graph capture.
                hc_combine_norm(residual, pending, injection, weight, EPS, HC)
                dist.barrier(group=get_tp_group().device_group)
                with torch.cuda.graph(graph):
                    outputs = hc_combine_norm(
                        residual,
                        pending,
                        injection,
                        weight,
                        EPS,
                        HC,
                    )
            for _ in range(5):
                # Reuse the captured buffers with new payloads across all generations.
                partial.copy_(bf16((tokens, hidden), generator))
                reduced = tensor_model_parallel_all_reduce(partial)
                expected = hc_combine_norm(
                    residual, reduced, injection, weight, EPS, HC
                )
                graph.replay()
                torch.testing.assert_close(outputs[0], expected[0], atol=0, rtol=0)
                torch.testing.assert_close(outputs[1], expected[1], atol=0, rtol=0)
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or torch.accelerator.device_count() < 2
    or not hasattr(torch.ops._C, "qwen4_exp_hc_allreduce"),
    reason="Requires the Blackwell HC all-reduce kernel",
)
def test_hc_allreduce_matches_separate_ops_under_graph_replay(tmp_path):
    from flashinfer.comm.mnnvl import is_multicast_supported

    if not all(is_multicast_supported(i) for i in range(2)):
        pytest.skip("Requires NVLink multicast")
    torch.multiprocessing.spawn(
        _check_hc_allreduce, args=(f"file://{tmp_path / 'store'}",), nprocs=2
    )


requires_sm90 = pytest.mark.skipif(
    not current_platform.has_device_capability(90),
    reason="fused HC down+SiLU requires SM90+",
)
requires_tcgen05 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or not hasattr(torch.ops._C, "qwen4_exp_hc_up_gate_mix"),
    reason="hc_up_gate_mix_tcgen05 requires an SM100-family build",
)


requires_hc_down_silu_sm100 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or not hasattr(torch.ops._C, "qwen4_exp_hc_down_silu"),
    reason="fused HC down+SiLU SM100 requires an SM100-family build",
)


def test_grouped_gemma_rmsnorm() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    actual = grouped_gemma_rmsnorm(x, weight, EPS, HC)

    grouped = x.float().unflatten(-1, (HC, HIDDEN_SIZE))
    variance = grouped.square().mean(-1, keepdim=True)
    expected = grouped * torch.rsqrt(variance + EPS)
    expected = expected.flatten(-2) * (1.0 + weight.float())
    torch.testing.assert_close(actual, expected.to(torch.bfloat16))


def test_hc_gate_mix() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    actual = hc_gate_mix(x, gate, HC)
    expected = (
        torch.sigmoid(gate.float().unflatten(-1, (HC, HIDDEN_SIZE)))
        * x.float().unflatten(-1, (HC, HIDDEN_SIZE))
    ).mean(-2)

    torch.testing.assert_close(actual, expected.to(torch.bfloat16))


def test_hc_combine() -> None:
    torch.manual_seed(0)
    block_output = torch.randn(2, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    injection = torch.randn(2, HC, dtype=torch.bfloat16, device="cuda")

    actual = hc_combine(residual, block_output, injection, HC)
    injection_weight = 2.0 * torch.sigmoid(injection.float() / HC)
    expected = residual.float().unflatten(-1, (HC, HIDDEN_SIZE))
    expected = expected + block_output.float().unsqueeze(
        -2
    ) * injection_weight.unsqueeze(-1)

    torch.testing.assert_close(actual, expected.flatten(-2).to(torch.bfloat16))


def test_hc_combine_unit_injection() -> None:
    torch.manual_seed(0)
    block_output = torch.randn(2, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(2, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    actual = hc_combine(residual, block_output, None, HC)
    expected = residual.unflatten(-1, (HC, HIDDEN_SIZE))
    expected = expected + block_output.unsqueeze(-2)

    assert torch.equal(actual, expected.flatten(-2))


@pytest.mark.parametrize("hidden", [2560, 2048])
# 64/65 and 128/129 straddle num_warps switches.
@pytest.mark.parametrize("num_tokens", [1, 64, 65, 129])
def test_hc_combine_norm(hidden: int, num_tokens: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    block_output = torch.randn(num_tokens, hidden, **kwargs)
    residual = torch.randn(num_tokens, HC * hidden, **kwargs)
    injection = torch.randn(num_tokens, HC, **kwargs)
    weight = torch.randn(HC * hidden, **kwargs)

    actual, actual_norm = hc_combine_norm(
        residual, block_output, injection, weight, EPS, HC
    )

    injection_weight = 2.0 * torch.sigmoid(injection.float() / HC)
    expected = residual.float().unflatten(-1, (HC, hidden))
    expected = expected + block_output.float().unsqueeze(
        -2
    ) * injection_weight.unsqueeze(-1)
    expected = expected.flatten(-2).to(residual.dtype)
    grouped = expected.float().unflatten(-1, (HC, hidden))
    variance = grouped.square().mean(-1, keepdim=True)
    expected_norm = grouped * torch.rsqrt(variance + EPS)
    expected_norm = expected_norm.flatten(-2) * (1.0 + weight.float())

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_norm, expected_norm.to(torch.bfloat16))


@pytest.mark.parametrize("hidden", [2560, 2048])
def test_hc_combine_norm_batch_invariant(
    hidden: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    gen = torch.Generator(device="cuda").manual_seed(0)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    block_output = torch.randn(65, hidden, **kwargs)
    residual = torch.randn(65, HC * hidden, **kwargs)
    injection = torch.randn(65, HC, **kwargs)
    weight = torch.randn(HC * hidden, **kwargs)

    full = hc_combine_norm(residual, block_output, injection, weight, EPS, HC)
    part = hc_combine_norm(
        residual[:64], block_output[:64], injection[:64], weight, EPS, HC
    )
    for f, p in zip(full, part):
        assert torch.equal(f[:64], p)


@pytest.mark.parametrize("num_tokens", [1, 17, 2048])
def test_hc_combine_norm_unit_injection(num_tokens: int) -> None:
    torch.manual_seed(0)
    embedding = torch.randn(
        num_tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
    )
    hidden = torch.randn(
        num_tokens, HC, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
    )
    weight = torch.randn(HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    actual, actual_norm = hc_combine_norm(
        hidden.flatten(1), embedding, None, weight, EPS, HC
    )

    expected = (hidden + embedding.unsqueeze(1)).flatten(1)
    expected_norm = grouped_gemma_rmsnorm(expected, weight, EPS, HC)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual_norm, expected_norm)


@pytest.mark.parametrize("hidden", [2560, 2048])
@pytest.mark.parametrize("num_tokens", [1, 4, 33, 1025])
@pytest.mark.parametrize("with_injection", [True, False])
@pytest.mark.parametrize("fused_norm", [True, False])
def test_hc_combine_gated_shared(
    hidden: int, num_tokens: int, with_injection: bool, fused_norm: bool
) -> None:
    # The fused add skips the unfused tail's BF16 roundings, so compare within
    # BF16 tolerance.
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    routed = torch.randn(num_tokens, hidden, **kwargs)
    shared = torch.randn(num_tokens, hidden, **kwargs)
    shared_gate = torch.randn(num_tokens, 1, **kwargs) * 4
    residual = torch.randn(num_tokens, HC * hidden, **kwargs)
    injection = torch.randn(num_tokens, HC, **kwargs) if with_injection else None
    weight = torch.randn(HC * hidden, **kwargs)
    gated = GatedSharedMoEOutput(routed, shared, shared_gate)
    block_output = F.sigmoid(shared_gate) * shared + routed

    if fused_norm:
        actual = hc_combine_norm(residual, gated, injection, weight, EPS, HC)
        expected = hc_combine_norm(residual, block_output, injection, weight, EPS, HC)
    else:
        actual = (hc_combine(residual, gated, injection, HC),)
        expected = (hc_combine(residual, block_output, injection, HC),)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=6e-2, rtol=2e-2)


@requires_sm90
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 16, 17, 32, 33, 48])
def test_hc_down_silu_fused(num_tokens: int) -> None:
    # Compare computed columns with the unfused ll_bf16 + hc_silu reference.
    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm

    torch.manual_seed(0)
    x = torch.randn(num_tokens, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(DOWN_N, HYPER_HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")

    lora, injection = hc_down_silu(x, weight, LORA_RANK, HC)

    down = ll_bf16_gemm(x, weight).to(torch.bfloat16)
    torch.testing.assert_close(
        lora, hc_silu(down[:, :LORA_RANK], HC), rtol=0.01, atol=0.01
    )
    torch.testing.assert_close(
        injection, down[:, LORA_RANK : LORA_RANK + HC], rtol=0.01, atol=0.01
    )


@requires_hc_down_silu_sm100
# One M per config the cost model picks on 148-152 SMs (1-SM split-K 16/8, 2-SM
# split-K 5/2/2, persistent BM 64/128 x BN 112/176), mostly with M tails.
# M = 40000 runs several tiles per CTA pair, so both TMEM accumulators get reused.
@pytest.mark.parametrize("hidden,rank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize(
    "num_tokens", [1, 129, 384, 1025, 2048, 4097, 5000, 8192, 40000]
)
def test_hc_down_silu_sm100(hidden: int, rank: int, num_tokens: int) -> None:
    hd = HC * hidden
    down_n = rank + HC + (-(rank + HC)) % 16
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    xn = torch.randn(num_tokens, hd, **kwargs)
    w_down = torch.randn(down_n, hd, **kwargs) * hd**-0.5
    # The padding rows must never contribute to the outputs.
    w_down[rank + HC :] = float("nan")

    actual_lr, actual_inj = hc_down_silu_sm100(xn, w_down)

    # fp32 reference: the kernel applies SiLU on the fp32 accumulator, before
    # the bf16 cast.
    down_ref = F.linear(xn.float(), w_down.float())
    lr_ref = down_ref[:, :rank] / HC
    expected_lr = (lr_ref * torch.sigmoid(lr_ref)).bfloat16()
    expected_inj = down_ref[:, rank : rank + HC].bfloat16()
    torch.testing.assert_close(actual_lr, expected_lr, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(actual_inj, expected_inj, atol=1e-2, rtol=1e-2)


# Every tile bucket of _hc_down_config: BLOCK_M 1-8 and 16-32, one or more M tiles.
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 5, 8, 9, 17, 33, 48, 64])
def test_hc_down_silu_triton(num_tokens: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="cuda", generator=gen)
    xn = torch.randn(num_tokens, HYPER_HIDDEN_SIZE + 64, **kwargs)[:, :-64]
    w_down = torch.randn(DOWN_N, HYPER_HIDDEN_SIZE, **kwargs) * HYPER_HIDDEN_SIZE**-0.5
    w_down[LORA_RANK + HC :] = float("nan")  # pad rows are never read

    lora, injection = hc_down_silu_triton(xn, w_down, LORA_RANK, HC)

    # fp32 GEMM rounded to bf16, then SiLU: the Linear + hc_silu order.
    down = F.linear(xn.float(), w_down[: LORA_RANK + HC].float()).bfloat16()
    torch.testing.assert_close(lora, hc_silu(down[:, :LORA_RANK], HC))
    torch.testing.assert_close(injection, down[:, LORA_RANK:])


# (hidden, rank, dtype): the models' shapes, and one the generic kernels also
# take (rank 96 skips the shared-memory row padding).
MODEL_SHAPES = [(2560, 320, torch.bfloat16), (2048, 256, torch.bfloat16)]
OTHER_SHAPE = (1024, 96, torch.float16)
# The serving cutoff and the Blackwell CTA-pair boundary.
LARGE_M = [1, 512, 1023, 1599, 1600, 4097]
# Each small-M row-group count (1-4), with partial and full tiles.
SMALL_M = [1, 9, 17, 32, 64]


@pytest.mark.parametrize(
    "kernel,num_tokens,shape",
    [
        pytest.param(hc_up_gate_mix_tcgen05, m, s, marks=requires_tcgen05)
        for m in LARGE_M
        for s in MODEL_SHAPES
    ]
    + [
        pytest.param(hc_up_gate_mix_triton, m, s)
        for m in LARGE_M
        for s in MODEL_SHAPES + [OTHER_SHAPE]
    ]
    + [
        pytest.param(hc_up_gate_mix_small_m, m, s)
        for m in SMALL_M
        for s in MODEL_SHAPES + [OTHER_SHAPE]
    ],
)
def test_hc_up_gate_mix(kernel, num_tokens: int, shape) -> None:
    hidden, rank, dtype = shape
    gen = torch.Generator(device="cuda").manual_seed(0)
    kwargs = dict(dtype=dtype, device="cuda", generator=gen)
    # lowrank is a column slice of the merged down+inject output, as in the model.
    lowrank = torch.randn(num_tokens, rank + 16, **kwargs)[:, :rank]
    xn = torch.randn(num_tokens, HC * hidden, **kwargs)
    w_up = torch.randn(HC * hidden, rank, **kwargs) * rank**-0.5

    actual = kernel(lowrank, xn, w_up)
    expected = hc_gate_mix(xn, F.linear(lowrank, w_up), HC)

    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_hc_padding_shard_is_not_expected_from_checkpoints(dist_init) -> None:
    """Checkpoints carry only the down and block-inject rows, not the padding."""
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    hc = GatedResidual(HyperConnectionConfig())
    assert hc.pad_size > 0
    linear = hc.input_mix_weight_down_block_inject
    with torch.no_grad():
        linear.weight.fill_(1.0)
    for shard_id, rows in ((0, hc.hc_lowrank), (1, hc.hc_count)):
        weight = torch.full((rows, hc.hyper_hidden_size), 2.0)
        weight.shard_id = shard_id
        set(linear.load_weights([("weight", weight)]))
    assert (linear.weight[: hc.hc_lowrank + hc.hc_count] == 2).all()
    assert not linear.weight[hc.hc_lowrank + hc.hc_count :].any()
    assert linear.pop_missing_shards() == []
