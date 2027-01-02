# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 naive DP dispatch for ROCm AITER MoE
(VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH), on gfx950 with AITER, for MXFP4 W4A4
experts and the DeepSeek-V4.1 a4w4 experts.

The two-rank test runs the dispatch through a real DP group; the others need
one GPU."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import ray
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from tests.utils import (
    init_test_distributed_environment,
    multi_gpu_test,
    multi_process_parallel,
)
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.config.parallel import ParallelConfig
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    make_mxfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
    make_moe_prepare_and_finalize_naive_dp_ep,
)
from vllm.platforms import current_platform


def _on_gfx950_with_aiter() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm._aiter_ops import IS_AITER_FOUND
    from vllm.platforms.rocm import on_gfx950

    return IS_AITER_FOUND and on_gfx950()


pytestmark = pytest.mark.skipif(
    not _on_gfx950_with_aiter(), reason="needs gfx950 and AITER"
)

# GLM-5.2-MXFP4's MoE: 256 routed experts plus the fused shared expert, top 8 + 1.
NUM_EXPERTS, TOPK, HIDDEN, INTER = 257, 9, 6144, 512
W4A4_TOKENS = rocm_aiter_moe._MXFP4_W4A4_DISPATCH_TOKENS
DSV4_A4W4_TOKENS = rocm_aiter_moe._DSV4_A4W4_DISPATCH_TOKENS


def _set_aiter_env(m: pytest.MonkeyPatch, dispatch: bool) -> None:
    m.setenv("VLLM_ROCM_USE_AITER", "1")
    m.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    m.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0")
    m.setenv("VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH", str(int(dispatch)))
    rocm_aiter_ops.refresh_env_variables()


@pytest.fixture
def aiter_env(monkeypatch: pytest.MonkeyPatch):
    """Sets AITER's MoE switches, with the MXFP4 dispatch on or off."""
    yield lambda dispatch: _set_aiter_env(monkeypatch, dispatch)
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _moe_config(allowed: bool = True, hidden: int = HIDDEN) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=NUM_EXPERTS,
        experts_per_token=TOPK,
        hidden_dim=hidden,
        intermediate_size=INTER,
        num_local_experts=NUM_EXPERTS,
        num_logical_experts=NUM_EXPERTS,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        allow_mxfp4_dispatch=allowed,
    )


def _e8m0_scales(rows: int, cols: int) -> torch.Tensor:
    return torch.full(
        (NUM_EXPERTS, rows, cols // 32), 127, dtype=torch.uint8, device="cuda"
    )


def _w4a4_config() -> FusedMoEQuantConfig:
    """GLM-5.2-MXFP4's experts: MXFP4 weights and activations."""
    config = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
        w1_scale=_e8m0_scales(2 * INTER, HIDDEN),
        w2_scale=_e8m0_scales(HIDDEN, INTER),
    )
    assert config is not None and config.use_mxfp4_w4a4
    return config


def _naive_dp_prepare(
    experts: mk.FusedMoEExpertsModular, num_dispatchers: int = 1
) -> MoEPrepareAndFinalizeNaiveDPEPModular:
    """The naive DP prepare/finalize, wired to `experts` by the modular kernel."""
    prepare_finalize = make_moe_prepare_and_finalize_naive_dp_ep(
        use_monolithic=False, num_dispatchers=num_dispatchers
    )
    assert isinstance(prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular)
    mk.FusedMoEKernel(prepare_finalize=prepare_finalize, fused_experts=experts)
    return prepare_finalize


@contextmanager
def _dp_forward_context(sizes: list[int], rank: int):
    """A forward context whose DP chunk sizes are `sizes`, as the MoE runner
    sets them around the dispatch."""
    config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=len(sizes), data_parallel_rank=rank, is_moe_model=True
        )
    )
    with set_forward_context(
        None,
        config,
        num_tokens=sizes[rank],
        num_tokens_across_dp=torch.tensor(sizes, dtype=torch.int),
    ):
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        with dp_metadata.sp_local_sizes(sequence_parallel_size=1):
            yield


@pytest.mark.parametrize(
    "num_tokens, hidden, window, dispatch, expected",
    [
        (128, HIDDEN, W4A4_TOKENS, True, False),  # AITER's block_m 16 kernels read BF16
        (129, HIDDEN, W4A4_TOKENS, True, True),
        (2048, HIDDEN, W4A4_TOKENS, True, True),
        (2049, HIDDEN, W4A4_TOKENS, True, False),
        (512, 6176, W4A4_TOKENS, True, False),  # K / 32 scale bytes not BF16-viewable
        (512, HIDDEN, W4A4_TOKENS, False, False),
        (512, 5120, DSV4_A4W4_TOKENS, True, False),
        (513, 5120, DSV4_A4W4_TOKENS, True, True),
        (131071, 5120, DSV4_A4W4_TOKENS, True, True),
        (131072, 5120, DSV4_A4W4_TOKENS, True, False),
    ],
)
def test_use_mxfp4_dispatch_window(
    aiter_env, num_tokens, hidden, window, dispatch, expected
):
    aiter_env(dispatch)
    assert rocm_aiter_moe.use_mxfp4_dispatch(num_tokens, hidden, window) is expected


def _moe(hidden, intermediate, local_experts, topk, a4w4=True):
    return SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        num_local_experts=local_experts,
        experts_per_token=topk,
        use_mxfp4_w4a4_dsv4=a4w4,
    )


W4A4 = SimpleNamespace(use_mxfp4_w4a4=True, use_mxfp4_w4a16=False)
W4A16 = SimpleNamespace(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True)


@pytest.mark.parametrize(
    "quant_config, moe_config, window",
    [
        (W4A4, _moe(6144, 2048, 256, 8, a4w4=False), W4A4_TOKENS),
        # DeepSeek-V4.1 target and DSpark draft MoE, tuned in AITER.
        (W4A16, _moe(5120, 1152, 384, 6), DSV4_A4W4_TOKENS),
        (W4A16, _moe(5120, 1152, 128, 3), DSV4_A4W4_TOKENS),
        # Untuned split (expert parallel): AITER's heuristics, BF16 dispatch.
        (W4A16, _moe(5120, 2304, 192, 6), None),
        # W4A16 without the a4w4 override computes with BF16 or MXFP8.
        (W4A16, _moe(5120, 1152, 384, 6, a4w4=False), None),
    ],
    ids=["w4a4", "dsv41-target", "dsv41-draft", "dsv41-untuned", "w4a16"],
)
def test_mxfp4_dispatch_token_window(quant_config, moe_config, window):
    assert (
        rocm_aiter_moe.mxfp4_dispatch_token_window(quant_config, moe_config) == window
    )


@pytest.mark.parametrize("allowed", [True, False])
@pytest.mark.parametrize("aiter", [True, False])
def test_modular_kernel_enables_mxfp4_dispatch_for_aiter_experts_only(aiter, allowed):
    """Only AITER's fused MoE takes the MXFP4 dispatch's pre-quantized rows,
    and only for models that allow it."""
    moe_config = _moe_config(allowed)
    experts = (
        rocm_aiter_moe.AiterMxfp4Experts(moe_config, _w4a4_config())
        if aiter
        else TritonExperts(moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
    )
    prepare_finalize = _naive_dp_prepare(experts)
    assert prepare_finalize.mxfp4_dispatch is (aiter and allowed)
    assert prepare_finalize.mxfp4_dispatch_tokens == (
        W4A4_TOKENS if aiter and allowed else None
    )


@pytest.mark.parametrize("allowed", [True, False])
@pytest.mark.parametrize("dispatch", [True, False])
def test_workspace_output_width_with_packed_input(aiter_env, dispatch, allowed):
    """Fed the MXFP4 dispatch's packed rows (K = hidden / 2), the experts still
    write hidden-wide outputs; W4A16 experts get packed rows only with the
    DeepSeek-V4.1 a4w4 override."""
    aiter_env(dispatch)
    w4a16 = mxfp4_w4a16_moe_quant_config(
        w1_scale=_e8m0_scales(2 * INTER, HIDDEN), w2_scale=_e8m0_scales(HIDDEN, INTER)
    )

    def output(
        quant_config: FusedMoEQuantConfig, k: int, dsv4_a4w4: bool = False
    ) -> tuple[int, ...]:
        moe_config = _moe_config(allowed)
        moe_config.use_mxfp4_w4a4_dsv4 = dsv4_a4w4
        experts = rocm_aiter_moe.AiterMxfp4Experts(moe_config, quant_config)
        return experts.workspace_shapes(
            256, 2 * INTER, k, TOPK, NUM_EXPERTS, NUM_EXPERTS, None, MoEActivation.SILU
        )[2]

    assert output(_w4a4_config(), HIDDEN) == (256, HIDDEN)
    packed = dispatch and allowed
    assert output(_w4a4_config(), HIDDEN // 2) == (
        (256, HIDDEN) if packed else (256, HIDDEN // 2)
    )
    assert output(w4a16, HIDDEN // 2) == (256, HIDDEN // 2)
    assert output(w4a16, HIDDEN // 2, dsv4_a4w4=True) == (
        (256, HIDDEN) if packed else (256, HIDDEN // 2)
    )


def test_native_mxfp4_quant_is_not_dispatched_early(aiter_env):
    """Experts that do not defer their input quantization never get the MXFP4
    dispatch, even inside the token window: MXFP4 W4A4 then reaches main's
    unsupported native-MXFP4 quantization instead."""
    aiter_env(True)
    quant_config = _w4a4_config()
    prepare_finalize = _naive_dp_prepare(
        rocm_aiter_moe.AiterMxfp4Experts(_moe_config(), quant_config)
    )
    hidden = torch.randn(64, HIDDEN, dtype=torch.bfloat16, device="cuda")
    weights = torch.rand(64, TOPK, device="cuda")
    ids = torch.randint(0, NUM_EXPERTS, (64, TOPK), dtype=torch.int32, device="cuda")
    with (
        _dp_forward_context([64, 256], rank=0),
        pytest.raises(NotImplementedError, match="native quant_dtype='mxfp4'"),
    ):
        prepare_finalize.prepare(
            hidden,
            weights,
            ids,
            NUM_EXPERTS,
            expert_map=None,
            apply_router_weight_on_input=False,
            quant_config=quant_config,
            defer_input_quant=False,
        )


@ray.remote(num_gpus=1, max_calls=1)
def _two_rank_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
    data_parallel_size: int,
    data_parallel_master_port: int,
) -> None:
    with monkeypatch.context() as m:
        _set_aiter_env(m, dispatch=True)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(
            tp_size,
            pp_size,
            rank,
            distributed_init_port,
            data_parallel_size=data_parallel_size,
            data_parallel_master_port=data_parallel_master_port,
        )
        quant_config = _w4a4_config()
        prepare_finalize = _naive_dp_prepare(
            rocm_aiter_moe.AiterMxfp4Experts(_moe_config(), quant_config),
            num_dispatchers=data_parallel_size,
        )

        def all_ranks_inputs(sizes: list[int], seed: int):
            """Every rank's distinct inputs; each rank makes them all."""
            gen = torch.Generator(device=device).manual_seed(seed)
            return [
                (
                    torch.randn(n, HIDDEN, generator=gen, device=device).bfloat16() * 3,
                    torch.rand(n, TOPK, generator=gen, device=device),
                    torch.randint(
                        0,
                        NUM_EXPERTS,
                        (n, TOPK),
                        generator=gen,
                        device=device,
                        dtype=torch.int32,
                    ),
                )
                for n in sizes
            ]

        def prepare(hidden, weights, ids):
            return prepare_finalize.prepare(
                hidden,
                weights,
                ids,
                NUM_EXPERTS,
                expert_map=None,
                apply_router_weight_on_input=False,
                quant_config=quant_config,
                defer_input_quant=True,
            )

        def check(result, inputs, mxfp4: bool) -> None:
            """The gathered rows are all ranks' rows in rank order: MXFP4 bytes
            equal to quantizing the gathered BF16 rows, or those BF16 rows."""
            a1q, a1q_scale, _, ids, weights = result
            assert torch.equal(ids, torch.cat([i for _, _, i in inputs]))
            assert torch.equal(weights, torch.cat([w for _, w, _ in inputs]))
            rows = torch.cat([h for h, _, _ in inputs])
            if not mxfp4:
                assert a1q_scale is None and torch.equal(a1q, rows)
                return
            q, scale = rocm_aiter_moe.quantize_mxfp4_for_dispatch(rows)
            assert a1q.dtype == q.dtype and a1q_scale.dtype == scale.dtype
            assert torch.equal(a1q.view(torch.uint8), q.view(torch.uint8))
            assert torch.equal(a1q_scale.view(torch.uint8), scale.view(torch.uint8))

        # Unequal counts, and both sides of the 129-2048 token window.
        cases = [
            ([100, 157], True),
            ([64, 64], False),
            ([64, 65], True),
            ([1024, 1025], False),
        ]
        for seed, (sizes, mxfp4) in enumerate(cases):
            inputs = all_ranks_inputs(sizes, seed)
            with _dp_forward_context(sizes, rank):
                check(prepare(*inputs[rank]), inputs, mxfp4)

        _set_aiter_env(m, dispatch=False)
        inputs = all_ranks_inputs([100, 157], len(cases))
        with _dp_forward_context([100, 157], rank):
            check(prepare(*inputs[rank]), inputs, mxfp4=False)
        _set_aiter_env(m, dispatch=True)

        # A FULL graph of a uniform batch: the replay gathers the rows as they
        # are at replay time.
        sizes = [200, 200]
        static = [t.clone() for t in all_ranks_inputs(sizes, 100)[rank]]
        with _dp_forward_context(sizes, rank), graph_capture(device=device) as ctx:
            torch.accelerator.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                result = prepare(*static)
        inputs = all_ranks_inputs(sizes, 101)
        for dst, src in zip(static, inputs[rank]):
            dst.copy_(src)
        graph.replay()
        torch.accelerator.synchronize()
        check(result, inputs, mxfp4=True)


@multi_gpu_test(num_gpus=2)
def test_mxfp4_dispatch_across_two_ranks(monkeypatch: pytest.MonkeyPatch):
    """Through a real two-rank DP group, distinct inputs and unequal counts
    gather as MXFP4 inside the token window and as BF16 outside it or with the
    switch off, also when replayed from a CUDA graph."""
    multi_process_parallel(monkeypatch, 1, 1, _two_rank_dispatch, data_parallel_size=2)


@pytest.mark.parametrize("rows", [[1, 7, 64, 3], [64, 64, 64, 64], [300, 1, 5, 211]])
@pytest.mark.parametrize("hidden", [2048, 5120, 6144, 7168])
@torch.inference_mode()
def test_quantize_before_gather_matches_after(rows, hidden):
    torch.manual_seed(0)
    parts = [
        torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda") * 3 for m in rows
    ]
    gathered_q, gathered_s = rocm_aiter_moe.quantize_mxfp4_for_dispatch(
        torch.cat(parts)
    )
    assert gathered_q.dtype == torch.float4_e2m1fn_x2
    assert gathered_s.shape == (sum(rows), hidden // 32)

    per_rank = [rocm_aiter_moe.quantize_mxfp4_for_dispatch(p) for p in parts]
    # What the all-gather moves and the prepare views back.
    q = torch.cat([q.view(torch.bfloat16) for q, _ in per_rank])
    s = torch.cat([s.view(torch.bfloat16) for _, s in per_rank])
    assert torch.equal(
        q.view(gathered_q.dtype).view(torch.uint8), gathered_q.view(torch.uint8)
    )
    assert torch.equal(
        s.view(gathered_s.dtype).view(torch.uint8), gathered_s.view(torch.uint8)
    )


# 160 is below AITER's fused quant + sort cut-over for topk 9 (227 rows), 256 and
# 512 above it; all three are in the MXFP4 dispatch window.
@pytest.mark.parametrize("num_tokens", [160, 256, 512])
@pytest.mark.parametrize("block_m", [32, 64, 128])
@torch.inference_mode()
def test_pre_quantized_values_match_aiter_quant(num_tokens, block_m):
    """The MXFP4 values the dispatch sends are the bytes AITER's fused MoE
    computes from the BF16 input itself (`fused_dynamic_mxfp4_quant_moe_sort`,
    stage 1), on both sides of its fused / split cut-over."""
    from aiter.fused_moe import fused_dynamic_mxfp4_quant_moe_sort, moe_sorting

    torch.manual_seed(num_tokens)
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda") * 3
    ids = torch.stack(
        [torch.randperm(NUM_EXPERTS, device="cuda")[:TOPK] for _ in range(num_tokens)]
    ).to(torch.int32)
    weights = torch.rand(num_tokens, TOPK, device="cuda")
    sorted_ids, _, _, num_valid_ids, _ = moe_sorting(
        ids, weights, NUM_EXPERTS, HIDDEN, torch.bfloat16, block_m
    )
    aiter_q, _ = fused_dynamic_mxfp4_quant_moe_sort(
        x,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=num_tokens,
        topk=TOPK,
        block_size=block_m,
    )
    q, _ = rocm_aiter_moe.quantize_mxfp4_for_dispatch(x)
    assert torch.equal(q.view(torch.uint8), aiter_q.view(torch.uint8))


@pytest.mark.parametrize("num_tokens", [160, 256, 512])
@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_fused_experts_same_output_for_pre_quantized_input(aiter_env, num_tokens):
    """AITER's MXFP4 W4A4 fused MoE gives the same output for BF16 input, which
    it quantizes itself, and for the MXFP4 values and scales the dispatch sends
    (`quantize_mxfp4_for_dispatch`). The fused MoE is not bit-reproducible (its
    accumulation order varies from run to run, about one BF16 ulp), so the
    pre-quantized run is held to the spread of two BF16 runs."""
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
    )

    aiter_env(False)
    backend = Mxfp4MoeBackend.AITER_MXFP4_MXFP4
    dtype, device = torch.bfloat16, "cuda"

    torch.manual_seed(0)
    w13_q, w13_s = dynamic_mxfp4_quant(
        torch.randn(NUM_EXPERTS * 2 * INTER, HIDDEN, dtype=dtype, device=device) / 8
    )
    w2_q, w2_s = dynamic_mxfp4_quant(
        torch.randn(NUM_EXPERTS * HIDDEN, INTER, dtype=dtype, device=device) / 8
    )
    w13_q, w2_q, w13_s, w2_s, _, _ = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend=backend,
        layer=torch.nn.Module(),
        w13_weight=w13_q.view(NUM_EXPERTS, 2 * INTER, -1),
        w2_weight=w2_q.view(NUM_EXPERTS, HIDDEN, -1),
        w13_weight_scale=w13_s.view(NUM_EXPERTS, 2 * INTER, -1),
        w2_weight_scale=w2_s.view(NUM_EXPERTS, HIDDEN, -1),
        w13_bias=None,
        w2_bias=None,
    )
    quant_config = make_mxfp4_moe_quant_config(
        mxfp4_backend=backend, w1_scale=w13_s, w2_scale=w2_s
    )
    assert quant_config is not None and quant_config.use_mxfp4_w4a4
    moe_config = _moe_config(allowed=False)

    x = torch.randn(num_tokens, HIDDEN, dtype=dtype, device=device) * 3
    scores = torch.randn(num_tokens, NUM_EXPERTS - 1, device=device)
    topk_weights, topk_ids = torch.topk(scores.softmax(-1), TOPK - 1, dim=-1)
    shared = torch.full((num_tokens, 1), NUM_EXPERTS - 1, device=device)
    topk_ids = torch.cat([topk_ids, shared], dim=1).to(torch.int32)
    topk_weights = torch.cat(
        [topk_weights, torch.ones(num_tokens, 1, device=device)], dim=1
    )

    def run(hidden_states, a1q_scale):
        return rocm_aiter_moe.rocm_aiter_fused_experts(
            hidden_states=hidden_states,
            w1=w13_q,
            w2=w2_q,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            moe_config=moe_config,
            quant_type=rocm_aiter_moe.AiterMxfp4Experts._AITER_QUANT_TYPE,
            quant_config=quant_config,
            a1q_scale=a1q_scale,
            output_dtype=dtype,
        ).float()

    def rel_l2(a, b):
        return ((a - b).norm() / b.norm()).item()

    from_bf16 = run(x, None)
    q, scale = rocm_aiter_moe.quantize_mxfp4_for_dispatch(x)
    from_fp4 = run(q, scale)
    spread = rel_l2(run(x, None), from_bf16)
    assert from_bf16.abs().sum() > 0
    # The run-to-run spread is about 1e-3; a wrong value or scale moves the
    # output by orders of magnitude more.
    assert rel_l2(from_fp4, from_bf16) <= max(2 * spread, 5e-3)


def _dsv41_a4w4_experts(num_experts: int, topk: int, hidden: int, intermediate: int):
    """Random MXFP4 experts in the layout DeepSeek-V4.1's a4w4 experts load
    (SEPARATED gate/up), with the configs `AiterMxfp4Experts` would hold."""
    from tests.kernels.moe.utils import make_dummy_moe_config

    def weight(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Any E2M1 codes; e8m0 scales 2^-6..2^-4 keep the outputs finite.
        w = torch.randint(0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8)
        s = torch.randint(121, 124, (num_experts, rows, cols // 32), dtype=torch.uint8)
        return w.cuda(), s.cuda()

    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
    )
    moe_config.use_mxfp4_w4a4_dsv4 = True
    w13, w13_scale = weight(2 * intermediate, hidden)
    w2, w2_scale = weight(hidden, intermediate)
    w13, w2, w13_scale, w2_scale, _, _ = (
        rocm_aiter_moe.AiterMxfp4Experts.prepare_mxfp4_weights(
            SimpleNamespace(moe_config=moe_config),
            w13,
            w2,
            w13_scale,
            w2_scale,
            None,
            None,
            None,
        )
    )
    quant_config = mxfp4_w4a16_moe_quant_config(w1_scale=w13_scale, w2_scale=w2_scale)
    return w13, w2, moe_config, quant_config


@pytest.mark.parametrize("num_experts, topk", [(384, 6), (128, 3)])
@pytest.mark.parametrize("num_tokens", [513, 16384])
@torch.inference_mode()
def test_dsv41_a4w4_experts_take_prequantized_rows(
    aiter_env, num_experts, topk, num_tokens
):
    """In the DeepSeek-V4.1 window, AITER's a4w4 experts (the tuned target and
    DSpark draft shapes) take the dispatch's MXFP4 rows without quantizing them
    again, and compute what they compute from the BF16 rows."""
    import aiter.fused_moe as aiter_fused_moe

    aiter_env(True)
    torch.manual_seed(0)
    hidden, intermediate = 5120, 1152
    w13, w2, moe_config, quant_config = _dsv41_a4w4_experts(
        num_experts, topk, hidden, intermediate
    )
    window = rocm_aiter_moe.mxfp4_dispatch_token_window(quant_config, moe_config)
    assert window == DSV4_A4W4_TOKENS
    assert window[0] < num_tokens <= window[1]

    hidden_states = torch.randn(num_tokens, hidden, dtype=torch.bfloat16).cuda()
    topk_weights = torch.rand(num_tokens, topk).cuda()
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:topk] for _ in range(num_tokens)]
    ).to(device="cuda", dtype=torch.int32)

    def run(
        x: torch.Tensor, x_scale: torch.Tensor | None
    ) -> tuple[torch.Tensor, list[int]]:
        """Output and the widths of the rows AITER quantized to MXFP4."""
        quantized_widths: list[int] = []
        quant = aiter_fused_moe.fused_dynamic_mxfp4_quant_moe_sort

        def spy(a, *args, **kwargs):
            quantized_widths.append(a.shape[-1])
            return quant(a, *args, **kwargs)

        with patch.object(aiter_fused_moe, "fused_dynamic_mxfp4_quant_moe_sort", spy):
            out = rocm_aiter_moe.rocm_aiter_fused_experts(
                hidden_states=x,
                w1=w13,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                moe_config=moe_config,
                quant_type=rocm_aiter_moe.AiterQuantType.BLOCK_1X32,
                quant_config=quant_config,
                a1q_scale=x_scale,
                output_dtype=torch.bfloat16,
                **rocm_aiter_moe.mxfp4_w4a16_extra_kwargs(quant_config, moe_config),
            )
        torch.accelerator.synchronize()
        return out, quantized_widths

    ref, ref_widths = run(hidden_states, None)
    q, scale = rocm_aiter_moe.quantize_mxfp4_for_dispatch(hidden_states)
    out, widths = run(q, scale)

    # From BF16 rows AITER quantizes the hidden states (and the GEMM2 input);
    # from the dispatched MXFP4 rows only the GEMM2 input.
    assert hidden in ref_widths
    assert hidden not in widths
    assert out.shape == ref.shape == (num_tokens, hidden)
    assert torch.isfinite(ref).all() and ref.abs().sum() > 0
    # Same GEMM1 input bytes; GEMM2 accumulates with atomics, so the two runs
    # differ only by summation order.
    diff = (out.float() - ref.float()).norm() / ref.float().norm()
    assert diff < 5e-3, diff
