# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit-test DeepGEMM FP8 and FP4 kernels (no DeepEP).
Compare DeepGEMM path against the Triton fallback inside vLLM's fused_experts.
"""

import importlib
import math
from contextlib import nullcontext

import pytest
import torch

# vLLM fused-expert reference (Triton fallback + DeepGEMM option)
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
    deepgemm_moe_permute,
    ep_gather,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    _fp8_workspace_shape,
)
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
    silu_mul_quant_fp8_packed_triton,
)
from vllm.utils.deep_gemm import (
    calc_diff,
    is_deep_gemm_supported,
    per_block_cast_to_fp8,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    lock_workspace,
    unlock_workspace,
)

BLOCK_SIZE = [128, 128]


def test_ep_gather_uses_64_bit_row_offsets():
    hidden_size = 4096
    source_row = 1 << 18
    input_tensor = torch.empty(
        (source_row + 1, hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    )
    input_tensor[source_row].fill_(1)
    output = torch.empty((1, hidden_size), device="cuda", dtype=torch.bfloat16)

    ep_gather(
        input_tensor=input_tensor,
        recv_topk_ids=torch.zeros((1, 1), device="cuda", dtype=torch.int64),
        recv_topk_weight=torch.ones((1, 1), device="cuda", dtype=torch.float32),
        input_index=torch.full((1, 1), source_row, device="cuda", dtype=torch.int32),
        expert_map=None,
        output_tensor=output,
    )

    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)


def test_ep_gather_uses_64_bit_output_row_offsets():
    hidden_size = 6144
    output_row = (1 << 31) // hidden_size + 1
    num_rows = output_row + 1
    output = torch.empty(
        (num_rows, hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    )

    ep_gather(
        input_tensor=torch.ones((1, hidden_size), device="cuda", dtype=torch.bfloat16),
        recv_topk_ids=torch.zeros((num_rows, 1), device="cuda", dtype=torch.int64),
        recv_topk_weight=torch.ones((num_rows, 1), device="cuda", dtype=torch.float32),
        input_index=torch.zeros((num_rows, 1), device="cuda", dtype=torch.int32),
        expert_map=None,
        output_tensor=output,
    )

    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)


def test_grouped_output_uses_64_bit_row_offsets():
    inputs = torch.ones((3, 128), device="cuda", dtype=torch.bfloat16)
    output = torch.empty_strided(
        inputs.shape, ((1 << 30) + 128, 1), device="cuda", dtype=inputs.dtype
    )
    ids = torch.zeros((3, 1), device="cuda", dtype=torch.int64)
    weights = torch.ones((3, 1), device="cuda")
    ep_gather(inputs, ids, weights, None, None, output)
    torch.testing.assert_close(output, inputs, rtol=0, atol=0)


@pytest.mark.parametrize("num_rows", [3, 511, 512, 8193])
@pytest.mark.parametrize("relu2", [False, True], ids=["silu", "relu2"])
def test_grouped_activation_quantization_skips_nan_padding(num_rows, relu2):
    inputs = torch.randn(num_rows, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(num_rows + 1, device="cuda", dtype=torch.int32)[1:]
    ids[::3] = -1
    inputs[ids < 0] = float("nan")
    sanitized = torch.where((ids >= 0)[:, None], inputs, 0)
    reference_q, reference_scales = silu_mul_quant_fp8_packed_triton(
        sanitized, relu2=relu2
    )
    actual_q, actual_scales = silu_mul_quant_fp8_packed_triton(
        inputs, expert_ids=ids, relu2=relu2
    )
    torch.testing.assert_close(actual_q.float(), reference_q.float(), rtol=0, atol=0)
    torch.testing.assert_close(actual_scales, reference_scales, rtol=0, atol=0)


@pytest.mark.parametrize("num_rows", [3, 8193])
def test_grouped_output_weights_rows_without_reading_nan_padding(num_rows):
    inputs = torch.randn(num_rows + 1, 128, device="cuda", dtype=torch.bfloat16)[1:]
    ids = torch.zeros(num_rows + 1, 1, device="cuda", dtype=torch.int64)[1:]
    ids[::2] = -1
    weights = torch.full((num_rows, 1), 0.25, device="cuda")
    inputs[ids[:, 0] < 0] = float("nan")
    weights[ids[:, 0] < 0] = float("nan")
    output = torch.empty_like(inputs)
    ep_gather(inputs, ids, weights, None, None, output)
    expected = torch.where(ids >= 0, inputs.float() * weights, 0).to(inputs.dtype)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("workspace_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_columns", [2048, 6144, 6145])
def test_fp8_workspace_shape(workspace_dtype, num_columns):
    num_rows = 17
    shape = _fp8_workspace_shape(num_rows, num_columns, workspace_dtype)

    allocated_bytes = math.prod(shape) * workspace_dtype.itemsize
    required_bytes = num_rows * num_columns * torch.float8_e4m3fn.itemsize

    assert allocated_bytes >= required_bytes
    assert allocated_bytes - required_bytes < num_rows * workspace_dtype.itemsize


@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_moe_permute_initializes_padding_scales(workspace_init):
    hidden_states = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    activations, scales = per_token_group_quant_fp8(
        hidden_states,
        group_size=128,
        use_ue8m0=True,
    )
    topk_ids = torch.tensor([[0], [1]], device="cuda", dtype=torch.int64)

    _, permuted_scales, expert_ids, _, _ = deepgemm_moe_permute(
        aq=activations,
        aq_scale=scales,
        topk_ids=topk_ids,
        local_num_experts=2,
        expert_map=None,
        expert_tokens_meta=None,
    )

    padding = expert_ids < 0
    assert padding.any()
    torch.testing.assert_close(
        permuted_scales[padding],
        torch.zeros_like(permuted_scales[padding]),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_moe_permute_fused_quant():
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("Requires SM10.x")

    x = torch.randn(3, 8, 128, device="cuda")
    x *= torch.arange(8, device="cuda").float().exp2()[:, None]
    x = x.flatten(1).bfloat16()
    ref, scales = per_token_group_quant_fp8(x, 128, use_ue8m0=True)
    ids = torch.tensor([[0, 2], [1, -1], [3, 1]], device="cuda", dtype=torch.int32)
    expert_map = torch.tensor([2, -1, 0, 1], device="cuda", dtype=torch.int32)
    q, packed, ends, inv, align = deepgemm_moe_permute(
        x, None, ids, 3, expert_map, None, use_psum_layout=True, pack_fp32_ue8m0=True
    )

    # One hit per local expert, in source-token order 0, 2, 0.
    rows = [0, align, 2 * align]
    assert ends.tolist() == [1, align + 1, 2 * align + 1]
    assert inv[[0, 2, 0], [1, 0, 0]].tolist() == rows
    assert torch.equal(q.view(torch.uint8)[rows], ref.view(torch.uint8)[[0, 2, 0]])
    assert packed.dtype == torch.int32 and packed.stride() == (1, len(q))
    expected = torch.zeros((len(q), 8), device="cuda", dtype=torch.uint8)
    expected[rows] = (scales.view(torch.int32) >> 23).byte()[[0, 2, 0]]
    assert torch.equal(packed.contiguous().view(torch.uint8), expected)


def make_block_quant_fp8_weights(
    e: int,
    n: int,
    k: int,
    block_size: list[int],
):
    """Generate (w1, w2) expert weights and their per-block scale tensors
    in FP8 block-quantized format.

      w1 shape: (E, 2N, K)
      w2 shape: (E, K, N)
    """
    dtype = torch.bfloat16
    fp8_max, fp8_min = (
        torch.finfo(torch.float8_e4m3fn).max,
        torch.finfo(torch.float8_e4m3fn).min,
    )

    # bf16 reference weights
    w1_bf16 = torch.randn(e, 2 * n, k, device="cuda", dtype=dtype) / 10
    w2_bf16 = torch.randn(e, k, n, device="cuda", dtype=dtype) / 10
    w1_bf16.clamp_(fp8_min, fp8_max)
    w2_bf16.clamp_(fp8_min, fp8_max)

    block_n, block_k = block_size
    n_tiles_w1 = math.ceil((2 * n) / block_n)
    k_tiles_w1 = math.ceil(k / block_k)
    n_tiles_w2 = math.ceil(k / block_n)
    k_tiles_w2 = math.ceil(n / block_k)

    w1 = torch.empty_like(w1_bf16, dtype=torch.float8_e4m3fn)
    w2 = torch.empty_like(w2_bf16, dtype=torch.float8_e4m3fn)
    w1_s = torch.empty(e, n_tiles_w1, k_tiles_w1, device="cuda", dtype=torch.float32)
    w2_s = torch.empty(e, n_tiles_w2, k_tiles_w2, device="cuda", dtype=torch.float32)

    for i in range(e):
        w1[i], w1_s[i] = per_block_cast_to_fp8(
            w1_bf16[i], block_size=block_size, use_ue8m0=True
        )
        w2[i], w2_s[i] = per_block_cast_to_fp8(
            w2_bf16[i], block_size=block_size, use_ue8m0=True
        )

    return w1, w2, w1_s, w2_s


@pytest.mark.parametrize("num_tokens", [16, 129, 512])
@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_block_fp8_padding_on_graph_replay(num_tokens, with_metadata, monkeypatch):
    """Both FP8 GEMMs consume only live rows as routing changes on replay."""
    from unittest.mock import Mock

    import vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe as impl
    from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT

    if not (
        impl.current_platform.is_device_capability_family(90)
        or (
            impl.current_platform.is_device_capability_family(100)
            and DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0
        )
    ):
        pytest.skip("Prefix-sum FP8 dispatch requires SM90 or SM10.x")

    torch.manual_seed(0)
    e, n, k, topk = 8, 1024, 512, 2
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16) / 10
    aq, scales = per_token_group_quant_fp8(x, 128, use_ue8m0=True)
    w1, w2, s1, s2 = make_block_quant_fp8_weights(e, n, k, BLOCK_SIZE)
    quant = fp8_w8a8_moe_quant_config(w1_scale=s1, w2_scale=s2, block_shape=BLOCK_SIZE)
    experts = impl.DeepGemmExperts(make_dummy_moe_config(), quant)
    ids = torch.zeros(num_tokens, topk, device="cuda", dtype=torch.int64)
    weights = torch.full((num_tokens, topk), 0.5, device="cuda")
    counts = torch.zeros(e, device="cuda", dtype=torch.int32)
    metadata = mk.ExpertTokensMetadata(counts, None) if with_metadata else None
    shapes = experts.workspace_shapes(
        num_tokens, 2 * n, k, topk, e, e, metadata, MoEActivation.SILU
    )

    def route(mode):
        ids[:, 0] = torch.arange(num_tokens, device="cuda") % e
        ids[:, 1] = (ids[:, 0] + 1) % e
        if mode == 1:
            ids.fill_(-1)
            ids[:1, 0] = e - 1
        elif mode == 2:
            ids.fill_(-1)
        counts.copy_(torch.bincount(ids[ids >= 0], minlength=e).int())

    route(0)
    variants = []
    for dense in (True, False):
        ws1, ws2, output = [
            torch.empty(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes
        ]

        def invoke(output=output, ws1=ws1, ws2=ws2):
            experts.apply(
                output,
                aq,
                w1,
                w2,
                weights,
                ids,
                MoEActivation.SILU,
                e,
                None,
                scales,
                None,
                ws1,
                ws2,
                metadata,
                False,
            )

        with monkeypatch.context() as mp:
            if dense:
                platform = Mock(wraps=impl.current_platform)
                platform.is_device_capability_family.return_value = False
                mp.setattr(impl, "current_platform", platform)
            gemm = impl.m_grouped_fp8_gemm_nt_contiguous
            calls: list[int] = []

            def check_layout(*args, dense=dense, calls=calls, gemm=gemm, **kwargs):
                assert kwargs.get("use_psum_layout", False) == (not dense)
                calls.append(args[3].numel())
                return gemm(*args, **kwargs)

            mp.setattr(impl, "m_grouped_fp8_gemm_nt_contiguous", check_layout)
            invoke()
            assert len(calls) == 2
            if not dense:
                assert calls == [e, e]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                invoke()
        variants.append((graph, output, ws1, ws2))

    for mode in (0, 1, 2, 0):
        route(mode)
        for graph, _, ws1, ws2 in variants:
            ws1.fill_(float("nan"))
            ws2.fill_(float("nan"))
            graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(variants[0][1], variants[1][1], rtol=0, atol=0)
        assert torch.isfinite(variants[1][1]).all()


@pytest.mark.parametrize("power_of_two_weights", [True, False])
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_grouped_input_expert_ends_match_prepared_route(
    monkeypatch, power_of_two_weights
):
    """Producer-supplied expert ends give the same live rows as the prepared route."""
    from unittest.mock import Mock

    import vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe as impl
    from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT

    if (
        not impl.current_platform.is_device_capability_family(90)
        or DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0
    ):
        pytest.skip("Expert ends are used with SM90 prefix-sum FP8 dispatch")

    torch.manual_seed(0)
    e, n, k, alignment = 4, 1024, 512, 128
    counts = torch.tensor([5, 0, 130, 128], device="cuda", dtype=torch.int32)
    padded = (counts + alignment - 1) // alignment * alignment
    starts = padded.cumsum(0) - padded
    ends = (starts + counts).int()
    num_rows = int(padded.sum())
    ids = torch.full((num_rows, 1), -1, device="cuda", dtype=torch.int64)
    for expert in range(e):
        ids[starts[expert] : ends[expert]] = expert
    live = ids[:, 0] >= 0
    # Powers of two keep weighting the FP8 scales bit-exact; other weights
    # differ by the BF16 rounding of the unweighted output.
    if power_of_two_weights:
        weights = torch.full((num_rows, 1), 0.25, device="cuda")
        weights[::2] = 0.5
    else:
        weights = torch.rand(num_rows, 1, device="cuda") + 0.05
    x = torch.randn(num_rows, k, device="cuda", dtype=torch.bfloat16) / 10
    aq, scales = per_token_group_quant_fp8(x, 128, use_ue8m0=True)
    w1, w2, s1, s2 = make_block_quant_fp8_weights(e, n, k, BLOCK_SIZE)
    quant = fp8_w8a8_moe_quant_config(w1_scale=s1, w2_scale=s2, block_shape=BLOCK_SIZE)
    experts = impl.DeepGemmExperts(make_dummy_moe_config(), quant)

    prepare = Mock(wraps=impl.prepare_expanded_deepgemm_input)
    monkeypatch.setattr(impl, "prepare_expanded_deepgemm_input", prepare)
    outputs = []
    for expert_ends in (None, ends):
        metadata = mk.ExpertTokensMetadata(
            counts,
            None,
            expert_input_alignment=alignment,
            expert_input_ends=expert_ends,
        )
        shapes = experts.workspace_shapes(
            num_rows, 2 * n, k, 1, e, e, metadata, MoEActivation.SILU
        )
        # As in the modular kernel, the output is a view of workspace13. NaN
        # shows any live row that is left unwritten.
        ws13 = torch.full(
            (max(math.prod(shapes[0]), math.prod(shapes[2])),),
            float("nan"),
            device="cuda",
            dtype=torch.bfloat16,
        )
        ws2 = torch.empty(shapes[1], device="cuda", dtype=torch.bfloat16)
        output = ws13[: math.prod(shapes[2])].view(shapes[2])
        experts.apply(
            output,
            aq,
            w1,
            w2,
            weights,
            ids,
            MoEActivation.SILU,
            e,
            None,
            scales,
            None,
            ws13,
            ws2,
            metadata,
            False,
        )
        outputs.append(output[live].clone())
    assert prepare.call_count == 1
    assert outputs[0].abs().sum() > 0
    tolerance = 0 if power_of_two_weights else 2**-6
    torch.testing.assert_close(
        outputs[1], outputs[0], rtol=tolerance, atol=tolerance * 2**-6
    )


@pytest.mark.parametrize(("n", "k"), [(2048, 512), (512, 1024)])
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_prefix_sum_leaves_unused_capacity_untouched(n, k):
    """Both projection shapes skip unused tiles as counts change on replay."""
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import (
        m_grouped_fp8_gemm_nt_contiguous,
        mk_alignment_scope,
    )

    if not (
        current_platform.is_device_capability_family(90)
        or current_platform.is_device_capability_family(100)
    ):
        pytest.skip("Requires SM90 or SM10.x")

    capacity, experts, alignment = 512, 4, 128
    x = torch.randn(capacity, k, device="cuda", dtype=torch.bfloat16) / 10
    aq, scales = per_token_group_quant_fp8(x, 128, use_ue8m0=True)
    w, _, ws, _ = make_block_quant_fp8_weights(experts, n // 2, k, BLOCK_SIZE)
    ends = torch.tensor([0, 1, 128, 129], device="cuda", dtype=torch.int32)
    output = torch.empty(capacity, n, device="cuda", dtype=torch.bfloat16)

    def invoke():
        with mk_alignment_scope(alignment):
            m_grouped_fp8_gemm_nt_contiguous(
                (aq, scales), (w, ws), output, ends, use_psum_layout=True
            )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()
    for bounds, allocated_end in (([0, 1, 128, 129], 256), ([0] * 4, 0)):
        ends.copy_(torch.tensor(bounds, device="cuda", dtype=torch.int32))
        output.fill_(91)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.all(output[allocated_end:] == 91)
        if allocated_end:
            assert torch.all(output[[0, 128]] != 91)


def run_single_case(m, n, k, topk, num_experts, block_size, *, provide_a1_scale=True):
    """Run one (M,N,K) configuration on a single GPU and assert DeepGEMM ==
    Triton baseline within tolerance.
    """
    tokens_bf16 = (
        torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        .clamp_min_(-1)
        .clamp_max_(1)
    )
    a1_scale = None
    if provide_a1_scale:
        _, a1_scale = per_token_group_quant_fp8(tokens_bf16, block_size[1])

    # expert weight tensors
    w1, w2, w1_s, w2_s = make_block_quant_fp8_weights(num_experts, n, k, block_size)

    router_logits = torch.randn(m, num_experts, device="cuda", dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=w1_s,
        w2_scale=w2_s,
        a1_scale=a1_scale,
        block_shape=block_size,
    )
    moe_config = make_dummy_moe_config()

    deep_gemm_experts = mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts=TritonOrDeepGemmExperts(
            moe_config=moe_config,
            quant_config=quant_config,
        ),
    )

    # triton reference
    out_triton = fused_experts(
        hidden_states=tokens_bf16,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_config=quant_config,
    )

    # DeepGemm
    out_deepgemm = deep_gemm_experts.apply(
        hidden_states=tokens_bf16,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_num_experts=num_experts,
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=False,
        expert_map=None,
    )
    diff = calc_diff(out_deepgemm, out_triton)
    assert diff < 0.001, f"Diff exceeded 1%: {diff}"


def test_deepgemm_deferred_input_quant(workspace_init):
    from unittest.mock import patch

    import vllm.model_executor.layers.fused_moe.deep_gemm_utils as dg
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

    if not (
        current_platform.is_device_capability_family(100) and is_deep_gemm_e8m0_used()
    ):
        pytest.skip("Requires SM10.x with DeepGEMM E8M0")

    torch.manual_seed(0)
    with patch.object(dg, "ep_scatter", wraps=dg.ep_scatter) as scatter:
        run_single_case(128, 1024, 512, 2, 8, BLOCK_SIZE, provide_a1_scale=False)

    scatter.assert_called_once()
    kwargs = scatter.call_args.kwargs
    assert kwargs["recv_x"].dtype == torch.bfloat16
    assert kwargs["recv_x_scale"] is None
    assert kwargs["pack_fp32_ue8m0"]


@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_triton_fallback_workspace(disable_deepgemm_ue8m0, workspace_init):
    # The gated w1 width is 1024, but w2's width of 512 selects Triton.
    # DeepGEMM's FP8 scratch is too small for the BF16 activation.
    torch.manual_seed(0)
    run_single_case(1025, 512, 512, 2, 16, BLOCK_SIZE)


# Note: N <= 512 will disable the deepgemm path due to performance issues.
MNKs = [
    (1024, 768, 128),
    (2048, 768, 512),
    (512, 1024, 1024),
    (4096, 4096, 1024),
]

TOPKS = [2, 6]
NUM_EXPERTS = [32]


@pytest.mark.parametrize(("m", "n", "k"), MNKs)
@pytest.mark.parametrize("topk", TOPKS)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_vs_triton(m, n, k, topk, num_experts, monkeypatch, workspace_init):
    with monkeypatch.context() as mp:
        mp.setenv("VLLM_USE_DEEP_GEMM", "1")

        _DeepGemmExperts = importlib.import_module(
            "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe"
        ).DeepGemmExperts

        call_counter = {"cnt": 0}

        orig_fn = _DeepGemmExperts.apply

        def _spy_apply(*args, **kwargs):
            call_counter["cnt"] += 1
            return orig_fn(*args, **kwargs)

        monkeypatch.setattr(_DeepGemmExperts, "apply", _spy_apply)
        if topk > num_experts:
            pytest.skip(f"topk={topk} > num_experts={num_experts}")

        run_single_case(
            m=m,
            n=n,
            k=k,
            topk=topk,
            num_experts=num_experts,
            block_size=BLOCK_SIZE,
        )

        # ensure that the DeepGEMM path was indeed taken.
        assert call_counter["cnt"] == 1, (
            f"DeepGEMM path was not executed during the test. "
            f"Call counter: {call_counter['cnt']}"
        )


# ---------------------------------------------------------------------------
# FP4 weight tests (DeepGEMM m_grouped_fp8_fp4_gemm_nt_contiguous)
# ---------------------------------------------------------------------------


def make_mxfp4_weights(
    e: int,
    n: int,
    k: int,
):
    """Generate (w1, w2) expert weights in MXFP4 packed format with float32 scales,
    plus BF16 reference weights for validation.

      w1 shape: (E, 2N, K//2) uint8    — packed FP4
      w2 shape: (E, K, N//2)  uint8    — packed FP4
      w1_s shape: (E, 2N, K//32) float32  — per-row block-32 scales
      w2_s shape: (E, K, N//32)  float32  — per-row block-32 scales
      w1_bf16: (E, 2N, K)   — original BF16 for reference
      w2_bf16: (E, K, N)    — original BF16 for reference
    """
    from deep_gemm.utils.math import per_token_cast_to_fp4

    dtype = torch.bfloat16
    gran_k = 32  # MXFP4 block size

    # bf16 reference weights — scale by 1/sqrt(dim) for numerical stability
    w1_bf16 = torch.randn(e, 2 * n, k, device="cuda", dtype=dtype) * (k**-0.5)
    w2_bf16 = torch.randn(e, k, n, device="cuda", dtype=dtype) * (n**-0.5)

    # Quantize per-expert to FP4
    w1 = torch.empty(e, 2 * n, k // 2, device="cuda", dtype=torch.uint8)
    w2 = torch.empty(e, k, n // 2, device="cuda", dtype=torch.uint8)
    w1_s = torch.empty(
        e, 2 * n, math.ceil(k / gran_k), device="cuda", dtype=torch.float32
    )
    w2_s = torch.empty(e, k, math.ceil(n / gran_k), device="cuda", dtype=torch.float32)

    for i in range(e):
        w1[i], w1_s[i] = per_token_cast_to_fp4(
            w1_bf16[i].float(), use_ue8m0=True, gran_k=gran_k
        )
        w2[i], w2_s[i] = per_token_cast_to_fp4(
            w2_bf16[i].float(), use_ue8m0=True, gran_k=gran_k
        )

    return w1, w2, w1_s, w2_s, w1_bf16, w2_bf16


def _fp4_supported() -> bool:
    from vllm.platforms import current_platform

    return is_deep_gemm_supported() and (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    )


def _bf16_moe_reference(x, w1, w2, topk_weights, topk_ids):
    """BF16 token-loop MoE reference for correctness testing."""
    import torch.nn.functional as F

    num_tokens, hidden_size = x.shape
    intermediate = w1.shape[1] // 2
    top_k = topk_ids.shape[1]

    output = torch.zeros(num_tokens, hidden_size, dtype=torch.float32, device=x.device)
    for t in range(num_tokens):
        for kk in range(top_k):
            e = topk_ids[t, kk].item()
            w = topk_weights[t, kk].item()
            fc1 = x[t : t + 1].float() @ w1[e].float().T
            linear = fc1[:, :intermediate]
            gate = fc1[:, intermediate:]
            act = F.silu(gate) * linear
            fc2 = act @ w2[e].float().T
            output[t] += w * fc2[0]
    return output.to(torch.bfloat16)


def run_single_fp4_case(m, n, k, topk, num_experts):
    """Run one (M,N,K) configuration with FP4 weights on DeepGEMM and assert
    DeepGEMM FP4 == BF16 reference within tolerance.
    """
    tokens_bf16 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * (k**-0.5)

    # FP4 expert weight tensors + BF16 originals for reference
    w1, w2, w1_s, w2_s, w1_bf16, w2_bf16 = make_mxfp4_weights(num_experts, n, k)

    router_logits = torch.randn(m, num_experts, device="cuda", dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
    )
    from vllm.platforms import current_platform

    _fp8_dtype = current_platform.fp8_dtype()
    _block_shape = GroupShape(128, 128)
    quant_config = FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
        _a2=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_s, None, None, None),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_s, None, None, None),
    )
    moe_config = make_dummy_moe_config()

    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmFP4Experts,
    )

    deep_gemm_fp4_experts = mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts=DeepGemmFP4Experts(
            moe_config=moe_config,
            quant_config=quant_config,
        ),
    )

    # DeepGEMM FP4 path
    out_deepgemm_fp4 = deep_gemm_fp4_experts.apply(
        hidden_states=tokens_bf16,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_num_experts=num_experts,
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=False,
        expert_map=None,
    )

    # BF16 reference using the same original weights
    out_ref = _bf16_moe_reference(tokens_bf16, w1_bf16, w2_bf16, topk_weights, topk_ids)

    # FP4 vs BF16 reference: quantization error from FP4 weights + FP8 activations
    diff = calc_diff(out_deepgemm_fp4, out_ref)
    assert diff < 0.05, f"FP4 diff exceeded 5%: {diff}"


# DeepSeek V4 dims: H=4096, I=2048, so N=2*I=4096, K=H=4096.
# FP4 quantization with block_k=32 needs large K for good accuracy.
FP4_MNKs = [
    (128, 4096, 4096),  # DeepSeek V4 shape
    (256, 2048, 2048),  # Half-size variant
    (128, 384, 3584),  # Kimi-K3 TP8 latent-MoE shape
]

FP4_TOPKS = [2]
FP4_NUM_EXPERTS = [8]


@pytest.mark.parametrize(("m", "n", "k"), FP4_MNKs)
@pytest.mark.parametrize("topk", FP4_TOPKS)
@pytest.mark.parametrize("num_experts", FP4_NUM_EXPERTS)
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_fp4_vs_triton(
    m, n, k, topk, num_experts, monkeypatch, workspace_init
):
    pytest.importorskip("deep_gemm.utils.math")
    with monkeypatch.context() as mp:
        mp.setenv("VLLM_USE_DEEP_GEMM", "1")

        _DeepGemmFP4Experts = importlib.import_module(
            "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe"
        ).DeepGemmFP4Experts

        call_counter = {"cnt": 0}

        orig_fn = _DeepGemmFP4Experts.apply

        def _spy_apply(*args, **kwargs):
            call_counter["cnt"] += 1
            return orig_fn(*args, **kwargs)

        monkeypatch.setattr(_DeepGemmFP4Experts, "apply", _spy_apply)
        if topk > num_experts:
            pytest.skip(f"topk={topk} > num_experts={num_experts}")

        run_single_fp4_case(
            m=m,
            n=n,
            k=k,
            topk=topk,
            num_experts=num_experts,
        )

        # ensure that the DeepGEMM FP4 path was indeed taken.
        assert call_counter["cnt"] == 1, (
            f"DeepGEMM FP4 path was not executed during the test. "
            f"Call counter: {call_counter['cnt']}"
        )


@pytest.mark.parametrize(
    "strict,override",
    [
        pytest.param(False, False, id="default"),
        pytest.param(True, False, id="strict_checkpoint_activation"),
        pytest.param(True, True, id="strict_block_fp8_override"),
    ],
)
def test_compressed_tensors_mxfp4_uses_deepgemm_weight_format(
    default_vllm_config, monkeypatch, strict, override
):
    """An explicit DeepGEMM choice uses block FP8 when strictness allows it."""
    from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        ExpertMapManager,
    )
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmFP4Experts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_mxfp4 import (  # noqa: E501
        CompressedTensorsW4A4Mxfp4MoEMethod,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    reject = strict and not override
    if not reject and not _fp4_supported():
        pytest.skip("Requires DeepGEMM FP4 kernels")
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))

    weights = {
        "num_bits": 4,
        "type": "float",
        "strategy": "group",
        "group_size": 32,
        "symmetric": True,
        "dynamic": False,
    }
    activations = {
        "num_bits": 4,
        "type": "float",
        "strategy": "group",
        "group_size": 32,
        "symmetric": True,
        "dynamic": True,
    }
    quant_config = CompressedTensorsConfig.from_config(
        {
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": [r"re:.*experts\.\d+\.w\d+$"],
                    "weights": weights,
                    "input_activations": activations,
                }
            },
        }
    )
    layer_name = "model.layers.0.ffn.experts"
    if override:
        quant_config.online_quantization_config = OnlineQuantizationConfig(
            QuantizationConfigArgs(
                targets={layer_name: QuantSpec(activation="fp8_per_block_dynamic")}
            )
        )
    moe_config = make_dummy_moe_config(
        num_experts=2,
        hidden_dim=128,
        intermediate_size=128,
    )
    moe_config.moe_backend = "deep_gemm"
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=moe_config.max_num_tokens,
        top_k=moe_config.experts_per_token,
        global_num_experts=moe_config.num_experts,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=moe_config.moe_parallel_config,
        placement_strategy="linear",
        enable_eplb=False,
    )

    outcome = (
        pytest.raises(
            ValueError, match="moe_backend='deep_gemm' does not support activation="
        )
        if reject
        else nullcontext()
    )
    with torch.device("cpu" if reject else "cuda"):
        with outcome:
            layer = RoutedExperts(
                layer_name,
                torch.bfloat16,
                moe_config,
                quant_config,
                expert_map_manager,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
            )
        if reject:
            return
        method = layer.quant_method
        assert isinstance(method, CompressedTensorsW4A4Mxfp4MoEMethod)
        assert method.mxfp4_backend is Mxfp4MoeBackend.DEEPGEMM_MXFP4

        with torch.no_grad():
            layer.w13_weight_packed.zero_()
            layer.w2_weight_packed.zero_()
            layer.w13_weight_scale.fill_(127)
            layer.w2_weight_scale.fill_(127)

        expected = convert_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=Mxfp4MoeBackend.DEEPGEMM_MXFP4,
            experts_cls=DeepGemmFP4Experts,
            layer=layer,
            w13_weight=layer.w13_weight_packed,
            w2_weight=layer.w2_weight_packed,
            w13_weight_scale=layer.w13_weight_scale,
            w2_weight_scale=layer.w2_weight_scale,
        )

        method.process_weights_after_loading(layer)

    assert method.moe_kernel is not None and isinstance(
        method.moe_kernel.fused_experts, DeepGemmFP4Experts
    )
    assert method.moe_quant_config is not None
    assert method.moe_quant_config.quant_dtype == torch.float8_e4m3fn
    assert method.moe_quant_config.block_shape == BLOCK_SIZE
    torch.testing.assert_close(layer.w13_weight_scale, expected[2], rtol=0, atol=0)
    torch.testing.assert_close(layer.w2_weight_scale, expected[3], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# FP4 padded-decode tests (DeepEP v2 decode/cudagraph path)
# ---------------------------------------------------------------------------
#
# In its cudagraph/decode dispatch DeepEP v2 hands DeepGemmFP4Experts a
# worst-case-sized recv buffer with no exact per-expert counts, so the permuted
# activation buffer is padded far beyond the real tokens and the grouped GEMM
# has to rely on the `-1` m_indices convention to keep that padding out of the
# result. The standalone (non-EP) harness never produces that metadata, so
# these tests drive the kernel with a crafted decode-style carrier.


def _fp4_decode_supported() -> bool:
    from vllm.platforms import current_platform

    # SM100 is the only SM the nvfp4 grouped GEMM runs on in practice.
    return _fp4_supported() and current_platform.is_device_capability_family(100)


def _make_decode_meta(m: int, device: torch.device) -> mk.ExpertTokensMetadata:
    """A DeepEP v2 cudagraph/decode carrier.

    Exact per-expert counts are not synced in that mode, so both
    expert_num_tokens fields are None and M_sum falls back to the worst-case
    bound — which is what makes the padding this suite poisons appear.
    psum_recv_per_rank is unread by the DeepGEMM path but is populated here to
    match what the real dispatch emits.
    """
    return mk.ExpertTokensMetadata(
        expert_num_tokens=None,
        expert_num_tokens_cpu=None,
        psum_recv_per_rank=torch.tensor([m], dtype=torch.int32, device=device),
    )


def _build_fp4_kernel(m, n, k, topk, num_experts):
    """Build a DeepGemmFP4Experts kernel plus quantized-ready inputs."""
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmFP4Experts,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
    from vllm.platforms import current_platform

    tokens_bf16 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * (k**-0.5)
    w1, w2, w1_s, w2_s, w1_bf16, w2_bf16 = make_mxfp4_weights(num_experts, n, k)

    router_logits = torch.randn(m, num_experts, device="cuda", dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    _fp8_dtype = current_platform.fp8_dtype()
    _block_shape = GroupShape(128, 128)
    quant_config = FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
        _a2=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_s, None, None, None),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_s, None, None, None),
    )
    moe_config = make_dummy_moe_config()
    kernel = mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts=DeepGemmFP4Experts(
            moe_config=moe_config,
            quant_config=quant_config,
        ),
    )
    return kernel, tokens_bf16, topk_weights, topk_ids, (w1, w2), (w1_bf16, w2_bf16)


def _force_decode_meta(mp, kernel, m):
    """Make prepare() hand back a DeepEP v2 decode-style carrier.

    The standalone (non-EP) prepare/finalize always syncs exact per-expert
    counts, so the worst-case padded sizing never appears and has to be
    injected. Patching the prepare result is the smallest seam that produces it
    while leaving the production apply path -- shape derivation, buffer
    allocation, finalize -- running exactly as it does in deployment.
    """
    pf = kernel.prepare_finalize
    assert not pf.supports_async(), "async prepare would bypass this patch"
    orig_prepare = pf.prepare

    def prepare_with_decode_meta(*args, **kwargs):
        a1q, a1q_scale, _real_meta, tk_ids, tk_w = orig_prepare(*args, **kwargs)
        return a1q, a1q_scale, _make_decode_meta(m, a1q.device), tk_ids, tk_w

    mp.setattr(pf, "prepare", prepare_with_decode_meta)


def _fill_workspace_arena(byte: int) -> None:
    """Byte-fill every allocated workspace buffer.

    The modular kernel carves its workspaces out of this arena and does not
    zero them, so whatever is left here is exactly what a padding row the
    scatter never writes will contain at kernel time. 0xFF is a NaN bit pattern
    in every float dtype the workspaces can take (bf16/fp16/fp32/fp8-e4m3), so
    it poisons without the test having to know the workspace dtype.

    Reaches into the manager's buffer list because poisoning uninitialized
    memory is inherently white-box; there is no public accessor.
    """
    for ws in current_workspace_manager()._current_workspaces:
        if ws is not None:
            ws.fill_(byte)


@pytest.mark.parametrize(("m", "n", "k"), [(128, 4096, 4096)])
@pytest.mark.parametrize("topk", FP4_TOPKS)
@pytest.mark.parametrize("num_experts", FP4_NUM_EXPERTS)
@pytest.mark.skipif(
    not _fp4_decode_supported(), reason="Requires SM100 deep_gemm kernels"
)
def test_deepgemm_fp4_padded_decode_padding_robust(
    m, n, k, topk, num_experts, monkeypatch, workspace_init
):
    """Output must be unaffected by garbage in the padding rows.

    In decode mode the permuted activation buffer is sized to the worst-case
    M_sum and only the real-token prefix of each expert slot is written by the
    scatter; the alignment gaps and worst-case tail are left uninitialized.
    Keeping them out of the result rests entirely on the `-1` m_indices
    convention (pre-filled by deepgemm_moe_permute, left untouched by
    ep_scatter) plus the unpermute reading only real rows back. Poisoning the
    workspace arena with NaN reproduces that condition deterministically, and
    the reduced output must stay finite and match the zero-padding run
    bit-for-bit.
    """
    pytest.importorskip("deep_gemm.utils.math")
    with monkeypatch.context() as mp:
        mp.setenv("VLLM_USE_DEEP_GEMM", "1")

        kernel, tokens, tw, ti, (w1, w2), _ = _build_fp4_kernel(
            m, n, k, topk, num_experts
        )
        _force_decode_meta(mp, kernel, m)

        def run():
            return kernel.apply(
                hidden_states=tokens,
                w1=w1,
                w2=w2,
                topk_weights=tw,
                topk_ids=ti,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
            ).clone()

        run()  # size the arena so the fills below are not dropped by a resize
        lock_workspace()  # a resize now raises rather than silently un-poisoning
        try:
            _fill_workspace_arena(0x00)
            out_clean = run()
            _fill_workspace_arena(0xFF)
            out_poison = run()
        finally:
            unlock_workspace()

        assert torch.isfinite(out_poison).all(), "padding garbage leaked into output"
        torch.testing.assert_close(out_poison, out_clean, rtol=0, atol=0)


@pytest.mark.parametrize("num_rows", [3, 8193])
@pytest.mark.parametrize("with_expert_map", [False, True])
def test_expanded_preparation_masks_padding_and_builds_live_expert_bounds(
    num_rows, with_expert_map
):
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        prepare_expanded_deepgemm_input,
    )

    torch.manual_seed(42)
    # Offset, strided inputs exercise the last partial tile and pointer arithmetic.
    ids = torch.randint(-1, 48, (num_rows + 1, 2), device="cuda")[1:, :1]
    scales = torch.rand((num_rows + 1, 320), device="cuda")[1:, ::2]
    counts = torch.arange(48, device="cuda", dtype=torch.int64) % 7
    counts[::3] = 0
    expert_map = (
        torch.arange(48, device="cuda", dtype=torch.int32).flip(0)
        if with_expert_map
        else None
    )
    mapped = ids[:, 0] if expert_map is None else expert_map[ids[:, 0].clamp_min(0)]
    expected_ids = torch.where(ids[:, 0] >= 0, mapped, -1).to(torch.int32)
    scales[ids[:, 0] < 0] = float("nan")
    expected_scales = torch.where((expected_ids >= 0)[:, None], scales, 1)
    padded = (counts + 127) // 128 * 128
    expected_ends = (padded.cumsum(0) - padded + counts).to(torch.int32)

    actual_scales, actual_ids, actual_ends = prepare_expanded_deepgemm_input(
        ids, scales, counts, expert_map, 128
    )
    torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(actual_scales, expected_scales, rtol=0, atol=0)
    torch.testing.assert_close(actual_ends, expected_ends, rtol=0, atol=0)


def test_expanded_preparation_uses_64_bit_id_row_offsets():
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        prepare_expanded_deepgemm_input,
    )

    ids = torch.empty_strided((3, 1), (1 << 30, 1), device="cuda", dtype=torch.int64)
    ids[:, 0].copy_(torch.arange(3, device="cuda"))
    scales = torch.ones((3, 40), device="cuda")
    counts = torch.zeros(48, device="cuda", dtype=torch.int32)
    counts[:3] = 1
    _, actual_ids, _ = prepare_expanded_deepgemm_input(ids, scales, counts, None, 128)
    torch.testing.assert_close(
        actual_ids, torch.arange(3, device="cuda", dtype=torch.int32), rtol=0, atol=0
    )
