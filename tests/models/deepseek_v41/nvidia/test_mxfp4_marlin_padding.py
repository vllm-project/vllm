# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's MXFP4 routed experts on Marlin with the SM80 padding: the
288 intermediate columns per rank at TP8, zero-padded to 320, give the same
routed outputs as Marlin's stock padding to 384 up to GEMM2's FP32
summation order."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="needs an SM80-or-newer CUDA GPU",
)


def test_marlin_mxfp4_moe_padding_320_matches_384():
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        _fused_marlin_moe,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        prepare_moe_mxfp4_layer_for_marlin,
    )
    from vllm.scalar_type import scalar_types

    device = "cuda"
    torch.manual_seed(0)
    experts, hidden, intermediate, rows, top_k = 32, 1024, 288, 8, 6
    gate_up = torch.randint(0, 256, (experts, 2, intermediate, hidden // 2)).byte()
    gate_up_scale = torch.randint(118, 124, (experts, 2, intermediate, hidden // 32))
    down = torch.randint(0, 256, (experts, hidden, intermediate // 2)).byte()
    down_scale = torch.randint(118, 124, (experts, hidden, intermediate // 32))

    def padded(n: int):
        """Marlin's weights with the gate, up and down zero-padded to n."""
        w13 = torch.zeros(experts, 2, n, hidden // 2, dtype=torch.uint8)
        w13[:, :, :intermediate] = gate_up
        s13 = torch.zeros(experts, 2, n, hidden // 32, dtype=torch.uint8)
        s13[:, :, :intermediate] = gate_up_scale
        w2 = torch.zeros(experts, hidden, n // 2, dtype=torch.uint8)
        w2[..., : intermediate // 2] = down
        s2 = torch.zeros(experts, hidden, n // 32, dtype=torch.uint8)
        s2[..., : intermediate // 32] = down_scale
        return prepare_moe_mxfp4_layer_for_marlin(
            SimpleNamespace(params_dtype=torch.bfloat16),
            w13.view(experts, 2 * n, hidden // 2).to(device),
            w2.to(device),
            s13.view(experts, 2 * n, hidden // 32).to(device),
            s2.to(device),
            None,
            None,
        )[:4]

    x = torch.randn(rows, hidden, device=device).bfloat16()
    scores = torch.randn(rows, experts, device=device).softmax(dim=-1)
    weights, ids = scores.topk(top_k, dim=-1)
    ids = ids.int()
    sorted_ids, expert_ids, num_padded = moe_align_block_size(ids, 8, experts, None)

    def routed(n: int) -> torch.Tensor:
        """The weighted expert outputs `[rows * 6, hidden]` at padding n."""
        w13, w2, s13, s2 = padded(n)
        return _fused_marlin_moe(
            x, w13, w2, None, None, s13, s2, weights, top_k,
            scalar_types.float4_e2m1f, False, None, 8,
            sorted_ids, expert_ids, num_padded,
            activation=MoEActivation.SILU,
            activation_config=ApplyMoEActivationConfig(clamp_limit=10.0),
            topk_ids=ids,
        ).float()  # fmt: skip

    narrow, stock = routed(320), routed(384)
    assert (narrow - stock).norm() <= 1e-2 * stock.norm()


requires_split_routes = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not any(current_platform.is_device_capability(sm) for sm in (80, 90)),
    reason="the split routes kernel is built for SM80 and SM90",
)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("case", ["small", "hot", "mixed", "empty"])
@requires_split_routes
def test_marlin_split_routes_preserves_indices_and_padding(dtype, case):
    """Each valid route occurs once, in order within its expert. Invalid
    routes are ignored, and Marlin's sentinel comes after all valid rows."""
    if case == "small":
        source = [0, 383, 5, 5, 200, 1]
    elif case == "hot":
        source = [383] * (4096 * 6)
    elif case == "empty":
        source = [-1, 384] * 3
    else:
        # Both sides of the 16-row cutoff, with and without full tiles.
        counts = [0, 1, 15, 16, 17, 63, 64, 65, 80, 81, 128, 129]
        source = [e for e, count in enumerate(counts) for _ in range(count)]
        source.extend([-1, 384, (2**32 + 3) if dtype == torch.int64 else -2])
        source.extend([383] * (-len(source) % 6))
        perm = torch.randperm(len(source), generator=torch.Generator().manual_seed(0))
        source = [source[i] for i in perm.tolist()]

    topk_ids = torch.tensor(source, device="cuda", dtype=dtype).view(-1, 6)
    ids, labels, padded = torch.ops._C.dsv41_sm80_routes(topk_ids)
    assert ids.dtype == labels.dtype == padded.dtype == torch.int32
    expected = [[] for _ in range(384)]
    for i, e in enumerate(source):
        if 0 <= e < 384:
            expected[e].append(i)

    for size, routes, experts, count in (
        (64, ids[: -16 * 384], labels[:-384], padded[0]),
        (16, ids[-16 * 384 :], labels[-384:], padded[1]),
    ):
        rows, blocks = [], []
        for e, indices in enumerate(expected):
            for start in range(0, len(indices), 64):
                block = indices[start : start + 64]
                if (len(block) <= 16) == (size == 16):
                    blocks.append(e)
                    rows.extend(block + [len(source)] * (size - len(block)))
        assert count.item() == len(rows)
        assert routes[: len(rows)].tolist() == rows
        assert experts[: len(blocks)].tolist() == blocks


@requires_split_routes
def test_marlin_split_routes_rejects_invalid_layout():
    split = torch.ops._C.dsv41_sm80_routes
    for shape in ((0, 6), (4097, 6), (1, 5), (6,)):
        with pytest.raises(RuntimeError, match="contiguous CUDA topk_ids"):
            split(torch.empty(shape, device="cuda", dtype=torch.int32))
    with pytest.raises(RuntimeError, match="contiguous CUDA topk_ids"):
        split(torch.empty(6, 8, device="cuda", dtype=torch.int64).T)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        split(torch.empty(1, 6, device="cuda", dtype=torch.float32))


@requires_split_routes
@pytest.mark.parametrize("uniform", [False, True])
def test_marlin_split_routes_matches_stock_mxfp4(uniform):
    """Compare each route and the final weighted sum against stock Marlin,
    including MXFP8 rounding of the inputs to both GEMMs."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
    from vllm.models.deepseek_v41.nvidia.quantization import DeferringMarlinExperts
    from vllm.models.deepseek_v41.nvidia.sm80_prefill import layer_scope

    torch.manual_seed(0)
    m, hidden, n, e, top_k = 4096, 5120, 320, 384, 6
    cfg = FusedMoEConfig(
        num_experts=e,
        num_logical_experts=e,
        num_local_experts=e,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=n,
        activation=MoEActivation.SILU,
        device="cuda",
        in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        swiglu_limit=10.0,
        qat_activation_key=kMxfp8Dynamic,
    )

    def packed(width, depth):
        # Every nibble is a valid E2M1 value. Generate directly in Marlin
        # layout so no unpacked copy of the 384 experts is needed.
        w = torch.randint(
            0, 256, (e, depth // 16, width * 8), device="cuda", dtype=torch.uint8
        )
        s = torch.randint(
            117, 121, (e, depth // 32, width), device="cuda", dtype=torch.uint8
        )
        return w.view(torch.int32), s.view(torch.float8_e8m0fnu)

    w1, s1 = packed(2 * n, hidden)
    w2, s2 = packed(hidden, n)
    quant = mxfp4_w4a16_moe_quant_config(s1, s2)
    stock = MarlinExperts(cfg, quant)
    split = DeferringMarlinExperts(cfg, quant)
    x = torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda")
    weights, ids = torch.rand(m, e, device="cuda").topk(top_k)
    weights = weights.softmax(dim=-1)
    ids = ids.int()
    if uniform:
        # Exactly 64 routes per expert, so the small schedule is empty.
        ids.copy_(torch.arange(m * top_k, device="cuda").view(m, top_k) % e)
    middle = x.new_empty((m * top_k, n))
    routes = x.new_empty((m * top_k, hidden))
    ref, out = torch.empty_like(x), torch.empty_like(x)
    args = (
        x,
        w1,
        w2,
        weights,
        ids,
        cfg.activation,
        e,
        None,
        None,
        None,
        middle,
        routes,
        None,
        False,
    )
    stock.apply(ref, *args)
    sample = routes[:, ::64].clone()
    for buf in (middle, routes, out):
        buf.fill_(float("nan"))
    if uniform:
        with layer_scope(frozenset({"marlin"}), 2):
            assert split.apply(out, *args) is None
    else:
        assert split._try_split_routes(
            out, x, w1, w2, weights, ids, cfg.activation, middle, routes
        )
    # The changed tile sizes can change FP32 reduction order.
    for got, expected in ((routes[:, ::64], sample), (out, ref)):
        error = got.float() - expected.float()
        assert error.norm() <= 0.005 * expected.float().norm()
        assert error.abs().amax() <= 0.02 * expected.abs().amax()
    if not uniform:
        # The caller reuses both workspaces. A skipped route must never
        # leak the previous GEMM's values into the final sum.
        ids[0, ::2] = -1
        ids[0, 1::2] = e
        routes.fill_(float("nan"))
        assert split._try_split_routes(
            out, x, w1, w2, weights, ids, cfg.activation, middle, routes
        )
        assert (out[0] == 0).all()
