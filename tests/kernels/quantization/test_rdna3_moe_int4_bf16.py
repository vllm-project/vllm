# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the RDNA3.5 (gfx1151) int4 MoE WMMA GEMM and the
`rdna3_int4_bf16` experts.

`moe_w4a16_prefill_rdna3` computes what the Triton `fused_moe_kernel_gptq_awq`
(int4_w4a16) computes, on the same weight tensors and the same
`moe_align_block_size` routing (64-row blocks). Each GEMM is checked against
an fp32 torch reference and against the Triton kernel; `Rdna3Int4Bf16Experts`
is checked against `TritonWNA16Experts` through `apply()`.

The shapes cover every kernel build the host heuristic selects: one, two and
three sorted blocks per workgroup (`MB`), with and without the unscaled-weight
path (`SACC`, bf16 with a group that is a multiple of 64), and a K that is not
a multiple of the 64-wide K step.

Run `pytest tests/kernels/quantization/test_rdna3_moe_int4_bf16.py`.
"""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl

if not current_platform.is_rocm():
    pytest.skip("RDNA3.5 int4 MoE WMMA kernel is ROCm-only", allow_module_level=True)

from tests.kernels.moe.utils import make_dummy_moe_config  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    int4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.rdna3_int4_bf16_moe import (  # noqa: E402, E501
    RDNA3_INT4_BF16_BLOCK_M,
    RDNA3_INT4_BF16_MIN_TOKENS,
    Rdna3Int4Bf16Experts,
    rdna3_int4_bf16_moe_kernel_available,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (  # noqa: E402
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.fused_moe import (  # noqa: E402
    invoke_fused_moe_wna16_triton_kernel,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)

pytestmark = pytest.mark.skipif(
    not rdna3_int4_bf16_moe_kernel_available(),
    reason="Requires a gfx1151 GPU and the moe_w4a16_prefill_rdna3 op",
)

device = "cuda"
BM = RDNA3_INT4_BF16_BLOCK_M

# (E, K, N, top_k, group): one GEMM, x [M, K] -> out [M * top_k, N].
SHAPES = [
    pytest.param(512, 2560, 1280, 10, 128, id="flash-next-gate-up"),
    pytest.param(512, 640, 2560, 10, 128, id="flash-next-down"),
    pytest.param(256, 2048, 1024, 8, 128, id="qwen3.6-gate-up"),
    pytest.param(64, 512, 256, 4, 32, id="small-g32"),
    pytest.param(32, 256, 192, 2, 64, id="small-g64-n192"),
    # Few experts, so large batches average 2.75 or more sorted blocks per
    # expert: bf16 runs three blocks per workgroup (MB = 3) from M = 1024.
    pytest.param(8, 256, 256, 2, 64, id="mb3-g64"),
    # K % 64 == 32: the last K step of every build is half a step.
    pytest.param(16, 288, 128, 2, 32, id="k-tail-g32"),
    pytest.param(16, 96, 128, 2, 32, id="k-tail-two-steps"),
]


def _make_weights(E, N, K, group, dtype, with_zp, gen):
    """TritonWNA16Experts tensors for [E, N, K] uint4 weights, and their fp32
    dequantization."""
    codes = torch.randint(
        0, 16, (E, N, K), dtype=torch.uint8, device=device, generator=gen
    )
    scale = torch.rand((E, N, K // group), device=device, generator=gen)
    scale = (scale * 0.02 + 0.005).to(dtype)
    if with_zp:
        zp = torch.randint(
            0, 16, (E, N, K // group), dtype=torch.uint8, device=device, generator=gen
        )
        packed_zp = zp[:, 0::2] | (zp[:, 1::2] << 4)
    else:
        zp = torch.full((E, N, K // group), 8, dtype=torch.uint8, device=device)
        packed_zp = None
    deq = (codes.float() - zp.repeat_interleave(group, -1).float()) * (
        scale.float().repeat_interleave(group, -1)
    )
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scale, packed_zp, deq


def _routing(M, E, top_k, gen):
    scores = torch.rand(M, E, device=device, generator=gen)
    ids = torch.argsort(scores, dim=-1)[:, :top_k].to(torch.int32)
    wts = torch.softmax(torch.randn(M, top_k, device=device, generator=gen), dim=-1)
    return ids, wts


def _reference(x, deq, ids, wts, top_k, mul, local=None):
    """out[t] = x[t // top_k] @ W_{ids[t]}^T (* wts[t]); rows routed to
    experts of other ranks are 0."""
    flat = ids.flatten().long()
    a = x.float()[torch.arange(flat.numel(), device=device) // top_k]
    out = torch.empty(flat.numel(), deq.size(1), device=device)
    for e in flat.unique().tolist():
        rows = (flat == e).nonzero().flatten()
        out[rows] = a[rows] @ deq[e].T
    if mul:
        out = out * wts.flatten()[:, None]
    if local is not None:
        out[~local[flat]] = 0
    return out


def _rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _run(x, w, ids, wts, top_k, mul, expert_map=None, num_experts=None):
    B, S, Z, _ = w
    E = num_experts or B.size(0)
    s, e, n = moe_align_block_size(ids, BM, E, expert_map)
    out = torch.full(
        (ids.numel(), B.size(1)), float("nan"), device=device, dtype=x.dtype
    )
    ops.moe_w4a16_prefill_rdna3(
        out, x, B, S, Z, wts if mul else None, s, e, n, ids.numel(), top_k, mul
    )
    return out, (s, e, n)


# ------------------------------------------------------------- the GEMM op


@pytest.mark.parametrize("E,K,N,top_k,group", SHAPES)
@pytest.mark.parametrize("M", [16, 333, 1024, 4096])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_zp", [True, False])
def test_matches_reference(E, K, N, top_k, group, M, dtype, with_zp):
    """Both GEMM forms: gate_up (x row t // top_k) and down (one row per
    pair, routing weights applied)."""
    gen = torch.Generator(device=device).manual_seed(M + E)
    w = _make_weights(E, N, K, group, dtype, with_zp, gen)
    ids, wts = _routing(M, E, top_k, gen)
    x = torch.randn(M, K, device=device, generator=gen).to(dtype)
    out, _ = _run(x, w, ids, wts, top_k, False)
    assert not torch.isnan(out).any()
    assert _rel_err(out, _reference(x, w[3], ids, wts, top_k, False)) < 1e-2

    x2 = torch.randn(M * top_k, K, device=device, generator=gen).to(dtype)
    ids2, wts2 = ids.reshape(-1, 1), wts.reshape(-1, 1)
    out2, _ = _run(x2, w, ids2, wts2, 1, True)
    assert not torch.isnan(out2).any()
    assert _rel_err(out2, _reference(x2, w[3], ids2, wts2, 1, True)) < 1e-2


@pytest.mark.parametrize("E,K,N,top_k,group", SHAPES[:1] + SHAPES[2:3])
@pytest.mark.parametrize("M", [64, 2048])
def test_matches_triton(E, K, N, top_k, group, M):
    """Same aligned routing tensors as the Triton WNA16 kernel."""
    dtype = torch.bfloat16
    gen = torch.Generator(device=device).manual_seed(7)
    w = _make_weights(E, N, K, group, dtype, True, gen)
    ids, wts = _routing(M, E, top_k, gen)
    x = torch.randn(M, K, device=device, generator=gen).to(dtype)
    out, (s, e, n) = _run(x, w, ids, wts, top_k, False)
    out_triton = torch.empty(M, top_k, N, device=device, dtype=dtype)
    invoke_fused_moe_wna16_triton_kernel(
        x, w[0], out_triton, w[1], w[2], None, s, e, n, False, top_k,
        {"BLOCK_SIZE_M": BM, "GROUP_SIZE_M": 1, "SPLIT_K": 1},
        tl.bfloat16, False, True, [0, group],
    )  # fmt: skip
    assert _rel_err(out, out_triton.view(-1, N)) < 5e-3


@pytest.mark.parametrize(
    "E,K,N,top_k,group,dtype",
    [
        pytest.param(64, 512, 256, 4, 32, torch.float16, id="fp16-g32"),
        # Three sorted blocks per workgroup at M = 2048.
        pytest.param(8, 256, 256, 2, 64, torch.bfloat16, id="bf16-mb3"),
    ],
)
@pytest.mark.parametrize("M", [100, 2048])
def test_expert_map(E, K, N, top_k, group, dtype, M):
    """Blocks of experts owned by other ranks (expert_ids == -1) write zeros."""
    gen = torch.Generator(device=device).manual_seed(3)
    local = torch.arange(E, device=device) % 3 != 0
    expert_map = torch.where(local, torch.cumsum(local.int(), 0) - 1, -1).to(
        torch.int32
    )
    w_full = _make_weights(E, N, K, group, dtype, True, gen)
    sel = local.nonzero().flatten()
    w = tuple(t[sel] for t in w_full)
    ids, wts = _routing(M, E, top_k, gen)
    x = torch.randn(M, K, device=device, generator=gen).to(dtype)
    out, _ = _run(x, w, ids, wts, top_k, False, expert_map, num_experts=E)
    ref = _reference(x, w_full[3], ids, wts, top_k, False, local)
    assert torch.all(out[~local[ids.flatten().long()]] == 0)
    assert _rel_err(out, ref) < 1e-2


def test_strided_rows_and_determinism():
    """X with a row stride larger than K; repeated calls are bitwise equal."""
    E, K, N, top_k, group = 512, 2560, 1280, 10, 128
    gen = torch.Generator(device=device).manual_seed(11)
    w = _make_weights(E, N, K, group, torch.bfloat16, True, gen)
    ids, wts = _routing(1024, E, top_k, gen)
    x = torch.randn(1024, K + 64, device=device, generator=gen)
    x = x.to(torch.bfloat16)[:, :K]
    out1, _ = _run(x, w, ids, wts, top_k, False)
    out2, _ = _run(x, w, ids, wts, top_k, False)
    assert torch.equal(out1, out2)
    assert _rel_err(out1, _reference(x, w[3], ids, wts, top_k, False)) < 1e-2


def test_rejects_bad_group_size():
    E, K, N = 8, 384, 128
    gen = torch.Generator(device=device).manual_seed(0)
    B, _, _, _ = _make_weights(E, N, K, 128, torch.float16, False, gen)
    scale = torch.ones(E, N, K // 96, dtype=torch.float16, device=device)  # G = 96
    ids, wts = _routing(64, E, 2, gen)
    x = torch.randn(64, K, device=device, dtype=torch.float16)
    s, e, n = moe_align_block_size(ids, BM, E, None)
    out = torch.empty(ids.numel(), N, device=device, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="power-of-two"):
        ops.moe_w4a16_prefill_rdna3(
            out, x, B, scale, None, None, s, e, n, ids.numel(), 2, False
        )


def _small_call(gen, dtype=torch.float16):
    """Arguments of a valid 64-token call, for the host-check tests."""
    E, K, N, top_k = 8, 128, 128, 2
    B, S, _, _ = _make_weights(E, N, K, 32, dtype, False, gen)
    ids, wts = _routing(64, E, top_k, gen)
    x = torch.randn(64, K, device=device, generator=gen).to(dtype)
    s, e, n = moe_align_block_size(ids, BM, E, None)
    out = torch.empty(ids.numel(), N, device=device, dtype=dtype)
    return [out, x, B, S, None, wts, s, e, n, ids.numel(), top_k, True]


def test_rejects_non_float32_routing_weights():
    """The routing weights are read in place, not converted."""
    args = _small_call(torch.Generator(device=device).manual_seed(0))
    args[5] = args[5].to(torch.float16)
    with pytest.raises(RuntimeError, match="float32"):
        ops.moe_w4a16_prefill_rdna3(*args)


def test_rejects_short_routing_weights():
    args = _small_call(torch.Generator(device=device).manual_seed(0))
    args[5] = args[5][:-1].contiguous()
    with pytest.raises(RuntimeError, match="num_valid_tokens elements"):
        ops.moe_w4a16_prefill_rdna3(*args)


def test_rejects_non_contiguous_routing():
    args = _small_call(torch.Generator(device=device).manual_seed(0))
    args[6] = args[6].repeat_interleave(2)[::2]
    with pytest.raises(RuntimeError, match="routing tensors must be contiguous"):
        ops.moe_w4a16_prefill_rdna3(*args)


def test_rejects_unaligned_x():
    """A view of x that starts 2 bytes into its storage."""
    args = _small_call(torch.Generator(device=device).manual_seed(0))
    x = args[1]
    flat = torch.empty(x.numel() + 1, device=device, dtype=x.dtype)
    flat[1:] = x.flatten()
    args[1] = flat[1:].view_as(x)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ops.moe_w4a16_prefill_rdna3(*args)


def test_rejects_wrong_zero_point_dtype():
    args = _small_call(torch.Generator(device=device).manual_seed(0))
    E, N, half_k = args[2].shape
    args[4] = torch.zeros(E, N // 2, half_k * 2 // 32, device=device, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="w_zp must be a uint8"):
        ops.moe_w4a16_prefill_rdna3(*args)


# ------------------------------------------ through Rdna3Int4Bf16Experts


def _expert_weights(E, K, N, group, gen, gated=True, scale_dtype=torch.bfloat16):
    """w13 [E, 2N, K/2] (N rows when not gated) and w2 [E, K, N/2] with scales
    and zero points."""
    w13 = _make_weights(E, (2 if gated else 1) * N, K, group, scale_dtype, True, gen)
    w2 = _make_weights(E, K, N, group, scale_dtype, True, gen)
    return w13[:3] + w2[:3]


def _experts(cls, E, K, N, top_k, w, num_experts=None, activation=MoEActivation.SILU):
    _, w13_s, w13_zp, _, w2_s, w2_zp = w
    moe_config = make_dummy_moe_config(
        num_experts=num_experts or E,
        num_local_experts=E,
        experts_per_token=top_k,
        hidden_dim=K,
        intermediate_size=N,
        in_dtype=torch.bfloat16,
        activation=activation,
    )
    quant_config = int4_w4a16_moe_quant_config(
        w1_scale=w13_s,
        w2_scale=w2_s,
        w1_zp=w13_zp,
        w2_zp=w2_zp,
        block_shape=[0, K // w13_s.size(2)],
    )
    return cls(moe_config, quant_config)


def _apply(
    experts,
    x,
    w,
    ids,
    wts,
    expert_map=None,
    global_num_experts=-1,
    activation=MoEActivation.SILU,
    apply_router_weight_on_input=False,
):
    w13, w2 = w[0], w[3]
    M, K = x.shape
    ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
        M, w13.size(1), K, ids.size(1), global_num_experts, w13.size(0), None,
        activation,
    )  # fmt: skip
    ws13 = torch.empty(ws13_shape, dtype=x.dtype, device=device)
    ws2 = torch.empty(ws2_shape, dtype=x.dtype, device=device)
    out = torch.zeros(out_shape, dtype=x.dtype, device=device)
    experts.apply(
        out, x, w13, w2, wts, ids, activation, global_num_experts,
        expert_map, None, None, ws13, ws2, None, apply_router_weight_on_input,
    )  # fmt: skip
    return out


@pytest.fixture
def vllm_config():
    with set_current_vllm_config(VllmConfig()):
        yield


def _setup(E, K, N, top_k, group, M, seed=0, **weight_kwargs):
    gen = torch.Generator(device=device).manual_seed(seed)
    w = _expert_weights(E, K, N, group, gen, **weight_kwargs)
    ids, wts = _routing(M, E, top_k, gen)
    x = torch.randn(M, K, device=device, generator=gen).to(torch.bfloat16)
    return x, ids, wts, w


@pytest.mark.parametrize("M", [RDNA3_INT4_BF16_MIN_TOKENS, 333, 1024])
def test_apply_matches_triton(vllm_config, M):
    E, K, N, top_k, group = 64, 512, 256, 4, 64
    x, ids, wts, w = _setup(E, K, N, top_k, group, M)
    out = _apply(_experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w), x, w, ids, wts)
    ref = _apply(_experts(TritonWNA16Experts, E, K, N, top_k, w), x, w, ids, wts)
    assert _rel_err(out, ref) < 1e-2


def test_apply_below_min_tokens_is_triton(vllm_config):
    E, K, N, top_k, group = 64, 512, 256, 4, 64
    x, ids, wts, w = _setup(E, K, N, top_k, group, RDNA3_INT4_BF16_MIN_TOKENS - 1)
    out = _apply(_experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w), x, w, ids, wts)
    ref = _apply(_experts(TritonWNA16Experts, E, K, N, top_k, w), x, w, ids, wts)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_apply_expert_map(vllm_config):
    """EP: global ids are remapped and remote experts contribute 0."""
    E_global, K, N, top_k, group = 32, 512, 256, 4, 64
    x, ids, wts, w = _setup(E_global, K, N, top_k, group, 200)
    local = torch.arange(E_global, device=device) >= E_global // 2
    expert_map = torch.full((E_global,), -1, dtype=torch.int32, device=device)
    expert_map[local] = torch.arange(int(local.sum()), dtype=torch.int32, device=device)
    sel = local.nonzero().flatten()
    w_local = tuple(t[sel] if t is not None else None for t in w)
    E = int(local.sum())
    kwargs = dict(expert_map=expert_map, global_num_experts=E_global)
    out = _apply(
        _experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w_local, E_global),
        x, w_local, ids, wts, **kwargs,
    )  # fmt: skip
    ref = _apply(
        _experts(TritonWNA16Experts, E, K, N, top_k, w_local, E_global),
        x, w_local, ids, wts, **kwargs,
    )  # fmt: skip
    assert _rel_err(out, ref) < 1e-2


def test_apply_fused_shared_expert(vllm_config):
    """A fused shared expert is an extra row of w13/w2 that every token
    selects."""
    E_routed, K, N, top_k, group = 32, 512, 256, 4, 64
    x, ids, wts, w = _setup(E_routed + 1, K, N, top_k, group, 128)
    ids = ids % E_routed
    ids[:, -1] = E_routed
    E = E_routed + 1
    out = _apply(_experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w), x, w, ids, wts)
    ref = _apply(_experts(TritonWNA16Experts, E, K, N, top_k, w), x, w, ids, wts)
    assert _rel_err(out, ref) < 1e-2


@pytest.mark.parametrize(
    "activation",
    [MoEActivation.GELU, MoEActivation.SILU_NO_MUL, MoEActivation.RELU2_NO_MUL],
)
def test_apply_activations(vllm_config, activation):
    """The kernel only runs the GEMMs: the activation, gated (w13 has 2N rows)
    or not (N rows), is the Triton path's."""
    E, K, N, top_k, group = 32, 512, 256, 4, 64
    x, ids, wts, w = _setup(E, K, N, top_k, group, 200, gated=activation.is_gated)
    kwargs = dict(activation=activation)
    out = _apply(
        _experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w, **kwargs),
        x, w, ids, wts, **kwargs,
    )  # fmt: skip
    ref = _apply(
        _experts(TritonWNA16Experts, E, K, N, top_k, w, **kwargs),
        x, w, ids, wts, **kwargs,
    )  # fmt: skip
    assert _rel_err(out, ref) < 1e-2


def test_apply_router_weight_on_input(vllm_config):
    """With the routing weights already applied to the input, the down GEMM
    must not apply them again."""
    E, K, N, top_k, group = 32, 512, 256, 4, 64
    x, ids, wts, w = _setup(E, K, N, top_k, group, 200)
    kwargs = dict(apply_router_weight_on_input=True)
    out = _apply(
        _experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w), x, w, ids, wts, **kwargs
    )
    ref = _apply(
        _experts(TritonWNA16Experts, E, K, N, top_k, w), x, w, ids, wts, **kwargs
    )
    assert _rel_err(out, ref) < 1e-2
    weighted = _apply(_experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w), x, w, ids, wts)
    assert _rel_err(out, weighted) > 0.1


def test_apply_mismatched_scale_dtype_runs_triton(vllm_config):
    """The kernel reads x and the scales in one dtype; fp16 scales under bf16
    activations keep the Triton kernel, which converts them. The layer is
    decided on its first forward."""
    E, K, N, top_k, group = 16, 512, 256, 4, 64
    x, ids, wts, w = _setup(E, K, N, top_k, group, 128, scale_dtype=torch.float16)
    experts = _experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w)
    ref = _apply(_experts(TritonWNA16Experts, E, K, N, top_k, w), x, w, ids, wts)
    for _ in range(2):
        out = _apply(experts, x, w, ids, wts)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        assert "are torch.float16" in experts._wmma_fallback_reason


def test_apply_decides_a_runnable_layer_once(vllm_config):
    E, K, N, top_k, group = 16, 512, 256, 4, 64
    x, ids, wts, w = _setup(E, K, N, top_k, group, 128)
    experts = _experts(Rdna3Int4Bf16Experts, E, K, N, top_k, w)
    assert experts._wmma_fallback_reason is None
    _apply(experts, x[:1], w, ids[:1], wts[:1])
    assert experts._wmma_fallback_reason == ""
