# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`RDNA4Mxfp4W4A4Experts`, its `moe_mxfp4_decode_rdna4` decode kernel and its
FlyDSL prefill kernels against the OCP MX emulation experts they replace on
RDNA4.

On W4A4 MXFP4 layers the kernels must return the emulation's output bit for
bit. Both GEMMs multiply E2M1 values under power-of-two scales; with weight
scales in [2^-7, 2^-4] and these activations their sums fit in fp32's 24-bit
significand, so the order of summation does not change them, and what remains
are the bf16 and MXFP4 roundings the kernels reproduce. Where the sums do
round, the prefill kernels are checked against an exact model of their
summation order.
"""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
    OCP_MXQuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    backend_to_kernel_cls,
)
from vllm.platforms import current_platform


def _on_rdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_rdna4

    return on_rdna4()


rdna4_only = pytest.mark.skipif(not _on_rdna4(), reason="Requires gfx1200/gfx1201")


def test_emulation_backend_lists_rdna4_experts_on_rdna4_only():
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )

    expected = [OCP_MXQuantizationEmulationTritonExperts]
    if _on_rdna4():
        expected.insert(0, RDNA4Mxfp4W4A4Experts)
    assert backend_to_kernel_cls(Mxfp4MoeBackend.EMULATION) == expected
    assert RDNA4Mxfp4W4A4Experts._supports_current_device() == _on_rdna4()


@rdna4_only
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_batch_invariant_mode_selects_the_emulation(
    batch_invariant, monkeypatch, default_vllm_config
):
    """The class switches kernels at 64 tokens, so its output depends on the
    batch size; VLLM_BATCH_INVARIANT=1 must select the emulation experts."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_mxfp4_moe_backend,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Dynamic,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")
    moe_config = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=128
    )
    _, experts_cls = select_mxfp4_moe_backend(moe_config, activation_key=kMxfp4Dynamic)
    if batch_invariant:
        assert experts_cls is OCP_MXQuantizationEmulationTritonExperts
    else:
        assert experts_cls is RDNA4Mxfp4W4A4Experts


def _mxfp4_weights(E, rows, cols, gen):
    w = torch.randint(0, 256, (E, rows, cols // 2), dtype=torch.uint8, generator=gen)
    s = torch.randint(120, 124, (E, rows, cols // 32), dtype=torch.uint8, generator=gen)
    return w.cuda(), s.cuda()


def _make_kernel(experts_cls, w4a4, E, s13, s2, top_k):
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
        ocp_mx_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        make_mxfp4_moe_kernel,
    )

    E_local, inter2, _ = s13.shape
    moe_config = FusedMoEConfig(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=s2.size(1),
        intermediate_size=inter2 // 2,
        num_local_experts=E_local,
        num_logical_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )
    # A fresh quant config per kernel: the experts null its weight scales.
    quant_config = (
        ocp_mx_moe_quant_config(
            "mxfp4", w1_scale=s13, w2_scale=s2, weight_dtype="mxfp4"
        )
        if w4a4
        else mxfp4_w4a16_moe_quant_config(w1_scale=s13, w2_scale=s2)
    )
    return make_mxfp4_moe_kernel(
        moe_quant_config=quant_config,
        moe_config=moe_config,
        mxfp4_backend=Mxfp4MoeBackend.EMULATION,
        experts_cls=experts_cls,
        routing_tables=None,
    )


def _apply(kernel, x, topk_w, topk_ids, w13, w2, expert_map, E):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return kernel.apply(
        hidden_states=x,
        w1=w13,
        w2=w2,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=E,
        expert_map=expert_map,
        apply_router_weight_on_input=False,
    )


def _run_moe(experts_cls, w4a4, x, topk_w, topk_ids, w13, s13, w2, s2, expert_map):
    from vllm.config import VllmConfig, set_current_vllm_config

    E = s13.size(0) if expert_map is None else expert_map.numel()
    with set_current_vllm_config(VllmConfig()):
        kernel = _make_kernel(experts_cls, w4a4, E, s13, s2, topk_ids.size(1))
        return _apply(kernel, x, topk_w, topk_ids, w13, w2, expert_map, E)


def _inputs(M, E, H, inter, top_k, routing, seed):
    gen = torch.Generator().manual_seed(seed)
    w13, s13 = _mxfp4_weights(E, 2 * inter, H, gen)
    w2, s2 = _mxfp4_weights(E, H, inter, gen)
    # Channels of different magnitudes, as in real activations.
    ch = torch.exp(0.5 * torch.randn(H, generator=gen))
    x = (torch.randn((M, H), generator=gen) * ch).to(torch.bfloat16).cuda()
    E_global = 2 * E if routing == "ep" else E
    logits = torch.randn((M, E_global), generator=gen)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), top_k)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).cuda()
    topk_ids = topk_ids.cuda()
    expert_map = None
    if routing == "ep":
        expert_map = torch.full((E_global,), -1, dtype=torch.int32, device="cuda")
        expert_map[1::2] = torch.arange(E, dtype=torch.int32, device="cuda")
    if routing == "dup":
        # Every row names its first expert twice.
        topk_ids[:, 1] = topk_ids[:, 0]
    else:
        topk_ids = topk_ids.to(torch.int32)
    return x, topk_w, topk_ids, w13, s13, w2, s2, expert_map


def _spy_kernel(monkeypatch):
    calls = []
    kernel_op = torch.ops._rocm_C.moe_mxfp4_decode_rdna4

    def spy(*args):
        calls.append(args[1].size(0))
        return kernel_op(*args)

    monkeypatch.setattr(torch.ops._rocm_C, "moe_mxfp4_decode_rdna4", spy)
    return calls


def _spy_prefill(monkeypatch):
    from vllm.model_executor.layers.fused_moe.experts import rdna4_mxfp4_w4a4_moe_flydsl

    calls = []
    moe = rdna4_mxfp4_w4a4_moe_flydsl.mxfp4_moe

    def spy(*args):
        calls.append(args[0].size(0))
        return moe(*args)

    monkeypatch.setattr(rdna4_mxfp4_w4a4_moe_flydsl, "mxfp4_moe", spy)
    return calls


@rdna4_only
@pytest.mark.parametrize(
    "E,H,inter,top_k,routing",
    [
        # Qwen4-35B-A3B experts at TP 2, fewer of them.
        (64, 2048, 256, 8, "topk"),
        # Two 64-value slices per lane in both kernels.
        (32, 4096, 512, 8, "topk"),
        # Half the experts on another rank.
        (32, 2048, 256, 8, "ep"),
        # One slice per top-k slot; int64 ids naming an expert twice per row.
        (16, 1024, 64, 4, "dup"),
        # The same, with the prefill kernels above 64 tokens.
        (16, 1024, 128, 4, "dup"),
        # 32 slices per top-k slot.
        (16, 1024, 2048, 2, "topk"),
    ],
)
@pytest.mark.parametrize("M", [1, 2, 7, 16, 17, 33, 64, 65, 72, 80, 2491])
@torch.inference_mode()
def test_rdna4_mxfp4_experts_match_emulation(
    M, E, H, inter, top_k, routing, monkeypatch
):
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4_MXFP4_DECODE_MAX_TOKENS,
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = _inputs(M, E, H, inter, top_k, routing, seed=M)
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    # The prefill kernels tile H by 256 and inter by 128 and run without EP.
    prefill = H % 256 == 0 and inter % 128 == 0 and routing != "ep"
    decode = M <= RDNA4_MXFP4_DECODE_MAX_TOKENS
    assert calls == ([M] if decode else [])
    assert prefill_calls == ([M] if prefill and not decode else [])
    assert out.abs().amax() > 0
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@rdna4_only
@pytest.mark.parametrize("M", [1, 64, 65, 300])
@torch.inference_mode()
def test_rdna4_mxfp4_experts_keep_w4a16_on_emulation(M, monkeypatch):
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = _inputs(M, 64, 2048, 256, 8, "topk", seed=M)
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, False, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, False, *args)

    assert calls == prefill_calls == []
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@rdna4_only
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_in_cuda_graph_with_padding_rows(monkeypatch):
    """A 72-token batch padded to an 80-row CUDA graph, replayed with new
    inputs: the real rows equal the emulation's whatever the padding rows hold
    (NaN here), and no replay sees the previous one's top-k arrival counts."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    E, H, inter, top_k, M, real = 64, 2048, 256, 8, 80, 72
    x, topk_w, topk_ids, w13, s13, w2, s2, _ = _inputs(M, E, H, inter, top_k, "topk", 0)
    prefill_calls = _spy_prefill(monkeypatch)
    with set_current_vllm_config(VllmConfig()):
        kernel = _make_kernel(RDNA4Mxfp4W4A4Experts, True, E, s13, s2, top_k)
        ref_kernel = _make_kernel(
            OCP_MXQuantizationEmulationTritonExperts, True, E, s13, s2, top_k
        )
        _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        for seed in (1, 2, 3):
            new = _inputs(M, E, H, inter, top_k, "topk", seed)
            for buf, val in zip((x, topk_w, topk_ids), new[:3]):
                buf.copy_(val)
            x[real:] = float("nan")
            graph.replay()
            ref = _apply(ref_kernel, x, topk_w, topk_ids, w13, w2, None, E)
            torch.testing.assert_close(out[:real], ref[:real], atol=0, rtol=0)
    assert prefill_calls == [M, M]


E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _dequant(w, s):
    lut = torch.tensor(E2M1, device=w.device, dtype=torch.float64)
    v = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], -1).flatten(-2)
    v = v.view(*v.shape[:-1], -1, 32) * torch.exp2(s.double() - 127)[..., None]
    return v.flatten(-2)


def _block_order_gemm(a, w, rows_tok, topk_ids, rot=0, chained=None):
    """fp32 output of the FlyDSL grouped GEMM, modelled exactly: each
    32-element block sum is exact (fp64 here) and the blocks are added in K
    order in fp32, expert e's starting at 4-block chunk (e * rot) mod the
    chunk count and wrapping around. chained [rows, N, chunks] (bool): the
    chunks whose four block sums are added as one exact sum."""
    E, N, KB = w.shape[0], w.shape[1], w.shape[2] // 32
    out = torch.empty((rows_tok.numel(), N), dtype=torch.float32, device=a.device)
    for e in range(E):
        r = (topk_ids.reshape(-1) == e).nonzero().view(-1)
        xa = a[rows_tok[r]].view(r.numel(), KB, 32)
        bs = torch.einsum("rkj,nkj->rnk", xa, w[e].view(N, KB, 32))
        acc = torch.zeros((r.numel(), N), dtype=torch.float32, device=a.device)
        for j in range(KB // 4):
            c = (j + e * rot) % (KB // 4)
            seq = acc
            for kb in range(4 * c, 4 * c + 4):
                seq = (seq.double() + bs[:, :, kb]).float()
            if chained is not None:
                one = (acc.double() + bs[:, :, 4 * c : 4 * c + 4].sum(-1)).float()
                seq = torch.where(chained[r][:, :, c], one, seq)
            acc = seq
        out[r] = acc
    return out


def _gate_up_chained(a_scale, w_scale, topk_ids, numel, top_k, bm):
    """[numel, N, K/128] (bool): the 128-element K chunks gate_up adds as one
    chain. A workgroup chains a chunk when its rows' block exponents there
    (largest at least 7) span at most 9 together with its wave's 64 W columns
    (32 gate and the 32 matching up columns)."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    E, N, _ = w_scale.shape
    sorted_ids, expert_ids, _ = moe_align_block_size(topk_ids, bm, E)
    a4 = a_scale.to(torch.int32).view(a_scale.size(0), -1, 4)
    span = torch.where(a4.amax(-1) >= 7, a4.amax(-1) - a4.amin(-1), 99)
    sid = sorted_ids[: expert_ids.numel() * bm].view(-1, bm).long()
    blk_span = span[torch.where(sid < numel, sid // top_k, 0)].amax(1)
    w4 = w_scale.to(torch.int32).view(E, N, -1, 4)
    wspan = w4.amax(-1) - w4.amin(-1)
    grp = (torch.arange(N, device=w_scale.device) % (N // 2)) // 32
    wgrp = torch.stack([wspan[:, grp == g].amax(1) for g in range(N // 64)], 1)
    flat = sid.reshape(-1)
    ok = flat < numel
    pos = torch.empty(numel, dtype=torch.long, device=sid.device)
    pos[flat[ok]] = torch.arange(flat.numel(), device=sid.device)[ok]
    blk = pos // bm
    e = expert_ids.long()[blk]
    return (blk_span[blk][:, None, :] + wgrp[e][:, grp, :]) <= 9


@rdna4_only
@pytest.mark.parametrize("w_span", [3, 11, 12])
@pytest.mark.parametrize("spread", [0, 24])
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_matches_block_order_model(spread, w_span):
    """The prefill kernels compute exactly this: activations quantized as
    Quark's qdq_mxfp4, exact 32-element block sums added in K order in fp32
    (gate_up from a rotated start, chaining a chunk where its exponents
    allow), bf16 rounding of gate_up, silu_and_mul, MXFP4 quantization of its
    output, the router weight and bf16 rounding of each slot, and moe_sum's
    slot-order fp32 sum. `spread` scales one 32-channel block of the input by
    2^spread, so the fp32 sums round. The weight scales span w_span
    exponents: 3 chains chunks, 11 folds the W scales without chaining, 12
    is past what w_fold_ref folds."""
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_flydsl as fly,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        quant_dequant_mxfp4,
    )

    E, H, inter, top_k, M = 16, 2048, 256, 4, 300
    gen = torch.Generator().manual_seed(6)
    w13, s13 = _mxfp4_weights(E, 2 * inter, H, gen)
    w2, s2 = _mxfp4_weights(E, H, inter, gen)
    for s in (s13, s2):
        # Scales 124 - w_span .. 124, both ends in every fourth column.
        s.copy_((s.to(torch.int32) - 120) * w_span // 3 + 124 - w_span)
        s[:, ::4, 0], s[:, ::4, -1] = 124 - w_span, 124
    r13, r2 = fly.w_fold_ref(s13), fly.w_fold_ref(s2)
    assert (r13 is None) == (r2 is None) == (w_span > fly.WF_SPAN)
    ch = torch.exp(0.5 * torch.randn(H, generator=gen))
    ch[64:96] *= 2.0**spread
    x = (torch.randn((M, H), generator=gen) * ch).to(torch.bfloat16).cuda()
    logits = torch.randn((M, E), generator=gen)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), top_k)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).cuda()
    topk_ids = topk_ids.to(torch.int32).cuda()

    out = torch.empty_like(x)
    nbytes = fly.workspace_bytes(M, top_k, H, inter)
    ws = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    fly.mxfp4_moe(x, w13, s13, w2, s2, topk_w, topk_ids, out, ws, r13, r2)

    rows = torch.arange(M * top_k, device="cuda")
    chained = None
    if r13 is not None:
        # E8M0 scales of x as Quark's "even" mode picks them: the block
        # maximum rounded to a power of two (up from a mantissa of 0.75) / 4.
        amax = x.view(M, -1, 32).abs().amax(-1).view(torch.int16).int() & 0xFFFF
        e = (((amax + 0x20) & 0x7F80) >> 7).clamp(min=2)
        a_scale = torch.where(e == 0xFF, 254, e - 2)
        chained = _gate_up_chained(a_scale, s13, topk_ids, M * top_k, top_k, fly.BM)
        assert chained.any() == (w_span == 3)
    gate_up = _block_order_gemm(
        quant_dequant_mxfp4(x).double(), _dequant(w13, s13), rows // top_k, topk_ids,
        rot=fly.GATE_UP_ROT, chained=chained,
    ).to(torch.bfloat16)  # fmt: skip
    h = torch.empty((M * top_k, inter), dtype=torch.bfloat16, device="cuda")
    torch.ops._C.silu_and_mul(h, gate_up)
    slots = _block_order_gemm(
        quant_dequant_mxfp4(h).double(), _dequant(w2, s2), rows, topk_ids
    )
    slots = (slots * topk_w.reshape(-1, 1)).to(torch.bfloat16)
    ref = torch.empty_like(x)
    ops.moe_sum(slots.view(M, top_k, H), ref)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
