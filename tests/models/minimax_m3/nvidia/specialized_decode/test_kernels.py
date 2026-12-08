# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel stages of the MiniMax-M3.1 specialized decode
(`vllm/models/minimax_m3/nvidia/specialized_decode/kernels`), each against the
stock op it replaces, on random inputs at the TP4 shapes of one rank (16 query
heads, one KV head, one index head, 768 routed / shared intermediate columns).

The single-GPU stages run in the test process: `index_score`, `page_topk`,
`sparse_decode`, the MXFP8 GEMV behind `o_proj` and the wide variants, and the
fused MoE engine (`moe`) fed a static route table. The stages that exchange
through peer memory run in four processes, one per GPU (CUDA IPC peers, the
stock ops on vLLM's TP4 group): `front` (with its input all-reduce) and the
`o_proj` + `allreduce_norm` pair followed by the `moe` engine on the pair's
hand-off.

A stage with no kernel for the live GPU's arch in the registry
(`kernels.REGISTRY`) runs the stock op in the executor, so its test skips.
Comparisons are bitwise where the kernel and the stock op do the same
arithmetic in the same order; elsewhere each tolerance below states what
rounding it allows.

Needs an SM100, SM103 or SM107 GPU (four for the TP4 tests).
Run: pytest -v tests/models/minimax_m3/nvidia/specialized_decode/test_kernels.py
"""

from __future__ import annotations

import socket
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.models.common.specialized_decode.bounds import F32_ROUNDOFF
from tests.models.common.specialized_decode.inputs import assert_bit_exact
from vllm.platforms import current_platform

DEVICE = torch.device("cuda")
HIDDEN, HEAD_DIM, PAGE, TOPK = 6144, 128, 128, 16
NQ, NKV, NIQ = 16, 1, 1  # per-rank heads at TP4
HEADS = NQ + 2 * NKV + NIQ + 1  # q | k | v | index q | index k
QKV_N = HEADS * HEAD_DIM  # 2560
KO = NQ * HEAD_DIM  # o_proj input per rank, 2048
ROT, ROPE_THETA, MAX_POS = 64, 1.0e7, 8192
EPS = 1e-6
Q_SCALE = 1.0
SM_SCALE = HEAD_DIM**-0.5
EXPERTS, TOP_K, INTER_TP4 = 128, 4, 768
WORLD = 4


def _arch() -> str | None:
    if not current_platform.is_cuda():
        return None
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _arch as a

    return a.ARCHS.get(tuple(torch.cuda.get_device_capability()))


ARCH = _arch()
pytestmark = pytest.mark.skipif(
    ARCH is None, reason="needs an SM100, SM103 or SM107 GPU"
)


def _require(stage: str, rows: int, variant: str | None = None) -> None:
    """Skip unless the registry serves `stage` at `rows` with a kernel on this
    arch at TP4 (else the executor runs the stock op there)."""
    from vllm.models.minimax_m3.nvidia.specialized_decode import kernels

    if kernels.select(stage, ARCH, WORLD, rows, variant) is None:
        pytest.skip(f"{stage} has no kernel for {ARCH} at {rows} rows (stock op)")


def _gen(seed: int, device=DEVICE) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _e4m3_bytes(shape, g: torch.Generator) -> torch.Tensor:
    """Random E4M3 bytes without NaN."""
    b = torch.randint(0, 256, shape, generator=g, device=DEVICE, dtype=torch.int32)
    b = torch.where((b & 0x7F) == 0x7F, b - 1, b)
    return b.to(torch.uint8)


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """One BF16 ulp at |x| (FP64; the ulp of the smallest normal for 0)."""
    _, exponent = torch.frexp(x.double().abs().clamp_min(2.0**-126))
    return torch.ldexp(torch.ones_like(x, dtype=torch.float64), exponent - 8)


def _assert_e4m3_close(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    """E4M3 outputs of two chains whose BF16 inputs may differ in the last
    bit: at most one E4M3 step apart (rtol 2^-3, or 2^-9 near zero), and
    equal bytes almost everywhere (a flip needs an input on a rounding
    boundary)."""
    differ = got.view(torch.uint8) != want.view(torch.uint8)
    frac = differ.float().mean().item()
    assert frac < 2e-3, f"{what}: {int(differ.sum())} of {differ.numel()} bytes differ"
    torch.testing.assert_close(
        got.view(torch.float8_e4m3fn).float(),
        want.view(torch.float8_e4m3fn).float(),
        rtol=0.125,
        atol=2.0**-9,
        msg=what,
    )


# ------------------------------------------------------------------- stock linear
class _Mxfp8Linear(nn.Module):
    """A stock MXFP8 linear (the `cute-dsl` kernel vLLM picks for the
    checkpoint's attention / dense linears on SM100-family GPUs)."""

    def __init__(self, n: int, k: int, g: torch.Generator):
        super().__init__()
        from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
            FlashInferCutedslMxfp8LinearKernel,
        )
        from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
            Mxfp8LinearLayerConfig,
        )
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )

        w = torch.randn(n, k, generator=g, device=DEVICE) / k**0.5
        w_q, w_s = mxfp8_e4m3_quantize(
            w.to(torch.bfloat16), is_sf_swizzled_layout=False
        )
        self.weight = nn.Parameter(w_q, requires_grad=False)
        self.weight_scale = nn.Parameter(w_s.view(n, k // 32), requires_grad=False)
        self.params_dtype = torch.bfloat16
        self.output_size_per_partition = n
        kernel = FlashInferCutedslMxfp8LinearKernel(Mxfp8LinearLayerConfig((n, k)))
        kernel.process_weights_after_loading(self)
        self.quant_method = SimpleNamespace(kernel=kernel)

    def forward(self, x):
        return self.quant_method.kernel.apply_weights(self, x)

    def nk(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The kernels' operands: e4m3 [N, K] and the flat 128x4 UE8M0 scales."""
        from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._mxfp8 import (
            mxfp8_linear_nk,
        )

        n = self.output_size_per_partition
        return mxfp8_linear_nk(self, "test linear", shape=(n, self.weight.numel() // n))


def _quantized(x: torch.Tensor):
    """`x` as the MXFP8 activation the fused producers hand the linears
    (128x4-swizzled UE8M0 scales, rows padded to 128)."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    data, scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
    scale = scale.reshape(-1).view(torch.uint8)
    padded = torch.zeros(128 * (x.shape[1] // 32), dtype=torch.uint8, device=x.device)
    padded[: min(scale.numel(), padded.numel())] = scale[: padded.numel()]
    return QuantizedActivation(data, padded, x.dtype, x.shape, kMxfp8Dynamic)


def _gemv_bound(got: torch.Tensor, want: torch.Tensor, xq, xsf, w, wsf) -> torch.Tensor:
    """Allowed |got - want| of two BF16 GEMMs of the same MXFP8 operands
    that sum the same exact E4M3 x E4M3 x 2^k products in a different order
    (K split, accumulator count, instruction K): each rounds to BF16 once
    (half an ulp each, so one ulp at the larger magnitude), and the FP32
    sums differ by at most 2 (K + 1) 2^-24 sum_k |a_k b_k| (first-order
    bound of two FP32 accumulations)."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    m, k = xq.shape
    n = w.shape[0]
    a = hw.mxfp8_dequant(xq.cpu(), hw.unswizzle_128x4(xsf.cpu(), m, k // 32))
    b = hw.mxfp8_dequant(w.cpu(), hw.unswizzle_128x4(wsf.cpu(), n, k // 32))
    acc = 2 * (k + 1) * F32_ROUNDOFF * (a.abs() @ b.abs().T)
    big = torch.maximum(got.double().abs(), want.double().abs()).cpu()
    return _bf16_ulp(big) + acc


# --------------------------------------------------------------- index_score
@pytest.mark.parametrize("batch,qlen", [(1, 1), (1, 8), (2, 8), (8, 8)])
def test_index_score_matches_stock(batch, qlen):
    """The stage's scorer against upstream's CuTe DSL decode score (the op
    the stock indexer runs at this tile): bitwise, every column (the split
    of the key loop, 768 CTAs per request above 8 rows, does not change a
    score)."""
    rows = batch * qlen
    _require("index_score", rows)
    from vllm.models.minimax_m3.nvidia.ops.index_decode_score import (
        minimax_m3_index_decode_score_cutedsl,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.index_score import (
        StockIndexScoreStage,
    )

    g = _gen(rows)
    seq = torch.randint(qlen, 40 * PAGE, (batch,), generator=g, device=DEVICE)
    seq[0] = 40 * PAGE  # one request with the longest table
    pages = (seq + PAGE - 1) // PAGE
    max_pages = int(pages.max())
    total = int(pages.sum()) + 3
    perm = torch.randperm(total, generator=g, device=DEVICE).to(torch.int32)
    block_table = torch.zeros(batch, max_pages, dtype=torch.int32, device=DEVICE)
    off = 0
    for r in range(batch):
        p = int(pages[r])
        block_table[r, :p] = perm[off : off + p]
        off += p
    cache = _e4m3_bytes((total, PAGE, HEAD_DIM), g).view(torch.float8_e4m3fn)
    q = _e4m3_bytes((rows, NIQ, HEAD_DIM), g).view(torch.float8_e4m3fn)
    seq_lens = seq.to(torch.int32)

    stage = StockIndexScoreStage(
        num_index_heads=NIQ, max_decode_query_len=8, max_rows=64
    ).build()
    got = torch.full((rows, NIQ, max_pages), float("nan"), device=DEVICE)
    want = got.clone()
    stage(q, cache, block_table, seq_lens, got.transpose(0, 1), decode_query_len=qlen)
    minimax_m3_index_decode_score_cutedsl(
        q, cache, block_table, seq_lens, int(seq.max()), 0, 1, 1, qlen, 8,
        score_out=want.transpose(0, 1),
    )  # fmt: skip
    torch.accelerator.synchronize()
    # As bit patterns: the unwritten columns keep the NaN fill on both sides.
    assert_bit_exact(
        got.view(torch.int32),
        want.view(torch.int32),
        "index_score",
        q.view(torch.uint8),
    )


# ----------------------------------------------------------------- page_topk
@pytest.mark.parametrize("rows", [1, 8, 16, 64])
@pytest.mark.parametrize("cols", [12, 700, 6000])
@pytest.mark.parametrize("physical", [False, True], ids=["logical", "physical"])
def test_page_topk_matches_stock(rows, cols, physical):
    """Top-16 pages (the first `init` and last `local` valid pages forced,
    the rest by score) against the stock `sparse_topk_select`, which writes
    the same ascending order with a -1 tail: bitwise. 6000 columns at more
    than 8 rows takes the chunked (split-row) path. `physical`: both map the
    logical pages through a page table."""
    _require("page_topk", rows)
    from vllm.third_party.fmha_sm100.api import sparse_topk_select

    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.page_topk import (
        PageTopkStage,
    )

    g = _gen(rows * 7919 + cols)
    n_valid = torch.randint(1, cols + 1, (rows,), generator=g, device=DEVICE)
    n_valid[0] = cols
    n_valid = n_valid.to(torch.int32)
    scores = torch.randn(rows, NIQ, cols, generator=g, device=DEVICE)
    col = torch.arange(cols, device=DEVICE)
    scores = torch.where(
        col.view(1, 1, -1) < n_valid.view(-1, 1, 1), scores, float("-inf")
    ).contiguous()
    if physical:
        page_rows = torch.stack(
            [
                torch.randperm(4 * cols, generator=g, device=DEVICE)[:cols]
                for _ in range(rows)
            ]
        ).to(torch.int32)
    else:
        page_rows = col.to(torch.int32).unsqueeze(0).repeat(rows, 1)
    for init, local in ((0, 1), (1, 2)):
        stage = PageTopkStage(init_blocks=init, local_blocks=local, max_rows=64).build()
        table = torch.full((NIQ, rows, TOPK), -7, dtype=torch.int32, device=DEVICE)
        stage(scores, n_valid, page_rows, table)
        want = sparse_topk_select(
            scores,
            TOPK,
            num_valid_pages=n_valid,
            force_begin_blocks=init,
            force_end_blocks=local,
            max_score_layout="THK",
            block_table=page_rows.unsqueeze(1).contiguous() if physical else None,
        )
        torch.accelerator.synchronize()
        assert_bit_exact(
            table.transpose(0, 1), want, f"page_topk init {init} local {local}", n_valid
        )


# ------------------------------------------------------------- sparse_decode
def _sparse_case(batch: int, qlen: int, seed: int):
    """Requests of random lengths (some within 16 pages, some longer), a
    paged FP8 KV cache, FP8 queries and, per query row, the 16 logical pages
    the indexer would pick: every page when there are at most 16, else 15
    random earlier pages and the row's last (partial) page."""
    g = _gen(seed)
    gc = torch.Generator().manual_seed(seed)
    seq = torch.randint(qlen, 30 * PAGE, (batch,), generator=gc)
    seq[0] = 30 * PAGE - 5
    if batch > 1:
        seq[1] = min(int(seq[1]), 9 * PAGE)
    pages = [(int(s) + PAGE - 1) // PAGE for s in seq]
    total = sum(pages) + 2
    perm = torch.randperm(total, generator=gc).to(torch.int32)
    block_table = torch.zeros(batch, max(pages), dtype=torch.int32)
    off = 0
    for r, p in enumerate(pages):
        block_table[r, :p] = perm[off : off + p]
        off += p
    kv = torch.randn(total, NKV, PAGE, 2 * HEAD_DIM, generator=g, device=DEVICE)
    kv = (kv * 0.5).to(torch.float8_e4m3fn)
    q = (torch.randn(batch * qlen, NQ, HEAD_DIM, generator=g, device=DEVICE) * 2).to(
        torch.float8_e4m3fn
    )
    topk = torch.full((batch * qlen, NKV, TOPK), -1, dtype=torch.int32)
    pos = torch.zeros(batch * qlen, dtype=torch.int64)
    for r in range(batch):
        for j in range(qlen):
            t = r * qlen + j
            pos[t] = int(seq[r]) - qlen + j
            vp = (int(pos[t]) + PAGE) // PAGE  # pages holding tokens 0..pos
            if vp <= TOPK:
                sel = list(range(vp))
            else:
                sel = sorted(torch.randperm(vp - 1, generator=gc)[: TOPK - 1].tolist())
                sel.append(vp - 1)
            topk[t, :, : len(sel)] = torch.tensor(sel, dtype=torch.int32)
    return SimpleNamespace(
        seq=seq.to(torch.int32),
        block_table=block_table.to(DEVICE),
        kv=kv,
        q=q,
        topk=topk.to(DEVICE),
        pos=pos.to(DEVICE),
    )


def _sparse_reference(c, qlen: int) -> torch.Tensor:
    """FP64 attention of each query row over its selected pages, causal
    (keys at positions <= the row's position)."""
    rows = c.q.shape[0]
    out = torch.zeros(rows, NQ, HEAD_DIM, dtype=torch.float64)
    kv = c.kv.double().cpu()
    q = c.q.double().cpu()
    bt = c.block_table.cpu()
    for t in range(rows):
        r = t // qlen
        sel = [int(p) for p in c.topk[t, 0].cpu() if p >= 0]
        keys = []
        vals = []
        for p in sel:
            n = min(PAGE, int(c.pos[t]) + 1 - p * PAGE)
            page = kv[int(bt[r, p]), 0, :n]
            keys.append(page[:, :HEAD_DIM])
            vals.append(page[:, HEAD_DIM:])
        k, v = torch.cat(keys), torch.cat(vals)
        logits = (q[t] @ k.T) * SM_SCALE
        out[t] = torch.softmax(logits, -1) @ v
    return out.reshape(rows, NQ * HEAD_DIM)


@pytest.mark.parametrize("batch,qlen", [(1, 1), (1, 8), (2, 8), (8, 8)])
def test_sparse_decode_matches_stock(batch, qlen):
    """The cluster FP8 sparse decode (FP16 P, online softmax) against the
    stock MSA CUTLASS decode on the same pages. Both are within the stock
    decode's own test tolerance (atol = rtol = 0.02, `tests/kernels/
    attention/test_minimax_m3_msa_cutlass_sparse_decode.py`) of an FP64
    reference and of each other; the outputs are convex combinations of E4M3
    values below 1.75 in magnitude here, so 0.02 is a few BF16 ulps plus the
    FP16 rounding of P. The kernel's MXFP8 copy of the output (the o_proj
    input) dequantizes to the BF16 output within one E4M3 step."""
    rows = batch * qlen
    _require("sparse_decode", rows)
    from vllm.models.minimax_m3.nvidia.msa_cutlass_sparse_decode import (
        msa_cutlass_sparse_decode,
        prepare_decode_metadata,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.sparse_decode import (
        ClusterSparseDecodeStage,
        sparse_lens,
        split_kv,
    )

    c = _sparse_case(batch, qlen, seed=100 + rows)
    want = torch.empty(rows, NQ * HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    md = prepare_decode_metadata(
        c.block_table,
        c.seq.to(DEVICE),
        c.seq.clone(),
        qlen,
        num_q_heads=NQ,
        num_kv_heads=NKV,
        page_size=PAGE,
        topk_blocks=TOPK,
    )
    msa_cutlass_sparse_decode(
        c.q, c.kv, c.topk, want.view(rows, NQ, HEAD_DIM), md,
        scale=SM_SCALE, q_scale_float=1.0, k_scale_float=1.0, v_scale_float=1.0,
    )  # fmt: skip

    stage = ClusterSparseDecodeStage(
        num_kv_heads=NKV, sm_scale=SM_SCALE, max_rows=64
    ).build()
    req = torch.arange(rows, device=DEVICE) // qlen
    phys = torch.gather(
        c.block_table[req].unsqueeze(0), 2, c.topk.transpose(0, 1).clamp(min=0).long()
    )
    tables = torch.where(c.topk.transpose(0, 1) >= 0, phys, -1).contiguous()
    lens = sparse_lens(c.pos + 1).view(1, rows).contiguous()
    k, v = split_kv(c.kv)
    got = torch.empty(rows, NQ * HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    q8 = torch.empty(rows, NQ * HEAD_DIM, dtype=torch.uint8, device=DEVICE)
    sf = torch.zeros(128 * NQ * 4, dtype=torch.uint8, device=DEVICE)
    sfp = torch.empty(rows, NQ * 4, dtype=torch.uint8, device=DEVICE)
    stage(c.q, k, v, tables, lens, got, q8, sf, sfp)
    torch.accelerator.synchronize()

    ref = _sparse_reference(c, qlen)
    torch.testing.assert_close(want.double().cpu(), ref, atol=0.02, rtol=0.02)
    torch.testing.assert_close(got.double().cpu(), ref, atol=0.02, rtol=0.02)
    torch.testing.assert_close(got, want, atol=0.02, rtol=0.02)

    deq = hw.mxfp8_dequant(q8.view(torch.float8_e4m3fn).cpu(), sfp.cpu())
    torch.testing.assert_close(deq, got.double().cpu(), rtol=0.125, atol=2.0**-9)
    n = torch.arange(rows).unsqueeze(1)
    kb = torch.arange(NQ * 4).unsqueeze(0)
    assert torch.equal(sf.cpu()[hw.sf128x4_index(n, kb, NQ * 4)], sfp.cpu())


# ----------------------------------------------------------- the MXFP8 GEMV
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 9, 16, 17, 33, 64])
@pytest.mark.parametrize(
    "stage,n,k",
    [("o_proj", HIDDEN, KO), ("front", QKV_N, HIDDEN)],
    ids=["o_proj", "qkv"],
)
def test_mxfp8_gemv_matches_stock(stage, n, k, rows):
    """The MXFP8 GEMV of the o_proj pair and of the wide o_proj / QKV
    variants (`kernels/o_proj/host.m3_mx_gemv`) against the stock MXFP8
    linear on the same MXFP8 activation, within `_gemv_bound`: the same
    products in another order, one BF16 rounding each."""
    from vllm.models.minimax_m3.nvidia.specialized_decode import kernels
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import host

    if not any(ARCH in i.archs for i in kernels.REGISTRY[stage]):
        pytest.skip(f"{stage} has no kernel for {ARCH}")
    lin = _Mxfp8Linear(n, k, _gen(n + k))
    w, wsf = lin.nk()
    x = torch.randn(rows, k, generator=_gen(rows), device=DEVICE).to(torch.bfloat16)
    qa = _quantized(x)
    want = lin(qa)
    got = host.m3_mx_gemv(qa.data, qa.scale, w, wsf, use_pdl=True)
    assert got is not None, f"the GEMV declines {rows} x {k} -> {n}"
    torch.accelerator.synchronize()
    bound = _gemv_bound(got, want, qa.data, qa.scale, w, wsf)
    err = (got.double() - want.double()).abs().cpu()
    assert bool((err <= bound).all()), (
        f"max excess {(err - bound).max().item():.3g}; "
        f"{int((err > 0).sum())} of {err.numel()} outputs differ"
    )


def test_wide_front_quantize_matches_stock():
    """The wide front's MXFP8 quantize of BF16 rows (`mxfp8_rows`, the
    GEMV's input above 16 rows) against the stock MXFP8 quantize (TRT-LLM
    rounding, 128x4 scales): bitwise values and scales."""
    _require("front", 64, "wide")
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.wide import _rows_ext

    ext = _rows_ext()
    ext.precompile()
    for rows in (17, 40, 64):
        x = (torch.randn(rows, HIDDEN, generator=_gen(rows), device=DEVICE) * 3).to(
            torch.bfloat16
        )
        q = torch.zeros(64, HIDDEN, dtype=torch.float8_e4m3fn, device=DEVICE)
        sf = torch.zeros(128 * (HIDDEN // 32), dtype=torch.uint8, device=DEVICE)
        ext.mxfp8_rows(x, q, sf, rows)
        want = _quantized(x)
        torch.accelerator.synchronize()
        assert_bit_exact(
            q[:rows].view(torch.uint8), want.data.view(torch.uint8), "mxfp8_rows", x
        )
        from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
            weights as hw,
        )

        n = torch.arange(rows).unsqueeze(1)
        kb = torch.arange(HIDDEN // 32).unsqueeze(0)
        idx = hw.sf128x4_index(n, kb, HIDDEN // 32).to(DEVICE)
        assert torch.equal(sf[idx], want.scale[idx])


# ------------------------------------------------------------------ the MoE
def _moe_quant_config():
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    return ModelOptMxFp8Config.from_config(
        {
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
            "activation_scheme": "dynamic",
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
            "group_size": 16,
            "ignored_layers": [],
        }
    )


def _moe_hf_config(intermediate: int):
    from transformers import PreTrainedConfig

    return PreTrainedConfig(
        hidden_size=HIDDEN,
        num_local_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        intermediate_size=intermediate,
        scoring_func="sigmoid",
        hidden_act="swigluoai",
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        use_routing_bias=True,
        routed_scaling_factor=2.0,
        n_shared_experts=1,
        num_hidden_layers=1,
    )


def _build_moe(intermediate: int, seed: int):
    """A stock `MiniMaxM3MoE` with processed random weights of a checkpoint's
    magnitudes (inside the caller's vLLM config and distributed env): NVFP4
    routed experts on the TRT-LLM-gen backend, MXFP8 shared expert, FP32
    router."""
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase,
    )
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3MoE

    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        moe = MiniMaxM3MoE(
            _moe_hf_config(intermediate),
            3,
            quant_config=_moe_quant_config(),
            reduce_results=False,
            prefix="layers.3.moe",
        ).to(DEVICE)
    finally:
        torch.set_default_dtype(default_dtype)
    g = _gen(seed)

    def randint(low, high, t):
        t.copy_(
            torch.randint(low, high, t.shape, generator=g, device=DEVICE)
            .to(torch.uint8)
            .view(t.dtype)
        )

    routed = moe.experts.routed_experts
    for name in ("w13", "w2"):
        randint(0, 256, getattr(routed, f"{name}_weight_packed").data)
        randint(0x30, 0x48, getattr(routed, f"{name}_weight_scale").data)  # 0.5 .. 4
        getattr(routed, f"{name}_weight_global_scale").data.fill_(1.5e4)
        getattr(routed, f"{name}_input_global_scale").data.fill_(1.0)
    moe.gate.weight.data.normal_(0, 0.02, generator=g)
    moe.e_score_correction_bias.data.uniform_(0, 2, generator=g)
    for linear in (moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj):
        values = torch.randn(linear.weight.shape, generator=g, device=DEVICE)
        linear.weight.data.copy_((values * 64).clamp(-448, 448).to(torch.float8_e4m3fn))
        randint(114, 118, linear.weight_scale.data)
    for module in moe.modules():
        method = getattr(module, "quant_method", None)
        if isinstance(method, QuantizeMethodBase):
            method.process_weights_after_loading(module)
    return moe


def _stock_moe(moe, x: torch.Tensor):
    """The stock MoE on normed rows `x` up to its combine: the router,
    `TrtLlmNvFp4ExpertsMonolithic.apply`'s FlashInfer call stopped after
    GEMM2, the shared expert; returns (FP32 routed + shared rows, the
    routing weights)."""
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe

    from vllm.model_executor.layers.fused_moe.moe_output import (
        convert_flashinfer_moe_output,
    )
    from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_int,
        quantize_nvfp4_per_token_input,
    )

    routed = moe.experts.routed_experts
    impl = routed.quant_method.moe_kernel.fused_experts
    quant = impl.quant_config
    logits, _ = moe.gate(x)
    values, scales, per_token = quantize_nvfp4_per_token_input(x)
    result = trtllm_fp4_block_scale_moe(
        routing_logits=logits,
        routing_bias=moe.e_score_correction_bias,
        hidden_states=values,
        hidden_states_scale=scales.view(torch.float8_e4m3fn).reshape(x.shape[0], -1),
        gemm1_weights=routed.w13_weight,
        gemm1_weights_scale=quant.w1_scale.view(torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=impl.gemm1_alpha,
        gemm1_beta=impl.gemm1_beta,
        gemm1_clamp_limit=impl.gemm1_clamp_limit,
        gemm2_weights=routed.w2_weight,
        gemm2_weights_scale=quant.w2_scale.view(torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=impl.g1_scale_c,
        output1_scale_gate_scalar=quant.g1_alphas,
        output2_scale_scalar=quant.g2_alphas,
        num_experts=EXPERTS,
        top_k=TOP_K,
        n_group=0,
        topk_group=0,
        intermediate_size=impl.intermediate_size_per_partition,
        local_expert_offset=0,
        local_num_experts=EXPERTS,
        routed_scaling_factor=moe.routed_scaling_factor,
        routing_method_type=impl.routing_method_type,
        do_finalize=False,
        activation_type=activation_to_flashinfer_int(impl.moe_config.activation),
        per_token_scale=per_token,
        tune_max_num_tokens=fi_moe_largest_bucket(impl.moe_config),
    )
    out = convert_flashinfer_moe_output(
        result, do_finalize=False, num_tokens=x.shape[0], top_k=TOP_K
    )
    idx = out.expanded_idx_to_permuted_idx.long()
    picked = out.gemm2_permuted[idx.view(-1)].float().view(*idx.shape, HIDDEN)
    final = (picked * out.expert_weights.float().unsqueeze(-1)).sum(1)
    return final + moe.shared_experts(x).float(), out.expert_weights.float()


# Per-row relative error allowed between the fused MoE engine and the stock MoE.
# The two chains requantize the FC1 output to NVFP4 after GEMMs that sum in
# different orders, so E2M1 roundings flip (one flip moves one of the 4 x 768
# intermediate values by an E2M1 step); after the post, the engine's FC1 input is
# also the post's QAT quantize (BF16-rounded per-token scale; 2-3 % of its E2M1
# codes differ from the stock quantize's). Measured on SM107 over 192 random rows
# with the stock FC1 input: mean 0.6 %, p99 1.6 %, max 2.3 % (the same with the
# SM100 and the SM107 MMA forms). A wrong expert, scale, clamp or row moves a row
# by well over 10 %.
MOE_ROW_RTOL = 0.04


def _assert_moe_close(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    """Per row, relative L2 error below `MOE_ROW_RTOL`."""
    for row in range(want.shape[0]):
        err = float((got[row].float() - want[row]).norm() / want[row].norm())
        assert err < MOE_ROW_RTOL, f"{what} row {row}: relative error {err:.4f}"


@pytest.fixture(scope="module")
def moe_rank():
    """One TP4 rank's stock MoE (768 intermediate columns) in a one-GPU vLLM
    world."""
    if ARCH is None:
        pytest.skip("needs an SM100, SM103 or SM107 GPU")
    import os
    import tempfile
    from contextlib import suppress

    from vllm.config import (
        KernelConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    config = VllmConfig(parallel_config=ParallelConfig(), kernel_config=KernelConfig())
    fd, path = tempfile.mkstemp()
    os.close(fd)
    try:
        with set_current_vllm_config(config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{path}",
                local_rank=0,
                backend="nccl",
            )
            initialize_model_parallel(1, 1)
            init_workspace_manager(DEVICE)
            yield _build_moe(INTER_TP4, seed=0), config
    finally:
        cleanup_dist_env_and_memory()
        with suppress(FileNotFoundError):
            os.remove(path)


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_moe_engine_matches_stock(moe_rank, rows):
    """The fused MoE engine (NVFP4 routed experts + MXFP8 shared expert, one
    launch) on one TP4 rank's experts, fed what the post hands it (the stock
    per-token NVFP4 quantize of the normed rows; the MiniMax2 top-4 of the
    stock router's logits as a static route table) against the stock
    router + TRT-LLM-gen experts + shared expert (`_assert_moe_close`)."""
    _require("moe", rows)
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        quantize_nvfp4_per_token_input,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.moe import (
        FusedMoeConfig,
        FusedMoeStage,
        from_vllm_moe,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    moe, config = moe_rank
    x = (torch.randn(rows, HIDDEN, generator=_gen(rows), device=DEVICE) * 2).to(
        torch.bfloat16
    )
    with (
        set_current_vllm_config(config),
        set_forward_context(None, config),
        torch.inference_mode(),
    ):
        want, want_w = _stock_moe(moe, x)
        logits, _ = moe.gate(x)
        ids, w, _ = hw.route_minimax2(logits, moe.e_score_correction_bias)
        torch.testing.assert_close(
            w.sort(-1).values, want_w.sort(-1).values, rtol=0, atol=2.0**-7
        )
        wbits = w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        rt_tab = ((ids.to(torch.int32) << 16) | wbits).contiguous()
        values, scales, per_token = quantize_nvfp4_per_token_input(x)
        x4 = torch.zeros(16, HIDDEN // 2, dtype=torch.uint8, device=DEVICE)
        x4[:rows] = values.view(torch.uint8).reshape(rows, -1)
        x4sf = torch.zeros(17, HIDDEN // 16, dtype=torch.uint8, device=DEVICE)
        x4sf[:rows] = scales.view(torch.uint8).reshape(rows, -1)
        x4sf[16].view(torch.float32)[:rows] = per_token.float()
        stage = FusedMoeStage(
            FusedMoeConfig(rows=rows, ext_route=2, push=False),
            from_vllm_moe(moe),
            rt_tab=rt_tab,
            x4=x4,
            x4sf=x4sf,
        )
        stage.warmup()
        out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
        stage(hidden=x, out=out)
        torch.accelerator.synchronize()
    _assert_moe_close(out, want, "moe")


# ------------------------------------------------------- four-GPU harness
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_tp4(worker, *args, timeout: float = 1200.0) -> None:
    """`worker(rank, port, *args)` on four processes (one GPU each); a
    worker's exception fails the test with its traceback, a hang after
    `timeout` seconds too."""
    if torch.accelerator.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    import torch.multiprocessing as mp

    ctx = mp.start_processes(
        worker,
        args=(_free_port(), *args),
        nprocs=WORLD,
        join=False,
        start_method="spawn",
    )
    deadline = time.monotonic() + timeout
    while not ctx.join(timeout=5):
        if time.monotonic() > deadline:
            for p in ctx.processes:
                p.terminate()
            pytest.fail(f"TP4 worker did not finish in {timeout:.0f} s")


def _tp4_env(rank: int, port: int):
    """The vLLM TP4 group on GPU `rank` (NCCL device group, gloo CPU group)."""
    from vllm.config import (
        KernelConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.accelerator.set_device_index(rank)
    config = VllmConfig(parallel_config=ParallelConfig(), kernel_config=KernelConfig())
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=WORLD,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend="nccl",
        )
        initialize_model_parallel(WORLD, 1)
        init_workspace_manager(torch.device("cuda", rank))
    return config


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    import torch.distributed as dist

    from vllm.distributed import get_tp_group

    out = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(out, t.contiguous(), group=get_tp_group().device_group)
    return out


def _boundary_bound(parts: list[torch.Tensor], res: torch.Tensor) -> torch.Tensor:
    """Allowed |kernel - stock| of a residual after the all-reduce of BF16
    partials (rank-order FP32 sum, then BF16) plus the residual: both round
    the sum and the add to BF16 (an ulp of each), and the stock all-reduce
    may sum in another order (FP32 reassociation, 4 2^-24 sum |p|)."""
    mag = sum(p.double().abs() for p in parts)
    return (_bf16_ulp(res) + _bf16_ulp(mag) + 4 * F32_ROUNDOFF * mag).to(res.device)


def _gemma_norm_module(weight: torch.Tensor, config):
    """The stock Gemma RMSNorm module (a CustomOp: built under the config),
    with the BF16 weight the model loads (FlashInfer's fused all-reduce +
    norm reads the weight in the activations' dtype)."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    with set_current_vllm_config(config):
        norm = GemmaRMSNorm(HIDDEN, eps=EPS).to(weight.device, torch.bfloat16)
    norm.weight.data.copy_(weight)
    return norm


def _cos_sin() -> torch.Tensor:
    inv = 1.0 / (
        ROPE_THETA
        ** (torch.arange(0, ROT, 2, dtype=torch.float32, device=DEVICE) / ROT)
    )
    f = torch.outer(torch.arange(MAX_POS, dtype=torch.float32, device=DEVICE), inv)
    return torch.cat((f.cos(), f.sin()), dim=-1).to(torch.bfloat16)


# -------------------------------------------------------------------- front
class _FrontCase:
    """One rank's attention front of a sparse layer: this rank's QKV / index
    projection (a stock MXFP8 linear), the replicated norms and RoPE cache,
    per-call inputs and caches, the kernel launch and the stock chain."""

    BLOCKS = 6

    def __init__(self, rank: int, config, seed: int):
        self.config, self.dev = config, torch.device("cuda", rank)
        shared = _gen(seed, self.dev)  # replicated: the same draws on every rank
        self.lin = _Mxfp8Linear(QKV_N, HIDDEN, _gen(seed + 1 + rank, self.dev))
        self.w, self.wsf = self.lin.nk()
        self.norm_w, self.q_w, self.k_w, self.iq_w, self.ik_w = (
            self._small(shared, HIDDEN),
            *(self._small(shared, HEAD_DIM) for _ in range(4)),
        )
        self.cos_sin = _cos_sin()
        self.norm = _gemma_norm_module(self.norm_w, config)
        self.g = _gen(seed + 100, self.dev)  # per-call inputs, replicated

    def _small(self, g, *shape, scale=0.1):
        return (torch.randn(*shape, generator=g, device=self.dev) * scale).to(
            torch.bfloat16
        )

    def call_inputs(self, rows: int) -> SimpleNamespace:
        g = self.g
        slots = torch.randperm(self.BLOCKS * PAGE, generator=g, device=self.dev)
        slot, islot = slots[:rows].clone(), slots[rows : 2 * rows].clone()
        if rows > 1:
            slot[-1] = -1  # a padded row is not stored
            islot[0] = -1
        positions = torch.randint(
            0, MAX_POS, (rows,), generator=g, device=self.dev, dtype=torch.int64
        )
        return SimpleNamespace(
            residual=self._small(g, rows, HIDDEN, scale=1.0),
            positions=positions,
            slot=slot,
            islot=islot,
        )

    def outputs(self, rows: int) -> SimpleNamespace:
        dev = self.dev
        return SimpleNamespace(
            kv=torch.zeros(
                self.BLOCKS, NKV, PAGE, 2 * HEAD_DIM, dtype=torch.uint8, device=dev
            ),
            # E4M3, not uint8: the stock insert takes a uint8 index cache for NVFP4.
            ix=torch.zeros(
                self.BLOCKS, PAGE, HEAD_DIM, dtype=torch.float8_e4m3fn, device=dev
            ),
            q=torch.zeros(rows, NQ * HEAD_DIM, dtype=torch.float8_e4m3fn, device=dev),
            iq=torch.zeros(rows, NIQ * HEAD_DIM, dtype=torch.float8_e4m3fn, device=dev),
            res=torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev),
        )

    def kernel(self, stage, rows: int, inp, x: torch.Tensor | None):
        out = self.outputs(rows)
        stage(
            rows, residual=inp.residual, norm_w=self.norm_w, out_residual=out.res,
            w=self.w, wsf=self.wsf, q_w=self.q_w, k_w=self.k_w, iq_w=self.iq_w,
            ik_w=self.ik_w, cos_sin=self.cos_sin, positions=inp.positions,
            slot_mapping=inp.slot, index_slot_mapping=inp.islot, kv_cache=out.kv,
            index_cache=out.ix.view(-1, HEAD_DIM), q_fp8=out.q, index_q=out.iq, x=x,
        )  # fmt: skip
        return out

    def stock(self, rows: int, inp, partial: torch.Tensor):
        """The stock chain on this rank's FFN partial: FlashInfer all-reduce +
        residual + Gemma norm (vLLM's TP4 group), the MXFP8 QKV linear, the
        fused q/k norm + RoPE + FP8 KV / index-K cache insert."""
        from vllm import _custom_ops as ops
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
            fused_allreduce_gemma_rms_norm,
        )

        with set_current_vllm_config(self.config):
            normed, res = fused_allreduce_gemma_rms_norm(
                partial.clone(), inp.residual.clone(), self.norm
            )
            qkv = self.lin(normed)
        out = self.outputs(rows)
        out.res.copy_(res)
        ops.fused_minimax_m3_qknorm_rope_kv_insert(
            qkv, self.q_w, self.k_w, self.cos_sin, inp.positions, NQ, NKV, ROT, EPS,
            self.iq_w, self.ik_w, NIQ, inp.slot, inp.islot, out.kv, out.ix, PAGE, None,
            out.iq, "fp8", q_fp8_out=out.q, q_fp8_scale=Q_SCALE, write_qkv=False,
        )  # fmt: skip
        return out

    @staticmethod
    def check(got, want, parts: list[torch.Tensor], what: str) -> None:
        err = (got.res.double() - want.res.double()).abs()
        bound = _boundary_bound(parts, want.res)
        assert bool((err <= bound).all()), f"{what}: residual off by {err.max()}"
        _assert_e4m3_close(got.q, want.q, f"{what} q")
        _assert_e4m3_close(got.iq, want.iq, f"{what} index q")
        for name in ("kv", "ix"):
            _assert_e4m3_close(
                getattr(got, name).view(torch.float8_e4m3fn),
                getattr(want, name).view(torch.float8_e4m3fn),
                f"{what} {name} cache",
            )


def _front_stage(transport, bucket: int, prepushed: bool):
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.front import (
        QkvFrontStage,
    )

    stage = QkvFrontStage(
        transport=transport, nq=NQ, nkv=NKV, niq=NIQ, rot=ROT, block_size=PAGE,
        prepushed=prepushed, max_rows=bucket, eps=EPS, head_eps=EPS, q_scale=Q_SCALE,
        with_step_meta=False,
    )  # fmt: skip
    stage.precompile()
    return stage


def _transport(rank: int, nbytes: int):
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._comm import (
        make_transport,
    )

    return make_transport(
        "cuda_ipc",
        cpu_group=get_tp_group().cpu_group,
        rank=rank,
        world=WORLD,
        capacity=nbytes,
    )


def _front_worker(rank: int, port: int, buckets: tuple[int, ...]) -> None:
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._exchange import (
        exchange_words,
    )

    config = _tp4_env(rank, port)
    transport = _transport(
        rank, sum(4 * exchange_words(WORLD, b) + 256 for b in buckets)
    )
    case = _FrontCase(rank, config, seed=1)
    mine = _gen(10 + rank, case.dev)  # this rank's partials
    for b in buckets:
        stage = _front_stage(transport, b, prepushed=False)
        for rows in (1, 3, 8) if b == 8 else (9, 16):
            inp = case.call_inputs(rows)
            x = case._small(mine, rows, HIDDEN, scale=1.0)
            transport.barrier()
            got = case.kernel(stage, rows, inp, x)
            torch.accelerator.synchronize()
            want = case.stock(rows, inp, x)
            torch.accelerator.synchronize()
            case.check(got, want, _gather(x), f"rank {rank} bucket {b} rows {rows}")
    transport.barrier()
    transport.close()


def test_front_tp4_matches_stock():
    """The attention front on four GPUs (both builds: bucket 8, A in shared
    memory; bucket 16, A in TMEM), each rank pushing its BF16 partial,
    against the stock chain on vLLM's TP4 group: the residual within
    `_boundary_bound`; q, index q and the FP8 KV / index-K cache bytes
    within one E4M3 step and equal almost everywhere (`_assert_e4m3_close`:
    the GEMV sums the same MXFP8 products in another order)."""
    _require("front", 1)
    _run_tp4(_front_worker, (8, 16))


# ------------------------------------- o_proj + post + MoE + the next front
def _pair_worker(rank: int, port: int, rows_list: tuple[int, ...]) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
        fused_allreduce_gemma_rms_norm,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._exchange import (
        exchange_words,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.allreduce_norm import (  # noqa: E501
        NPART,
        RX_PARITIES,
        PostRouteStage,
        RouterExchangeSlot,
        unpack_route,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.moe import (
        FusedMoeConfig,
        FusedMoeStage,
        from_vllm_moe,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        OProjRouterStage,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    config = _tp4_env(rank, port)
    dev = torch.device("cuda", rank)
    rx_bytes = RX_PARITIES * 8 * WORLD * NPART * EXPERTS * 8
    transport = _transport(
        rank, 4 * exchange_words(WORLD, 8) + len(rows_list) * rx_bytes + 4096
    )
    with set_current_vllm_config(config):
        moe = _build_moe(INTER_TP4 * WORLD, seed=0)  # vLLM shards it: 768 per rank
    shared = _gen(2, dev)
    mine = _gen(20 + rank, dev)
    lin = _Mxfp8Linear(HIDDEN, KO, mine)  # this rank's o_proj columns
    o_w, o_s = lin.nk()
    post_w = (torch.randn(HIDDEN, generator=shared, device=dev) * 0.1).to(
        torch.bfloat16
    )
    norm = _gemma_norm_module(post_w, config)
    weights = from_vllm_moe(moe)
    sf = hw.unswizzle_128x4(o_s, HIDDEN, KO // 32)
    a, r, _, _ = hw.blobs(moe.gate.weight.detach(), post_w, o_w, sf, rank, WORLD)
    blobs = (a.to(dev), r.to(dev))
    # The next layer's front, polling the MoE's push (the "g3" bucket-8 exchange the
    # o_proj also pushes into).
    front = _FrontCase(rank, config, seed=3)
    front_pushed = _front_stage(transport, 8, prepushed=True)
    for rows in rows_list:
        what = f"rank {rank} rows {rows}"
        rx = RouterExchangeSlot(transport, layer_idx=3 * 16 + rows, maxt=8)
        residual = (torch.randn(rows, HIDDEN, generator=shared, device=dev)).to(
            torch.bfloat16
        )
        attn = (torch.randn(rows, KO, generator=mine, device=dev)).to(torch.bfloat16)
        qa = _quantized(attn)
        post = PostRouteStage(
            transport=transport, rx=rx, post_norm_weight=post_w,
            router_bias=moe.e_score_correction_bias.detach(), rows=rows, eps=EPS,
        )  # fmt: skip
        post.build()
        o_proj = OProjRouterStage(
            transport=transport, rx=rx, o_weight=o_w, o_weight_scale=o_s,
            router_weight=moe.gate.weight.detach(), post_norm_weight=post_w,
            residual_mid=residual, xq=qa.data.contiguous(), xsf=qa.scale, rows=rows,
            blobs=blobs,
        )  # fmt: skip
        o_proj.build()
        engine = FusedMoeStage(
            FusedMoeConfig(rows=rows, push=True),
            weights,
            transport=transport,
            handoff=post.out,
            co_resident=(post.grid_use(),),
        )
        engine.warmup()

        # 1. o_proj -> post -> MoE (no push), as before a layer whose front does
        # not poll.
        transport.barrier()
        o_proj()
        hand = post(residual)
        out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        engine(out=out)
        torch.accelerator.synchronize()
        res_out, normed_out = hand.residual_out.clone(), hand.normed.clone()
        _, ids, w = unpack_route(hand.route[0, :rows, :TOP_K])
        with (
            set_current_vllm_config(config),
            set_forward_context(None, config),
            torch.inference_mode(),
        ):
            partial = lin(qa)
            normed, res_ref = fused_allreduce_gemma_rms_norm(
                partial.clone(), residual.clone(), norm
            )
            want, _ = _stock_moe(moe, normed)
            logits, _ = moe.gate(normed)
        torch.accelerator.synchronize()
        err = (res_out.double() - res_ref.double()).abs()
        assert bool((err <= _boundary_bound(_gather(partial), res_ref)).all()), (
            f"{what}: residual off by {err.max()}"
        )
        # The norm of residuals that agree within that bound: a few BF16 ulps.
        torch.testing.assert_close(
            normed_out.float(), normed.float(), rtol=2.0**-6, atol=2.0**-10
        )
        # Routes: the post's top-4 (router CTAs on the folded weights) against the
        # stock router's, the same expert sets and weights within a BF16 ulp, on rows
        # without a near tie (key gap < 1e-3) at the top-4 boundary.
        want_ids, want_wts, keys = hw.route_minimax2(
            logits, moe.e_score_correction_bias
        )
        top5 = keys.sort(-1, descending=True).values[:, TOP_K - 1 : TOP_K + 1]
        clear = (top5[:, 0] - top5[:, 1]) > 1e-3
        assert bool(clear.any()), f"{what}: every row has a near tie"
        for t in range(rows):
            if bool(clear[t]):
                assert sorted(ids[t].tolist()) == sorted(want_ids[t].tolist()), what
                torch.testing.assert_close(
                    w[t].sort().values, want_wts[t].sort().values, rtol=0, atol=2.0**-7
                )
        # The MoE rows of those routes (a flipped near tie picks another expert).
        _assert_moe_close(out[clear], want[clear], f"{what} moe")

        # 2. The same step with the MoE pushing into the next layer's front, which
        # lands every rank's push, adds the post's residual and runs the front.
        inp = front.call_inputs(rows)
        inp.residual = res_out
        transport.barrier()
        o_proj()
        post(residual)
        out2 = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        engine(out=out2, push=True)
        got = front.kernel(front_pushed, rows, inp, None)
        torch.accelerator.synchronize()
        assert torch.equal(out2, out), f"{what}: the pushing MoE call differs"
        stock = front.stock(rows, inp, out)
        torch.accelerator.synchronize()
        front.check(got, stock, _gather(out), f"{what} pushed front")
        transport.barrier()
    transport.close()


def test_post_attention_chain_tp4_matches_stock():
    """The post-attention chain on four GPUs, as the executor runs it at the
    pair's row counts (1, 2, 4, 8): the o_proj GEMV + router CTAs
    (`o_proj`), the post (`allreduce_norm`: AR land, residual, Gemma norm,
    NVFP4 FC1 input, top-4 routes) and the fused MoE engine on the post's
    hand-off (`moe`), against the stock o_proj linear, FlashInfer
    all-reduce + Gemma norm, FP32 router and TRT-LLM-gen + shared experts on
    vLLM's TP4 group; then the MoE pushing its partial into the next
    layer's front (`front`, prepushed build) against the stock all-reduce +
    norm + QKV + cache insert on those partials."""
    _require("o_proj", 1)
    _require("allreduce_norm", 1)
    _require("moe", 1)
    _require("front", 1)
    _run_tp4(_pair_worker, (1, 2, 4, 8))


# ------------------------------------------------------------ peer logits
SLOW_RANK_S = 3.0


def _peer_logits_slow_rank_worker(rank: int, port: int) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.nvidia.specialized_decode import peer_logits as PL
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _comm

    _tp4_env(rank, port)
    alloc = _comm.PeerTransport.alloc

    def late_alloc(self, name: str, nbytes: int, align: int = 256):
        if name.endswith("_flags"):
            time.sleep(SLOW_RANK_S)
        return alloc(self, name, nbytes, align)

    with pytest.MonkeyPatch.context() as mp:
        if rank == 1:
            # Rank 1 zeroes its new flag buffers seconds after the other ranks.
            mp.setattr(_comm.PeerTransport, "alloc", late_alloc)
        vocab, hidden = WORLD * 3127, 1024
        w = torch.randn(
            vocab // WORLD, hidden, generator=_gen(1234 + rank), device=DEVICE
        )
        head = SimpleNamespace(
            weight=(w * 0.02).to(torch.bfloat16),
            tp_size=WORLD,
            num_embeddings_padded=vocab,
        )
        proc = SimpleNamespace(
            org_vocab_size=vocab,
            head_dtype=None,
            logits_as_input=False,
            scale=1.0,
            soft_cap=None,
        )
        assert PL.peer_logits_unsupported(head, proc) == ""
        peer = PL.PeerPushedLogits(head, proc, max_rows=8, name="slow_rank_logits")
        assert peer.warm_up()
        # Every rank leaves the warm-up before any rank pushes again: a later
        # barrier would rewrite an erased flag and release a stuck rank.
        get_tp_group().barrier()
        h = torch.randn(8, hidden, generator=_gen(99), device=DEVICE)
        h = h.to(torch.bfloat16)
        got = peer(h)
        assert got is not None
        want = torch.cat(_gather(torch.mm(h, head.weight.t())), dim=1)
        assert torch.equal(got, want)
        torch.accelerator.synchronize()
        get_tp_group().barrier()


def test_peer_logits_slow_rank_tp4():
    """The peer logits' start-up on four GPUs with one rank zeroing its flag
    buffer seconds after the others: the warm-up agrees over the TP group
    before any rank's first cross-rank barrier, so a late zeroing cannot
    erase a peer's barrier flag (which left that rank waiting in the
    warm-up for good, and the TP-group barrier after it timing out), and
    the pushed logits are the all-gather of the shards, bit for bit."""
    _run_tp4(_peer_logits_slow_rank_worker, timeout=600.0)
