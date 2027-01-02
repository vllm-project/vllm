# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`akr_spec.draft_block_attention`, the DSpark draft's attention on the
amd_kernels block kernel, at one KV head per rank (TP8) and two (TP4) on CDNA4:

- at one KV head, bit for bit the kernel's own call;
- every KV head against a float64 reference (the kernel's own tolerance);
- against vLLM's Triton unified attention on the same cache, the path the
  draft takes without the kernel (TRITON_ATTN);
- replayed in a CUDA graph with new queries and lengths.
"""

import pytest
import torch

W, PAGE, D = 32768, 64, 128
SCALE = D**-0.5

CASES = [
    # (ql, sequence lengths)
    (8, [150000]),
    (8, [5000, 3]),  # a request shorter than its query block writes nothing
    (8, [140000, 40, 32770, 32769, 65536, 7]),  # window edges, seq < ql
    (8, [30000 + 977 * i for i in range(24)]),  # --max-num-seqs 24
    (6, [150000, 113000, 0, 299999]),  # a padding request
    (7, [33000, 5000, 70000]),
]


def _kernel():
    if (
        not torch.cuda.is_available()
        or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
    ):
        pytest.skip("requires gfx950")
    return pytest.importorskip(
        "amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k"
    )


def _batch(seqs, ql, kv_heads, seed=0):
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(seed)
    n = len(seqs)
    nblk = max(1, -(-max(seqs) // PAGE))
    pages = n * nblk + 1
    bt = (
        (torch.randperm(pages - 1, generator=gen)[: n * nblk] + 1)
        .to(torch.int32)
        .view(n, nblk)
    )
    kv = (torch.randn(pages, kv_heads, PAGE, 2 * D, generator=gen) * 2).to(
        torch.bfloat16
    )
    q = torch.randn(n * ql, 8 * kv_heads, D, generator=gen).to(torch.bfloat16)
    sl = torch.tensor(seqs, dtype=torch.int32)
    return q.to(dev), kv.to(dev), bt.contiguous().to(dev), sl.to(dev)


def _draft(q, kv, bt, sl, ql):
    from vllm.models.ergo.amd.akr_spec import draft_block_attention

    out = torch.zeros_like(q)
    draft_block_attention(q, kv, bt, sl, ql, SCALE, W, True, out)
    return out


def _triton(q, kv, bt, sl, ql):
    tua = pytest.importorskip("vllm.v1.attention.ops.triton_unified_attention")
    n = sl.shape[0]
    out = torch.zeros_like(q)
    k, v = kv.transpose(1, 2).split(D, dim=-1)  # [pages, page, kv_heads, 128]
    one = torch.ones(1, dtype=torch.float32, device=q.device).expand(n, 1)
    cu = torch.arange(n + 1, dtype=torch.int32, device=q.device) * ql
    tua.unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu,
        max_seqlen_q=ql,
        seqused_k=sl,
        max_seqlen_k=int(sl.max()),
        softmax_scale=SCALE,
        causal=True,
        window_size=(W - 1, 0),
        block_table=bt,
        softcap=0,
        q_descale=None,
        k_descale=one,
        v_descale=one,
    )
    return out


def _errors(got, ref, ql, live):
    """(min cosine, max relative L2) over requests with seq_len >= ql."""
    cmin, emax = 1.0, 0.0
    for r in live:
        a = got[r * ql : (r + 1) * ql].double()
        b = ref[r * ql : (r + 1) * ql].double()
        for h in range(got.shape[1] // 8):
            x, y = a[:, 8 * h : 8 * h + 8].flatten(), b[:, 8 * h : 8 * h + 8].flatten()
            cmin = min(cmin, float(torch.nn.functional.cosine_similarity(x, y, dim=0)))
            emax = max(emax, float((x - y).norm() / y.norm()))
    return cmin, emax


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("ql,seqs", CASES)
@torch.inference_mode()
def test_draft_block_attention(ql, seqs, kv_heads):
    K = _kernel()
    q, kv, bt, sl = _batch(seqs, ql, kv_heads)
    out = _draft(q, kv, bt, sl, ql)
    live = [r for r, s in enumerate(seqs) if s >= ql]
    for r, s in enumerate(seqs):
        if s < ql:
            assert (out[r * ql : (r + 1) * ql] == 0).all()

    ref = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    for h in range(kv_heads):
        qh = q[:, 8 * h : 8 * h + 8].contiguous()
        kvh = kv[:, h : h + 1].contiguous()
        one = torch.zeros_like(qh)
        K.swa_draft_block_bf16kv(qh, kvh, bt, sl, ql, SCALE, W, True, one)
        if kv_heads == 1:
            assert torch.equal(out, one)
        ref[:, 8 * h : 8 * h + 8] = K.decode_reference(
            qh, kvh, bt, sl, ql, SCALE, W, True
        )

    tri = _triton(q, kv, bt, sl, ql)
    k_cos, k_rel = _errors(out, ref, ql, live)
    t_cos, t_rel = _errors(tri, ref, ql, live)
    x_cos, x_rel = _errors(out, tri, ql, live)
    print(
        f"\nNUMERICS kv_heads={kv_heads} ql={ql} reqs={len(seqs)} "
        f"kernel-vs-fp64 cos={k_cos:.7f} relL2={k_rel:.3e} | "
        f"triton-vs-fp64 cos={t_cos:.7f} relL2={t_rel:.3e} | "
        f"kernel-vs-triton cos={x_cos:.7f} relL2={x_rel:.3e}"
    )
    assert k_cos >= K.reference.COS_MIN and k_rel <= K.reference.REL_L2_MAX
    assert x_cos > 0.99999, x_cos


@pytest.mark.parametrize("kv_heads", [1, 2])
@torch.inference_mode()
def test_graph_replay(kv_heads):
    _kernel()
    from vllm.models.ergo.amd.akr_spec import draft_block_attention

    ql, seqs = 8, [150000 + 11 * i for i in range(12)]
    q, kv, bt, sl = _batch(seqs, ql, kv_heads, seed=5)
    out = torch.zeros_like(q)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        draft_block_attention(q, kv, bt, sl, ql, SCALE, W, True, out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        draft_block_attention(q, kv, bt, sl, ql, SCALE, W, True, out)
    q.copy_(torch.randn_like(q.float()).to(torch.bfloat16))
    sl.add_(3)
    out.zero_()
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, _draft(q, kv, bt, sl, ql))
