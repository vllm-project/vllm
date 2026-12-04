# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4 2-CTA FP8 h512 prefill on SM100: parity with an FP32 reference and
trtllm-gen, unused-slot NaN safety, CUDA graphs and the FlashInfer dispatch."""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops import gemma4_h512_prefill as h512

if not (
    current_platform.is_cuda()
    and current_platform.is_device_capability(100)
    and h512.is_platform_supported()
):
    pytest.skip("Needs SM100 with CuTe DSL and quack.", allow_module_level=True)

from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.v1.attention.backends import flashinfer as fi  # noqa: E402
from vllm.v1.kv_cache_interface import KVCacheLayout  # noqa: E402

FP8 = torch.float8_e4m3fn
D = 512
PAGE = 32
DEV = torch.device("cuda")
SM_SCALE = D**-0.5
Q_SCALE, K_SCALE, V_SCALE = 1.5, 0.5, 0.25
BMM1, BMM2 = SM_SCALE * Q_SCALE * K_SCALE, V_SCALE


@pytest.fixture(autouse=True)
def _switch():
    h512.set_enabled(True)
    yield
    h512._enabled = None


def make_problem(q_lens, kv_lens, *, heads=(32, 4), layout="kv1024", seed=0):
    """FP8 pages in vLLM's full-layer layout: one [pages, kv_heads, 32, 1024]
    buffer with K = [..., :512] and V = [..., 512:]. layout="kv640" is the
    overlapping view: V = [..., 0:512], K = [..., 128:640]."""
    h, hk = heads
    g = torch.Generator(device="cpu").manual_seed(seed)
    pages_per = [math.ceil(k / PAGE) for k in kv_lens]
    total_pages = sum(pages_per) + 4
    width = 1024 if layout == "kv1024" else 640
    kv = (torch.randn(total_pages, hk, PAGE, width, generator=g) * 2).to(FP8).to(DEV)
    if layout == "kv1024":
        k_cache, v_cache = kv[..., :D], kv[..., D:]
    else:
        v_cache, k_cache = kv[..., :D], kv[..., 128:640]
    perm = torch.randperm(total_pages, generator=g).to(torch.int32)
    bt = torch.zeros(len(q_lens), max(pages_per), dtype=torch.int32)
    used = 0
    for b, n in enumerate(pages_per):
        bt[b, :n] = perm[used : used + n]
        used += n
    q = (torch.randn(sum(q_lens), h, D, generator=g) * 2).to(FP8).to(DEV)
    cu = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    cu_kv = torch.tensor(
        [0, *torch.tensor(pages_per).cumsum(0).tolist()], dtype=torch.int32
    )
    return dict(
        q=q,
        kv=kv,
        k_cache=k_cache,
        v_cache=v_cache,
        bt=bt.to(DEV),
        cu=cu.to(DEV),
        cu_kv=cu_kv.to(DEV),
        seq=torch.tensor(kv_lens, dtype=torch.int32, device=DEV),
        q_lens=list(q_lens),
        kv_lens=list(kv_lens),
    )


def ref_attn(p):
    """FP32 causal attention on the dequantized FP8 inputs, bottom-right
    aligned."""
    h, hk = p["q"].shape[1], p["k_cache"].shape[1]
    group = h // hk
    out = torch.empty(p["q"].shape, dtype=torch.float32, device=DEV)
    q0 = 0
    for b, (ql, kl) in enumerate(zip(p["q_lens"], p["kv_lens"])):
        pages = p["bt"][b, : math.ceil(kl / PAGE)].long()
        k = p["k_cache"][pages].float().permute(1, 0, 2, 3).reshape(hk, -1, D)[:, :kl]
        v = p["v_cache"][pages].float().permute(1, 0, 2, 3).reshape(hk, -1, D)[:, :kl]
        q = p["q"][q0 : q0 + ql].float().permute(1, 0, 2) * Q_SCALE
        for c0 in range(0, ql, 512):
            c1 = min(ql, c0 + 512)
            qi = torch.arange(c0, c1, device=DEV)[:, None]
            allowed = torch.arange(kl, device=DEV)[None, :] <= kl - ql + qi
            for g in range(hk):
                s = q[g * group : (g + 1) * group, c0:c1] @ (k[g] * K_SCALE).T
                s = (s * SM_SCALE).masked_fill(~allowed[None], float("-inf"))
                o = torch.softmax(s, dim=-1) @ (v[g] * V_SCALE)
                out[q0 + c0 : q0 + c1, g * group : (g + 1) * group] = o.transpose(0, 1)
        q0 += ql
    return out


def ours(p, out=None):
    out = (
        torch.empty(p["q"].shape, dtype=torch.bfloat16, device=DEV)
        if out is None
        else out
    )
    h512.prefill(
        p["q"],
        p["k_cache"],
        p["v_cache"],
        block_tables=p["bt"],
        seq_lens=p["seq"],
        cu_seqlens_q=p["cu"],
        softmax_scale=BMM1,
        o_scale=BMM2,
        out=out,
    )
    return out


def trtllm(p):
    out = torch.empty(p["q"].shape, dtype=torch.bfloat16, device=DEV)
    fi.trtllm_batch_context_with_kv_cache(
        query=p["q"],
        kv_cache=(p["k_cache"], p["v_cache"]),
        workspace_buffer=fi._get_trtllm_workspace_buffer(),
        block_tables=p["bt"],
        seq_lens=p["seq"],
        max_q_len=max(p["q_lens"]),
        max_kv_len=max(p["kv_lens"]),
        bmm1_scale=BMM1,
        bmm2_scale=BMM2,
        batch_size=len(p["q_lens"]),
        cum_seq_lens_q=p["cu"],
        cum_seq_lens_kv=p["cu_kv"],
        window_left=-1,
        out=out,
        kv_layout="HND",
    )
    return out


def rel_l2(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.float() - ref).norm() / ref.norm())


PARITY_CASES = {
    "single_16_128": ([16], [128]),
    "single_128_1024": ([128], [1024]),
    "single_1024_1024": ([1024], [1024]),
    "single_512_4096": ([512], [4096]),
    "varlen": ([346, 129, 1, 700], [2000, 129, 50, 4000]),
    "safety_and_warmups": ([1536, 20, 20, 20, 20], [20480, 5400, 5401, 5402, 5403]),
}


@pytest.mark.parametrize("case", list(PARITY_CASES))
def test_parity_with_fp32_and_trtllm(case):
    p = make_problem(*PARITY_CASES[case], seed=list(PARITY_CASES).index(case))
    out = ours(p)
    ref = ref_attn(p)
    trt = trtllm(p)
    assert not out.isnan().any()
    ours_err, trt_err = rel_l2(out, ref), rel_l2(trt, ref)
    assert ours_err < 2e-2
    # FP8 P rounding differs from trtllm-gen's; the two stay within 5%.
    assert ours_err <= 1.05 * trt_err, (ours_err, trt_err)


@pytest.mark.parametrize(("heads", "layout"), [((16, 2), "kv1024"), ((32, 4), "kv640")])
def test_parity_tp2_heads_and_overlapping_kv(heads, layout):
    p = make_problem([300, 64], [1500, 64], heads=heads, layout=layout, seed=3)
    out = ours(p)
    assert not out.isnan().any()
    assert rel_l2(out, ref_attn(p)) < 2e-2


def _poison_tails(p, byte_values=(0x7F, 0xFF)):
    """Fill the K and V slots past each request's length in its last page,
    and every page no request uses, with FP8 NaN bytes."""
    kv = p["kv"].view(torch.uint8)
    used = set()
    for b, kl in enumerate(p["kv_lens"]):
        pages = p["bt"][b, : math.ceil(kl / PAGE)].tolist()
        used.update(pages)
        if kl % PAGE:
            kv[pages[-1], :, kl % PAGE :, 0::2] = byte_values[0]
            kv[pages[-1], :, kl % PAGE :, 1::2] = byte_values[1]
    for page in set(range(kv.shape[0])) - used:
        kv[page] = byte_values[0]
    return used


@pytest.mark.parametrize("layout", ["kv1024", "kv640"])
def test_unused_last_page_slots_cannot_poison_rows(monkeypatch, layout):
    q_lens, kv_lens = [150, 20, 33, 64], [300, 70, 33, 4000]
    p = make_problem(q_lens, kv_lens, layout=layout, seed=21)
    ref = ref_attn(p)
    _poison_tails(p)
    before = p["kv"].view(torch.uint8).clone()

    trt_nan = int(trtllm(p).isnan().sum())
    with monkeypatch.context() as mp:
        mp.setattr(h512, "zero_last_page_tail", lambda *args: None)
        unguarded_nan = int(ours(p).isnan().sum())
    print(
        f"[{layout}] NaN outputs with poisoned tails: trtllm-gen {trt_nan}, "
        f"unguarded {unguarded_nan}"
    )

    out = ours(p)
    assert not out.isnan().any()
    assert rel_l2(out, ref) < 2e-2

    after = p["kv"].view(torch.uint8)
    tails = torch.zeros_like(after, dtype=torch.bool)
    for b, kl in enumerate(kv_lens):
        if kl % PAGE:
            tails[p["bt"][b, (kl - 1) // PAGE], :, kl % PAGE :, :] = True
    assert (after[tails] == 0).all()
    assert torch.equal(after[~tails], before[~tails])


def test_cuda_graph_replay_matches_eager():
    p = make_problem([300, 20, 20], [3000, 900, 64], seed=11)
    out = torch.empty(p["q"].shape, dtype=torch.bfloat16, device=DEV)
    ours(p, out)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ours(p, out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ours(p, out)
    p2 = make_problem([300, 20, 20], [3000, 900, 64], seed=12)
    p["q"].copy_(p2["q"])
    p["kv"].copy_(p2["kv"])
    graph.replay()
    eager = ours(p)
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    assert rel_l2(out, ref_attn(p)) < 2e-2


# FlashInferImpl dispatch on Gemma 4 31B's full-attention layer.
NUM_DECODES, DECODE_LEN, PREFILL_LENS, KV_LEN = 4, 4, (160, 97), 1530


def _impl():
    config = VllmConfig()
    config.scheduler_config.max_num_batched_tokens = 1024
    with set_current_vllm_config(config):
        return fi.FlashInferImpl(
            num_heads=32,
            head_size=D,
            scale=SM_SCALE,
            num_kv_heads=4,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="fp8",
        )


def _layer():
    def scale(value: float) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.float32, device=DEV)

    return SimpleNamespace(
        _q_scale=scale(Q_SCALE),
        _k_scale=scale(K_SCALE),
        _v_scale=scale(V_SCALE),
        _q_scale_float=Q_SCALE,
        _k_scale_float=K_SCALE,
        _v_scale_float=V_SCALE,
        _o_scale_float=None,
    )


def _step(seed=0):
    num_prefills = len(PREFILL_LENS)
    num_reqs = NUM_DECODES + num_prefills
    blocks = math.ceil(KV_LEN / PAGE)
    g = torch.Generator(device="cpu").manual_seed(seed)
    block_table = (
        torch.randperm(num_reqs * blocks, generator=g)
        .to(torch.int32)
        .view(num_reqs, blocks)
        .to(DEV)
    )
    kv_lens = [KV_LEN - r for r in range(num_reqs)]
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32, device=DEV)
    decode = fi.FlashInferTrtllmAPIDecode(
        kernel=fi.FlashInferDecodeKernel.TRTLLM_GEN,
        block_tables=block_table[:NUM_DECODES],
        seq_lens=seq_lens[:NUM_DECODES],
        max_seq_len=KV_LEN,
        q_len_per_req=DECODE_LEN,
    )
    cu_q = torch.tensor([0, *torch.tensor(PREFILL_LENS).cumsum(0).tolist()])
    prefill_pages = [math.ceil(k / PAGE) for k in kv_lens[NUM_DECODES:]]
    cu_kv = torch.tensor([0, *torch.tensor(prefill_pages).cumsum(0).tolist()])
    prefill = fi.TRTLLMPrefill(
        block_tables=block_table[NUM_DECODES:],
        seq_lens=seq_lens[NUM_DECODES:],
        cum_seq_lens_q=cu_q.to(torch.int32).to(DEV),
        cum_seq_lens_kv=cu_kv.to(torch.int32).to(DEV),
        max_q_len=max(PREFILL_LENS),
        max_seq_len=KV_LEN,
    )
    num_decode_tokens = NUM_DECODES * DECODE_LEN
    num_tokens = num_decode_tokens + sum(PREFILL_LENS)
    metadata = fi.FlashInferMetadata(
        kv_cache_layout=KVCacheLayout.LBHNC,
        num_actual_tokens=num_tokens,
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64, device=DEV),
        q_data_type_prefill=FP8,
        q_data_type_decode=FP8,
        num_decodes=NUM_DECODES,
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_prefills,
        num_prefill_tokens=sum(PREFILL_LENS),
        causal=True,
        prefill=prefill,
        decode=decode,
    )
    kv_cache = (torch.randn(num_reqs * blocks, 4, PAGE, 2 * D, generator=g) * 2).to(FP8)
    query = (torch.randn(num_tokens + 3, 32, D, generator=g) * 2).to(FP8)
    return metadata, kv_cache.view(torch.uint8).to(DEV), query.to(DEV)


def _forward(impl, metadata, kv_cache, query, dtype=torch.bfloat16):
    output = torch.zeros(query.shape, dtype=dtype, device=DEV)
    impl.forward(_layer(), query, None, None, kv_cache, metadata, output)
    return output


def test_flashinfer_impl_switches_prefill_kernel(monkeypatch):
    impl = _impl()
    assert impl.h512_2cta_prefill
    calls = []
    prefill = h512.prefill
    monkeypatch.setattr(
        h512,
        "prefill",
        lambda *a, **k: calls.append(k.get("zero_tail", True)) or prefill(*a, **k),
    )
    metadata, kv_cache, query = _step()
    decode_tokens = metadata.num_decode_tokens
    rows = slice(decode_tokens, metadata.num_actual_tokens)

    h512.set_enabled(False)
    trt = _forward(impl, metadata, kv_cache, query)
    assert not calls
    h512.set_enabled(True)
    out = _forward(impl, metadata, kv_cache, query)
    assert calls == [True]
    assert not out.isnan().any()
    # Decode rows keep trtllm-gen; prefill rows match it.
    assert rel_l2(out[:decode_tokens], trt[:decode_tokens].float()) < 1e-3
    assert rel_l2(out[rows], trt[rows].float()) < 3e-2
    # KV-sharing layers skip redundant tail-zeroing.
    impl.kv_sharing_target_layer_name = "model.layers.5.self_attn.attn"
    _forward(impl, metadata, kv_cache, query)
    assert calls == [True, False]
    impl.kv_sharing_target_layer_name = None
    # The switch flips back live.
    h512.set_enabled(False)
    again = _forward(impl, metadata, kv_cache, query)
    assert rel_l2(again[rows], trt[rows].float()) < 1e-3
    assert len(calls) == 2


def test_flashinfer_impl_keeps_trtllm_for_ineligible_calls(monkeypatch):
    impl = _impl()
    monkeypatch.setattr(h512, "prefill", lambda *a, **k: pytest.fail("h512 ran"))
    metadata, kv_cache, query = _step()
    # Fused FP8 output (attn + quant fusion) stays on trtllm-gen.
    output = torch.zeros(query.shape, dtype=FP8, device=DEV)
    scale = torch.ones(1, dtype=torch.float32, device=DEV)
    impl.forward(_layer(), query, None, None, kv_cache, metadata, output, scale)
    # So do 64-token pages.
    out = torch.empty(1, dtype=torch.bfloat16)
    for cache, page_size in (
        (kv_cache.view(-1, 4, 2 * PAGE, 2 * D), 64),
        (kv_cache, 32),
    ):
        views = impl._get_kv_cache_views(cache, metadata.kv_cache_layout)
        assert views.kv[0].shape[2] == page_size
        assert h512.can_run(query, *views.kv, out) == (page_size == PAGE)
