# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The release DSpark draft's ``draft_post`` launch (o_proj + all-reduce +
residual add + RMSNorm + SwiGLU MLP + all-reduce + residual add + the next
RMSNorm) on MI355X against the ops vLLM runs, random weights at the draft's TP8
shapes (intermediate 14336 / 8): compile-only on one GPU, then eight GPUs: every
width up to MAX_S, the ranks agreeing bitwise, and a CUDA graph of a five-layer
chain replayed bit-identically."""

import importlib.util
import sys
import time
from dataclasses import replace

import pytest
import ray
import torch
import torch.distributed as dist
import torch.nn.functional as F
from vllm.platforms import current_platform

from tests.utils import (
    init_test_distributed_environment,
    multi_gpu_test,
    multi_process_parallel,
)

bf = torch.bfloat16
COS_MIN = 0.9999
INTER = 14336 // 8
EPS = 1e-5


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


needs_gfx950 = pytest.mark.skipif(
    not _on_gfx950(), reason="the draft monokernels need gfx950 (MI355X)"
)
needs_ll_allreduce = pytest.mark.skipif(
    importlib.util.find_spec("vllm.models.kimi_k3.amd.ops.ll_allreduce") is None,
    reason="the persistent Markov launch needs ops/ll_allreduce.py",
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return F.cosine_similarity(a, b, dim=0).item()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _randn(g, *shape, scale=1.0):
    return (torch.randn(*shape, generator=g, device=g.device) * scale).to(bf)


def _weights(rank: int, device, seed: int = 0):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    g = torch.Generator(device=device).manual_seed(1000 * seed + rank)
    # the norms are replicated: the same on every rank
    gn = torch.Generator(device=device).manual_seed(1000 * seed + 99)
    return {
        "w_o": _randn(g, dk.HIDDEN, dk.OK, scale=(dk.OK * dk.TP) ** -0.5),
        "w_pn": (1.0 + 0.1 * torch.randn(dk.HIDDEN, generator=gn, device=device)).to(
            bf
        ),
        "w_gu": _randn(g, 2 * INTER, dk.HIDDEN, scale=dk.HIDDEN**-0.5),
        "w_d": _randn(g, dk.HIDDEN, INTER, scale=(INTER * dk.TP) ** -0.5),
        "w_nn": (1.0 + 0.1 * torch.randn(dk.HIDDEN, generator=gn, device=device)).to(
            bf
        ),
    }


def _inputs(rank: int, device, s: int, seed: int = 0):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    g = torch.Generator(device=device).manual_seed(7 + seed)
    gr = torch.Generator(device=device).manual_seed(100 + 1000 * seed + rank)
    # the residual is the same on every rank; the attention rows are a rank's
    return _randn(gr, s, dk.OK), _randn(g, s, dk.HIDDEN)


def _all_reduce_fp32(t: torch.Tensor) -> torch.Tensor:
    """The ranks' bf16 partials summed in fp32, as vLLM's custom all-reduce."""
    t = t.float()
    dist.all_reduce(t)
    return t.to(bf)


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * r * w.float()).to(bf)


def _reference(attn, res_in, w):
    """The stock draft layer tail: o_proj -> all-reduce -> fused add +
    post_attention_layernorm -> gate_up -> SiluAndMul -> down -> all-reduce ->
    fused add + the next norm."""
    o = _all_reduce_fp32(F.linear(attn, w["w_o"]))
    res1 = (o.float() + res_in.float()).to(bf)
    x = _rms(res1, w["w_pn"], EPS)
    gu = F.linear(x, w["w_gu"])
    act = (F.silu(gu[:, :INTER].float()).to(bf).float() * gu[:, INTER:].float()).to(bf)
    d = _all_reduce_fp32(F.linear(act, w["w_d"]))
    res2 = (d.float() + res1.float()).to(bf)
    return res2, _rms(res2, w["w_nn"], EPS)


BS = 64  # the draft cache's block size


def _key(
    s: int,
    post: bool = True,
    pre: bool = False,
    timeline: bool = False,
    embed: bool = False,
):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    return dk.DraftPostBuild(
        tokens=s,
        inter=INTER,
        eps=EPS,
        out_eps=EPS,
        post=post,
        pre=pre,
        qk_eps=EPS,
        embed=embed,
        timeline=timeline,
    )


def _cos_sin(device, npos: int = 4096):
    """VLLM's neox RotaryEmbedding cache (theta 1e4, rotary dim 64) as the
    stock op reads it: [cos | sin] in bf16."""
    inv = 1.0 / (1e4 ** (torch.arange(0, 64, 2, device=device).float() / 64))
    f = torch.outer(torch.arange(npos, device=device).float(), inv)
    return torch.cat((f.cos(), f.sin()), dim=-1).to(bf)


def _pre_inputs(rank: int, device, s: int, seed: int = 0):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    g = torch.Generator(device=device).manual_seed(500 + 1000 * seed + rank)
    gn = torch.Generator(device=device).manual_seed(600 + seed)
    nblk = 16
    slots = torch.randperm(nblk * BS, generator=gn, device=device)[:s]
    if s > 2:
        slots[1] = -1  # a pad row: no cache write
    return {
        "w_qkv": _randn(g, dk.QKV_ROWS, dk.HIDDEN, scale=dk.HIDDEN**-0.5),
        "w_qn": (1.0 + 0.1 * torch.randn(64, generator=gn, device=device)).to(bf),
        "w_kn": (1.0 + 0.1 * torch.randn(64, generator=gn, device=device)).to(bf),
        "cos_sin": _cos_sin(device),
        "positions": torch.randint(
            0, 4096, (s,), generator=gn, device=device, dtype=torch.int64
        ),
        "slots": slots.to(torch.int64),
        "kv": torch.zeros(
            nblk, dk.KV_HEADS, BS, 2 * dk.HEAD_DIM, dtype=bf, device=device
        ),
        "q_out": torch.full(
            (s, dk.Q_HEADS, dk.HEAD_DIM), float("nan"), dtype=bf, device=device
        ),
    }


def _pre_reference(src, w_nn, p) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock next-layer head: input_layernorm -> qkv_proj -> q / k RMSNorm
    (vLLM's rms_norm rounding) -> neox RoPE on bf16 -> the cache write."""
    s = src.shape[0]
    qkv = F.linear(_rms(src, w_nn, EPS), p["w_qkv"])
    q = qkv[:, :768].reshape(s, 12, 64)
    k = qkv[:, 768:896].reshape(s, 2, 64)
    v = qkv[:, 896:].reshape(s, 2, 64)

    def head_norm(t, w):
        tf = t.float()
        r = torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + EPS)
        return ((tf * r).to(bf).float() * w.float()).to(bf)

    cs = p["cos_sin"][p["positions"]]
    c = cs[:, None, :32].float()
    sn = cs[:, None, 32:].float()

    def rope(t):
        x1, x2 = t[..., :32].float(), t[..., 32:].float()
        o1 = ((x1 * c).to(bf).float() - (x2 * sn).to(bf).float()).to(bf)
        o2 = ((x2 * c).to(bf).float() + (x1 * sn).to(bf).float()).to(bf)
        return torch.cat((o1, o2), dim=-1)

    q = rope(head_norm(q, p["w_qn"]))
    k = rope(head_norm(k, p["w_kn"]))
    kv = torch.zeros_like(p["kv"])
    for t in range(s):
        slot = int(p["slots"][t])
        if slot >= 0:
            kv[slot // BS, :, slot % BS, :64] = k[t]
            kv[slot // BS, :, slot % BS, 64:] = v[t]
    return q, kv


def _check_pre(p, q_ref, kv_ref, what):
    assert _cos(p["q_out"], q_ref) > COS_MIN, (what, _cos(p["q_out"], q_ref))
    assert _rel_l2(p["q_out"], q_ref) < 2e-2, what
    assert _cos(p["kv"], kv_ref) > COS_MIN, (what, _cos(p["kv"], kv_ref))
    assert torch.equal(p["kv"] == 0, kv_ref == 0), (what, "cache slots written")


def _fp8_cache(cache, slots, k_scale, v_scale):
    """Quantize the same BF16 K and V rows with vLLM's cache writer."""
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    result = torch.zeros_like(cache, dtype=torch.uint8)
    k, v = cache.transpose(1, 2).chunk(2, -1)
    kc, vc = result.view(torch.float8_e4m3fn).transpose(1, 2).chunk(2, -1)
    rows = slots.clamp_min(0)
    triton_reshape_and_cache_flash(
        k[rows // BS, rows % BS].contiguous(),
        v[rows // BS, rows % BS].contiguous(),
        kc,
        vc,
        slots,
        "fp8",
        k_scale,
        v_scale,
    )
    return result


@needs_gfx950
@torch.inference_mode()
def test_draft_fp8_context_matches_cache_writer() -> None:
    """Each layer uses its own scales and leaves the padded slots untouched."""
    from vllm.models.kimi_k3.amd.ops import ctx_kv_store

    g = torch.Generator(device="cuda").manual_seed(247)
    pos = torch.arange(17, device=g.device)
    args = (
        _randn(g, 17, 5, 2, 2, 64),
        pos,
        _randn(g, 5, 64),
        _cos_sin(g.device, 17),
        EPS,
        True,
    )
    caches = [
        torch.zeros(2, BS, 2, 128, device=g.device, dtype=bf).transpose(1, 2)
        for _ in range(5)
    ]
    packed = [torch.zeros_like(c, dtype=torch.uint8) for c in caches]
    slots = [(pos * 7 + i) % (2 * BS) for i in range(5)]
    for i, ids in enumerate(slots):
        ids[i] = -1
    scales = [
        (torch.tensor(2.0**i, device=g.device), torch.tensor(2.0**-i, device=g.device))
        for i in range(5)
    ]
    ctx_kv_store.store_context_kv(*args, caches, slots)
    ctx_kv_store.store_context_kv(*args, packed, slots, scales=scales)
    for i, cache in enumerate(caches):
        assert torch.equal(packed[i], _fp8_cache(cache, slots[i], *scales[i])), i


@needs_gfx950
def test_draft_post_compiles_without_launching() -> None:
    import os

    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        for s in range(1, dk.MAX_S + 1):
            for post, pre, emb in (
                (True, False, False),
                (False, True, False),
                (True, True, False),
                (False, True, True),
            ):
                launch = dk.build(_key(s, post, pre, embed=emb))
                launch(*[0] * len(dk.ABI.names), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old


def _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
    return device


def _launch(runner, w, attn, res_in, res_out, out, slot):
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    dk.draft_post_launch(
        _key(attn.shape[0]),
        attn=attn,
        res_in=res_in,
        res_out=res_out,
        out=out,
        slot=slot,
        **w,
        **runner.args(),
    )


@ray.remote(num_gpus=1, max_calls=1)
def _post_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import DraftRunner

    runner = DraftRunner(device, INTER)
    w = _weights(rank, device)
    for s in (7, 8, 14, 16, 1, 3, 6, 9):
        for slot in (0, 1):
            attn, res_in = _inputs(rank, device, s, seed=slot)
            res_out = torch.full_like(res_in, float("nan"))
            out = torch.full_like(res_in, float("nan"))
            runner.step_begin()
            _launch(runner, w, attn, res_in, res_out, out, slot)
            torch.accelerator.synchronize()
            ref_res, ref_out = _reference(attn, res_in, w)
            assert _rel_l2(res_out, ref_res) < 1e-2, (s, slot)
            cos = _cos(out, ref_out)
            assert cos > COS_MIN, (s, slot, cos)
            assert _rel_l2(out, ref_out) < 2e-2, (s, slot)
            for got in (res_out, out):
                outs = [torch.empty_like(got) for _ in range(tp_size)]
                dist.all_gather(outs, got)
                assert all(torch.equal(outs[0], o) for o in outs), "ranks disagree"

    # the next layer's head in the launch: the draft's first launch (the
    # embeddings), then a layer's tail + the next head
    from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

    for s in (7, 8, 14, 16, 3):
        attn, res_in = _inputs(rank, device, s)
        p = _pre_inputs(rank, device, s)
        runner.step_begin()
        dk.draft_post_launch(
            _key(s, post=False, pre=True),
            res_in=res_in,
            w_nn=w["w_nn"],
            pre=p,
            slot=0,
            **runner.args(),
        )
        torch.accelerator.synchronize()
        _check_pre(p, *_pre_reference(res_in, w["w_nn"], p), ("first", s))

        p = _pre_inputs(rank, device, s, seed=1)
        res_out = torch.full_like(res_in, float("nan"))
        runner.step_begin()
        dk.draft_post_launch(
            _key(s, pre=True),
            attn=attn,
            res_in=res_in,
            res_out=res_out,
            pre=p,
            slot=1,
            **w,
            **runner.args(),
        )
        torch.accelerator.synchronize()
        ref_res, _ = _reference(attn, res_in, w)
        assert _rel_l2(res_out, ref_res) < 1e-2, ("post+pre", s)
        _check_pre(p, *_pre_reference(res_out, w["w_nn"], p), ("post+pre", s))

        if s == NSPEC:
            # Repeat the fused tail + head with per-tensor E4M3 writes.
            ks = torch.tensor(0.125, device=device)
            vs = torch.tensor(3.0, device=device)
            packed = dict(
                p,
                kv=torch.zeros_like(p["kv"], dtype=torch.uint8),
                q_out=torch.empty_like(p["q_out"]),
                k_scale=ks,
                v_scale=vs,
            )
            runner.step_begin()
            dk.draft_post_launch(
                replace(_key(s, pre=True), kv_fp8=True),
                attn=attn,
                res_in=res_in,
                res_out=res_out,
                pre=packed,
                slot=1,
                **w,
                **runner.args(),
            )
            assert torch.equal(packed["q_out"], p["q_out"])
            ref_kv = _fp8_cache(p["kv"], p["slots"], ks, vs)
            assert torch.equal(packed["kv"], ref_kv)

        # the first launch gathering the embeddings (a replicated table): the
        # rows copied bitwise, the head bit-equal to the launch given the rows
        g = torch.Generator(device=device).manual_seed(77)
        table = _randn(g, 4096, dk.HIDDEN)
        ids = torch.randint(
            0, 4096, (s,), generator=g, device=device, dtype=torch.int32
        )
        rows = torch.full((s, dk.HIDDEN), float("nan"), dtype=bf, device=device)
        pe = _pre_inputs(rank, device, s, seed=2)
        pr = _pre_inputs(rank, device, s, seed=2)
        for p_, emb in ((pe, True), (pr, False)):
            runner.step_begin()
            dk.draft_post_launch(
                _key(s, post=False, pre=True, embed=emb),
                res_in=table if emb else table[ids.long()].contiguous(),
                ids=ids if emb else None,
                res_out=rows if emb else None,
                w_nn=w["w_nn"],
                pre=p_,
                slot=0,
                **runner.args(),
            )
            torch.accelerator.synchronize()
        assert torch.equal(rows, table[ids.long()]), ("embed rows", s)
        assert torch.equal(pe["q_out"], pr["q_out"]), ("embed q", s)
        assert torch.equal(pe["kv"], pr["kv"]), ("embed kv", s)
    assert not runner.health.any() and not runner.flags.any()

    # five layers chained in one graph (the epoch bump captured with it), as a
    # draft forward runs them, replayed: every replay gives the first's bits
    s = 7
    ws = [_weights(rank, device, seed=i) for i in range(5)]
    attn, res_in = _inputs(rank, device, s)
    res = [torch.empty_like(res_in) for _ in range(2)]
    outs = [torch.empty_like(res_in) for _ in range(2)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner.step_begin()
        r = res_in
        for i in range(5):
            _launch(runner, ws[i], attn, r, res[i % 2], outs[i % 2], i)
            r = res[i % 2]
    graph.replay()
    torch.accelerator.synchronize()
    want = outs[0].clone(), res[0].clone()
    # the eager chain gives the same bits
    r = res_in
    runner.step_begin()
    for i in range(5):
        _launch(runner, ws[i], attn, r, res[i % 2], outs[i % 2], i)
        r = res[i % 2]
    torch.accelerator.synchronize()
    assert torch.equal(outs[0], want[0]) and torch.equal(res[0], want[1])
    for _ in range(200):
        graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(outs[0], want[0]) and torch.equal(res[0], want[1])
    assert not runner.health.any() and not runner.flags.any()


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_draft_post_tp8_matches_vllm_ops_and_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _post_worker)


# ---------------------------------------------------------------- Markov
VOCAB = 163840
NSPEC = 7


@needs_gfx950
@torch.inference_mode()
def test_fused_top_p_matches_split_mask(monkeypatch) -> None:
    """A draft-length verify batch with tied logits and one unmasked row."""
    from vllm.v1.sample.ops import topk_topp_triton as topp

    from vllm.models.kimi_k3.amd import akr_sampling

    monkeypatch.setenv("K31_FUSED_TOPP", "1")
    g = torch.Generator(device="cuda").manual_seed(213)
    logits = _randn(g, NSPEC + 1, VOCAB, scale=4.0).float()
    p = torch.full((NSPEC + 1,), 0.95, device=g.device)
    p[-1] = 1.0
    saved = topp.split_top_p_override
    try:
        topp.split_top_p_override = None
        ref = topp.apply_top_k_top_p_triton(logits.clone(), None, p)
        installed = akr_sampling.install_top_p(VOCAB)
        try:
            from amd_kernels.sampling import top_p_mask_common as masks
        except ImportError:
            assert not installed
        else:
            supported = (
                hasattr(masks, "warmup_top_p_mask")
                and hasattr(masks, "top_p_mask_unsupported_reason")
                and masks.available()
                and (VOCAB,) in masks.top_p_mask_shapes()
            )
            assert installed == supported
        got = topp.apply_top_k_top_p_triton(logits, None, p)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
    finally:
        topp.split_top_p_override = saved


def _markov_spec(device, greedy: bool, seed: int = 0):
    """The DSpark speculator's state the Markov launches read, one request
    (random Markov weights at the release draft's shapes, the same on every
    rank: replicated)."""
    from types import SimpleNamespace

    g = torch.Generator(device=device).manual_seed(4242 + seed)
    w1 = _randn(g, VOCAB, 512, scale=0.05)
    w2 = _randn(g, VOCAB, 512, scale=0.05)
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=w1), markov_w2=SimpleNamespace(weight=w2)
    )
    ids = torch.randint(0, VOCAB, (16,), generator=g, device=device, dtype=torch.int32)
    return SimpleNamespace(
        num_speculative_steps=NSPEC,
        model=SimpleNamespace(model=SimpleNamespace(markov_head=head)),
        input_buffers=SimpleNamespace(input_ids=ids),
        _anchor_idx=torch.zeros(1, dtype=torch.int64, device=device),
        draft_tokens=torch.full((1, NSPEC), -1, dtype=torch.int64, device=device),
        sample_idx_mapping=torch.zeros(NSPEC, dtype=torch.int64, device=device),
        sample_pos=torch.arange(1000, 1000 + NSPEC, dtype=torch.int64, device=device),
        temperature=torch.ones(1, dtype=torch.float32, device=device),
        seeds=torch.full((1,), 1234 + seed, dtype=torch.int64, device=device),
        draft_logits=None
        if greedy
        else SimpleNamespace(
            values=torch.full((1, NSPEC, VOCAB), float("nan"), dtype=bf, device=device),
            row_mapping=None,
        ),
    )


def _fresh(spec):
    """``spec`` with its own output buffers (tokens, draft logits cache)."""
    from types import SimpleNamespace

    out = SimpleNamespace(**vars(spec))
    out.draft_tokens = torch.full_like(spec.draft_tokens, -1)
    if spec.draft_logits is not None:
        out.draft_logits = SimpleNamespace(
            values=torch.full_like(spec.draft_logits.values, float("nan")),
            row_mapping=None,
        )
    return out


def _markov_check(monkeypatch, tp_size, pp_size, rank, distributed_init_port, bench):
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm.models.kimi_k3.amd.ops import markov_sample
    from vllm.models.kimi_k3.amd.specialized_decode.draft import markov
    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import DraftRunner

    def gather(x):
        return tensor_model_parallel_all_gather(x, -1)

    runner = DraftRunner(device, INTER)
    nv = VOCAB // tp_size
    st = markov.MarkovState(
        device, NSPEC, nv, *runner.markov_mbox(markov.region_bytes(NSPEC, VOCAB))
    )

    def case(greedy, seed):
        spec = _markov_spec(device, greedy, seed)
        g = torch.Generator(device=device).manual_seed(99 + seed)
        # the gathered base logits (the same on every rank), this rank's shard
        base = _randn(g, NSPEC, VOCAB, scale=3.0)
        local = base[:, rank * nv : (rank + 1) * nv].contiguous()
        ref = _fresh(spec)
        assert markov_sample.run(
            ref, 1, base.view(1, NSPEC, VOCAB), (rank, tp_size, gather)
        )
        return spec, local, ref

    def same(got, ref):
        if not torch.equal(got.draft_tokens, ref.draft_tokens):
            return False
        return ref.draft_logits is None or torch.equal(
            got.draft_logits.values, ref.draft_logits.values
        )

    for greedy in (False, True):
        for seed in range(3):
            spec, local, ref = case(greedy, seed)
            sharded = _fresh(spec)
            assert markov_sample.run(
                sharded, 1, local.unsqueeze(0), (rank, tp_size, gather), local_base=True
            )
            assert same(sharded, ref), (greedy, seed, "local base logits")
            got = _fresh(spec)
            runner.step_begin()
            markov.run(got, st, local, runner.epoch, rank)
            torch.accelerator.synchronize()
            assert (got.draft_tokens >= 0).all(), (greedy, seed, got.draft_tokens)
            assert torch.equal(got.draft_tokens, ref.draft_tokens), (
                greedy, seed, got.draft_tokens, ref.draft_tokens,
            )  # fmt: skip
            assert same(got, ref), (greedy, seed, "draft logits differ")
            toks = [torch.empty_like(got.draft_tokens) for _ in range(tp_size)]
            dist.all_gather(toks, got.draft_tokens)
            assert all(torch.equal(toks[0], t) for t in toks), "ranks disagree"

    # one graph each (the epoch bump with it), replayed: every replay the same
    # tokens and draft logits
    for greedy in (False, True):
        spec, local, ref = case(greedy, 7)
        got = _fresh(spec)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            markov.run(got, st, local, runner.epoch, rank)
        bad = 0
        for _ in range(200):
            got.draft_tokens.fill_(-1)
            if got.draft_logits is not None:
                got.draft_logits.values.fill_(float("nan"))
            graph.replay()
            bad += not same(got, ref)
        assert bad == 0, f"greedy {greedy}: {bad} of 200 replays differ"
        if not bench:
            continue
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        dist.barrier()
        e0.record()
        for _ in range(100):
            graph.replay()
        e1.record()
        torch.accelerator.synchronize()
        if rank == 0:
            us = e0.elapsed_time(e1) * 1000 / 100
            kind = "greedy" if greedy else "probabilistic + cache"
            print(f"BENCH markov persistent ({kind}, 7 steps) us={us:.1f}", flush=True)
    if bench:
        # Ray forwards a worker's prints asynchronously: stay until they are out
        time.sleep(5)


@ray.remote(num_gpus=1, max_calls=1)
def _markov_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _markov_check(monkeypatch, tp_size, pp_size, rank, distributed_init_port, False)


@ray.remote(num_gpus=1, max_calls=1)
def _markov_bench_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _markov_check(monkeypatch, tp_size, pp_size, rank, distributed_init_port, True)


@needs_gfx950
@needs_ll_allreduce
@multi_gpu_test(num_gpus=8)
def test_markov_tp8_tokens_equal_the_stock_lever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The persistent Markov launch samples the stock lever's (MARKOV +
    MARKOVTP) tokens and draft logits bitwise, probabilistic and greedy, the
    ranks agree, and a captured graph replays them."""
    multi_process_parallel(monkeypatch, 8, 1, _markov_worker)


@needs_gfx950
@needs_ll_allreduce
@multi_gpu_test(num_gpus=8)
@pytest.mark.skipif(
    __import__("os").environ.get("DMONO_BENCH") != "1", reason="DMONO_BENCH=1 only"
)
def test_markov_tp8_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _markov_bench_worker)


def test_setup_markov_without_the_markov_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where ``draft/markov.py`` cannot be imported, ``setup_markov`` keeps the
    stock lever's sampling, the Markov launch off or on."""
    from vllm.models.kimi_k3.amd.specialized_decode import draft
    from vllm.models.kimi_k3.amd.specialized_decode.draft import runtime

    monkeypatch.setitem(sys.modules, f"{draft.__name__}.markov", None)
    monkeypatch.delattr(draft, "markov", raising=False)
    monkeypatch.setenv(runtime.MARKOV_ENV, "0")
    assert runtime.DraftMono.setup_markov(None, None) == f"{runtime.MARKOV_ENV} not 1"
    monkeypatch.setenv(runtime.MARKOV_ENV, "1")
    why = runtime.DraftMono.setup_markov(None, None)
    assert why is not None and why.startswith("no persistent Markov launch here")


@ray.remote(num_gpus=1, max_calls=1)
def _bench_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    """Us a layer: a graph of the epoch bump + five chained launches (their
    weights 5 x 88 MB, past the LLC), the mean of 100 replays."""
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.specialized_decode.draft.runtime import DraftRunner

    runner = DraftRunner(device, INTER)
    ws = [_weights(rank, device, seed=i) for i in range(5)]
    for s in (7, 8, 14, 16, 1):
        attn, res_in = _inputs(rank, device, s)
        res = [torch.empty_like(res_in) for _ in range(2)]
        outs = [torch.empty_like(res_in) for _ in range(2)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            r = res_in
            for i in range(5):
                _launch(runner, ws[i], attn, r, res[i % 2], outs[i % 2], i)
                r = res[i % 2]
        for _ in range(20):
            graph.replay()
        torch.accelerator.synchronize()
        dist.barrier()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(100):
            graph.replay()
        e1.record()
        torch.accelerator.synchronize()
        us = e0.elapsed_time(e1) * 1000 / 100 / 5
        if rank == 0:
            print(f"BENCH draft_post s={s} us_per_layer={us:.1f}", flush=True)
        if s not in (7, 14):
            continue
        # a forward's launches with the heads in them: the first (layer 0's
        # head), four tails + the next head, the last tail (no attention)
        from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

        ps = [_pre_inputs(rank, device, s, seed=i) for i in range(5)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            dk.draft_post_launch(
                _key(s, post=False, pre=True),
                res_in=res_in,
                w_nn=ws[0]["w_nn"],
                pre=ps[0],
                slot=0,
                **runner.args(),
            )
            r = res_in
            for i in range(5):
                last = i == 4
                dk.draft_post_launch(
                    _key(s, pre=not last),
                    attn=attn,
                    res_in=r,
                    res_out=res[i % 2],
                    out=outs[i % 2] if last else None,
                    pre=None if last else ps[i + 1],
                    slot=i + 1,
                    **ws[i],
                    **runner.args(),
                )
                r = res[i % 2]
        for _ in range(20):
            graph.replay()
        torch.accelerator.synchronize()
        dist.barrier()
        e0.record()
        for _ in range(100):
            graph.replay()
        e1.record()
        torch.accelerator.synchronize()
        us = e0.elapsed_time(e1) * 1000 / 100
        if rank == 0:
            print(
                f"BENCH heads chain s={s} us_per_forward={us:.1f} "
                f"(6 launches, {us / 5:.1f} a layer)",
                flush=True,
            )
        # the timeline builds in the same graph of five launches (each its
        # stamps): each point's CTAs from the launch's earliest CTA start,
        # after 20 warm replays
        from vllm.models.kimi_k3.amd.specialized_decode.draft import kernel as dk

        tls = [
            torch.zeros(dk.BLOCKS * dk.TL_POINTS, dtype=torch.int64, device=device)
            for _ in range(5)
        ]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            r = res_in
            for i in range(5):
                dk.draft_post_launch(
                    _key(s, timeline=True),
                    attn=attn,
                    res_in=r,
                    res_out=res[i % 2],
                    out=outs[i % 2],
                    slot=i,
                    tl=tls[i],
                    **ws[i],
                    **runner.args(),
                )
                r = res[i % 2]
        for _ in range(20):
            graph.replay()
        torch.accelerator.synchronize()
        if rank == 0:
            prev_end = None
            for i in (1, 2, 3):
                st = tls[i].view(dk.BLOCKS, dk.TL_POINTS).cpu()
                t0 = st[:, 0][st[:, 0] > 0].min()
                row = []
                for k in range(dk.TL_POINTS):
                    v = st[:, k][st[:, k] > 0]
                    if v.numel():
                        d = (v - t0).float() / 100
                        row.append(f"{k}:{d.median():.1f}/{d.max():.1f}")
                end = st.max()
                gap = (t0 - prev_end).item() / 100 if prev_end is not None else 0.0
                prev_end = end
                print(
                    f"BENCH graph timeline layer {i} gap {gap:.1f} us, "
                    "point:median/max " + " ".join(row),
                    flush=True,
                )
    assert not runner.health.any() and not runner.flags.any()
    time.sleep(5)


@needs_gfx950
@multi_gpu_test(num_gpus=8)
@pytest.mark.skipif(
    __import__("os").environ.get("DMONO_BENCH") != "1", reason="DMONO_BENCH=1 only"
)
def test_draft_post_tp8_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _bench_worker)
