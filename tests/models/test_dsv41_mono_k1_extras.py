# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 mono layers on CDNA4 with random weights, against the paths
they must match bit for bit:

- K1's index projections (`stages.ixp`): an index source's layer run with
  `ixp` (K1 computes the compressor's kv_score and the indexer's weights_proj)
  has the same outputs as without it, bit for bit, and K1's projections match
  `torch.mm` of the layer's normed input.
- Tag-free peer words at TP2 and TP8 (`MonoBuild.dense_seam` / `tp4_tuned`):
  the tuned layers match the generic builds (tagged words) bit for bit, and
  no tag-free wait gives up (the sticky error word stays 0). At TP2 the DSpark
  draft's tuned layers (128 experts, top 3, a 192-row window) do too.
- The sticky error word: each runner (the target's, the DSpark draft's)
  asserts its own once a step, at the first layer it launches, and K1's index
  projections flag the same word.

Every case runs the eager step, then the same step captured in a CUDA graph
and replayed, merged K2 + K1 chains where the runner merges the width."""

import pytest
import ray
import torch

from vllm.platforms import current_platform

from ..utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)

HIDDEN, HC, MIX = 5120, 4, 24
HEAD_DIM, NOPE = 512, 448
WINDOW, TOPK, SWA_BLOCK, CACHE_BLOCK = 128, 512, 32, 128
PLAIN_ROW = 512
NL = 2  # layers of a chain: a merged K2(0) + K1(1) where the width merges
REPLAYS = 3
# (requests, rows a request) of the target's steps: 6, 12 and 24 rows
TARGET = [(1, 6), (2, 6), (4, 6)]
KV_RTOL = 1e-5  # fp32 sums in another order
W_RTOL = 4e-3  # bf16 outputs


def _on_cdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 4


def _merge_widths(tp: int) -> tuple[int, ...]:
    # mono_decode.MERGE_WIDTHS of the target
    if tp == 2:
        return (6, 12, 18, 24)
    return tuple(sorted({*(6 * n for n in range(1, 9)), 7, 14})) if tp in (4, 8) else ()


# ---------------------------------------------------------------- step inputs


def _paged_cache(num_blocks: int, block: int, device) -> torch.Tensor:
    return torch.zeros((num_blocks, block, PLAIN_ROW), dtype=torch.uint8, device=device)


def _rope(kv: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor):
    cs = cos_sin[positions.long()]
    cos, sin = cs[:, :32], cs[:, 32:]
    x = kv.float()
    e, o = x[:, NOPE::2].clone(), x[:, NOPE + 1 :: 2].clone()
    x[:, NOPE::2] = e * cos - o * sin
    x[:, NOPE + 1 :: 2] = e * sin + o * cos
    return x.to(torch.bfloat16)


def _write_rows(cache, block: int, slots: torch.Tensor, kv: torch.Tensor) -> None:
    slots = slots.to(kv.device).long()
    q = kv.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    cache[slots // block, slots % block] = q.view(torch.uint8)


def _normed_kv(n: int, kv_norm: torch.Tensor, g, device) -> torch.Tensor:
    x = torch.randn(n, HEAD_DIM, generator=g).to(device)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)) * kv_norm.float()
    return x.to(torch.bfloat16)


def _decode_step(
    ratio: int, R: int, T: int, kv_norm, cos_sin, seed: int, window: int = WINDOW
) -> dict:
    """A decode step of `R` requests x `T` rows over plain fp8 KV rows: its
    SWA window and, for a compressed layer, the compressed cache and top-k."""
    g = torch.Generator().manual_seed(seed)
    dev = kv_norm.device
    ctx = [int(c) for c in torch.randint(2000, 40000, (R,), generator=g)]
    M = R * T
    spans = [
        (max(0, c - window - T) // SWA_BLOCK, (c + T - 1) // SWA_BLOCK) for c in ctx
    ]
    n_swa = 1 + sum(hi - lo + 1 for lo, hi in spans)
    perm = (torch.randperm(n_swa - 1, generator=g) + 1).tolist()
    bt = torch.zeros(R, max(hi for _, hi in spans) + 1, dtype=torch.int64)
    for r, (lo, hi) in enumerate(spans):
        for lb in range(lo, hi + 1):
            bt[r, lb] = perm.pop()
    swa = _paged_cache(n_swa, SWA_BLOCK, dev)

    def slot(r: int, p: int) -> int:
        return int(bt[r, p // SWA_BLOCK]) * SWA_BLOCK + p % SWA_BLOCK

    pos = [ctx[r] + t for r in range(R) for t in range(T)]
    t2r = [r for r in range(R) for _ in range(T)]
    swa_idx = torch.full((M, window), -1, dtype=torch.int32)
    swa_len = torch.zeros(M, dtype=torch.int32)
    for i in range(M):
        ps = range(max(pos[i] - window + 1, 0), pos[i] + 1)
        swa_idx[i, : len(ps)] = torch.tensor([slot(t2r[i], p) for p in ps])
        swa_len[i] = len(ps)
    hist = [
        (r, p) for r in range(R) for p in range(max(0, ctx[r] - window - T), ctx[r])
    ]
    hp = torch.tensor([p for _, p in hist], device=dev)
    kv = _rope(_normed_kv(len(hist), kv_norm, g, dev), hp, cos_sin)
    _write_rows(swa, SWA_BLOCK, torch.tensor([slot(r, p) for r, p in hist]), kv)
    step = dict(
        positions=torch.tensor(pos, dtype=torch.int64, device=dev),
        slot_mapping=torch.tensor(
            [slot(t2r[i], pos[i]) for i in range(M)], dtype=torch.int64, device=dev
        ),
        token_to_req=torch.tensor(t2r, dtype=torch.int32, device=dev),
        swa_indices=swa_idx.to(dev),
        swa_lens=swa_len.to(dev),
        swa_cache=swa,
    )
    entries = CACHE_BLOCK // ratio
    lens = [(c + T) // ratio for c in ctx]
    nblk = [-(-n // entries) for n in lens]
    perm = (torch.randperm(sum(nblk), generator=g) + 1).tolist()
    cbt = torch.zeros(R, max(nblk), dtype=torch.int32)
    for r in range(R):
        for b in range(nblk[r]):
            cbt[r, b] = perm.pop()
    comp = _paged_cache(1 + sum(nblk), entries, dev)
    for r in range(R):
        idx = torch.arange(lens[r])
        slots = cbt[r, idx // entries].long() * entries + idx % entries
        kv = _rope(_normed_kv(lens[r], kv_norm, g, dev), (idx * ratio).to(dev), cos_sin)
        _write_rows(comp, entries, slots, kv)
    topk = torch.full((M, TOPK), -1, dtype=torch.int32)
    for i in range(M):
        cand = (pos[i] + 1) // ratio
        n = min(cand, TOPK)
        topk[i, :n] = torch.randperm(cand, generator=g)[:n].to(torch.int32)
    step.update(topk=topk.to(dev), comp_cache=comp, comp_block_table=cbt.to(dev))
    return step


def _layer_weights(
    tp: int, rank: int, device, seed: int, ratio: int, layer_id: int, experts: int = 0
):
    """One target layer's random weights on this rank (replicated tensors alike
    on every rank, TP shards of their own), and its kv_norm and RoPE table."""
    from vllm.models.deepseek_v41.amd.mono.runner import AttnWeights, MonoLayerWeights
    from vllm.models.deepseek_v41.amd.mono.stages.dims import Dims as MoeDims
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import EXPERTS

    EXPERTS = experts or EXPERTS  # noqa: N806 (the DSpark draft's 128)
    g = torch.Generator().manual_seed(seed)
    gs = torch.Generator().manual_seed(seed + 1 + rank)
    gd = torch.Generator(device=device).manual_seed(seed + 7 + rank)
    d = MoeDims(tp)
    H, G = 64 // tp, 8 // tp

    def mx8(n, k, gen):
        w = torch.randn(n, k, generator=gen).clamp(-6, 6).to(torch.float8_e4m3fn)
        s = torch.randint(
            118, 123, (n // 32, k // 32), generator=gen, dtype=torch.uint8
        )
        return w.to(device), s.to(device)

    def u8(shape, lo, hi):
        return torch.randint(
            lo, hi, shape, generator=gd, dtype=torch.uint8, device=device
        )

    def f32(*shape, s=1.0, gen=g):
        return (torch.randn(*shape, generator=gen) * s).to(device)

    wqkv, wqkv_s = mx8(1792, HIDDEN, g)
    ang = torch.rand(65536, 32, generator=g) * 6.28
    cos_sin = torch.cat([ang.cos(), ang.sin()], 1).float().to(device)
    kv_norm = (1 + f32(512, s=0.1)).bfloat16()
    one = torch.ones(1, dtype=torch.float32, device=device)
    wq_b, wq_b_s = mx8(H * 512, 1280, gs)
    wo_a, wo_a_s = mx8(G * 1024, H // G * 512, gs)
    wo_b, wo_b_s = mx8(HIDDEN, G * 1024, gs)
    sgu, sgu_s = mx8(2 * d.sh_inter, HIDDEN, gs)
    sw2, sw2_s = mx8(HIDDEN, d.sh_inter, gs)
    w13 = u8((EXPERTS, 2 * d.inter, HIDDEN // 2), 0, 256)
    w2 = u8((EXPERTS, HIDDEN, d.inter // 2), 0, 256)
    pad = d.inter - d.inter_real
    if pad:
        for half in (0, d.inter):
            w13[:, half + d.inter_real : half + d.inter] = 0
        w2[..., d.inter_real // 2 :] = 0
    fp4 = torch.float4_e2m1fn_x2
    attn = AttnWeights(
        layer_id=layer_id, ratio=ratio, wqkv=wqkv, wqkv_scale=wqkv_s,
        q_norm=(1 + f32(1280, s=0.1)).bfloat16(), kv_norm=kv_norm, wq_b=wq_b,
        wq_b_scale=wq_b_s, wo_a=wo_a, wo_a_scale=wo_a_s, wo_b=wo_b,
        wo_b_scale=wo_b_s, attn_sink=f32(H, gen=gs), cos_sin=cos_sin,
        kv_scale=one, q_scale=one, q_scale_inv=one,
    )  # fmt: skip
    mw = MonoLayerWeights(
        attn=attn,
        hc_attn_fn=f32(MIX, HC * HIDDEN, s=0.01),
        hc_attn_scale=f32(3, s=0.5).abs() + 0.5, hc_attn_base=f32(MIX, s=0.1),
        attn_norm=(1 + f32(HIDDEN, s=0.1)).bfloat16(),
        hc_ffn_fn=f32(MIX, HC * HIDDEN, s=0.01),
        hc_ffn_scale=f32(3, s=0.5).abs() + 0.5, hc_ffn_base=f32(MIX, s=0.1),
        ffn_norm=(1 + f32(HIDDEN, s=0.1)).bfloat16(),
        gate_w=f32(EXPERTS, HIDDEN, s=0.02).bfloat16(), bias=f32(EXPERTS, s=0.02),
        w13=w13.view(fp4), w13_s=u8((EXPERTS * 2 * d.inter, HIDDEN // 32), 118, 122),
        w2=w2.view(fp4), w2_s=u8((EXPERTS * HIDDEN, d.down_scale_cols), 118, 122),
        sgu=sgu, sgu_s=sgu_s, sw2=sw2, sw2_s=sw2_s,
    )  # fmt: skip
    return mw, kv_norm, cos_sin


def _inputs(M: int, device, seed: int):
    gi = torch.Generator().manual_seed(seed)
    res = torch.randn(M, HC, HIDDEN, generator=gi)
    res = (res * torch.rsqrt(res.pow(2).mean(-1, keepdim=True))).bfloat16()
    x = (torch.randn(M, HIDDEN, generator=gi) * 0.5).bfloat16()
    comb = torch.rand(M, HC, HC, generator=gi) + 0.1
    for _ in range(20):
        comb = comb / comb.sum(-1, keepdim=True)
        comb = comb / comb.sum(-2, keepdim=True)
    post = torch.sigmoid(torch.randn(M, HC, 1, generator=gi)) * 2
    pre = torch.sigmoid(torch.randn(M, HC, generator=gi)) + 1e-6
    return [t.to(device) for t in (x, res, post, comb, pre)]


def _chain(runner, mws, s, inputs, merges, select=None, ixp=None):
    """The step through the `NL` layers (merged where `merges`)."""
    x, r, p, c, q = inputs
    o = None
    for li, mw in enumerate(mws):
        o = runner.forward(
            mw, x, r, p, c, q, s["positions"], s["slot_mapping"], s["swa_cache"],
            s["swa_indices"], s["swa_lens"], s["token_to_req"],
            topk_indices=s["topk"], comp_cache=s["comp_cache"],
            comp_block_table=s["comp_block_table"],
            defer=merges and li < NL - 1,
            select=None if select is None else select(li),
            **({} if ixp is None else {"ixp": ixp[li]}),
        )  # fmt: skip
        x, r, p, c, q = o
    assert o is not None
    return [t.clone() for t in o] + [s["swa_cache"].clone()]


def _eager_and_replayed(fn, swa: torch.Tensor):
    """`fn`'s outputs eagerly, then from a CUDA graph of it (replayed)."""
    swa0 = swa.clone()
    eager = fn()
    torch.accelerator.synchronize()
    swa.copy_(swa0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outs = fn()
    for _ in range(REPLAYS):
        swa.copy_(swa0)
        g.replay()
    torch.accelerator.synchronize()
    replayed = [t.clone() for t in outs]
    swa.copy_(swa0)
    return eager, replayed


# ---------------------------------------------------------------- K1 index projections


def _none_select(li: int):
    return lambda nrm, qr, qx=None: None


def _ixp_case(runner, mws, ixw, s, inputs, rank: int) -> None:
    """One step width: K1's projections against torch.mm (eagerly), then the
    chain with them against the chain without, eagerly and replayed."""
    M = inputs[0].shape[0]
    merges = runner.merges(M)
    ref, ref_g = _eager_and_replayed(
        lambda: _chain(runner, mws, s, inputs, merges, select=_none_select),
        s["swa_cache"],
    )
    swa0 = s["swa_cache"].clone()
    checks: list[tuple[float, float]] = []

    def check(li: int):
        def sel(nrm, qr, qx=None):
            kv, w = runner.ixp_outs(M, 1024, 32)
            rkv = torch.mm(nrm, ixw[li][0].T, out_dtype=torch.float32)
            rw = torch.mm(nrm, ixw[li][1].T).float()
            checks.append(
                (
                    ((kv - rkv).abs().max() / rkv.abs().max()).item(),
                    ((w.float() - rw).abs().max() / rw.abs().max()).item(),
                )
            )

        return sel

    _chain(runner, mws, s, inputs, merges, select=check, ixp=ixw)
    torch.accelerator.synchronize()
    s["swa_cache"].copy_(swa0)
    assert len(checks) == NL, checks
    for kv_err, w_err in checks:
        assert kv_err < KV_RTOL and w_err < W_RTOL, (M, checks)
    got, got_g = _eager_and_replayed(
        lambda: _chain(runner, mws, s, inputs, merges, select=_none_select, ixp=ixw),
        s["swa_cache"],
    )
    for name, a, b in (("eager", got, ref), ("graph", got_g, ref_g)):
        for i, (x, y) in enumerate(zip(a, b)):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), (
                f"rank {rank} M {M} {name}: output {i} differs"
            )
    # no part wait gave up (`stages.ixp` flags the runner's sticky word)
    assert int(runner.err_word().item()) == 0


def _check_ixp(rank: int, tp: int, device) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.amd.mono.runner import DSV41MonoLayer

    runner = DSV41MonoLayer(
        tp, rank, get_tp_group().cpu_group, device, plain_fp8_kv=True,
        merge_widths=_merge_widths(tp),
    )  # fmt: skip
    ratio = 2
    layers = [
        _layer_weights(tp, rank, device, 5000 + 10 * i, ratio, 2 + i) for i in range(NL)
    ]
    mws = [w[0] for w in layers]
    kv_norm, cos_sin = layers[0][1], layers[0][2]
    gx = torch.Generator(device=device).manual_seed(99)
    # (kv_score weight, weights_proj weight): the compressor's 1024 rows at
    # ratio 2, the indexer's 32 heads
    ixw = [
        (
            (torch.randn(1024, HIDDEN, generator=gx, device=device) * 0.02).bfloat16(),
            (torch.randn(32, HIDDEN, generator=gx, device=device) * 0.02).bfloat16(),
        )
        for _ in range(NL)
    ]
    for R, T in TARGET:
        M = R * T
        s = _decode_step(ratio, R, T, kv_norm, cos_sin, 7 + ratio + 10 * M)
        _ixp_case(runner, mws, ixw, s, _inputs(M, device, 11 + M), rank)


@ray.remote(num_gpus=1, max_calls=1)
def _ixp_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        _check_ixp(rank, tp_size, device)


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.timeout(1800, method="thread")
def test_k1_index_projections_match(monkeypatch: pytest.MonkeyPatch, tp: int):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("flydsl")
    multi_process_parallel(monkeypatch, tp, 1, _ixp_worker)


# ---------------------------------------------------------------- tag-free words


def _both(generic, runner, mws, s, inputs):
    """The chain on the generic and on the tuned runner, eager and replayed."""
    M = inputs[0].shape[0]
    ref, ref_g = _eager_and_replayed(
        lambda: _chain(generic, mws, s, inputs, generic.merges(M)), s["swa_cache"]
    )
    got, got_g = _eager_and_replayed(
        lambda: _chain(runner, mws, s, inputs, runner.merges(M)), s["swa_cache"]
    )
    return ref, ref_g, got, got_g


def _check_tag_free(rank: int, tp: int, device) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.amd.mono.layer import dense_err_offset
    from vllm.models.deepseek_v41.amd.mono.runner import DSV41MonoLayer

    group = get_tp_group().cpu_group
    kw = dict(plain_fp8_kv=True, merge_widths=_merge_widths(tp))
    runner = DSV41MonoLayer(tp, rank, group, device, **kw)
    # the generic builds: the tagged peer words, the bit-for-bit reference
    generic = DSV41MonoLayer(tp, rank, group, device, generic=True, **kw)
    off = dense_err_offset(tp)
    assert runner.peer.bytes is not None
    err = runner.peer.bytes[off : off + 4].view(torch.int32)
    for ratio in (0, 2):
        layers = [
            _layer_weights(tp, rank, device, 6000 + 10 * i, ratio, 2 + i)
            for i in range(NL)
        ]
        mws = [w[0] for w in layers]
        kv_norm, cos_sin = layers[0][1], layers[0][2]
        for R, T in TARGET:
            M = R * T
            b = runner.build(M, ratio)
            # the shorter pre-MoE chain: ratio-2 layers on the two-group ug split
            tuned = ratio == 2 and b.ug_groups == 2
            assert b.dense_seam and b.tp4_tuned == tuned, (M, ratio)
            assert not generic.build(M, ratio).dense_seam
            s = _decode_step(max(ratio, 1), R, T, kv_norm, cos_sin, 17 + 10 * M)
            if not ratio:
                s.update(topk=None, comp_cache=None, comp_block_table=None)
            inputs = _inputs(M, device, 23 + M)
            ref, ref_g, got, got_g = _both(generic, runner, mws, s, inputs)
            assert int(err.item()) == 0, (
                f"rank {rank} ratio {ratio} M {M}: wait gave up"
            )
            for name, a, c in (("eager", got, ref), ("graph", got_g, ref_g)):
                for i, (x, y) in enumerate(zip(a, c)):
                    assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), (
                        f"rank {rank} ratio {ratio} M {M} {name}: output {i} differs"
                    )
    if tp == 2:
        _check_tp2_draft(rank, device, err)


def _check_tp2_draft(rank: int, device, err) -> None:
    """The DSpark draft's layers at TP2 (as `mono_decode._mono_runner` builds
    them): tuned, tag-free and merged where the target's would be, bit for bit
    against the generic builds."""
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.amd import mono_decode as md
    from vllm.models.deepseek_v41.amd.mono.layer import DRAFT_ROUTING
    from vllm.models.deepseek_v41.amd.mono.runner import DSV41MonoLayer

    group = get_tp_group().cpu_group
    experts, topk = DRAFT_ROUTING
    kw = dict(
        experts=experts, topk=topk, ug_groups=md.DRAFT_UG_GROUPS, swa_width=192,
        plain_fp8_kv=True, merge_widths=md.MERGE_WIDTHS[(2, True)],
    )  # fmt: skip
    runner = DSV41MonoLayer(2, rank, group, device, **kw)
    generic = DSV41MonoLayer(2, rank, group, device, generic=True, **kw)
    layers = [
        _layer_weights(2, rank, device, 7000 + 10 * i, 0, 2 + i, experts=experts)
        for i in range(NL)
    ]
    mws = [w[0] for w in layers]
    kv_norm, cos_sin = layers[0][1], layers[0][2]
    for R in (1, 2, 4):
        M = 5 * R
        b = runner.build(M, 0)
        assert b.tuned and b.dense_seam and runner.merges(M), M
        assert not generic.build(M, 0).tuned
        s = _decode_step(1, R, 5, kv_norm, cos_sin, 31 + 10 * M, window=192)
        s.update(topk=None, comp_cache=None, comp_block_table=None)
        inputs = _inputs(M, device, 37 + M)
        ref, ref_g, got, got_g = _both(generic, runner, mws, s, inputs)
        assert int(err.item()) == 0, f"rank {rank} draft M {M}: wait gave up"
        for name, a, c in (("eager", got, ref), ("graph", got_g, ref_g)):
            for i, (x, y) in enumerate(zip(a, c)):
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), (
                    f"rank {rank} draft M {M} {name}: output {i} differs"
                )


@ray.remote(num_gpus=1, max_calls=1)
def _tag_free_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        _check_tag_free(rank, tp_size, device)


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
@pytest.mark.timeout(1800, method="thread")
@pytest.mark.parametrize("tp", [2, 8])
def test_tag_free_peer_words_match_generic(monkeypatch: pytest.MonkeyPatch, tp: int):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("flydsl")
    multi_process_parallel(monkeypatch, tp, 1, _tag_free_worker)


# ---------------------------------------------------------------- the sticky error word


class _Stop(Exception):
    """Raised past the check: the launches themselves are not under test."""


def _stop(*args, **kwargs):
    raise _Stop


def _checks_a_step(runner, layers, checks: list[bool], x) -> list[bool]:
    """The sticky-word checks of one step through `layers` (each stopped right
    after the check)."""
    checks.clear()
    for w in layers:
        with pytest.raises(_Stop):
            runner.forward(w, x, *([None] * 10))
    return list(checks)


def _check_err_words(rank: int, tp: int, device, monkeypatch) -> None:
    """Each runner asserts its own sticky word once a step, at the first layer
    it launches: the target's (layer 0) and the DSpark draft's, which has a
    peer buffer of its own and layer ids past the target's. K1's index
    projections flag the same word (`stages.ixp`)."""
    from types import SimpleNamespace

    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.amd import mono_decode as md
    from vllm.models.deepseek_v41.amd.mono.runner import DSV41MonoLayer

    group = get_tp_group().cpu_group
    target = DSV41MonoLayer(
        tp, rank, group, device, plain_fp8_kv=True, merge_widths=_merge_widths(tp)
    )
    # the draft runner as `mono_decode._mono_runner` builds it
    draft = DSV41MonoLayer(
        tp, rank, group, device, experts=128, topk=3,
        ug_groups=md.DRAFT_UG_GROUPS, swa_width=192, plain_fp8_kv=True,
        merge_widths=md.MERGE_WIDTHS.get((tp, True), ()),
    )  # fmt: skip
    # the draft's layers take tag-free words (the FFN seam) at these widths
    assert all(draft.build(5 * r, 0).dense_seam for r in (1, 2, 4))
    # K1's index projections flag the target's word
    w_kv = torch.zeros(1024, HIDDEN, dtype=torch.bfloat16, device=device)
    w_w = torch.zeros(32, HIDDEN, dtype=torch.bfloat16, device=device)
    assert int(target._ixp_block(w_kv, w_w)[5]) == target.err_word().data_ptr()
    # the two runners' words are their own
    assert target.err_word().data_ptr() != draft.err_word().data_ptr()

    checks: list[bool] = []
    monkeypatch.setattr(
        torch, "_assert_async", lambda cond, *a: checks.append(bool(cond.item()))
    )
    x = torch.zeros(12, HIDDEN, dtype=torch.bfloat16, device=device)
    # the draft's layer ids follow the target's
    for runner, first in ((target, 0), (draft, 64)):
        monkeypatch.setattr(runner, "merges", _stop)
        layers = [
            SimpleNamespace(attn=SimpleNamespace(layer_id=first + i)) for i in range(3)
        ]
        err = runner.err_word()
        assert _checks_a_step(runner, layers, checks, x) == [True], "one a step"
        err.fill_(1)  # a wait that gave up
        assert _checks_a_step(runner, layers, checks, x) == [False], "step fails"
        err.zero_()
        assert _checks_a_step(runner, layers, checks, x) == [True]


@ray.remote(num_gpus=1, max_calls=1)
def _err_word_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        _check_err_words(rank, tp_size, device, m)


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.timeout(600, method="thread")
def test_each_runner_asserts_its_sticky_word(monkeypatch: pytest.MonkeyPatch, tp: int):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("flydsl")
    multi_process_parallel(monkeypatch, tp, 1, _err_word_worker)
