# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3's MonoKernels on MI355X against the ops vLLM runs for the same
spec-verify step, random weights in the checkpoint's formats at TP8 shapes:

- K1 (one GPU): AttnRes -> in_proj -> f_b -> conv -> KDA recurrence -> gated
  norm, the conv / SSM state updates and a block-write layer's block store.
- K2 (eight GPUs): o_proj + all-reduce + the MLP AttnRes + the latent MoE. The
  MoE is compared on the kernel's own MLP input, where routing cannot differ.
  Then a CUDA graph of K2 replayed 300 times, bit-identical, and a stalled rank
  (the fault hook): every rank's launch finishes and the output rank's flags
  fail the step.
- M1a (AttnRes -> qkv_a / g_proj -> q / kv RMSNorm + the fp8 KV write -> q_b
  -> fp4 W_UK -> the DCP query gather) and M1b (the a2a LSE combine -> fp4
  W_UV -> the gate): one GPU, then TP8 + DCP8 with a graph of two MLA layers
  (M1a -> M1b -> K2) replayed.
"""

from functools import partial

import pytest
import ray
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from vllm.platforms import current_platform

from tests.utils import (
    init_test_distributed_environment,
    multi_gpu_test,
    multi_process_parallel,
)

bf = torch.bfloat16
COS_MIN = 0.9999


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


needs_gfx950 = pytest.mark.skipif(
    not _on_gfx950(), reason="the K3 mono kernels need gfx950 (MI355X)"
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return F.cosine_similarity(a, b, dim=0).item()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _randn(g, *shape, scale=1.0, dtype=bf):
    return (torch.randn(*shape, generator=g, device=g.device) * scale).to(dtype)


# ---------------------------------------------------------------- K1


def _kda_inputs(nb: int, nacc: int, dim_first: bool, S: int, L: int):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
        HD,
        HIDDEN,
        NH,
        NPROJ,
        PROJ,
        QKV,
    )

    g = torch.Generator(device="cuda").manual_seed(0)
    R = S // L
    slots = S + 4
    sl = 3 + (L - 1)
    w = {
        "prefix": _randn(g, S, HIDDEN, scale=2.0),
        "delta": _randn(g, S, HIDDEN, scale=0.5),
        "blocks": _randn(g, S, 8, HIDDEN, scale=2.0),
        "ares_nw": (1 + _randn(g, HIDDEN, scale=0.1, dtype=torch.float32)).to(bf),
        "ares_qk": _randn(g, HIDDEN, scale=0.05),
        "in_nw": (1 + _randn(g, HIDDEN, scale=0.1, dtype=torch.float32)).to(bf),
        "w_in": _randn(g, NPROJ, HIDDEN, scale=0.02),
        "w_fb": _randn(g, PROJ, HD, scale=0.08),
        "conv_w": _randn(g, QKV, 4, scale=0.4, dtype=torch.float32),
        "a_log": _randn(g, NH, scale=0.5, dtype=torch.float32),
        "dt_bias": _randn(g, PROJ, scale=0.5, dtype=torch.float32),
        "on_w": (1 + _randn(g, HD, scale=0.1, dtype=torch.float32)).to(bf),
    }
    w["w_in"][NPROJ - 4 :].zero_()
    # vLLM packs a layer's conv and SSM state in one padded page: strided slots
    pad = _randn(g, slots, NH * HD * HD + 24576, scale=0.05, dtype=torch.float32)
    w["rstate"] = pad[:, : NH * HD * HD].view(slots, NH, HD, HD)
    conv = _randn(g, slots, QKV * sl + 4096)[:, : QKV * sl]
    if dim_first:
        w["conv_state"] = conv.view(slots, QKV, sl)
    else:
        w["conv_state"] = conv.view(slots, sl, QKV).transpose(-1, -2)
    w["st_idx"] = torch.arange(3, 3 + S, dtype=torch.int32, device="cuda").view(R, L)
    # the requests' accepted counts differ, from nacc on
    w["num_acc"] = torch.tensor(
        [1 + (nacc - 1 + r) % L for r in range(R)], dtype=torch.int32, device="cuda"
    )
    return w


def _kda_reference(w, nb: int, S: int, L: int, write_idx: int):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
    from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
        HD,
        NH,
        PROJ,
        QKV,
    )

    prefix, blocks = w["prefix"].clone(), w["blocks"].clone()
    x = attn_res(
        prefix,
        w["delta"],
        blocks,
        w["ares_nw"],
        w["ares_qk"],
        w["in_nw"],
        nb,
        write_idx,
        1e-5,
        1e-5,
    )
    proj = F.linear(x, w["w_in"])
    mixed_qkv, g2, f_a, beta = proj.split([QKV, PROJ, HD, NH + 4], dim=-1)[:4]
    g1 = F.linear(f_a, w["w_fb"])
    conv_state, rstate = w["conv_state"].clone(), w["rstate"].clone()
    qsl = torch.arange(0, S + 1, L, dtype=torch.int32, device="cuda")
    conv = causal_conv1d_update(
        mixed_qkv.contiguous(),
        conv_state,
        w["conv_w"],
        None,
        activation="silu",
        conv_state_indices=w["st_idx"][:, 0].contiguous(),
        num_accepted_tokens=w["num_acc"],
        query_start_loc=qsl,
        max_query_len=L,
        validate_data=False,
        out=torch.empty_like(mixed_qkv),
    )
    q, k, v = (
        rearrange(t, "n (h d) -> 1 n h d", d=HD) for t in conv.split(PROJ, dim=-1)
    )
    core = torch.empty(1, S, NH, HD, dtype=bf, device="cuda")
    fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        raw_g=rearrange(g1, "n (h d) -> 1 n h d", d=HD),
        raw_beta=beta[:, :NH].unsqueeze(0),
        A_log=w["a_log"],
        dt_bias=w["dt_bias"],
        lower_bound=-5.0,
        initial_state=rstate,
        cu_seqlens=qsl,
        ssm_state_indices=w["st_idx"],
        num_accepted_tokens=w["num_acc"],
        uniform_sequence_length=L,
        out=core,
    )
    with set_current_vllm_config(VllmConfig()):
        norm = FusedRMSNormGated(HD, activation="sigmoid").cuda()
    norm.weight.data = w["on_w"].clone()
    out = norm.forward_cuda(core, rearrange(g2, "n (h d) -> 1 n h d", d=HD))
    return {
        "prefix": prefix,
        "blocks": blocks,
        "conv_state": conv_state,
        "rstate": rstate,
        "core": out.reshape(S, PROJ),
    }


# (rows, tokens a request): the widths of concurrency 1 .. 16 at 1 + 3 or 1 + 7
# speculative tokens
K1_SHAPES = [(8, 8), (16, 8), (16, 4), (16, 16), (4, 4), (32, 8), (64, 4), (64, 16)]


@needs_gfx950
@pytest.mark.parametrize("S, L", K1_SHAPES)
@pytest.mark.parametrize("dim_first", [True, False])
@pytest.mark.parametrize("nacc", [1, 3])
@pytest.mark.parametrize("write", [False, True])
def test_k1_matches_vllm_ops(
    S: int, L: int, dim_first: bool, nacc: int, write: bool
) -> None:
    """K1 against attn_res -> in_proj -> f_b -> causal_conv1d_update ->
    fused_recurrent_kda -> FusedRMSNormGated on one spec-verify step (S / L
    requests of L tokens), including the state each step leaves behind."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
        PROJ,
        KdaPreBuild,
        kda_pre,
        scratch_bytes,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    nb = 4
    # a block-write layer appends block nb (block_write_idx == prev_valid_blocks)
    write_idx = nb if write else -1
    w = _kda_inputs(nb, nacc, dim_first, S, L)
    ref = _kda_reference(w, nb, S, L, write_idx)

    key = KdaPreBuild(
        tokens=S,
        qlen=L,
        nblocks=nb,
        delta=True,
        state_len=w["conv_state"].size(-1),
        write_idx=write_idx,
    )
    prefix, blocks = w["prefix"].clone(), w["blocks"].clone()
    conv_state, rstate = w["conv_state"].clone(), w["rstate"].clone()
    core = torch.zeros(S, PROJ, dtype=bf, device="cuda")
    health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    kda_pre(
        key,
        prefix=prefix,
        delta=w["delta"],
        blocks=blocks,
        ares_nw=w["ares_nw"],
        ares_qk=w["ares_qk"],
        in_nw=w["in_nw"],
        w_in=w["w_in"],
        w_fb=w["w_fb"],
        conv_w=w["conv_w"],
        conv_state=conv_state,
        a_log=w["a_log"],
        dt_bias=w["dt_bias"],
        on_w=w["on_w"],
        rstate=rstate,
        st_idx=w["st_idx"],
        num_acc=w["num_acc"],
        core_out=core,
        scratch=torch.zeros(scratch_bytes(key), dtype=torch.uint8, device="cuda"),
        layer=0,
        epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
        health=health,
        alarm=flags.data_ptr(),
    )
    torch.accelerator.synchronize()
    assert not health.any() and not flags.any()

    torch.testing.assert_close(prefix, ref["prefix"], atol=0, rtol=0)
    torch.testing.assert_close(blocks, ref["blocks"], atol=0, rtol=0)
    # the conv output feeds the recurrence in fp32 here, bf16 in the reference
    errs = {
        "conv_state": _rel_l2(conv_state, ref["conv_state"]),
        "rstate": _rel_l2(rstate, ref["rstate"]),
        "core": _rel_l2(core, ref["core"]),
    }
    assert errs["conv_state"] < 1e-3 and errs["rstate"] < 1e-3, errs
    assert _cos(core, ref["core"]) > COS_MIN, errs


@needs_gfx950
@pytest.mark.parametrize("S, L", [(8, 8), (16, 4), (64, 16)])
@pytest.mark.parametrize("dim_first", [True, False])
@pytest.mark.parametrize("nacc", [1, 3])
def test_k1_stream_states_bit_exact(S: int, L: int, dim_first: bool, nacc: int) -> None:
    """VLLM_K31_BEAT_KDAK1's K1 (non-temporal per-token state snapshots) only
    changes the stores' cache policy: every output and state matches the
    default build bit for bit. An equivalence check only: it cannot see the
    cache policy itself (a build that dropped the NT store would pass too);
    that is an ISA check (FLYDSL_DUMP_IR=1: the snapshot buffer_store carries
    nt sc1 in the _ns kernel only)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
        PROJ,
        KdaPreBuild,
        kda_pre,
        scratch_bytes,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    nb = 4
    w = _kda_inputs(nb, nacc, dim_first, S, L)

    def run(stream_states: bool) -> dict:
        key = KdaPreBuild(
            tokens=S,
            qlen=L,
            nblocks=nb,
            delta=True,
            state_len=w["conv_state"].size(-1),
            stream_states=stream_states,
        )
        out = {
            "prefix": w["prefix"].clone(),
            "blocks": w["blocks"].clone(),
            "conv_state": w["conv_state"].clone(),
            "rstate": w["rstate"].clone(),
            "core": torch.zeros(S, PROJ, dtype=bf, device="cuda"),
        }
        health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
        flags = torch.zeros(1, dtype=torch.int32, device="cuda")
        kda_pre(
            key,
            prefix=out["prefix"],
            delta=w["delta"],
            blocks=out["blocks"],
            ares_nw=w["ares_nw"],
            ares_qk=w["ares_qk"],
            in_nw=w["in_nw"],
            w_in=w["w_in"],
            w_fb=w["w_fb"],
            conv_w=w["conv_w"],
            conv_state=out["conv_state"],
            a_log=w["a_log"],
            dt_bias=w["dt_bias"],
            on_w=w["on_w"],
            rstate=out["rstate"],
            st_idx=w["st_idx"],
            num_acc=w["num_acc"],
            core_out=out["core"],
            scratch=torch.zeros(scratch_bytes(key), dtype=torch.uint8, device="cuda"),
            layer=0,
            epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
            health=health,
            alarm=flags.data_ptr(),
        )
        torch.accelerator.synchronize()
        assert not health.any() and not flags.any()
        return out

    ref, got = run(False), run(True)
    # the snapshots really were written (and so compared)
    assert not torch.equal(ref["rstate"], w["rstate"])
    for name in ref:
        assert torch.equal(got[name], ref[name]), name


def _k1_launch(w, key, st_idx, ring=None):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
        PROJ,
        kda_pre,
        scratch_bytes,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    S = key.tokens
    out = {
        "prefix": w["prefix"].clone(),
        "blocks": w["blocks"].clone(),
        # the strided page views, copied with their layout
        "conv_state": w["conv_state"].clone(),
        "rstate": w["rstate"].clone(),
        "core": torch.zeros(S, PROJ, dtype=bf, device="cuda"),
    }
    health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    kda_pre(
        key,
        prefix=out["prefix"],
        delta=w["delta"],
        blocks=out["blocks"],
        ares_nw=w["ares_nw"],
        ares_qk=w["ares_qk"],
        in_nw=w["in_nw"],
        w_in=w["w_in"],
        w_fb=w["w_fb"],
        conv_w=w["conv_w"],
        conv_state=out["conv_state"],
        a_log=w["a_log"],
        dt_bias=w["dt_bias"],
        on_w=w["on_w"],
        rstate=out["rstate"],
        st_idx=st_idx,
        num_acc=torch.ones(st_idx.size(0), dtype=torch.int32, device="cuda"),
        core_out=out["core"],
        scratch=torch.zeros(scratch_bytes(key), dtype=torch.uint8, device="cuda"),
        layer=0,
        epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
        health=health,
        alarm=flags.data_ptr(),
        ring=ring,
    )
    torch.accelerator.synchronize()
    assert not health.any() and not flags.any()
    return out


@needs_gfx950
@pytest.mark.parametrize("S, L", [(8, 8), (16, 8), (16, 4), (4, 4)])
def test_k1_ring_matches_full_state(S: int, L: int) -> None:
    """ReplaySSM K1: the same outputs and conv state as K1 writing a state a
    token, the state left alone, and the ring folded for random accepted
    counts equal to the state K1 wrote at the last accepted token."""
    from types import SimpleNamespace

    from vllm.models.kimi_k3.amd.ops.kda_replayssm import (
        KDAReplaySSMCommitContext,
        KDAReplaySSMRing,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
        HD,
        NH,
        KdaPreBuild,
    )

    R = S // L
    w = _kda_inputs(4, 1, False, S, L)
    key = KdaPreBuild(
        tokens=S, qlen=L, nblocks=4, delta=True, state_len=w["conv_state"].size(-1)
    )
    full = _k1_launch(w, key, w["st_idx"])
    ring = KDAReplaySSMRing.allocate(R, NH, L, HD, bf, torch.device("cuda"))
    ring_key = KdaPreBuild(
        tokens=S,
        qlen=L,
        nblocks=4,
        delta=True,
        state_len=w["conv_state"].size(-1),
        ring=True,
    )
    st_idx = w["st_idx"][:, :1].contiguous()
    rep = _k1_launch(w, ring_key, st_idx, ring)

    for name in ("prefix", "blocks", "core", "conv_state"):
        torch.testing.assert_close(rep[name], full[name], atol=0, rtol=0, msg=name)
    torch.testing.assert_close(rep["rstate"], w["rstate"], atol=0, rtol=0)

    g = torch.Generator().manual_seed(S + L)
    accepted = torch.randint(1, L + 1, (R,), generator=g).to(torch.int32)
    accepted[0] = L
    layer = SimpleNamespace(
        kv_cache=(rep["conv_state"].transpose(-1, -2), rep["rstate"]),
        replayssm_ring=ring,
    )
    ctx = KDAReplaySSMCommitContext.create([layer], spec_query_len=L, max_num_reqs=R)
    qsl = torch.arange(0, S + 1, L, dtype=torch.int32, device="cuda")
    ctx.commit(accepted.cuda(), st_idx[:, 0], qsl)
    torch.accelerator.synchronize()
    errs = []
    for r in range(R):
        n = int(accepted[r])
        slot, want_slot = int(st_idx[r, 0]), int(w["st_idx"][r, n - 1])
        errs.append(_rel_l2(rep["rstate"][slot], full["rstate"][want_slot]))
        torch.testing.assert_close(
            rep["conv_state"][slot, :, :3],
            full["conv_state"][slot, :, n - 1 : n + 2],
            atol=0,
            rtol=0,
        )
    print(f"K1 ring S={S} L={L}: folded vs K1 per-token state rel L2 {max(errs):.3g}")
    assert max(errs) < 1e-5, errs


# ---------------------------------------------------------------- M1a (MLA)


def _rms(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(bf)


def _mla_inputs(S: int, nb: int, rank: int = 0, ranks: int = 1):
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import HIDDEN
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import (
        ENTRY,
        GROWS,
        KVL,
        NH,
        NOPE,
        QB,
        QKV_A,
        QL,
    )

    g = torch.Generator(device="cuda").manual_seed(0)  # replicated
    gr = torch.Generator(device="cuda").manual_seed(300 + rank)  # TP shards
    w = {
        "prefix": _randn(g, S, HIDDEN, scale=2.0),
        "delta": _randn(g, S, HIDDEN, scale=0.5),
        "blocks": _randn(g, S, 8, HIDDEN, scale=2.0),
        "ares_nw": (1 + _randn(g, HIDDEN, scale=0.1, dtype=torch.float32)).to(bf),
        "ares_qk": _randn(g, HIDDEN, scale=0.05),
        "in_nw": (1 + _randn(g, HIDDEN, scale=0.1, dtype=torch.float32)).to(bf),
        "w_qkv": _randn(g, QKV_A, HIDDEN, scale=0.02),
        "w_g": _randn(gr, GROWS, HIDDEN, scale=0.02),
        "q_nw": (1 + _randn(g, QL, scale=0.1, dtype=torch.float32)).to(bf),
        "kv_nw": (1 + _randn(g, KVL, scale=0.1, dtype=torch.float32)).to(bf),
        "w_qb": _randn(gr, QB, QL, scale=0.03),
    }
    # W_UK as vLLM's MLA keeps it: rows (n, h) quantized by aiter, the scales
    # column-major: W_K (12, 512, 64) strides (64, 768, 1), its scales (1, 12, 6144)
    uk = _randn(gr, KVL * NH, NOPE, scale=0.1)
    wq, ws = dynamic_mxfp4_quant(uk)
    w["w_k"] = wq.view(torch.uint8).unflatten(0, (KVL, NH)).transpose(0, 1)
    w["w_k_scale"] = ws.view(torch.uint8).unflatten(0, (KVL, NH)).transpose(0, 1)
    # hybrid page alignment: entries dense, blocks strided; a token another
    # DCP rank's (slot -1): every other one, or t % ranks != rank
    bs, nblk = 16, 2 * S // 16 + 2
    # finite E4M3 bytes (0x7f is NaN)
    pages = torch.randint(
        0,
        0x70,
        (nblk, bs * ENTRY + 512),
        dtype=torch.uint8,
        device="cuda",
        generator=gr,
    )
    w["kv_cache"] = pages[:, : bs * ENTRY].view(nblk, bs, ENTRY)
    perm = torch.randperm(nblk * bs, device="cuda", generator=gr)[:S]
    if ranks == 1:
        perm[1::2] = -1
    else:
        perm[torch.arange(S, device="cuda") % ranks != rank] = -1
    w["slots"] = perm.to(torch.int64)
    return w


def _mla_reference(w, nb: int):
    from vllm.platforms import current_platform

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import (
        KVL,
        NH,
        NOPE,
        QL,
        ROPE,
    )

    fp8 = current_platform.fp8_dtype()
    prefix, blocks = w["prefix"].clone(), w["blocks"].clone()
    x = attn_res(
        prefix,
        w["delta"],
        blocks,
        w["ares_nw"],
        w["ares_qk"],
        w["in_nw"],
        nb,
        -1,
        1e-5,
        1e-5,
    )
    qkv = F.linear(x, w["w_qkv"])
    q_c, kv_c, k_pe = qkv.split([QL, KVL, ROPE], -1)
    q_c, kv_c = _rms(q_c, w["q_nw"], 1e-6), _rms(kv_c, w["kv_nw"], 1e-6)
    q = F.linear(q_c, w["w_qb"]).view(-1, NH, NOPE + ROPE)
    q_nope, q_pe = q.split([NOPE, ROPE], -1)
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    ql = rocm_aiter_ops.batched_gemm_a16wfp4(
        q_nope.transpose(0, 1),
        w["w_k"],
        w["w_k_scale"],
        transpose_bm=True,
        prequant=True,
        y_scale=one,
    )
    qb = torch.cat([ql, q_pe], -1)
    q8 = qb.float().clamp(-448, 448).to(fp8)
    cache = w["kv_cache"].clone()
    entry = torch.cat([kv_c, k_pe], -1).float().clamp(-448, 448).to(fp8)
    flat = cache.view(-1, cache.size(1), cache.size(2))
    for t, s in enumerate(w["slots"].tolist()):
        if s >= 0:
            flat[s // cache.size(1), s % cache.size(1)] = entry[t].view(torch.uint8)
    gate = F.linear(x, w["w_g"]).sigmoid()
    return {
        "prefix": prefix, "blocks": blocks, "q": q8, "qb": qb, "cache": cache,
        "gate": gate,
    }  # fmt: skip


def _fp8_f(t):
    from vllm.platforms import current_platform

    return t.view(current_platform.fp8_dtype()).float()


@needs_gfx950
@pytest.mark.parametrize("qbf16", [False, True])
@pytest.mark.parametrize("S", [4, 8, 16, 32, 64])
def test_m1a_single_gpu_matches_vllm_ops(S: int, qbf16: bool) -> None:
    """M1a at DCP1 (ranks = 1: no gather, no peer memory) against attn_res ->
    qkv_a -> q / kv RMSNorm -> q_b -> aiter's fp4 W_UK -> the fp8 query (bf16
    with ``qbf16``, M1c's), the fp8 cache rows and the gate."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import (
        ENTRY,
        GROWS,
        KVL,
        NH,
        MlaPreBuild,
        mla_pre,
        scratch_bytes,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    nb = 4
    w = _mla_inputs(S, nb)
    ref = _mla_reference(w, nb)
    key = MlaPreBuild(tokens=S, nblocks=nb, delta=True, ranks=1, qbf16=qbf16)
    prefix, blocks, cache = (
        w["prefix"].clone(),
        w["blocks"].clone(),
        w["kv_cache"].clone(),
    )
    q = torch.zeros(S, NH, ENTRY, dtype=bf if qbf16 else torch.uint8, device="cuda")
    gate = torch.zeros(S, GROWS, dtype=bf, device="cuda")
    health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    mla_pre(
        key,
        prefix=prefix,
        delta=w["delta"],
        blocks=blocks,
        ares_nw=w["ares_nw"],
        ares_qk=w["ares_qk"],
        in_nw=w["in_nw"],
        w_qkv=w["w_qkv"],
        w_g=w["w_g"],
        q_nw=w["q_nw"],
        kv_nw=w["kv_nw"],
        w_qb=w["w_qb"],
        w_k=w["w_k"],
        w_k_scale=w["w_k_scale"],
        kv_cache=cache,
        slots=w["slots"],
        gate_out=gate,
        q_out=q,
        scratch=torch.zeros(scratch_bytes(key), dtype=torch.uint8, device="cuda"),
        peers=None,
        rank=0,
        layer=3,
        epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
        health=health,
        alarm=flags.data_ptr(),
    )
    torch.accelerator.synchronize()
    assert not health.any() and not flags.any()

    torch.testing.assert_close(prefix, ref["prefix"], atol=0, rtol=0)
    torch.testing.assert_close(blocks, ref["blocks"], atol=0, rtol=0)
    # GEMV sums differ from hipBLASLt's / aiter's in order only: an fp8 or bf16
    # value now and then lands one step off
    if qbf16:
        # bf16 values a bf16 step off now and then, the same elementwise
        # rounding as the fp8 path's before its quant
        rq = ref["qb"].float()
        assert _rel_l2(q[..., :KVL].float(), rq[..., :KVL]) < 1e-2
        assert _rel_l2(q[..., KVL:].float(), rq[..., KVL:]) < 1e-2
        assert _cos(q.float(), rq) > 0.9999
        q = ref["q"].view(torch.uint8)  # the fp8 checks below: vacuous
    errs = {
        "gate": _rel_l2(gate, ref["gate"]),
        "q_nope": _rel_l2(_fp8_f(q[..., :KVL]), ref["q"][..., :KVL].float()),
        "q_pe": _rel_l2(_fp8_f(q[..., KVL:]), ref["q"][..., KVL:].float()),
        "cache": _rel_l2(_fp8_f(cache), _fp8_f(ref["cache"])),
        "q_same": (q == ref["q"].view(torch.uint8)).float().mean().item(),
        "cache_same": (cache == ref["cache"]).float().mean().item(),
    }
    assert errs["gate"] < 1e-2 and errs["cache"] < 2e-2, errs
    assert errs["q_nope"] < 3e-2 and errs["q_pe"] < 3e-2, errs
    assert _cos(_fp8_f(q), ref["q"].float()) > 0.999, errs
    # rows of unstored tokens (slot -1) untouched
    assert errs["cache_same"] > 0.99, errs


def _a2a_combine(o, lse, seq_lens, qsl, q: int):
    """``_dcp_a2a_pack_send`` + ``_dcp_a2a_unpack_combine`` for one rank's heads,
    every rank's partials stacked: o [R, S, 12, 512], lse [R, S, 12], each
    sender's local KV lengths seq_lens [R, requests]."""
    S = o.size(1)
    t = torch.arange(S, device=o.device)
    empty = (seq_lens[:, t // q] == 0) | (t >= qsl[S // q])
    lse = lse.masked_fill(empty.unsqueeze(-1), float("-inf"))
    lse = torch.where(lse.isnan() | (lse == float("inf")), float("-inf"), lse)
    m = lse.max(0).values
    m = torch.where(m == float("-inf"), 0.0, m)
    glse = (lse - m).exp().sum(0).log() + m
    w = (lse - glse).exp().nan_to_num(0.0)
    p = torch.where(w.unsqueeze(-1) == 0, 0.0, o.float())
    return (p * w.unsqueeze(-1)).sum(0).to(bf)


def _mla_back_inputs(S: int, q: int, R: int, rank: int = 0):
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import (
        GROWS,
        KVL,
        NH,
    )

    g = torch.Generator(device="cuda").manual_seed(1 + rank)
    nreq = S // q
    w = {
        # AITER's padded 128-head outputs, viewed to the gathered heads
        "o": _randn(g, S, 128, KVL, scale=0.5)[:, : R * NH],
        "lse": (torch.randn(S, 128, generator=g, device="cuda") * 3)[:, : R * NH],
        "gate": torch.rand(S, GROWS, generator=g, device="cuda").to(bf),
        # the first request with no local KV (when there are others)
        "seq_lens": torch.randint(
            1, 900, (nreq,), dtype=torch.int32, device="cuda", generator=g
        ),
        "qsl": torch.arange(0, S + 1, q, dtype=torch.int32, device="cuda"),
    }
    # a request this rank holds none of, and with ranks, one no rank holds
    if nreq > 1:
        w["seq_lens"][rank % nreq] = 0
    if R > 1 and nreq > 2:
        w["seq_lens"][-1] = 0
    uv = _randn(g, 128 * NH, KVL, scale=0.05)
    wq, ws = dynamic_mxfp4_quant(uv)
    # (12, 128, 256) dense rows a head; the scales column-major as vLLM keeps them
    w["w_v"] = wq.view(torch.uint8).view(NH, 128, KVL // 2)
    w["w_v_scale"] = ws.view(torch.uint8).unflatten(0, (NH, 128))
    return w


def _uv_gate(lat, w):
    """The gate times vLLM's ``_v_up_proj`` (aiter's fp4 W_UV)."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import NH

    S = lat.size(0)
    out = torch.empty(S, NH, 128, dtype=bf, device=lat.device)
    rocm_aiter_ops.batched_gemm_a16wfp4(
        lat.transpose(0, 1),
        w["w_v"],
        w["w_v_scale"],
        out,
        transpose_bm=True,
        prequant=True,
        y_scale=None,
    )
    return out.view(S, -1) * w["gate"]


def _mla_back_reference(w):
    """DCP1: AITER's output is the latent (vLLM's ``_v_up_proj`` input)."""
    return _uv_gate(w["o"], w)


@needs_gfx950
@pytest.mark.parametrize("S, q", [(4, 4), (8, 4), (16, 4), (32, 4), (64, 4), (64, 8)])
def test_m1b_single_gpu_matches_vllm_ops(S: int, q: int) -> None:
    """M1b at DCP1 (ranks = 1: no LSE, no peer memory): AITER's strided
    output -> aiter's fp4 W_UV -> the gate."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import GROWS
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla_back import (
        MlaPostBuild,
        mla_post,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    w = _mla_back_inputs(S, q, 1)
    ref = _mla_back_reference(w)
    health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    core = torch.zeros(S, GROWS, dtype=bf, device="cuda")
    mla_post(
        MlaPostBuild(tokens=S, qlen=q, ranks=1),
        o=w["o"],
        lse=None,
        seq_lens=w["seq_lens"],
        qsl=w["qsl"],
        w_v=w["w_v"],
        w_v_scale=w["w_v_scale"],
        gate=w["gate"],
        core=core,
        peers=None,
        rank=0,
        layer=5,
        epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
        health=health,
        alarm=flags.data_ptr(),
    )
    torch.accelerator.synchronize()
    assert not health.any() and not flags.any()
    err = _rel_l2(core, ref)
    assert err < 1e-2 and _cos(core, ref) > COS_MIN, err


def _mla_attn_reference(qb, kv8, idx, lens, q, scale):
    """fp32 causal MLA decode a request: [S, 12, 512] (a request with no KV 0)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import KVL

    out, p0 = [], 0
    for r, n in enumerate(lens):
        qq = qb[r * q : (r + 1) * q].float()
        if n == 0:
            out.append(qq.new_zeros(q, qq.size(1), KVL))
            continue
        kv = kv8[idx[p0 : p0 + n].long()].float()
        p0 += n
        sc = torch.einsum("thd,kd->thk", qq, kv) * scale
        lim = n - q + torch.arange(q, device=qq.device)
        pos = torch.arange(n, device=qq.device)
        sc = sc.masked_fill(pos[None, None] > lim[:, None, None], -torch.inf)
        out.append(torch.einsum("thk,kd->thd", sc.softmax(-1), kv[:, :KVL]))
    return torch.cat(out)


@needs_gfx950
@pytest.mark.parametrize(
    "q, lens",
    [(8, [8704]), (8, [3000, 0]), (4, [5000, 17, 9000, 64]), (8, [9]), (8, [40000])],
)
def test_m1c_m1b_splits_single_gpu(q: int, lens: list) -> None:
    """M1c (``mla_attn``: bf16 query, fp8 KV, the splits' partials) against
    fp32 attention, and M1b's ``splits`` combine -> W_UV -> the gate against
    the partials merged in torch."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla_attn as m
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import (
        ENTRY,
        GROWS,
        NH,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla_back import (
        MlaPostBuild,
        mla_post,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    S = q * len(lens)
    g = torch.Generator(device="cuda").manual_seed(7)
    ntok = 200_000
    kv8 = (torch.randn(ntok, ENTRY, generator=g, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    idx = torch.randperm(ntok, generator=g, device="cuda")[: sum(lens)].int()
    indptr = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()],
                          dtype=torch.int32, device="cuda")  # fmt: skip
    qb = _randn(g, S, NH, ENTRY, scale=0.5)
    scale, kv_scale = 1.0 / 192**0.5, 0.75
    key = m.MlaAttnBuild(tokens=S, qlen=q)
    so, sl = m.partial_shapes(key)
    po = torch.empty(so, dtype=bf, device="cuda")
    pl = torch.empty(sl, dtype=torch.float32, device="cuda")
    m.mla_attn(key, q=qb, kv=kv8, pages=idx, indptr=indptr, part_o=po, part_lse=pl,
               scale=scale, kv_scale=kv_scale)  # fmt: skip
    att = _mla_attn_reference(qb, kv8, idx, lens, q, scale * kv_scale) * kv_scale
    # the partials merged in torch: a request's splits only (the rest unwritten;
    # an empty request's lse is -inf: 0 weight)
    per = so[0] // len(lens)
    lat = []
    for r in range(len(lens)):
        lo, ll = (
            po[r * per : (r + 1) * per, r * q : (r + 1) * q],
            pl[r * per : (r + 1) * per, r * q : (r + 1) * q],
        )
        e = (ll - ll.amax(0).nan_to_num(neginf=0.0)).exp()
        lat.append(
            (lo.float() * e[..., None]).sum(0) / e.sum(0).clamp_min(1e-30)[..., None]
        )
    lat = torch.cat(lat)
    assert _rel_l2(lat, att) < 5e-3
    # W_UV quantizes the latent to mxfp4: compare at the same latent
    w = _mla_back_inputs(S, q, 1)
    ref = _uv_gate(lat.to(bf), w)
    health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    core = torch.zeros(S, GROWS, dtype=bf, device="cuda")
    mla_post(
        MlaPostBuild(tokens=S, qlen=q, ranks=1, splits=m.splits(q)),
        o=po[0], lse=pl[0], seq_lens=indptr.diff().int(), qsl=w["qsl"],
        w_v=w["w_v"], w_v_scale=w["w_v_scale"], gate=w["gate"], core=core,
        peers=None, rank=0, layer=5,
        epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
        health=health, alarm=flags.data_ptr(),
    )  # fmt: skip
    torch.accelerator.synchronize()
    assert not health.any() and not flags.any()
    assert torch.isfinite(core.float()).all()
    err = _rel_l2(core, ref)
    assert err < 1e-2 and _cos(core, ref) > COS_MIN, err


# ---------------------------------------------------------------- K2 / MoE


def _situ(g, u):
    g, u = g.float(), u.float()
    a = (2.0 * torch.tanh(g * 0.25)) * (1.0 + torch.tanh(g * 0.5))
    return (a * (25.0 * torch.tanh(u * 0.04))).to(bf)


def _all_reduce_fp32(t: torch.Tensor) -> torch.Tensor:
    """The ranks' bf16 partials summed in fp32, as vLLM's custom all-reduce."""
    t = t.float()
    dist.all_reduce(t)
    return t.to(bf)


def _moe_reference(x, mw, rank: int):
    """KimiMoE's decode path on ``x``: sigmoid router + bias top-16, the latent
    down, aiter's MXFP4 experts, the latent all-reduce + RMSNorm, this rank's
    up_proj rows into the shared experts' output, the final all-reduce."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages.moe import (
        SI,
        TOPK,
        UP_N,
    )

    sig = torch.sigmoid(torch.mm(x.float(), mw["w_gate"].float().t()))
    ids = torch.topk(sig + mw["bias"], TOPK, dim=-1, sorted=True).indices
    wts = sig.gather(-1, ids)
    wts = wts / wts.sum(-1, keepdim=True)
    gu = F.linear(x, mw["w_sgu"])
    shared = F.linear(_situ(gu[:, :SI], gu[:, SI:]), mw["w_sd"])
    y = fused_moe(
        F.linear(x, mw["w_ld"]),
        mw["w13"],
        mw["w2"],
        wts.float(),
        ids.to(torch.int32),
        None,
        ActivationType.Situv2,
        QuantType.per_1x32,
        False,
        mw["w13s"],
        mw["w2s"],
        None,
        None,
        dtype=bf,
        gate_mode="separated",
        beta=4.0,
        linear_beta=25.0,
    )
    lat = _all_reduce_fp32(y).float()
    ln = lat * torch.rsqrt(lat.pow(2).mean(-1, keepdim=True) + 1e-5) * mw["ln_w"]
    lo = rank * UP_N
    up = ln.to(bf).float() @ mw["w_up_shard"].float().t()
    shared[:, lo : lo + UP_N] = (shared[:, lo : lo + UP_N].float() + up).to(bf)
    return _all_reduce_fp32(shared)


def _moe_weights(rank: int, device):
    from aiter.utility.fp4_utils import e8m0_shuffle

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages.moe import (
        HIDDEN,
        LAT,
        RI,
        SI,
        UP_N,
        E,
    )

    gc = torch.Generator(device=device).manual_seed(7)  # replicated weights
    gr = torch.Generator(device=device).manual_seed(100 + rank)  # TP shards

    def u8(g, *shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, generator=g, device=device).to(torch.uint8)

    fp4, e8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    w_up = _randn(gc, HIDDEN, LAT, scale=0.02)
    return {
        "w_gate": _randn(gc, E, HIDDEN, scale=0.02),
        "bias": _randn(gc, E, scale=0.02, dtype=torch.float32),
        "w_ld": _randn(gc, LAT, HIDDEN, scale=0.02),
        "ln_w": (1 + _randn(gc, LAT, scale=0.1, dtype=torch.float32)).to(bf),
        "w_up_shard": w_up[rank * UP_N : (rank + 1) * UP_N].contiguous(),
        "w_sgu": _randn(gr, 2 * SI, HIDDEN, scale=0.02),
        "w_sd": _randn(gr, HIDDEN, SI, scale=0.03),
        "w13": rocm_aiter_ops.shuffle_weight_a16w4(
            u8(gr, E, 2 * RI, LAT // 2).view(fp4), 16, False
        ),
        "w2": rocm_aiter_ops.shuffle_weight_a16w4(
            u8(gr, E, LAT, RI // 2).view(fp4), 16, False
        ),
        "w13s": rocm_aiter_ops.shuffle_scale_a16w4(
            u8(gr, E, 2 * RI, LAT // 32, lo=118, hi=123).view(e8).view(-1, LAT // 32),
            E,
            False,
        ),
        "w2s": e8m0_shuffle(
            u8(gr, E, LAT, RI // 32, lo=118, hi=123).view(e8).view(-1, RI // 32)
        ),
    }


def _moe_args(mw):
    return {
        "w_gate": mw["w_gate"],
        "bias": mw["bias"],
        "w_ld": mw["w_ld"],
        "w_sgu": mw["w_sgu"],
        "w_sd": mw["w_sd"],
        "w13": mw["w13"],
        "w13s": mw["w13s"],
        "w2": mw["w2"],
        "w2s": mw["w2s"],
        "ln_w": mw["ln_w"],
        "w_up": mw["w_up_shard"],
    }


def _k2_inputs(rank: int, device, S: int = 8, seed: int = 0):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
        HIDDEN,
        PROJ,
    )

    gc = torch.Generator(device=device).manual_seed(11 + 1000 * seed)
    gr = torch.Generator(device=device).manual_seed(200 + rank + 1000 * seed)
    return {
        "core": _randn(gr, S, PROJ),
        "w_o": _randn(gr, HIDDEN, PROJ, scale=0.02),
        "prefix": _randn(gc, S, HIDDEN, scale=2.0),
        "blocks": _randn(gc, S, 8, HIDDEN, scale=2.0),
        "ares_nw": (1 + _randn(gc, HIDDEN, scale=0.1, dtype=torch.float32)).to(bf),
        "ares_qk": _randn(gc, HIDDEN, scale=0.05),
        "in_nw": (1 + _randn(gc, HIDDEN, scale=0.1, dtype=torch.float32)).to(bf),
    }


def _k2_launch(
    runner,
    w,
    mw,
    prefix,
    out,
    reset: bool,
    nb: int = 4,
    layer: int = 3,
    m1b=None,
    splits: int = 0,
    m1c_in=None,
    opt: int | None = None,
    dsa_in=None,
):
    """``m1b``: (``mla_post``'s inputs, qlen, ranks) to run M1b in K2's launch
    (its W_UV bf16 when the inputs carry no ``w_v_scale``); ``splits`` its M1c
    splits, ``m1c_in`` (``mla_attn.host_args``'s) to run M1c in the launch too;
    ``dsa_in`` (``dsa_attn.host_args``'s) at ranks 8: K2's DCP8 attention stage
    first, into M1b's o / LSE. ``opt``: ``K2Build.opt`` (None: the default)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2

    m1b_in, fused = None, {}
    if m1b is not None:
        m1b_in, q, ranks = m1b
        fused = dict(
            m1b_qlen=q,
            m1b_ranks=ranks,
            m1b_off=runner.mla_post_off,
            m1b_splits=splits,
            m1c=m1c_in is not None,
            uv_bf16=m1b_in["w_v_scale"] is None,
        )
        if dsa_in is not None:
            fused.update(dsa=2, dsa_p=1, dsa_groups=ranks)
    if opt is not None:
        fused["opt"] = opt
    key = k2.K2Build(
        tokens=w["core"].size(0),
        nblocks=nb + int(reset),
        reset=reset,
        **fused,
        **runner.fault,
    )
    if m1b is not None and m1b[2] > 1:
        # M1b reads the peers' partials: a cold first launch compiling in
        # place would leave them spinning past their deadline
        _launch_together(key)
    k2.k2_launch(
        key,
        core=w["core"],
        w_o=w["w_o"],
        prefix=prefix,
        blocks=w["blocks"],
        ares_nw=w["ares_nw"],
        ares_qk=w["ares_qk"],
        in_nw=w["in_nw"],
        out=out,
        layer=128 + layer,
        m1b_in=m1b_in,
        m1c_in=m1c_in,
        dsa_in=dsa_in,
        **_moe_args(mw),
        **runner.launch_args(),
        **runner.peer_args(),
    )
    return key


def _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
    return device


@ray.remote(num_gpus=1, max_calls=1)
def _k2_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import HIDDEN
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner

    nb = 4
    runner = MonoRunner(device)
    mw = _moe_weights(rank, device)
    for S, reset in K2_CASES:
        w = _k2_inputs(rank, device, S)
        runner.step_begin()
        prefix = w["prefix"].clone()
        out = torch.empty(S, HIDDEN, dtype=bf, device=device)
        key = _k2_launch(runner, w, mw, prefix, out, reset)
        torch.accelerator.synchronize()

        attn = _all_reduce_fp32(F.linear(w["core"], w["w_o"]))
        # a block-write layer's prefix restarts at the attention output
        ref_prefix = attn if reset else w["prefix"].clone()
        delta = None if reset else attn
        x_ref = attn_res(
            ref_prefix,
            delta,
            w["blocks"],
            w["ares_nw"],
            w["ares_qk"],
            w["in_nw"],
            nb + int(reset),
            -1,
            1e-5,
            1e-5,
        )
        # the kernel sums the ranks in rank order, NCCL in its own order
        assert _rel_l2(prefix, ref_prefix) < 1e-2
        lay = k2.scratch_layout(key)["xrow"][0]
        x = runner.scratch[lay : lay + S * HIDDEN * 2].view(bf).view(S, HIDDEN)
        cos_x = _cos(x, x_ref)
        assert cos_x > COS_MIN, (S, reset, cos_x)
        cos_out = _cos(out, _moe_reference(x, mw, rank))
        assert cos_out > COS_MIN, (S, reset, cos_out)
        outs = [torch.empty_like(out) for _ in range(tp_size)]
        dist.all_gather(outs, out)
        assert all(torch.equal(outs[0], o) for o in outs), "ranks disagree"

    # A graph of one step (the epoch bump captured with it), replayed: a
    # block-write launch writes its prefix, so every replay must match the first.
    S = K2_CASES[-1][0]
    w = _k2_inputs(rank, device, S)
    prefix = torch.empty_like(w["prefix"])
    out = torch.empty(S, HIDDEN, dtype=bf, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner.step_begin()
        _k2_launch(runner, w, mw, prefix, out, reset=True)
    graph.replay()
    torch.accelerator.synchronize()
    want_prefix, want_out = prefix.clone(), out.clone()
    for _ in range(300):
        graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(prefix, want_prefix) and torch.equal(out, want_out)
    assert not runner.health.any() and not runner.flags.any()


# (rows, block-write layer): every width up to the runner's MAX_TOKENS
K2_CASES = [
    (8, False),
    (8, True),
    (4, False),
    (16, False),
    (16, True),
    (32, False),
    (64, False),
    (64, True),
]


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_k2_tp8_matches_vllm_ops_and_replays(monkeypatch: pytest.MonkeyPatch) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _k2_worker)


@ray.remote(num_gpus=1, max_calls=1)
def _k2_opt_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import HIDDEN
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner

    runner = MonoRunner(device)
    mw = _moe_weights(rank, device)

    def run(w, S, reset, layer, opt):
        runner.step_begin()
        prefix = w["prefix"].clone()
        out = torch.empty(S, HIDDEN, dtype=bf, device=device)
        _k2_launch(runner, w, mw, prefix, out, reset, layer=layer, opt=opt)
        torch.accelerator.synchronize()
        return out, prefix

    for S, reset in K2_CASES:
        # two input sets with different words: a sentinel region the first
        # K2_OPT launch left un-re-armed would hand the second launch the
        # first one's words, which no longer match opt=0's bits
        ws = [_k2_inputs(rank, device, S, seed=i) for i in range(2)]
        # both layer parities: the sentinel regions alternate by it
        for layer in (3, 4):
            want = [run(w, S, reset, layer, 0) for w in ws]
            assert not torch.equal(want[0][0], want[1][0]), (S, reset, layer)
            # back to back on the same regions: the second polls re-armed ones
            opts = [k2.K2_OPT]
            if S == 8:
                opts.append(k2.K2_OPT | k2.K2_OPT_MORE | k2.K2_OPT_EXPERIMENTAL)
            for opt in opts:
                for i, w in enumerate(ws):
                    out, prefix = run(w, S, reset, layer, opt)
                    case = S, reset, layer, opt, i
                    assert torch.equal(out, want[i][0]), case
                    assert torch.equal(prefix, want[i][1]), case
    assert not runner.health.any() and not runner.flags.any()


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_k2_tp8_opt_bits_are_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """K2's critical-path options (``layer.K2_OPT``, the default) give the
    plain K2's (``opt=0``) bits at every width, block-write layer or not, on
    both layer parities, and again after their regions were re-armed."""
    multi_process_parallel(monkeypatch, 8, 1, _k2_opt_worker)


@ray.remote(num_gpus=1, max_calls=1)
def _kda_run_opt_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.distributed import get_tp_group

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer, run
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runs import compile_run

    runner = MonoRunner(device, dcp=1, m1=False)
    mw = _moe_args(_moe_weights(rank, device))
    m = _k2_inputs(rank, device)
    table = torch.zeros(run.MAX_LAYERS, run.ROW_WORDS, dtype=torch.int64, device=device)

    def launch(opt, kfast, ugp=1, *, nlayers=1, dma_in=0):
        # Regenerate the same seeded, strided states for each in-place update.
        inputs = [
            _kda_inputs(nb=4, nacc=4 + i, dim_first=False, S=8, L=8)
            for i in range(nlayers)
        ]
        prefix = inputs[0]["prefix"]
        out = torch.empty_like(prefix)
        rows = []
        states = [prefix]
        for i, w in enumerate(inputs):
            # Only the last 8 x 128 columns differ across layers. Using the
            # previous layer's DMA data would leave all other chunks intact.
            if i:
                w["w_in"][:, -1024:].mul_(-1.0 if i == 1 else 0.5)
            w["prefix"] = prefix
            w["blocks"] = inputs[0]["blocks"]
            states.extend((w["conv_state"], w["rstate"]))
            rows.append(
                run.row_words(
                    **w,
                    **mw,
                    core=None,
                    w_o=m["w_o"],
                    m_ares_nw=m["ares_nw"],
                    m_ares_qk=m["ares_qk"],
                    m_in_nw=m["in_nw"],
                    out=out if i == nlayers - 1 else None,
                    slot=i + 1,
                )
            )
        run.fill_table(table, rows)
        key = run.RunBuild(
            tokens=8,
            qlen=8,
            nblocks=4,
            state_len=10,
            stream_states=True,
            opt=opt,
            kfast=kfast,
            ugp=ugp,
            handoff=int(nlayers > 1),
            dma_in=dma_in,
        )
        k1s = torch.zeros(run.k1s_bytes(key), dtype=torch.uint8, device=device)
        compile_run(run, key)

        def step():
            runner.step_begin()
            run.run_launch(
                key,
                table=table,
                nlayers=nlayers,
                k1s=k1s,
                **runner.launch_args(),
                **runner.peer_args(),
            )

        saved = [v.clone() for v in states] if dma_in else []
        dist.barrier(group=get_tp_group().cpu_group)
        step()
        torch.accelerator.synchronize()
        assert not runner.health.any() and not runner.flags.any()
        result = (out, *states)
        if dma_in:
            eager = [v.clone() for v in result]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                step()
            for _ in range(2):
                for dst, src in zip(states, saved):
                    dst.copy_(src)
                out.fill_(float("nan"))
                graph.replay()
                torch.accelerator.synchronize()
                assert not runner.health.any() and not runner.flags.any()
                for i, (a, b) in enumerate(zip(result, eager)):
                    assert torch.equal(a, b), i
        return result

    base = layer.K2_OPT | layer.K2_OPT_MORE
    want = launch(base, kfast=0)
    got = launch(base | layer.K2_OPT_EXPERIMENTAL, kfast=3, ugp=6)
    for name, a, b in zip(("out", "prefix", "conv", "recurrent"), got, want):
        assert torch.equal(a, b), name

    # First row self-primes, middle row consumes and replenishes, last
    # row consumes without reading a fourth descriptor.
    opt = base | layer.K2_OPT_EXPERIMENTAL
    want = launch(opt, kfast=3, ugp=6, nlayers=3)
    got = launch(opt, kfast=3, ugp=6, nlayers=3, dma_in=1)
    for i, (a, b) in enumerate(zip(got, want)):
        assert torch.equal(a, b), i


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_kda_run_tp8_fast_options_are_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The eight-row KDA and K2 options preserve both output and state updates."""
    multi_process_parallel(monkeypatch, 8, 1, _kda_run_opt_worker)


def _gather(t: torch.Tensor) -> torch.Tensor:
    """Every rank's ``t`` stacked [ranks, ...]."""
    out = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(out, t.contiguous())
    return torch.stack(out)


@ray.remote(num_gpus=1, max_calls=1)
def _m1_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import HIDDEN
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import (
        ENTRY,
        GROWS,
        NH,
        MlaPreBuild,
        mla_pre,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla_back import (
        MlaPostBuild,
        mla_post,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner

    R, nb = tp_size, 4
    # DCP8 over the TP group; the test's distributed init sets up no DCP group
    runner = MonoRunner(device, dcp=R)

    def pre(w, prefix, blocks, cache, q8, gate, layer=3):
        S = prefix.size(0)
        key = MlaPreBuild(
            tokens=S,
            nblocks=nb,
            delta=True,
            ranks=R,
            peer_off=runner.mla_peer_off,
            qheads=q8.size(1) if q8.size(1) != R * NH else 0,
        )
        mla_pre(
            key,
            prefix=prefix,
            delta=w["delta"],
            blocks=blocks,
            ares_nw=w["ares_nw"],
            ares_qk=w["ares_qk"],
            in_nw=w["in_nw"],
            w_qkv=w["w_qkv"],
            w_g=w["w_g"],
            q_nw=w["q_nw"],
            kv_nw=w["kv_nw"],
            w_qb=w["w_qb"],
            w_k=w["w_k"],
            w_k_scale=w["w_k_scale"],
            kv_cache=cache,
            slots=w["slots"],
            gate_out=gate,
            q_out=q8,
            layer=layer,
            **runner.launch_args(),
            **runner.peer_args(),
        )

    def post(b, q, gate, core, layer=3, ranks=R):
        key = MlaPostBuild(
            tokens=core.size(0), qlen=q, ranks=ranks, peer_off=runner.mla_post_off
        )
        mla_post(
            key,
            o=b["o"],
            lse=b["lse"],
            seq_lens=b["seq_lens"],
            qsl=b["qsl"],
            w_v=b["w_v"],
            w_v_scale=b["w_v_scale"],
            gate=gate,
            core=core,
            layer=layer,
            **runner.launch_args(),
            **runner.peer_args(),
        )

    from vllm.v1.attention.backends.mla import rocm_aiter_mla as am
    from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

    # the head count cprr runs the gathered query at (128 for 96)
    qheads = am._asm_dcp_verify_heads(R * NH)
    assert qheads >= R * NH

    # M1a: this rank's query rows land at heads 12 * rank.. on every rank
    for S in (4, 8, 16, 32, 64):
        w = _mla_inputs(S, nb, rank, R)
        ref = _mla_reference(w, nb)
        runner.step_begin()
        prefix, blocks = w["prefix"].clone(), w["blocks"].clone()
        cache = w["kv_cache"].clone()
        q8 = torch.zeros(S, R * NH, ENTRY, dtype=torch.uint8, device=device)
        gate = torch.zeros(S, GROWS, dtype=bf, device=device)
        pre(w, prefix, blocks, cache, q8, gate)
        torch.accelerator.synchronize()
        assert not runner.health.any() and not runner.flags.any(), S
        torch.testing.assert_close(prefix, ref["prefix"], atol=0, rtol=0)
        want = _gather(ref["q"].view(torch.uint8)).transpose(0, 1).reshape_as(q8)
        errs = {
            "q": _rel_l2(_fp8_f(q8), _fp8_f(want)),
            "gate": _rel_l2(gate, ref["gate"]),
            "cache_same": (cache == ref["cache"]).float().mean().item(),
        }
        assert errs["q"] < 3e-2 and errs["gate"] < 1e-2, (S, errs)
        assert _cos(_fp8_f(q8), _fp8_f(want)) > 0.999, (S, errs)
        assert errs["cache_same"] > 0.99, (S, errs)
        # AITER cprr's padded query (96 -> 128 heads) equals the pad
        # forward_mqa builds itself (from the contiguous q8: a view of qp
        # would hand qp back). test_m1a_pad_through_aiter_cprr runs it.
        if qheads == R * NH:
            continue
        runner.step_begin()
        prefix, blocks = w["prefix"].clone(), w["blocks"].clone()
        qp = torch.zeros(S, qheads, ENTRY, dtype=torch.uint8, device=device)
        pre(w, prefix, blocks, w["kv_cache"].clone(), qp, gate)
        torch.accelerator.synchronize()
        assert not runner.health.any() and not runner.flags.any(), S
        pad = AiterMLAHelper.get_mla_padded_q(R * NH, q8, target_heads=qheads)
        assert pad.data_ptr() != qp.data_ptr()
        assert torch.equal(qp, pad), S

    # M1b: every sender's partials for this rank's heads, each with its own
    # empty-shard mask, combined in rank order
    for S, q in ((4, 4), (16, 4), (64, 4), (64, 8)):
        b = _mla_back_inputs(S, q, R, rank)
        runner.step_begin()
        core = torch.zeros(S, GROWS, dtype=bf, device=device)
        post(b, q, b["gate"], core)
        torch.accelerator.synchronize()
        assert not runner.health.any() and not runner.flags.any(), (S, q)
        heads = slice(NH * rank, NH * (rank + 1))
        lat = _a2a_combine(
            _gather(b["o"])[:, :, heads],
            _gather(b["lse"])[:, :, heads],
            _gather(b["seq_lens"]),
            b["qsl"],
            q,
        )
        ref = _uv_gate(lat, b)
        if S // q > 2:  # the last request no rank holds
            assert not core[-q:].any(), (S, q)
        err = _rel_l2(core, ref)
        assert err < 1e-2 and _cos(core, ref) > COS_MIN, (S, q, err)

    def m1b_in(b, gate):
        keys = ("o", "lse", "seq_lens", "qsl", "w_v", "w_v_scale")
        return dict({n: b[n] for n in keys}, gate=gate)

    # K2 with M1b in its launch (``K2Build.m1b_qlen``): core, prefix and the
    # MoE output bit-identical to M1b's launch then K2's, at DCP8 and DCP1
    mw = _moe_weights(rank, device)
    for S, q in ((8, 8), (16, 8), (16, 4), (64, 4)):
        k = _k2_inputs(rank, device, S)
        for ranks in (R, 1):
            b = _mla_back_inputs(S, q, ranks, rank)
            if ranks == 1:
                b["lse"] = None
            got = []
            for fused in (False, True):
                runner.step_begin()
                core = torch.zeros(S, GROWS, dtype=bf, device=device)
                prefix = k["prefix"].clone()
                out = torch.empty(S, HIDDEN, dtype=bf, device=device)
                if not fused:
                    post(b, q, b["gate"], core, ranks=ranks)
                f = (m1b_in(b, b["gate"]), q, ranks) if fused else None
                _k2_launch(runner, dict(k, core=core), mw, prefix, out, False, m1b=f)
                torch.accelerator.synchronize()
                assert not runner.health.any() and not runner.flags.any(), (S, q)
                got.append((core, prefix, out))
            for x, y in zip(*got):
                assert torch.equal(x, y), (S, q, ranks)

    # DCP1, M1c's partials (``mla_attn``) merged by K2's M1b (``splits``), then
    # M1c in K2's launch too (``K2Build.m1c``): bit-identical, in a graph of two
    # layers replayed
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla_attn

    gk = torch.Generator(device=device).manual_seed(11)
    kv8 = (torch.randn(100_000, ENTRY, generator=gk, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    for S, q, lens in (
        (8, 8, [8704]),
        (16, 8, [3000, 0]),
        (16, 4, [900, 17, 5000, 64]),
    ):
        k = _k2_inputs(rank, device, S)
        b = _mla_back_inputs(S, q, 1, rank)
        idx = torch.randperm(kv8.size(0), generator=gk, device=device)[: sum(lens)]
        indptr = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()],
                              dtype=torch.int32, device=device)  # fmt: skip
        b["seq_lens"] = indptr.diff().int()
        qb = _randn(gk, S, NH, ENTRY, scale=0.5)
        c_in = dict(q=qb, kv=kv8, pages=idx.int(), indptr=indptr,
                    scale=1 / 192**0.5, kv_scale=0.75)  # fmt: skip
        key = mla_attn.MlaAttnBuild(tokens=S, qlen=q)
        so, sl = mla_attn.partial_shapes(key)
        n = mla_attn.splits(q)
        po = torch.empty(so, dtype=bf, device=device)
        pl = torch.empty(sl, dtype=torch.float32, device=device)
        b.update(o=po[0], lse=pl[0])
        core = torch.zeros(S, GROWS, dtype=bf, device=device)
        prefix = torch.empty_like(k["prefix"])
        out = torch.empty(S, HIDDEN, dtype=bf, device=device)
        k2w = dict(k, core=core)
        got = []
        for fused in (False, True):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                runner.step_begin()
                prefix.copy_(k["prefix"])
                for layer in (3, 5):
                    if not fused:
                        mla_attn.mla_attn(key, part_o=po, part_lse=pl, **c_in)
                    _k2_launch(
                        runner, k2w, mw, prefix, out, False, layer=layer,
                        m1b=(m1b_in(b, b["gate"]), q, 1), splits=n,
                        m1c_in=c_in if fused else None,
                    )  # fmt: skip
            graph.replay()
            torch.accelerator.synchronize()
            want = [t.clone() for t in (core, prefix, out)]
            for _ in range(50):
                graph.replay()
            torch.accelerator.synchronize()
            assert not runner.health.any() and not runner.flags.any(), (S, q, fused)
            for x, y in zip((core, prefix, out), want):
                assert torch.equal(x, y), (S, q, fused)
            got.append(want)
        for x, y in zip(*got):
            assert torch.equal(x, y), (S, q)

    # A graph of one step, two MLA layers of M1a -> M1b -> K2 (each layer its
    # own tags, the peer regions reused), replayed bit-identical; then the
    # same with M1b in K2's launch, equal to it
    S, q = 64, 4
    w = _mla_inputs(S, nb, rank, R)
    b = _mla_back_inputs(S, q, R, rank)
    k = _k2_inputs(rank, device, S)
    prefix, blocks = torch.empty_like(w["prefix"]), torch.empty_like(w["blocks"])
    cache = w["kv_cache"].clone()
    q8 = torch.zeros(S, R * NH, ENTRY, dtype=torch.uint8, device=device)
    gate = torch.zeros(S, GROWS, dtype=bf, device=device)
    core = torch.zeros(S, GROWS, dtype=bf, device=device)
    out = torch.empty(S, HIDDEN, dtype=bf, device=device)
    wants = []
    for fused in (False, True):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner.step_begin()
            prefix.copy_(w["prefix"])
            blocks.copy_(w["blocks"])
            for layer in (3, 5):
                pre(w, prefix, blocks, cache, q8, gate, layer)
                if not fused:
                    post(b, q, gate, core, layer)
                f = (m1b_in(b, gate), q, R) if fused else None
                k2w = dict(k, core=core, blocks=blocks)
                _k2_launch(runner, k2w, mw, prefix, out, False, layer=layer, m1b=f)
        graph.replay()
        torch.accelerator.synchronize()
        want = [t.clone() for t in (prefix, q8, core, out)]
        for _ in range(300):
            graph.replay()
        torch.accelerator.synchronize()
        for got, ref in zip((prefix, q8, core, out), want):
            assert torch.equal(got, ref), fused
        assert not runner.health.any() and not runner.flags.any()
        wants.append(want)
    for x, y in zip(*wants):
        assert torch.equal(x, y)


@needs_gfx950
@pytest.mark.parametrize("qlen", [4, 8])
@torch.inference_mode()
def test_m1a_pad_through_aiter_cprr(monkeypatch: pytest.MonkeyPatch, qlen: int) -> None:
    """AITER's cprr asm decode, at DCP8 (96 -> 128 heads), on the padded query
    M1a writes (mla.attend hands it over) equals the decode on the pad
    forward_mqa builds itself, and both match attention in torch. With
    _m1_worker's M1a == get_mla_padded_q, an AITER change the hand-off misses
    fails here. One GPU, a DCP rank simulated (the cprr numerics test's
    harness: real metadata builder, real kernel)."""
    from types import SimpleNamespace

    import vllm.distributed.parallel_state as ps
    import vllm.model_executor.layers.attention.mla_attention as mla_attention
    from vllm.config import set_current_vllm_config
    from vllm.v1.attention.backends.mla import rocm_aiter_mla as am
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from tests.v1.attention import test_rocm_aiter_mla_dcp_cprr_numerics as cp
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import NH
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import mla

    dcp, rank, nr, ctx = 8, 3, 3, 700
    n = dcp * NH
    H = am._asm_dcp_verify_heads(n)
    if n == H:
        pytest.skip(f"cprr runs {n} heads natively: M1a writes no pad")
    # _install_fake_groups patches these; monkeypatch restores them
    for mod, name in (
        (ps, "get_dcp_group"),
        (ps, "get_tp_group"),
        (am, "get_dcp_group"),
        (mla_attention, "get_dcp_group"),
    ):
        monkeypatch.setattr(mod, name, getattr(mod, name))
    monkeypatch.setattr(cp, "QLEN", qlen)

    device = torch.device("cuda", 0)
    torch.accelerator.set_device_index(device.index)
    g = torch.Generator(device=device).manual_seed(0)
    cp._ensure_workspace_manager(device)
    cp._install_fake_groups(dcp, rank)
    config = cp._make_vllm_config(NH)
    with set_current_vllm_config(config):
        name = "model.layers.0.self_attn.attn"
        ctx_layer = cp._make_ctx_layer(config, monkeypatch)
        # the builder reads the bound cache's page steps: none bound (page size 1)
        ctx_layer.kv_cache = None
        config.compilation_config.static_forward_context[name] = ctx_layer
        spec = MLAAttentionSpec(
            block_size=1,
            num_kv_heads=1,
            head_size=cp.HEAD_SIZE,
            dtype=config.model_config.dtype,
            non_causal_multi_token_decode=False,
        )
        L = ctx + qlen
        fp8 = current_platform.fp8_dtype()
        kv = _randn(g, nr * L, 1, cp.HEAD_SIZE, dtype=torch.float32).to(fp8)
        q8 = _randn(g, nr * qlen, n, cp.HEAD_SIZE, scale=0.5, dtype=torch.float32)
        q8 = q8.to(fp8)
        pos = torch.arange(rank, L, dcp, device=device)  # rank's residue class
        # forward_mqa pads q8 itself
        md, o, lse, _ = cp._run_shard(
            config, spec, name, device, rank, rank, q8, kv, nr, qlen, ctx, dcp, pos
        )
        assert md.decode.dcp_route is am._DCPDecodeRoute.CPRR
        assert md.decode.asm_decode_num_heads == H
        # M1a's buffer (_m1_worker: M1a == get_mla_padded_q of its q8)
        qp = torch.empty(nr * qlen, H, cp.HEAD_SIZE, dtype=fp8, device=device)
        qp.copy_(am.AiterMLAHelper.get_mla_padded_q(n, q8, target_heads=H))
        layer = cp._Layer(device)
        layer.impl = cp._build_impl(NH, dcp, rank)  # type: ignore[attr-defined]
        o_m1a, lse_m1a = mla.attend(SimpleNamespace(mla_attn=layer), qp, kv, md)
        torch.accelerator.synchronize()

    assert torch.equal(o_m1a, o) and torch.equal(lse_m1a, lse)
    want, want_lse = cp._torch_reference(
        q8.float().view(nr, qlen, n, -1),
        kv.float().view(nr, L, -1),
        ctx,
        qlen,
        cp.SCALE,
        pos,
    )
    o = o.float().reshape(want.shape)
    err = (o - want).abs().max().item() / want.abs().max().item()
    assert err < cp.SHARD_RTOL, err
    assert _rel_l2(o, want) < 3e-2
    torch.testing.assert_close(
        lse.float().reshape(want_lse.shape), want_lse, atol=5e-2, rtol=0
    )


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_m1_tp8_dcp8_matches_vllm_ops_and_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _m1_worker)


STALLED = 3


@ray.remote(num_gpus=1, max_calls=1)
def _fault_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import HIDDEN
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
        given_up_waits,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import WAIT_TICKS
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner

    runner = MonoRunner(device)
    # rank STALLED's CTA 0 stalls past every wait's bound in the epoch 2 launch
    runner.fault = {
        "fault_rank": STALLED,
        "fault_epoch": 2,
        "fault_layer": 128 + 3,  # K2's slot of layer 3 (_k2_launch's default)
        "fault_ticks": WAIT_TICKS * 3 // 2,
    }
    mw = _moe_weights(rank, device)
    w = _k2_inputs(rank, device)
    out = torch.empty(8, HIDDEN, dtype=bf, device=device)
    runner.step_begin()  # epoch 1: no stall
    _k2_launch(runner, w, mw, w["prefix"].clone(), out, reset=True)
    torch.accelerator.synchronize()
    assert not runner.flags.any()

    runner.step_begin()  # epoch 2: rank STALLED stalls; every launch ends
    _k2_launch(runner, w, mw, w["prefix"].clone(), out, reset=True)
    torch.accelerator.synchronize()
    waits = given_up_waits(runner.health.cpu(), k2.REGIONS)
    gave_up = torch.tensor([int(bool(waits))], device=device)
    dist.all_reduce(gave_up)
    assert gave_up.item() > 0, "no rank's wait gave up"
    if rank == 0:
        assert runner.flags.any(), "the output rank's flags missed the failure"


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_stalled_rank_fails_the_step_without_a_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _fault_worker)


@needs_gfx950
def test_warmup_compiles_without_launching() -> None:
    """The JIT warm-up compiles K1, K2, M1a and M1b before capture without running them:
    a launch on its null arguments would fault."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
        KdaPreBuild,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import (
        MlaPreBuild,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla_back import (
        MlaPostBuild,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.layer import K2Build
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import compile_build

    for s, q in ((8, 8), (16, 4), (64, 16)):
        compile_build(
            KdaPreBuild(tokens=s, qlen=q, nblocks=4, delta=True, state_len=3 + q - 1)
        )
        compile_build(K2Build(tokens=s, nblocks=4))
        compile_build(MlaPreBuild(tokens=s, nblocks=4, delta=True))
        compile_build(MlaPostBuild(tokens=s, qlen=q))
    torch.accelerator.synchronize()


def test_dsa_warmup_compiles_without_launching() -> None:
    """A DSA layer's builds compile before capture: K2 with the DSA stage and
    the bf16-W_UV M1b, and `dsa_front` at either delta."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.dsa_attn import (
        splits_for,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.dsa_front import (
        DsaFrontBuild,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.layer import K2Build
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import compile_build

    s = 8
    # one request, then 2, 4 and 8 (a request a block-table row: dsa_qlen 8;
    # 8 and 4 splits a token at 32 and 64 rows)
    for tokens, qlen in ((s, 0), (s, s), (2 * s, s), (4 * s, s), (8 * s, s)):
        p = splits_for(tokens)
        compile_build(
            K2Build(
                tokens=tokens,
                nblocks=4,
                m1b_qlen=tokens,
                m1b_splits=p,
                dsa=2,
                dsa_p=p,
                dsa_fold=True,
                dsa_qlen=qlen,
                uv_bf16=True,
            )
        )
    # one request, then two (a request a block-table row: qlen 8)
    for tokens, qlen, delta in ((s, 0, True), (s, 0, False), (2 * s, s, True)):
        compile_build(
            DsaFrontBuild(
                tokens=tokens,
                nblocks=4,
                delta=delta,
                eps=1e-6,
                out_eps=1e-6,
                q_eps=1e-6,
                kv_eps=1e-6,
                k_eps=1e-6,
                wscale=0.0110485,
                qlen=qlen,
            )
        )
    torch.accelerator.synchronize()


# ---------------------------------------------------------------- DSA


def _kv_rows(kv, bs: int):
    """`dsa_attn.kv_rows` and the flat rows a block (`flat_kv_row_view`'s
    pitch)."""
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    return dsa_attn.kv_rows(kv, bs), flat_kv_row_view(kv.view(torch.uint8), bs)[1]


_COMPILED: set = set()


def _launch_together(key) -> None:
    """Compile ``key`` if new, then wait for every TP rank, before a launch: a
    first launch compiling in place would leave the peers spinning on this
    rank's mailbox words past their deadline."""
    from vllm.distributed import get_tp_group

    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
        compile_build,
    )

    if key not in _COMPILED:
        compile_build(key)
        _COMPILED.add(key)
    dist.barrier(group=get_tp_group().cpu_group)


def _dsa_cache(g, ctx: int, S: int, bs: int = 64):
    """A paged fp8_ds_mla KV cache and MXFP4 indexer cache (merged pages, as
    a block row) holding `ctx` written tokens, a block table and the next
    S tokens' slots and row bounds."""
    from vllm.models.kimi_k3.amd.ops import fp4_indexer

    page = 72 * 656
    nblk = (ctx + S + bs - 1) // bs + 1
    pool_blocks = nblk + 3
    bt = (torch.randperm(pool_blocks - 1, generator=g, device="cuda")[:nblk] + 1).int()
    pool = torch.zeros(pool_blocks, page, dtype=torch.uint8, device="cuda")
    kv = pool.as_strided((pool_blocks, 64, 656), (page, 656, 1), 0)
    idx = pool.as_strided((pool_blocks, 64, 68), (page, 68, 1), 64 * 656)
    pos = torch.arange(ctx, device="cuda")
    cslots = bt[pos // bs].long() * bs + pos % bs
    torch.ops._C_cache_ops.concat_and_cache_mla(
        _randn(g, ctx, 512, scale=2.0),
        _randn(g, ctx, 64),
        kv,
        cslots,
        "fp8_ds_mla",
        torch.ones(1, device="cuda"),
    )
    fp4_indexer.store_keys(_randn(g, ctx, 128, scale=1.3), idx, cslots)
    new = torch.arange(ctx, ctx + S, device="cuda")
    slots = (bt[new // bs].long() * bs + new % bs).contiguous()
    return pool, kv, idx, bt.view(1, -1).contiguous(), slots, (new + 1).int()


def _dsa_partials(g, ctx: int, S: int = 8):
    """K2-DSA's split-K partials (its own launch) on a top-k as vLLM's indexer
    leaves it: each row's `min(seq_len, 2048)` slots (the sparse backend's
    `paged_kv_indptr`) hold -1 holes, and a whole slice of the last row is -1;
    and the stock FlyDSL sparse MLA on the valid entries only. The holes are
    masked (`has_invalid`: without it the fold maps an invalid entry to row 0,
    as the converter does)."""
    from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
        flydsl_sparse_mla_fp8ds_fwd,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    _, kv, _, bt, _, ends = _dsa_cache(g, ctx, S)
    n_t = ends.clamp(max=2048).int()
    topk = torch.full((S, 2048), -1, dtype=torch.int32, device="cuda")
    for t in range(S):
        n = min(int(n_t[t]), int(ends[t]) - S)
        topk[t, :n] = torch.randperm(int(ends[t]) - S, generator=g, device="cuda")[:n]
    holes = torch.rand(S, 2048, generator=g, device="cuda") < 0.1
    topk[holes] = -1
    topk[-1, 128:256] = -1
    iptr = torch.cat([n_t.new_zeros(1), n_t.cumsum(0).int()]).int()
    q = _randn(g, S, 12, 576)
    scale = 0.0625
    key = dsa_attn.DsaAttnBuild(
        tokens=S, splits=16, chunk=128, has_invalid=True, fold=True
    )
    so, sl = dsa_attn.partial_shapes(key)
    po = torch.zeros(so, dtype=bf, device="cuda")
    pl = torch.empty(sl, dtype=torch.float32, device="cuda")
    rows, pitch = _kv_rows(kv, 64)
    dsa_attn.dsa_attn_launch(
        key,
        part_o=po,
        part_lse=pl,
        q=q,
        kv=rows,
        iptr=iptr,
        scale=scale,
        topk=topk,
        bt=bt[0],
        bsr=pitch,
        bs=64,
    )
    valid = topk >= 0
    phys = bt[0].long()[topk.clamp_min(0).long() // 64] * pitch + topk.long() % 64
    flat = torch.cat([phys[t][valid[t]] for t in range(S)]).int()
    n_ok = valid.sum(1).int()
    ref_iptr = torch.cat([n_ok.new_zeros(1), n_ok.cumsum(0).int()]).int()
    ref, ref_lse = flydsl_sparse_mla_fp8ds_fwd(
        q, rows, ref_iptr, flat, scale, return_lse=True
    )
    return po, pl, ends, ref, ref_lse


@needs_gfx950
@pytest.mark.parametrize("ctx", [1000, 5000])
def test_dsa_attn_matches_stock_sparse_mla(ctx: int) -> None:
    """K2-DSA's attention against the stock FlyDSL sparse MLA on the same
    top-k, with -1 entries (scattered, and a whole slice) attending to nothing:
    the 16 slices' partials merged by their LSEs."""
    g = torch.Generator(device="cuda").manual_seed(ctx + 1)
    po, pl, _, ref, ref_lse = _dsa_partials(g, ctx)
    w = torch.softmax(pl, dim=0)
    out = (w.unsqueeze(-1) * po.float()).sum(0)
    assert _rel_l2(out, ref) < 1e-2, _rel_l2(out, ref)
    assert torch.allclose(torch.logsumexp(pl, 0), ref_lse, atol=1e-4)


def _dsa_multi_partials(g, ctxs: tuple[int, ...], q: int = 8, splits: int = 16):
    """K2-DSA's partials at `len(ctxs)` requests of `q` rows each: one pool, a
    request a block-table row (the rows of different lengths, the table's row
    stride past its width), against the stock sparse MLA on each row's own
    request's table. Past 16 splits' rows a split takes several tiles. The -1
    holes are masked (`has_invalid`: without it the fold maps an invalid entry
    to row 0, as the converter does)."""
    from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
        flydsl_sparse_mla_fp8ds_fwd,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    bs, page = 64, 72 * 656
    reqs, S = len(ctxs), len(ctxs) * q
    nblks = [(c + q + bs - 1) // bs + 1 for c in ctxs]
    width = max(nblks)
    pool_blocks = sum(nblks) + 3
    perm = torch.randperm(pool_blocks - 1, generator=g, device="cuda") + 1
    table = torch.zeros(reqs, width + 4, dtype=torch.int32, device="cuda")
    off = 0
    for r, n in enumerate(nblks):
        table[r, :n] = perm[off : off + n].int()
        off += n
    bt = table[:, :width]
    pool = torch.zeros(pool_blocks, page, dtype=torch.uint8, device="cuda")
    kv = pool.as_strided((pool_blocks, 64, 656), (page, 656, 1), 0)
    for r, c in enumerate(ctxs):
        pos = torch.arange(c, device="cuda")
        torch.ops._C_cache_ops.concat_and_cache_mla(
            _randn(g, c, 512, scale=2.0),
            _randn(g, c, 64),
            kv,
            bt[r][pos // bs].long() * bs + pos % bs,
            "fp8_ds_mla",
            torch.ones(1, device="cuda"),
        )
    ends = torch.cat(
        [torch.arange(c + 1, c + q + 1, device="cuda") for c in ctxs]
    ).int()
    n_t = ends.clamp(max=2048).int()
    topk = torch.full((S, 2048), -1, dtype=torch.int32, device="cuda")
    for t in range(S):
        c = ctxs[t // q]
        n = min(int(n_t[t]), c)
        topk[t, :n] = torch.randperm(c, generator=g, device="cuda")[:n]
    holes = torch.rand(S, 2048, generator=g, device="cuda") < 0.1
    topk[holes] = -1
    iptr = torch.cat([n_t.new_zeros(1), n_t.cumsum(0).int()]).int()
    qv = _randn(g, S, 12, 576)
    scale = 0.0625
    key = dsa_attn.DsaAttnBuild(
        tokens=S,
        splits=splits,
        chunk=2048 // splits,
        has_invalid=True,
        fold=True,
        qlen=q,
    )
    so, sl = dsa_attn.partial_shapes(key)
    po = torch.zeros(so, dtype=bf, device="cuda")
    pl = torch.empty(sl, dtype=torch.float32, device="cuda")
    rows, pitch = _kv_rows(kv, bs)
    dsa_attn.dsa_attn_launch(
        key,
        part_o=po,
        part_lse=pl,
        q=qv,
        kv=rows,
        iptr=iptr,
        scale=scale,
        topk=topk,
        bt=bt,
        bsr=pitch,
        bs=bs,
    )
    valid = topk >= 0
    req = torch.arange(S, device="cuda") // q
    phys = (
        bt.long()[req.unsqueeze(1), topk.clamp_min(0).long() // bs] * pitch
        + topk.long() % bs
    )
    flat = torch.cat([phys[t][valid[t]] for t in range(S)]).int()
    n_ok = valid.sum(1).int()
    ref_iptr = torch.cat([n_ok.new_zeros(1), n_ok.cumsum(0).int()]).int()
    ref, ref_lse = flydsl_sparse_mla_fp8ds_fwd(
        qv, rows, ref_iptr, flat, scale, return_lse=True
    )
    return po, pl, ends, ref, ref_lse


@needs_gfx950
@pytest.mark.parametrize(
    "ctxs, splits",
    [
        ((1000, 5000), 16),
        ((300, 2600), 16),
        # 32 rows: 8 splits of two tiles; 64 rows: 4 splits of four
        ((1000, 5000, 300, 33000), 8),
        ((1000, 5000, 300, 33000, 2047, 2600, 9000, 64), 4),
    ],
)
def test_dsa_attn_multi_request_matches_stock_sparse_mla(ctxs, splits) -> None:
    """K2-DSA's attention at several requests a step: every token's top-k
    folded through its own request's block-table row, against the stock sparse
    MLA; past 16 rows fewer splits of several tiles each."""
    g = torch.Generator(device="cuda").manual_seed(sum(ctxs))
    po, pl, _, ref, ref_lse = _dsa_multi_partials(g, ctxs, splits=splits)
    w = torch.softmax(pl, dim=0)
    out = (w.unsqueeze(-1) * po.float()).sum(0)
    assert _rel_l2(out, ref) < 1e-2, _rel_l2(out, ref)
    assert torch.allclose(torch.logsumexp(pl, 0), ref_lse, atol=1e-4)


@needs_gfx950
@pytest.mark.parametrize(
    "ctxs, splits",
    [
        ((1000, 3000), 16),
        ((1000, 3000, 64, 9000), 8),
        ((1000, 3000, 64, 9000, 2600, 300, 33000, 5000), 4),
    ],
)
def test_dsa_m1b_combines_two_requests(ctxs, splits) -> None:
    """M1b's DSA combine at 16, 32 and 64 rows (2, 4 and 8 requests): a token's
    own 16, 8 or 4 splits (`qlen` the step's rows, as K2's DSA builds set it),
    bf16 W_UV and the gate."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import GROWS
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla_back import (
        MlaPostBuild,
        mla_post,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    g = torch.Generator(device="cuda").manual_seed(7)
    po, pl, ends, ref, _ = _dsa_multi_partials(g, ctxs, splits=splits)
    S = po.size(1)
    w_v = _randn(g, 12, 128, 512, scale=0.05)
    gate = torch.rand(S, GROWS, generator=g, device="cuda").to(bf)
    want = torch.einsum("thk,hvk->thv", ref.float(), w_v.float())
    want = want.reshape(S, GROWS) * gate.float()
    health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    core = torch.zeros(S, GROWS, dtype=bf, device="cuda")
    mla_post(
        MlaPostBuild(tokens=S, qlen=S, ranks=1, splits=splits, src="dsa", uv="bf16"),
        o=po[0],
        lse=pl[0],
        seq_lens=ends[-1:].int(),
        qsl=torch.tensor([0, S], dtype=torch.int32, device="cuda"),
        w_v=w_v,
        w_v_scale=None,
        gate=gate,
        core=core,
        peers=None,
        rank=0,
        layer=5,
        epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
        health=health,
        alarm=flags.data_ptr(),
    )
    torch.accelerator.synchronize()
    assert not health.any() and not flags.any()
    err = _rel_l2(core, want)
    assert err < 1e-2 and _cos(core, want) > COS_MIN, err


@needs_gfx950
@pytest.mark.parametrize("ctx", [1000, 5000])
def test_dsa_m1b_bf16_uv_matches_stock_sparse_mla(ctx: int) -> None:
    """K2-DSA's partials (split-major, natural-log LSE) through M1b's DSA
    combine and bf16 W_UV (`mla_post`, src="dsa", uv="bf16") against the
    stock sparse MLA, then W_UV and the gate in torch. The fused K2 launch
    (its ardy polls) needs TP8."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import GROWS
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla_back import (
        MlaPostBuild,
        mla_post,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    S = 8
    g = torch.Generator(device="cuda").manual_seed(ctx + 2)
    po, pl, ends, ref, _ = _dsa_partials(g, ctx, S)
    w_v = _randn(g, 12, 128, 512, scale=0.05)
    gate = torch.rand(S, GROWS, generator=g, device="cuda").to(bf)
    want = torch.einsum("thk,hvk->thv", ref.float(), w_v.float())
    want = want.reshape(S, GROWS) * gate.float()
    health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    core = torch.zeros(S, GROWS, dtype=bf, device="cuda")
    mla_post(
        MlaPostBuild(tokens=S, qlen=S, ranks=1, splits=16, src="dsa", uv="bf16"),
        o=po[0],
        lse=pl[0],
        seq_lens=ends[-1:].int(),
        qsl=torch.tensor([0, S], dtype=torch.int32, device="cuda"),
        w_v=w_v,
        w_v_scale=None,
        gate=gate,
        core=core,
        peers=None,
        rank=0,
        layer=5,
        epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
        health=health,
        alarm=flags.data_ptr(),
    )
    torch.accelerator.synchronize()
    assert not health.any() and not flags.any()
    err = _rel_l2(core, want)
    assert err < 1e-2 and _cos(core, want) > COS_MIN, err


def _sparse_mla(q, rows, iptr, flat, scale):
    """The stock sparse MLA as ROCM_AITER_MLA_SPARSE's DCP decode runs it:
    `o` [S, heads, 512] bf16 and its LSE [S, heads]."""
    from vllm._aiter_ops import rocm_aiter_ops

    o = torch.empty(*q.shape[:2], 512, dtype=bf, device=q.device)
    lse = rocm_aiter_ops.triton_sparse_mla_fwd(
        q,
        rows.unsqueeze(1),
        o,
        scale,
        iptr,
        flat,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        has_invalid=False,
        return_lse=True,
    )
    return o, lse


def _csr_rows(topk, bt, pitch, keep):
    """CSR physical rows of every row's kept top-k positions (request 0's
    block table)."""
    sel = [t[keep(t)] for t in topk]
    flat = torch.cat([bt[0].long()[t // 64] * pitch + t % 64 for t in sel]).int()
    n = torch.tensor([t.numel() for t in sel], device=bt.device)
    iptr = torch.cat([n.new_zeros(1), n.cumsum(0)]).int()
    return iptr, flat


@needs_gfx950
@pytest.mark.parametrize("ctx, splits", [(5000, 1), (5000, 2), (300, 1), (17000, 4)])
def test_dsa_attn_matches_stock_sparse_mla_in_dcp8_head_groups(ctx, splits) -> None:
    """`dsa_attn` at DCP8's geometry: the 96 gathered heads as 8 groups of 12
    over one rank's CSR of kept rows (its residue class of every row's top-k,
    as the sparse backend's DCP stream; the last row holds none), the splits
    merged by LSE, against the stock sparse MLA of the 96 heads on the same
    stream: o and the LSE M1b's push reads."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn

    S, R, rank, scale = 8, 8, 3, 0.0625
    g = torch.Generator(device="cuda").manual_seed(ctx + splits)
    _, kv, _, bt, _, _ = _dsa_cache(g, ctx, S)
    rows, pitch = _kv_rows(kv, 64)
    sel = []
    for _ in range(S):
        top = torch.randperm(ctx, generator=g, device="cuda")[: min(ctx, 2048)]
        sel.append(top[top % R == rank])
    sel[-1] = sel[-1][:0]
    flat = torch.cat([bt[0].long()[t // 64] * pitch + t % 64 for t in sel]).int()
    n = torch.tensor([t.numel() for t in sel], device="cuda")
    iptr = torch.cat([n.new_zeros(1), n.cumsum(0)]).int()
    q = _randn(g, S, R * 12, 576)
    key = dsa_attn.DsaAttnBuild(
        tokens=S, heads=12, groups=R, splits=splits, chunk=dsa_attn.TOPK // splits
    )
    so, sl = dsa_attn.partial_shapes(key)
    po = torch.zeros(so, dtype=bf, device="cuda")
    pl = torch.empty(sl, dtype=torch.float32, device="cuda")
    dsa_attn.dsa_attn_launch(
        key, part_o=po, part_lse=pl, q=q, kv=rows, iptr=iptr, scale=scale, idx=flat
    )
    ref, ref_lse = _sparse_mla(q, rows, iptr, flat, scale)
    torch.accelerator.synchronize()
    live = n > 0
    out = (torch.softmax(pl[:, live], dim=0).unsqueeze(-1) * po[:, live].float()).sum(0)
    assert _rel_l2(out, ref[live]) < 1e-2, _rel_l2(out, ref[live])
    lse = torch.logsumexp(pl[:, live], 0)
    assert torch.allclose(lse, ref_lse[live].float(), atol=1e-4)
    # a row with none of its keys here: -inf, which M1b's combine weighs 0
    assert torch.isneginf(pl[:, ~live]).all() and not po[:, ~live].any()


@ray.remote(num_gpus=1, max_calls=1)
def _dsa_dcp_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import HIDDEN
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla import GROWS
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.mla_back import (
        MlaPostBuild,
        mla_post,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner

    R, NH, scale = tp_size, 12, 0.0625
    # DCP8 over the TP group; the test's distributed init sets up no DCP group
    runner = MonoRunner(device, dcp=R)
    mw = _moe_weights(rank, device)
    # (request contexts, rows a request): a context under R tokens leaves some
    # ranks no key (the stock kernel's NaN row, masked as -inf by the combine)
    for ctxs, q in (([5000], 1), ([3000, 5], 8), ([900, 17000], 4), ([7, 2600], 1)):
        S = len(ctxs) * q
        gc = torch.Generator(device=device).manual_seed(sum(ctxs) + q)
        _, kv, _, bt, _, _ = _dsa_cache(gc, max(ctxs), S)
        rows, pitch = _kv_rows(kv, 64)
        # the indexer's top-k (positions) of every row, the same on every rank
        topk = []
        for c in ctxs:
            for _ in range(q):
                n = min(c, dsa_attn.TOPK)
                topk.append(torch.randperm(c, generator=gc, device=device)[:n])
        q_all = _randn(gc, S, R * NH, 576)
        gr = torch.Generator(device=device).manual_seed(300 + rank)
        w_v = _randn(gr, NH, 128, 512, scale=0.05)
        gate = torch.rand(S, GROWS, generator=gr, device=device).to(bf)
        seq_lens = torch.tensor(ctxs, dtype=torch.int32, device=device)
        qsl = torch.arange(0, S + 1, q, dtype=torch.int32, device=device)

        stream = partial(_csr_rows, topk, bt, pitch)
        # DCP1: this rank's heads over the whole top-k
        heads = slice(NH * rank, NH * (rank + 1))
        o1, _ = _sparse_mla(
            q_all[:, heads].contiguous(), rows, *stream(lambda t: t >= 0), scale
        )
        want = torch.einsum("thk,hvk->thv", o1.float(), w_v.float())
        want = want.reshape(S, GROWS) * gate.float()
        # DCP8 (interleave 1): every head over the positions this rank holds
        o8, lse8 = _sparse_mla(q_all, rows, *stream(lambda t: t % R == rank), scale)
        m1b_in = dict(
            o=o8, lse=lse8, seq_lens=seq_lens, qsl=qsl, w_v=w_v, w_v_scale=None,
            gate=gate,
        )  # fmt: skip
        k = _k2_inputs(rank, device, S)
        got = []
        for fused in (False, True):
            runner.step_begin()
            core = torch.zeros(S, GROWS, dtype=bf, device=device)
            prefix = k["prefix"].clone()
            out = torch.empty(S, HIDDEN, dtype=bf, device=device)
            if not fused:
                key = MlaPostBuild(
                    tokens=S, qlen=q, ranks=R, peer_off=runner.mla_post_off,
                    uv="bf16",
                )  # fmt: skip
                _launch_together(key)
                mla_post(
                    key, core=core, layer=3, **m1b_in, **runner.launch_args(),
                    **runner.peer_args(),
                )  # fmt: skip
            f = (m1b_in, q, R) if fused else None
            _k2_launch(runner, dict(k, core=core), mw, prefix, out, False, m1b=f)
            torch.accelerator.synchronize()
            assert not runner.health.any() and not runner.flags.any(), (ctxs, q)
            got.append((core, prefix, out))
        err = _rel_l2(got[1][0], want)
        assert err < 1e-2 and _cos(got[1][0], want) > COS_MIN, (ctxs, q, err)
        for x, y in zip(*got):
            assert torch.equal(x, y), (ctxs, q)
        # K2's own DCP8 attention stage (8 head groups, a split each) on the
        # same stream, its partials M1b's o / LSE
        iptr8, flat8 = stream(lambda t: t % R == rank)
        po = torch.full((1, S, R * NH, 512), float("nan"), dtype=bf, device=device)
        pl = torch.full((1, S, R * NH), float("nan"), device=device)
        runner.step_begin()
        core = torch.zeros(S, GROWS, dtype=bf, device=device)
        out = torch.empty(S, HIDDEN, dtype=bf, device=device)
        _k2_launch(
            runner, dict(k, core=core), mw, k["prefix"].clone(), out, False,
            m1b=(dict(m1b_in, o=po[0], lse=pl[0]), q, R),
            dsa_in=dict(q=q_all, kv=rows, iptr=iptr8, scale=scale, idx=flat8),
        )  # fmt: skip
        torch.accelerator.synchronize()
        assert not runner.health.any() and not runner.flags.any(), (ctxs, q)
        live = iptr8.diff() > 0
        assert _rel_l2(po[0][live].float(), o8[live].float()) < 1e-2, (ctxs, q)
        assert torch.allclose(pl[0][live], lse8[live].float(), atol=1e-3), (ctxs, q)
        err = _rel_l2(core, want)
        assert err < 1e-2 and _cos(core, want) > COS_MIN, (ctxs, q, err)
        assert _rel_l2(core, got[1][0]) < 1e-2, (ctxs, q)


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_dsa_tp8_dcp8_k2_combine_matches_dcp1(monkeypatch: pytest.MonkeyPatch) -> None:
    """A DSA layer at DCP8 as `dsa.DsaM1Layer` runs it: the stock sparse MLA
    of all 96 gathered heads over each rank's keys (interleave 1), then K2's
    M1b (the partials pushed over peer memory, the LSE combine, bf16 W_UV and
    the gate), against the DCP1 attention of the rank's heads over the whole
    top-k; K2 with M1b in its launch bit-identical to M1b's own launch. Then
    K2's own DCP8 attention stage (`VLLM_KIMI_SD_DSA_DCP_ATTN=k2`) on the same
    stream: its partials match the stock kernel's, its core the DCP1 one."""
    multi_process_parallel(monkeypatch, 8, 1, _dsa_dcp_worker)


def _dsa_multi_cache(g, ctxs: tuple[int, ...], q: int, bs: int = 64, pad: int = 0):
    """`_dsa_cache` at `len(ctxs)` requests of `q` new rows each: one pool, a
    request a block-table row (the table's row stride past its width; `pad`
    unused columns past the longest request, as a coarser attention block
    leaves)."""
    from vllm.models.kimi_k3.amd.ops import fp4_indexer

    page = 72 * 656
    reqs = len(ctxs)
    nblks = [(c + q + bs - 1) // bs + 1 for c in ctxs]
    width = max(nblks) + pad
    pool_blocks = sum(nblks) + 3
    perm = torch.randperm(pool_blocks - 1, generator=g, device="cuda") + 1
    table = torch.zeros(reqs, width + 4, dtype=torch.int32, device="cuda")
    off = 0
    for r, n in enumerate(nblks):
        table[r, :n] = perm[off : off + n].int()
        off += n
    bt = table[:, :width]
    pool = torch.zeros(pool_blocks, page, dtype=torch.uint8, device="cuda")
    kv = pool.as_strided((pool_blocks, 64, 656), (page, 656, 1), 0)
    idx = pool.as_strided((pool_blocks, 64, 68), (page, 68, 1), 64 * 656)
    slots, ends = [], []
    for r, c in enumerate(ctxs):
        pos = torch.arange(c, device="cuda")
        cslots = bt[r][pos // bs].long() * bs + pos % bs
        torch.ops._C_cache_ops.concat_and_cache_mla(
            _randn(g, c, 512, scale=2.0),
            _randn(g, c, 64),
            kv,
            cslots,
            "fp8_ds_mla",
            torch.ones(1, device="cuda"),
        )
        fp4_indexer.store_keys(_randn(g, c, 128, scale=1.3), idx, cslots)
        new = torch.arange(c, c + q, device="cuda")
        slots.append(bt[r][new // bs].long() * bs + new % bs)
        ends.append((new + 1).int())
    return pool, kv, idx, bt, torch.cat(slots).contiguous(), torch.cat(ends)


def _front_launch(
    g, ctx: int, S: int = 8, cache=None, qlen: int = 0, dcp=False, w=None,
    runner=None, qg=True, sg=False,
):  # fmt: skip
    """`dsa_front` on random weights (`w`: these): one request of `ctx` tokens,
    or at `qlen` the requests of `cache` (`_dsa_multi_cache`); `dcp`: the
    build's; `runner`: a `qg` and / or `sg` build on its peer memory, epoch
    and health."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_front
    from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS

    nb, H = 4, 7168
    if cache is None:
        cache = _dsa_cache(g, ctx, S)
    pool, kv, idx, bt, slots, ends = cache
    w = w or {
        "prefix": _randn(g, S, H, scale=2.0),
        "delta": _randn(g, S, H, scale=0.5),
        "blocks": _randn(g, S, 8, H, scale=2.0),
        "ares_nw": (1 + _randn(g, H, scale=0.1, dtype=torch.float32)).to(bf),
        "ares_qk": _randn(g, H, scale=0.05),
        "in_nw": (1 + _randn(g, H, scale=0.1, dtype=torch.float32)).to(bf),
        "w_qkv": _randn(g, 2112, H, scale=0.02),
        "w_g": _randn(g, 1536, H, scale=0.02),
        "w_wk": _randn(g, 128, H, scale=0.02),
        "w_wv": _randn(g, 32, H, scale=0.02),
        "q_nw": (1 + _randn(g, 1536, scale=0.1, dtype=torch.float32)).to(bf),
        "kv_nw": (1 + _randn(g, 512, scale=0.1, dtype=torch.float32)).to(bf),
        "w_qb": _randn(g, 2304, 1536, scale=0.03),
        "w_iq": _randn(g, 4096, 1536, scale=0.03),
        "w_uk_t": _randn(g, 12, 128, 512, scale=0.05),
        "ln_w": (1 + _randn(g, 128, scale=0.1, dtype=torch.float32)).to(bf),
        "ln_b": _randn(g, 128, scale=0.1),
    }
    pages = -(-(ctx + S) // 8192) * 128
    qg = runner is not None and qg
    sg = runner is not None and sg
    key = dsa_front.DsaFrontBuild(
        tokens=S, nblocks=nb, delta=True, max_pages=pages, qlen=qlen, dcp=dcp,
        qg=qg, peer_off=runner.dsa_qg_off if qg else 0,
        sg=sg, sg_off=runner.dsa_sg_off if sg else 0,
    )  # fmt: skip
    scratch = torch.zeros(
        dsa_front.scratch_bytes(key), dtype=torch.uint8, device="cuda"
    )
    o = {
        "q": torch.zeros(S, 96 if qg else 12, 576, dtype=bf, device="cuda"),
        "gate": torch.zeros(S, 1536, dtype=bf, device="cuda"),
        "pay": torch.zeros(S, 32, 64, dtype=torch.uint8, device="cuda"),
        "sc": torch.zeros(S, 256, dtype=torch.uint8, device="cuda"),
        "iw": torch.zeros(S, 32, dtype=torch.float32, device="cuda"),
        "topk": torch.full((S, 2048), -7, dtype=torch.int32, device="cuda"),
        "scores": torch.full((S * pages * 64 + 16384,), float("nan"), device="cuda")[
            : S * pages * 64
        ].view(S, pages * 64),
        "sg": torch.full((S, 8 * 2048), float("nan"), device="cuda") if sg else None,
    }
    health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    run = dict(
        epoch=torch.ones(1, dtype=torch.int32, device="cuda"),
        health=health,
        alarm=flags.data_ptr(),
    )
    if qg or sg:
        health, flags = runner.health, runner.flags
        run = dict(
            epoch=runner.epoch, health=health, alarm=runner.alarm,
            **runner.peer_args(),
        )  # fmt: skip
    prefix = w["prefix"].clone()
    pool0 = pool.clone()
    if qg or sg:
        _launch_together(key)
    dsa_front.dsa_front(
        key,
        prefix=prefix,
        delta=w["delta"],
        blocks=w["blocks"],
        ares_nw=w["ares_nw"],
        ares_qk=w["ares_qk"],
        in_nw=w["in_nw"],
        w_qkv=w["w_qkv"],
        w_g=w["w_g"],
        w_wk=w["w_wk"],
        w_wv=w["w_wv"],
        q_nw=w["q_nw"],
        kv_nw=w["kv_nw"],
        w_qb=w["w_qb"],
        w_iq=w["w_iq"],
        w_uk=w["w_uk_t"].transpose(1, 2).contiguous(),
        ln_w=w["ln_w"],
        ln_b=w["ln_b"],
        kv_cache=kv,
        idx_cache=idx,
        slots=slots,
        islots=slots,
        gate_out=o["gate"],
        q_out=o["q"],
        iq_pay=o["pay"],
        iq_sc=o["sc"],
        iq_w=o["iw"],
        idx_bt=bt if qlen else bt[0],
        row_ends=ends,
        scores=o["scores"],
        topk_out=o["topk"],
        sg_out=o["sg"],
        scratch=scratch,
        layer=3,
        **run,
    )
    torch.accelerator.synchronize()
    assert not health.any() and not flags.any()
    lay = dsa_front.scratch_layout(key)

    def plain(name, shape):
        a, n = lay[name]
        return scratch[a : a + n].view(bf).view(shape)

    def pairs(name, shape):
        a, n = lay[name]
        words = scratch[a : a + n].view(torch.int32).view(-1, 2)[:, 0].contiguous()
        return words.view(bf)[: torch.Size(shape).numel()].view(shape)

    mid = {
        "x": plain("x", (S, H)),
        "qa": pairs("qa", (S, 2112)),
        "qc": plain("qc", (S, 1536)),
        "qn": pairs("qn", (S, 12, 128)),
        "ik": pairs("ik", (S, 128)),
        "iw": pairs("iw", (S, 32)),
        "iq": pairs("iq", (S, 4096)),
    }
    return w, o, mid, (pool, pool0, bt, slots, ends), prefix


def _stock_topk(scores_or_logits, ends):
    from vllm.models.kimi_k3.amd import dsa as amd_dsa

    out = torch.full((ends.numel(), 2048), -1, dtype=torch.int32, device="cuda")
    amd_dsa._select(scores_or_logits, ends, out)
    return out


@needs_gfx950
@pytest.mark.parametrize("ctx", [1000, 5000, 33000])
def test_dsa_front_matches_stock_ops(ctx: int) -> None:
    """The DSA front against vLLM's ops on its own stage inputs: the KV record
    and the MXFP4 index key / query byte for byte, the query and gate within
    GEMV sum order, the indexer scores bit for bit against AITER's scorer and
    the top-k as AITER's top-k's set."""
    from vllm.models.kimi_k3.amd.ops import fp4_indexer

    S = 8
    g = torch.Generator(device="cuda").manual_seed(ctx)
    w, o, mid, (pool, ref, bt, slots, ends), _ = _front_launch(g, ctx, S)
    import aiter

    page = pool.stride(0)
    kv = ref.as_strided((ref.size(0), 64, 656), (page, 656, 1), 0)
    idx = ref.as_strided((ref.size(0), 64, 68), (page, 68, 1), 64 * 656)
    qa = mid["qa"]
    gate = torch.sigmoid(F.linear(mid["x"], w["w_g"]))
    assert _rel_l2(o["gate"], gate) < 1e-3
    qb = F.linear(mid["qc"], w["w_qb"]).view(S, 12, 192)
    assert _rel_l2(o["q"][..., 512:], qb[..., 128:]) < 1e-3
    lat = torch.bmm(mid["qn"].transpose(0, 1), w["w_uk_t"]).transpose(0, 1)
    assert torch.equal(o["q"][..., :512], lat.to(bf))
    kvn = aiter.rms_norm(qa[:, 1536:2048].contiguous(), w["kv_nw"], 1e-5)
    torch.ops._C_cache_ops.concat_and_cache_mla(
        kvn,
        qa[:, 2048:].contiguous(),
        kv,
        slots,
        "fp8_ds_mla",
        torch.ones(1, device="cuda"),
    )
    kn = F.layer_norm(mid["ik"], (128,), w["ln_w"], w["ln_b"], 1e-5)
    fp4_indexer.store_keys(kn, idx, slots)
    assert torch.equal(pool, ref)
    pay, sc = fp4_indexer.quantize_queries(mid["iq"].view(S, 32, 128).contiguous())
    assert torch.equal(o["pay"], pay) and torch.equal(o["sc"], sc.view(S, 256))
    ref_w = mid["iw"].float() * ((32**-0.5) * (128**-0.5))
    assert torch.equal(o["iw"], ref_w)
    starts = torch.tensor([0, S], dtype=torch.int32, device="cuda")
    logits = fp4_indexer.score_paged(
        mid["iq"].view(S, 32, 128).contiguous(), idx, o["iw"], bt, starts, ends, S
    )
    torch.accelerator.synchronize()
    for t in range(S):
        e = int(ends[t])
        if e > 2048:
            assert torch.equal(o["scores"][t, :e], logits[t, :e])
    ref = _stock_topk(logits, ends)
    assert torch.equal(o["topk"].sort(1).values, ref.sort(1).values)


def _assert_same_topk(got, ref, logits, ends):
    """Each row's top-k as the stock top-k's set; past TOPK positions ties at
    the k-th score may take other positions: then k distinct positions of the
    row, each scoring at least the k-th score, every higher one taken."""
    k = got.size(1)
    for t in range(got.size(0)):
        e = int(ends[t])
        if torch.equal(got[t].sort().values, ref[t].sort().values):
            continue
        assert e > k, (t, e)
        gi = got[t].long()
        assert int(gi.min()) >= 0 and int(gi.max()) < e, t
        assert gi.unique().numel() == k, t
        row = logits[t, :e]
        kth = row.topk(k).values[-1]
        assert bool((row[gi] >= kth).all()), t
        assert bool(torch.isin((row > kth).nonzero().flatten(), gi).all()), t


@needs_gfx950
@pytest.mark.parametrize(
    "ctxs, q",
    [
        ((1000, 5000), 8),
        ((33000, 2600), 8),
        ((300, 9000, 2100, 4000), 4),
        # 8 requests of 2 rows, 16 of 1 (short and long rows mixed)
        ((3000, 500, 9000, 2049, 4000, 1000, 7000, 2600), 2),
        (
            (300, 2600, 5000, 9000, 1000, 3000, 2047, 2049)
            + (4100, 700, 8000, 12000, 640, 1500, 6000, 2100),
            1,
        ),
        # past the split pass's 12 x 8192 scores a row: `select_slow`
        ((100000, 3000), 8),
        # 32 and 64 rows (8 and 4 slices a row; 40000 past 4 x 8192)
        ((1000, 5000, 40000, 2600), 8),
        ((1000, 5000, 40000, 2600, 300, 9000, 2047, 17000), 8),
    ],
)
def test_dsa_front_multi_request_matches_stock_ops(ctxs, q) -> None:
    """The DSA front at several requests a step, a request a block-table row
    (rows of different lengths, the table's row stride past its width), up to
    64 rows: the KV record and MXFP4 index key at every row's slot, the query,
    the index query byte for byte, the scores bit for bit against AITER's
    scorer on the requests' table and the top-k as the stock top-k's set."""
    import aiter

    from vllm.models.kimi_k3.amd.ops import fp4_indexer

    S = len(ctxs) * q
    g = torch.Generator(device="cuda").manual_seed(sum(ctxs) + q)
    cache = _dsa_multi_cache(g, ctxs, q)
    w, o, mid, (pool, ref, bt, slots, ends), _ = _front_launch(
        g, max(ctxs), S, cache=cache, qlen=q
    )
    page = pool.stride(0)
    kv = ref.as_strided((ref.size(0), 64, 656), (page, 656, 1), 0)
    idx = ref.as_strided((ref.size(0), 64, 68), (page, 68, 1), 64 * 656)
    qa = mid["qa"]
    gate = torch.sigmoid(F.linear(mid["x"], w["w_g"]))
    assert _rel_l2(o["gate"], gate) < 1e-3
    qb = F.linear(mid["qc"], w["w_qb"]).view(S, 12, 192)
    assert _rel_l2(o["q"][..., 512:], qb[..., 128:]) < 1e-3
    lat = torch.bmm(mid["qn"].transpose(0, 1), w["w_uk_t"]).transpose(0, 1)
    assert torch.equal(o["q"][..., :512], lat.to(bf))
    kvn = aiter.rms_norm(qa[:, 1536:2048].contiguous(), w["kv_nw"], 1e-5)
    torch.ops._C_cache_ops.concat_and_cache_mla(
        kvn,
        qa[:, 2048:].contiguous(),
        kv,
        slots,
        "fp8_ds_mla",
        torch.ones(1, device="cuda"),
    )
    kn = F.layer_norm(mid["ik"], (128,), w["ln_w"], w["ln_b"], 1e-5)
    fp4_indexer.store_keys(kn, idx, slots)
    assert torch.equal(pool, ref)
    iq = mid["iq"].view(S, 32, 128).contiguous()
    pay, sc = fp4_indexer.quantize_queries(iq)
    assert torch.equal(o["pay"], pay) and torch.equal(o["sc"], sc.view(S, 256))
    starts = torch.arange(0, S + 1, q, dtype=torch.int32, device="cuda")
    logits = fp4_indexer.score_paged(iq, idx, o["iw"], bt.contiguous(), starts, ends, q)
    torch.accelerator.synchronize()
    for t in range(S):
        e = int(ends[t])
        if e > 2048:
            assert torch.equal(o["scores"][t, :e], logits[t, :e]), t
    _assert_same_topk(o["topk"], _stock_topk(logits, ends), logits, ends)


@needs_gfx950
@pytest.mark.parametrize(
    "ctxs, q",
    [
        ((300, 5000), 8),
        ((1000, 2600, 40, 9000), 4),
        ((100, 2047, 3000, 700, 2049, 60, 5000, 1200), 2),
    ],
)
def test_dsa_front_dcp_scores_every_row_of_the_shard(ctxs, q) -> None:
    """`dsa_front` with `dcp` on one rank's key shard (`row_ends` its local
    counts; every third new token another rank's, slot -1): every row with
    keys scored bit for bit against AITER's scorer, rows of at most TOPK keys
    too, the top-k as the stock top-k's set, nothing written at the other
    ranks' slots, and `front_dcp_scores` the selected keys' scores (-inf past a
    row's keys), as the sparse backend's score merge reads them."""
    import aiter

    from vllm.models.kimi_k3.amd.ops import fp4_indexer
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import (
        front_dcp_scores,
    )

    S = len(ctxs) * q
    g = torch.Generator(device="cuda").manual_seed(sum(ctxs) + q + 1)
    pool, kv, idx, bt, slots, ends = _dsa_multi_cache(g, ctxs, q)
    slots = slots.clone()
    slots[1::3] = -1
    w, o, mid, (pool, ref, bt, slots, ends), _ = _front_launch(
        g, max(ctxs), S, cache=(pool, kv, idx, bt, slots, ends), qlen=q, dcp=True
    )
    page = pool.stride(0)
    kv = ref.as_strided((ref.size(0), 64, 656), (page, 656, 1), 0)
    idx = ref.as_strided((ref.size(0), 64, 68), (page, 68, 1), 64 * 656)
    qa = mid["qa"]
    kvn = aiter.rms_norm(qa[:, 1536:2048].contiguous(), w["kv_nw"], 1e-5)
    torch.ops._C_cache_ops.concat_and_cache_mla(
        kvn,
        qa[:, 2048:].contiguous(),
        kv,
        slots,
        "fp8_ds_mla",
        torch.ones(1, device="cuda"),
    )
    kn = F.layer_norm(mid["ik"], (128,), w["ln_w"], w["ln_b"], 1e-5)
    fp4_indexer.store_keys(kn, idx, slots)
    assert torch.equal(pool, ref)
    iq = mid["iq"].view(S, 32, 128).contiguous()
    starts = torch.arange(0, S + 1, q, dtype=torch.int32, device="cuda")
    logits = fp4_indexer.score_paged(iq, idx, o["iw"], bt.contiguous(), starts, ends, q)
    torch.accelerator.synchronize()
    assert int(ends.min()) <= 2048 < int(ends.max())
    for t in range(S):
        e = int(ends[t])
        assert torch.equal(o["scores"][t, :e], logits[t, :e]), t
    _assert_same_topk(o["topk"], _stock_topk(logits, ends), logits, ends)
    out = torch.empty(S, 2048, dtype=torch.float32, device="cuda")
    front_dcp_scores(o["scores"], o["topk"], out)
    sel = o["topk"].long()
    valid = sel >= 0
    assert torch.equal(out[valid], logits.gather(1, sel.clamp_min(0))[valid])
    assert torch.isneginf(out[~valid]).all()


@ray.remote(num_gpus=1, max_calls=1)
def _dsa_front_qg_worker(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)

    from vllm.distributed import get_tp_group

    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import (
        front_dcp_scores,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner

    runner = MonoRunner(device, dcp=tp_size, m1=False)
    # 16, 16 and 32 rows; each rank its own weights and key shard
    cases = (
        ((300, 5000), 8),
        ((1000, 2600, 40, 9000), 4),
        ((100, 2047, 3000, 9000), 8),
    )
    done = []
    for ctxs, q in cases:
        S = len(ctxs) * q
        g = torch.Generator(device=device).manual_seed(sum(ctxs) + q + 97 * rank)
        pool, kv, idx, bt, slots, ends = _dsa_multi_cache(g, ctxs, q)
        slots = slots.clone()
        slots[(rank + 1) % 3 :: 3] = -1
        cache = (pool, kv, idx, bt, slots, ends)
        w, ref, _, _, _ = _front_launch(g, max(ctxs), S, cache=cache, qlen=q, dcp=True)
        want = get_tp_group().all_gather(ref["q"], dim=1)
        mine = torch.empty(S, 2048, dtype=torch.float32, device=device)
        front_dcp_scores(ref["scores"], ref["topk"], mine)
        want_sg = get_tp_group().all_gather(mine, dim=1)
        done.append((ctxs, q, S, g, cache, w, ref, want, want_sg))
        for rep in range(2):
            runner.step_begin()
            _, got, _, _, _ = _front_launch(
                g, max(ctxs), S, cache=cache, qlen=q, dcp=True, w=w, runner=runner
            )
            assert torch.equal(got["q"], want), (ctxs, q, rep)
            for name in ("gate", "topk", "pay", "sc", "iw"):
                assert torch.equal(got[name], ref[name]), (ctxs, q, rep, name)
            for t in range(S):
                e = int(ends[t])
                assert torch.equal(got["scores"][t, :e], ref["scores"][t, :e])
    print(f"rank {rank} qg check passed", flush=True)
    # `sg` (with `qg`, as served): the selected keys' scores (-inf at -1)
    # gathered, bit for bit the all-gather of the rank's `front_dcp_scores`
    for ctxs, q, S, g, cache, w, ref, want, want_sg in done:
        runner.step_begin()
        _, got, _, _, _ = _front_launch(
            g, max(ctxs), S, cache=cache, qlen=q, dcp=True, w=w, runner=runner,
            sg=True,
        )  # fmt: skip
        assert torch.equal(got["q"], want), (ctxs, q)
        assert torch.equal(got["topk"], ref["topk"]), (ctxs, q)
        assert torch.equal(got["sg"].view(torch.int32), want_sg.view(torch.int32))
    print(f"rank {rank} sg check passed", flush=True)


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_dsa_front_dcp8_gathers_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """`dsa_front` with `qg` at DCP8: every rank's query through peer memory
    into `q_out` [S, 96, 576], bit for bit the TP group's all-gather of the
    rank's own front's query (rank p's head h at 12 p + h), at 16 and 32 rows
    and over two steps; its other outputs unchanged. With `sg` too: the
    selected keys' scores gathered, bit for bit the all-gather of each rank's
    `front_dcp_scores` (what the sparse backend's merge reads)."""
    multi_process_parallel(monkeypatch, 8, 1, _dsa_front_qg_worker)
