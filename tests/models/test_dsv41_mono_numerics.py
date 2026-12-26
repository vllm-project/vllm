# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerics of the DeepSeek-V4.1 mono decode kernels at TP2 on CDNA4 against the
ops vLLM runs for the same decode step: random weights in the checkpoint's
formats, the step's KV caches as vLLM's insert writes them.

- The whole layer (K1 + K2) against the mHC seams, the ROCm attention op chain,
  the TP all-reduce and `DeepseekV4MoE`.
- The FFN launch against the same FFN half, from wo_b's unreduced output.

Each stage is compared on its own input, so a failure names the stage; the MoE
is checked on the kernels' own FFN input, where routing cannot differ.

On gfx942 at TP4 and TP8, `test_mono_decode_942_replays` runs the composed runner on
the copies of the weights that the model makes at load, at steps of 6, 8, 12 and 42
rows, and replays the steps in one CUDA graph. `test_largestep_hook_matches_moe`
runs one MoE layer's large-step block (`largestep.moe.LargeStepHook.forward`)
against `DeepseekV4MoE.forward` at 48, 144 and 256 rows. The real model's
numerics on gfx942 are checked by `test_dsv41_mono_layers.py`."""

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import replace

import pytest
import ray
import torch

from vllm.platforms import current_platform

from ..utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
HIDDEN, Q_RANK, HEAD_DIM, NOPE, ROPE = 5120, 1280, 512, 448, 64
N_HEADS, O_GROUPS, O_RANK = 64, 8, 1024
WINDOW, TOPK, SWA_BLOCK, CACHE_BLOCK = 128, 512, 32, 128
RECORD, DATA, ALIGN = 584, 576, 576
PLAIN_ROW = 512  # a plain fp8 KV row (--kv-cache-dtype fp8_e4m3)
# the plain cache's per-tensor scales: not 1, so a scale applied twice, or not at
# all, shows (vLLM's default scales are 1)
KV_SCALE, Q_SCALE = 0.5, 0.25
REPLAYS = int(os.environ.get("DSV41_MONO_REPLAYS", "300"))
# The largest delay of a rank, in torch.cuda._sleep cycles.
MAX_SKEW_CYCLES = 200_000
# bounds on the layer parts the whole-layer bounds cannot see (`_check_layers`),
# 1.2-1.5x the largest error on MI355X
ATTN_SHARE = 0.045  # the attention's share of the residual, against bf16 dots
ATTN_SHARE_PLAIN = 0.065  # over plain fp8 rows, which round q and P to e4m3
SHARED_ONLY = 0.02  # the shared expert alone
HC = 4
DRAFT_ROUTING = (128, 3)  # a DSpark draft layer's routed experts and picks
# `test_mono_fast_build_matches_main_942`'s steps, as (requests, tokens a
# request, compress ratio): one and two rows, the widest step of one token tile
# in every ratio and the first step past it, 8, 9 and 11 rows (the attention
# back's first token group full, then one and three tokens in its second), full
# tiles and a row more, 17 rows (two tiles and five tokens, the last one in the
# back's third token group), the widest step of one FP4 group an ug task
# (`runner.UG_ONE_GROUP_ROWS_942`), both sides of 24 rows, 36 rows (the graph
# width a step of five requests is padded to), the widest step; and the widths
# of a DSpark draft layer's FFN launch at one and two requests (5 rows a
# request). Each runs on this many inputs.
EXACT_STEPS = (
    (1, 1, 2), (2, 1, 2), (1, 5, 2), (1, 6, 0), (1, 6, 1), (1, 6, 2), (7, 1, 2),
    (8, 1, 2), (9, 1, 2), (2, 5, 2), (11, 1, 2), (2, 6, 2), (13, 1, 2), (17, 1, 2),
    (3, 6, 2), (4, 6, 2), (5, 5, 2), (6, 6, 2), (7, 6, 2),
)  # fmt: skip
EXACT_INPUTS = int(os.environ.get("DSV41_MONO_EXACT_INPUTS", "4"))
# More steps of that test, on key lists that the indexer's selection ops wrote
# (`_key_lists`), as (compress ratio, requests, tokens a request, each
# request's context, the ops). Row t of a request at context c sees
# (c + t + 1) // ratio compressed entries. The contexts put rows on both
# sides of the two sizes where the ops change what they write: 512 entries
# (a shorter row lists all of its entries in index order, a longer one its
# top 512) and 2048 candidate blocks of 8 (a longer row's candidates are a
# choice). "dense": the decode top-512 of a row of logits, as layers 2, 8, 14
# and 20 run it. "cand": layer 20's candidate blocks, then the top 512 among
# them, as layers 24 to 36 run it. The step widths are ones `EXACT_STEPS` has.
EXACT_KEY_STEPS = (
    (1, 1, 6, (200,), "dense"), (1, 1, 6, (200,), "cand"),
    (1, 1, 6, (507,), "dense"), (1, 1, 6, (507,), "cand"),
    (1, 1, 6, (560,), "dense"), (1, 1, 6, (560,), "cand"),
    (1, 1, 6, (16379,), "dense"), (1, 1, 6, (16379,), "cand"),
    (1, 1, 6, (16400,), "cand"),
    (1, 1, 6, (20000,), "dense"), (1, 1, 6, (20000,), "cand"),
    (1, 1, 6, (60000,), "cand"),
    (2, 1, 6, (600,), "dense"), (2, 1, 6, (1021,), "dense"),
    (2, 1, 6, (32765,), "dense"), (2, 1, 6, (60000,), "dense"),
    (2, 2, 6, (1021, 32765), "dense"),
    (2, 7, 6, (600, 1021, 4000, 32765, 33000, 50000, 60000), "dense"),
)  # fmt: skip
# That test's chains of two whole layers at one token tile, the second on the
# first's outputs, as (the first layer's compress ratio, the second's, which
# of the two run as index sources). The fast build runs the first's K2 and the
# second's K1 as one launch (`DSV41MonoLayer.merges`), main's kernels as two.
EXACT_CHAINS = ((0, 1, ()), (1, 2, (0,)), (2, 2, (1,)))
# the indexer's candidate blocks of the model: 2048 blocks of 8 entries
CAND_BLOCKS, CAND_BLOCK = 2048, 8
# Scratch regions that test compares too: values before a rounding that the
# layer's outputs hide. The wqkv GEMV's partial sums, the attention's partials
# with their statistics and its output, the layer input, the seam's mix
# partials, the picks and their weights, the norms' two MXFP8 codings, the
# shared expert's mid values and the routed experts'. (The router's logit
# partial sums and the routed mid values' codes: `_replay_942`.)
EXACT_REGIONS = (
    "qkvp", "part", "pstat", "xo", "xos", "lin", "pmix", "route", "x8", "x8s",
    "x8r", "x8rs", "smq", "smc", "smid", "mid",
)  # fmt: skip


def _on_cdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 4


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


def _replay_skewed(steps, rank: int, tp: int) -> None:
    """Replays `steps` in one CUDA graph, every replay bit for bit the first
    run. The ranks reach the hand-offs out of step: inside the graph each rank
    is late into each step by its own amount, in another rank order each step,
    and before each replay every rank sleeps a random time."""
    outs = [t for step in steps for t in step()]
    torch.accelerator.synchronize()
    ref = [t.clone() for t in outs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for j, step in enumerate(steps):
            torch.cuda._sleep((rank + j) % tp * MAX_SKEW_CYCLES // tp)
            step()
    gen = torch.Generator().manual_seed(rank)
    for i in range(REPLAYS):
        torch.cuda._sleep(int(torch.randint(MAX_SKEW_CYCLES, (), generator=gen)))
        graph.replay()
        if i % 50 == 49 or i == REPLAYS - 1:
            torch.accelerator.synchronize()
            bad = [
                j for j, (t, r) in enumerate(zip(outs, ref)) if not torch.equal(t, r)
            ]
            assert not bad, f"replay {i}: outputs {bad} differ from the first run"


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative L2 error of `a` against `b`: unlike the cosine, it sees a
    wrong scale."""
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return ((a - b).norm() / b.norm()).item()


# ---------------------------------------------------------------- caches


def _paged_cache(num_blocks: int, block: int, device, plain: bool = False):
    """[blocks, block, 584] u8 over pages of round_up(block * 584, 576) bytes,
    the way vLLM binds a packed V4 cache. `plain`: [blocks, block, 512]."""
    if plain:
        shape = (num_blocks, block, PLAIN_ROW)
        return torch.zeros(shape, dtype=torch.uint8, device=device)
    page = -(-block * RECORD // ALIGN) * ALIGN
    raw = torch.zeros(num_blocks * page, dtype=torch.uint8, device=device)
    return torch.as_strided(raw, (num_blocks, block, RECORD), (page, RECORD, 1))


def _rope(kv: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor):
    """GPT-J RoPE of the last 64 dims (fp32 math, bf16 out)."""
    cs = cos_sin[positions.long()]
    cos, sin = cs[:, :32], cs[:, 32:]
    x = kv.float()
    e, o = x[:, NOPE::2].clone(), x[:, NOPE + 1 :: 2].clone()
    x[:, NOPE::2] = e * cos - o * sin
    x[:, NOPE + 1 :: 2] = e * sin + o * cos
    return x.to(torch.bfloat16)


def _write_records(cache, block: int, slots, kv, fnuz: bool = False):
    """fp8_ds_mla records of roped bf16 kv rows at `slots`: the 448 nope dims
    in e4m3 with a UE8M0 per 64, the rope dims in bf16, as vLLM's insert.
    `fnuz`: the e4m3 bytes in FNUZ with a maximum of 224, as vLLM's gfx942
    window cache holds them. In FNUZ the OCP -0 byte would be NaN. A plain
    cache (`_paged_cache`): all 512 dims e4m3 under `KV_SCALE`."""
    if cache.shape[-1] == PLAIN_ROW:
        slots = slots.to(kv.device).long()
        q = (kv.float() / KV_SCALE).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        cache[slots // block, slots % block] = q.view(torch.uint8)
        return
    fp8, fp8_max = torch.float8_e4m3fn, 448.0
    if fnuz:
        fp8, fp8_max = torch.float8_e4m3fnuz, 224.0
    nope = kv.float()[:, :NOPE].view(-1, 7, 64)
    exp = torch.ceil(torch.log2(nope.abs().amax(-1).clamp_min(1e-4) / fp8_max))
    q = nope * torch.exp2(-exp)[..., None]
    q = q.clamp(-fp8_max, fp8_max).reshape(-1, NOPE)
    data = torch.cat(
        [
            q.to(fp8).view(torch.uint8),
            kv[:, NOPE:].contiguous().view(torch.uint8),
        ],
        1,
    )
    scales = torch.zeros(kv.shape[0], 8, dtype=torch.uint8, device=kv.device)
    scales[:, :7] = (exp + 127).clamp(0, 255).to(torch.uint8)
    n = cache.untyped_storage().nbytes() - cache.storage_offset()
    flat = torch.as_strided(cache, (n,), (1,))
    slots = slots.to(kv.device).long()
    b, o = slots // block, slots % block
    d0 = b * cache.stride(0) + o * DATA
    s0 = b * cache.stride(0) + block * DATA + o * 8
    ar = torch.arange(DATA, device=kv.device)
    flat[(d0[:, None] + ar).reshape(-1)] = data.reshape(-1)
    ar = torch.arange(8, device=kv.device)
    flat[(s0[:, None] + ar).reshape(-1)] = scales.reshape(-1)


def _normed_kv(n: int, kv_norm, g, device):
    x = torch.randn(n, HEAD_DIM, generator=g).to(device)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)) * kv_norm.float()
    return x.to(torch.bfloat16)


def _decode_step(
    ratio: int,
    R: int,
    T: int,
    kv_norm,
    cos_sin,
    seed: int,
    fnuz: bool = False,
    plain: bool = False,
    ctx=None,
    lists=None,
):
    """R requests x T tokens past random contexts: the step's metadata as
    vLLM's builders lay it out, its window rows and (ratio > 0) the compressed
    cache filled, a random top-512 a token. `fnuz`: the window records in
    FNUZ, as on gfx942. The compressed records stay OCP, as vLLM's Triton
    compressor writes them on gfx942 too. `plain`: both caches of plain fp8
    rows. `ctx`: the requests' contexts. `lists`: the tokens' key lists
    ([R * T, 512] int32, -1 past a short row's entries)."""
    g = torch.Generator().manual_seed(seed)
    dev = kv_norm.device
    if ctx is None:
        ctx = [int(c) for c in torch.randint(2000, 40000, (R,), generator=g)]
    assert len(ctx) == R
    M = R * T
    spans = [
        (max(0, c - WINDOW - T) // SWA_BLOCK, (c + T - 1) // SWA_BLOCK) for c in ctx
    ]
    n_swa = 1 + sum(hi - lo + 1 for lo, hi in spans)
    perm = (torch.randperm(n_swa - 1, generator=g) + 1).tolist()
    bt = torch.zeros(R, max(hi for _, hi in spans) + 1, dtype=torch.int64)
    for r, (lo, hi) in enumerate(spans):
        for lb in range(lo, hi + 1):
            bt[r, lb] = perm.pop()
    swa = _paged_cache(n_swa, SWA_BLOCK, dev, plain)

    def slot(r, p):
        return int(bt[r, p // SWA_BLOCK]) * SWA_BLOCK + p % SWA_BLOCK

    pos = [ctx[r] + t for r in range(R) for t in range(T)]
    t2r = [r for r in range(R) for _ in range(T)]
    swa_idx = torch.full((M, WINDOW), -1, dtype=torch.int32)
    swa_len = torch.zeros(M, dtype=torch.int32)
    for i in range(M):
        ps = range(max(pos[i] - WINDOW + 1, 0), pos[i] + 1)
        swa_idx[i, : len(ps)] = torch.tensor([slot(t2r[i], p) for p in ps])
        swa_len[i] = len(ps)
    hist = [
        (r, p) for r in range(R) for p in range(max(0, ctx[r] - WINDOW - T), ctx[r])
    ]
    hp = torch.tensor([p for _, p in hist], device=dev)
    kv = _rope(_normed_kv(len(hist), kv_norm, g, dev), hp, cos_sin)
    _write_records(
        swa, SWA_BLOCK, torch.tensor([slot(r, p) for r, p in hist]), kv, fnuz
    )

    step = dict(
        M=M,
        positions=torch.tensor(pos, dtype=torch.int64, device=dev),
        slot_mapping=torch.tensor(
            [slot(t2r[i], pos[i]) for i in range(M)], dtype=torch.int64, device=dev
        ),
        token_to_req=torch.tensor(t2r, dtype=torch.int32, device=dev),
        swa_indices=swa_idx.to(dev),
        swa_lens=swa_len.to(dev),
        swa_cache=swa,
        topk=None,
        comp_cache=None,
        comp_block_table=None,
        comp_entries=0,
    )
    if ratio:
        entries = CACHE_BLOCK // ratio
        lens = [(c + T) // ratio for c in ctx]
        nblk = [-(-n // entries) for n in lens]
        perm = (torch.randperm(sum(nblk), generator=g) + 1).tolist()
        cbt = torch.zeros(R, max(nblk), dtype=torch.int32)
        for r in range(R):
            for b in range(nblk[r]):
                cbt[r, b] = perm.pop()
        comp = _paged_cache(1 + sum(nblk), entries, dev, plain)
        for r in range(R):
            idx = torch.arange(lens[r])
            slots = cbt[r, idx // entries].long() * entries + idx % entries
            kv = _rope(
                _normed_kv(lens[r], kv_norm, g, dev), (idx * ratio).to(dev), cos_sin
            )
            _write_records(comp, entries, slots, kv)
        topk = torch.full((M, TOPK), -1, dtype=torch.int32)
        for i in range(M):
            cand = (pos[i] + 1) // ratio
            n = min(cand, TOPK)
            if lists is None:
                topk[i, :n] = torch.randperm(cand, generator=g)[:n].to(torch.int32)
                continue
            # every entry of a short row, 512 different ones of a longer row
            keys = lists[i, :n].to(torch.int32)
            assert int(keys.min()) >= 0 and int(keys.max()) < cand, (i, cand)
            assert keys.unique().numel() == n and bool((lists[i, n:] == -1).all()), i
            topk[i, :n] = keys
        step.update(
            topk=topk.to(dev),
            comp_cache=comp,
            comp_block_table=cbt.to(dev),
            comp_entries=entries,
        )
    return step


def _rows(s: dict, a: int, b: int) -> dict:
    """The decode step `s` cut to its rows a .. b - 1, as a step of its own
    on the same caches. The rows keep their request numbers, so the block
    tables of `s` stay valid."""
    cut = dict(s, M=b - a)
    for k in ("positions", "slot_mapping", "token_to_req", "swa_indices", "swa_lens"):
        cut[k] = s[k][a:b]
    if s["topk"] is not None:
        cut["topk"] = s["topk"][a:b]
    return cut


# ---------------------------------------------------------------- weights


def _mxfp8(n: int, k: int, g, device):
    """A random MXFP8 weight [n, k] e4m3 and its E8M0 32 x 32 block scales."""
    w = torch.randn(n, k, generator=g).clamp(-6, 6).to(torch.float8_e4m3fn)
    s = torch.randint(118, 123, (n // 32, k // 32), generator=g, dtype=torch.uint8)
    return w.to(device), s.to(device)


def _random_moe(moe, gd, gr, inter: int) -> None:
    """Random parameters in the loaded layout, before post-load processing: this
    rank's shards (`gd`, a device generator) of the MXFP4 routed experts
    (random nibbles, E8M0 scales; the intermediate past `inter` zero, as the
    loader pads it) and the MXFP8 shared expert (one E8M0 a 32 x 32 block); the
    replicated router from `gr`, seeded alike on every rank."""
    u8 = torch.uint8
    for lin in (moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj):
        n = lin.weight.shape[0]
        w = torch.randn(lin.weight.shape, generator=gd, device=gd.device)
        lin.weight.data.copy_(w.clamp(-6, 6).to(lin.weight.dtype))
        sc = lin.weight_scale.data.view(u8)
        rows = -(-n // 32) if sc.shape[0] == n else sc.shape[0]
        blocks = torch.randint(
            118, 123, (rows, sc.shape[1]), generator=gd, device=gd.device, dtype=u8
        )
        sc.copy_(blocks.repeat_interleave(32, 0)[:n] if sc.shape[0] == n else blocks)
    e = moe.experts.routed_experts
    for name, lo, hi in (("weight", 0, 256), ("weight_scale", 118, 122)):
        for w in ("w13", "w2"):
            t = getattr(e, f"{w}_{name}").data.view(u8)
            t.copy_(
                torch.randint(lo, hi, t.shape, generator=gd, device=gd.device, dtype=u8)
            )
    padded = e.w13_weight.shape[1] // 2
    if padded > inter:
        w13, w2 = e.w13_weight.data.view(u8), e.w2_weight.data.view(u8)
        for half in (0, padded):
            w13[:, half + inter : half + padded] = 0
        w2[..., inter // 2 :] = 0
    for t in (moe.gate.weight, moe.gate.e_score_correction_bias):
        t.data.copy_(torch.randn(t.shape, generator=gr, device=gr.device) * 0.02)


def _draft_moe_942(inter: int, gd, gr) -> dict:
    """A DSpark draft layer's routed experts on gfx942 (DRAFT_ROUTING), as
    fields of `MonoLayerWeights`: this rank's shards (`gd`) of random MXFP4
    experts as the plain copies (`weights942.moe_copies`), and the replicated
    router from `gr`, seeded alike on every rank."""
    from vllm.models.deepseek_v41.amd.mono.weights942 import moe_copies

    e, u8 = DRAFT_ROUTING[0], torch.uint8
    padded = -(-inter // 128) * 128  # the loader's layout: zeros past `inter`

    def ri(lo, hi, *shape):
        return torch.randint(lo, hi, shape, generator=gd, device=gd.device, dtype=u8)

    w13, w2 = ri(0, 256, e, 2 * padded, HIDDEN // 2), ri(0, 256, e, HIDDEN, padded // 2)
    for half in (0, padded):
        w13[:, half + inter : half + padded] = 0
    w2[..., inter // 2 :] = 0
    w13, w13_s, w2, w2_s = moe_copies(
        w13,
        ri(118, 122, e, 2 * padded, HIDDEN // 32),
        w2,
        ri(118, 122, e, HIDDEN, padded // 32),
        inter,
    )
    gate = torch.randn(e, HIDDEN, generator=gr, device=gr.device) * 0.02
    bias = torch.randn(e, generator=gr, device=gr.device) * 0.02
    return dict(
        gate_w=gate.to(torch.bfloat16), bias=bias, w13=w13, w13_s=w13_s, w2=w2,
        w2_s=w2_s,
    )  # fmt: skip


# ---------------------------------------------------------------- the worker


def _numerics_worker(monkeypatch, tp_size, pp_size, rank, port, plain_fp8_kv):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.worker.workspace import init_workspace_manager

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        # the checkpoint's MXFP4 experts run on AITER's MoE; its flags are read
        # at import, so refresh them
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
        rocm_aiter_ops.refresh_env_variables()
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        init_workspace_manager(device)
        _check_layers(rank, tp_size, device, plain_fp8_kv)


@ray.remote(num_gpus=1, max_calls=1)
def _mono_numerics(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _numerics_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port, False)


@ray.remote(num_gpus=1, max_calls=1)
def _mono_numerics_plain_fp8_kv(
    monkeypatch, tp_size, pp_size, rank, distributed_init_port
):
    _numerics_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port, True)


def _check_layers(rank: int, tp: int, device, plain_fp8_kv: bool = False) -> None:
    """The whole layer and the FFN launch against vLLM's chain at TP `tp`.
    `plain_fp8_kv`: over plain fp8 rows (--kv-cache-dtype fp8_e4m3), against
    vLLM's full-cache fp8 insert and aiter's fp8 sparse MLA."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import (
        rocm_mxfp8_block32_gemm,
    )
    from vllm.model_executor.layers.mhc import MHCPreDelayedOp
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    from vllm.models.deepseek_v41.amd.model import DeepseekV4MoE
    from vllm.models.deepseek_v41.amd.mono.layer import MonoBuild, scratch_layout
    from vllm.models.deepseek_v41.amd.mono.runner import (
        AttnWeights,
        DSV41MonoLayer,
        MonoLayerWeights,
    )
    from vllm.models.deepseek_v41.amd.rocm import (
        compute_global_topk_ragged_indices_and_indptr,
    )
    from vllm.models.deepseek_v41.common.rope import build_deepseek_v4_rope
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        build_ragged_indices_from_dense,
        rocm_inverse_rope_mxfp8_rows,
    )

    vc = EngineArgs(
        model=MODEL,
        tensor_parallel_size=tp,
        moe_backend="aiter",
        load_format="dummy",
        max_model_len=65536,
        language_model_only=True,
        attention_config={"indexer_kv_dtype": "mxfp4", "indexer_sparse_logits": True},
    ).create_engine_config()
    cfg = vc.model_config.hf_config
    cfg = getattr(cfg, "text_config", cfg)
    # replicated tensors alike on every rank; each rank's own TP shards
    g = torch.Generator().manual_seed(1000)
    gs = torch.Generator().manual_seed(1001 + rank)
    H, G = N_HEADS // tp, O_GROUPS // tp
    bf = torch.bfloat16

    with set_current_vllm_config(vc), set_default_torch_dtype(bf), device:
        moe = DeepseekV4MoE(vc, prefix="model.layers.21.ffn")
        mhc = MHCPreDelayedOp()
    _random_moe(
        moe,
        torch.Generator(device=device).manual_seed(2001 + rank),
        torch.Generator(device=device).manual_seed(2000),
        inter=2304 // tp,
    )
    # The flag the model sets at load (mono_decode._keep_row_major_at_load): the
    # kernels read the shared expert row-major, not preshuffled for AITER.
    assert moe.shared_experts is not None
    for lin in (moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj):
        lin.keep_row_major_weight = True
    process_weights_after_loading(moe, vc.model_config, device)

    def f32(*shape, s=1.0, gen=g):
        return (torch.randn(*shape, generator=gen) * s).to(device)

    mix = (2 + HC) * HC
    seams = {
        sub: dict(
            fn=f32(mix, HC * HIDDEN, s=0.01),
            scale=f32(3, s=0.5).abs() + 0.5,
            base=f32(mix, s=0.1),
            norm=(1 + f32(HIDDEN, s=0.1)).to(bf),
        )
        for sub in ("attn", "ffn")
    }

    def seam(sub, residual, x, post, comb, pre):
        s = seams[sub]
        return mhc(
            residual, s["fn"], s["scale"], s["base"], cfg.rms_norm_eps,
            cfg.hc_eps, cfg.hc_eps, 2.0, cfg.hc_sinkhorn_iters,
            pre_mix=pre, sublayer_out=x, post_layer_mix=post, comb_res_mix=comb,
            norm_weight=s["norm"], norm_eps=cfg.rms_norm_eps,
        )  # fmt: skip

    def moe_out(x):
        with set_forward_context(None, vc):
            ids = torch.zeros(x.shape[0], dtype=torch.int64, device=device)
            return moe(x.clone(), ids)

    wqkv, wqkv_s = _mxfp8(1792, HIDDEN, g, device)
    wq_b, wq_b_s = _mxfp8(H * HEAD_DIM, Q_RANK, gs, device)
    wo_a, wo_a_s = _mxfp8(G * O_RANK, H // G * HEAD_DIM, gs, device)
    wo_b, wo_b_s = _mxfp8(HIDDEN, G * O_RANK, gs, device)
    q_norm, kv_norm = (1 + f32(Q_RANK, s=0.1)).to(bf), (1 + f32(HEAD_DIM, s=0.1)).to(bf)
    sink = f32(H, gen=gs)
    e, sh = moe.experts.routed_experts, moe.shared_experts
    assert sh is not None
    u8 = lambda t: t.view(torch.uint8)  # noqa: E731
    group = get_tp_group().cpu_group
    runner = DSV41MonoLayer(tp, rank, group, device, plain_fp8_kv=plain_fp8_kv)
    # the tuned builds' reference (``MonoBuild.generic``): at TP2 the steps of
    # every compress ratio take the tuned paths, 12 rows the small-width ones,
    # 36 a partial last token tile; their outputs must match the generic
    # builds' bit for bit.
    generic = (
        DSV41MonoLayer(tp, rank, group, device, generic=True, plain_fp8_kv=plain_fp8_kv)
        if runner.build(1, 2).tuned_front
        else None
    )
    gw, bias = moe.gate.weight.float(), moe.gate.e_score_correction_bias.float()
    f8 = torch.float8_e4m3fn
    scales = {}
    if plain_fp8_kv:
        scales = {
            n: torch.tensor([v], dtype=torch.float32, device=device)
            for n, v in (
                ("kv_scale", KV_SCALE),
                ("q_scale", Q_SCALE),
                ("q_scale_inv", 1.0 / Q_SCALE),
            )
        }

    def top6(x):
        """The top-6 experts as vLLM routes: sqrt(softplus(logits)) + bias."""
        sc = torch.nn.functional.softplus(x.float() @ gw.T).sqrt() + bias
        return sc.topk(6, dim=1).indices.sort(1).values

    steps = []  # each case's launches, on fixed buffers, for the replay stress
    gate_bias = moe.gate.e_score_correction_bias
    # ``hot``: the router's bias on six experts, so every row picks the same six:
    # a down round's rows then overflow its LDS block (``fits`` false in
    # ``moe.down_round_pipe``, which the random routing never reaches)
    for ratio, R, T, hot in (
        (0, 2, 6, False),
        (0, 6, 6, False),
        (1, 1, 6, False),
        (1, 6, 6, False),
        (2, 2, 6, False),
        (2, 6, 6, False),
        (2, 8, 6, False),
        (2, 6, 6, True),
    ):
        saved_bias = gate_bias.detach().clone()
        if hot:
            gate_bias.data[:6] += 100.0
        bias = gate_bias.float()
        with set_current_vllm_config(VllmConfig()):
            rope = build_deepseek_v4_rope(
                cfg, head_dim=HEAD_DIM, rope_head_dim=ROPE,
                max_position_embeddings=cfg.max_position_embeddings,
                compress_ratio=ratio,
            )  # fmt: skip
        cos_sin = rope.cos_sin_cache.to(device=device, dtype=torch.float32)
        s = _decode_step(
            ratio, R, T, kv_norm, cos_sin, seed=7 + ratio, plain=plain_fp8_kv
        )
        M = s["M"]
        mw = MonoLayerWeights(
            attn=AttnWeights(
                layer_id=21, wqkv=wqkv, wqkv_scale=wqkv_s, q_norm=q_norm,
                kv_norm=kv_norm, wq_b=wq_b, wq_b_scale=wq_b_s, wo_a=wo_a,
                wo_a_scale=wo_a_s, wo_b=wo_b, wo_b_scale=wo_b_s, attn_sink=sink,
                cos_sin=cos_sin, ratio=ratio, **scales,
            ),
            hc_attn_fn=seams["attn"]["fn"], hc_attn_scale=seams["attn"]["scale"],
            hc_attn_base=seams["attn"]["base"], attn_norm=seams["attn"]["norm"],
            hc_ffn_fn=seams["ffn"]["fn"], hc_ffn_scale=seams["ffn"]["scale"],
            hc_ffn_base=seams["ffn"]["base"], ffn_norm=seams["ffn"]["norm"],
            gate_w=moe.gate.weight, bias=moe.gate.e_score_correction_bias,
            w13=e.w13_weight, w13_s=e.w13_weight_scale, w2=e.w2_weight,
            w2_s=e.w2_weight_scale, sgu=sh.gate_up_proj.weight,
            sgu_s=u8(sh.gate_up_proj.weight_scale), sw2=sh.down_proj.weight,
            sw2_s=u8(sh.down_proj.weight_scale),
        )  # fmt: skip

        # the layer's inputs at the attention seam (the same on every rank)
        gi = torch.Generator().manual_seed(11)
        res0 = torch.randn(M, HC, HIDDEN, generator=gi)
        res0 = (
            (res0 * torch.rsqrt(res0.pow(2).mean(-1, keepdim=True))).to(bf).to(device)
        )
        x0 = (torch.randn(M, HIDDEN, generator=gi) * 0.5).to(bf).to(device)
        comb0 = torch.rand(M, HC, HC, generator=gi) + 0.1
        for _ in range(20):
            comb0 = comb0 / comb0.sum(-1, keepdim=True)
            comb0 = comb0 / comb0.sum(-2, keepdim=True)
        comb0 = comb0.to(device)
        post0 = (torch.sigmoid(torch.randn(M, HC, 1, generator=gi)) * 2).to(device)
        pre0 = (torch.sigmoid(torch.randn(M, HC, generator=gi)) + 1e-6).to(device)

        # vLLM's decode chain
        res, post, comb, xa, attn_pre = seam("attn", res0, x0, post0, comb0, pre0)
        swa_ind, swa_ptr = build_ragged_indices_from_dense(
            s["swa_indices"].reshape(M, -1), s["swa_lens"]
        )
        top_ind = top_ptr = None
        if ratio:
            valid = torch.ones(M, dtype=torch.bool, device=device)
            top_ind, top_ptr, _ = compute_global_topk_ragged_indices_and_indptr(
                s["topk"], s["token_to_req"], s["comp_block_table"],
                s["comp_entries"], valid,
            )  # fmt: skip
        x8, xs = mxfp8_e4m3_quantize(xa)
        qr_kv = rocm_mxfp8_block32_gemm(x8, xs, wqkv, wqkv_s, bf)
        qr, kv = fused_q_kv_rmsnorm(
            qr_kv[:, :Q_RANK], qr_kv[:, Q_RANK:], q_norm, kv_norm, cfg.rms_norm_eps
        )
        q8, qs = mxfp8_e4m3_quantize(qr)
        q = rocm_mxfp8_block32_gemm(q8, qs, wq_b, wq_b_s, bf).view(M, H, HEAD_DIM)
        swa_pre = s["swa_cache"].clone()
        if plain_fp8_kv:
            q_roped = torch.empty(M, H, HEAD_DIM, dtype=f8, device=device)
            torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
                q, kv, q_roped, s["swa_cache"].view(f8), s["slot_mapping"],
                s["positions"], cos_sin, scales["kv_scale"], scales["q_scale_inv"],
                cfg.rms_norm_eps, SWA_BLOCK, False,
            )  # fmt: skip
        else:
            swa2d = s["swa_cache"].view(s["swa_cache"].shape[0], -1)
            q_roped = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                q, kv, swa2d, s["slot_mapping"], s["positions"], cos_sin, H,
                cfg.rms_norm_eps, SWA_BLOCK, False, False, True, False,
            )  # fmt: skip
        swa_ref = s["swa_cache"].clone()
        # the step's rows are new: the reference's insert changed the cache
        assert not torch.equal(swa_pre.view(torch.uint8), swa_ref.view(torch.uint8))
        # this rank's wo_b output of vLLM's attention and, over plain rows, of
        # the same with bf16 dots: the reference of the attention's share below
        parts = []
        for dots in ("fp8", "bf16") if plain_fp8_kv else (None,):
            attn = torch.empty(M, H, HEAD_DIM, dtype=bf, device=device)
            if plain_fp8_kv:
                # as vLLM's plain path calls it (``deepseek_v4.amd.rocm``)
                comp = s["comp_cache"]
                rocm_aiter_ops.triton_sparse_mla_fwd(
                    q_roped, s["swa_cache"].view(f8), attn, HEAD_DIM**-0.5, swa_ptr,
                    swa_ind, kv_lora_rank=HEAD_DIM, qk_rope_head_dim=0,
                    q_scale=scales["q_scale"], kv_scale=scales["kv_scale"],
                    attn_sink=sink,
                    extra_kv_buffer=None if comp is None else comp.view(f8),
                    extra_kv_indptr=top_ptr, extra_kv_indices=top_ind,
                    has_invalid=False, dot_precision=dots,
                )  # fmt: skip
            else:
                rocm_aiter_ops.triton_sparse_mla_fwd(
                    q_roped, s["swa_cache"], attn, HEAD_DIM**-0.5, swa_ptr, swa_ind,
                    attn_sink=sink, extra_kv_buffer=s["comp_cache"],
                    extra_kv_indptr=top_ptr, extra_kv_indices=top_ind,
                )  # fmt: skip
            a8 = torch.empty(M, H * HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
            a_s = torch.empty(M, H * HEAD_DIM // 32, dtype=torch.uint8, device=device)
            rocm_inverse_rope_mxfp8_rows(attn, s["positions"], cos_sin, ROPE, a8, a_s)
            z = torch.ops.vllm.rocm_dsv41_mxfp8_wo_a_bmm(
                a8, a_s, wo_a, wo_a_s, G, O_RANK
            )
            z8, zs = mxfp8_e4m3_quantize(z)
            parts.append(rocm_mxfp8_block32_gemm(z8, zs, wo_b, wo_b_s, bf).contiguous())
        part = parts[0]
        a = tensor_model_parallel_all_reduce(part.clone())
        a_hi = tensor_model_parallel_all_reduce(parts[1].clone()) if plain_fp8_kv else a
        res2, post2, comb2, xf, ffn_pre = seam("ffn", res, a, post, comb, attn_pre)
        out = moe_out(xf)

        # ---- the whole layer: K1 + K2
        tag = f"ratio {ratio}, {R} x {T}"
        res_of = {}
        swa_of = {}
        runs = (
            (generic, runner)
            if generic is not None and runner.build(M, ratio).tuned_front
            else (runner,)
        )
        for r in runs:
            # each runner inserts the step's rows itself, into the cache as it
            # was before the reference's insert
            s["swa_cache"].copy_(swa_pre)
            o = r.forward(
                mw, x0, res0, post0, comb0, pre0, s["positions"], s["slot_mapping"],
                s["swa_cache"], s["swa_indices"], s["swa_lens"], s["token_to_req"],
                topk_indices=s["topk"], comp_cache=s["comp_cache"],
                comp_block_table=s["comp_block_table"],
            )  # fmt: skip
            b = r.build(M, ratio)
            off = scratch_layout(
                M, tp, ug_groups=b.ug_groups, tuned=b.tuned, front=b.tuned_front
            )["normed"][0]
            normed = r.scratch(M, b.tuned, b.tuned_front, b.ug_groups)[
                off : off + M * HIDDEN * 2
            ]
            mid = (r.res_mid, r.post_a, r.comb_a, r.pre_a)
            res_of[r] = [t.clone() for t in (*o, normed, *(t[:M] for t in mid))]
            swa_of[r] = s["swa_cache"].clone()
        if generic is not None and generic in res_of:
            assert all(map(torch.equal, res_of[runner], res_of[generic])), tag
        # the SWA records K1 writes: every runner's cache, byte for byte,
        # equals the one the reference's insert leaves (a K1 that skipped or
        # misplaced an insert fails here, whatever its attention then reads)
        for got in swa_of.values():
            assert torch.equal(got.view(torch.uint8), swa_ref.view(torch.uint8)), tag
        normed = normed.view(bf).view(M, HIDDEN)
        assert _cos(runner.res_mid[:M], res) > 0.99999, tag
        for got, want in (
            (runner.post_a, post),
            (runner.comb_a, comb),
            (runner.pre_a, attn_pre),
        ):
            torch.testing.assert_close(
                got[:M].view_as(want), want, rtol=1e-4, atol=1e-5
            )
        same_in = moe_out(normed)
        # the attention's own share of the residual, against bf16 dots: its
        # errors hide in the bounds below
        r0 = seam("ffn", res, torch.zeros_like(a), post, comb, attn_pre)[0].float()
        res_hi = seam("ffn", res, a_hi, post, comb, attn_pre)[0].float()
        share = _rel(o[1].float() - r0, res_hi - r0)
        assert share < (ATTN_SHARE_PLAIN if plain_fp8_kv else ATTN_SHARE), (tag, share)
        # relative errors about 3x what the kernels show (0.3-0.5%). Over plain
        # rows the kernels and vLLM's fp8 dots each round q and P to e4m3 and
        # are 0.6-0.7% apart. A window-only layer (ratio 0) attends 128 keys
        # where the others attend 640, so its attention is twice the share of
        # the residual: the two are 1.2-1.3% apart there, in the layer's output
        # and in the FFN's input, as far as each is from vLLM's bf16 dots.
        wide = 2 if plain_fp8_kv and not ratio else 1
        assert _cos(o[1], res2) > 1 - wide * 1e-4, tag
        assert _rel(o[1], res2) < wide * 0.01, tag
        assert _cos(normed, xf) > 0.999 and _rel(normed, xf) < wide * 0.012, tag
        # TODO: back to cos > 0.9999, rel < 0.015 once
        # https://github.com/ROCm/aiter/issues/6548 is fixed: aiter's fused-FP8
        # stage-1 MoE kernels use another MXFP8 scale rule (1.53% at TP4)
        assert _cos(o[0], same_in) > 0.9998 and _rel(o[0], same_in) < 0.02, tag
        # per token, where both FFN inputs pick the same experts
        same = (top6(xf) == top6(normed)).all(1)
        assert same.float().mean() >= 0.5, tag
        tok = torch.nn.functional.cosine_similarity(o[0].float(), out.float(), dim=1)
        assert tok[same].min() > 0.99, tag

        # ---- the FFN launch, from the same unreduced wo_b output
        # (its seam tuned at TP4 / TP8: bit for bit the generic build's; both
        # write the generic scratch)
        off = scratch_layout(M, tp)["normed"][0]
        ffn_of = {}
        runs = (
            (generic, runner)
            if generic is not None and MonoBuild(M, tp, 0, ffn=True).tuned_seam
            else (runner,)
        )
        for r in runs:
            f = r.ffn(mw, part, res, post, comb, attn_pre)
            normed = r.scratch(M, ug_groups=2)[off : off + M * HIDDEN * 2]
            ffn_of[r] = [t.clone() for t in (*f, normed)]
        if generic in ffn_of:
            assert all(map(torch.equal, ffn_of[runner], ffn_of[generic])), tag
        torch.testing.assert_close(f[1], res2, rtol=2**-8, atol=1e-6)
        normed = normed.view(bf).view(M, HIDDEN)
        torch.testing.assert_close(normed, xf, rtol=2**-7, atol=1e-6)
        # TODO: back to 0.9999 / 0.015 with the one above (ROCm/aiter#6548)
        assert _cos(f[0], out) > 0.9998 and _rel(f[0], out) < 0.02, tag
        # the shared expert alone (routed down-projection scales at 2^-37 on
        # both paths): its errors hide in the 2% bound above
        routed_scales = [
            t
            for name, t in moe.experts.named_parameters()
            if "w2" in name and "scale" in name
        ]
        saved_scales = [t.data.clone() for t in routed_scales]
        for t in routed_scales:
            t.data.view(torch.uint8).fill_(127 - 37)
        shared_only = _rel(
            runner.ffn(mw, part, res, post, comb, attn_pre)[0], moe_out(xf)
        )
        for t, saved in zip(routed_scales, saved_scales):
            t.data.copy_(saved)
        assert shared_only < SHARED_ONLY, (tag, shared_only)
        torch.accelerator.synchronize()

        whole, ffn = runner._outs(M, res0), runner._outs(M, res)
        args = (s["positions"], s["slot_mapping"], s["swa_cache"], s["swa_indices"])
        meta = dict(
            topk_indices=s["topk"], comp_cache=s["comp_cache"],
            comp_block_table=s["comp_block_table"],
        )  # fmt: skip

        def step(mw=mw, x0=x0, res0=res0, post0=post0, comb0=comb0, pre0=pre0,
                 args=args, s=s, meta=meta, whole=whole, part=part, res=res,
                 post=post, comb=comb, attn_pre=attn_pre, ffn=ffn):  # fmt: skip
            runner.forward(  # type: ignore[call-arg,misc]
                mw, x0, res0, post0, comb0, pre0, *args, s["swa_lens"],
                s["token_to_req"], **meta, outs=whole,
            )  # fmt: skip
            runner.ffn(mw, part, res, post, comb, attn_pre, outs=ffn)
            return [*whole, *ffn]

        steps.append(step)
        gate_bias.data.copy_(saved_bias)

    # ---- the hand-off protocol: both step widths alternating in one graph
    _replay_skewed(steps, rank, tp)


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
@pytest.mark.parametrize("kv_cache_dtype", ["fp8_ds_mla", "fp8_e4m3"])
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_mono_decode_layer_matches_vllm(
    monkeypatch: pytest.MonkeyPatch, tp: int, kv_cache_dtype: str
):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("flydsl")
    plain = kv_cache_dtype == "fp8_e4m3"
    worker = _mono_numerics_plain_fp8_kv if plain else _mono_numerics
    multi_process_parallel(monkeypatch, tp, 1, worker)


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
@pytest.mark.skipif(not shutil.which("llvm-objdump"), reason="needs llvm-objdump")
@pytest.mark.parametrize("plain_fp8_kv", [False, True])
def test_mono_decode_k2_tp4_no_scratch(
    monkeypatch: pytest.MonkeyPatch, plain_fp8_kv: bool
):
    """TP4 K2 at 14 rows, where the MoE push's peer bases spilled: no scratch."""
    flyc = pytest.importorskip("flydsl.compiler")
    from vllm.models.deepseek_v41.amd.mono.layer import MonoBuild, build_mono_k2
    from vllm.models.minimax_m3.amd.specialized_decode.mono.residency import code_object

    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    k2 = build_mono_k2(MonoBuild(14, 4, 2, plain_fp8_kv=plain_fp8_kv))
    flyc.compile(k2, *[0] * (k2.func.__code__.co_argcount - 1))
    elf = code_object(k2._last_compiled[1]._ir_text)
    isa = subprocess.check_output(["llvm-objdump", "-d", "-"], input=elf)
    assert b"scratch_" not in isa


# ---------------------------------------------------------------- gfx942


def _worker_942(monkeypatch, tp_size, pp_size, rank, port, digests=None):
    """`_replay_942` on one rank. `digests`: "fast" or "main", its other mode
    (`test_mono_fast_build_matches_main_942`) with this GPU's build or with
    the 256-CTA kernels main compiles."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.deepseek_v41.amd.mono.common import plan
    from vllm.v1.worker.workspace import init_workspace_manager

    if digests == "main":
        # The mono package asks for its grid in one place, whose answer it
        # keeps. Take the answer it gives under VLLM_BATCH_INVARIANT (the
        # 256-CTA kernels), without the flag's effect on vLLM's own MoE.
        with monkeypatch.context() as m:
            m.setenv("VLLM_BATCH_INVARIANT", "1")
            plan.one_cta_a_cu.cache_clear()
            assert not plan.one_cta_a_cu(tp_size)
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
        rocm_aiter_ops.refresh_env_variables()
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        init_workspace_manager(device)
        if digests is not None:
            digests = os.path.join(os.environ["DSV41_MONO_EXACT_DIR"], digests)
        _replay_942(rank, tp_size, device, digests)


@ray.remote(num_gpus=1, max_calls=1)
def _mono_replay_942(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _worker_942(monkeypatch, tp_size, pp_size, rank, distributed_init_port)


@ray.remote(num_gpus=1, max_calls=1)
def _mono_exact_942_fast(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _worker_942(monkeypatch, tp_size, pp_size, rank, distributed_init_port, "fast")


@ray.remote(num_gpus=1, max_calls=1)
def _mono_exact_942_main(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _worker_942(monkeypatch, tp_size, pp_size, rank, distributed_init_port, "main")


def _key_lists(path: str, device) -> None:
    """The key lists of `EXACT_KEY_STEPS`, one [rows, 512] int32 a step, to
    `path`: what the indexer's gfx942 selection ops write for rows of random
    logits with the steps' entry counts (`amd/ops/topk.py`)."""
    from vllm.models.deepseek_v41.amd.ops import topk

    ext = topk._load()
    width = 1 << 16
    gen = torch.Generator(device=device).manual_seed(777)
    lists = []
    for ratio, R, T, ctx, ops in EXACT_KEY_STEPS:
        ends = [(c + t + 1) // ratio for c in ctx for t in range(T)]
        M = R * T
        assert max(ends) <= width
        seq = torch.tensor(ends, dtype=torch.int32, device=device)
        own = torch.randn(M, width, device=device, generator=gen) * 4.0
        got = torch.full((M, TOPK), -7, dtype=torch.int32, device=device)
        if ops == "dense":
            topk.top_k_per_row_decode_512(own, T, seq.view(M, 1), got)
        else:
            # layer 20's blocks from its own logits; then a later layer's
            # logits of those blocks' entries as a compact row, and its top 512
            cand = torch.full((M, CAND_BLOCKS), -7, dtype=torch.int32, device=device)
            l20 = torch.randn(M, width, device=device, generator=gen) * 4.0
            ext.candidate_blocks(l20, seq, 1, CAND_BLOCK, cand)
            cols = cand.long()[:, :, None] * CAND_BLOCK + torch.arange(
                CAND_BLOCK, device=device
            )
            live = (cand.long()[:, :, None] >= 0) & (cols < seq.long()[:, None, None])
            cols, live = cols.reshape(M, -1), live.reshape(M, -1)
            logits = own.gather(1, cols.clamp(0, width - 1))
            logits = torch.where(live, logits, -torch.inf).contiguous()
            ids = torch.where(live, cols, -1).to(torch.int32).contiguous()
            ext.compact_top_k_512_regs(logits, ids, seq.view(M, 1), T, got)
        torch.accelerator.synchronize()
        lists.append(got.cpu())
    torch.save(lists, path)


@ray.remote(num_gpus=1, max_calls=1)
def _mono_exact_942_lists(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        _key_lists(os.path.join(os.environ["DSV41_MONO_EXACT_DIR"], "lists.pt"), device)


def _digest(t: torch.Tensor) -> str:
    t = t.detach().cpu()
    if t.dtype == torch.bfloat16:  # which numpy does not have
        t = t.contiguous().view(torch.int16)
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def _scratch_942(runner, b) -> dict:
    """The regions of the runner's scratch for a whole layer's build `b`, by
    name (`layer.scratch_layout`), as int32 words."""
    from vllm.models.deepseek_v41.amd.mono.layer import _layout

    buf = runner.scratch(b.tokens, b.tuned, b.tuned_front)
    return {
        name: buf[o : o + n // 4 * 4].view(torch.int32)
        for name, (o, n) in _layout(b).items()
    }


def _routed_experts(regions: dict, M: int) -> int:
    """How many experts a step of M rows routed to: the expert ids of route
    copy 0 (`moe.stage_route`: a token's ids, then its weights, as mailbox
    pairs)."""
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import TOPK as PICKS

    ids = regions["route"][0::2][: M * 2 * PICKS].view(M, 2 * PICKS)[:, :PICKS]
    return int(ids.unique().numel())


def _replay_942(rank: int, tp: int, device, digests: str | None = None) -> None:
    """The composed gfx942 runner at TP4 or TP8 on the copies of the weights
    that the model makes at load. The steps have 6 rows (one GEMV pass), 8 rows (two
    passes, the second one padded), 12 rows (two requests) and 42 rows (seven
    passes, the most that the gfx942 kernels take). The padded pass must leave
    the real rows alone, and the steps alternating in one CUDA graph must give
    the first run's outputs bit for bit at every replay. The fast build's
    graph also holds three 6-row layers end to end, the K2 of each but the
    last and the next's K1 as one launch (`DSV41MonoLayer.merges`): two merged
    launches in a row, an index source's selection between them.

    `digests`: a directory. The steps of `EXACT_STEPS` instead, each on
    `EXACT_INPUTS` inputs, and into the directory a digest of every output of
    every launch (a layer with compressed keys once more as an index source,
    with what K1 hands the top-k selection; the ratio 2 steps of 6 and 12 rows
    once more on a settled residual, K1 without its fold), of the window cache
    after it and of the scratch regions of `EXACT_REGIONS`; then the two-layer
    chains of `EXACT_CHAINS`, every output of both layers."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v41.amd import mono_decode
    from vllm.models.deepseek_v41.amd.model import DeepseekV4MoE
    from vllm.models.deepseek_v41.amd.mono.attention.plan import Dims
    from vllm.models.deepseek_v41.amd.mono.runner import (
        AttnWeights,
        DSV41MonoLayer,
        MonoLayerWeights,
    )
    from vllm.models.deepseek_v41.amd.mono.weights942 import (
        folded,
        linear_copy,
        moe_copies,
    )
    from vllm.models.deepseek_v41.common.rope import build_deepseek_v4_rope
    from vllm.utils.torch_utils import set_default_torch_dtype

    vc = EngineArgs(
        model=MODEL,
        tensor_parallel_size=tp,
        moe_backend="aiter",
        load_format="dummy",
        max_model_len=65536,
        language_model_only=True,
    ).create_engine_config()
    cfg = vc.model_config.hf_config
    cfg = getattr(cfg, "text_config", cfg)
    # replicated tensors alike on every rank; each rank's own TP shards
    g = torch.Generator().manual_seed(1000)
    gs = torch.Generator().manual_seed(1001 + rank)
    H, G = N_HEADS // tp, O_GROUPS // tp
    bf = torch.bfloat16

    with set_current_vllm_config(vc), set_default_torch_dtype(bf), device:
        moe = DeepseekV4MoE(vc, prefix="model.layers.21.ffn")
    e, sh = moe.experts.routed_experts, moe.shared_experts
    assert sh is not None
    # The hooks that the model sets at load (mono_decode._copy_942_at_load).
    # The routed experts are copied from the plain tensors before vLLM's MoE
    # backend converts them, and the shared expert from the bf16 weights that
    # vLLM dequantizes at load.
    mono_decode._capture_plain_experts(e)
    for lin in (sh.gate_up_proj, sh.down_proj):
        mono_decode._copy_linear_at_load(lin)
    inter = mono_decode._routed_inter_942()
    _random_moe(
        moe,
        torch.Generator(device=device).manual_seed(2001 + rank),
        torch.Generator(device=device).manual_seed(2000),
        inter=inter,
    )
    # A layer of the FFN launch keeps the plain copy of w13 where a whole
    # layer's is folded (`mono_decode._copy_942_at_load`).
    ffn_w13 = None
    if folded(inter):
        ffn_w13 = moe_copies(
            e.w13_weight.data,
            mono_decode._scale_bytes(e.w13_weight_scale.data),
            e.w2_weight.data,
            mono_decode._scale_bytes(e.w2_weight_scale.data),
            inter,
        )[:2]
    process_weights_after_loading(moe, vc.model_config, device)

    def f32(*shape, s=1.0, gen=g):
        return (torch.randn(*shape, generator=gen) * s).to(device)

    def attn_copy(n: int, k: int, gen):
        """A random MXFP8 attention linear as vLLM keeps it on gfx942, bf16
        values with each 32 x 32 block's code repeated over the block's 32
        rows, and its copy for the kernels, as the load hook makes it."""
        w8, s = _mxfp8(n, k, gen, device)
        mul = torch.exp2(s.float() - 127.0)
        mul = mul.repeat_interleave(32, 0).repeat_interleave(32, 1)
        return linear_copy((w8.float() * mul).to(bf), s.repeat_interleave(32, 0))

    mix = (2 + HC) * HC
    seams = {
        sub: dict(
            fn=f32(mix, HC * HIDDEN, s=0.01),
            scale=f32(3, s=0.5).abs() + 0.5,
            base=f32(mix, s=0.1),
            norm=(1 + f32(HIDDEN, s=0.1)).to(bf),
        )
        for sub in ("attn", "ffn")
    }
    wqkv = attn_copy(1792, HIDDEN, g)
    wq_b = attn_copy(H * HEAD_DIM, Q_RANK, gs)
    wo_a = attn_copy(G * O_RANK, H // G * HEAD_DIM, gs)
    wo_b = attn_copy(HIDDEN, G * O_RANK, gs)
    q_norm, kv_norm = (1 + f32(Q_RANK, s=0.1)).to(bf), (1 + f32(HEAD_DIM, s=0.1)).to(bf)
    sink = f32(H, gen=gs)
    w13, w13_s, w2, w2_s, *bases = e.mono942  # bases: of a folded w13
    (sgu, sgu_s), (sw2, sw2_s) = sh.gate_up_proj.mono942, sh.down_proj.mono942
    runner = DSV41MonoLayer(tp, rank, get_tp_group().cpu_group, device)

    def inputs(M: int, seed: int = 11):
        """The layer's inputs at the attention seam, the same on every rank:
        x, residual, post mix, res mix, pre mix."""
        gi = torch.Generator().manual_seed(seed)
        res = torch.randn(M, HC, HIDDEN, generator=gi)
        res = (res * torch.rsqrt(res.pow(2).mean(-1, keepdim=True))).to(bf).to(device)
        x = (torch.randn(M, HIDDEN, generator=gi) * 0.5).to(bf).to(device)
        comb = torch.rand(M, HC, HC, generator=gi) + 0.1
        for _ in range(20):
            comb = comb / comb.sum(-1, keepdim=True)
            comb = comb / comb.sum(-2, keepdim=True)
        post = (torch.sigmoid(torch.randn(M, HC, 1, generator=gi)) * 2).to(device)
        pre = (torch.sigmoid(torch.randn(M, HC, generator=gi)) + 1e-6).to(device)
        return x, res, post, comb.to(device), pre

    def launch(ws, s, ins, part, bufs=(None, None, None), whole=True, ffn=True, **kw):
        """One step's launches as the model orders them: (`whole`) the whole
        layer (K1 + K2; `kw`: `runner.forward`'s `select`, as an index source,
        and `fold`), then (`ffn`) the FFN launch of that layer and of a DSpark
        draft layer (`ws`: the three layers' weights). The FFN launches take
        the step's inputs as their attention seam's outputs."""
        mw, fw, dw = ws
        x, res, post, comb, pre = ins
        outs = []
        if whole:
            outs += runner.forward(
                mw, x, res, post, comb, pre, s["positions"], s["slot_mapping"],
                s["swa_cache"], s["swa_indices"], s["swa_lens"], s["token_to_req"],
                topk_indices=s["topk"], comp_cache=s["comp_cache"],
                comp_block_table=s["comp_block_table"], outs=bufs[0], **kw,
            )  # fmt: skip
        if ffn:
            outs += runner.ffn(fw, part, res, post, comb, pre, outs=bufs[1])
            outs += runner.ffn(
                dw, part, res, post, comb, pre, outs=bufs[2], topk=DRAFT_ROUTING[1]
            )
        return outs

    draft_moe = _draft_moe_942(
        inter,
        torch.Generator(device=device).manual_seed(3001 + rank),
        torch.Generator(device=device).manual_seed(3000),
    )

    def layers(ratio: int, R: int, T: int, ctx=None, lists=None, layer_id: int = 21):
        """A decode step of R requests x T tokens, and the weights of the
        three layers `launch` runs on it. `ctx`, `lists`: the requests'
        contexts and the tokens' key lists (`_decode_step`)."""
        with set_current_vllm_config(VllmConfig()):
            rope = build_deepseek_v4_rope(
                cfg, head_dim=HEAD_DIM, rope_head_dim=ROPE,
                max_position_embeddings=cfg.max_position_embeddings,
                compress_ratio=ratio,
            )  # fmt: skip
        cos_sin = rope.cos_sin_cache.to(device=device, dtype=torch.float32)
        s = _decode_step(
            ratio, R, T, kv_norm, cos_sin, seed=7 + ratio, fnuz=True,
            ctx=ctx, lists=lists,
        )  # fmt: skip
        attn = AttnWeights(
            layer_id=layer_id, wqkv=wqkv[0], wqkv_scale=wqkv[1], q_norm=q_norm,
            kv_norm=kv_norm, wq_b=wq_b[0], wq_b_scale=wq_b[1], wo_a=wo_a[0],
            wo_a_scale=wo_a[1], wo_b=wo_b[0], wo_b_scale=wo_b[1], attn_sink=sink,
            cos_sin=cos_sin, ratio=ratio,
        )  # fmt: skip
        attn.check(Dims(tp))
        mw = MonoLayerWeights(
            attn=attn,
            hc_attn_fn=seams["attn"]["fn"], hc_attn_scale=seams["attn"]["scale"],
            hc_attn_base=seams["attn"]["base"], attn_norm=seams["attn"]["norm"],
            hc_ffn_fn=seams["ffn"]["fn"], hc_ffn_scale=seams["ffn"]["scale"],
            hc_ffn_base=seams["ffn"]["base"], ffn_norm=seams["ffn"]["norm"],
            gate_w=moe.gate.weight, bias=moe.gate.e_score_correction_bias,
            w13=w13, w13_s=w13_s, w2=w2, w2_s=w2_s, sgu=sgu, sgu_s=sgu_s,
            sw2=sw2, sw2_s=sw2_s, w13_bases=bases[0] if bases else None,
        )  # fmt: skip
        mw.check_942(tp, moe.n_routed_experts)
        # the layer as the FFN launch's: vLLM's attention, the plain w13
        fw = replace(mw, attn=None)
        if ffn_w13 is not None:
            fw = replace(fw, w13=ffn_w13[0], w13_s=ffn_w13[1], w13_bases=None)
        fw.check_942(tp, moe.n_routed_experts)
        # a DSpark draft layer, which takes only the FFN launch on gfx942
        dw = replace(fw, **draft_moe)
        dw.check_942(tp, DRAFT_ROUTING[0])
        return s, (mw, fw, dw)

    # the chains' runner, which merges a 6-row step's boundaries where the
    # build does (`DSV41MonoLayer.merges`: the fast build, on a runner of its
    # own -- one that merges a width keeps that width's layer outputs in
    # buffers of its own)
    merger = runner
    if runner.build(6, 0).fast:
        merger = DSV41MonoLayer(
            tp, rank, get_tp_group().cpu_group, device, merge_widths=(6,)
        )
        assert merger.merges(6)

    def run_chain(ws, ss, ins, selects, bufs=None):
        """Whole layers end to end on `merger`, each on the outputs of the one
        before (`ws`, `ss`: their weights and steps, each layer with caches of
        its own and layer ids of alternating parity: K1's buffers and a
        layer's outputs go by it): where the runner merges the width, a
        layer's K2 and the next's K1 as one launch. `selects`: layer -> its
        `select`, as an index source. -> every layer's outputs."""
        outs = []
        for li, (w, s) in enumerate(zip(ws, ss)):
            ins = merger.forward(
                w, *ins, s["positions"], s["slot_mapping"], s["swa_cache"],
                s["swa_indices"], s["swa_lens"], s["token_to_req"],
                topk_indices=s["topk"], comp_cache=s["comp_cache"],
                comp_block_table=s["comp_block_table"],
                outs=bufs[li] if bufs else None, select=selects.get(li),
                defer=li + 1 < len(ws) and merger.merges(s["M"]),
            )  # fmt: skip
            outs += ins
        return outs

    if digests is not None:
        from vllm.models.deepseek_v41.amd.mono.layer import MonoBuild, _k2_sq
        from vllm.models.deepseek_v41.amd.mono.runner import UG_ONE_GROUP_ROWS_942
        from vllm.models.deepseek_v41.amd.mono.stages.dims import Dims as MoeDims

        d = MoeDims(tp)
        found, zero, experts = {}, {}, 0
        key_lists = torch.load(os.path.join(os.path.dirname(digests), "lists.pt"))
        steps = [(ratio, R, T, None, None, "") for R, T, ratio in EXACT_STEPS]
        steps += [
            (ratio, R, T, ctx, lists, f", {ops} keys at {list(ctx)}")
            for (ratio, R, T, ctx, ops), lists in zip(EXACT_KEY_STEPS, key_lists)
        ]
        for ratio, R, T, ctx, lists, keys in steps:
            s, ws = layers(ratio, R, T, ctx, lists)
            M = s["M"]
            b = MonoBuild(M, tp, ratio, ug_groups=runner.ug_of(M))
            for i in range(EXACT_INPUTS):
                ins = inputs(M, seed=100 + i)
                part = (torch.randn(M, HIDDEN, generator=gs) * 0.1).to(bf).to(device)
                step = f"{M} rows, ratio {ratio}{keys}, inputs {i}"
                # the whole layer as in service, on whatever the scratch
                # holds; then once more on a cleared scratch, for what the
                # step itself leaves there (the FFN launches of main's
                # kernels write the same scratch)
                whole = launch(ws, s, ins, part, ffn=False)
                torch.accelerator.synchronize()
                scratch = _scratch_942(runner, b)
                for w in scratch.values():
                    w.zero_()
                again = launch(ws, s, ins, part, ffn=False)
                torch.accelerator.synchronize()
                assert all(torch.equal(x, y) for x, y in zip(whole, again)), step
                vals = {f"whole layer {j}": t for j, t in enumerate(whole)}
                vals |= {name: scratch[name] for name in EXACT_REGIONS}
                # the router's logit partial sums: the sq seam's router has a
                # region of its own
                vals["router logits"] = scratch["rlogit" if _k2_sq(b) else "logit"]
                # the routed mid values' codes, a row a pick. Past an odd
                # count of real groups an ug task of two groups also writes
                # the first padding group's code, which nothing reads, and one
                # of one group does not: at the widths where the fast build
                # takes one group its padding words are 0, and the real
                # groups' codes are compared. The fast build keeps a code as
                # the f32 2^(code - 120), a positive power of two; a word no
                # group wrote is 0
                mids = scratch["mids"]
                if M <= UG_ONE_GROUP_ROWS_942:
                    real = d.inter_real // 32
                    mids = mids.view(-1, d.inter // 32)
                    assert not (b.fast and bool(mids[:, real:].any())), step
                    mids = mids[:, :real]
                if b.fast:
                    assert bool((mids >= 0).all()), step
                    assert not bool((mids & 0x7FFFFF).any()), step
                    mids = torch.where(mids != 0, (mids >> 23) - 7, mids)
                vals["mids"] = mids
                # (now: the launches below write the scratch again)
                found[step] = {name: _digest(t) for name, t in vals.items()}
                zero[step] = [name for name, t in vals.items() if not bool(t.any())]
                if (M, ratio) == (6, 2) and ctx is None:
                    experts = max(experts, _routed_experts(scratch, M))
                # the FFN launches do not read the keys: once a step width
                vals, outs = {}, []
                if ctx is None:
                    outs = launch(ws, s, ins, part, whole=False)
                    vals = {f"FFN launches {j}": t for j, t in enumerate(outs)}
                if (M, ratio) in ((6, 2), (12, 2)) and ctx is None:
                    # once more on a settled residual, as the first layer
                    # takes it: K1 without its fold
                    settled = launch(ws, s, ins, part, ffn=False, fold=False)
                    outs += settled
                    vals |= {f"settled residual {j}": t for j, t in enumerate(settled)}
                if ratio:
                    # once more as an index source: K1 also hands its normed
                    # input and qr to the top-k selection (the top-k stays),
                    # and the keys are listed by a launch of their own or, in
                    # the fast build, by K2's split units
                    seen: list = []
                    index = launch(
                        ws, s, ins, part, ffn=False,
                        select=lambda normed, qr, qx=None, seen=seen: seen.extend(
                            (normed.clone(), qr.clone())
                        ),
                    )  # fmt: skip
                    outs += index + seen
                    vals |= {f"index source {j}": t for j, t in enumerate(index + seen)}
                torch.accelerator.synchronize()
                assert all(bool(t.isfinite().all()) for t in (*whole, *outs)), step
                vals["window cache"] = s["swa_cache"]
                found[step] |= {name: _digest(t) for name, t in vals.items()}
                zero[step] += [name for name, t in vals.items() if not bool(t.any())]
        # every chain's second layer, alive to the end: a merged launch takes
        # that layer's K1 arguments as a block, then no two chains' equal
        held = []
        for ra, rb, index in EXACT_CHAINS:
            sa, (wa, _, _) = layers(ra, 1, 6, layer_id=20)
            sb, (wb, _, _) = layers(rb, 1, 6)
            held += [sb, wb]
            for i in range(EXACT_INPUTS):
                step = f"6 rows, ratio {ra} then {rb}, index {list(index)}, inputs {i}"
                kept: list = []

                def keep(normed, qr, qx=None, kept=kept):
                    # what K1 hands an index source's selection (the top-k stays)
                    kept.extend((normed.clone(), qr.clone()))

                selects = dict.fromkeys(index, keep)
                outs = run_chain((wa, wb), (sa, sb), inputs(6, seed=200 + i), selects)
                torch.accelerator.synchronize()
                outs += kept
                assert all(bool(t.isfinite().all()) for t in outs), step
                # (here: the fast build's outputs are the runner's own buffers,
                # which the next chain writes)
                vals = {f"two layers {j}": t for j, t in enumerate(outs)}
                vals["window cache"] = sb["swa_cache"]
                found[step] = {name: _digest(t) for name, t in vals.items()}
                zero[step] = [name for name, t in vals.items() if not bool(t.any())]
        # what tells the fast build's pass from main's kernels'
        b = MonoBuild(6, tp, 2)
        report = dict(
            build=[b.ctas, b.fast, bool(bases)],
            # the chains whose boundary `merger` ran as one launch: their
            # argument blocks (`held`: one a chain)
            merged=len(merger._arg_blocks),
            experts=experts,
            steps=found,
            zero={step: names for step, names in zero.items() if names},
        )
        with open(os.path.join(digests, f"rank{rank}.json"), "w") as f:
            json.dump(report, f)
        return

    steps = []  # each case's launches, on fixed buffers, for the replay stress
    for ratio, R, T in ((1, 1, 6), (0, 8, 1), (2, 2, 6), (2, 7, 6)):
        s, ws = layers(ratio, R, T)
        M = s["M"]
        ins = inputs(M)
        # this rank's unreduced wo_b output, for the FFN launches
        part = (torch.randn(M, HIDDEN, generator=gs) * 0.1).to(bf).to(device)
        bufs = tuple(runner._outs(M, ins[1]) for _ in ws)
        outs = launch(ws, s, ins, part, bufs)
        tag = f"ratio {ratio}, {R} x {T}"
        # (output, rows) of every output with a value that is not finite
        nonfinite = [
            (j, (~t.isfinite()).reshape(M, -1).any(1).nonzero().flatten().tolist())
            for j, t in enumerate(outs)
            if not bool(t.isfinite().all())
        ]
        assert not nonfinite, f"{tag}: rows that are not finite, by output: {nonfinite}"

        if M == 8:
            # The second GEMV pass holds rows 6 and 7 and four padding rows.
            # Each row must come out as it does in a step without the other
            # rows: rows 0 .. 5 as a step of 6 rows, rows 6 and 7 as a step of
            # 2 rows.
            for a, b in ((0, 6), (6, 8)):
                cut = [t[a:b].contiguous() for t in (*ins, part)]
                alone = launch(ws, _rows(s, a, b), cut[:5], cut[5])
                for i, (t, want) in enumerate(zip(outs, alone)):
                    assert torch.equal(t[a:b], want), (
                        f"{tag}: output {i} of rows {a} .. {b - 1} differs from "
                        f"a step of those rows alone, by up to "
                        f"{(t[a:b].float() - want.float()).abs().max().item()}"
                    )

        steps.append(
            lambda ws=ws, s=s, ins=ins, part=part, bufs=bufs: launch(
                ws, s, ins, part, bufs
            )
        )

    if merger.merges(6):
        # the fast build's merged launches in the graph too: three layers end
        # to end, the K2 of each but the last and the next's K1 as one launch
        # (two in a row, as the model's run, the second behind an index
        # source's selection), then FFN launches on that runner's peer buffer
        ss, wss = zip(*(layers(1, 1, 6, layer_id=20 + j) for j in range(3)))
        fw, dw = wss[-1][1:]
        ins = inputs(6)
        part = (torch.randn(6, HIDDEN, generator=gs) * 0.1).to(bf).to(device)
        bufs = tuple(merger._outs(6, ins[1]) for _ in range(5))
        handed: list = []

        def copy_handed(normed, qr, qx=None):
            # what K1 hands the selection, into the first run's copies
            if handed:
                handed[0].copy_(normed)
                handed[1].copy_(qr)
            else:
                handed.extend((normed.clone(), qr.clone()))

        def merged_step():
            outs = run_chain([w[0] for w in wss], ss, ins, {1: copy_handed}, bufs[:3])
            outs += merger.ffn(fw, part, *ins[1:], outs=bufs[3])
            outs += merger.ffn(dw, part, *ins[1:], outs=bufs[4], topk=DRAFT_ROUTING[1])
            return outs + handed

        steps.append(merged_step)

    # the hand-off protocol: the four step widths alternating in one graph,
    # each a K2 and two FFN launches on one peer buffer (a fast build's K2
    # keeps its RS and AG regions past the halves, `layer.peer_alloc_bytes`)
    _replay_skewed(steps, rank, tp)
    # the graph holds the merged launches: their argument blocks were captured
    assert len(merger._captured_blocks) == 2 * merger.merges(6)


@pytest.mark.skipif(not _on_gfx942(), reason="the gfx942 mono kernels")
@pytest.mark.parametrize("tp", [4, 8])
# A hand-off that misses a wait hangs. The thread method ends the run with the
# test named; the signal method cannot interrupt the Ray ranks.
@pytest.mark.timeout(600, method="thread")
def test_mono_decode_942_replays(monkeypatch: pytest.MonkeyPatch, tp: int):
    # The gfx942 kernels build for TP4 and TP8. At TP8 a rank has 8 heads,
    # one padded 16-wide head tile, and a 288-wide routed intermediate, whose
    # w2 rows end in a single K block.
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("flydsl")
    multi_process_parallel(monkeypatch, tp, 1, _mono_replay_942)


@pytest.mark.skipif(not _on_gfx942(), reason="the gfx942 mono kernels")
@pytest.mark.timeout(3600, method="thread")
def test_mono_fast_build_matches_main_942(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """gfx942's fast build (TP8 on an MI300X) gives main's values bit for
    bit: every output of the whole layer and of the FFN
    launches beside it, the window cache after the step and the values the
    step leaves in the scratch before its roundings (`EXACT_REGIONS`), at the
    step widths of `EXACT_STEPS` on every rank, against the same tree's
    256-CTA kernels (the ones it compiles under VLLM_BATCH_INVARIANT, which
    are main's). One of the 6-row steps routes to at least 32 experts. A 6-row
    and a 12-row step also run the whole layer on a settled residual, without
    K1's fold (the first layer's K1). The chains of `EXACT_CHAINS` run two
    layers end to end at 6 rows, where the fast build merges the first's K2
    and the second's K1 into one launch and main's kernels stay two.

    The steps of `EXACT_STEPS` take random key lists of 512 keys a row. The
    steps of `EXACT_KEY_STEPS` take lists that the indexer's selection ops
    wrote: rows of fewer than 512 entries, of exactly 512 and a few more, and
    rows on both sides of 2048 candidate blocks. One task on one GPU writes
    those lists once, before the two passes, and every rank of both passes
    reads that file. The ops write the same keys in an order that can change
    from one call to the next (past 512 candidates in a prefill row, past 2048
    candidate blocks in a decode row), and the attention sums a row's keys in
    chunks in list order, rounding each chunk to bf16: the same keys in
    another order do not give the same bits, in main's kernels either. Lists
    that each rank selected for itself would differ between the two passes
    for that reason alone.

    What this is not: the caches hold records that the test wrote, not ones
    of vLLM's prefill or compressor, and the lists are the ops' choices on
    random logits, not a model's. It holds the two builds equal on the forms
    of list the ops write, not the served model end to end."""
    from vllm.models.deepseek_v41.amd.mono.common import arch, plan

    if torch.accelerator.device_count() < 8:
        pytest.skip("needs 8 GPUs")
    pytest.importorskip("flydsl")
    if arch.k2_ctas(8) != plan.FAST_CTAS:
        pytest.skip("this GPU takes the 256-CTA kernels: nothing to compare")
    monkeypatch.setenv("DSV41_MONO_EXACT_DIR", str(tmp_path))
    multi_process_parallel(monkeypatch, 1, 1, _mono_exact_942_lists)
    for kind, worker in (
        ("fast", _mono_exact_942_fast),
        ("main", _mono_exact_942_main),
    ):
        (tmp_path / kind).mkdir()
        multi_process_parallel(monkeypatch, 8, 1, worker)
    for rank in range(8):
        fast, main = (
            json.loads((tmp_path / kind / f"rank{rank}.json").read_text())
            for kind in ("fast", "main")
        )
        # [K2's CTAs, `MonoBuild.fast`, the whole layer's w13 folded]
        assert fast["build"] == [plan.FAST_CTAS, True, True], fast["build"]
        assert main["build"] == [plan.BLOCKS, False, False], main["build"]
        # the fast build ran every chain's boundary as one launch, main's none
        merged = (fast["merged"], main["merged"])
        assert merged == (len(EXACT_CHAINS), 0), merged
        assert fast["steps"].keys() == main["steps"].keys() and fast["steps"]
        differ = [
            (step, name)
            for step, found in fast["steps"].items()
            for name in found.keys() | main["steps"][step].keys()
            if found.get(name) != main["steps"][step].get(name)
        ]
        assert not differ, (
            f"rank {rank}: (step, value) where the fast build differs from "
            f"main's kernels: {sorted(differ)[:24]} ({len(differ)} in all)"
        )
        assert fast["experts"] == main["experts"] >= 32, (
            fast["experts"],
            main["experts"],
        )
        # equal digests of values that are all zero would hold nothing
        for kind, report in (("fast", fast), ("main", main)):
            names = sorted(
                {name for found in report["zero"].values() for name in found}
            )
            assert not names, (
                f"rank {rank}, {kind} pass: compared values that are all zero: "
                f"{names} at {sorted(report['zero'])[:6]} "
                f"({len(report['zero'])} steps in all)"
            )


# ------------------------------------------------- gfx942 large-step MoE block


# The hook test's tolerances, relative L2 against the float64 reference, about
# 1.5x the errors measured on MI300X TP4 (24 Nov 2026: stock 3.9e-3, block
# 4.4e-2, every M alike). The block quantizes x and the intermediate h to MXFP8
# (e4m3, 3 mantissa bits, one power-of-two scale per 32 values), as the mono
# decode layer does, while stock keeps them in bf16, so the block is further
# from float64 by design. A wrong expert, weight or scale gives about 1.
LS_STOCK_RTOL = 3e-2  # bf16 activations and h, f32 accumulation
LS_BLOCK_RTOL = 6.5e-2  # x and h to MXFP8, h and each pick to bf16
LS_TIE_MARGIN = 1e-4  # float64 score gap below which a row is a routing tie
# Image-token routing: every fourth token is an image sentinel id, which picks
# experts with the second bias (`gate.bias_vl`).
LS_IMAGE_EVERY = 4

# The case reaches the Ray workers as an environment variable: "rows,image".
LS_CASE = "DSV41_LARGESTEP_HOOK_CASE"


@ray.remote(num_gpus=1, max_calls=1)
def _largestep_hook(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.worker.workspace import init_workspace_manager

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
        rocm_aiter_ops.refresh_env_variables()
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        init_workspace_manager(device)
        rows, image = os.environ[LS_CASE].split(",")
        _check_largestep_hook(rank, tp_size, device, int(rows), image == "1")


def _check_largestep_hook(rank: int, tp: int, device, rows: int, image: bool) -> None:
    """One MoE layer with random weights, built the way the model builds it at
    load (the gfx942 copies of the routed experts, `mono942`, then the hook).
    Three implementations of the same layer on the same input:

    - ref: `tests/kernels/models/amd/dsv41_largestep_reference.py`, torch only,
      float64, no activation quantization, the exact weight values;
    - stock: `DeepseekV4MoE.forward`, vLLM's a16w4 MoE (the layer has no hook);
    - block: this PR's `LargeStepHook.forward`.

    Routing: the block runs the layer's router (`select_experts`) and the
    reference routes in float64, so the test checks that both pick the same
    experts. Stock routes inside AITER's fused kernel and does not expose its
    ids; it gets the same logits and bias, and its output error says whether it
    routed alike. Rows whose 6th and 7th biased scores are closer than
    LS_TIE_MARGIN are ties that any implementation may break either way, and are
    left out of the id check.

    With `image`, the layer has the image routing bias (`bias_vl`) and every
    LS_IMAGE_EVERY-th token is an image sentinel id, which routes with it in
    the block (vLLM's router). Stock's AITER routing has no bias_vl and is
    compared with the text-bias routing instead.

    Pass: stock's error against ref is below LS_STOCK_RTOL and the block's
    below LS_BLOCK_RTOL. The block quantizes x and the intermediate to MXFP8 (as the
    mono decode layer does), stock keeps them in bf16, so the block is further
    from the float64 reference than stock by design; both errors are printed."""
    from tests.kernels.models.amd import dsv41_largestep_reference as R
    from vllm.config import set_current_vllm_config
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v41.amd import mono_decode
    from vllm.models.deepseek_v41.amd.largestep.moe import LargeStepHook
    from vllm.models.deepseek_v41.amd.model import DeepseekV4MoE
    from vllm.utils.torch_utils import set_default_torch_dtype

    vc = EngineArgs(
        model=MODEL,
        tensor_parallel_size=tp,
        moe_backend="aiter",
        load_format="dummy",
        max_model_len=65536,
        language_model_only=True,
    ).create_engine_config()
    with set_current_vllm_config(vc), set_default_torch_dtype(torch.bfloat16), device:
        moe = DeepseekV4MoE(vc, prefix="model.layers.21.ffn")
    # The load hook that gives the routed experts their gfx942 copies.
    mono_decode._capture_plain_experts(moe.experts.routed_experts)
    inter = mono_decode._routed_inter_942()
    _random_moe(
        moe,
        torch.Generator(device=device).manual_seed(2001 + rank),
        torch.Generator(device=device).manual_seed(2000),
        inter=inter,
    )
    # The reference's weights, read before vLLM converts them at load.
    e, sh = moe.experts.routed_experts, moe.shared_experts
    assert sh is not None
    u8 = torch.uint8
    w13, w13_s, w2, w2_s = (t.data.view(u8).clone() for t in (
        e.w13_weight, e.w13_weight_scale, e.w2_weight, e.w2_weight_scale))  # fmt: skip
    gate_w = moe.gate.weight.data.double().clone()
    bias = moe.gate.e_score_correction_bias.data.double().clone()
    s_gu = R.dequant_fp8_blocks(
        sh.gate_up_proj.weight.data, sh.gate_up_proj.weight_scale.data.view(u8)
    )
    s_dn = R.dequant_fp8_blocks(
        sh.down_proj.weight.data, sh.down_proj.weight_scale.data.view(u8)
    )
    scale = float(moe.routed_scaling_factor)
    lo = 0
    if image:
        # As the model does when the checkpoint has vision layers.
        from vllm.models.deepseek_v41.common.mm_preprocess import (
            IMAGE_SENTINEL_BASE_ID,
        )

        lo = IMAGE_SENTINEL_BASE_ID
        g_vl = torch.Generator(device=device).manual_seed(2002)
        vl = torch.rand(moe.n_routed_experts, generator=g_vl, device=device)
        moe.gate.bias_vl = torch.nn.Parameter(vl.float(), requires_grad=False)
        moe.image_sentinel_lo = lo
        moe.experts.router.bias_vl = moe.gate.bias_vl
        moe.experts.router.image_sentinel_lo = lo
    process_weights_after_loading(moe, vc.model_config, device)
    # The decoder layer is only read by `takes`, which this test does not call
    # (it calls `forward` directly), so a bare module whose weak reference
    # dies at once is enough.
    hook = LargeStepHook(torch.nn.Module(), moe, tp, device)

    g = torch.Generator(device=device).manual_seed(3000 + rows)
    x = (torch.randn(rows, HIDDEN, generator=g, device=device) * 0.5).to(torch.bfloat16)
    ids = torch.randint(0, 1000, (rows,), generator=g, device=device)
    is_image = torch.zeros(rows, dtype=torch.bool, device=device)
    if image:
        is_image[::LS_IMAGE_EVERY] = True
        ids[is_image] = lo + torch.randint(
            0, 5, (int(is_image.sum()),), generator=g, device=device
        )
    with set_forward_context(None, vc):
        logits, _ = moe.gate(x)
        _, got_ids = moe.experts.router.select_experts(x, logits, input_ids=ids)
        block = hook.forward(moe, x.clone(), ids).double()
        stock = moe(x.clone(), ids).double()

    row_bias = bias.expand(rows, -1).clone()
    if image:
        row_bias[is_image] = moe.gate.bias_vl.data.double()
    ref_ids, ref_w, margin = R.route_fp64(x, gate_w, row_bias, scale)
    order = got_ids.long().argsort(-1)
    sure = margin > LS_TIE_MARGIN
    same = (got_ids.long().gather(1, order) == ref_ids).all(-1)
    assert bool(same[sure].all()), (
        f"router and float64 reference pick different experts in "
        f"{int((~same & sure).sum())} rows that are not ties"
    )
    part = R.routed_fp64(
        x, w13, w13_s, w2, w2_s, ref_ids, ref_w, inter
    ) + R.shared_fp64(x, s_gu, s_dn)
    # The all-reduce runs in float32: summing 4 or 8 parts adds about 1e-7.
    ref = tensor_model_parallel_all_reduce(part.float()).double()
    assert torch.isfinite(block).all() and torch.isfinite(stock).all()
    err_block, err_stock = _rel(block, ref), _rel(stock, ref)
    if image:
        # Stock's monolithic a16w4 MoE routes inside AITER with the text bias
        # only (`aiter_triton_kernel_w4a16_moe_forward` takes no bias_vl), so
        # image rows go to other experts there: measured 0.54 against this
        # reference, 3.9e-3 against the text-bias one. Stock is checked
        # against the text-bias routing, the block against bias_vl's.
        t_ids, t_w, _ = R.route_fp64(x, gate_w, bias.expand(rows, -1), scale)
        part_t = R.routed_fp64(x, w13, w13_s, w2, w2_s, t_ids, t_w, inter)
        part_t = part_t + R.shared_fp64(x, s_gu, s_dn)
        ref_t = tensor_model_parallel_all_reduce(part_t.float()).double()
        err_stock = _rel(stock, ref_t)
    print(
        f"TP{tp} rank {rank}, {rows} rows, image {image}: block {err_block:.3e}, "
        f"stock {err_stock:.3e} (relative L2 against float64), "
        f"ties {int((~sure).sum())}"
    )
    assert err_stock < LS_STOCK_RTOL, f"stock {err_stock:.3e}"
    assert err_block < LS_BLOCK_RTOL, f"block {err_block:.3e}"


@pytest.mark.skipif(not _on_gfx942(), reason="the gfx942 large-step kernels")
@pytest.mark.parametrize(
    "tp", [pytest.param(4, id="TP4-inter576"), pytest.param(8, id="TP8-inter288")]
)
@pytest.mark.parametrize(
    ("rows", "image"),
    [
        pytest.param(48, False, id="M48"),
        pytest.param(144, False, id="M144"),
        pytest.param(256, False, id="M256"),
        pytest.param(96, True, id="M96-image-tokens"),
    ],
)
def test_largestep_hook_matches_moe(
    monkeypatch: pytest.MonkeyPatch, tp: int, rows: int, image: bool
):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    import flydsl  # noqa: F401  # on gfx942 a missing FlyDSL fails, not skips

    monkeypatch.setenv(LS_CASE, f"{rows},{int(image)}")
    multi_process_parallel(monkeypatch, tp, 1, _largestep_hook)


# ------------------------------------ DSpark probabilistic Markov head, sharded

MK_VOCAB, MK_RANK, MK_STEPS, MK_REQS = 129280, 256, 5, 16
# (rows, temperatures cycled over the rows); the row counts change between
# launches of one head, so lanes a launch leaves unwritten are exercised
MK_CASES = [
    (1, (1.0,)),
    (5, (0.0, 0.7, 1.0, 1.3, 0.25)),
    (3, (0.0,)),
    (8, (1.0, 0.0, 0.6, 1.0, 2.0, 0.9, 1.0, 0.0)),
    (2, (0.8, 1.0)),
]
MK_REPEATS = int(os.environ.get("DSV41_MARKOV_REPEATS", "3"))


def _markov_inputs(rows: int, temps, g, device):
    """One draft step's inputs, the same on every rank (one generator)."""
    n = rows * MK_STEPS
    base = (torch.randn(n, MK_VOCAB, generator=g, device=device) * 2).bfloat16()
    req = torch.randperm(MK_REQS, generator=g, device=device)[:rows]
    idx_map = req[:, None].repeat(1, MK_STEPS).contiguous()
    pos = torch.randint(1, 1 << 20, (rows, 1), generator=g, device=device)
    sample_pos = (pos + torch.arange(MK_STEPS, device=device)).contiguous()
    temperature = torch.zeros(MK_REQS, dtype=torch.float32, device=device)
    temperature[req] = torch.tensor(
        [temps[i % len(temps)] for i in range(rows)], device=device
    )
    seeds = torch.randint(-(1 << 62), 1 << 62, (MK_REQS,), generator=g, device=device)
    input_ids = torch.randint(MK_VOCAB, (64,), generator=g, device=device)
    anchor = torch.randperm(64, generator=g, device=device)[:rows].contiguous()
    return base, idx_map, sample_pos, temperature, seeds, input_ids, anchor


def _fused_markov_reference(w1, w2, base, idx_map, sample_pos, temperature,
                            seeds, input_ids, anchor, rows):  # fmt: skip
    """fused_markov's kernels over the full vocabulary: (tokens, cache)."""
    from vllm.models.deepseek_v41.amd.ops import fused_markov as fm
    from vllm.triton_utils import triton

    device = base.device
    tokens = torch.full((MK_REQS, MK_STEPS + 1), -7, dtype=torch.int64, device=device)
    cache = torch.full(
        (MK_REQS, MK_STEPS, MK_VOCAB), -3.0, dtype=torch.bfloat16, device=device
    )
    bufs = fm._scratch(device, MK_VOCAB, False)
    nb = triton.cdiv(MK_VOCAB, fm.BLOCK)
    logits = base.view(rows, MK_STEPS, MK_VOCAB)
    for step in range(MK_STEPS):
        prev_max, prev_arg = bufs[(step + 1) % 2]
        out_max, out_arg = bufs[step % 2]
        fm._markov_step_kernel[(nb,)](
            prev_max, prev_arg, input_ids, anchor, tokens, tokens.stride(0), w1,
            w2, logits[:, step], logits.stride(0), cache, cache.stride(0),
            cache.stride(1), idx_map, idx_map.stride(0), sample_pos,
            sample_pos.stride(0), temperature, seeds, out_max, out_arg,
            MK_VOCAB, nb, STEP=step, ROWS=rows, RANK=MK_RANK, BLOCK=fm.BLOCK,
            K_CHUNK=fm.K_CHUNK, BLOCKS_POW2=triton.next_power_of_2(nb),
            USE_FP64=False, num_warps=fm.NUM_WARPS,
        )  # fmt: skip
    last_max, last_arg = bufs[(MK_STEPS - 1) % 2]
    fm._markov_last_kernel[(rows,)](
        last_max, last_arg, tokens, tokens.stride(0), nb, STEP=MK_STEPS - 1,
        BLOCKS_POW2=triton.next_power_of_2(nb),
    )  # fmt: skip
    return tokens, cache


def _check_sampled_markov(rank: int, tp: int, device) -> None:
    """The sharded probabilistic head against fused_markov on the same inputs:
    the same draft tokens and the same draft logits cache, bit for bit, at
    temperature 0 (greedy rows) and above; in eager launches and in CUDA graph
    replays with skewed ranks; and a rank that never arrives makes the others
    time out into the sticky error word, not hang."""
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.amd.mono import draft_head as greedy
    from vllm.models.deepseek_v41.amd.mono import draft_head_sampled as dhs

    group = get_tp_group().cpu_group
    per = MK_VOCAB // tp
    shards = [(p * per, per) for p in range(tp)]
    vstart, nvalid = shards[rank]
    g = torch.Generator(device=device).manual_seed(1234)
    w1 = (torch.randn(MK_VOCAB, MK_RANK, generator=g, device=device) * 0.1).bfloat16()
    w2 = (torch.randn(MK_VOCAB, MK_RANK, generator=g, device=device) * 0.1).bfloat16()
    head = dhs.ShardedSampledMarkovHead(
        group, rank, tp, device, shards, MK_VOCAB, MK_STEPS
    )
    ghead = greedy.ShardedMarkovHead(group, rank, tp, device, vstart, nvalid, MK_STEPS)
    greedy_rows = greedy_same = 0
    for rep in range(MK_REPEATS):
        for rows, temps in MK_CASES:
            ins = _markov_inputs(rows, temps, g, device)
            base, idx_map, sample_pos, temperature, seeds, input_ids, anchor = ins
            ref_tokens, ref_cache = _fused_markov_reference(w1, w2, *ins, rows)
            tokens = torch.full_like(ref_tokens, -7)
            cache = torch.full_like(ref_cache, -3.0)
            # the shard as a view of the full rows (stride = vocabulary)
            local = base[:, vstart : vstart + nvalid]
            # ranks out of step, a different one late each launch
            torch.cuda._sleep((rank + rows + rep) % tp * MAX_SKEW_CYCLES // tp)
            head.launch(
                local, w1, w2, input_ids, anchor, tokens, cache, idx_map,
                sample_pos, temperature, seeds, rows,
            )  # fmt: skip
            torch.accelerator.synchronize()
            case = f"TP{tp} rank {rank} rep {rep} rows {rows}"
            assert int(head.state[dhs.ERR]) == 0, case
            assert torch.equal(
                tokens[:rows, :MK_STEPS], ref_tokens[:rows, :MK_STEPS]
            ), (
                f"{case}: tokens {tokens[:rows, :MK_STEPS].tolist()} != "
                f"{ref_tokens[:rows, :MK_STEPS].tolist()}"
            )
            req = idx_map[:, 0]
            got, want = cache[req], ref_cache[req]
            bad = (got.view(torch.int16) != want.view(torch.int16)).sum().item()
            assert bad == 0, f"{case}: {bad} draft logits differ"
            # untouched requests keep their fill
            others = torch.ones(MK_REQS, dtype=torch.bool, device=device)
            others[req] = False
            assert bool((cache[others] == -3.0).all()), case
            # temperature-0 rows: #72023's greedy sharded head on the same rows
            cold = (temperature[req] == 0).nonzero().flatten()
            if len(cold):
                gtok = torch.full_like(ref_tokens, -7)
                ghead.launch(
                    base.view(rows * MK_STEPS, MK_VOCAB)[:, vstart : vstart + nvalid]
                    .contiguous(), w1, w2, input_ids, anchor, gtok, rows,
                )  # fmt: skip
                torch.accelerator.synchronize()
                # a greedy row follows its own tokens only while they agree
                for r in cold.tolist():
                    greedy_rows += 1
                    greedy_same += int(
                        torch.equal(gtok[r, :MK_STEPS], tokens[r, :MK_STEPS])
                    )
    print(
        f"TP{tp} rank {rank}: temperature-0 rows equal to the greedy sharded "
        f"head: {greedy_same} of {greedy_rows}"
    )

    # CUDA graph replays, ranks skewed: every replay equals fused_markov
    rows, temps = MK_CASES[3]
    ins = _markov_inputs(rows, temps, g, device)
    base, idx_map, sample_pos, temperature, seeds, input_ids, anchor = ins
    ref_tokens, ref_cache = _fused_markov_reference(w1, w2, *ins, rows)
    tokens = torch.full_like(ref_tokens, -7)
    cache = torch.full_like(ref_cache, -3.0)
    local = base[:, vstart : vstart + nvalid]

    def step():
        head.launch(
            local, w1, w2, input_ids, anchor, tokens, cache, idx_map,
            sample_pos, temperature, seeds, rows,
        )  # fmt: skip
        return [tokens, cache]

    _replay_skewed([step], rank, tp)
    assert torch.equal(tokens[:rows, :MK_STEPS], ref_tokens[:rows, :MK_STEPS])
    req = idx_map[:, 0]
    assert torch.equal(cache[req].view(torch.int16), ref_cache[req].view(torch.int16))
    assert int(head.state[dhs.ERR]) == 0

    # rank 0 never launches: the others' waits run out into the error word
    quick = dhs.ShardedSampledMarkovHead(
        group, rank, tp, device, shards, MK_VOCAB, MK_STEPS, max_polls=2000
    )
    if rank != 0:
        for _ in range(2):  # the second launch does not wait at all
            quick.launch(
                local, w1, w2, input_ids, anchor, tokens, cache, idx_map,
                sample_pos, temperature, seeds, rows, check=False,
            )  # fmt: skip
        torch.accelerator.synchronize()
        err = int(quick.state[dhs.ERR])
        assert err & dhs.ERR_MAILBOX, f"rank {rank}: error word {err}"
        assert bool((tokens[:rows, :MK_STEPS] < MK_VOCAB).all())
    from vllm.models.deepseek_v41.amd.mono.common.peer_memory import tp_agree

    tp_agree(True, group)


@ray.remote(num_gpus=1, max_calls=1)
def _sampled_markov(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        _check_sampled_markov(rank, tp_size, device)


@pytest.mark.skipif(not _on_cdna4(), reason="the sharded Markov head targets CDNA4")
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.timeout(900, method="thread")
def test_sampled_markov_head_matches_fused_markov(
    monkeypatch: pytest.MonkeyPatch, tp: int
):
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    multi_process_parallel(monkeypatch, tp, 1, _sampled_markov)
