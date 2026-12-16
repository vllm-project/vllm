# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Gluon attention prologue of the ROCm Inkling 2 attention
(`amd/ops/prologue_gluon.py`, gfx942) against the
Triton one (`sconv.attention_prologue`), bit for bit: clipped q, the sheared
relative-logit table, the FP8 K/V insert and the conv-cache write. Full
layers (dynamic conv, tau) and window layers (static conv); decode rows,
chunks at the start of a request (taps before position 0) and right after a
cached prefix (taps from the paged conv cache), token counts on both sides
of the kernel's chunk-count thresholds, and inputs large enough that the q
and r clips bind; an FP8 and a bf16 KV cache; padded CUDA-graph rows (slot
-1, position 0, owned by the first or the last request) at the capture sizes
around `MIN_TOKENS`."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="the ROCm Inkling 2 prologue"
)

HQ, HKV, D, D_REL, PAGE, W = 24, 8, 128, 16, 64, 4
EXT = 1024
CONV_N = 64
NB = 512


def _gluon():
    from vllm.models.inkling2.amd.ops import prologue_gluon

    if not prologue_gluon.supported():
        pytest.skip("the Gluon prologue needs gfx942")
    return prologue_gluon


def _case(qlens, lens, local, scale, seed=0, kv_dtype=None):
    from vllm.models.inkling2.amd.ops.sconv import shift_rel_proj

    torch.manual_seed(seed)
    dev, bf = "cuda", torch.bfloat16
    T = sum(qlens)
    q_side = 2 * HQ * D + HQ * D_REL + HQ
    rows = torch.randn(T, q_side + (-q_side % 8), dtype=bf, device=dev) * scale
    case = dict(
        T=T,
        q=rows[:, : HQ * D].view(T, HQ, D),
        r=rows[:, HQ * D : HQ * D + HQ * D_REL].view(T, HQ, D_REL),
        k=torch.randn(T, HKV * D, dtype=bf, device=dev),
        v=torch.randn(T, HKV * D, dtype=bf, device=dev),
        q_scale=1 + 0.1 * torch.randn(HQ, D, dtype=bf, device=dev),
        r_scale=1 + 0.1 * torch.randn(HQ, D_REL, dtype=bf, device=dev),
        local=local,
    )
    case["shifted"] = shift_rel_proj(
        torch.randn(D_REL, EXT, dtype=bf, device=dev) * 0.5, local
    )
    if local:
        case["k_w"] = torch.randn(HKV * D, W, dtype=bf, device=dev) * 0.3
        case["v_w"] = torch.randn(HKV * D, W, dtype=bf, device=dev) * 0.3
        case["k_dyn"] = case["v_dyn"] = None
    else:
        case["k_w"] = torch.randn(W, HKV * D, dtype=bf, device=dev) * 0.3
        case["v_w"] = torch.randn(W, HKV * D, dtype=bf, device=dev) * 0.3
        case["k_dyn"] = torch.randn(T, HKV * W, dtype=bf, device=dev) * 0.1
        case["v_dyn"] = torch.randn(T, HKV * W, dtype=bf, device=dev) * 0.1
    nreq = len(qlens)
    cblocks = sum(-(-L // CONV_N) for L in lens) + 4
    case["cache"] = torch.randn(cblocks, HKV, CONV_N, 2 * D, dtype=bf, device=dev)
    cbt = torch.zeros(
        nreq, max(-(-L // CONV_N) for L in lens), dtype=torch.int32, device=dev
    )
    cperm = torch.randperm(cblocks, device=dev).to(torch.int32)
    pos, seq_idx, cslot, qstart = [], [], [], []
    co = t0 = 0
    for i, (ql, L) in enumerate(zip(qlens, lens)):
        n = -(-L // CONV_N)
        cbt[i, :n] = cperm[co : co + n]
        co += n
        p = torch.arange(L - ql, L, device=dev)
        pos.append(p)
        seq_idx.append(torch.full((ql,), i, dtype=torch.int32, device=dev))
        cslot.append(cbt[i, p // CONV_N].long() * CONV_N + p % CONV_N)
        qstart.append(torch.full((ql,), t0, dtype=torch.int32, device=dev))
        t0 += ql
    case["positions"] = torch.cat(pos)
    case["tau"] = (
        None
        if local
        else 1
        + 0.1 * torch.log(torch.clamp((case["positions"] + 1).float() / 8192, min=1.0))
    )
    case.update(
        cbt=cbt,
        seq_idx=torch.cat(seq_idx),
        cslot=torch.cat(cslot),
        qstart=torch.cat(qstart),
        kvslot=torch.randperm(NB * PAGE, device=dev)[:T],
        cu=torch.tensor(
            [0, *torch.tensor(qlens).cumsum(0).tolist()], dtype=torch.int32, device=dev
        ),
        sl=torch.tensor(lens, dtype=torch.int32, device=dev),
        kv_dtype=kv_dtype or current_platform.fp8_dtype(),
    )
    return case


def _run(case, gluon_mod=None):
    T = case["T"]
    kv = torch.zeros(NB, PAGE, HKV, 2, D, dtype=case["kv_dtype"], device="cuda")
    cache = case["cache"].clone()
    q_out = torch.empty(T, HQ, D, dtype=torch.bfloat16, device="cuda")
    rel_out = torch.full(
        (T + 128, HQ, EXT + 256), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    common = (
        case["k_w"],
        case["v_w"],
        case["k_dyn"],
        case["v_dyn"],
        cache,
        case["positions"],
        case["cbt"],
        case["seq_idx"],
        case["cslot"],
        case["qstart"],
        kv[:, :, :, 0],
        kv[:, :, :, 1],
        case["kvslot"],
        q_out,
        rel_out,
        case["cu"],
        case["sl"],
    )
    kw = dict(clip_threshold=22.627416997969522, rel_threshold=8.0, norm_eps=1e-6)
    head = (
        case["q"],
        case["r"],
        case["k"],
        case["v"],
        case["q_scale"],
        case["r_scale"],
        case["tau"],
    )
    if gluon_mod is None:
        from vllm.models.inkling2.amd.ops.sconv import attention_prologue

        attention_prologue(*head, case["shifted"], *common, **kw)
    else:
        tables = gluon_mod.prologue_tables(
            case["shifted"], case["k_w"], case["v_w"], case["k_dyn"] is not None
        )
        gluon_mod.attention_prologue(*head, tables, case["local"], *common, **kw)
    torch.accelerator.synchronize()
    return q_out, rel_out[:T], kv, cache


@pytest.mark.parametrize("local", [False, True], ids=["full", "window"])
@pytest.mark.parametrize(
    "qlens,lens",
    [
        ([5] * 63, [60000] * 63),  # decode, 315 tokens: 10 chunks
        ([5] * 64, [3000 + 7 * i for i in range(64)]),  # 320 tokens: 5 chunks
        ([5] * 40 + [700], [60000] * 40 + [5000]),  # mixed
        ([3, 1, 300], [3, 1, 300]),  # first chunks: taps before position 0
        ([2, 129, 5], [3, 1100, 2000]),  # one token cached: taps from the conv cache
        ([2047], [2047]),  # 5 chunks
        ([5] * 4 + [2028], [9000] * 4 + [30000]),  # 2048 tokens: 2 chunks
    ],
    ids=["decode315", "decode320", "mixed", "first", "cached", "t2047", "t2048"],
)
@pytest.mark.parametrize("scale", [1.0, 3.0], ids=["free", "clipped"])
@pytest.mark.parametrize("kv_dtype", [None, torch.bfloat16], ids=["fp8", "bf16"])
def test_prologue_gluon_matches_triton(qlens, lens, local, scale, kv_dtype):
    gluon_mod = _gluon()
    case = _case(qlens, lens, local, scale, kv_dtype=kv_dtype)
    ref = _run(case)
    out = _run(case, gluon_mod)
    for name, a, b in zip(("q", "table", "kv", "conv cache"), out, ref):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name


def _pad(case, npad, owner):
    """Append `npad` padded CUDA-graph rows: random inputs, no conv or KV
    slot (-1), position 0, `seq_idx` the request `owner`."""
    dev = "cuda"

    def fill(name, val):
        x = case[name]
        case[name] = torch.cat(
            [x, torch.full((npad, *x.shape[1:]), val, dtype=x.dtype, device=dev)]
        )

    names = ["q", "r", "k", "v"] + (
        ["k_dyn", "v_dyn"] if case["k_dyn"] is not None else []
    )
    for name in names:
        x = case[name]
        case[name] = torch.cat(
            [x, torch.randn((npad, *x.shape[1:]), dtype=x.dtype, device=dev)]
        )
    if case["tau"] is not None:
        fill("tau", 1.0)
    fill("positions", 0)
    fill("seq_idx", owner)
    fill("cslot", -1)
    fill("qstart", 0)
    fill("kvslot", -1)
    case["T"] += npad


@pytest.mark.parametrize("local", [False, True], ids=["full", "window"])
@pytest.mark.parametrize(
    "qlens,lens,size",
    [
        ([5] * 44, [9000] * 44, 224),  # 220 real rows: Gluon at the padded size
        ([5] * 45, [60000] * 45, 256),
        ([5] * 48, [3000 + 7 * i for i in range(48)], 320),
        ([5] * 40 + [100], [60000] * 40 + [5000], 512),  # mixed
    ],
    ids=["220to224", "225to256", "240to320", "mixed300to512"],
)
@pytest.mark.parametrize("owner", ["first", "last"])
def test_prologue_gluon_padded_rows(qlens, lens, size, local, owner):
    gluon_mod = _gluon()
    case = _case(qlens, lens, local, 3.0, seed=1)
    real = case["T"]
    _pad(case, size - real, 0 if owner == "first" else len(qlens) - 1)
    ref = _run(case)
    out = _run(case, gluon_mod)
    for name, a, b in zip(("q", "table", "kv", "conv cache"), out, ref):
        if name in ("q", "table"):
            a, b = a[:real], b[:real]
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name
