# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rubin MegaMoE fused MXFP8 shared expert on the two-token-block decode bucket
(129-256 tokens per rank; GenPhase cap 256), one VR200, EP16 local expert count.

The 192 bucket used to run unfused (the shared expert on the side stream). With
RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS = 256 (GenPhase decode buckets) it runs the
fused shared expert on RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK (no shared_fc2_no_park).
Checks at 129-cap live tokens (and at <= 128 on the 128 fused bucket of the same runtime):
- routed output bitwise equal to the unfused 192 bucket (the fused shared expert
  only adds tiles; routed tiles, order and math are unchanged);
- shared output finite, close to the stock MXFP8 chain (BF16 SiTU re-quantized to
  MXFP8) at the same bound as the 128 bucket, and no farther from the unquantized-
  activation result than the stock chain itself;
- repeat launches bitwise equal (routed and shared)."""

import pytest
import torch

from tests.kernels.moe.sm107_megamoe import (
    test_sm107_megamoe_nvfp4_native_gpu as N,
)

pytestmark = N.pytestmark

HIDDEN, INTER = 7168, 6144  # shared expert (hidden, intermediate)
EXPERTS = 56  # EP16 local experts


def _make_shared(W, R, rows, seed, device):
    """A random MXFP8 shared expert in the stock
    linears' storage + a capacity MXFP8 input; returns (FusedSharedArgs, ref)."""
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.session import (
        FusedSharedArgs,
    )

    gen = torch.Generator(device=device).manual_seed(seed)

    def q(t):
        return W.quantize_mxfp8_block32(t)

    def dq(data, sf):
        f = data.float().reshape(*data.shape[:-1], -1, 32)
        return (f * W.e8m0_to_f32(sf).unsqueeze(-1)).reshape(data.shape)

    w13 = torch.randn((2 * INTER, HIDDEN), generator=gen, device=device) * HIDDEN**-0.5
    w2 = torch.randn((HIDDEN, INTER), generator=gen, device=device) * INTER**-0.5
    x = torch.randn((rows, HIDDEN), generator=gen, device=device)
    (d13, s13), (d2, s2), (dx, sx) = q(w13), q(w2), q(x)
    fc1, fc2 = W.prepare_mxfp8_shared_weights(
        d13, W.to_blocked(s13), d2, W.to_blocked(s2), hidden=HIDDEN, intermediate=INTER
    )
    args = FusedSharedArgs(dx, W.to_blocked(sx), fc1, fc2)
    w13f, w2f, xf = dq(d13, s13), dq(d2, s2), dq(dx, sx)

    def ref(n, exact_act=False):
        gu = xf[:n] @ w13f.t()
        act = R._situ(gu[:, :INTER], gu[:, INTER:], 4.0, 25.0).float()
        if not exact_act:  # stock: BF16 SiTU output requantized to MXFP8
            act = dq(*q(act.to(torch.bfloat16)))
        return (act @ w2f.t()).to(torch.bfloat16).float()

    return args, ref


@pytest.fixture(scope="module")
def state():
    """Per capacity (256 = RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS; 240 = the mns 120 /
    MNBT 960 EP16 decode bucket; 192 = RUBIN_FUSED_SHARED_MAX_TOKENS; 180 = the
    served config-B EP16 decode bucket, max-num-batched-tokens 720 / TP4): a fused runtime
    [128 fused, cap fused 2-block] and an unfused one [cap] (what served ran)."""
    C, R, W, RubinMegaMoE = N._mods()
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import (
        experts as X,
    )

    assert X.RUBIN_FUSED_SHARED_MAX_TOKENS == 192
    assert X.RUBIN_FUSED_SHARED_GENPHASE_MAX_TOKENS == 256
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    torch.zeros(1, device=device)
    problem = C.RubinMoeProblem(num_experts=EXPERTS, quant_kind="nvfp4")
    shared = (HIDDEN, INTER)
    layer = N._checkpoint_layer(problem, W, device, seed=11)
    args, ref = _make_shared(W, R, 256, 5, device)
    f128 = C.RubinBucket(
        "genphase", 128, X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS, shared=shared
    )
    cache = {}

    def get(cap):
        if cap in cache:
            return cache[cap]
        fcap = C.RubinBucket(
            "genphase", cap, X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK, shared=shared
        )
        ucap = C.RubinBucket("genphase", cap, X.RUBIN_GENPHASE_DECODE_KNOBS)
        fused = RubinMegaMoE(problem, None, [f128, fcap])
        unfused = RubinMegaMoE(problem, None, [ucap])
        wf = fused.prepare_nvfp4_checkpoint_weights(*layer)
        wu = unfused.prepare_nvfp4_checkpoint_weights(*layer)
        fused.warmup(wf, ids_dtypes=(torch.int32,), shared=args)
        unfused.warmup(wu, ids_dtypes=(torch.int32,))
        cache[cap] = dict(problem=problem, fused=fused, unfused=unfused, wf=wf, wu=wu,
                          f128=f128, fcap=fcap, ucap=ucap, args=args, ref=ref)
        return cache[cap]

    return get


def _inputs(problem, n, seed):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(100 + seed)
    hidden = torch.randn(n, problem.hidden, generator=gen, device=device)
    hidden = hidden.to(torch.bfloat16)
    ids, wts = N._routes(n, problem.num_experts, device, seed=200 + seed)
    return hidden, ids, wts


def _run(moe, weights, bucket, hidden, ids, wts, shared=None):
    n = hidden.shape[0]
    out = torch.full(
        (n, hidden.shape[1]),
        float("nan"),
        dtype=torch.bfloat16,
        device=hidden.device,
    )
    res = moe.forward(hidden, ids, wts, weights, bucket=bucket, out=out, shared=shared)
    torch.cuda.synchronize()
    moe.check_route_errors()
    if shared is None:
        return out.clone(), None
    return out.clone(), res[1][:n].float().clone()


def _rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


# The 128 bucket measures ~0.0167 vs the stock chain (shared rel-L2).
SHARED_BOUND = 0.03


CASES = [(192, n) for n in (1, 64, 96, 128, 129, 144, 160, 176, 191, 192)] + [
    (180, n) for n in (1, 128, 129, 144, 160, 176, 180)] + [
    (240, n) for n in (1, 128, 129, 136, 144, 176, 192, 193, 208, 224, 239, 240)] + [
    (256, n) for n in (129, 200, 255, 256)]


@pytest.mark.parametrize("cap,n", CASES)
def test_fused_shared_two_block_bucket(state, cap, n):
    s = state(cap)
    bucket = s["f128"] if n <= 128 else s["fcap"]
    hidden, ids, wts = _inputs(s["problem"], n, n)
    out, sh = _run(s["fused"], s["wf"], bucket, hidden, ids, wts, shared=s["args"])
    out2, sh2 = _run(s["fused"], s["wf"], bucket, hidden, ids, wts, shared=s["args"])
    ref_u, _ = _run(s["unfused"], s["wu"], s["ucap"], hidden, ids, wts)
    want, exact = s["ref"](n), s["ref"](n, exact_act=True)
    errs = {
        "bucket": bucket.max_tokens,
        "routed_finite": bool(torch.isfinite(out).all()),
        "shared_finite": bool(torch.isfinite(sh).all()),
        "routed_vs_unfused_bitwise": bool(torch.equal(out, ref_u)),
        "routed_vs_unfused_rel": _rel(out.float(), ref_u.float()),
        "repeat_bitwise": bool(torch.equal(out, out2) and torch.equal(sh, sh2)),
        "shared_vs_stock": _rel(sh, want),
        "kernel_vs_exact_act": _rel(sh, exact),
        "stock_vs_exact_act": _rel(want, exact),
    }
    print(f"FS2BLK cap={cap} n={n} {errs}", flush=True)
    assert errs["routed_finite"] and errs["shared_finite"]
    assert errs["repeat_bitwise"]
    # bitwise against the unfused bucket of the same capacity: what the served path
    # ran above 128 rows
    if n > 128:
        assert errs["routed_vs_unfused_bitwise"]
    else:
        assert errs["routed_vs_unfused_rel"] < 5e-3
    assert errs["shared_vs_stock"] < SHARED_BOUND
    assert errs["kernel_vs_exact_act"] <= 1.05 * errs["stock_vs_exact_act"] + 1e-3
