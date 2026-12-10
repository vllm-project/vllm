# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rubin MegaMoE EP32 decode main bucket of 129-256 tokens per rank with the fused
MXFP8 shared expert, one VR200, EP32 local expert count (28).

The served buckets come from the code under test: select_rubin_buckets(EP32, cap)
gives [128, cap inference record] (what ran before: the cap bucket on the inference
kernel with the side-stream shared expert); enable_fused_shared turns them into [128
fused, cap fused 2BLK GenPhase]. Per live row count n (129..cap):
- routed output finite, repeat launches bitwise equal (routed and shared);
- routed output vs the inference bucket: asserted rel-L2 < 5e-3 (same-dtype reorder);
- routed output vs an unfused GenPhase bucket of the same capacity: asserted bitwise
  (the fused shared expert only adds tiles);
- shared output finite, close to the stock MXFP8 chain (bound as the 2BLK test) and
  no farther from the exact-act result than the stock chain itself.
The kernel admission (RubinMoeConfig.make at world 32) of every served bucket runs in
enable_fused_shared."""

import dataclasses
import types

import pytest
import torch

from tests.kernels.moe.sm107_megamoe import (
    test_sm107_megamoe_fused_shared_2blk_gpu as F,
)
from tests.kernels.moe.sm107_megamoe import (
    test_sm107_megamoe_nvfp4_native_gpu as N,
)

pytestmark = N.pytestmark

HIDDEN, INTER = F.HIDDEN, F.INTER
EXPERTS = 28  # EP32 local experts


def _served(X, C, cap):
    """(fused buckets, buckets before enable_fused_shared) of an EP32 decode server."""
    X.select_rubin_bucket.cache_clear()
    sprob = C.RubinMoeProblem(quant_kind="nvfp4")
    b, notes = X.select_rubin_buckets(sprob, 32, cap, prefill_worker=False)
    assert X.RUBIN_EP32_WIDE_MAIN_NOTE in notes
    st = types.SimpleNamespace(
        prefill_worker=False,
        buckets=b,
        bucket=b[-1],
        problem=sprob,
        ep_size=32,
        fused_decode_eligible=X.RUBIN_FUSED_DECODE_NOTE in notes,
        ep32_wide_main=True,
    )
    assert X.Sm107MegaMoEExperts.enable_fused_shared(st, HIDDEN, INTER)

    # 1 GPU: no die mask / SM cap (as the 2BLK test)
    def local(bs):
        return [
            dataclasses.replace(x, die_sm_mask32=None, max_sm_count=None) for x in bs
        ]

    return local(st.buckets), local(b)


@pytest.fixture(scope="module")
def state():
    C, R, W, RubinMegaMoE = N._mods()
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import (
        experts as X,
    )

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    torch.zeros(1, device=device)
    problem = C.RubinMoeProblem(num_experts=EXPERTS, quant_kind="nvfp4")
    layer = N._checkpoint_layer(problem, W, device, seed=11)
    args, ref = F._make_shared(W, R, 256, 5, device)
    cache = {}

    def get(cap):
        if cap in cache:
            return cache[cap]
        fb, db = _served(X, C, cap)
        assert [x.max_tokens for x in fb] == [128, cap] == [x.max_tokens for x in db]
        f128, fcap = fb
        assert fcap.variant == "genphase" and fcap.shared == (HIDDEN, INTER), fcap
        assert fcap.knobs == X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK
        dcap = db[1]
        assert dcap.variant == "inference" and dcap.shared is None, dcap
        gcap = C.RubinBucket("genphase", cap, X.RUBIN_GENPHASE_DECODE_KNOBS)
        print(
            f"EP32FW FIRES cap={cap} "
            f"fused={[(x.variant, x.max_tokens, x.shared is not None) for x in fb]} "
            f"before={[(x.variant, x.max_tokens, x.shared is not None) for x in db]}",
            flush=True,
        )
        fused = RubinMegaMoE(problem, None, [f128, fcap])
        dev = RubinMegaMoE(problem, None, [dcap])
        gp = RubinMegaMoE(problem, None, [gcap])
        wf = fused.prepare_nvfp4_checkpoint_weights(*layer)
        wd = dev.prepare_nvfp4_checkpoint_weights(*layer)
        wg = gp.prepare_nvfp4_checkpoint_weights(*layer)
        fused.warmup(wf, ids_dtypes=(torch.int32,), shared=args)
        dev.warmup(wd, ids_dtypes=(torch.int32,))
        gp.warmup(wg, ids_dtypes=(torch.int32,))
        cache[cap] = dict(problem=problem, fused=fused, dev=dev, gp=gp, wf=wf, wd=wd,
                          wg=wg, f128=f128, fcap=fcap, dcap=dcap, gcap=gcap,
                          args=args, ref=ref)
        return cache[cap]

    return get


CASES = (
    [(200, n) for n in (129, 144, 160, 176, 192, 193, 199, 200)]
    + [(240, n) for n in (129, 192, 193, 224, 239, 240)]
    + [(256, n) for n in (241, 255, 256)]
)


@pytest.mark.parametrize("cap,n", CASES)
def test_ep32_fused_main_bucket(state, cap, n):
    s = state(cap)
    hidden, ids, wts = F._inputs(s["problem"], n, n)
    out, sh = F._run(s["fused"], s["wf"], s["fcap"], hidden, ids, wts, shared=s["args"])
    out2, sh2 = F._run(s["fused"], s["wf"], s["fcap"], hidden, ids, wts,
                       shared=s["args"])
    ref_d, _ = F._run(s["dev"], s["wd"], s["dcap"], hidden, ids, wts)
    ref_g, _ = F._run(s["gp"], s["wg"], s["gcap"], hidden, ids, wts)
    want, exact = s["ref"](n), s["ref"](n, exact_act=True)
    errs = {
        "routed_finite": bool(torch.isfinite(out).all()),
        "shared_finite": bool(torch.isfinite(sh).all()),
        "inference_finite": bool(torch.isfinite(ref_d).all()),
        "routed_vs_inference_bitwise": bool(torch.equal(out, ref_d)),
        "routed_vs_inference_rel": F._rel(out.float(), ref_d.float()),
        "routed_vs_genphase_unfused_bitwise": bool(torch.equal(out, ref_g)),
        "repeat_bitwise": bool(torch.equal(out, out2) and torch.equal(sh, sh2)),
        "shared_vs_stock": F._rel(sh, want),
        "kernel_vs_exact_act": F._rel(sh, exact),
        "stock_vs_exact_act": F._rel(want, exact),
    }
    print(f"EP32FW cap={cap} n={n} {errs}", flush=True)
    assert errs["routed_finite"] and errs["shared_finite"] and errs["inference_finite"]
    assert errs["repeat_bitwise"]
    assert errs["routed_vs_genphase_unfused_bitwise"]
    assert errs["routed_vs_inference_rel"] < 5e-3
    assert errs["shared_vs_stock"] < F.SHARED_BOUND
    assert errs["kernel_vs_exact_act"] <= 1.05 * errs["stock_vs_exact_act"] + 1e-3
