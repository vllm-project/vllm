# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rubin MegaMoE EP32 decode main bucket of 129-256 tokens per rank with the fused MXFP8 shared expert,
one VR200, EP32 local expert count (28).

The served buckets come from the code under test: select_rubin_buckets(EP32, cap) + enable_fused_shared, once with
VLLM_K31_EP32_FUSED_WIDE on (the fix: [128 fused, cap fused 2BLK GenPhase]) and once off (previous: [128 fused, cap
inference record, side-stream shared]). Per live row count n (129..cap):
- routed output finite, repeat launches bitwise equal (routed and shared);
- routed output vs the previous inference bucket: recorded (bitwise flag + rel-L2), asserted rel-L2 < 5e-3;
- routed output vs an unfused GenPhase bucket of the same capacity: asserted bitwise (the fused shared expert only
  adds tiles);
- shared output finite, close to the stock MXFP8 chain (bound as the 2BLK test) and no farther from the exact-act
  result than the stock chain itself.
K31_EP32FW_ALL_R=1: every n of caps 200 (129-200), 240 (129-240), 256 (241-256); per-row hashes to
K31_EP32FW_HASH_DIR/ep32fw_rows.jsonl."""

import dataclasses
import hashlib
import json
import os
import types

import pytest
import torch

from tests.models.kimi_k3 import test_megamoe_rubin_fused_shared_2blk_gpu as F
from tests.models.kimi_k3 import test_megamoe_rubin_nvfp4_native_gpu as N

pytestmark = N.pytestmark

HIDDEN, INTER = F.HIDDEN, F.INTER
EXPERTS = 28  # EP32 local experts


def _served(X, C, cap, on):
    os.environ["VLLM_K31_EP32_FUSED_WIDE"] = "1" if on else "0"
    X.select_rubin_bucket.cache_clear()
    sprob = C.RubinMoeProblem(quant_kind="nvfp4")
    b, notes = X.select_rubin_buckets(sprob, 32, cap, prefill_worker=False)
    st = types.SimpleNamespace(kernel_weights=None, prefix="ep32", prefill_worker=False, buckets=b, bucket=b[-1],
                               problem=sprob, ep_size=32, fused_decode_eligible=X.RUBIN_FUSED_DECODE_NOTE in notes)
    X.KimiK3MegaMoEExperts.enable_fused_shared(st, HIDDEN, INTER)
    os.environ.pop("VLLM_K31_EP32_FUSED_WIDE", None)
    # 1 GPU: no die mask / SM cap (as the 2BLK test)
    return [dataclasses.replace(x, die_sm_mask32=None, max_sm_count=None) for x in st.buckets]


@pytest.fixture(scope="module")
def state():
    C, R, W, RubinMegaMoE = N._mods()
    from vllm.models.kimi_k3.nvidia.megamoe_rubin import experts as X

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
        fb = _served(X, C, cap, True)
        db = _served(X, C, cap, False)
        assert [x.max_tokens for x in fb] == [128, cap] == [x.max_tokens for x in db], (fb, db)
        f128, fcap = fb
        assert fcap.variant == "genphase" and fcap.shared == (HIDDEN, INTER), fcap
        assert fcap.knobs == X.RUBIN_GENPHASE_FUSED_SHARED_KNOBS_2BLK
        dcap = db[1]
        assert dcap.variant == "inference" and dcap.shared is None, dcap
        gcap = C.RubinBucket("genphase", cap, X.RUBIN_GENPHASE_DECODE_KNOBS)
        print(f"EP32FW FIRES cap={cap} fix={[(x.variant, x.max_tokens, x.shared is not None) for x in fb]} "
              f"dev={[(x.variant, x.max_tokens, x.shared is not None) for x in db]}", flush=True)
        fused = RubinMegaMoE(problem, None, [f128, fcap])
        dev = RubinMegaMoE(problem, None, [dcap])
        gp = RubinMegaMoE(problem, None, [gcap])
        wf = fused.prepare_nvfp4_checkpoint_weights(*layer)
        wd = dev.prepare_nvfp4_checkpoint_weights(*layer)
        wg = gp.prepare_nvfp4_checkpoint_weights(*layer)
        fused.warmup(wf, ids_dtypes=(torch.int32,), shared=args)
        dev.warmup(wd, ids_dtypes=(torch.int32,))
        gp.warmup(wg, ids_dtypes=(torch.int32,))
        cache[cap] = dict(problem=problem, fused=fused, dev=dev, gp=gp, wf=wf, wd=wd, wg=wg, f128=f128,
                          fcap=fcap, dcap=dcap, gcap=gcap, args=args, ref=ref)
        return cache[cap]

    return get


CASES = [(200, n) for n in (129, 160, 199, 200)] + [(240, n) for n in (129, 192, 193, 239, 240)] + [
    (256, n) for n in (241, 255, 256)]
if os.environ.get("K31_EP32FW_ALL_R") == "1":
    CASES = [(200, n) for n in range(129, 201)] + [(240, n) for n in range(129, 241)] + [
        (256, n) for n in range(241, 257)]


def _rows(t):
    b = t.contiguous().view(torch.uint8).reshape(t.shape[0], -1).cpu().numpy()
    return [hashlib.sha256(r.tobytes()).hexdigest()[:16] for r in b]


@pytest.mark.parametrize("cap,n", CASES)
def test_ep32_fused_main_bucket(state, cap, n):
    s = state(cap)
    hidden, ids, wts = F._inputs(s["problem"], n, n)
    out, sh = F._run(s["fused"], s["wf"], s["fcap"], hidden, ids, wts, shared=s["args"])
    out2, sh2 = F._run(s["fused"], s["wf"], s["fcap"], hidden, ids, wts, shared=s["args"])
    ref_d, _ = F._run(s["dev"], s["wd"], s["dcap"], hidden, ids, wts)
    ref_g, _ = F._run(s["gp"], s["wg"], s["gcap"], hidden, ids, wts)
    want, exact = s["ref"](n), s["ref"](n, exact_act=True)
    errs = {
        "routed_finite": bool(torch.isfinite(out).all()),
        "shared_finite": bool(torch.isfinite(sh).all()),
        "dev_finite": bool(torch.isfinite(ref_d).all()),
        "routed_vs_dev_inference_bitwise": bool(torch.equal(out, ref_d)),
        "routed_vs_dev_inference_rel": F._rel(out.float(), ref_d.float()),
        "routed_vs_genphase_unfused_bitwise": bool(torch.equal(out, ref_g)),
        "repeat_bitwise": bool(torch.equal(out, out2) and torch.equal(sh, sh2)),
        "shared_vs_stock": F._rel(sh, want),
        "kernel_vs_exact_act": F._rel(sh, exact),
        "stock_vs_exact_act": F._rel(want, exact),
    }
    rh, shr, dr = _rows(out), _rows(sh), _rows(ref_d)
    errs["routed_rows_equal_dev"] = sum(a == b for a, b in zip(rh, dr))
    hdir = os.environ.get("K31_EP32FW_HASH_DIR")
    if hdir:
        with open(os.path.join(hdir, "ep32fw_rows.jsonl"), "a") as f:
            f.write(json.dumps(dict(cap=cap, n=n, routed=rh, shared=shr, dev_routed=dr, errs=errs)) + "\n")
    print(f"EP32FW cap={cap} n={n} {errs}", flush=True)
    assert errs["routed_finite"] and errs["shared_finite"] and errs["dev_finite"]
    assert errs["repeat_bitwise"]
    assert errs["routed_vs_genphase_unfused_bitwise"]
    assert errs["routed_vs_dev_inference_rel"] < 5e-3
    assert errs["shared_vs_stock"] < F.SHARED_BOUND
    assert errs["kernel_vs_exact_act"] <= 1.05 * errs["stock_vs_exact_act"] + 1e-3
