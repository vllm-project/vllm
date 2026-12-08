# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One gfx942 specialized-decode layer launch on 8 MI300X GPUs (TP = EP = 8),
at random weights of the real shapes, against two float64 references and the
stock layer.

- The kernel against `reference.STOCK` (float64 with the stock rounding
  points): tight, within a few times the reference's own one-ulp noise.
- Two-sided: the kernel's and the stock ops' (the vLLM modules and kernels the
  stock forward runs, on the same weights) distances from `reference.EXACT`
  (no rounding at all), on the layer's residual update and the next QKVG; the
  kernel's top-k agreement with the exact routing is at least stock's.

Every rank builds its own weights (shared seeds for the replicated tensors) and
runs the kernel twice (fresh epochs: bitwise equal), then the
`experts_shuffled` build on the experts in AITER's (16, 16) layout (the
`--moe-backend aiter` weights: bitwise equal again). The references' TP sums
are rank-order sums of the bf16 partials with one rounding; the stock layer's
are vLLM's all-reduce. Also prints the launch time. Run:
`pytest -s test_layer_tp8.py` or, from the repo root,
`python -m tests.models.muse_spark.amd_specialized_decode.test_layer_tp8 1 8`.
"""

import itertools
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from . import reference as ref

TP = 8
FP8 = torch.float8_e4m3fnuz

# Kernel vs `reference.STOCK`: absolute floors, and the multiple of the nudged
# reference's distance (FP8 midpoint flips compound through the layer).
X2_TOL = 5e-3
UPDATE_TOL, QKV_TOL, FLOOR_MULT = 2e-2, 2e-2, 3.0
# Two-sided: the kernel's distance from `reference.EXACT` over stock's.
VS_STOCK = 1.10
# Top-k sets are compared where the exact k-th / (k+1)-th margin exceeds this.
TIE_MARGIN = 1e-4


def _gpus_ok() -> bool:
    if torch.accelerator.device_count() < TP:
        return False
    try:
        import flydsl  # noqa: F401
    except ImportError:
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 3


def rel(a, b) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def same_sets(a, b):
    return (a.sort(-1).values == b.sort(-1).values).all(-1)


# --------------------------------------------------------------------------
# weights
# --------------------------------------------------------------------------


class Gen:
    def __init__(self, seed: int, dev):
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.dev = dev

    def randn(self, *shape, scale=1.0):
        return torch.randn(*shape, generator=self.g, device=self.dev) * scale

    def rand(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(*shape, generator=self.g, device=self.dev)

    def fp8(self, n, k):
        """FP8 codes [n, k] and f32 per-row scales [n]."""
        w = self.randn(n, k)
        s = w.abs().amax(1, keepdim=True) / 240.0
        q = (w / s).clamp(-240, 240).to(FP8)
        return q, (s.squeeze(1) * (0.02 / s.mean())).float()


NORMS = ("pre_ffn_w", "pre_expert_w", "post_expert_w", "post_ffn_w", "pre_qkv_w")


def make_layer(rank: int, dev, seed: int):
    """The rank's weights as the checkpoint has them after loading: FP8 codes
    with f32 per-channel scales, bf16 zero-centered norm weights, f32 router,
    connection coefficients and expert bias, bf16 pooler / unpooler (whole:
    stock replicates them)."""
    from vllm.models.muse_spark.amd.specialized_decode.wide.layout import (
        E_LOCAL,
        HIDDEN,
        INTER,
        POOLED,
        Q_ROWS,
        QKVG,
    )

    shared = Gen(seed, dev)
    w = dict(
        router=shared.randn(TP * E_LOCAL, HIDDEN, scale=0.02),
        bias=shared.randn(TP * E_LOCAL, scale=0.01),
        pooler=shared.randn(POOLED, HIDDEN, scale=0.02).bfloat16(),
        unpooler=shared.randn(HIDDEN, POOLED, scale=0.02).bfloat16(),
        attn_alpha=shared.rand(HIDDEN, lo=0.5, hi=1.0),
        attn_beta=shared.rand(HIDDEN, lo=0.5, hi=1.5),
        ffn_alpha=shared.rand(HIDDEN, lo=0.5, hi=1.0),
        ffn_beta=shared.rand(HIDDEN, lo=0.5, hi=1.5),
    )
    for n in NORMS:
        size = POOLED if "expert" in n else HIDDEN
        w[n] = shared.randn(size, scale=0.1).bfloat16()
    own = Gen(seed * 1000 + 1 + rank, dev)
    w["o_w"], w["o_ws"] = own.fp8(HIDDEN, Q_ROWS)
    w["qkvg_w"], w["qkvg_ws"] = own.fp8(QKVG, HIDDEN)
    w["w13"] = torch.empty(E_LOCAL, 2 * INTER, POOLED, dtype=FP8, device=dev)
    w["w13s"] = torch.empty(E_LOCAL, 2 * INTER, dtype=torch.float32, device=dev)
    w["w2"] = torch.empty(E_LOCAL, POOLED, INTER, dtype=FP8, device=dev)
    w["w2s"] = torch.empty(E_LOCAL, POOLED, dtype=torch.float32, device=dev)
    for e in range(E_LOCAL):
        w["w13"][e], w["w13s"][e] = own.fp8(2 * INTER, POOLED)
        w["w2"][e], w["w2s"][e] = own.fp8(POOLED, INTER)
    return w


def kernel_tensors(rank: int, w: dict) -> dict:
    """The kernel's view of the weights (`runtime.LayerTable` takes the same
    from the stock modules): the rank's pooler / unpooler rows, the router's
    local rows as bf16 planes, the norm gains as f32 `w + 1`."""
    from vllm.models.muse_spark.amd.specialized_decode.runtime import router_planes
    from vllm.models.muse_spark.amd.specialized_decode.wide.layout import (
        E_LOCAL,
        POOL_ROWS,
        UNPOOL_ROWS,
    )

    t = {
        n: w[n]
        for n in ("o_w", "o_ws", "qkvg_w", "qkvg_ws", "w13", "w13s", "w2", "w2s")
    }
    t["router"] = router_planes(w["router"][rank * E_LOCAL : (rank + 1) * E_LOCAL])
    t["pooler"] = w["pooler"][rank * POOL_ROWS : (rank + 1) * POOL_ROWS].contiguous()
    t["unpooler"] = w["unpooler"][
        rank * UNPOOL_ROWS : (rank + 1) * UNPOOL_ROWS
    ].contiguous()
    for n in ("bias", "attn_alpha", "attn_beta", "ffn_alpha", "ffn_beta"):
        t[n] = w[n].float().contiguous()
    for n in NORMS:
        t[n + "1"] = (w[n].float() + 1.0).contiguous()
    return t


def reference_weights(w: dict) -> dict:
    from vllm.models.muse_spark.amd.specialized_decode.wide.layout import TOPK

    r = {n: w[n] for n in w}
    r["o"] = ref.dequant(w["o_w"], w["o_ws"])
    r["qkvg"] = ref.dequant(w["qkvg_w"], w["qkvg_ws"])
    for n in ("router", "pooler", "unpooler"):
        r[n] = w[n].double()
    r["topk"] = TOPK
    return r


def gather_sum(part):
    """The TP sum of the ranks' partials in rank order, in float64."""
    parts = [torch.empty_like(part) for _ in range(TP)]
    dist.all_gather(parts, part.contiguous())
    acc = torch.zeros_like(parts[0], dtype=torch.float64)
    for p in parts:
        acc = acc + p.double()
    return acc


# --------------------------------------------------------------------------
# the stock layer: the ops the stock forward runs (VLLM_ROCM_USE_AITER=1)
# --------------------------------------------------------------------------


class StockLayer:
    def __init__(self, rank: int, w: dict, dev):
        from torch.nn import Parameter

        from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
        from vllm.model_executor.layers.fused_moe.config import (
            fp8_w8a8_moe_quant_config,
        )
        from vllm.model_executor.layers.fused_moe.router.gate_linear import (
            GateLinear,
        )
        from vllm.model_executor.layers.linear import ReplicatedLinear
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kFp8StaticChannelSym,
        )
        from vllm.models.muse_spark.amd.ops.router_bf16x3 import (
            split_fp32_to_bf16x3,
        )
        from vllm.models.muse_spark.amd.specialized_decode.wide.layout import (
            E_LOCAL,
            EXPERTS,
            HIDDEN,
            POOLED,
        )
        from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm
        from vllm.utils.torch_utils import set_default_torch_dtype

        self.w = w
        self.fp8_kernel = ""

        def fp8_linear(codes, scale):
            n, k = codes.shape
            kernel = init_fp8_linear_kernel(
                activation_quant_key=kFp8DynamicTokenSym,
                weight_quant_key=kFp8StaticChannelSym,
                input_dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
                weight_shape=codes.shape,
                module_name="QuarkW8A8Fp8",
            )
            m = torch.nn.Module()
            m.weight = Parameter(codes.t(), requires_grad=False)
            m.weight_scale = Parameter(scale.view(-1, 1), requires_grad=False)
            m.input_scale = m.input_scale_ub = None
            m.logical_widths = [n]
            m.input_size_per_partition, m.output_size_per_partition = k, n
            kernel.process_weights_after_loading(m)
            self.fp8_kernel = type(kernel).__name__
            return lambda x: kernel.apply_weights(m, x)

        self.o_proj = fp8_linear(w["o_w"], w["o_ws"])
        self.qkv_proj = fp8_linear(w["qkvg_w"], w["qkvg_ws"])
        with set_default_torch_dtype(torch.bfloat16):
            self.router = GateLinear(
                HIDDEN,
                EXPERTS,
                bias=False,
                out_dtype=torch.float32,
                params_dtype=torch.float32,
            ).to(dev)
            self.pooler = ReplicatedLinear(HIDDEN, POOLED, bias=False).to(dev)
            self.unpooler = ReplicatedLinear(POOLED, HIDDEN, bias=False).to(dev)
            self.pre_expert_norm = MuseSparkRMSNorm(
                hidden_size=POOLED,
                eps=ref.RMS_EPS,
                has_weight=True,
                zero_centered_gamma=True,
                post_norm_gain_center_type="one",
                residual_id=2,
                output_norm_gain_center_type="zero",
            ).to(dev)
        self.router.weight.data.copy_(w["router"])
        self.planes = split_fp32_to_bf16x3(w["router"])
        self.pooler.weight.data.copy_(w["pooler"])
        self.unpooler.weight.data.copy_(w["unpooler"])
        self.pre_expert_norm.weight.data.copy_(w["pre_expert_w"])
        self.emap = torch.full((EXPERTS,), -1, dtype=torch.int32, device=dev)
        self.emap[rank * E_LOCAL : (rank + 1) * E_LOCAL] = torch.arange(
            E_LOCAL, dtype=torch.int32, device=dev
        )
        self.moe_quant = fp8_w8a8_moe_quant_config(
            w1_scale=w["w13s"].unsqueeze(-1),
            w2_scale=w["w2s"].unsqueeze(-1),
            per_act_token_quant=True,
            per_out_ch_quant=True,
        )

    def __call__(self, attn, og, stream0) -> dict:
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.model_executor.layers.fused_moe import fused_experts
        from vllm.model_executor.layers.fused_moe.post_expert_norm import (
            fused_post_expert_finalize,
        )
        from vllm.models.muse_spark.amd.model import _ROUTER_BF16X3_MIN_TOKENS
        from vllm.models.muse_spark.amd.ops.router_bf16x3 import router_bf16x3_gemm
        from vllm.models.muse_spark.amd.specialized_decode.wide.layout import (
            EXPERTS,
            TOPK,
        )
        from vllm.models.muse_spark.common.ops.fused_rmsnorm import (
            fused_norm_residual_norm_fwd,
        )
        from vllm.models.muse_spark.common.ops.fused_routing import (
            fused_muse_spark_routing,
        )
        from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated

        w, rows = self.w, attn.shape[0]
        all_reduce = tensor_model_parallel_all_reduce
        gated = rms_norm_gated(
            attn.view(rows, -1, ref.HEAD_DIM),
            og.reshape(rows, -1, ref.HEAD_DIM),
            None,
            None,
            "sigmoid",
            eps=ref.RMS_EPS,
        ).reshape(rows, -1)
        y = all_reduce(self.o_proj(gated))
        x2, s1 = fused_norm_residual_norm_fwd(
            y,
            stream0.clone(),
            None,
            w["pre_ffn_w"],
            ref.POST_EPS,
            ref.RMS_EPS,
            alpha=w["attn_alpha"],
            beta=w["attn_beta"],
            pre_gain_center=1.0,
            out_dtype=torch.bfloat16,
        )
        if rows >= _ROUTER_BF16X3_MIN_TOKENS:
            logits = router_bf16x3_gemm(x2, self.planes, True)
        else:
            logits, _ = self.router(x2)
        tw, ids = fused_muse_spark_routing(
            logits, w["bias"], TOPK, 1.0, None, "sigmoid", ref.ROUTE_EPS
        )
        pooled, _ = self.pooler(x2)
        h = self.pre_expert_norm(pooled)
        routed = fused_experts(
            h.repeat_interleave(TOPK, 0),
            w["w13"],
            w["w2"],
            torch.ones(rows * TOPK, 1, dtype=torch.float32, device=h.device),
            ids.reshape(-1, 1),
            global_num_experts=EXPERTS,
            expert_map=self.emap,
            quant_config=self.moe_quant,
        )
        part = torch.empty_like(h)
        fused_post_expert_finalize(
            routed.view(rows, TOPK, -1),
            w["post_expert_w"],
            tw,
            ref.POST_EPS,
            1.0,
            True,
            part,
            topk_ids=ids,
            expert_map=self.emap,
        )
        branch, _ = self.unpooler(all_reduce(part))
        x3, s2 = fused_norm_residual_norm_fwd(
            branch,
            s1,
            w["post_ffn_w"],
            w["pre_qkv_w"],
            ref.POST_EPS,
            ref.RMS_EPS,
            alpha=w["ffn_alpha"],
            beta=w["ffn_beta"],
            post_gain_center=1.0,
            pre_gain_center=1.0,
            post_input_scale=True,
            out_dtype=torch.bfloat16,
        )
        return dict(x2=x2, ids=ids.long(), stream=s2, qkv=self.qkv_proj(x3))


# --------------------------------------------------------------------------
# a rank
# --------------------------------------------------------------------------


def _width(rank, rows, seed, iters, w, rw, stock, wtab, wtab_sh, bufs, launches, dev):
    """One width's launches on this rank: the metrics. `launches` counts every
    launch of the rank: they alternate barrier slots (a launch zeroes the next
    one's). `wtab_sh`: the same weights with the experts in AITER's (16, 16)
    layout, for the `experts_shuffled` build."""
    from vllm.models.muse_spark.amd.specialized_decode.wide import layer as wide
    from vllm.models.muse_spark.amd.specialized_decode.wide.abi import FAILED
    from vllm.models.muse_spark.amd.specialized_decode.wide.layout import (
        E_LOCAL,
        HIDDEN,
        KV_ROWS,
        Q_ROWS,
        QKVG,
        TOPK,
    )
    from vllm.utils.torch_utils import current_stream

    launch, _ = wide.build(rows)
    launch_sh, _ = wide.build(rows, experts_shuffled=True)
    g = Gen(seed * 7 + rows, dev)  # same inputs on every rank (replicated x)
    stream0 = g.randn(rows, HIDDEN)
    heads = Gen(seed * 11 + rows * 100 + rank, dev)  # the rank's heads
    attn = heads.randn(rows, Q_ROWS).bfloat16()
    qkv_in = heads.randn(rows, QKVG).bfloat16()
    og = qkv_in[:, Q_ROWS + 2 * KV_ROWS :]
    stream = bufs.stream(rows)

    def run(out, reset=True, shuffled=False):
        if reset:
            stream.copy_(stream0)
        bufs.epoch.add_(1)
        sync, sync_next, folds = bufs.slots(next(launches))
        (launch_sh if shuffled else launch)(
            (wtab_sh if shuffled else wtab).data_ptr(),
            bufs.stab.data_ptr(),
            bufs.ptab.data_ptr(),
            attn.data_ptr(),
            qkv_in.data_ptr(),
            out.data_ptr(),
            bufs.epoch.data_ptr(),
            1,
            rank,
            sync,
            sync_next,
            folds,
            bufs.health.data_ptr(),
            stream=current_stream(),
        )

    outs = [
        torch.full((rows, QKVG), float("nan"), dtype=torch.bfloat16, device=dev)
        for _ in range(2)
    ]
    run(outs[0])
    torch.accelerator.synchronize()
    stream_a = stream.clone()
    x2 = bufs.scratch["x2"][: rows * HIDDEN * 2].view(torch.bfloat16)
    x2 = x2.view(rows, HIDDEN).clone()
    ids = bufs.scratch["ids"][: rows * TOPK * 4].view(torch.int32)
    ids = ids.view(rows, TOPK).long().clone()
    run(outs[1])
    torch.accelerator.synchronize()
    kern = dict(x2=x2, ids=ids, stream=stream_a, qkv=outs[0])
    repeat = torch.equal(outs[0], outs[1]) and torch.equal(stream_a, stream)
    run(outs[1], shuffled=True)
    torch.accelerator.synchronize()
    shuffled = torch.equal(outs[0], outs[1]) and torch.equal(stream_a, stream)

    args = (rank, attn, og, stream0, gather_sum, E_LOCAL)
    qdq = ref.layer(ref.STOCK, rw, *args)
    floor = ref.layer(ref.STOCK_NUDGED, rw, *args)
    exact = ref.layer(ref.EXACT, rw, *args)
    stk = stock(attn, og, stream0)

    def update(r):
        return r["stream"].double() - stream0.double()

    # kernel vs the stock rounding points
    ok = same_sets(kern["ids"], qdq["ids"])
    clear = qdq["margin"] > TIE_MARGIN
    m = {
        "health": int(bufs.health[FAILED]),
        "repeat": repeat,
        "shuffled": shuffled,
        "x2": rel(kern["x2"], qdq["x2"]),
        "ids": float(ok[clear].float().mean()) if clear.any() else 1.0,
        "update": rel(update(kern)[ok], update(qdq)[ok]),
        "update_floor": rel(update(floor)[ok], update(qdq)[ok]),
        "qkv": rel(kern["qkv"][ok], qdq["qkv"][ok]),
        "qkv_floor": rel(floor["qkv"][ok], qdq["qkv"][ok]),
        "stock_x2": rel(stk["x2"], qdq["x2"]),
    }
    # two-sided: kernel and stock against the exact layer, on the rows both
    # route as the exact layer does
    clear = exact["margin"] > TIE_MARGIN
    k_ok = same_sets(kern["ids"], exact["ids"])
    s_ok = same_sets(stk["ids"], exact["ids"])
    both = k_ok & s_ok
    m.update(
        ids_vs_exact=int(k_ok[clear].sum()),
        stock_ids_vs_exact=int(s_ok[clear].sum()),
        update_vs_exact=rel(update(kern)[both], update(exact)[both]),
        stock_update_vs_exact=rel(update(stk)[both], update(exact)[both]),
        qkv_vs_exact=rel(kern["qkv"][both], exact["qkv"][both]),
        stock_qkv_vs_exact=rel(stk["qkv"][both], exact["qkv"][both]),
    )
    # back-to-back launches (the stream drifts; only the time matters)
    start, end = torch.Event(enable_timing=True), torch.Event(enable_timing=True)
    torch.accelerator.synchronize()
    dist.barrier()
    start.record()
    for _ in range(iters):
        run(outs[1], reset=False)
    end.record()
    torch.accelerator.synchronize()
    m["us"] = start.elapsed_time(end) * 1e3 / iters
    m["health_timed"] = int(bufs.health[FAILED])
    return m


def failures(m: dict) -> list[str]:
    checks = {
        "health": m["health"] == 0 and m["health_timed"] == 0,
        "repeat": m["repeat"],
        "shuffled": m["shuffled"],
        "x2": m["x2"] <= X2_TOL,
        "ids": m["ids"] == 1.0,
        "update": m["update"] <= max(UPDATE_TOL, FLOOR_MULT * m["update_floor"]),
        "qkv": m["qkv"] <= max(QKV_TOL, FLOOR_MULT * m["qkv_floor"]),
        "ids_vs_exact": m["ids_vs_exact"] >= m["stock_ids_vs_exact"],
        "update_vs_exact": m["update_vs_exact"]
        <= VS_STOCK * m["stock_update_vs_exact"],
        "qkv_vs_exact": m["qkv_vs_exact"] <= VS_STOCK * m["stock_qkv_vs_exact"],
    }
    return [k for k, v in checks.items() if not v]


def _rank(rank: int, widths, port: int, seed: int, iters: int):
    os.environ.setdefault("FLYDSL_RUNTIME_CACHE_DIR", "/tmp/flydsl_cache")
    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.models.muse_spark.amd.specialized_decode.runtime import Buffers
    from vllm.models.muse_spark.amd.specialized_decode.wide import layer as wide
    from vllm.models.muse_spark.amd.specialized_decode.wide.layout import MAX_TOKENS

    # the custom ops a ROCm AITER server enables (the FP8 linears' input quant)
    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["none", "+quant_fp8"])
    )
    bad = []
    with set_current_vllm_config(config), torch.inference_mode():
        init_distributed_environment(
            world_size=TP,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend="nccl",
        )
        initialize_model_parallel(tensor_model_parallel_size=TP)
        cpu_group = get_tp_group().cpu_group
        w = make_layer(rank, dev, seed)
        t = kernel_tensors(rank, w)
        rw = reference_weights(w)
        stock = StockLayer(rank, w, dev)
        if rank == 0:
            print(f"stock FP8 linear: {stock.fp8_kernel}", flush=True)
        wtab = torch.tensor(
            [[t[n].data_ptr() for n in wide.WEIGHTS]], dtype=torch.int64, device=dev
        )
        # the experts as `--moe-backend aiter` loads them
        t_sh = dict(t)
        t_sh["w13"], t_sh["w2"] = rocm_aiter_ops.shuffle_weights(t["w13"], t["w2"])
        wtab_sh = torch.tensor(
            [[t_sh[n].data_ptr() for n in wide.WEIGHTS]], dtype=torch.int64, device=dev
        )
        bufs = Buffers(dev, cpu_group, TP)
        launches = itertools.count()
        for rows in widths:
            assert rows <= MAX_TOKENS
            tabs = (wtab, wtab_sh)
            m = _width(
                rank, rows, seed, iters, w, rw, stock, *tabs, bufs, launches, dev
            )
            failed = failures(m)
            if rank == 0 or failed:
                print(f"rank {rank} rows {rows}: {failed} {m}", flush=True)
            if failed:
                bad.append((rows, failed))
        bufs.close()
        dist.barrier()
        destroy_model_parallel()
        destroy_distributed_environment()
    if bad:
        raise AssertionError(f"rank {rank}: {bad}")


def run_layer(widths, seed: int = 0, iters: int = 20, port: int = 29517):
    mp.spawn(_rank, args=(list(widths), port, seed, iters), nprocs=TP, join=True)


# 1-3 and the edges of the widths serving declares with the default capture
# sizes (64 = `runtime.MAX_ROWS`); 3 and 63 are built though not declared
@pytest.mark.skipif(not _gpus_ok(), reason="needs 8 gfx942 GPUs and FlyDSL")
@pytest.mark.parametrize("rows", [1, 2, 3, 8, 24, 56, 63, 64])
def test_layer_tp8(rows):
    run_layer([rows], seed=rows)


if __name__ == "__main__":
    run_layer([int(a) for a in sys.argv[1:]] or [1, 8, 32, 64])
