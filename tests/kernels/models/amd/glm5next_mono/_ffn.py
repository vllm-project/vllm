# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash FFN-layer MonoKernel on CDNA4 and gfx942, one process a TP rank.

Random weights in the post-load AITER layout: W4A4 on CDNA4, block FP8 (FNUZ)
on gfx942. Every stage is measured
against the fp64 reference of `reference.py` on the kernel's own input to it,
and so are vLLM's ops on the same input; `Numerics` holds both errors to the
stage's `Bound`."""

import os

import ray
import torch

from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
)
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from vllm.platforms import current_platform

from .reference import (
    Bound,
    Numerics,
    dequant,
    dequant_fp8,
    fp8_128,
    mhc_post,
    mhc_pre,
    moe,
    mxfp8,
)

REPLAYS = 300
# serving waits time out after a minute; the stalled-rank checks after 0.5 s
POLL_TIMEOUT_US = 60_000_000
FAULT_POLL_TIMEOUT_US = 500_000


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


# the MoE with both expert GEMMs' inputs rounded as the kernel rounds them
MOE_ROUNDED = "MoE (FP8 inputs)" if _on_gfx942() else "MoE (MXFP8 inputs)"


class _Layer:
    """One layer's random weights (every rank builds the same) and this rank's shard."""

    def __init__(self, rank: int, tp: int, device) -> None:
        from aiter.ops.shuffle import shuffle_scale, shuffle_weight

        from vllm.models.glm5next.amd.specialized_decode.mono.config import (
            GLOBAL_INTER,
            HC_MULT,
            HIDDEN,
            N_EXPERTS,
        )
        from vllm.models.glm5next.amd.specialized_decode.mono.packing import pack_bf16

        g = torch.Generator(device=device).manual_seed(0)
        E, full, self.inter = N_EXPERTS + 1, GLOBAL_INTER, GLOBAL_INTER // tp
        self.fp8 = _on_gfx942()

        def fp8(rows, k):
            q = torch.randn(
                E, rows, k, generator=g, device=device, dtype=torch.bfloat16
            )
            q = (q * 48).clamp(-240, 240).to(torch.float8_e4m3fnuz)
            s = torch.rand(E, rows // 128, k // 128, generator=g, device=device)
            return q, (s + 0.5) * 2**-10

        def mxfp4(rows, k):
            q = torch.randint(0, 256, (E, rows, k // 2), generator=g, device=device)
            s = torch.randint(119, 124, (E, rows, k // 32), generator=g, device=device)
            return q.to(torch.uint8), s.to(torch.uint8)

        self.w_r = (
            torch.randn(N_EXPERTS, HIDDEN, generator=g, device=device) * 0.02
        ).bfloat16()
        self.bias = (torch.rand(N_EXPERTS, generator=g, device=device) - 0.5) * 0.2
        q13, s13 = (fp8 if self.fp8 else mxfp4)(2 * full, HIDDEN)
        q2, s2 = (fp8 if self.fp8 else mxfp4)(HIDDEN, full)
        self.q13, self.s13, self.q2, self.s2 = q13, s13, q2, s2
        lo, hi, n = rank * self.inter, (rank + 1) * self.inter, self.inter
        fp4 = torch.float4_e2m1fn_x2

        def rows(t, b=1):
            return torch.cat(
                [t[:, lo // b : hi // b], t[:, (full + lo) // b : (full + hi) // b]], 1
            ).contiguous()

        if self.fp8:
            self.k_w13 = shuffle_weight(rows(q13), layout=(16, 16))
            self.k_s13 = rows(s13, 128)
            self.k_w2 = shuffle_weight(q2[:, :, lo:hi].contiguous(), layout=(16, 16))
            self.k_s2 = s2[:, :, lo // 128 : hi // 128].contiguous()
            # the shared expert as vLLM stores it apart: row-major, its rows
            # padded past K (`VLLM_ROCM_FP8_PADDING`)
            gu = torch.zeros(2 * n, HIDDEN + 256, dtype=q13.dtype, device=device)
            gu[:, :HIDDEN] = rows(q13)[N_EXPERTS]
            dn = torch.zeros(HIDDEN, n + 256, dtype=q2.dtype, device=device)
            dn[:, :n] = q2[N_EXPERTS, :, lo:hi]
            self.sh_rows = (
                gu[:, :HIDDEN],
                rows(s13, 128)[N_EXPERTS],
                dn[:, :n],
                s2[N_EXPERTS, :, lo // 128 : hi // 128],
            )
        else:
            self.k_w13 = shuffle_weight(rows(q13).view(fp4), layout=(16, 16))
            self.k_s13 = shuffle_scale(rows(s13).view(E * 2 * n, -1)).view(E, 2 * n, -1)
            self.k_w2 = shuffle_weight(
                q2[:, :, lo // 2 : hi // 2].contiguous().view(fp4), layout=(16, 16)
            )
            self.k_s2 = shuffle_scale(
                s2[:, :, lo // 32 : hi // 32].contiguous().view(E * HIDDEN, -1)
            ).view(E, HIDDEN, -1)
            # the shared expert as vLLM stores it apart: row-major, scale per row
            self.sh_rows = (
                rows(q13)[N_EXPERTS],
                rows(s13)[N_EXPERTS],
                q2[N_EXPERTS, :, lo // 2 : hi // 2].contiguous(),
                s2[N_EXPERTS, :, lo // 32 : hi // 32].contiguous(),
            )
        self.k_wr = pack_bf16(self.w_r)
        nmix = HC_MULT * (2 + HC_MULT)
        self.fn = torch.randn(nmix, HC_MULT * HIDDEN, generator=g, device=device) * 0.01
        self.scale = torch.rand(3, generator=g, device=device) + 0.5
        self.base = torch.randn(nmix, generator=g, device=device) * 0.1
        self.gamma = (
            1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device)
        ).bfloat16()
        self.g = g

    def expert(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Expert `e`'s fp64 (gate_up, down), the shared expert at N_EXPERTS."""
        deq = dequant_fp8 if self.fp8 else dequant
        return deq(self.q13[e], self.s13[e]), deq(self.q2[e], self.s2[e])

    def moe(self, x: torch.Tensor):
        """The fp64 MoE on x: (exact, expert inputs rounded as the kernel's,
        top-8 ids)."""
        from vllm.models.glm5next.amd.specialized_decode.mono.config import N_EXPERTS

        act = fp8_128 if self.fp8 else mxfp8
        return moe(x, self.w_r, self.bias, self.expert, N_EXPERTS, act=act)

    def route_apart(self, x: torch.Tensor) -> None:
        """Sets the router so that every row of the FFN inputs `x` picks eight
        experts of its own, row r the experts 8 r .. 8 r + 7: their router rows
        give it the logit 4 and every other row of `x` 0, as the experts left
        over give every row."""
        from vllm.models.glm5next.amd.specialized_decode.mono.config import TOP_K
        from vllm.models.glm5next.amd.specialized_decode.mono.packing import pack_bf16

        # row r of pinv(x)^T times row q of x is 1 where r == q, else 0
        own = 4 * torch.linalg.pinv(x.double().cpu()).T
        self.w_r.zero_()
        self.w_r[: len(x) * TOP_K] = own.repeat_interleave(TOP_K, 0).to(self.w_r)
        self.k_wr = pack_bf16(self.w_r)

    def weights(self, separate: bool = False):
        from vllm.models.glm5next.amd.specialized_decode.mono.config import N_EXPERTS
        from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
            FlashFfnWeights,
        )
        from vllm.models.glm5next.amd.specialized_decode.mono.packing import (
            pack_shared_expert,
            pack_shared_expert_fp8,
        )

        routed = (self.k_w13, self.k_s13, self.k_w2, self.k_s2)
        if separate:
            pack = pack_shared_expert_fp8 if self.fp8 else pack_shared_expert
            shared = pack(*self.sh_rows)
            routed = tuple(t[:N_EXPERTS].contiguous() for t in routed)
        else:
            shared = tuple(t[N_EXPERTS] for t in routed)
        return FlashFfnWeights(
            w_r=self.k_wr,
            bias=self.bias,
            w_ug=routed[0],
            s_ug=routed[1],
            w_dn=routed[2],
            s_dn=routed[3],
            w_sh_ug=shared[0],
            s_sh_ug=shared[1],
            w_sh_dn=shared[2],
            s_sh_dn=shared[3],
            hc_fn=self.fn,
            hc_scale=self.scale,
            hc_base=self.base,
            g_norm=self.gamma,
        )


def _vllm_seam(lay, x_attn, res, post, comb):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mhc import MHCFusedPostPreOp, _apply_mhc_norm
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        EPS,
        HC_EPS,
        HC_POST_MULT,
        SINKHORN_ITERS,
    )

    with set_current_vllm_config(VllmConfig()):
        r, p, c, li = MHCFusedPostPreOp().forward_native(
            x_attn,
            res,
            post,
            comb,
            lay.fn,
            lay.scale,
            lay.base,
            EPS,
            HC_EPS,
            HC_EPS,
            HC_POST_MULT,
            SINKHORN_ITERS,
            1,
            1,
            lay.gamma,
            EPS,
        )
        return r, p, c, _apply_mhc_norm(li, lay.gamma, EPS)


def _vllm_pre(lay, r):
    """The mHC pre and input RMSNorm of vLLM's ops on the residual streams `r`."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mhc import MHCPreOp, _apply_mhc_norm
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        EPS,
        HC_EPS,
        HC_POST_MULT,
        SINKHORN_ITERS,
    )

    with set_current_vllm_config(VllmConfig()):
        p, c, li = MHCPreOp().forward_native(
            r,
            lay.fn,
            lay.scale,
            lay.base,
            EPS,
            HC_EPS,
            HC_EPS,
            HC_POST_MULT,
            SINKHORN_ITERS,
        )
        return p, c, _apply_mhc_norm(li, lay.gamma, EPS)


def _fp64_pre(lay, r):
    """The fp64 mHC pre and input RMSNorm on `r`: (post mix, comb mix, input)."""
    return mhc_pre(r, lay.fn, lay.scale, lay.base, lay.gamma)


def _ffn_input(rt, S: int) -> torch.Tensor:
    """The FFN input the kernel normed into its mailbox."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import HIDDEN

    a = rt.scratch[rt.sc["a"] :].view(torch.int32)[: S * HIDDEN : 2]
    return a.contiguous().view(torch.bfloat16).view(S, HIDDEN)


def _routed(rt, S: int) -> torch.Tensor:
    """The kernel's top-8 expert ids a row, sorted (slot 0 is the shared one)."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import MOE_SLOTS

    sel = rt.scratch[rt.sc["sel"] :].view(torch.int32)[: 2 * S * MOE_SLOTS : 2]
    return sel.view(S, MOE_SLOTS)[:, 1:].sort(-1).values


def add_ffn_half(num: Numerics, S: int, lay, r, p, c, y, rt, live: int) -> None:
    """The FFN half from the kernel's own R': the pre mixes and the FFN input
    (fp64 and vLLM's mHC pre on that R'), the routing (exactly the fp64 top 8)
    and the MoE on the kernel's own FFN input."""
    p64, c64, x64 = _fp64_pre(lay, r[:live])
    v_p, v_c, v_x = _vllm_pre(lay, r[:live])
    k_in = _ffn_input(rt, S)[:live]
    num.add("post mix", S, p[:live], p64, v_p)
    num.add("comb mix", S, c[:live], c64, v_c)
    num.add("FFN input", S, k_in, x64, v_x)
    exact, mx8, order = lay.moe(k_in)
    assert torch.equal(_routed(rt, S)[:live], order.int().sort(-1).values), (
        f"S={S}: the kernel routes other experts than the fp64 router"
    )
    num.add("MoE", S, y[:live], exact)
    num.add(MOE_ROUNDED, S, y[:live], mx8)


def _runtime(
    width,
    rank,
    tp,
    poll_timeout_us,
    launches=1,
    early_out=False,
    fault=None,
    tpr=1,
    **kind,
):
    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import FlashFfnRuntime

    return FlashFfnRuntime(
        width,
        rank,
        tp,
        get_tp_group().cpu_group,
        2048 // tp,
        launches,
        poll_timeout_us,
        poll_early_out=early_out,
        fault=fault,
        tpr=tpr,
        **kind,
    )


def _check(
    rank: int,
    tp: int,
    device,
    separate: bool,
    widths: tuple[int, ...],
    bounds: dict[str, Bound],
    tpr: int = 1,
) -> None:
    import torch.distributed as dist

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import FlashFfnOp

    lay = _Layer(rank, tp, device)
    group = get_tp_group().cpu_group
    shared = "packed apart" if separate else "fused"
    num = Numerics(f"FFN layer, TP{tp}, shared expert {shared}", bounds, rank)
    for S in widths:
        rt = _runtime(S, rank, tp, POLL_TIMEOUT_US, tpr=tpr)
        op = FlashFfnOp(rt, lay.weights(separate), 0)
        g = lay.g
        parts = [
            torch.randn(S, HIDDEN, generator=g, device=device).bfloat16()
            for _ in range(tp)
        ]
        x_attn = torch.stack([p.float() for p in parts]).sum(0).bfloat16()
        res = torch.randn(S, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
        post = torch.rand(S, HC_MULT, 1, generator=g, device=device) * 2
        comb = torch.softmax(
            torch.randn(S, HC_MULT, HC_MULT, generator=g, device=device), -1
        )
        dist.barrier(group)
        x, r, p, c = (t.clone() for t in op.launch(parts[rank], res, post, comb))
        torch.accelerator.synchronize()
        assert not rt.words.any(), f"S={S}: expired waits {rt.words.tolist()}"

        # every rank holds the same result
        gathered = [torch.empty_like(x).cpu() for _ in range(tp)]
        dist.all_gather(gathered, x.cpu(), group=group)
        assert all(torch.equal(gathered[0], o) for o in gathered), (
            f"S={S}: ranks differ"
        )

        # R' on the TP sum of the attention partials (vLLM's sum is bf16, as its
        # all-reduce gives it), then the FFN half on the kernel's own R'
        v_r = _vllm_seam(lay, x_attn, res, post, comb)[0]
        x64 = torch.stack([p.double() for p in parts]).sum(0)
        num.add("residual", S, r, mhc_post(x64, res, post, comb), v_r)
        add_ffn_half(num, S, lay, r, p, c, x, rt, S)

        # the packed shared expert computes exactly what the fused slot does
        if separate:
            dist.barrier(group)
            rt.advance_step()
            fused = FlashFfnOp(rt, lay.weights(), 0)
            y = [t.clone() for t in fused.launch(parts[rank], res, post, comb)]
            torch.accelerator.synchronize()
            assert all(torch.equal(a, b) for a, b in zip(y, (x, r, p, c))), (
                f"S={S}: packed shared expert differs from the fused one"
            )

        # a non-finite padding row stays in its own row
        bad = parts[rank].clone()
        bad[-1] = float("nan")
        res_bad = res.clone()
        res_bad[-1] = float("inf")
        dist.barrier(group)
        rt.advance_step()
        y = [t.clone() for t in op.launch(bad, res_bad, post, comb)]
        torch.accelerator.synchronize()
        for got, want in zip(y, (x, r, p, c)):
            assert torch.equal(got[:-1], want[:-1]), f"S={S}: a NaN row leaked"

        # back-to-back graph replays, every one bit for bit the first
        dist.barrier(group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rt.advance_step()
            outs = op.launch(parts[rank], res, post, comb)
        for i in range(REPLAYS):
            graph.replay()
            if i % 100 == 99 or i == REPLAYS - 1:
                torch.accelerator.synchronize()
                assert all(torch.equal(o, w) for o, w in zip(outs, (x, r, p, c))), (
                    f"S={S}: replay {i} differs"
                )
        assert not rt.words.any()
        dist.barrier(group)
        rt.close()
    num.check()


def _check_fault(
    rank: int,
    tp: int,
    device,
    early_out: bool = False,
    width: int = 2,
    tpr: int = 1,
    kda: bool = False,
) -> None:
    import tempfile

    import torch.distributed as dist

    # a private cache keeps the stalling build apart
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="mono_fault_")

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.abi import FaultSpec
    from vllm.models.glm5next.amd.specialized_decode.mono.config import HC_MULT, HIDDEN
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import POLL_STAGES
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashKdaState,
    )

    lay = _Layer(rank, tp, device)
    # step 0 is the same launch not stalled: it must set no error word
    fault = FaultSpec(rank=1, step=1, us=2_000_000)
    kind, attn, more = {}, (), ()
    if kda:
        from ._kda import _Kda

        k = _Kda(rank, tp, device, tpr, width + 1)
        kind, attn = {"kda": True, "conv_dim_first": True}, (k.weights(),)
        # row r takes state slot r + 1; every request accepts its tpr tokens
        idx = torch.arange(1, width + 1, dtype=torch.int32, device=device)
        acc = torch.full((width // tpr,), tpr, dtype=torch.int32, device=device)
        more = (FlashKdaState(k.conv0, k.rec0), torch.cat([idx, acc]))
    rt = _runtime(
        width,
        rank,
        tp,
        FAULT_POLL_TIMEOUT_US,
        early_out=early_out,
        fault=fault,
        tpr=tpr,
        **kind,
    )
    op = FlashFfnOp(rt, lay.weights(), 0, *attn)
    x = torch.randn(width, HIDDEN, device=device).bfloat16()
    res = torch.randn(width, HC_MULT, HIDDEN, device=device).bfloat16()
    post = torch.ones(width, HC_MULT, 1, device=device)
    comb = torch.full((width, HC_MULT, HC_MULT), 1.0 / HC_MULT, device=device)
    group = get_tp_group().cpu_group
    report = [None] * tp
    for stalled in (False, True):
        dist.barrier(group)
        op.launch(x, res, post, comb, *more)
        torch.accelerator.synchronize()
        dist.barrier(group)
        dist.all_gather_object(report, rt.words.tolist(), group=group)
        if not stalled:
            assert not any(any(w) for w in report), report
            rt.advance_step()
    if rank == 0:
        waiting = [r for r in range(tp) if r != 1]
        flags = rt.flags.tolist()
        # the stages whose waits expired, a waiting rank each
        late = {r: [s for s, w in zip(POLL_STAGES, report[r]) if w] for r in waiting}
        print(f"expired waits: {late}")
        assert all(any(report[r]) for r in waiting), report
        assert all(flags[r] for r in waiting), flags
    rt.close()


def _check_slow_rank(rank: int, tp: int, device) -> None:
    """A rank 10 s late into a launch (as a host stall on one rank makes it) at
    the serving poll settings: the others wait it out, nothing expires, and the
    launch computes what an on-time one does."""
    import tempfile

    import torch.distributed as dist

    # a private cache keeps the stalling build apart
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="mono_slow_")

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.config import HC_MULT, HIDDEN
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import FlashFfnOp
    from vllm.models.glm5next.amd.specialized_decode.runtime.spec import DecodeConfig

    lay = _Layer(rank, tp, device)
    from vllm.models.glm5next.amd.specialized_decode.mono.abi import FaultSpec

    timeout = DecodeConfig.poll_timeout_us
    fault = FaultSpec(rank=1, step=0, us=10_000_000)
    rt = _runtime(2, rank, tp, timeout, early_out=True, fault=fault)
    op = FlashFfnOp(rt, lay.weights(), 0)
    x = torch.randn(2, HIDDEN, device=device).bfloat16()
    res = torch.randn(2, HC_MULT, HIDDEN, device=device).bfloat16()
    post = torch.ones(2, HC_MULT, 1, device=device)
    comb = torch.full((2, HC_MULT, HC_MULT), 1.0 / HC_MULT, device=device)
    group = get_tp_group().cpu_group
    dist.barrier(group)
    late = [t.clone() for t in op.launch(x, res, post, comb)]
    torch.accelerator.synchronize()
    dist.barrier(group)
    rt.advance_step()
    on_time = [t.clone() for t in op.launch(x, res, post, comb)]
    torch.accelerator.synchronize()
    dist.barrier(group)
    report = [None] * tp
    dist.all_gather_object(report, rt.words.tolist(), group=group)
    if rank == 0:
        assert not any(any(w) for w in report), report
        assert not any(rt.flags.tolist()), rt.flags.tolist()
    assert all(torch.equal(a, b) for a, b in zip(late, on_time))
    rt.close()


def _worker(check, *args):
    @ray.remote(num_gpus=1, max_calls=1)
    def run(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
        with monkeypatch.context() as m:
            m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
            device = torch.device(f"cuda:{rank}")
            torch.accelerator.set_device_index(device)
            init_test_distributed_environment(
                tp_size, pp_size, rank, distributed_init_port
            )
            ensure_model_parallel_initialized(tp_size, pp_size)
            check(rank, tp_size, device, *args)
            _teardown()

    return run


def _teardown() -> None:
    """Destroy the groups while every rank is still in its task. A process group
    left to interpreter exit joins its heartbeat thread, which polls the file
    store that `multi_process_parallel` deletes after `ray.shutdown`, so the
    worker and its VRAM outlive the test and starve the next one."""
    destroy_model_parallel()
    destroy_distributed_environment()
