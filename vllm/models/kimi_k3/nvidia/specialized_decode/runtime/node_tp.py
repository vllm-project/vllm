# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Node-tensor-parallel KDA input projection for the DEP decode of a P/D decode
instance.

At DEP every rank holds the whole KDA input projection (in_proj_qkvgfab: 49376 x 7168
MXFP8, about 369 MB per layer). On a decode instance the P DP ranks of one node split
it by columns as vLLM's TP-P layout does, project every member's rows against their
shard and send each row's columns back to its owner (cutedsl.common.node_x). The full
weight is freed after the build (at P = 4 about 265 MB less per KDA layer and GPU);
the KDA core, its state and the KV cache stay local to each DP rank.

Every DEP decode row count runs the node path. The stock forward's in_proj (prefill,
eager and PIECEWISE steps) runs `torch.ops.vllm.kimi_k3_node_tp_in_proj`: inside a
CUDA graph capture at <= cap rows the same node path; otherwise (eager steps, larger
graphs) it copies the P - 1 peer shards (static after load, so no synchronization)
into one TP1-layout weight buffer and runs the stock MXFP8 linear on it.

Per call: publish x -> fused gather + MXFP8 quantization (the stock quantizer's
codes) -> shard GEMM [P * S, 12448] at P = 4 (FlashInfer's CuTe DSL MXFP8 GEMM, a
fixed tactic per row count) -> scatter to the owners -> owner gather [S, 49376] (TP1
layout). Column-parallel: every output element keeps the TP1 GEMM's K order, so the
projection is bitwise the TP1 linear on the same CuTe DSL GEMM (checked once at build
on real weights) up to the sign of exact zeros (the mailboxes store no -0.0). The
unsharded DEP in_proj runs that GEMM up to 120 rows and cuBLASLt at 121-318 rows
(cutedsl.gemm.k7.MX_TABLE, within 1 BF16 ulp of it); the node path keeps the CuTe
DSL GEMM at every row count.

Cross-rank coupling: every member of a node must make the same node calls in the same
order at the same row count. CUDA graph steps satisfy it (vLLM agrees on one graph
mode across DP ranks and pads every rank to one token count); eager steps never touch
the mailboxes. Per-rank graph modes (VLLM_K31_DP_SPLIT_CG) or per-rank padding
(VLLM_K31_DP_OWN_PAD) break it, and so do micro-batches (two calls per call site and
step), so any of them keeps the TP1 projection. Mailbox slots: call site i (KDA layer
ordinal) uses slot i % 2, the last site of an odd count slot 2, so consecutive calls
never share a slot.

Scope: the DEP decode build (attention TP 1) of a P/D decode instance (kv_consumer,
or VLLM_PD_ROLE=decode) whose KDA in_proj weights are MXFP8 on FlashInfer's
CuTe DSL kernel, on nodes of P >= 2 DP ranks that split the heads into whole 16-byte
fragments (P = 2, 3, 4, 6 or 12). The ranks of a node must share one NVLink domain
(symmetric-memory peer mappings). Anything else keeps the TP1 projection.
"""

import os
import socket
from types import SimpleNamespace

import torch
import torch.distributed as dist

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

H, HEADS, FA, BETA = 7168, 12288, 128, 96
OUT = 4 * HEADS + FA + BETA  # 49376
# CuTe DSL tactics of the [P * S, 12448] x [12448, 7168] shard GEMM (P = 4) by the
# most rows they serve: the fastest valid tactic with cold weights on one GB300 GPU
# (23.1 us at 96 / 216 rows, 29.3 at 312 / 384, 33.4 at 480; the untuned default
# takes 128-293 us); every tactic's output is bitwise the default tactic's.
SHARD_TACTICS = (
    (96, ((128, 128), (1, 1), True, True, 1)),
    (216, ((256, 192), (2, 2), False, False, 1)),
    (384, ((128, 256), (1, 1), False, False, 1)),
    (1 << 20, ((256, 192), (2, 1), False, False, 1)),
)
# --- SLOPE / SLOPE4 shard tactics (opt-in) ---------------------
# K31_SLOPE_R2DTAC=1: the last entry was tuned at 480 rows; at 528-576
# rows it tiles the tokens as 3 x 256 and runs 43.7-45.7 us vs 37.5-39.6 for the swap-AB
# form of the same tile. K31_SLOPE4_CLIFF=1: at 577-768 rows the
# non-swapped ((256, 256), (2, 1)) form (41.6 vs 53.9 us). Every listed tactic's output is
# bitwise the default tactic's (1 GPU, cold weights).
if os.environ.get("K31_SLOPE_R2DTAC", "0") == "1":
    SHARD_TACTICS = SHARD_TACTICS[:3] + (
        (504, ((256, 192), (2, 1), False, False, 1)),
        (1 << 20, ((256, 192), (2, 1), True, False, 1)),
    )
if os.environ.get("K31_SLOPE4_CLIFF", "0") == "1":
    SHARD_TACTICS = tuple((576 if hi == 1 << 20 else hi, t) for hi, t in SHARD_TACTICS) + (
        (1 << 20, ((256, 256), (2, 1), False, False, 1)),
    )
# --- end -------------------------------------------------------------
# Chosen by the time of the whole layer chain on 4 GB300 GPUs, with and without other
# memory traffic between the layers: the order of single-call times does not carry
# over. Same bits.
if envs.K31_R2D_KDA_FAST:
    SHARD_TACTICS = (
        SHARD_TACTICS[0],
        (256, ((128, 192), (2, 1), False, True, 1)),
        *(entry for entry in SHARD_TACTICS if entry[0] > 256),
    )
# DP options that let the ranks of a node run different steps (graph mode or padded
# token count) in one engine step.
_PER_RANK_STEPS = ("VLLM_K31_DP_SPLIT_CG", "VLLM_K31_DP_OWN_PAD")
# K31_KDA_NODE_TP_BF16=1 (opt-in): a BF16 in_proj (MXFP4 checkpoint) takes the node
# path too: BF16 x gather, BF16 shard GEMM (K31_KDA_NODE_TP_BF16_GEMM: "auto" = the
# DEP split-K projection kernel up to 160 rows, K7 split 1 up to 256, cuBLAS above;
# "k7" = K7 split 1 up to 256, cuBLAS above; "mm" = cuBLAS), the same scatter.
BF16 = os.environ.get("K31_KDA_NODE_TP_BF16", "0") == "1"
BF16_GEMM = os.environ.get("K31_KDA_NODE_TP_BF16_GEMM", "auto")


def _unswizzle(sw, n, k):
    """Row-major [n, k // 32] E8M0 scales of a F8_128x4-swizzled flat scale tensor
    (mxfp8_utils.swizzle_mxfp8_scale inverted)."""
    mt, kt = (n + 127) // 128, (k + 127) // 128
    raw = sw.view(torch.uint8).reshape(mt, kt, 32, 4, 4).transpose(1, 3).contiguous()
    return raw.view(mt * 128, kt * 4)[:n, : k // 32]


def shard_rows(p, g, device):
    """TP1 rows of member g's shard ([q_g k_g v_g g_g | f_a | b_g], vLLM's TP-p layout
    before its pad)."""
    seg, bh = HEADS // p, BETA // p
    parts = [
        torch.arange(i * HEADS + g * seg, i * HEADS + (g + 1) * seg) for i in range(4)
    ]
    parts.append(torch.arange(4 * HEADS, 4 * HEADS + FA))
    parts.append(torch.arange(4 * HEADS + FA + g * bh, 4 * HEADS + FA + (g + 1) * bh))
    return torch.cat(parts).to(device)


def _splits(p) -> bool:
    """Whether p members split q / k / v / g and beta into whole 8-column fragments."""
    return p >= 2 and HEADS % (8 * p) == 0 and BETA % (8 * p) == 0


def _sharded_weights(linears) -> bool:
    """Every KDA in_proj is the K3.1 shape in MXFP8 on FlashInfer's CuTe DSL kernel
    (an [N, K] row-major E4M3 weight stored as its [K, N] transpose)."""
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutedslMxfp8LinearKernel,
    )

    for linear in linears:
        kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
        weight = getattr(linear, "weight", None)
        if not isinstance(kernel, FlashInferCutedslMxfp8LinearKernel):
            return False
        if weight is None or weight.dtype != torch.float8_e4m3fn:
            return False
        if tuple(weight.shape) != (H, OUT) or not weight.t().is_contiguous():
            return False
        if getattr(linear, "weight_scale", None) is None:
            return False
    return bool(linears)


def _bf16_weights(linears) -> bool:
    """Every KDA in_proj is the K3.1 shape as a row-major BF16 [N, K] weight."""
    return bool(linears) and all(
        getattr(lin, "weight", None) is not None
        and lin.weight.dtype == torch.bfloat16
        and tuple(lin.weight.shape) == (OUT, H)
        and lin.weight.is_contiguous()
        for lin in linears
    )


def _node_group():
    """(process group, member index, members) of this rank's node: every rank of the
    world on this host. Collective over the world (every rank creates every node's
    group, in the same order)."""
    from vllm.distributed.parallel_state import get_world_group

    world = get_world_group()
    hosts = [None] * world.world_size
    dist.all_gather_object(hosts, socket.gethostname(), group=world.cpu_group)
    nodes: dict = {}
    for r, h in enumerate(hosts):
        nodes.setdefault(h, []).append(world.ranks[r])
    mine = None
    for h, ranks in sorted(nodes.items(), key=lambda kv: kv[1][0]):
        g = dist.new_group(ranks)
        if h == socket.gethostname():
            mine = (g, ranks.index(dist.get_rank()), len(ranks))
    assert mine is not None
    return mine


class NodeTp:
    """The node group's mailboxes, every KDA layer's shard and the per-layer call sites
    (one per process)."""

    def __init__(self, group, member, p, linears, cap, device):
        import torch.distributed._symmetric_memory as symm_mem

        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            swizzle_mxfp8_scale,
        )

        from ..cutedsl.common import node_x
        from ..symm import peer_rendezvous

        self.group, self.member, self.p = group, member, p
        self.device, self.cap = device, cap
        self.shard_cols = node_x.shard_cols(self.p)  # 12448 at P = 4
        n = len(linears)
        self.slot = [i % 2 for i in range(n)]
        if n % 2:
            self.slot[-1] = 2
        self.x = node_x.NodeShardedInProj(
            self.group, device, self.p, self.member, cap=cap, slots=3 if n % 2 else 2
        )
        self.codes = torch.empty(self.p * cap, H, dtype=torch.uint8, device=device)
        self.scales: dict = {}
        self.runners: dict = {}
        # Shards: [n, 12544, 7168] E4M3 rows (12448 + zero pad to whole 128-row scale
        # tiles), swizzled E8M0 scales; BF16: [n, 12448, 7168] rows. Symmetric
        # memory: the pull path reads the peers' shards.
        rows = shard_rows(self.p, self.member, device)
        self.bf16 = linears[0].weight.dtype == torch.bfloat16
        self.dtype = torch.bfloat16 if self.bf16 else torch.uint8
        pad = 0 if self.bf16 else -self.shard_cols % 128
        self.padded = self.shard_cols + pad
        self.store = symm_mem.empty(
            (n, self.padded, H), dtype=self.dtype, device=device
        )
        self.handle = peer_rendezvous(self.store, self.group)
        self.shard_w, self.shard_s, self.full_s = [], [], []
        self.linears = list(linears)
        for i, linear in enumerate(linears):
            if self.bf16:
                st = self.store[i]
                st[: rows.numel()].copy_(linear.weight.index_select(0, rows))
                st[rows.numel() :].zero_()
                self.shard_w.append(st)
                continue
            # [N, K] E4M3 (the kernel stores the contiguous [N, K] transposed)
            w = linear.weight.t()
            assert w.shape == (OUT, H) and w.is_contiguous(), (w.shape, w.stride())
            st = self.store[i]
            st[: rows.numel()].copy_(w.view(torch.uint8).index_select(0, rows))
            st[rows.numel() :].zero_()
            raw = _unswizzle(linear.weight_scale, OUT, H)
            sg = torch.zeros(self.shard_cols, H // 32, dtype=torch.uint8, device=device)
            sg[: rows.numel()] = raw.index_select(0, rows)
            sw = swizzle_mxfp8_scale(sg, M=self.shard_cols, K=H).view(
                linear.weight_scale.dtype
            )
            # [K, 12448] column-major
            self.shard_w.append(st[: self.shard_cols].view(torch.float8_e4m3fn).t())
            self.shard_s.append(sw.contiguous())
            self.full_s.append(linear.weight_scale)
        torch.accelerator.synchronize(device)
        dist.barrier(group=self.group)
        self.peers = [
            self.handle.get_buffer(q, (n, self.padded, H), self.dtype)
            if q != self.member
            else self.store
            for q in range(self.p)
        ]
        self.pull_w = torch.empty((OUT, H), dtype=self.dtype, device=device)
        self.xg = self.gemms = None
        if self.bf16:  # BF16 gather target; per-layer shard GEMM engines (prepare)
            self.xg = torch.empty(self.p * cap, H, dtype=self.dtype, device=device)
            self.gemms = [None] * n
        # R2d (opt-in K31_MKDEP_R2D, runtime/r2d.py): the row-parallel o_proj's
        # reduce-scatter back to the row owners.
        self.rs = None
        from . import r2d

        if r2d.MODE != "0" and self.bf16:
            raise RuntimeError("K31_MKDEP_R2D needs the MXFP8 KDA in_proj")
        if r2d.MODE != "0":
            self.rs = node_x.NodeReduceScatter(
                self.group, device, self.p, self.member,
                cap=min(r2d.ROWS, cap), slots=3 if n % 2 else 2,
            )  # fmt: skip
        logger.info(
            "DEP decode KDA in_proj node-TP: node group of %d (member %d), %d KDA "
            "layers (%s), cap %d rows, shards %.1f GB",
            self.p,
            self.member,
            n,
            f"BF16, GEMM {BF16_GEMM}" if self.bf16 else "MXFP8",
            cap,
            self.store.numel() * self.store.element_size() / 1e9,
        )

    # ------------------------------------------------------------- the node path
    def _scales(self, s):
        """Zeroed swizzled scale buffer shaped like the stock quantizer's for P * s
        rows (padding rows stay 0)."""
        buf = self.scales.get(s)
        if buf is None:
            m = self.p * s
            buf = torch.zeros(
                ((m + 127) // 128) * 128 * (H // 32),
                dtype=torch.uint8,
                device=self.device,
            )
            self.scales[s] = buf
        return buf

    def _scale_dtype(self):
        """The scale dtype of the stock activation quantizer."""
        if not hasattr(self, "_sdt"):
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            x = torch.zeros(128, H, dtype=torch.bfloat16, device=self.device)
            self._sdt = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)[1].dtype
        return self._sdt

    def _shard_mm(self, codes, scales, i):
        from flashinfer.gemm import gemm_base as gb
        from flashinfer.utils import get_compute_capability

        m = codes.shape[0]
        b, bs = self.shard_w[i], self.shard_s[i]
        out = torch.empty(
            (m, self.shard_cols), device=self.device, dtype=torch.bfloat16
        )
        ws = gb._get_stream_cache_buf(
            "mm_mxfp8_workspace", gb.DEFAULT_WORKSPACE_SIZE, self.device
        )
        sc = scales.view(self._scale_dtype())
        inputs = [codes, b, sc, bs, torch.bfloat16, out, ws]
        hit = self.runners.get(m, 0)
        if hit == 0:
            tactic = next(t for hi, t in SHARD_TACTICS if m <= hi)
            hit = None
            major, minor = get_compute_capability(self.device)
            for r in gb._cute_dsl_mxfp8_runners(
                major, minor, True, torch.bfloat16, inputs
            ):
                try:
                    if tactic in list(r.get_valid_tactics(inputs, None)):
                        hit = (r, tactic)
                        break
                except Exception:  # noqa: BLE001
                    continue
            self.runners[m] = hit
            logger.info(
                "DEP decode KDA in_proj node-TP shard GEMM rows %d: tactic %s %s",
                m,
                tactic,
                "used" if hit else "not valid, default",
            )
        if hit is None:
            from vllm.utils import flashinfer as vllm_flashinfer

            return vllm_flashinfer.mm_mxfp8(
                codes, b, sc, bs, out_dtype=torch.bfloat16, backend="cute-dsl"
            )
        hit[0](inputs=inputs, tactic=hit[1])
        return out

    def prepare_bf16(self, sizes):
        """BF16 shard GEMM engines per layer for the node rows P * S of `sizes`
        (rows without one run cuBLAS)."""
        from ..cutedsl.gemm import k7
        from ..cutedsl.gemm.projection import PreparedProjection
        from .dep import DEP_PROJECTION, _bins

        rows = sorted({self.p * s for s in sizes})
        policies, tactics = {}, {}
        for m in rows:
            if BF16_GEMM == "auto" and m <= 160:
                policies[m] = _bins(DEP_PROJECTION, m)
            elif BF16_GEMM in ("auto", "k7") and m <= 256:
                tactics[m] = k7.bf_tactic(m, 1)
        for i, w in enumerate(self.shard_w):
            if policies or tactics:
                self.gemms[i] = PreparedProjection(
                    w, policies, k7_tactics=tactics
                ).prepare()
        logger.info(
            "DEP decode KDA in_proj node-TP BF16 shard GEMM (%s): projection kernel "
            "at rows %s, K7 split 1 at %s, cuBLAS at the rest",
            BF16_GEMM,
            sorted(policies),
            sorted(tactics),
        )

    def _shard_mm_bf16(self, xg, i):
        m = xg.shape[0]
        out = torch.empty((m, self.shard_cols), device=self.device, dtype=self.dtype)
        gemm = self.gemms[i]
        if gemm is not None and m in gemm.kernels:
            return gemm.run(xg, out)
        return torch.mm(xg, self.shard_w[i].t(), out=out)

    def project(self, i, x, out):
        """KDA layer ordinal i's TP1-layout projection [S, 49376] of this member's
        normalized rows x [S, 7168]."""
        s = x.shape[0]
        assert s <= self.cap, (s, self.cap)
        if not x.is_contiguous():
            x = x.contiguous()
        slot = self.slot[i]
        if self.bf16:
            xg = self.x.all_gather(slot, x, self.xg[: self.p * s])
            return self.x.scatter(slot, self._shard_mm_bf16(xg, i), s, out)
        codes, scales = self.codes[: self.p * s], self._scales(s)
        self.x.all_gather_quant(slot, x, codes, scales)
        y = self._shard_mm(codes.view(torch.float8_e4m3fn), scales, i)
        return self.x.scatter(slot, y, s, out)

    def gather_project(self, i, x):
        """R2d: this member's shard [P*S, 12448] of every node row's projection (owner
        order; no scatter back)."""
        s = x.shape[0]
        assert s <= self.cap, (s, self.cap)
        if not x.is_contiguous():
            x = x.contiguous()
        codes, scales = self.codes[: self.p * s], self._scales(s)
        self.x.all_gather_quant(self.slot[i], x, codes, scales)
        return self._shard_mm(codes.view(torch.float8_e4m3fn), scales, i)

    # ------------------------------------------------------------- the pull path
    def pull_project(self, i, x):
        """The stock projection of x [M, 7168] on the TP1 weight re-assembled from the
        node's static shards."""
        w, seg, bh = self.pull_w, HEADS // self.p, BETA // self.p
        for q in range(self.p):
            src = self.peers[q][i]
            for k in range(4):
                w[k * HEADS + q * seg : k * HEADS + (q + 1) * seg].copy_(
                    src[k * seg : (k + 1) * seg]
                )
            w[4 * HEADS + FA + q * bh : 4 * HEADS + FA + (q + 1) * bh].copy_(
                src[4 * seg + FA : 4 * seg + FA + bh]
            )
        w[4 * HEADS : 4 * HEADS + FA].copy_(self.store[i][4 * seg : 4 * seg + FA])
        if self.bf16:  # the stock BF16 linear's GEMM on the re-assembled weight
            return self.method._gemm_impl(self.linears[i], x, w, None)
        # dep_decode: the engine table the DEP decode build gives its MXFP8 linears
        # (cutedsl.gemm.k7.MX_TABLE), as for the unsharded in_proj.
        layer = SimpleNamespace(
            weight=w.view(torch.float8_e4m3fn).t(),
            weight_scale=self.full_s[i],
            output_size_per_partition=OUT,
            params_dtype=torch.bfloat16,
            dep_decode=True,
        )
        return self.kernel.apply_weights(layer=layer, x=x, bias=None)

    # ------------------------------------------------------------- build checks
    @torch.no_grad()
    def warm(self, sizes):
        """Collective: one eager call per row count the graphs will capture, so every
        lazily compiled kernel (the shard GEMM's tactic runner) and every zeroed scale
        buffer exists before capture."""
        x = torch.zeros(
            max(sizes, default=1), H, dtype=torch.bfloat16, device=self.device
        )
        out = torch.empty(
            max(sizes, default=1), OUT, dtype=torch.bfloat16, device=self.device
        )
        for s in sizes:
            self.project(0, x[:s], out[:s])
            torch.accelerator.synchronize(self.device)
            dist.barrier(group=self.group)
        logger.info(
            "DEP decode KDA in_proj node-TP: warmed %d row counts (%s..%s)",
            len(sizes),
            sizes[0] if sizes else None,
            sizes[-1] if sizes else None,
        )

    @torch.no_grad()
    def check(self, i, linear):
        """Collective: node path == the stock TP1 linear bitwise on random rows at a
        few S (eager); raises on any difference."""
        gen = torch.Generator(device=self.device)
        bad = []
        # Row counts where the DEP decode's TP1 linear is the stock CuTe DSL GEMM (the
        # k7.MX_TABLE engines send 121+ rows of this shape to cuBLASLt, within 1 BF16
        # ulp of it); +-0 differences are allowed (the scatter stores no -0.0).
        for s in sorted({6, min(54, self.cap), min(96, self.cap)}):
            gen.manual_seed(1000 * s + self.member)
            x = (torch.randn(s, H, generator=gen, device=self.device) * 0.5).to(
                torch.bfloat16
            )
            ref = linear.quant_method.apply(linear, x)
            got = self.project(
                i, x, torch.empty(s, OUT, dtype=torch.bfloat16, device=self.device)
            )
            torch.accelerator.synchronize(self.device)
            dist.barrier(group=self.group)
            nz = (ref.view(torch.int16) != got.view(torch.int16)) & ~(
                (ref == 0) & (got == 0)
            )
            if int(nz.sum()):
                d = (got.float() - ref.float()).abs().max() / ref.float().abs().max()
                bad.append((s, int(nz.sum()), float(d)))
        # BF16: a different GEMM kernel keeps each element's K order but not
        # necessarily its bits (same math); only a gross difference fails.
        fail = [b for b in bad if not self.bf16 or not b[2] <= 2**-6]
        flag = torch.tensor([len(fail)], device=self.device)
        dist.all_reduce(flag, group=self.group)
        logger.info(
            "DEP decode KDA in_proj node-TP check (layer ordinal %d, S <= %d): %s",
            i,
            min(96, self.cap),
            "bitwise on every member"
            if not bad
            else f"differences (S, elements, max |d| / max |ref|) {bad}",
        )
        if int(flag):
            raise RuntimeError(
                f"DEP decode KDA in_proj node-TP projection differs from TP1: {bad}"
            )


_NODE: list = []


def node_tp():
    """This process's NodeTp, or None (the TP1 projection)."""
    return _NODE[0] if _NODE else None


def build(runtime):
    """The process's NodeTp for the DEP decode build `runtime` (a SpecializedDecode),
    or None where the scope (module docstring) does not hold. Collective over the
    world when it does; call before the KDA providers are built."""
    if _NODE:
        return _NODE[0]
    from vllm.config import get_current_vllm_config
    from vllm.k31_served_defaults import pd_role

    from .providers import attention_kind

    kdas = [d for d in runtime.layers if attention_kind(d.self_attn) == "kda"]
    linears = [d.self_attn.in_proj_qkvgfab for d in kdas]
    config = get_current_vllm_config()
    if pd_role(config) != "decode" or not (
        _sharded_weights(linears) or (BF16 and _bf16_weights(linears))
    ):
        return None
    per_rank = any(os.environ.get(k, "0") not in ("", "0") for k in _PER_RANK_STEPS)
    if per_rank or config.parallel_config.use_ubatching:
        logger.info(
            "DEP decode KDA in_proj stays TP1: per-rank DP steps (%s) or micro-batches",
            " / ".join(_PER_RANK_STEPS),
        )
        return None
    group, member, p = _node_group()
    if not _splits(p):
        logger.info("DEP decode KDA in_proj stays TP1: %d DP rank(s) on this node", p)
        return None
    cap = max(1, max(runtime.wide, default=0))
    node = NodeTp(group, member, p, linears, cap, runtime.device)
    node.method = linears[0].quant_method
    node.kernel = getattr(node.method, "kernel", None)
    sizes = set(runtime.wide)
    sizes |= set(config.compilation_config.cudagraph_capture_sizes or ())
    sizes = sorted(b for b in sizes if 0 < b <= cap)
    if node.bf16:
        node.prepare_bf16(sizes)
    for i, d in enumerate(kdas):
        d.self_attn._node_tp_site = i
        d.self_attn._k31_mkdep_site = i  # name (R2d / KFREE hooks)
    node.check(0, linears[0])
    # The stock forward's PIECEWISE graphs also take the node path at <= cap rows.
    node.warm(sizes)
    _NODE.append(node)
    return node


def site_of(attention):
    return getattr(attention, "_node_tp_site", None)


class NodeTp4Projection:
    """DepKda's input projection: the node path at every DEP row count."""

    def __init__(self, node, site):
        self.node, self.site = node, site

    def run(self, x, out):
        return self.node.project(self.site, x, out)


# ------------------------------------------------------- the stock forward's in_proj
def _in_proj(x: torch.Tensor, site: int) -> torch.Tensor:
    node = _NODE[0]
    x2 = x.reshape(-1, H)
    m = x2.shape[0]
    if torch.cuda.is_current_stream_capturing() and 0 < m <= node.cap:
        out = torch.empty((m, OUT), dtype=torch.bfloat16, device=x.device)
        return node.project(site, x2, out)
    return node.pull_project(site, x2)


def _in_proj_fake(x: torch.Tensor, site: int) -> torch.Tensor:
    return x.new_empty((x.reshape(-1, H).shape[0], OUT))


_OP: list = []


def _register_op():
    if _OP:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        "kimi_k3_node_tp_in_proj", _in_proj, mutates_args=[], fake_impl=_in_proj_fake
    )
    _OP.append(True)


class _NodeShardedMethod:
    """quant_method stand-in for a freed in_proj_qkvgfab: apply() ->
    torch.ops.vllm.kimi_k3_node_tp_in_proj."""

    def __init__(self, orig, site):
        self.site = site
        self.kernel = getattr(orig, "kernel", None)

    def apply(self, layer, x, bias=None):
        assert bias is None
        out = torch.ops.vllm.kimi_k3_node_tp_in_proj(x, self.site)
        return out.view(*x.shape[:-1], OUT)


@torch.no_grad()
def free_full_weights(runtime):
    """Drop every KDA in_proj_qkvgfab weight (the node shards replace it) and route the
    stock forward's in_proj through kimi_k3_node_tp_in_proj. Called after every DEP
    provider is built."""
    from torch.nn import Parameter

    from .providers import attention_kind

    node = _NODE[0]
    _register_op()
    before = torch.cuda.mem_get_info(runtime.device)[0]
    freed = 0
    for d in runtime.layers:
        attention = d.self_attn
        if attention_kind(attention) != "kda":
            continue
        linear = attention.in_proj_qkvgfab
        site = site_of(attention)
        freed += linear.weight.numel() * linear.weight.element_size()
        meta = torch.empty(
            linear.weight.shape, dtype=linear.weight.dtype, device="meta"
        )
        linear.weight = Parameter(meta, requires_grad=False)
        linear.quant_method = _NodeShardedMethod(linear.quant_method, site)
        # The projection overlap path reads the full weight.
        attention._projection_overlap_max_tokens = 0
    import gc

    gc.collect()
    torch.accelerator.empty_cache()
    # With --enable-cumem-allocator the freed segments go back to the driver when the
    # weights pool's context exits (CuMemAllocator.use_memory_pool trims it then).
    # The live pool is never trimmed here: later allocations in the same context would
    # reuse the released segments.
    after = torch.cuda.mem_get_info(runtime.device)[0]
    logger.info(
        "DEP decode KDA in_proj node-TP: freed %.2f GB of in_proj weights (device "
        "free %.2f -> %.2f GB; shards %.2f GB, pull buffer %.2f GB)",
        freed / 1e9,
        before / 1e9,
        after / 1e9,
        node.store.numel() * node.store.element_size() / 1e9,
        node.pull_w.numel() * node.pull_w.element_size() / 1e9,
    )
