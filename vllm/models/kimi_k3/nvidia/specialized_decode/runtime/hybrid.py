# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode of the hybrid decomposition: attention (KDA, DSA) and
its BF16 linears TP-sharded over a TP group of G GPUs (with decode context
parallel G over the same ranks), and the routed experts expert-parallel over all
EP = G x DP GPUs (`-tp G -dp N --enable-expert-parallel` [`-dcp G`] with
MegaMoE; e.g. DCP8 x EP32 = -tp 8 -dcp 8 -dp 4).

Stock serves this deployment with sequence parallelism: the residual stream is
sharded over the TP ranks, every attention all-gathers its rows and reduce-scatters
the o-projection, and the MoE runs on the rank's 1/G row shard with the shared
expert replicated.

The hybrid step keeps every row on every TP rank instead (the TP8 decode's
layout) for attention, and runs the MLPs exactly as stock does:

  AttnRes            stock, on the group's rows (as the TP8 wide step)
  attention          the TP-G specialized input projection and core (KDA, DSA; the
                     wide-step providers of `providers.Attention`), the stock
                     o_proj partial, one all-reduce
  MoE                the stock SP MoE module on this rank's row shard (stock
                     `sp_shard`, zero padding marked as padding for MegaMoE),
                     all-gathered back to the group rows
  dense MLP          the stock (replicated) dense MLP on all rows

Precision is the stock layer's at every stage (BF16 GEMMs with FP32 accumulation,
BF16 all-reduces); only the attention's summation order differs.
"""

import os
from types import SimpleNamespace
from typing import Any

from vllm.distributed import tensor_model_parallel_all_reduce as all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.models.common.ops.sequence_parallel import sp_padding_mask, sp_shard

from ..cutedsl.dsa.prepared import PreparedDsa
from ..cutedsl.gemm.decode import DecodeProjection
from .dep import mxfp8_linear, output_rows


class MxProjection:
    """NVFP4 checkpoint: an MXFP8 TP linear (KDA input projection,
    o_proj) runs the stock layer's MXFP8 GEMM (its dynamic MXFP8 activation
    quantization and kernel) at every batch, as the DEP runtime does; for a
    row-parallel o_proj this is the partial GEMM (the hybrid step all-reduces)."""

    def __init__(self, linear):
        self.mx, self.weight, self.rows = linear, None, output_rows(linear)

    def run(self, x, out):
        return self.mx.quant_method.apply(self.mx, x)

    def engine(self, rows):
        return "mxfp8"


from ..cutedsl.kda.prepared import PreparedKda
from .providers import (
    Attention,
    attention_kind,
    dcp_box,
    dsa_scratch,
    pack_dsa_projection,
    projection_policies,
    scratch,
)

# The attention kinds the hybrid step specializes (K3 MLA layers run stock).
HYBRID_KINDS = ("dsa", "kda")


class NoPrefetch:
    """The hybrid step prefetches nothing (`Attention.run_core` forks)."""

    def fork(self, *args):
        pass

    def join(self):
        pass


class HybridAttention(Attention):
    """One KDA / DSA layer's attention in a hybrid step: the TP-G specialized
    input projection and core of `Attention` (its wide-step path), then the
    stock o_proj partial and one TP all-reduce."""

    output: DecodeProjection  # type: ignore[assignment]

    def __init__(self, decoder, runtime):  # noqa: D107 (no super().__init__)
        attention, tp = decoder.self_attn, runtime.tp
        self.kind = kind = attention_kind(attention)
        assert kind in HYBRID_KINDS, kind
        if kind == "dsa":
            weight = pack_dsa_projection(attention)
        else:
            weight = attention.in_proj_qkvgfab.weight
        mx_in = kind != "dsa" and mxfp8_linear(attention.in_proj_qkvgfab)
        pitch = output_rows(attention.in_proj_qkvgfab) if mx_in else weight.shape[0]
        self.wide = batches = tuple(runtime.wide_batches(kind))
        if mx_in:
            self.projection = MxProjection(attention.in_proj_qkvgfab)
        else:
            policies = projection_policies(tp, pitch, batches)
            self.projection = DecodeProjection(weight, batches, policies)
        self.core: Any
        if kind == "dsa":
            pitches = {b: pitch for b in batches}
            rows = dsa_scratch(runtime, max(batches))
            policy: dict[str, Any] = dict(queries=runtime.queries)
            policy.update(kernels=runtime.fi_kernels or None)
            policy.update(prims_ts_rows=runtime.prims_ts_rows or None)
            if runtime.dcp > 1:
                from ..cutedsl.dsa.prepared import dsa_on_flashinfer

                heads = attention.num_local_heads
                box = dcp_box(
                    runtime, heads, dsa=True, flashinfer=dsa_on_flashinfer(attention)
                )
                policy.update(dcp=box, parity=runtime.dsa_layers % 2)
            runtime.dsa_layers += 1
            self.core = PreparedDsa(attention, pitches, rows, **policy)
        else:
            from vllm.model_executor.layers.mamba.mamba_utils import (
                is_conv_state_dim_first,
            )

            q = runtime.q  # hybrid steps verify (B requests x q tokens)
            verify = {(b // q, q): (pitch, int(tp == 8)) for b in batches}
            self.core = PreparedKda(attention, verify, is_conv_state_dim_first())
        cap = max(batches)
        projected = scratch(runtime, kind + ".projected", (cap, pitch))
        local = scratch(
            runtime, "attention.local", (runtime.attention_rows, 12288 // tp)
        )
        self.prefetch, self.layer = NoPrefetch(), decoder
        self.storage = {b: (projected[:b], local[:b]) for b in batches}
        # o_proj (the SP deployment's: no reduction): warp split-K up to 16 rows,
        # cuBLAS past it (the stock GEMM).
        if mxfp8_linear(attention.o_proj):
            self.output = MxProjection(attention.o_proj)
            self.output_rows = self.output.rows
        else:
            self.output = DecodeProjection(attention.o_proj.weight, batches, {})
            self.output_rows = attention.o_proj.weight.shape[0]

    def run_wide(self, x, caches, metadata, slot_mapping, q):
        """The all-reduced attention output of the normalized group rows `x`."""
        projected, local = self.storage[x.shape[0]]
        projected = self.projection.run(x, projected)
        self.run_core(projected, local, caches, metadata, slot_mapping, q)
        out = x.new_empty((x.shape[0], self.output_rows))
        return all_reduce(self.output.run(local, out))


def run_dense(mlp, x):
    """The dense MLP on all rows: the stock replicated weights give every rank the
    whole output (all-reduced only if stock loaded them TP-sharded)."""
    gate_up, _ = mlp.gate_up_proj(x)
    out, _ = mlp.down_proj(mlp.act_fn(gate_up))
    return all_reduce(out) if mlp.shard_sequence_parallel else out


def run_stock_moe(module, x):
    """A MoE layer the hybrid step does not specialize: the stock SP sequence on
    this rank's shard, all-gathered back to the group rows."""
    from vllm.models.common.ops.sequence_parallel import sp_all_gather

    return sp_all_gather(module(sp_shard(x)))[: x.shape[0]]


# Hybrid-step MoE with the shared expert TP-sharded over the group (on by default; =0 turns one off):
#   VLLM_K31_HYB_TPMOE=1        TpSharedMoe: one TP all-reduce replaces the stock all-gather
#   VLLM_K31_HYB_TPMOE_SIDE=1   the shared partial on a side stream
#   VLLM_K31_HYB_TPMOE_SK=1     the shard's router and latent down on the split-K core
#   VLLM_K31_HYB_TPMOE_MX=1     MXFP8 slices of an MXFP8 (NVFP4 checkpoint) shared expert
#   VLLM_K31_HYB_TPMOE_CHECK=N  compare the first N eager calls with the stock MoE (debug)
_TPMOE = os.environ.get("VLLM_K31_HYB_TPMOE", "1") == "1"
_TPMOE_CHECK = int(os.environ.get("VLLM_K31_HYB_TPMOE_CHECK", "0") or 0)
_TPMOE_SIDE = os.environ.get("VLLM_K31_HYB_TPMOE_SIDE", "1") == "1"
_TPMOE_SK = os.environ.get("VLLM_K31_HYB_TPMOE_SK", "1") == "1"
_SIDE = []
# Opt-in: K31_HYB_SIDE_PRIO=<p> gives the shared-expert side stream priority p
# (negative = higher), so its work takes freed SMs before MegaMoE does.
_SIDE_PRIO = os.environ.get("K31_HYB_SIDE_PRIO")
_PRE = []
# Both on by default (=0 turns one off; bitwise-identical outputs either way):
#   VLLM_K31_HYB_NOPAD=1    group rows not a multiple of tp: the TpSharedMoe layers'
#                           AttnRes writes into one zero-padded buffer per step instead
#                           of a per-layer pad copy between AttnRes and the router
#   VLLM_K31_HYB_DSTREAM=1  (any non-zero value) the shard's latent down projection runs
#                           on its own stream, forked right after the router launch,
#                           beside the top-k -> pre-dispatch chain instead of after it
_NOPAD = os.environ.get("VLLM_K31_HYB_NOPAD", "1") == "1"
_DSTREAM = os.environ.get("VLLM_K31_HYB_DSTREAM", "1") not in ("", "0")
# VLLM_K31_HYB_FOLD (default on, =0 off): fold the replicated latent down/up projections
# over the TP group (runtime/fold.py); needs a MegaMoE with the folded dispatch and
# combine (`experts.k31_fold_enabled` / `k31_fold_forward`), else the unfolded path.
_FOLD = os.environ.get("VLLM_K31_HYB_FOLD", "1") == "1"
# Token tile of the folded down projection's split-K kernel (more tiles = more CTAs
# over the 448-row weight slice; the per-element K order does not depend on it).
_FOLD_NTILE = int(os.environ.get("VLLM_K31_HYB_FOLD_NTILE", "32") or 32)
# The folded RMSNorm reads MegaMoE's tagged row sums of squares directly when the
# experts expose them (`experts.k31_fold_sumsq_tags`; VLLM_K31_HYB_FOLD_TAGS=0 uses the
# returned sums instead). Summing the tp partials with an all-reduce is a slow
# fallback kept for correctness.
_FOLD_TAGS = os.environ.get("VLLM_K31_HYB_FOLD_TAGS", "1") == "1"
# K31_PX=1: fold launches skip the pre-stream pre-dispatch; fold_forward pre-dispatches and stages them
# with one kernel on the main stream after the latent down projection (k31_fold)
_PX = os.environ.get("K31_PX", "2") == "1"
# K31_PX=2 (default; =0 off): the routing part of that kernel on the pre stream right after top-k, the staging
# part on the down projection's stream right after it (fold launches); fold_forward neither pre-dispatches nor
# stages. Launches fall back to the pre-dispatch path when the DeepGEMM header lacks the staged launch.
_PXS = os.environ.get("K31_PX", "2") == "2"
_FOLD_LOGGED: list[bool] = []
_DOWN = []


def _down_stream():
    import torch

    if not _DOWN:
        _DOWN.append(torch.cuda.Stream())
    return _DOWN[0]


def _post_attn_norm_into(layer, hidden, residual, prefix_sum, buf):
    """`layer._post_attn_norm` with the AttnRes output written into `buf`'s first
    rows (native kernel only; any other case runs the stock call)."""
    import torch

    from vllm.platforms import current_platform

    if not getattr(layer, "use_attn_res", False) or prefix_sum is None:
        return layer._post_attn_norm(hidden, residual, prefix_sum)
    if layer.is_block_write_layer:
        prefix, delta = hidden, None
    else:
        prefix, delta = prefix_sum, hidden
    blocks = layer.prev_valid_blocks + layer.is_block_write_layer
    rows, size = prefix.shape
    if not (
        size == 7168
        and buf.shape[1] == size
        and buf.shape[0] >= rows
        and buf.dtype == prefix.dtype
        and prefix.stride(-1) == 1
        and prefix.stride(0) == size
        and (delta is None or (delta.stride(-1) == 1 and delta.stride(0) == size))
        and residual.stride(-1) == 1
        and 0 <= blocks <= 8
        and blocks <= residual.shape[1]
        and current_platform.is_device_capability_family(100)
        and hasattr(torch.ops._C, "kimi_k3_attn_res")
    ):
        return layer._post_attn_norm(hidden, residual, prefix_sum)
    out = buf[:rows]
    torch.ops._C.kimi_k3_attn_res(
        prefix,
        delta,
        residual,
        layer.mlp_res_norm.weight,
        layer.mlp_res_proj.weight.squeeze(0),
        layer.post_attention_layernorm.weight,
        out,
        blocks,
        -1,
        layer.mlp_res_norm.variance_epsilon,
        layer.post_attention_layernorm.variance_epsilon,
    )
    return out, prefix if layer.is_block_write_layer else prefix_sum, residual


def _side_stream():
    import torch

    if not _SIDE:
        _SIDE.append(
            torch.cuda.Stream(priority=int(_SIDE_PRIO))
            if _SIDE_PRIO is not None
            else torch.cuda.Stream()
        )
    return _SIDE[0]


def _pre_stream():
    """Pre-dispatch (M1): one stream for the early MegaMoE dispatch
    of every hybrid MoE layer, at the device's highest priority (its one CTA should take the
    first SM freed by the GEMMs it overlaps)."""
    import torch

    if not _PRE:
        _PRE.append(torch.cuda.Stream(priority=-100))
    return _PRE[0]


def _unswizzle_mxfp8_scale(flat, n, kc):
    """The [n, kc] UE8M0 block scales of a 128x4-swizzled scale buffer (FlashInfer /
    vLLM `swizzle_mxfp8_scale` layout: rows padded to 128, scale columns to 4)."""
    import torch

    kp = (kc + 3) // 4 * 4
    r = torch.arange(n, device=flat.device).view(-1, 1)
    c = torch.arange(kc, device=flat.device).view(1, -1)
    off = (
        (c % 4)
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (r // 128) * (128 * kp)
    )
    return flat.reshape(-1)[off.reshape(-1)].view(n, kc)


class MxShard:
    """A row and/or K-column slice of a stock
    MXFP8 linear as its own MXFP8 linear, run by the stock layer's kernel class (the
    same E4M3 codes and UE8M0 block scales, re-laid out for the slice; K slices on
    32-element block boundaries, so the activation's block quantization of the slice
    equals the slice of the full quantization)."""

    def __init__(self, linear, rows=None, cols=None):
        import torch
        from torch import nn

        from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
            Mxfp8LinearLayerConfig,
        )

        kernel = linear.quant_method.kernel
        n, k = output_rows(linear), linear.input_size_per_partition
        w = linear.weight
        w_nk = w if tuple(w.shape) == (n, k) else w.t()
        assert tuple(w_nk.shape) == (n, k) and w_nk.dtype == torch.float8_e4m3fn
        s2d = _unswizzle_mxfp8_scale(
            linear.weight_scale.data.view(torch.uint8), n, k // 32
        )
        if rows is not None:
            w_nk, s2d = w_nk[rows], s2d[rows]
        if cols is not None:
            assert cols.start % 32 == 0 and cols.stop % 32 == 0
            w_nk = w_nk[:, cols]
            s2d = s2d[:, cols.start // 32 : cols.stop // 32]
        layer = nn.Module()
        layer.weight = nn.Parameter(w_nk.contiguous(), requires_grad=False)
        layer.weight_scale = nn.Parameter(s2d.contiguous(), requires_grad=False)
        layer.params_dtype = linear.params_dtype
        # The MXFP8 kernels' apply_weights read the unpadded N from the layer.
        layer.output_size_per_partition = w_nk.shape[0]
        self.n, self.k = layer.weight.shape
        self.kernel = type(kernel)(
            Mxfp8LinearLayerConfig(weight_shape=(self.n, self.k))
        )
        self.kernel.process_weights_after_loading(layer)
        self.layer = layer

    def __call__(self, x):
        return self.kernel.apply_weights(self.layer, x)


class TpSharedMoe:
    """A hybrid-step MoE layer with the shared expert TP-sharded over the group.

    Every TP rank already holds all group rows after the attention all-reduce, so
    the shared expert needs no gather: each rank computes its 1/G intermediate slice
    for all rows (gate/up row slices and a down column slice of the stock replicated
    weights, as views) and gets a partial of the full shared output. The routed path
    runs as stock on this rank's row shard (router, latent down, MegaMoE, latent norm,
    up-projection accumulated into the partial's own rows). One TP all-reduce then
    sums the partials and places every shard's routed output, replacing the stock
    all-gather. Precision: BF16 GEMMs with FP32 accumulation; the shared expert's
    down projection is summed over the G partials by the all-reduce (the stock
    `VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT` arithmetic)."""

    def __init__(self, moe, tp, rank, shards=()):
        from ..cutedsl.moe.ep.layer import pack_front

        se = moe.shared_experts
        self.mx = mxfp8_linear(se.gate_up_proj) and mxfp8_linear(se.down_proj)
        if self.mx:
            # MXFP8 shared expert (NVFP4 checkpoint): this rank's [gate | up] row
            # slice and down K-column slice as their own MXFP8 linears (copies of the
            # slices, ~1/G of the shared weights; the stock replicated weights stay).
            import torch

            inter = output_rows(se.gate_up_proj) // 2
            part = inter // tp
            lo, hi = rank * part, (rank + 1) * part
            dev = se.gate_up_proj.weight.device
            rows = torch.cat(
                [torch.arange(lo, hi), torch.arange(inter + lo, inter + hi)]
            ).to(dev)
            self.mx_gate_up = MxShard(se.gate_up_proj, rows=rows)
            self.mx_down = MxShard(se.down_proj, cols=slice(lo, hi))
            self.gate = self.up = self.down = None
        else:
            # Pack [shared gate_up | latent down] now (as DepMoe would later): the views
            # below then share that storage, so a later pack_front neither copies the
            # weights again nor moves them (it returns the same packed tensor).
            pack_front(moe)
            gate_up, down = se.gate_up_proj.weight, se.down_proj.weight
            inter = gate_up.shape[0] // 2
            part = inter // tp
            lo, hi = rank * part, (rank + 1) * part
            self.gate = gate_up[lo:hi]
            self.up = gate_up[inter + lo : inter + hi]
            self.down = down[:, lo:hi]
        self.act, self.moe, self.tp, self.rank = se.act_fn, moe, tp, rank
        self.calls = 0
        self.sk_router = self.sk_down = None
        if _TPMOE_SK:
            # The shard's router and latent down projection on the split-K core the
            # DEP EpMoeLayer uses (FP32 accumulation, split-K reduced in FP32; FP32
            # router logits), over the stock weights (no copy). Shards past the
            # 128-token tile run the stock cuBLAS pair.
            import torch

            from ..cutedsl.gemm.projection import PreparedProjection
            from ..cutedsl.moe.ep.layer import front_tactic

            rows = sorted({s for s in shards if 0 < s <= 128})
            gate, down = moe.gate.weight, moe.routed_expert_down_proj.weight
            if rows and gate.dtype == down.dtype == torch.bfloat16:
                router = {s: front_tactic(s, split=4 if s <= 32 else 2) for s in rows}
                latent = {s: front_tactic(s, split=2) for s in rows}
                self.sk_router = PreparedProjection(
                    gate, router, output_dtype=torch.float32
                ).prepare()
                self.sk_down = PreparedProjection(down, latent).prepare()
                self.ptrs = (gate.data_ptr(), down.data_ptr())
        # Pre-dispatch (K31_M1, on by default here; NVFP4 MegaMoE built with pre-dispatch): routing staging and
        # the MegaMoE dispatch head on a third stream right after the shard's top-k (as
        # DepMoeMx does), overlapping the latent down projection. Same math: only the slot a
        # token takes inside its expert's list changes (as any order of the kernel's atomics).
        enabled = getattr(moe.experts, "k31_m1_enabled", None)
        self.m1 = bool(self.sk_down is not None and enabled is not None and enabled())
        if self.m1:
            import torch

            self.pre_events = [torch.cuda.Event() for _ in range(2)]
        self.fold = self._fold_init(shards) if _FOLD else None

    def _fold_init(self, shards):
        """This rank's latent slice views and split-K slice kernel for the folded
        path (one tactic per group size), or None when a piece is missing."""
        import torch

        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        from ..cutedsl.gemm.projection import PreparedProjection

        moe, tp = self.moe, self.tp
        enabled = getattr(moe.experts, "k31_fold_enabled", None)
        down, norm = moe.routed_expert_down_proj, moe.routed_expert_norm
        up = moe.routed_expert_up_proj
        latent = down.weight.shape[0]
        part = latent // tp
        if not (
            self.sk_down is not None
            and enabled is not None
            and enabled(tp)
            and norm is not None
            and isinstance(up.quant_method, UnquantizedLinearMethod)
            and up.weight.dtype == torch.bfloat16
            and latent % tp == 0
            and part % 64 == 0
        ):
            print("VLLM_K31_HYB_FOLD: folded path unavailable, stock", flush=True)
            return None
        sizes = sorted({tp * s for s in shards if s > 0})
        lo, hi = self.rank * part, (self.rank + 1) * part
        # The own-row down projection's split (2) and 64-row weight tiles, so each
        # output element sums the same K halves in the same order (bitwise equal).
        policies = {}
        for g in sizes:
            n = min(_FOLD_NTILE, 128, 1 << max(3, (g - 1).bit_length()))
            policies[g] = (64, n, 2, min(8, (200 * 1024) // ((64 + n) * 256)))
        tags = getattr(moe.experts, "k31_fold_sumsq_tags", None)
        sumsq_ok = getattr(moe.experts, "k31_fold_sumsq_ok", None)
        fold = SimpleNamespace(
            tags=tags() if _FOLD_TAGS and tags is not None else None,
            part=part,
            hidden=latent,
            eps=norm.variance_epsilon,
            gamma=norm.weight[lo:hi],
            up=up.weight[:, lo:hi],
            down=PreparedProjection(down.weight[lo:hi], policies).prepare(),
            # Without the kernel's row sums the fold is slower than the replicated
            # path (the tp all-reduce of the partials), so such chunks stay stock.
            chunks={
                g // tp
                for g in sizes
                if enabled(tp, g // tp) and (sumsq_ok is None or sumsq_ok(g // tp))
            },
        )
        if not _FOLD_LOGGED:
            _FOLD_LOGGED.append(True)
            print(
                f"VLLM_K31_HYB_FOLD on: rank {self.rank}, folded chunks "
                f"{sorted(fold.chunks)}, tags {fold.tags is not None}",
                flush=True,
            )
        return fold

    def run(self, x, padded=None):
        import torch

        rows, tp = x.shape[0], self.tp
        pad = (-rows) % tp
        if pad:
            if padded is not None and padded.shape[0] == rows + pad:
                # x is padded[:rows]; its padding rows are zero (HybridStep.run)
                x = padded
            else:
                x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        chunk = x.shape[0] // tp
        own = slice(self.rank * chunk, (self.rank + 1) * chunk)
        moe = self.moe
        side = _side_stream() if _TPMOE_SIDE else None
        if side is None:
            out = self.shared(x)
        elif self.mx:
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                out = self.shared(x)
                out.record_stream(main)
        else:
            # The shared partial (all rows) on a side stream beside the router and
            # latent down projection of this rank's rows; joined before the up
            # projection accumulates into it.
            out = x.new_empty((x.shape[0], x.shape[1]))
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                self.shared(x, out)
        xs = x[own]
        if self.sk_down is not None and self.ptrs != (
            moe.gate.weight.data_ptr(),
            moe.routed_expert_down_proj.weight.data_ptr(),
        ):
            # The weights moved after the maps were built (e.g. a later
            # pack_front): serve this layer with the stock pair from now on.
            print("K31_HYB_TPMOE_SK weights moved; stock router/down", flush=True)
            self.sk_router = self.sk_down = None
        fold = False
        if self.sk_down is not None and chunk in self.sk_down.kernels:
            fold = self.fold is not None and chunk in self.fold.chunks
            routed, weights, ids = self.front(xs, x if fold else None)
        else:
            routed, weights, ids = moe._maybe_overlap_router_and_down_proj(xs)
        if fold:
            assert self.fold is not None
            want = "tags" if self.fold.tags is not None else True
            latent, sumsq = moe.experts.k31_fold_forward(
                routed, weights, ids, tp, want_sumsq=want
            )
        else:
            latent = moe.experts(routed, weights, ids)
        if side is not None:
            torch.cuda.current_stream().wait_stream(side)
        if fold:
            self._back_fold(latent, sumsq, out)
        else:
            moe.routed_output_transform(latent, residual=out[own])
        return all_reduce(out)[:rows]

    def front(self, xs, x=None):
        """Router logits (FP32) + stock grouped top-k, then the latent down
        projection, for this rank's rows on the split-K core. Folded (`x` = all
        group rows), the down projection is this rank's latent column slice of
        every group row."""
        import torch

        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
            fused_grouped_topk,
        )

        moe, s = self.moe, xs.shape[0]
        down = None
        if _DSTREAM:
            routed = self._routed(xs, x)
        logits = torch.empty(
            s, moe.gate.weight.shape[0], device=xs.device, dtype=torch.float32
        )
        self.sk_router.run(xs, logits)
        if _DSTREAM:
            # The down projection needs only xs: overlap it with top-k and pre-dispatch.
            down = self._fork_down(xs if x is None else x, routed, x is not None)
        weights, ids = fused_grouped_topk(
            hidden_states=xs,
            gating_output=logits,
            topk=moe.experts.top_k,
            renormalize=moe.moe_renormalize,
            e_score_correction_bias=moe.gate.e_score_correction_bias.data,
            num_expert_group=moe.num_expert_group,
            topk_group=moe.topk_group,
            scoring_func=moe.moe_router_activation_func,
            routed_scaling_factor=moe.routed_scaling_factor,
        )
        split = False
        if self.m1 and not (_PX and x is not None):
            ev_t, ev_p = self.pre_events
            ev_t.record(torch.cuda.current_stream())
            pre = _pre_stream()
            with torch.cuda.stream(pre):
                pre.wait_event(ev_t)
                weights.record_stream(pre)
                ids.record_stream(pre)
                if x is None:
                    moe.experts.k31_predispatch(weights, ids)
                else:
                    split = _PXS and moe.experts.k31_px_split_route(
                        weights, ids, x.shape[0], self.fold.part
                    )
                    if not split:
                        moe.experts.k31_predispatch(weights, ids, fold=True)
                ev_p.record(pre)
            moe.experts._k31_pre_event = ev_p
        if down is not None:
            if split:
                with torch.cuda.stream(down):
                    moe.experts.k31_px_split_stage(routed)
            torch.cuda.current_stream().wait_stream(down)
            return routed, weights, ids
        if x is not None:
            routed = self._routed(xs, x)
            self._down(x, routed, True)
            if split:
                moe.experts.k31_px_split_stage(routed)
            return routed, weights, ids
        routed = torch.empty(
            s,
            moe.routed_expert_down_proj.weight.shape[0],
            device=xs.device,
            dtype=xs.dtype,
        )
        self.sk_down.run(xs, routed)
        return routed, weights, ids

    def _routed(self, xs, x):
        if x is None:
            latent = self.moe.routed_expert_down_proj.weight.shape[0]
            return xs.new_empty(xs.shape[0], latent)
        assert self.fold is not None
        return x.new_empty(x.shape[0], self.fold.part)

    def _down(self, src, routed, fold):
        if not fold:
            self.sk_down.run(src, routed)
            return
        assert self.fold is not None
        self.fold.down.run(src, routed)

    def _fork_down(self, src, routed, fold=False):
        import torch

        down = _down_stream()
        down.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(down):
            self._down(src, routed, fold)
        return down

    def _back_fold(self, y, sumsq, out):
        """This rank's slice of the combined latent [G, P] -> RMSNorm with the
        group's row sums of squares -> K-slice up-projection partial accumulated
        into the shared partial `out` [G, hidden] (summed by the TP all-reduce)."""
        from .fold import norm_slice, norm_slice_tags, partial_sumsq

        f = self.fold
        assert f is not None
        if f.tags is not None:
            words, epoch = f.tags
            norm = norm_slice_tags(y, words, epoch, f.gamma, f.eps, f.hidden, self.tp)
        else:
            if sumsq is None:
                sumsq = all_reduce(partial_sumsq(y))
            norm = norm_slice(y, sumsq, f.gamma, f.eps, f.hidden)
        out.addmm_(norm, f.up.t())

    def shared(self, x, out=None):
        import torch

        if self.mx:
            # stock MXFP8 GEMMs on the slices: [gate | up] -> SiTU-and-mul -> down partial
            o = self.mx_down(self.act(self.mx_gate_up(x)))
            return o if out is None else out.copy_(o)
        gate_up = torch.cat((torch.mm(x, self.gate.t()), torch.mm(x, self.up.t())), 1)
        if out is None:
            return torch.mm(self.act(gate_up), self.down.t())
        return torch.mm(self.act(gate_up), self.down.t(), out=out)


def run_moe(layer, x, tpmoe, padded=None):
    shared = tpmoe.get(layer.layer_idx)
    if shared is None:
        return run_stock_moe(layer.mlp, x)
    if _TPMOE_CHECK and shared.calls < _TPMOE_CHECK:
        import torch

        if not torch.cuda.is_current_stream_capturing():
            shared.calls += 1
            ref = run_stock_moe(layer.mlp, x).float()
            new = shared.run(x).float()
            err = ((new - ref).norm() / ref.norm().clamp_min(1e-30)).item()
            peak = (new - ref).abs().max().item()
            print(
                f"K31_HYB_TPMOE check layer {layer.layer_idx} rows {x.shape[0]} "
                f"rel {err:.3e} maxabs {peak:.3e} refmax {ref.abs().max().item():.3e}",
                flush=True,
            )
            return new.to(x.dtype)
    if padded is not None and x.data_ptr() == padded.data_ptr():
        return shared.run(x, padded)
    return shared.run(x)


class HybridStep:
    """Builds the hybrid providers on a `SpecializedDecode` and runs its steps."""

    def __init__(self, runtime, rounded):
        from .providers import ATTENTION_MAX, wide_caps

        self.runtime = runtime
        runtime.batches = ()
        q = runtime.q
        runtime.aux_layers = tuple(runtime.backbone.aux_hidden_state_layers)
        decoders = runtime.layers
        recoverssm = any(
            getattr(d.self_attn, "recoverssm_records", None) is not None
            for d in decoders
        )
        caps = wide_caps(runtime.dcp > 1, recoverssm)
        # Every verify step whose MoE shard fits MegaMoE's buffer is a hybrid step
        # (its rows are the KV capacity's point: past the cores' ATTENTION_MAX rows
        # the attention layers run the stock module too; the MLPs are always stock).
        tokens = min(
            (
                d.mlp.experts.max_num_tokens
                for d in decoders
                if d.is_moe_layer and getattr(d.mlp, "use_mega_moe", False)
            ),
            default=0,
        )
        runtime.wide = tuple(
            sorted(
                m
                for m in rounded
                if q > 1 and m % q == 0 and -(-m // runtime.tp) <= tokens
            )
        )
        runtime.wide_cap = {k: caps.get(k, 0) * (k in HYBRID_KINDS) for k in caps}
        runtime.attention_rows = max(
            (m for m in runtime.wide if m <= ATTENTION_MAX), default=0
        )
        runtime.attention, runtime.feed_forward, runtime.wide_moe = {}, {}, {}
        self.tpmoe = {}
        if not runtime.wide:
            return
        if _TPMOE:
            import torch
            from vllm.distributed import get_tensor_model_parallel_rank

            rank = get_tensor_model_parallel_rank()
            for layer in decoders:
                mlp = layer.mlp
                se = getattr(mlp, "shared_experts", None)
                if (
                    layer.is_moe_layer
                    and getattr(mlp, "use_mega_moe", False)
                    and getattr(mlp, "use_sequence_parallel", False)
                    and se is not None
                    and not se.shard_sequence_parallel
                    and se.gemm_rs_ar is None
                    and mlp.routed_output_transform is not None
                    and output_rows(se.gate_up_proj) % (2 * runtime.tp) == 0
                    and (
                        (
                            se.gate_up_proj.weight.dtype == torch.bfloat16
                            and se.down_proj.weight.dtype == torch.bfloat16
                        )
                        or (
                            os.environ.get("VLLM_K31_HYB_TPMOE_MX", "1") == "1"
                            and mxfp8_linear(se.gate_up_proj)
                            and mxfp8_linear(se.down_proj)
                            and (output_rows(se.gate_up_proj) // 2 // runtime.tp) % 32
                            == 0
                        )
                    )
                ):
                    shards = {-(-m // runtime.tp) for m in runtime.wide}
                    self.tpmoe[layer.layer_idx] = TpSharedMoe(
                        mlp, runtime.tp, rank, shards
                    )
            print(
                f"K31_HYB_TPMOE on: {len(self.tpmoe)} MoE layers, tp {runtime.tp} "
                f"rank {rank}, mxfp8 shared {sum(t.mx for t in self.tpmoe.values())}, "
                f"sk {sum(t.sk_down is not None for t in self.tpmoe.values())}, "
                f"m1 {sum(t.m1 for t in self.tpmoe.values())}, side prio {_SIDE_PRIO}",
                flush=True,
            )
        for layer in decoders:
            kind = attention_kind(layer.self_attn)
            if (
                kind in HYBRID_KINDS
                and runtime.attention_rows
                and runtime.wide_batches(kind)
            ):
                runtime.attention[layer.layer_idx] = HybridAttention(layer, runtime)

    def run(self, step, input_ids, inputs_embeds):
        """A hybrid step: the stock decoder loop over the group's rows with the
        specialized attention and the stock MLPs (module docstring)."""
        from ...ops import attn_res

        runtime = self.runtime
        backbone = runtime.backbone
        x = inputs_embeds
        if x is None:
            x = backbone.embed_input_ids(input_ids)
        b, q, slots, positions = x.shape[0], step.q, step.slot_mapping, step.positions
        # MegaMoE reads the shard's padding rows from the forward context (stock SP;
        # without a runner mask, the shard's SP padding rows alone are padding).
        context = get_forward_context() if is_forward_context_available() else None
        padding = getattr(context, "is_padding", None)
        if context is not None:
            context.is_padding = sp_padding_mask(padding, x)
        aux = [x] if backbone.start_layer in runtime.aux_layers else []
        residual = x.new_empty(b, backbone.num_attn_res_blocks, x.shape[1])
        prefix_sum, hidden = x, None
        pbuf = None
        if _NOPAD and self.tpmoe and b % runtime.tp:
            # One zero-padded AttnRes output buffer for every TpSharedMoe layer of the
            # step (rows past b stay zero: AttnRes writes rows < b, the MoE reads them).
            pbuf = x.new_zeros(b + (-b) % runtime.tp, x.shape[1])
        try:
            for layer, md in zip(runtime.layers, step.metadata):
                index = layer.layer_idx
                hidden, prefix_sum, residual = layer._pre_attn_norm(
                    hidden, residual, prefix_sum
                )
                attention = runtime.attention.get(index)
                if attention is not None and b in attention.wide:
                    caches = _caches(layer)
                    hidden = attention.run_wide(hidden, caches, md, slots, q)
                else:
                    hidden = all_reduce(layer._run_self_attn(positions, hidden))
                if pbuf is not None and index in self.tpmoe:
                    hidden, prefix_sum, residual = _post_attn_norm_into(
                        layer, hidden, residual, prefix_sum, pbuf
                    )
                else:
                    hidden, prefix_sum, residual = layer._post_attn_norm(
                        hidden, residual, prefix_sum
                    )
                if layer.is_moe_layer:
                    hidden = run_moe(layer, hidden, self.tpmoe, pbuf)
                else:
                    hidden = run_dense(layer.mlp, hidden)
                if index + 1 in runtime.aux_layers:
                    aux.append(
                        backbone._capture_aux_hidden_stream(
                            index, prefix_sum, hidden, residual
                        )
                    )
        finally:
            if context is not None:
                context.is_padding = padding
        final = backbone.output_attn_res_norm
        hidden = attn_res(
            prefix_sum,
            hidden,
            residual,
            final.weight,
            backbone.output_attn_res_proj.weight.squeeze(0),
            None,
            num_blocks=backbone.num_attn_res_blocks,
            block_write_idx=-1,
            eps=final.variance_epsilon,
            output_norm_eps=0.0,
        )
        return runtime.normalize((hidden, aux) if aux else hidden)


def _caches(layer):
    from .decode import caches_of

    return caches_of(layer.self_attn)
