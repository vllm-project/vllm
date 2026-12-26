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

import vllm.envs as envs
from vllm.distributed import tensor_model_parallel_all_reduce as all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.models.common.ops.sequence_parallel import sp_padding_mask, sp_shard

from ..cutedsl.dsa.prepared import PreparedDsa
from ..cutedsl.gemm.decode import DecodeProjection
from ..logits_shapes import small_seats
from .dep import mxfp8_linear, output_rows
from .prefetch import NoPrefetch
from .qin import b32_requests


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


from ..cutedsl.kda.prepared import AX09_REQUESTS, WFQ_REQUESTS, PreparedKda
from . import prefix_snapshot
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


def _kda_quant_rows(runtime):
    """Only the native MXFP8 projection consumes prequantized residuals."""
    if runtime.tp != 8 or runtime.dcp != 8 or runtime.q not in (6, 8):
        return ()
    import torch

    if not hasattr(torch.ops._C, "kimi_k3_attn_res_mxfp8"):
        return ()
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group

    ep = get_ep_group().world_size
    if ep != 8 * get_current_vllm_config().parallel_config.data_parallel_size:
        return ()
    if torch.cuda.get_device_capability(runtime.device) != (10, 3):
        return ()
    if ep != 48 and (seats := _gp_seats(runtime)):
        return (runtime.q * seats,)
    return tuple(range(runtime.q, 17 * runtime.q, runtime.q)) if ep == 48 else ()


def _kda_input_rows(runtime, wide, block_write):
    # The block writer and the common path have different AttnRes kernels.
    # Only the block writer qualified at k7 B1 and B3.
    rows = runtime.kda_quant_rows
    if block_write:
        return tuple(r for r in rows if r in wide)
    if runtime.q == 8:
        return tuple(r for r in rows if r not in (8, 24))
    return rows


class HybridAttention(Attention):
    """One KDA / DSA layer's attention in a hybrid step: the TP-G specialized
    input projection and core of `Attention` (its wide-step path), then the
    stock o_proj partial and one TP all-reduce."""

    output: DecodeProjection  # type: ignore[assignment]
    owner: Any = None  # mla_owner.OwnerLayer of a DSA layer

    def __init__(self, decoder, runtime):  # noqa: D107 (no super().__init__)
        # Inherited run_core checks this map for k5. Hybrid uses wide projections.
        self.verify_projection = {}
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
                    runtime,
                    heads,
                    dsa=True,
                    flashinfer=dsa_on_flashinfer(attention),
                    kv_cache_dtype=attention.mla_attn.mla_attn.kv_cache_dtype,
                )
                policy.update(dcp=box, parity=runtime.dsa_layers % 2)
                policy["c2_rows"] = getattr(runtime, "dsa_c2_rows", ())
                policy["tile_rows"] = getattr(runtime, "dsa_tile_rows", ())
                policy["compact_rows"] = getattr(runtime, "dsa_compact_rows", ())
                policy["ax08_default"] = getattr(runtime, "dsa_spread", False)
                policy["parallel_rows"] = getattr(runtime, "dsa_parallel_rows", ())
                policy["first_fork"] = runtime.dsa_layers == 0 and decoder.layer_idx == 3
                policy["score_rows"] = getattr(runtime, "dsa_score_rows", ())
                policy["pair_rows"] = getattr(runtime, "dsa_pair_rows", ())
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

        self.ax09 = {}
        self.paired_outputs = {}
        self.paired_direct_rows: set[int] = set()
        self.early_output: Any = None
        self.panel: Any = None
        self.input_quant_rows = ()
        if mx_in and pitch == 6288 and decoder.use_attn_res and runtime.kda_quant_rows:
            from .dep import _flashinfer_mx_key

            rows = _kda_input_rows(runtime, self.wide, decoder.is_block_write_layer)
            blocks = decoder.prev_valid_blocks
            write = decoder.block_write_idx if decoder.is_block_write_layer else -1
            if decoder.is_block_write_layer:
                valid = 0 <= blocks == write < 8
            else:
                valid = 1 <= blocks <= 8
            if valid and rows and _flashinfer_mx_key(attention.in_proj_qkvgfab) is not None:
                from ...ops import k31_attnres_q

                if k31_attnres_q.ready(
                    blocks,
                    decoder.layer_idx != 0,
                    write,
                    False,
                    decoder.self_attention_res_norm.variance_epsilon,
                    decoder.input_layernorm.variance_epsilon,
                    runtime.device,
                ):
                    self.input_quant_rows = rows

    def quantize_input(self, hidden, residual, prefix):
        layer = self.layer
        # Layer zero writes the embedding prefix without a preceding delta.
        if residual is None or prefix is None or (hidden is None) != (layer.layer_idx == 0):
            return None
        result = layer._k31_ar_fused(
            prefix,
            hidden,
            residual,
            layer.self_attention_res_norm,
            layer.self_attention_res_proj,
            layer.input_layernorm,
            layer.prev_valid_blocks,
            layer.block_write_idx if layer.is_block_write_layer else -1,
            False,
            layer.self_attn.in_proj_qkvgfab,
        )
        return None if result is None else result[1]

    def prepare_replay(self, caches, modes, default, quant_key, output, rows=48, *, wf_quant=False):
        self.ax09_key = quant_key
        if wf_quant:
            self.wf_quant_rows = getattr(self, "wf_quant_rows", set())
            self.wf_quant_rows.add(rows)
        kernels = {
            mode: self.core.ax09_variant(
                caches, quant=mode == "1", requests=rows // 6,
                wf_quant=wf_quant and mode == "1",
            )
            for mode in sorted(modes)
        }
        self.ax09[rows] = default, output, kernels

    def _ax09_output(self, mode, kernel, output, projected, local, caches, metadata, q):
        """Quantized replay (1) writes FlashInfer's swizzled input. PS (2) isolates replay."""
        import torch

        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )
        from vllm.v1.worker.gpu import k31_ab

        quant = output if mode == "1" else None
        kernel.run(
            projected,
            local,
            caches=caches,
            slots=metadata.spec_state_indices_tensor,
            accepted=metadata.num_accepted_tokens,
            q=q,
            deferred=metadata.recoverssm_deferred,
            quant=quant,
        )
        quant_tag = (
            "ax_wfq"
            if local.shape[0] in self.paired_outputs
            or local.shape[0] in getattr(self, "wf_quant_rows", ())
            else "ax09_psq"
        )
        if local.shape[0] in self.paired_outputs and local.shape[0] <= 5 * q:
            quant_tag = "ax_kda_pack_small"
        k31_ab.note(quant_tag if quant is not None else "ax09_ps")
        if quant is None:
            return local
        return QuantizedActivation(
            data=quant[0].view(torch.float8_e4m3fn),
            scale=quant[1],
            orig_dtype=torch.bfloat16,
            orig_shape=local.shape,
            quant_key=self.ax09_key,
        )

    def run_wide(
        self, x, caches, metadata, slot_mapping, q, quantized=None, *, partial=False,
        columns=None,
    ):
        """Return the TP partial only when the post kernel owns the reduction."""
        kernel = None
        if q == 6 and x.shape[0] in self.ax09:
            from vllm.v1.worker.gpu import k31_ab

            default, output, kernels = self.ax09[x.shape[0]]
            mode = k31_ab.env("K31_AX09_KDA", default)
            kernel = kernels.get(mode)
            if mode == "0":
                k31_ab.note("ax09_stock")
        elif x.shape[0] in self.paired_outputs:
            output, kernel = self.paired_outputs[x.shape[0]]
            mode = "1"
        projected, local = self.storage[x.shape[0]]
        if self.owner is not None and self.owner.state.active:
            self.owner.run(x, local, caches, metadata, slot_mapping, q)
            result = self.output.run(local, x.new_empty((x.shape[0], self.output_rows)))
            return result if partial else all_reduce(result)
        panel = self.panel
        result = None
        if panel is not None:
            result = panel.run(
                quantized,
                q,
                x.shape[0],
                paired=(
                    kernel is not None
                    and mode == "1"
                    and (q == 6 or x.shape[0] < 96 or self.early_output is not None)
                ),
                partial=partial,
            )
        used_panel = result is not None
        if result is None:
            result = self.projection.run(
                x if quantized is None else quantized, projected
            )
        projected = result
        if kernel is not None:
            local = self._ax09_output(
                mode, kernel, output, projected, local, caches, metadata, q
            )
        else:
            self.run_core(projected, local, caches, metadata, slot_mapping, q)
        out = x.new_empty((x.shape[0], self.output_rows))
        result = None
        # AX09 overrides can produce a plain tensor. Only quantized mode 1
        # may use the early output. The added widths also need the
        # measured input trigger and the matching reduction owner.
        if (
            self.early_output is not None
            and q == self.early_output.q
            and kernel is not None
            and mode == "1"
            and (
                (q == 8 and x.shape[0] >= 96)
                or x.shape[0] > 128
                or (
                    used_panel
                    and panel is not None
                    and (x.shape[0], partial) in panel.scan_gemms
                )
            )
        ):
            if columns is not None and not (
                partial
                and (
                    x.shape[0] > 128
                    or used_panel
                    and (x.shape[0], True) in panel.scan_gemms
                )
            ):
                raise RuntimeError("Unpaired KDA column sender")
            result = self.early_output(local, out, columns=columns)
        if columns is not None:
            if result is not out:
                raise RuntimeError("Missing KDA column sender")
            # Only a shape carrier. The result is already in the peer slots.
            return out
        if result is None:
            result = self.output.run(local, out)
        return result if partial else all_reduce(result)

    # ---- K31_HYB_OPROJ_FUSED ---------------------------
    fused: Any = None  # PreparedOproj of a DSA / KDA layer (bind_fused), else None
    fused_checks = 0

    def bind_fused(self, mailbox, twoshot, rows):
        """Build the full TP step's fused o-projection (PreparedOproj: producer pushes
        the BF16 partial into the peers' Lamport mailbox, one-shot up to 40 rows,
        `common.twoshot` from 41 rows to its buffers' rows; the consumer sums the
        rank slots and runs the post-attention AttnRes) for this layer's wide
        `rows`. BF16 o_proj only."""
        from ..cutedsl.oproj.prepared import PreparedOproj

        rows = tuple(b for b in self.wide if b in rows)
        if isinstance(self.output, MxProjection) or not rows:
            return ()
        # KDA layers stage as the full TP step's KDA layers do (mla=False).
        mla = self.kind != "kda"
        self.fused = PreparedOproj(self.layer, mailbox, rows, mla, None, twoshot)
        self.fused_rows = frozenset(rows)
        return rows

    def fused_on(self, b, prefix_sum, residual):
        """This step's variant takes the fused o-projection at `b` rows."""
        if self.fused is None or b not in self.fused_rows:
            return False
        from vllm.v1.worker.gpu import k31_ab

        if k31_ab.env("K31_HYB_OPROJ_FUSED", "1") != "1":
            return False
        # Collective-changing: eager steps read the process env (`_ab_capture_env`).
        if b > _opf_rows(_ab_capture_env("K31_HYB_OPROJ_ROWS", "64")):
            return False
        if self.kind == "kda" and (
            _ab_capture_env("K31_HYB_OPROJ_KDA", "0") != "1" or b in self.ax09
        ):
            return False
        return (
            prefix_sum.dtype == residual.dtype
            and prefix_sum.stride() == (7168, 1)
            and residual.stride(-1) == 1
            and residual.stride(1) == 7168
        )

    def run_fused(self, x, caches, metadata, slot_mapping, q, prefix_sum, residual, buf):
        """`run_wide` + the layer's `_post_attn_norm` in one: the fused o-projection,
        all-reduce (rank-slot sum in the consumer) and post-attention AttnRes. Returns
        (hidden, prefix_sum, residual) as `_post_attn_norm` does; the prefix is updated
        in place (a fresh buffer at block-write layers, as the stock prefix restarts at
        the attention output). `buf`: the AttnRes output rows (pbuf), else new."""
        import torch

        from vllm.v1.worker.gpu import k31_ab

        b = x.shape[0]
        projected, local = self.storage[b]
        if self.owner is not None and self.owner.state.active:
            self.owner.run(x, local, caches, metadata, slot_mapping, q)
        else:
            projected = self.projection.run(x, projected)
            self.run_core(projected, local, caches, metadata, slot_mapping, q)
        layer = self.layer
        check = (
            _OPF_CHECK
            and self.fused_checks < _OPF_CHECK
            and not torch.cuda.is_current_stream_capturing()
        )
        if check:
            self.fused_checks += 1
            ref_prefix, ref_res = prefix_sum.clone(), residual.clone()
            tmp = x.new_empty((b, self.output_rows))
            ref_attn = all_reduce(self.output.run(local, tmp))
            ref_out, ref_prefix, _ = layer._post_attn_norm(ref_attn, ref_res, ref_prefix)
        prefix = x.new_empty((b, 7168)) if layer.is_block_write_layer else prefix_sum
        out = buf[:b] if buf is not None else x.new_empty((b, 7168))
        self.fused.run(local, prefix, residual, out)
        k31_ab.note("hybopf")
        if check:
            for name, new, ref in (("out", out, ref_out), ("prefix", prefix, ref_prefix)):
                new_f, ref_f = new.float(), ref.float()
                err = ((new_f - ref_f).norm() / ref_f.norm().clamp_min(1e-30)).item()
                peak = (new_f - ref_f).abs().max().item()
                bitwise = bool(torch.equal(new, ref))
                print(
                    f"K31_HYB_OPROJ_FUSED check layer {layer.layer_idx} rows {b} "
                    f"{name} rel {err:.3e} maxabs {peak:.3e} "
                    f"refmax {ref_f.abs().max().item():.3e} bitwise {bitwise}",
                    flush=True,
                )
        return out, prefix, residual


# K31_HYB_OPROJ_FUSED=1 (default 1, =0 opts out; read through K31_AB at capture,
# so a same-boot A/B captures both): the hybrid TP8 DSA layers' BF16 o_proj + TP all-reduce +
# post-attention AttnRes run as the full TP8 step's fused o-projection (PreparedOproj: the
# producer's 112 CTAs push the BF16 partial after the K reduction into the peers' Lamport
# mailbox, one-shot up to 40 rows, two-shot `common.twoshot` 41-64; the consumer polls the
# rank slots, sums them in FP32 and writes the AttnRes output and the updated prefix). Precision:
# BF16 partials, FP32 sum rounded to BF16 (the stock all-reduce's output dtype) then the stock
# AttnRes arithmetic: a same-dtype reorder of the all-reduce and AttnRes sums (Q2), no lower-
# precision combine. Rows past K31_HYB_OPROJ_ROWS stay stock. K31_HYB_OPROJ_FUSED_CHECK=N: the
# first N eager fused calls also run the stock path on copies and print the error (debug).
# K31_HYB_OPROJ_KDA=1 (default 0; read through K31_AB at capture): the KDA layers with
# a BF16 o_proj take the same fused o-projection (the full TP step's KDA form); MXFP8
# o_proj layers stay stock. K31_HYB_OPROJ_ROWS=<n> (default 64, at most 112; read
# through K31_AB at capture): the most rows of a fused step; 65-n rows take the
# two-shot all-reduce on buffers of n rows (the full TP step's 65-112 row form).
_OPF_CHECK = int(os.environ.get("K31_HYB_OPROJ_FUSED_CHECK", "0") or 0)
_OPF_TPS = (8,)  # TP widths the fused o-projection is built for (TWOSHOT has TP8 rows)
_OPF_MAX_ROWS = 112  # the two-shot form's widest tested buffers (the full TP8 step)


def _opf_rows(value):
    """K31_HYB_OPROJ_ROWS as the most fused rows: 64 if unset or not an integer,
    clamped to [0, _OPF_MAX_ROWS]."""
    try:
        rows = int(value)
    except (TypeError, ValueError):
        return 64
    return max(0, min(rows, _OPF_MAX_ROWS))



# K31_HYB_KDA_PF (default 1 since hdo_next 12-12, =0 opts out) up to K31_HYB_KDA_PF_MAX_ROWS step rows (default 24 =
# Bg 4 at k5). hbench hdn-s1 / hdn-s1c (2 boots x 2 sequences, vs A and NULL): ACCEPT b1 -0.15 / -0.12, b2 -0.15 /
# -0.12, b4 -0.20 (boot b) ms/step; above 24 rows no ACCEPT either way but the means lean positive (b8 +0.07, b16 +0.11 /
# +0.08) and S2 minus (FUSE + DFORK) reads ~+0.1 at b8 and b16 on both boots, so the prefetch stays off there.
_KDA_PF_DEF = "1"
_KDA_PF_MAX_ROWS = int(os.environ.get("K31_HYB_KDA_PF_MAX_ROWS", "24") or 24)

def run_dense(mlp, x):
    """The dense MLP on all rows: the stock replicated weights give every rank the
    whole output (all-reduced only if stock loaded them TP-sharded)."""
    gate_up, _ = mlp.gate_up_proj(x)
    out, _ = mlp.down_proj(mlp.act_fn(gate_up))
    return all_reduce(out) if mlp.shard_sequence_parallel else out


# K31_HYB_DENSE0_TP=1 (front_dense0 RDF-D0; default 0; read through K31_AB at capture, so
# a same-boot A/B captures both): the hybrid step's dense (layer-0) MLP, which stock SP replicates
# on every TP rank (each rank streams the whole 1.45 GB BF16 weight per step), runs TP-sharded on
# this rank's slices (gate/up row slice, down column slice; built once at HybridStep init) plus
# one TP all-reduce. Every rank holds all group rows here, so it is plain column/row TP.
# Precision: BF16 partial outputs summed by the stock all-reduce: a same-dtype reorder of the
# down projection's K sum (Q2).
# K31_DLY_TOPK_CYC=<n> / K31_DLY_SH_CYC=<n> (measurement only; default unset): a 1-thread
# torch.cuda._sleep(n) spin before the TP-MoE shard's top-k (main stream) / before the shared
# partial (its stream), every MoE layer; 0 keeps the launch (a structure control).
# K31_HYB_NULL=1: changes nothing, records a capture note (a separately captured NULL graph).


def _dense0_slices(mlp, tp, rank):
    """(gate|up row slice [2I/tp, H], down column slice [H, I/tp]) of a replicated
    BF16 dense MLP, or None if it is not one."""
    import torch

    gu, dn = mlp.gate_up_proj.weight, mlp.down_proj.weight
    if (
        getattr(mlp, "shard_sequence_parallel", True)
        or gu.dtype != torch.bfloat16
        or dn.dtype != torch.bfloat16
        or gu.dim() != 2
        or dn.dim() != 2
        or gu.shape[0] != 2 * dn.shape[1]
        or dn.shape[1] % tp
    ):
        return None
    inter = dn.shape[1]
    n = inter // tp
    lo, hi = rank * n, (rank + 1) * n
    gu_s = torch.cat((gu[lo:hi], gu[inter + lo : inter + hi]), 0).contiguous()
    dn_s = dn[:, lo:hi].contiguous()
    return gu_s, dn_s


def run_dense0_tp(mlp, x, slices):
    import torch

    from vllm.v1.worker.gpu import k31_ab

    k31_ab.note("dense0_tp")
    gu_s, dn_s = slices
    h = mlp.act_fn(torch.nn.functional.linear(x, gu_s))
    return all_reduce(torch.nn.functional.linear(h, dn_s))


def _ab_capture_env(name, default=None):
    """A K31_AB switch read only from the variant being CAPTURED; eager steps read the
    process env. An eager step's arm is not lockstep across TP ranks (fd0-a 12-12: the
    D0 arm, which adds a TP all-reduce, wedged the server after eager probe steps), so
    eager steps must never take a variant's collective-changing path."""
    from vllm.v1.worker.gpu import k31_ab

    if k31_ab.capturing() is not None:
        return k31_ab.env(name, default)
    return os.environ.get(name, default)


def _dly(name):
    """K31_DLY_*_CYC of the variant being captured: spin that many cycles."""
    from vllm.v1.worker.gpu import k31_ab

    v = _ab_capture_env(name)
    if v is None or v == "":
        return
    import torch

    k31_ab.note(name.lower())
    torch.cuda._sleep(int(v))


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

    def __init__(self, moe, tp, rank, shards=(), *, ep32_t48=False):
        from ..cutedsl.moe.ep.layer import pack_front

        self.trim_reduce_rows = ()
        self.ep32_t48 = ep32_t48
        self.peer_scale_rows = ()
        self.inline_norm_rows = ()
        self.fold_payload: tuple[Any, int, float] | None = None
        self.prefetch_rows = ()
        self.wide_px_rows = ()
        self.packed_route_rows = ()
        self.fold_flags = {}
        self.e4_rows = ()
        self.wide_tag_rows = ()
        self.shared_quant_rows = ()
        self.shared_quant = None
        self.fold_query_length = 6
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

    def run(self, x, padded=None, *, shared_input=None, partial=False, mailbox=False):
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
        gp = getattr(self, "owner_gp", None)
        # Graphs only: all DP ranks replay one common width. Eager steps may mix
        # widths over the EP group, and every rank must then run the stock kernel.
        if (
            gp is not None
            and rows == gp.cap * 8
            and torch.cuda.is_current_stream_capturing()
        ):
            if partial or pad or side is None or not self.mx:
                raise RuntimeError("expected full TP8 owner group")
            main = torch.cuda.current_stream()
            side = gp.tail.columns.shared_stream
            # Submit routed work first. The shared path waits only for x.
            gp.fork.record(main)
            gp(x, after_gp=None)
            with torch.cuda.stream(side):
                gp.fork.wait(side)
                gp.tail.columns.push(self,x,shared_input)
                gp.tail.columns.reduce(gp.tail.shared)
                gp.join.record(side)
            gp.join.wait(main)
            return gp.tail.finish(gp.slot, moe.routed_expert_up_proj.weight, mailbox)

        if side is None:
            _dly("K31_DLY_SH_CYC")
            out = self.shared(x, logical=rows, shared_input=shared_input)
        elif self.mx:
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                _dly("K31_DLY_SH_CYC")
                out = self.shared(x, logical=rows, shared_input=shared_input)
                out.record_stream(main)
        else:
            # The shared partial (all rows) on a side stream beside the router and
            # latent down projection of this rank's rows; joined before the up
            # projection accumulates into it.
            out = x.new_empty((x.shape[0], x.shape[1]))
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                _dly("K31_DLY_SH_CYC")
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
        wide_px = rows in self.wide_px_rows and torch.cuda.is_current_stream_capturing()
        if wide_px and self.sk_down is None:
            raise RuntimeError("Wide staged MoE projection changed after EP agreement")
        fold = False
        if self.sk_down is not None and chunk in self.sk_down.kernels:
            fold = self.fold is not None and chunk in self.fold.chunks
            routed, weights, ids = self.front(
                xs,
                x if fold else None,
                wide_px=wide_px,
                packed_route=wide_px and rows in self.packed_route_rows,
                fold_flags=self.fold_flags.get(rows, 0) if wide_px else 0,
            )
        else:
            routed, weights, ids = moe._maybe_overlap_router_and_down_proj(xs)
        if fold:
            assert self.fold is not None
            want = "tags" if self.fold.tags is not None else True
            payload = None
            if wide_px and rows in self.inline_norm_rows:
                assert self.fold_payload is not None
                payload, gamma_ptr, eps = self.fold_payload
                assert self.fold.gamma.data_ptr() == gamma_ptr and self.fold.eps == eps
            latent, sumsq = moe.experts.k31_fold_forward(
                routed, weights, ids, tp, want_sumsq=want,
                compressed=wide_px and rows in self.e4_rows,
                prefetch=wide_px and rows in self.prefetch_rows,
                peer_scales=wide_px and rows in self.peer_scale_rows,
                small_fold=wide_px and chunk <= 5 and self.fold_flags.get(rows) == 3,
                cohort=(
                    wide_px
                    and rows == 128
                    and tp == 8
                    and self.fold_query_length == 8
                    and rows in self.packed_route_rows
                    and self.fold_flags.get(rows) == 3
                    and moe.experts.weight_format.name == "nvfp4"
                ),
                fold_payload=payload,
            )
        else:
            latent = moe.experts(routed, weights, ids)
        if side is not None:
            torch.cuda.current_stream().wait_stream(side)
        if fold:
            # A T42 verify graph can also produce a 48-row padded tensor.
            grouped = rows in self.wide_tag_rows
            if payload is not None:
                assert self.fold is not None and grouped
                out.addmm_(latent, self.fold.up.t())
            else:
                self._back_fold(
                    latent, sumsq, out,
                    poll8=(self.ep32_t48 and rows == 48) or grouped,
                    logical_batch=rows // self.fold_query_length if grouped else None,
                )
        else:
            moe.routed_output_transform(latent, residual=out[own])
        if partial:
            # The immediately following pre-attention op owns this reduction.
            if not (
                wide_px and fold and grouped and self.tp == 8 and not pad
                and rows in _DIRECT_PRE_ROWS
                and (payload is None or rows == 88)
            ):
                raise RuntimeError("Unexpected direct pre producer")
            return out
        # Padding equalizes the TP shards above. The collective is row-wise,
        # so transmit only the live prefix once all shards have written back.
        if pad and rows in self.trim_reduce_rows:
            return all_reduce(out[:rows])
        return all_reduce(out)[:rows]

    def front(self, xs, x=None, *, wide_px=False, packed_route=False, fold_flags=0):
        """Router logits (FP32) + grouped top-k, then the latent down
        projection, for this rank's rows on the split-K core. Folded (`x` = all
        group rows), the down projection is this rank's latent column slice of
        every group row."""
        import torch

        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
            fused_grouped_topk,
        )

        moe, s = self.moe, xs.shape[0]
        down = None
        early = False
        if _DSTREAM:
            routed = self._routed(xs, x)
            # K31_HYB_DFORK_EARLY (structural panel #2B; K31_AB capture-time, default 1 since hdo_next: hbench
            # hdn-s1/s1c ACCEPT b1-b16 -0.09..-0.23 ms/step, no loss; =0 opts out): fork the latent
            # down projection before the router launch, so it does not wait on the router (same kernels: bitwise).
            from vllm.v1.worker.gpu import k31_ab

            early = k31_ab.env("K31_HYB_DFORK_EARLY", "1") == "1"
            if early:
                k31_ab.note("dfork")
                down = self._fork_down(xs if x is None else x, routed, x is not None)
        logits = torch.empty(
            s, moe.gate.weight.shape[0], device=xs.device, dtype=torch.float32
        )
        self.sk_router.run(xs, logits)
        if _DSTREAM and not early:
            # The down projection needs only xs: overlap it with top-k and pre-dispatch.
            down = self._fork_down(xs if x is None else x, routed, x is not None)
        _dly("K31_DLY_TOPK_CYC")
        bias = moe.gate.e_score_correction_bias.data
        if packed_route and _packed_route_supported(moe, logits, bias):
            weights, ids = torch.ops._moe_C.k31_packed_topk(logits, bias)
        else:
            weights, ids = fused_grouped_topk(
                hidden_states=xs,
                gating_output=logits,
                topk=moe.experts.top_k,
                renormalize=moe.moe_renormalize,
                e_score_correction_bias=bias,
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
                        weights,
                        ids,
                        x.shape[0],
                        self.fold.part,
                        wide=wide_px,
                        fold_flags=fold_flags,
                    )
                    if wide_px and not split:
                        raise RuntimeError(
                            "Wide staged MoE inputs changed after EP agreement"
                        )
                    if not split:
                        moe.experts.k31_predispatch(weights, ids, fold=True)
                ev_p.record(pre)
            moe.experts._k31_pre_event = ev_p
        if down is not None:
            if split:
                with torch.cuda.stream(down):
                    moe.experts.k31_px_split_stage(routed, fold_flags=fold_flags)
            torch.cuda.current_stream().wait_stream(down)
            return routed, weights, ids
        if x is not None:
            routed = self._routed(xs, x)
            self._down(x, routed, True)
            if split:
                moe.experts.k31_px_split_stage(routed, fold_flags=fold_flags)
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

    def _back_fold(self, y, sumsq, out, *, poll8=False, logical_batch=None):
        """This rank's slice of the combined latent [G, P] -> RMSNorm with the
        group's row sums of squares -> K-slice up-projection partial accumulated
        into the shared partial `out` [G, hidden] (summed by the TP all-reduce)."""
        from .fold import norm_slice, norm_slice_tags, partial_sumsq

        f = self.fold
        assert f is not None
        if f.tags is not None:
            words, epoch = f.tags
            norm = norm_slice_tags(
                y, words, epoch, f.gamma, f.eps, f.hidden, self.tp, poll8=poll8, logical_batch=logical_batch
            )
        else:
            if sumsq is None:
                sumsq = all_reduce(partial_sumsq(y))
            norm = norm_slice(y, sumsq, f.gamma, f.eps, f.hidden)
        out.addmm_(norm, f.up.t())

    def shared(self, x, out=None, *, logical=None, shared_input=None):
        import torch

        if self.mx:
            # Preserve BF16 rounding before packing the down input.
            h = self.mx_gate_up(x if shared_input is None else shared_input)
            packed = self.shared_quant(h) if logical in self.shared_quant_rows else None
            o = self.mx_down(self.act(h) if packed is None else packed)
            return o if out is None else out.copy_(o)
        gate_up = torch.cat((torch.mm(x, self.gate.t()), torch.mm(x, self.up.t())), 1)
        if out is None:
            return torch.mm(self.act(gate_up), self.down.t())
        return torch.mm(self.act(gate_up), self.down.t(), out=out)


def run_moe(layer, x, tpmoe, padded=None, *, shared_input=None):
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
        return shared.run(x, padded, shared_input=shared_input)
    return shared.run(x, shared_input=shared_input)


# Validated requests per TP8 group, indexed by EP width and query length.
# The two lists select split predispatch and grouped tag reads independently.
_WIDE_FOLD_BATCHES = {
    (48, 6): (
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16],
    ),
    (48, 8): (
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    ),
}


def _fold_parallel(runtime):
    if not (runtime.tp == runtime.dcp == 8 and runtime.q in (6, 8)):
        return None
    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config()
    pc = config.parallel_config
    spec = config.speculative_config
    if (
        pc.pipeline_parallel_size != 1
        or not pc.enable_expert_parallel
        or pc.enable_elastic_ep
        or pc.enable_fault_tolerance
        or pc.use_ubatching
        or config.lora_config is not None
        or spec is None
        or spec.method != "dspark"
        or spec.enable_adaptive_verification
    ):
        return None
    return pc


# Graph rows before padding, selected separately from staged dispatch.
_PACKED_ROUTE_ROWS = {
    (48, 6): (78, 90, 96),
    (48, 8): (72, 80, 88, 96, 104, 112, 120, 128),
}


def _packed_route_supported(moe, logits, bias):
    import torch

    return (
        logits.ndim == 2
        and 6 <= logits.shape[0] <= 16
        and logits.shape[1] == 896
        and bias.shape == (896,)
        and logits.dtype == bias.dtype == torch.float32
        and logits.is_contiguous()
        and bias.is_contiguous()
        and logits.is_cuda
        and logits.device == bias.device
        and moe.experts.top_k == 16
        and moe.num_expert_group == 1
        and moe.topk_group == 1
        and moe.moe_renormalize
        and moe.routed_scaling_factor == 1.0
        and moe.moe_router_activation_func == "sigmoid"
    )


_EP48_E4_ROWS = {
    6: (24, 36, 42, 48, 54, 60, 66, 72, 84, 90, 96),
    8: (32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128),
}


def _prepare_fold_scales(rt, modules, pc):
    """Build exact secondary scales before EPLB registers expert views."""
    if pc is None or rt.q not in _EP48_E4_ROWS or pc.data_parallel_size != 6:
        return
    import torch

    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mm

    ep = get_ep_group()
    if ep.world_size != 48:
        return
    layers = list(modules.values())
    rows = tuple(r for r in _EP48_E4_ROWS[rt.q] if r in rt.wide)
    ok = _PXS and bool(rows) and len(layers) == 92 and _gb300_hybrid(rt, (6,)) and all(
        m.mx and m.m1 and m.fold is not None and m.fold.part == 448
        and m.moe.experts.weight_format.name == "nvfp4"
        and m.moe.experts.num_local_experts == 19
        and m.moe.experts.shared_spec is None
        and not getattr(m.moe.experts, "_k31_wsf", 0)
        for m in layers
    )
    agreed = torch.zeros(1, device=rt.device, dtype=torch.int32)
    if ok and mm._k31_wsf_supported() is None and mm._k31_has_striped_header():
        try:
            for layer in layers:
                layer.moe.experts._k31_refresh_fold_e4()
        except (ValueError, torch.OutOfMemoryError):
            ok = False
    else:
        ok = False
    # EPLB must see the same tensor list on every rank.
    agreed.fill_(int(ok))
    torch.distributed.all_reduce(
        agreed, op=torch.distributed.ReduceOp.MIN, group=ep.device_group
    )
    if agreed.item():
        for layer in layers:
            layer.e4_rows = rows
    else:
        for layer in layers:
            for key in ("_k31_fold_e4_w13", "_k31_fold_e4_w2"):
                if hasattr(layer.moe.experts, key):
                    delattr(layer.moe.experts, key)


def _prepare_wide_fold(rt, modules, pc):
    if pc is None or not (rt.tp == rt.dcp == 8 and rt.q in (6, 8)):
        return

    import torch

    from vllm.distributed import get_ep_group

    ep = get_ep_group()
    key = (ep.world_size, rt.q)
    if ep.world_size != 8 * pc.data_parallel_size or key not in _WIDE_FOLD_BATCHES:
        return
    px, tags = _WIDE_FOLD_BATCHES[key]
    layers = list(modules.values())
    eligible = (
        torch.cuda.get_device_capability(rt.device) == (10, 3)
        and len(layers) == 92
        and all(
            m.mx and m.m1 and m.sk_down is not None
            and m.fold is not None and m.fold.part == 448
            for m in layers
        )
    )

    def supported(batch):
        rows = rt.q * batch
        chunk = (rows + 7) // 8
        return eligible and rows in rt.wide and all(
            chunk in m.fold.chunks and chunk in m.sk_down.kernels for m in layers
        )

    # Stock waits at a before-pull NVLink barrier, staged launches skip it.
    # Agree before graph capture, even if this rank lacks the updated header.
    if px:
        local = eligible and _PXS and layers[0].moe.experts.k31_wide_px_available()
        votes = [int(local and supported(b)) for b in px]
        if key == (48, 8):
            from vllm.model_executor.layers.fused_moe import k31_fold, k31_predispatch

            # All ranks must publish before any rank polls its peers.
            # MIN preserves the B10 path with peers supporting only shared normalization.
            votes.append(k31_fold.inline_norm_level(layers, rt.device) if local else 0)
        elif key == (48, 6):
            votes.append(int(local and hasattr(torch.ops._moe_C, "k31_packed_topk")))
            from vllm.model_executor.layers.fused_moe import k31_predispatch

        if key in ((48, 6), (48, 8)):
            # MIN with a peer on the old header preserves larger-width folds.
            level = int(local and k31_predispatch.header_supports_ep48_fold())
            if (
                level and _gb300_hybrid(rt, (6,))
                and k31_predispatch.header_supports_ep48_small_fold()
                and all(
                    m.fold.tags is not None
                    and m.moe.experts.weight_format.name == "nvfp4"
                    and not getattr(m.moe.experts, "_k31_wsf", 0)
                    for m in layers
                )
            ):
                # Level 2 peers know the header but only select small folds for k7.
                level = 3 if key == (48, 6) else 2
            votes.append(level)
        flags = torch.tensor(
            votes,
            dtype=torch.int32,
            device=rt.device,
        )
        dist = torch.distributed
        dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=ep.device_group)
        agreed = flags.tolist()
        px_rows = tuple(rt.q * b for b, ok in zip(px, agreed[: len(px)]) if ok)
        packed = _PACKED_ROUTE_ROWS.get(key, ())
        if packed and (
            not hasattr(torch.ops._moe_C, "k31_packed_topk")
            or not _gb300_hybrid(rt, (6,))
        ):
            packed = ()
        if packed and not hasattr(torch.ops._moe_C, "k31_packed_topk_16"):
            # Older builds accept at most twelve rows per rank.
            packed = tuple(row for row in packed if row <= 96)
        fold_flags = {}
        prefetch_candidates = ()
        if key == (48, 8) and px_rows and _gb300_hybrid(rt, (6,)):
            if agreed[-1]:
                prefetch_candidates = (56, 64, 88)
                # Bit 0 unrolls a full combine mask. Bit 1 skips padded FC1 rows.
                # Bit 3 selects the 256-thread split stage with early epoch
                # load. Both split launches must use the same arrival count.
                choices = {48: 3, 72: 3, 80: 8, 88: 3, 96: 3, 104: 3, 112: 3, 120: 3, 128: 3}
                fold_flags = {
                    r: v
                    for r, v in choices.items()
                    if r in px_rows
                    and (r <= 64 or r in packed)
                    and (r not in (48, 72, 112) or r in layers[0].e4_rows)
                }
                if agreed[-1] >= 2:
                    for r in (8, 16, 24, 32, 40):
                        if (
                            r in px_rows and r not in packed and r // rt.q in tags
                            and all((r in m.e4_rows) == (r >= 32) for m in layers)
                        ):
                            fold_flags[r] = 3
                # Dual FC1 hints with compressed scales and the unpacked router.
                for r in (56, 64):
                    if (
                        r in px_rows and r in prefetch_candidates and r not in packed
                        and r // rt.q in tags
                        and all(m.fold.tags is not None and r in m.e4_rows for m in layers)
                    ):
                        fold_flags[r] = 3
        if key == (48, 6) and px_rows:
            # Use each k5 result only with its measured routing and scale layout.
            have_packed = agreed[len(px)]
            scales = tuple(
                r
                for r in layers[0].e4_rows
                if r in px_rows and (r not in _PACKED_ROUTE_ROWS[key] or have_packed)
            )
            if agreed[-1]:
                fold_flags = {r: 3 for r in (42, 48, 66, 72, 84, 90, 96) if r in scales}
                # Select on logical rows before SP padding. B3 and B4 both pad to 24.
                if agreed[-1] >= 3:
                    for r in (6, 12, 18, 24, 30, 36):
                        if (
                            r in px_rows and r not in packed and r // rt.q in tags
                            and (r in scales) == (r in (24, 36))
                        ):
                            fold_flags[r] = 3
            else:
                # These widths only cleared the control with both changes.
                scales = tuple(r for r in scales if r not in (90,))
            for m in layers:
                m.e4_rows = scales
        for m in layers:
            # EP48 k7 only, with the same routing and scale layout as measured.
            m.prefetch_rows = tuple(
                r
                for r in prefetch_candidates
                if r in m.e4_rows and r in px_rows
                and (r in (56, 64) or fold_flags.get(r) == 3)
            )
            # EP48 k7 B9 and B10 with the measured split-stage and routing.
            m.peer_scale_rows = tuple(
                r
                for r, flags in ((72, 3), (80, 8))
                if key == (48, 8) and fold_flags.get(r) == flags and r in m.e4_rows
            )
            # Keep scale expansion active when adding one FC1 hint.
            hints = tuple(r for r in m.peer_scale_rows if r in (72, 80))
            m.prefetch_rows = tuple(sorted(m.prefetch_rows + hints))
            m.fold_flags = fold_flags
            m.wide_px_rows = px_rows
            m.packed_route_rows = tuple(row for row in px_rows if row in packed)
    if tags and eligible and all(m.fold.tags is not None for m in layers):
        tag_rows = tuple(rt.q * b for b in tags if supported(b))
        for m in layers:
            m.wide_tag_rows = tag_rows
            m.fold_query_length = rt.q
            m.inline_norm_rows = ()
            m.fold_payload = None
            if key == (48, 8) and agreed[-2]:
                m.inline_norm_rows = tuple(
                    r for r in (80,) if r in tag_rows and r in m.peer_scale_rows
                    and r in m.prefetch_rows and r in m.wide_px_rows
                )
                if agreed[-2] == 2:
                    m.inline_norm_rows += tuple(
                        r for r in (88,)
                        if r in tag_rows and r in m.prefetch_rows and r in m.wide_px_rows
                        and r not in m.peer_scale_rows
                        and m.fold_flags.get(r) == 3
                    )
                if m.inline_norm_rows:
                    m.fold_payload = k31_fold.pack_norm(m.moe.experts, m.fold)


def _hybrid_k5(runtime, dp_sizes=(4,)):
    return runtime.q == 6 and 48 in runtime.wide and _gb300_hybrid(runtime, dp_sizes)


def _gb300_hybrid(runtime, dp_sizes):
    """Match the native GB300 hybrid deployment. No per-step probes."""
    if runtime.tp != 8 or runtime.dcp != 8:
        return False

    import torch

    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group

    parallel = get_current_vllm_config().parallel_config
    if not (
        parallel.data_parallel_size in dp_sizes
        and get_ep_group().world_size == 8 * parallel.data_parallel_size
        and torch.cuda.get_device_capability(runtime.device) == (10, 3)
    ):
        return False
    # Native NVFP4 uses MXFP8 projections on KDA. Keep the BF16 checkpoint
    # and other hybrid deployments on their existing dispatch.
    kda = [
        layer.self_attn
        for layer in runtime.layers
        if attention_kind(layer.self_attn) == "kda"
    ]
    return bool(kda) and all(
        mxfp8_linear(a.in_proj_qkvgfab) and mxfp8_linear(a.o_proj) for a in kda
    )


def _direct_receivers(runtime):
    """Only topology can decide whether the whole TP group takes the vote."""
    if runtime.tp != 8 or runtime.dcp != 8 or runtime.q not in (6, 8):
        return False
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group

    parallel = get_current_vllm_config().parallel_config
    return get_ep_group().world_size == 8 * parallel.data_parallel_size


def _dsa_c2_rows(runtime):
    """Long-row local top-384 split on the measured GB300 hybrid graphs."""
    if runtime.tp != 8 or runtime.dcp != 8 or runtime.q != 6:
        return ()
    import torch

    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group

    ep = get_ep_group().world_size
    rows = {48: (66, 72)}.get(ep, ())
    if not rows or not any(m in runtime.wide for m in rows):
        return ()
    parallel = get_current_vllm_config().parallel_config
    if not (
        parallel.enable_expert_parallel
        and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size * 8 == ep
        and torch.cuda.get_device_capability(runtime.device) == (10, 3)
    ):
        return ()
    moe = [layer.mlp for layer in runtime.layers if layer.is_moe_layer]
    if not moe or not all(
        m.use_mega_moe and m.experts.weight_format.name == "nvfp4" for m in moe
    ):
        return ()
    return tuple(m for m in rows if m in runtime.wide)


def _hybrid_c2_rows(runtime):
    if runtime.q == 8:
        return _ep48_nvfp4_rows(runtime, (64, 80, 88, 96, 120))
    if runtime.q == 6:
        extra = _ep48_nvfp4_rows(runtime, (54, 60, 78, 84, 90, 96))
        return _dsa_c2_rows(runtime) + extra
    return ()


# GenPhase owner path (VLLM_K31_HYB_GENPHASE): data-parallel size -> physical
# experts per rank of the EP group of 8 ranks per data-parallel rank. DP 6 holds
# 16 redundant experts, so 896 + 16 slots split evenly over 48 ranks.
_GP_LAYOUTS = {4: 28, 6: 19, 8: 14}
# Rows per request -> validated max_num_seqs. Their product splits evenly over TP8.
_GP_SEATS = {6: (24, 32, 40, 48, 64), 8: (8, 16, 24, 32)}


def _gp_enabled():
    from vllm import envs

    return envs.VLLM_K31_HYB_GENPHASE


def _gp_static(pc):
    """Physical slots never move: linear placement and no rebalancing. The first
    896 physical experts are then the logical ones, in order."""
    slots = 8 * pc.data_parallel_size * _GP_LAYOUTS[pc.data_parallel_size]
    if pc.expert_placement_strategy != "linear":
        return False
    if not pc.enable_eplb:
        return slots == 896
    eplb = pc.eplb_config
    return (
        896 + eplb.num_redundant_experts == slots and eplb.step_interval >= 10**9
    )


def _gp_dynamic(pc):
    """Dynamic EPLB without redundant experts: the stage kernel maps logical ids and
    every commit refills the moved experts of the re-tiled weights."""
    from vllm import envs

    eplb = pc.eplb_config
    return (
        envs.VLLM_K31_GENPHASE_EPLB
        and pc.enable_eplb
        and eplb.use_async
        and eplb.num_redundant_experts == 0
        and 8 * pc.data_parallel_size * _GP_LAYOUTS[pc.data_parallel_size] == 896
        and pc.expert_placement_strategy == "linear"
    )


def _gp_agree(rt, local):
    """Startup only. Never let a TP-local result select an EP-wide kernel."""
    import torch

    from vllm.distributed import get_ep_group

    vote = torch.tensor([int(local)], device=rt.device, dtype=torch.int32)
    torch.distributed.all_reduce(
        vote, op=torch.distributed.ReduceOp.MIN, group=get_ep_group().device_group
    )
    return bool(vote.item())


def _gp_scales_ready(experts, local):
    import torch

    # The DEP loader may have already compressed these to E4 or E8.
    # _k31_refresh_fold_e4 needs original MN-major int32 scale words. Exact E4
    # mirrors that _prepare_fold_scales built from them (EP48) are fine.
    for key, n, k in (("w13", 6144, 3584), ("w2", 3584, 3072)):
        sf = getattr(experts, key + "_weight_scale", None)
        if (
            sf is None
            or sf.dtype != torch.int32
            or sf.shape != (local, n, k // 64)
            or sf.stride(1) != 1
        ):
            return False
    return True


def _gp_preflight(rt):
    # Only common configuration may bypass the vote. Even a rank without
    # any supported local widths must participate before the early return.
    if not _gp_enabled() or (rt.tp, rt.dcp) != (8, 8) or rt.q not in _GP_SEATS:
        return False
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group

    cfg = get_current_vllm_config()
    dp = cfg.parallel_config.data_parallel_size
    if (
        dp not in _GP_LAYOUTS
        or not cfg.parallel_config.enable_expert_parallel
        or get_ep_group().world_size != 8 * dp
    ):
        return False
    local = _GP_LAYOUTS[dp]
    layers = [layer.mlp for layer in rt.layers if layer.is_moe_layer]
    ok = (
        _gp_seats(rt) > 0
        and _TPMOE
        and _TPMOE_SIDE
        and not _TPMOE_CHECK
        and len(layers) == 92
        and all(
            m.use_mega_moe
            and m.experts.weight_format.name == "nvfp4"
            and m.experts.num_local_experts == local
            and _gp_scales_ready(m.experts, local)
            for m in layers
        )
    )
    return _gp_agree(rt, ok)


def _gp_bind(rt, modules, pc):
    import torch

    from vllm.k31_genphase import configure

    local, seats = _GP_LAYOUTS[pc.data_parallel_size], _gp_seats(rt)
    ok = (
        tuple(modules) == tuple(range(1, 93))
        and all(
            m.mx and _gp_scales_ready(m.moe.experts, local) for m in modules.values()
        )
        and configure(rt.q * seats // 8, pc.data_parallel_size)
    )
    if not _gp_agree(rt, ok):
        return
    ring = _DirectPost._allocate(rt, (rt.q * seats,))
    if not _gp_agree(rt, ring is not None):
        return
    made = [
        mod.moe.experts for mod in modules.values()
        if not hasattr(mod.moe.experts, "_k31_fold_e4_w13")
    ]
    try:
        for experts in made:
            experts._k31_refresh_fold_e4()
    except (ValueError, torch.OutOfMemoryError):
        ok = False
    if not _gp_agree(rt, ok):
        # Remove only the mirrors made here.
        for experts in made:
            for key in ("_k31_fold_e4_w13", "_k31_fold_e4_w2"):
                if hasattr(experts, key):
                    delattr(experts, key)
        return

    from vllm.k31_genphase.hybrid_port import bind

    bind(rt, modules, pc, ring)


def _gp_seats(runtime):
    """Seats of the full GenPhase graph (`_GP_SEATS`), else 0."""
    if not _gp_enabled() or not getattr(runtime, "_gp_ready", True):
        return 0
    from vllm.config import get_current_vllm_config

    seats = get_current_vllm_config().scheduler_config.max_num_seqs
    small = seats not in _GP_SEATS.get(runtime.q, ())
    if (
        small and seats not in small_seats(runtime.q - 1)
    ) or max(runtime.wide, default=0) != runtime.q * seats:
        return 0
    pc = _fold_parallel(runtime)
    ok = (
        pc is not None
        and pc.data_parallel_size in ((4,) if small else _GP_LAYOUTS)
        and (_gp_static(pc) or _gp_dynamic(pc))
        and _gb300_hybrid(runtime, tuple(_GP_LAYOUTS))
    )
    return seats if ok else 0


def _ep48_nvfp4_rows(runtime, rows):
    """Exact logical widths on the validated FP4 hybrid deployment."""
    if not any(row in runtime.wide for row in rows):
        return ()
    if _fold_parallel(runtime) is None or not _gb300_hybrid(runtime, (6,)):
        seats = _gp_seats(runtime)
        rows = tuple(row for row in rows if seats and row == runtime.q * seats)
    moe = [layer.mlp for layer in runtime.layers if layer.is_moe_layer]
    if len(moe) != 92 or not all(
        m.use_mega_moe and m.experts.weight_format.name == "nvfp4" for m in moe
    ):
        return ()
    return tuple(row for row in rows if row in runtime.wide)


# EP48 k7 logical token rows. Each half was also timed independently.
_B32_ROWS = tuple(8 * b for b in b32_requests(8))
_POST_QUANT_FIRST = (24, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, *_B32_ROWS)
_POST_QUANT_LAST = _POST_QUANT_FIRST


# Logical rows with measured EP48 k5 gains across both layer ranges.
_B32_K5_ROWS = tuple(6 * b for b in b32_requests(6))
_POST_K5_ROWS = (72, 84, 96, *_B32_K5_ROWS)


def _pad5_scratch(pbuf):
    import torch

    # Reuse across layers only because TpSharedMoe.run joins the side stream.
    # Never share across graph captures or request batches.
    codes = pbuf.new_zeros(pbuf.shape, dtype=torch.uint8)
    # One 128-row scale tile with 7168 / 32 columns. The producer
    # clears the scale padding, but the unused FP8 rows must start at zero.
    sf = pbuf.new_empty((128 * 224,), dtype=torch.uint8)
    return pbuf, codes, sf


def _pad5_post(layer, module, hidden, residual, prefix, scratch):
    import torch
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        get_input_quant_key,
    )

    from ...ops import k31_attnres_q

    if (
        not layer.use_attn_res
        or layer.is_block_write_layer
        or hidden is None
        or residual is None
        or prefix is None
    ):
        return None
    n = layer.prev_valid_blocks
    if not k31_attnres_q.supported(prefix, hidden, residual, n, -1):
        return None
    rms, norm = layer.mlp_res_norm, layer.post_attention_layernorm
    eps, out_eps = rms.variance_epsilon, norm.variance_epsilon
    if not k31_attnres_q.ready(n, True, -1, True, eps, out_eps, prefix.device):
        return None
    pbuf, codes, sf = scratch
    rows = prefix.shape[0]
    assert 6 <= rows <= 96 and rows % 6 == 0 and rows % 8
    assert tuple(pbuf.shape) == ((rows + 7) // 8 * 8, 7168)
    assert pbuf.dtype == prefix.dtype == torch.bfloat16
    assert codes.shape == pbuf.shape and sf.numel() == 128 * 224
    out = pbuf[:rows]
    torch.ops._C.kimi_k3_attn_res_mxfp8(
        prefix,
        hidden,
        residual,
        rms.weight,
        layer.mlp_res_proj.weight.squeeze(0),
        norm.weight,
        out,
        codes,
        sf,
        n,
        -1,
        float(eps),
        float(out_eps),
    )
    return out, QuantizedActivation(
        data=codes.view(torch.float8_e4m3fn),
        scale=sf,
        orig_dtype=pbuf.dtype,
        orig_shape=pbuf.shape,
        quant_key=get_input_quant_key(module.mx_gate_up.layer),
    )


def _prepare_post_quant(rt, modules):
    if not _TPMOE_SIDE or _TPMOE_CHECK or len(modules) != 92 or rt.q not in (6, 8):
        return ()
    enabled = _POST_K5_ROWS if rt.q == 6 else _POST_QUANT_FIRST + _POST_QUANT_LAST
    rows = _ep48_nvfp4_rows(rt, tuple(r for r in rt.kda_quant_rows if r in enabled))
    if not rows:
        return ()
    from vllm.model_executor.kernels.linear.mxfp8 import flashinfer
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    from ...ops import k31_attnres_q

    if not all(
        m.mx
        and m.tp == 8
        and m.mx_gate_up.n == 1536
        and m.mx_gate_up.k == 7168
        and isinstance(
            m.mx_gate_up.kernel, flashinfer.FlashInferCutedslMxfp8LinearKernel
        )
        and m.mx_gate_up.kernel.input_quant_key() == kMxfp8Dynamic
        for m in modules.values()
    ):
        return ()
    for layer in rt.layers:
        if (
            not layer.is_moe_layer
            or not layer.use_attn_res
            or layer.is_block_write_layer
        ):
            continue
        if not k31_attnres_q.ready(
            layer.prev_valid_blocks,
            True,
            -1,
            True,
            layer.mlp_res_norm.variance_epsilon,
            layer.post_attention_layernorm.variance_epsilon,
            rt.device,
        ):
            return ()
    for m in modules.values():
        # MxShard owns this private layer and invokes its kernel directly.
        m.mx_gate_up.layer._input_quant_key = m.mx_gate_up.kernel.input_quant_key()
    return rows


_TP8_POST_ROWS = (72, 80, 88, 96, 104, 112, 120, 128, *_B32_ROWS)


def _post_plan(rt, modules, rows):
    # Every TP peer votes before multicast allocation. Keep widths with
    # identical eligible layers, source counts and fused-output ownership.
    plan = []
    for b in range(1, 49):
        n = b * rt.q
        row = [0] * 93
        if n in rows:
            for layer in rt.layers:
                i = layer.layer_idx
                attn = rt.attention.get(i)
                if (
                    i in modules
                    and attn is not None
                    and n in attn.wide
                    and layer.use_attn_res
                    and not layer.is_block_write_layer
                    and 1 <= layer.prev_valid_blocks <= 8
                ):
                    fused = attn.fused is not None and n in attn.fused_rows
                    row[i] = layer.prev_valid_blocks + 8 * int(fused)
        plan.append(row)
    return plan


def _post_consensus(rt, modules, rows):
    import torch
    import torch.distributed as dist

    plan = _post_plan(rt, modules, rows)
    local = torch.tensor(plan, device=rt.device, dtype=torch.int32)
    extrema = torch.stack((local, -local))
    dist.all_reduce(extrema, op=dist.ReduceOp.MIN, group=rt.group)
    low, negative_high = extrema.tolist()
    return tuple(
        b * rt.q for b, (lo, hi) in enumerate(zip(low, negative_high), 1)
        if any(lo) and all(x == -y for x, y in zip(lo, hi))
    )


# The regular non-writer sites only. Dense transition and auxiliary snapshot
# layers keep ordinary output projections even when they use a direct post.
_COLUMN_SITES = frozenset(
    i for i in range(2, 92) if i % 12 and i % 4 != 3 and i not in (76, 80, 88)
)


def _column_supported(rt, modules, rows):
    from .qin import _SCAN_START
    from .qout import _paired_input_owner, prefixes

    if (
        rt.tp != 8
        or rt.dcp != 8
        or len(rt.layers) != 93
        or _TPMOE_CHECK
        or not _ep48_nvfp4_rows(rt, (rows,))
        or rows not in (_POST_K5_ROWS if rt.q == 6 else _POST_QUANT_FIRST)
        or _COLUMN_SITES.intersection(rt.aux_layers)
        or (rows == 128 and _SCAN_START.get(rows) is not True)
        or prefixes(rt.q).get(rows) not in (6, 8)
    ):
        return False
    for i in _COLUMN_SITES:
        layer, a = rt.layers[i], rt.attention.get(i)
        if (
            i not in modules or a is None or a.layer is not layer
            or not layer.use_attn_res or layer.is_block_write_layer
            or layer.prev_valid_blocks != (i + 11) // 12
            or a.kind != "kda"
            or a.fused is not None
            or rows not in a.wide
            or rows not in a.input_quant_rows
            or (
                rows <= 128
                and (
                    not _paired_input_owner(a, rt.q, rows)
                    or rows not in a.panel.rows
                    or a.panel.scan_gemms.get((rows, True)) is None
                )
            )
            or rows not in a.paired_outputs
            or a.paired_outputs[rows][1] is None
            or a.early_output is None
            or a.early_output.q != rt.q
            or rows not in a.early_output.compiled
        ):
            return False
    return True


def _bind_columns(rt, modules, post):
    """Bind one immutable address table to the existing serial post ring.
    Returns the bound width, its projection and the table."""
    import torch
    import torch.distributed as dist

    from .qout import COLUMN_ROWS, small_rows

    # Direct-post setup already agreed this predicate across TP8.
    rows = () if post is None else COLUMN_ROWS[rt.q] + small_rows(rt.q)
    rows = max((r for r in rows if r in post.rows), default=0)
    if not rows:
        return None
    pair = None
    try:
        if _column_supported(rt, modules, rows) and _column_available():
            ptrs = [int(post.owner.get_unicast_ptr(i)) for i in range(8)]
            if (
                len(set(ptrs)) == 8 and ptrs[rt.rank] == post.local
                and all(p > 0 and p % 16 == 0 for p in ptrs)
            ):
                from ..cutedsl.kda.qout_gemm import compile_columns

                table = torch.tensor(
                    [*ptrs, post.flags.data_ptr(), rt.rank],
                    device=rt.device, dtype=torch.int64,
                )
                blocks = (rows + 127) // 128
                pair = compile_columns(rt.device, blocks=blocks), table
    except (ImportError, OSError, ValueError, RuntimeError, AssertionError):
        from vllm.logger import init_logger

        init_logger(__name__).warning("Keeping regular KDA output projections", exc_info=True)
    vote = torch.tensor([int(pair is not None)], device=rt.device, dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=rt.group)
    return (rows, pair) if vote.item() else None


def _column_available():
    import torch

    return hasattr(torch.ops._C, "kimi_k3_tp8_columns") and (
        torch._C._dispatch_has_kernel_for_dispatch_key(
            "_C::kimi_k3_tp8_columns", "CUDA"
        )
    )


class _DirectPost:
    """Consume two-shot TP8 multicast rows inside the post-attention residual.

    The ring belongs to this serial hybrid step across all its captured widths.
    No other stream may use or rotate it. The next producer waits for the
    preceding consumer before clearing the just-published buffer.
    """

    @classmethod
    def prepare(cls, rt, rows, modules):
        import torch

        from vllm.config import get_current_vllm_config
        from vllm.distributed import get_ep_group

        wide = _TP8_POST_ROWS if rt.q == 8 else _B32_K5_ROWS if rt.q == 6 else ()
        if rt.tp != 8 or rt.dcp != 8 or not wide:
            return None
        pc = get_current_vllm_config().parallel_config
        if get_ep_group().world_size != 8 * pc.data_parallel_size:
            return None
        if pc.data_parallel_size != 6 and not getattr(rt, "_gp_ready", False):
            return None

        # Missing native bindings and failed local MXFP8 probes still vote.
        available = hasattr(torch.ops._C, "kimi_k3_tp8_post") and (
            torch._C._dispatch_has_kernel_for_dispatch_key(
                "_C::kimi_k3_tp8_post", "CUDA"
            )
        )
        if (
            not available
            or rt.backbone.num_attn_res_blocks != 8
            or len(rt.layers) != 93
            or any(i != layer.layer_idx for i, layer in enumerate(rt.layers))
        ):
            rows = ()
        rows = tuple(r for r in rows if r in wide)
        rows = _post_consensus(rt, modules, rows)
        if not rows:
            return None
        return cls._allocate(rt, rows)

    @classmethod
    def _allocate(cls, rt, rows):
        import torch

        from flashinfer.comm.mnnvl import (
            McastGPUBuffer,
            TorchDistBackend,
            all_ranks_agree,
            is_multicast_supported,
        )

        group = rt.group
        backend = TorchDistBackend(group=group)
        ok = (
            group.size() == 8
            and group.rank() == rt.rank
            and torch.cuda.get_device_properties(rt.device).multi_processor_count == 152
            and is_multicast_supported(torch.cuda.current_device())
        )
        if not all_ranks_agree(backend, ok):
            return None
        obj = cls()
        obj.rows, obj.rank = rows, rt.rank
        size = 2 * max(128, *rows) * 7168 * 2
        obj.owner = McastGPUBuffer(3 * size, 8, rt.rank, rt.device, backend)
        obj.peers = obj.owner.get_buffer_ptrs_dev()
        obj.mc = obj.owner.get_multicast_ptr()
        obj.local = obj.owner.get_unicast_ptr(rt.rank)
        if not all_ranks_agree(backend, bool(obj.mc and obj.local)):
            return None
        obj.peer_ptr = (
            obj.peers.data_ptr() if isinstance(obj.peers, torch.Tensor)
            else int(obj.peers)
        )
        if not all_ranks_agree(backend, bool(obj.peer_ptr)):
            return None
        obj.owner.lamport_initialize(rt.rank, torch.float32)
        obj.flags = torch.tensor(
            [0, 2, size, 0, 0, 0, 0, 0, 0],
            device=rt.device,
            dtype=torch.uint32,
        )
        torch.cuda.synchronize(rt.device)
        torch.distributed.barrier(group=group)

        return obj

    def run(self, layer, module, shard, blocks, prefix, *, columns=False):
        import torch
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
            get_input_quant_key,
        )

        rms, norm = layer.mlp_res_norm, layer.post_attention_layernorm
        qk = layer.mlp_res_proj.weight.squeeze(0)
        out, codes, sf = self._apply(
            layer, shard, blocks, prefix, rms, norm, qk, columns=columns
        )
        return out, QuantizedActivation(
            data=codes.view(torch.float8_e4m3fn),
            scale=sf,
            orig_dtype=prefix.dtype,
            orig_shape=prefix.shape,
            quant_key=get_input_quant_key(module.mx_gate_up.layer),
        )

    def _apply(self, layer, shard, blocks, prefix, rms, norm, qk, *, columns=False):
        import torch

        n, rows = layer.prev_valid_blocks, shard.size(0)
        if (
            not 1 <= n <= 8
            or blocks.shape != (rows, 8, 7168)
            or shard.shape != (rows, 7168)
            or prefix.shape != shard.shape
            or any(w.numel() != 7168 for w in (qk, rms.weight, norm.weight))
            or any(
                x.dtype != torch.bfloat16 or not x.is_contiguous()
                or x.device != shard.device or x.data_ptr() % 16
                for x in (prefix, blocks, shard, qk, rms.weight, norm.weight)
            )
        ):
            raise RuntimeError("Unexpected TP8 direct residual tensor layout")
        out = torch.empty_like(prefix)
        codes = torch.empty_like(prefix, dtype=torch.uint8)
        sf = prefix.new_empty(((rows + 127) // 128 * 128 * 224,), dtype=torch.uint8)
        receive = (
            torch.ops._C.kimi_k3_tp8_columns if columns else torch.ops._C.kimi_k3_tp8_post
        )
        receive(
            prefix, shard, blocks, rms.weight, qk, norm.weight, out, codes, sf,
            self.flags, self.peer_ptr, self.mc, self.local, self.rank, n,
            float(rms.variance_epsilon), float(norm.variance_epsilon),
        )
        return out, codes, sf

    def pre(self, layer, shard, blocks, prefix, mx):
        import torch
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
            get_input_quant_key,
        )

        rms, norm = layer.self_attention_res_norm, layer.input_layernorm
        qk = layer.self_attention_res_proj.weight.squeeze(0)
        p = prefix.data_ptr()
        end = p + 2 * prefix.numel()
        readers = (shard, blocks, rms.weight, qk, norm.weight)
        if any(t.data_ptr() < end and t.data_ptr() + 2 * t.numel() > p for t in readers):
            raise RuntimeError("Direct pre input overlaps the prefix")
        out, codes, sf = self._apply(layer, shard, blocks, prefix, rms, norm, qk)
        if not mx:
            return out, None
        return prefix, QuantizedActivation(
            data=codes.view(torch.float8_e4m3fn),
            scale=sf,
            orig_dtype=prefix.dtype,
            orig_shape=prefix.shape,
            quant_key=get_input_quant_key(layer.self_attn.in_proj_qkvgfab),
        )


# Skip the dense transition, block writers and all auxiliary snapshot boundaries.
_DIRECT_PRE = frozenset(i for i in range(2, 92) if i % 12 and i not in (76, 80, 88))


_DIRECT_PRE_ROWS = (88, 96, 104, 112, 120, 128)


def _pre_supported(rt, modules, rows):
    import torch

    from .qin import _SCAN_START
    from .qout import _paired_input_owner

    model = rt.backbone
    if (
        rt.q != 8 or rt.tp != 8 or rt.dcp != 8 or _TPMOE_CHECK
        or len(rt.layers) != 93 or model.start_layer != 0 or model.end_layer != 93
        or not model.use_attn_res or model._aux_attn_res_stream
        or model.num_attn_res_blocks != 8 or _DIRECT_PRE.intersection(rt.aux_layers)
        or rows not in _POST_QUANT_FIRST or rows not in _POST_QUANT_LAST
        or rows not in _DIRECT_PRE_ROWS or not _ep48_nvfp4_rows(rt, (rows,))
        or _SCAN_START.get(rows) is not (rows >= 120)
    ):
        return False
    for i in _DIRECT_PRE:
        layer, a, m = rt.layers[i], rt.attention.get(i), modules.get(i - 1)
        if (
            a is None or a.layer is not layer or rows not in a.wide
            or i not in modules or not layer.use_attn_res or layer.is_block_write_layer
            or layer.prev_valid_blocks != (i + 11) // 12
            or not rt.layers[i - 1].is_moe_layer or m is None or not m.mx
            or m.tp != 8 or m.fold is None or rows // 8 not in m.fold.chunks
            or m.sk_down is None or rows // 8 not in m.sk_down.kernels
            or rows not in m.wide_px_rows or rows not in m.wide_tag_rows
            # At B11 either normalization provider ends in the same addmm_.
            or (rows in m.inline_norm_rows and (rows != 88 or m.fold_payload is None))
        ):
            return False
        if i % 4 == 3:
            if (
                a.kind != "dsa" or rows in a.input_quant_rows
                or (a.fused is not None and rows in a.fused_rows)
                or a.projection.kinds.get(rows) != "cublas"
                or a.projection.weight.dtype != torch.bfloat16
                or a.projection.weight.shape != (3808, 7168)
            ):
                return False
        elif (
            a.kind != "kda" or a.fused is not None or rows not in a.input_quant_rows
            or not _paired_input_owner(a, 8, rows) or rows not in a.panel.rows
            or a.panel.scan_gemms[rows, True] is None
            or a.paired_outputs[rows][1] is None
            or a.early_output is None or a.early_output.q != 8
            or rows not in a.early_output.compiled
        ):
            return False
    return True


def _post_quant(layer, module, hidden, residual, prefix):
    if (
        not layer.use_attn_res
        or layer.is_block_write_layer
        or hidden is None
        or residual is None
        or prefix is None
    ):
        return None
    return layer._k31_ar_fused(
        prefix,
        hidden,
        residual,
        layer.mlp_res_norm,
        layer.mlp_res_proj,
        layer.post_attention_layernorm,
        layer.prev_valid_blocks,
        -1,
        True,
        module.mx_gate_up.layer,
    )


def _prepare_shared_quant(rt, modules):
    """Fuse SiTU with the shared down projection's MXFP8 input packing."""
    if rt.q not in (6, 8) or len(modules) != 92:
        return
    selected = (78,) if rt.q == 6 else (80, 88, 96, 112, 120, 128)
    rows = _ep48_nvfp4_rows(rt, selected)
    if not rows:
        return

    # At k5 B13 only the combination with grouped fold reads won reliably.
    if rt.q == 6 and not all(
        78 in m.wide_px_rows and m.fold_query_length == 6
        and m.fold is not None and m.fold.tags is not None
        for m in modules.values()
    ):
        return

    from vllm.model_executor.kernels.linear.mxfp8 import flashinfer
    from vllm.model_executor.layers.activation import SituAndMul

    from ..cutedsl.moe import shared_quant

    if not all(
        m.mx
        and m.tp == 8
        and m.mx_gate_up.n == 1536
        and m.mx_down.k == 768
        and isinstance(m.act, SituAndMul)
        and (m.act.beta, m.act.linear_beta) == (4.0, 25.0)
        and isinstance(m.mx_down.kernel, flashinfer.FlashInferCutedslMxfp8LinearKernel)
        for m in modules.values()
    ):
        return
    quant = shared_quant.prepare()
    if quant is not None:
        for m in modules.values():
            m.shared_quant = quant
            m.shared_quant_rows = rows
            if rt.q == 6 and 78 not in m.wide_tag_rows:
                m.wide_tag_rows += (78,)


def _query_receivers(rt, rows):
    """Prepare the direct receiver for one padded width, keeping stock live."""
    from vllm.platforms import current_platform

    from ..cutedsl.dsa.prepared import QUERY_WAIT_WIDE_FROM
    from ..cutedsl.dsa.wire_wait import prepare_wire

    index = rt.device.index
    if rows not in rt.wide or rows >= QUERY_WAIT_WIDE_FROM or index is None:
        return []
    # NVML names take logical device IDs, capability and SM count take
    # visible ordinals. Keep the bounded grid on ambiguous remappings.
    if (
        current_platform.device_id_to_physical_device_id(index)
        != current_platform.visible_device_id_to_physical_device_id(index)
        or current_platform.get_device_capability(index) != (10, 3)
        or current_platform.num_compute_units(index) != 152
        or "GB300" not in current_platform.get_device_name(index)
    ):
        return []
    if len(rt.attention) != len(rt.layers):
        return []
    key = rows, rt.q
    cores = [a.core for a in rt.attention.values() if a.kind == "dsa"]
    if not cores or not all(
        callable(c.wire_wait.get(key))
        and c.split[key]
        and c.overlaps[key] in ("fork", "wait")
        and c.cores[key] == "prims_ts"
        # The receiver is shared by every capture of this width. An FI
        # override can change the executed core without changing c.cores.
        and not c.cores_ab.get(key)
        and c.layer.kv_cache_dtype in ("fp8", "fp8_e4m3")
        and not c.indexer.use_fp4_cache
        and c.layer._quant_after_dcp_gather
        and not c.layer.use_shardq
        and not c.layer.use_pcp
        for c in cores
    ):
        return []
    return [
        (
            c,
            prepare_wire(
                c.box,
                c.parity,
                rows,
                c.heads,
                c.fp8,
                c.query_stage.scales[0],
                full=True,
            ),
        )
        for c in cores
    ]


def _prepare_query_receivers(rt):
    """Choose a grid once after KV binding, independently per physical width."""
    import torch
    import torch.distributed as dist

    from vllm.logger import init_logger

    from ..cutedsl.dsa.wire_wait import direct_rows

    logger = init_logger(__name__)
    # Every rank in TP=DCP votes, including peers missing a width or failing
    # an optional JIT. The original bounded launchers were already prepared.
    candidates = {}
    for rows in direct_rows(rt.q):
        try:
            candidates[rows] = _query_receivers(rt, rows)
        except Exception as exc:  # noqa: BLE001
            logger.warning_once(
                "Kimi K3 direct Q unavailable at %d rows: %s", rows, str(exc)
            )
            candidates[rows] = []
    ready = torch.tensor(
        [bool(x) for x in candidates.values()], device=rt.device, dtype=torch.int32
    )
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=rt.group)
    for (rows, launches), enabled in zip(candidates.items(), ready.tolist()):
        if enabled:
            for core, launch in launches:
                core.wire_wait[rows, rt.q] = launch
            logger.info_once("Kimi K3 direct BF16 Q: q%d rows=%d", rt.q, rows)


class HybridStep:
    """Builds the hybrid providers on a `SpecializedDecode` and runs its steps."""

    def __init__(self, runtime, rounded):
        from .providers import ATTENTION_MAX, wide_caps

        # Hybrid DCP sparse MLA: prims_ts at 20-39 rows (HDO landing; attn_r9 AR9-PT): in-step same-boot
        # K31_AB -0.48 ms/step TP8 b4 (hdo6-a), -0.40 TP4 b4 (hdo7-a); real-data numerics vs FP32 (hdo6-a dumps)
        # mean-rel ratio prims/trtllm 0.997 [0.974-1.054]. Hybrid-scoped default; K31DSA_FI_DCP_AB= (empty) opts out.
        os.environ.setdefault("K31DSA_FI_DCP_AB", "20-39:prims_ts")
        self.runtime = runtime
        runtime.mla_owner = None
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
        runtime._gp_ready = _gp_preflight(runtime)
        if _gp_enabled() and not runtime._gp_ready:
            print("K31 GP off: unsupported layout, stock hybrid MoE path", flush=True)
        runtime.dsa_c2_rows = _hybrid_c2_rows(runtime)
        # Restrict the single-warp indexer scan to confirmed verify shapes.
        runtime.dsa_score_rows = _ep48_nvfp4_rows(
            runtime,
            (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96)
            if runtime.q == 6
            else (24, 32, 40, 72, 80, 88, 96, 104, 112, 120, 128),
        )
        # DcpValue warp pairs won both full and mixed GB300 peer replays.
        # Above 96 rows use pairs only for the send and keep the 16-row merge.
        runtime.dsa_pair_rows = _ep48_nvfp4_rows(
            runtime,
            (18, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96)
            if runtime.q == 6
            else (72, 80, 88, 96, 104, 112, 120, 128),
        )
        runtime.dsa_tile_rows = (
            _ep48_nvfp4_rows(runtime, (72, 96)) if runtime.q == 6 else ()
        )
        # DCP8 local selection plus peer exchange, including saturation rescue.
        # k5 B16 stayed within control noise on saturated inputs.
        runtime.dsa_parallel_rows = _ep48_nvfp4_rows(
            runtime, range(6, 96, 6) if runtime.q == 6 else range(8, 129, 8)
        )
        runtime.dsa_compact_rows = _ep48_nvfp4_rows(
            runtime,
            (42,) if runtime.q == 6 else (72, 80, 88, 96, 104, 112, 120, 128),
        )
        runtime.wide_cap = {k: caps.get(k, 0) * (k in HYBRID_KINDS) for k in caps}
        runtime.attention_rows = max(
            (m for m in runtime.wide if m <= ATTENTION_MAX), default=0
        )
        runtime.attention, runtime.feed_forward, runtime.wide_moe = {}, {}, {}
        self.tpmoe = {}
        trim_reduce_rows = (
            _ep48_nvfp4_rows(runtime, tuple(r for r in range(6, 97, 6) if r % 8))
            if runtime.q == 6
            else ()
        )
        self.fold_parallel = _fold_parallel(runtime)
        runtime.ax_ep32_t48 = _hybrid_k5(runtime)
        runtime.dsa_spread = runtime.ax_ep32_t48 or (
            runtime.q == 8 and _gb300_hybrid(runtime, (6,))
        )
        self.wf_quant_requests = ()
        if _hybrid_k5(runtime, dp_sizes=(6, 8)):
            from vllm.distributed import get_ep_group

            self.wf_quant_requests = WFQ_REQUESTS.get(get_ep_group().world_size, ())
        runtime.kda_quant_rows = _kda_quant_rows(runtime)
        self.direct_receivers = _direct_receivers(runtime)
        self.dense0 = {}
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
                    module = TpSharedMoe(
                        mlp, runtime.tp, rank, shards, ep32_t48=runtime.ax_ep32_t48
                    )
                    module.trim_reduce_rows = trim_reduce_rows
                    self.tpmoe[layer.layer_idx] = module
            print(
                f"K31_HYB_TPMOE on: {len(self.tpmoe)} MoE layers, tp {runtime.tp} "
                f"rank {rank}, mxfp8 shared {sum(t.mx for t in self.tpmoe.values())}, "
                f"sk {sum(t.sk_down is not None for t in self.tpmoe.values())}, "
                f"m1 {sum(t.m1 for t in self.tpmoe.values())}, side prio {_SIDE_PRIO}",
                flush=True,
            )
        self.dense0 = {}
        from vllm.v1.worker.gpu import k31_ab

        if "1" in k31_ab.values("K31_HYB_DENSE0_TP", "0") and runtime.tp > 1:
            from vllm.distributed import get_tensor_model_parallel_rank

            rank = get_tensor_model_parallel_rank()
            for layer in decoders:
                if layer.is_moe_layer:
                    continue
                sl = _dense0_slices(layer.mlp, runtime.tp, rank)
                if sl is not None:
                    self.dense0[layer.layer_idx] = sl
            print(
                f"K31_HYB_DENSE0_TP built: rank {rank} tp {runtime.tp}, layers "
                f"{sorted(self.dense0)}, shapes "
                f"{[tuple(t.shape) for v in self.dense0.values() for t in v]}",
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
        if gib := envs.VLLM_K31_MLA_REQ_OWNER:
            from .mla_owner import build

            runtime.mla_owner = build(runtime, gib)
        # K31_HYB_KDA_PF (KdaProjPrefetch): provision when any K31_AB variant sets it
        from vllm.v1.worker.gpu import k31_ab

        self.kda_pf, self.next_layer = None, {}
        if "1" in k31_ab.values("K31_HYB_KDA_PF", _KDA_PF_DEF):
            grid = int(os.environ.get("K31_HYB_KDA_PF_GRID", "32") or 32)
            self.kda_pf = KdaProjPrefetch(runtime, grid)
            order = [d.layer_idx for d in decoders]
            self.next_layer = dict(zip(order, order[1:]))
            print(
                f"K31_HYB_KDA_PF provisioned: {len(self.kda_pf.tables)} KDA layers, "
                f"{self.kda_pf.bytes / 2**20:.1f} MiB, grid {grid}",
                flush=True,
            )
        self.bind_fused_oproj()
        _prepare_fold_scales(runtime, self.tpmoe, self.fold_parallel)
        if runtime._gp_ready:
            _gp_bind(runtime, self.tpmoe, self.fold_parallel)
            if any(not hasattr(m, "owner_gp") for m in self.tpmoe.values()):
                print("K31 GP off: not bound, stock hybrid MoE path", flush=True)
        if runtime.kda_quant_rows:
            from .qin import bind_panels, panel_rows

            rows = _ep48_nvfp4_rows(runtime, panel_rows(runtime.q))
            if rows:
                bind_panels(runtime, rows)

    def prepare_replay(self, caches_of):
        """Select one replay owner for the entire cache group before capture.

        A stock flush commits every layer. A partial switch to persistent
        replay would fold the same pending update twice on some layers.
        """
        rt = self.runtime
        _prepare_wide_fold(rt, self.tpmoe, self.fold_parallel)
        _prepare_shared_quant(rt, self.tpmoe)
        self.post_quant_rows = _prepare_post_quant(rt, self.tpmoe)
        self.direct_post = _DirectPost.prepare(rt, self.post_quant_rows, self.tpmoe)
        self._prefix_snapshot = prefix_snapshot.selected(rt, _gb300_hybrid)
        if self.direct_receivers:
            _prepare_query_receivers(rt)
        if rt.tp != 8 or rt.dcp != 8 or rt.q != 6 or 48 not in rt.wide:
            return

        from vllm.v1.worker.gpu import k31_ab

        from .dep import _flashinfer_mx_key

        layers = [a for a in rt.attention.values() if a.kind == "kda"]
        if not layers or any(a.core.heads != 12 or 48 not in a.wide for a in layers):
            return
        for a in layers:
            a.ax09.clear()
            a.wf_quant_rows = set()
        if not (rt.ax_ep32_t48 or self.wf_quant_requests) and not (
            k31_ab.values("K31_AX09_KDA", "0") & {"1", "2"}
        ):
            return
        keys = [
            _flashinfer_mx_key(a.output.mx)
            if isinstance(a.output, MxProjection)
            else None
            for a in layers
        ]
        import torch

        from ..cutedsl.kda.outquant import scale_bytes

        # Each additional graph needs all KDA providers and enough SMs for
        # one scan wave. Keep the original T48 diagnostic on other deployments.
        batches = (8,)  # type: tuple[int, ...]
        direct = ()
        if rt.ax_ep32_t48 or self.wf_quant_requests:
            owners = {id(a.layer) for a in layers}
            expected = {
                id(layer)
                for layer in rt.layers
                if attention_kind(layer.self_attn) == "kda"
            }
            if owners == expected:
                sms = torch.cuda.get_device_properties(rt.device).multi_processor_count
                if rt.ax_ep32_t48:
                    batches = tuple(b for b in AX09_REQUESTS if b == 8 or 12 * b <= sms)
                elif sms == 152 and len(layers) == len(expected):
                    direct = self.wf_quant_requests
                    batches = tuple(sorted({8, *direct}))
        full = _gp_seats(rt)
        for requests in batches:
            # The full graph takes the paired replay of `prepare_hybrid_scans`.
            if requests == full and requests in b32_requests(6):
                continue
            rows = 6 * requests
            if rows not in rt.wide or not all(rows in a.wide for a in layers):
                continue
            compatible = all(k is not None for k in keys) and all(
                a.core.supports_ax09(requests, wf_quant=requests in direct) for a in layers
            )
            if requests != 8 and not compatible:
                continue
            use_replay = rt.ax_ep32_t48 or requests in direct
            default = "1" if use_replay and compatible else "0"
            # The original T48 control also supports unquantized replay.
            supported = {"1", "2"} if requests == 8 else {"1"}
            modes = k31_ab.values("K31_AX09_KDA", default) & supported
            if not modes:
                continue
            if not compatible:
                raise ValueError(
                    "K31_AX09_KDA requires deferred KDA and FlashInfer MXFP8"
                )

            # Shared by layers on one stream. Keep exact-size graph buffers
            # separate so that rows used by a larger graph cannot overwrite
            # a smaller graph's zero-padded MXFP8 scale tiles.
            name = "hybrid.ax09.oq" if rows == 48 else f"hybrid.ax09.oq.{rows}"
            if name not in rt.buffers:
                rt.buffers[name] = (
                    torch.zeros((rows, 1536), dtype=torch.uint8, device=rt.device),
                    torch.zeros(
                        scale_bytes(rows, 1536), dtype=torch.uint8, device=rt.device
                    ),
                )
            for a, key in zip(layers, keys):
                a.prepare_replay(
                    caches_of(a.layer.self_attn),
                    modes,
                    default,
                    key,
                    rt.buffers[name],
                    rows,
                    wf_quant=requests in direct,
                )

    def prepare_direct_pre(self):
        """Vote after scan and projection binding, before graph capture."""
        import torch
        import torch.distributed as dist

        self.direct_pre = None
        # Direct post consensus already fixed the same widths for every TP rank.
        if self.direct_post is None:
            return
        candidates = tuple(r for r in _DIRECT_PRE_ROWS if r in self.direct_post.rows)
        if not candidates:
            return
        rt = self.runtime
        vote = torch.tensor(
            [int(_pre_supported(rt, self.tpmoe, r)) for r in candidates],
            device=rt.device,
            dtype=torch.int32,
        )
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=rt.group)
        rows = tuple(r for r, ok in zip(candidates, vote.tolist()) if ok)
        if rows:
            # One dedicated pre ring. Dirty byte counts follow the last use.
            self.direct_pre = _DirectPost._allocate(rt, rows)

    def prepare_columns(self):
        self.columns = _bind_columns(self.runtime, self.tpmoe, self.direct_post)

    def bind_fused_oproj(self):
        """K31_HYB_OPROJ_FUSED: when any variant runs it, the TP group's o-projection
        mailbox and two-shot buffers (collective) and every DSA layer's fused
        o-projection kernels, built here (never during graph capture)."""
        from vllm.v1.worker.gpu import k31_ab

        runtime = self.runtime
        if "1" not in k31_ab.values("K31_HYB_OPROJ_FUSED", "1"):
            return
        if runtime.tp not in _OPF_TPS:
            print(f"K31_HYB_OPROJ_FUSED: tp {runtime.tp} not supported, stock", flush=True)
            return
        from ..cutedsl.common.policy import STEP_CAP
        from ..cutedsl.common.twoshot import TwoShot
        from ..cutedsl.oproj.prepared import OprojMailbox

        kinds = {"dsa"}
        if "1" in k31_ab.values("K31_HYB_OPROJ_KDA", "0"):
            kinds.add("kda")
        cap = max(_opf_rows(v) for v in k31_ab.values("K31_HYB_OPROJ_ROWS", "64"))
        layers = [a for a in runtime.attention.values() if a.kind in kinds]
        rows = {b for a in layers for b in a.wide if b <= cap}
        if not rows:
            return
        owner = runtime.group, runtime.device, runtime.tp, runtime.rank
        mailbox = OprojMailbox(*owner)
        twoshot = TwoShot(*owner, cap=max(STEP_CAP, cap))
        bound = [a for a in layers if a.bind_fused(mailbox, twoshot, rows)]
        self.oproj_boxes = mailbox, twoshot
        for kind in sorted(kinds):
            idx = [a.layer.layer_idx for a in bound if a.kind == kind]
            print(
                f"K31_HYB_OPROJ_FUSED built: rank {runtime.rank} tp {runtime.tp}, rows "
                f"{sorted(rows)}, {len(idx)} {kind.upper()} layers {idx}",
                flush=True,
            )

    def run(self, step, input_ids, inputs_embeds):
        """A hybrid step: the stock decoder loop over the group's rows with the
        specialized attention and the stock MLPs (module docstring)."""
        from ...ops import attn_res

        from vllm.v1.worker.gpu import k31_ab

        runtime = self.runtime
        backbone = runtime.backbone
        if k31_ab.env("K31_HYB_NULL", "0") == "1":
            k31_ab.note("null")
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
        # Save the prefix at the next layer's BF16 add, before its post op
        # can change it again. Use live rows before MoE padding.
        delayed = getattr(self, "_prefix_snapshot", ())
        if (
            q != runtime.q
            or not prefix_snapshot.eligible_rows(q, b)
            or len(step.metadata) != len(runtime.layers)
            or backbone._aux_attn_res_stream
        ):
            delayed = ()
        residual = x.new_empty(b, backbone.num_attn_res_blocks, x.shape[1])
        prefix_sum, hidden = x, None
        pbuf = None
        if _NOPAD and self.tpmoe and b % runtime.tp:
            # One zero-padded AttnRes output buffer for every TpSharedMoe layer of the
            # step (rows past b stay zero: AttnRes writes rows < b, the MoE reads them).
            pbuf = x.new_zeros(b + (-b) % runtime.tp, x.shape[1])
        from vllm.v1.worker.gpu import k31_ab

        first_rows, last_rows = _POST_QUANT_FIRST, _POST_QUANT_LAST
        if q == 6:
            first_rows = last_rows = _POST_K5_ROWS
        post_enabled = (
            q == runtime.q
            and (b % 8 == 0 if pbuf is None else q == 6)
            and b in getattr(self, "post_quant_rows", ())
        )
        direct = getattr(self, "direct_post", None)
        if not post_enabled or direct is None or b not in direct.rows:
            direct = None
        post_scratch = (
            _pad5_scratch(pbuf) if post_enabled and pbuf is not None else None
        )
        kda_pf = getattr(self, "kda_pf", None)
        if kda_pf is not None and (
            k31_ab.env("K31_HYB_KDA_PF", _KDA_PF_DEF) != "1" or b > _KDA_PF_MAX_ROWS
        ):
            kda_pf = None
        import torch

        pre = getattr(self, "direct_pre", None)
        owner = getattr(self.tpmoe.get(1), "owner_gp", None) if self.tpmoe else None
        use_owner = (
            owner is not None
            and q == runtime.q
            and b == owner.cap * 8
            and torch.cuda.is_current_stream_capturing()
        )
        if pre is not None and use_owner:
            pre = None
        if not (
            pre is not None and direct is not None and q == runtime.q == 8
            and b in pre.rows and pbuf is None and kda_pf is None
            and len(step.metadata) == len(runtime.layers)
            and not _DIRECT_PRE.intersection(runtime.aux_layers)
            and torch.cuda.is_current_stream_capturing()
        ):
            pre = None
        pending = None
        mailbox_for = None
        mailbox_sites = {l.layer_idx for l in runtime.layers if l.use_attn_res
                         and not l.is_block_write_layer and 1 <= l.prev_valid_blocks <= 8
                         and l.layer_idx not in runtime.aux_layers and l.layer_idx not in delayed} if use_owner else ()
        width, columns = getattr(self, "columns", None) or (0, None)
        if not (
            columns is not None
            and direct is not None
            and q == runtime.q
            and b == width
            and pbuf is None
            and kda_pf is None
            and len(step.metadata) == len(runtime.layers)
            and torch.cuda.is_current_stream_capturing()
        ):
            columns = None
        try:
            for layer, md in zip(runtime.layers, step.metadata):
                index = layer.layer_idx
                attention = runtime.attention.get(index)
                want_mx = (
                    q == runtime.q and q in (6, 8)
                    and attention is not None
                    and b in attention.input_quant_rows
                    and b in attention.wide
                    and attention.fused is None
                )
                tapped = None
                if index in delayed and index in runtime.aux_layers:
                    tapped = prefix_snapshot.tap(
                        layer, hidden, residual, prefix_sum, want_mx
                    )
                    if tapped is None:
                        aux.append(
                            backbone._capture_aux_hidden_stream(
                                index - 1, prefix_sum, hidden, residual
                            )
                        )
                if mailbox_for is not None:
                    from vllm.k31_genphase.mailbox_consumer import consume
                    assert mailbox_for == index and pending is None and tapped is None
                    hidden, prefix_sum, quantized = consume(layer,hidden,prefix_sum,residual,want_mx)
                    mailbox_for = None
                elif pending is not None:
                    if pending != index or tapped is not None or want_mx != (index % 4 != 3):
                        raise RuntimeError("Unexpected direct pre consumer")
                    hidden, quantized = pre.pre(
                        layer, hidden, residual, prefix_sum, want_mx
                    )
                    pending = None
                elif tapped is not None:
                    saved, hidden, quantized = tapped
                    aux.append(saved)
                else:
                    quantized = None
                    if want_mx:
                        quantized = attention.quantize_input(hidden, residual, prefix_sum)
                    if quantized is None:
                        hidden, prefix_sum, residual = layer._pre_attn_norm(
                            hidden, residual, prefix_sum
                        )
                    else:
                        hidden = prefix_sum
                fused = False
                send = columns if index in _COLUMN_SITES else None
                partial = False
                if attention is not None and b in attention.wide:
                    caches = _caches(layer)
                    fused = attention.fused_on(b, prefix_sum, residual)
                    if fused:
                        buf = pbuf if index in self.tpmoe else None
                        hidden, prefix_sum, residual = attention.run_fused(
                            hidden, caches, md, slots, q, prefix_sum, residual, buf
                        )
                    else:
                        partial = (
                            direct is not None
                            and index in self.tpmoe
                            and b in (first_rows if index < 48 else last_rows)
                            and layer.use_attn_res
                            and not layer.is_block_write_layer
                            and 1 <= layer.prev_valid_blocks <= 8
                        )
                        hidden = attention.run_wide(
                            hidden, caches, md, slots, q, quantized,
                            partial=partial, columns=send,
                        )
                else:
                    hidden = all_reduce(layer._run_self_attn(positions, hidden))
                post = None
                if send is not None and not partial:
                    raise RuntimeError("Missing KDA column receiver")
                if partial:
                    assert direct is not None
                    post = direct.run(
                        layer, self.tpmoe[index], hidden, residual, prefix_sum,
                        columns=send is not None,
                    )
                elif (
                    post_enabled
                    and not fused
                    and index in self.tpmoe
                    and b in (first_rows if index < 48 else last_rows)
                ):
                    args = (layer, self.tpmoe[index], hidden, residual, prefix_sum)
                    post = (
                        _pad5_post(*args, post_scratch)
                        if post_scratch is not None
                        else _post_quant(*args)
                    )
                if post is not None:
                    # The fused kernel updated prefix_sum exactly once.
                    hidden = post[0]
                elif fused:
                    pass  # the fused o-projection ran the post-attention AttnRes
                elif pbuf is not None and index in self.tpmoe:
                    hidden, prefix_sum, residual = _post_attn_norm_into(
                        layer, hidden, residual, prefix_sum, pbuf
                    )
                else:
                    hidden, prefix_sum, residual = layer._post_attn_norm(
                        hidden, residual, prefix_sum
                    )
                if layer.is_moe_layer:
                    shared_input = None if post is None else post[1]
                    if pre is not None and index + 1 in _DIRECT_PRE:
                        pending = index + 1
                        hidden = self.tpmoe[index].run(
                            hidden, shared_input=shared_input, partial=True
                        )
                    elif (pbuf is None and q == runtime.q and index + 1 in mailbox_sites
                          and len(step.metadata) == len(runtime.layers)
                          and (gp_owner := getattr(self.tpmoe.get(index),"owner_gp",None)) is not None
                          and b == gp_owner.cap * 8):
                        mailbox_for = index + 1
                        hidden = self.tpmoe[index].run(hidden,shared_input=shared_input,mailbox=True)
                    else:
                        hidden = run_moe(
                            layer, hidden, self.tpmoe, pbuf, shared_input=shared_input
                        )
                    del shared_input
                    post = None
                    if kda_pf is not None:
                        nxt = self.next_layer.get(index)
                        nxt_attn = runtime.attention.get(nxt)
                        if nxt_attn is not None and b in nxt_attn.wide and kda_pf.fork(nxt):
                            k31_ab.note("kdapf")
                elif index in self.dense0 and _ab_capture_env("K31_HYB_DENSE0_TP", "0") == "1":
                    hidden = run_dense0_tp(layer.mlp, hidden, self.dense0[index])
                else:
                    hidden = run_dense(layer.mlp, hidden)
                if index + 1 in runtime.aux_layers and index + 1 not in delayed:
                    aux.append(
                        backbone._capture_aux_hidden_stream(
                            index, prefix_sum, hidden, residual
                        )
                    )
            assert mailbox_for is None
        finally:
            if context is not None:
                context.is_padding = padding
            if kda_pf is not None:
                kda_pf.join()
        if pending is not None:
            raise RuntimeError("Missing direct pre consumer")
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


# K31_HYB_KDA_PF=1 (kda_proj_build L2; K31_AB capture-time switch, default off):
# after each MoE layer, an aux-stream L2 prefetch (cutedsl/common/prefetch.py, grid
# K31_HYB_KDA_PF_GRID, default 32) of the next KDA layer's MXFP8 in_proj and o_proj
# weights and scales (57.9 MB at TP8) into the HBM-idle window between MegaMoE and the
# in_proj (17-20 us at TP8 b1-b8). One join per step: on 1 GPU a per-layer join cost
# +2.1 us/layer, a per-layer fork +0.5-0.9 (kcard_kda_proj_hyb s8). Nothing on the
# main stream waits on the prefetch before the step's end. Bitwise (no kernel change).
class KdaProjPrefetch:
    def __init__(self, runtime, grid):
        import torch

        from .prefetch import PreparedWeightRanges

        self.tables, self.events, self.pending = {}, {}, False
        self.stream = torch.cuda.Stream(
            device=getattr(runtime, "device", None) or torch.cuda.current_device()
        )
        for index, attention in runtime.attention.items():
            proj, out = attention.projection, attention.output
            if attention.kind != "kda" or not isinstance(proj, MxProjection):
                continue
            if not isinstance(out, MxProjection):
                continue
            weights = (proj.mx.weight, proj.mx.weight_scale, out.mx.weight, out.mx.weight_scale)
            self.tables[index] = PreparedWeightRanges(weights, grid=grid)
            self.events[index] = torch.cuda.Event()
        self.bytes = sum(int(t.table[:, 1].sum()) for t in self.tables.values())

    def fork(self, index):
        import cuda.bindings.driver as cuda
        import torch

        ranges = self.tables.get(index)
        if ranges is None:
            return False
        event = self.events[index]
        event.record(torch.cuda.current_stream())
        self.stream.wait_event(event)
        ranges.launch(cuda.CUstream(self.stream.cuda_stream))
        self.pending = True
        return True

    def join(self):
        import torch

        if self.pending:
            torch.cuda.current_stream().wait_stream(self.stream)
            self.pending = False


def _caches(layer):
    from .decode import caches_of

    return caches_of(layer.self_attn)
