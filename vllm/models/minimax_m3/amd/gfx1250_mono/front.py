# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM side of the gfx1250 MoE-front launch (`mf.flydsl_mf`).

At exactly 8 rows on TP4 a MoE decoder layer's sparse attention hands over its
output before o_proj (bf16, or the MXFP8 its decode kernel writes for o_proj),
and one launch runs o_proj, AITER's k5 one-shot all-reduce + residual add +
Gemma RMSNorm, the router (biased sigmoid top-4, renormalized, plus the MXFP4
rows of the routed input) and the shared expert. Then either the MoE-tail
launches (`moe_tail.py`) finish the layer, or the routed experts run on the
launch's routes (`MiniMaxM3MoE.forward_routed`).
"""

from __future__ import annotations

import ctypes
import importlib

import torch

from . import moe_tail
from .launches import ROWS

HIDDEN, QK, EXPERTS, SHARED_I = 6144, 2048, 128, 768


class FrontLayer:
    """A layer's launch table, its outputs and what the table points at."""

    __slots__ = ("table", "outs", "keep", "scratch", "expert_map")

    def __init__(self, table, outs, keep, scratch, expert_map):
        self.table, self.outs, self.keep, self.scratch = table, outs, keep, scratch
        self.expert_map = expert_map


def k5_context() -> dict | None:
    """AITER's k5 one-shot all-reduce context (`CustomAllreduce._k5_ctx`, the
    four inboxes, this rank's counters and slot), or None without one."""
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_custom_all_reduce_enabled():
        return None
    ar = rocm_aiter_ops.get_aiter_allreduce()
    if ar is None or ar.disabled:
        return None
    ca = getattr(ar, "aiter_ca", None)
    ctx = int(getattr(ca, "_k5_ctx", 0) or 0) if ca is not None else 0
    if not ctx:
        return None
    # k5ar::Ctx: int rank, int64 max_rows, int64 slot, char* inbox[4], uint32* ctr
    w = [
        int.from_bytes(ctypes.string_at(ctx + o, 8), "little") for o in range(0, 64, 8)
    ]
    car = importlib.import_module("aiter.dist.device_communicators.custom_all_reduce")
    return dict(
        inbox=w[3:7],
        ctr=w[7],
        slot=w[2],
        rank=w[0] & 0xFFFFFFFF,
        max_rows=w[1],
        maxit=int(getattr(car, "_K5_AR_MAXIT", 20000000)),
    )


def _is_flydsl_mxfp8(lin, n: int, k: int) -> bool:
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )

    from ..model import _mxfp8_linear_kernel

    w, s = getattr(lin, "weight", None), getattr(lin, "weight_scale", None)
    return (
        isinstance(_mxfp8_linear_kernel(lin), AiterFlyDSLMxfp8LinearKernel)
        and w is not None
        and s is not None
        and tuple(w.shape) == (n, k)
        and w.dtype == torch.float8_e4m3fn
        and tuple(s.shape) == (n, k // 32)
        and w.is_contiguous()
        and s.is_contiguous()
    )


def refusal(layer) -> str | None:
    """Why the launch cannot serve this layer, or None. Structure only."""
    if not getattr(layer, "is_moe_layer", False):
        return "not a MoE layer"
    if layer._m3_glue is not None:
        return "the decode glue runs this layer"
    attn = layer.self_attn
    if not hasattr(attn, "indexer"):
        return "not a sparse-attention layer"
    moe, norm = layer.block_sparse_moe, layer.post_attention_layernorm
    se = moe.shared_experts
    if se is None or moe.use_aiter_moe_fse:
        return "no separate shared expert"
    if not _is_flydsl_mxfp8(attn.o_proj, HIDDEN, QK):
        return "o_proj is not AITER's FlyDSL MXFP8 [6144, 2048]"
    if not _is_flydsl_mxfp8(se.gate_up_proj, 2 * SHARED_I, HIDDEN) or (
        not _is_flydsl_mxfp8(se.down_proj, HIDDEN, SHARED_I)
    ):
        return "shared expert is not AITER's FlyDSL MXFP8 [1536, 6144] / [6144, 768]"
    if (se.swiglu_alpha, se.swiglu_beta, se.swiglu_limit) != (1.702, 1.0, 7.0):
        return "shared expert activation is not SwiGLU-OAI(1.702, 1, 7)"
    if tuple(moe.gate.weight.shape) != (EXPERTS, HIDDEN) or (
        moe.e_score_correction_bias.numel() != EXPERTS
    ):
        return "router is not [128, 6144] with a bias"
    if norm.weight.dtype != torch.bfloat16 or tuple(norm.weight.shape) != (HIDDEN,):
        return "post-attention norm weight is not bf16 [6144]"
    return moe_tail.routed_refusal(moe)


def _build(launches, layer) -> FrontLayer | None:
    """The layer's launch table and outputs, built once outside graph capture."""
    why = refusal(layer)
    if why is None and launches.k5 is None:
        launches.k5 = k5_context()
        if launches.k5 is None:
            why = "AITER's k5 all-reduce context is not set up"
    if why is not None:
        launches.log_once(why, "MiniMax-M3 gfx1250 MoE front: stock path (%s)", why)
        return None
    from . import mf

    moe = layer.block_sparse_moe
    gu, dn = moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj
    dev = moe.gate.weight.device
    keep = (
        moe.gate.weight.data.to(torch.bfloat16).contiguous(),
        moe.e_score_correction_bias.data.float().contiguous(),
        gu.weight.data.view(torch.uint8),
        gu.weight_scale.data.view(torch.uint8),
        dn.weight.data.view(torch.uint8),
        dn.weight_scale.data.view(torch.uint8),
    )
    scratch = mf.mf_scratch(dev, build=("bq",))
    outs = mf.MfOutputs(dev)
    table = mf.mf_table(*keep, outs, scratch, num_valid_rows=None)
    launches.log_once(
        "front",
        "MiniMax-M3 gfx1250 MoE front: one launch for o_proj + all-reduce + norm + "
        "router + shared expert at %d rows",
        ROWS,
    )
    moe_tail.prepare(launches, layer)
    emap = torch.arange(EXPERTS, dtype=torch.int32, device=dev)
    return FrontLayer(table, outs, keep, scratch, emap)


def takes(launches, layer, residual) -> bool:
    """Whether this call runs the launch. Shapes only, so every rank agrees."""
    if residual is None or residual.dim() != 2 or residual.dtype != torch.bfloat16:
        return False
    if tuple(residual.shape) != (ROWS, HIDDEN):
        return False
    from vllm.forward_context import get_forward_context
    from vllm.v1.worker.ubatching import dbo_enabled

    if dbo_enabled():
        return False
    key = id(layer)
    if key not in launches.front_layers:
        if torch.cuda.is_current_stream_capturing():
            # tables are built by an eager call (the warm-up before a capture)
            launches.log_once(
                "front-capture",
                "MiniMax-M3 gfx1250 MoE front: first met inside a graph capture; "
                "stock path there",
            )
            return False
        launches.front_layers[key] = _build(launches, layer)
    if launches.front_layers[key] is None:
        return False
    # The memory-profiling run has no caches bound yet: the attention returns
    # zeros there, so the stock path runs.
    slots = get_forward_context().slot_mapping
    return isinstance(slots, dict) and layer.self_attn.layer_name in slots


def run(launches, layer, attn_out, residual):
    """`attn_out`: the attention output before o_proj, bf16 [8, 2048] or its
    MXFP8 `QuantizedActivation`. Returns what `MiniMaxM3DecoderLayer.forward`
    returns."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    from . import mf

    if isinstance(attn_out, QuantizedActivation):
        x_q, x_s = attn_out.data, attn_out.scale
    else:
        x_q, x_s = mxfp8_e4m3_quantize(attn_out.contiguous())
    st = launches.front_layers[id(layer)]
    k5 = launches.k5
    o_proj, norm = layer.self_attn.o_proj, layer.post_attention_layernorm
    _, res_out = mf.flydsl_mf(
        x_q,
        x_s.contiguous().view(torch.uint8),
        o_proj.weight,
        o_proj.weight_scale,
        residual.contiguous(),
        norm.weight,
        norm.variance_epsilon,
        k5["inbox"],
        k5["ctr"],
        k5["slot"],
        k5["rank"],
        st.table,
        max_rows=k5["max_rows"],
        maxit=k5["maxit"],
        roles=7,  # o_proj + all-reduce + norm, router, whole shared expert
        bq=True,
    )
    tailed = moe_tail.run(launches, layer, st.outs, res_out)
    if tailed is not None:
        return tailed
    outs = st.outs
    h = layer.block_sparse_moe.forward_routed(
        outs.topk_weights,
        outs.topk_ids,
        (outs.xq, outs.xs),
        st.expert_map,
        outs.shared,
    )
    return h, res_out
