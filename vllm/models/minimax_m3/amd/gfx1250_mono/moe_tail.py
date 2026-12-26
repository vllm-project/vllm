# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM side of the gfx1250 MoE-tail launches, after the MoE front (`front.py`).

In place of the stock routed experts + routed scale + shared add + all-reduce +
the next layer's input add + Gemma RMSNorm + MXFP8 quant, at 8 rows on TP4:

    `routed.gemm1`  AITER's grouped FlyDSL GEMM with tp_gather on the front's
                    routes and MXFP4 rows (gate_up + SwiGLU-OAI + MXFP4)
    `routed.tail`   GEMM2 + gather-reduce + routed scale + shared add + k5
                    all-reduce + residual add + next input norm + MXFP8

The next decoder layer then gets an `Mxfp8Carry`. Decided once a layer from the
model's structure: the next layer must be a MoE layer whose qkv_proj takes
MXFP8 input; the last layer and a MoE layer before a dense one keep
`MiniMaxM3MoE.forward_routed`. Plans are built eagerly, never inside a capture.
"""

from __future__ import annotations

import torch

from .launches import ROWS

HIDDEN = 6144


class TailPlan:
    __slots__ = ("ops", "bufs", "norm", "scale", "limit", "nid")


def routed_refusal(moe) -> str | None:
    """Why the routed experts are not the AITER MXFP4 W4A4 backend the
    launches read, or None."""
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
        AiterW4A4ExpertsMonolithic,
    )

    routed = getattr(moe.experts, "routed_experts", moe.experts)
    if getattr(routed, "expert_map", None) is not None:
        return "expert parallelism (expert map)"
    if getattr(routed, "apply_router_weight_on_input", False):
        return "router weight on input"
    kernel = getattr(getattr(routed, "quant_method", None), "moe_kernel", None)
    fe = getattr(kernel, "fused_experts", None)
    if not isinstance(fe, AiterW4A4ExpertsMonolithic):
        return f"routed experts run {type(fe).__name__}, not AITER's MXFP4 W4A4"
    if not fe.preshuffle_weights:
        return "routed expert weights are not preshuffled"
    qc = fe.quant_config
    if qc is not None and (qc.w1_bias is not None or qc.w2_bias is not None):
        return "routed expert biases"
    return None


def _build(launches, layer) -> TailPlan:
    """Raises ValueError (why) when the tail cannot serve this layer."""
    from . import moe_tail_ar, routed

    if launches.tail_why is not None:
        raise ValueError(launches.tail_why)
    model = launches.model
    nid = layer.layer_id + 1
    if nid >= model.end_layer:
        raise ValueError("last layer: the model's final norm stays on the stock path")
    nxt = model.layers[nid]
    if not nxt.is_moe_layer:
        raise ValueError("next layer is dense")
    if not nxt.fuse_input_norm_mxfp8:
        raise ValueError("next layer's qkv_proj does not take MXFP8 input")
    norm = nxt.input_layernorm
    if norm.weight.dtype != torch.bfloat16 or tuple(norm.weight.shape) != (HIDDEN,):
        raise ValueError("next input norm weight is not bf16 [6144]")
    k5 = launches.k5
    if k5["slot"] != k5["max_rows"] * moe_tail_ar.LY.ROW_PACKS or k5["max_rows"] < ROWS:
        raise ValueError("the k5 context does not fit the launch")
    moe = layer.block_sparse_moe
    r = getattr(moe.experts, "routed_experts", moe.experts)
    p = TailPlan()
    p.ops = routed.expert_operands(
        r.w13_weight, r.w2_weight, r.w13_weight_scale, r.w2_weight_scale
    )
    p.norm, p.nid = norm, nid
    p.scale = float(moe.routed_scaling_factor)
    p.limit = float(moe.shared_experts.swiglu_limit)
    dev = moe.gate.weight.device
    p.bufs = routed.step_buffers(dev)
    moe_tail_ar.grouped_scratch(dev, routed.CONTIGUOUS_M)  # armed outside capture
    return p


def prepare(launches, layer) -> None:
    """`front._build` (eager, outside any capture), once a layer."""
    try:
        launches.tail_plans[id(layer)] = _build(launches, layer)
    except ValueError as e:
        launches.tail_plans[id(layer)] = None
        launches.log_once(
            str(e), "MiniMax-M3 gfx1250 MoE tail: stock path for some layers (%s)", e
        )
        return
    launches.log_once(
        "tail",
        "MiniMax-M3 gfx1250 MoE tail: GEMM1 + one launch for GEMM2 + gather + "
        "scale + shared add + all-reduce + next input norm + MXFP8 at %d rows",
        ROWS,
    )


def run(launches, layer, outs, res: torch.Tensor):
    """After the front launch: `outs` its routes / MXFP4 rows / shared output,
    `res` its residual output. Returns (Mxfp8Carry, residual) for the next
    layer, or None (no plan for this layer)."""
    p = launches.tail_plans.get(id(layer))
    if p is None:
        return None
    from ..glue.carry import Mxfp8Carry
    from . import routed

    routed.gemm1(outs.xq, outs.xs, p.ops, outs.topk_ids, p.bufs, swiglu_limit=p.limit)
    x_q, res_out, x_s = routed.tail(
        p.ops,
        p.bufs,
        outs.topk_ids,
        outs.topk_weights,
        outs.shared,
        p.scale,
        res,
        p.norm.weight,
        p.norm.variance_epsilon,
        launches.k5,
        fp8_out=True,
    )
    carry = Mxfp8Carry(x_q.view(torch.float8_e4m3fn), x_s.view(torch.uint8), res_out)
    return carry, res_out
