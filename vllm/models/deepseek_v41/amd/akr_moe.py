# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 MoE block on amd_kernels: routes `router`, `draft_router` and
`shared_expert`.

router / draft_router: gate GEMM, sqrt-softplus, correction bias, top-k,
    renormalize and routed scaling in one entry (`moe.prepare_router_topk`),
    for the target layers (384 experts, top 6) and the DSpark draft layers
    (128 experts, top 3).
shared_expert: the shared expert's gate_up and clamped SiLU-mul as MXFP8 for
    the `mhc_ffn` epilogue (shared down + routed add + FFN post-mix);
    `SHARED_PLAN` picks per static row count which gate_up runs. Standalone the
    stock chain on the FFN seam's MXFP8 copy wins at every row count, so the
    route only serves the epilogue.

While any of these routes is on, a MegaMoE layer runs its shared expert after
the routed experts on the same stream: beside MegaMoE's persistent,
spin-waiting stage-1 kernel the overlapped gate_up GEMM stalled both for
1.3-13.7 ms per occurrence on DEP8 decode.
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import covered
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.utils import refill_derived
from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
from vllm.models.deepseek_v41.amd.akr_routes import (
    ROUTES,
    decode_rows,
    prepared,
    quant_activation,
    stock_mxfp8,
)

logger = init_logger(__name__)


# (largest row count, gate_up plan) for the `mhc_ffn` epilogue (up to its 192
# rows), from a graph-replay benchmark of the shared-expert chain on MI355X:
# "swiglu": amd_kernels gate_up with the clamped SiLU-mul + MXFP8 epilogue
# "stock":  the stock gate_up, then the amd_kernels clamped SiLU-mul + MXFP8
# The stock down projection reads the MXFP8 activation in every plan.
SHARED_PLAN: tuple[tuple[int, str], ...] = (
    (16, "swiglu"),
    (192, "stock"),
)
# the gate_up epilogue reads MXFP8 input codes only up to this row count
SWIGLU_CODES_MAX_ROWS = 16


def shared_plan(m: int) -> str | None:
    for bound, plan in SHARED_PLAN:
        if m <= bound:
            return plan
    return None


def shared_takes_codes(m: int) -> bool:
    """Whether the shared expert reads the FFN seam's MXFP8 codes at `m` rows."""
    plan = shared_plan(m)
    return plan == "stock" or (plan == "swiglu" and m <= SWIGLU_CODES_MAX_ROWS)


def router_topk(moe, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
    """fp32 top-k weights, int32 expert ids and whether those ids are already
    EPLB physical slots, or None for the stock router."""
    from vllm.model_executor.layers.fused_moe.router.base_router import (
        get_moe_padding_mask,
    )

    router = moe.akr_router
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.stride(1) != 1
        or not decode_rows(x.shape[0])
        or not covered(router.op, router.blocker(x))
    ):
        return None
    pad = get_moe_padding_mask(x.shape[0])
    # The router maps to EPLB replicas and records their load in its top-k
    # kernel, which saves MegaMoE's separate placement launch per layer.
    eplb = moe.experts.router_eplb_args() if getattr(router, "eplb", False) else None
    kwargs = {}
    if eplb is not None:
        kwargs["eplb"] = eplb
        logger.info_once("amd_kernels router: EPLB placement in the router")
    topk_weights, topk_ids = router(
        x,
        float(moe.routed_scaling_factor),
        is_padding=None if pad is None else pad.contiguous(),
        **kwargs,
    )
    return topk_weights, topk_ids, eplb is not None


class SharedExpert:
    """`DeepseekV4MLP.akr`: the shared-expert route of one MoE layer. The down
    projection stays the stock linear, on the MXFP8 activation."""

    def __init__(self, mlp, gate_up) -> None:
        self.gate_up = gate_up  # `prepare_mxfp8_gate_up_swiglu_mxfp8` handle
        self.limit = mlp.act_fn.swiglu_limit

    def serves(self, m: int) -> bool:
        return shared_plan(m) is not None

    def activation(
        self, mlp, x: torch.Tensor, x_quant: QuantizedActivation | None
    ) -> QuantizedActivation | None:
        """gate_up and the clamped SiLU-mul as MXFP8, or None for the stock
        chain."""
        from amd_kernels.activation import (
            clamp_silu_mul_mxfp8,
            clamp_silu_mul_mxfp8_blocker,
        )

        m = x.shape[0]
        plan = shared_plan(m)
        if (
            plan is None
            or x.dtype != torch.bfloat16
            or x.dim() != 2
            or not x.is_contiguous()
        ):
            return None
        out = None
        if plan == "swiglu":
            gate_up = self.gate_up
            if x_quant is not None and m <= SWIGLU_CODES_MAX_ROWS:
                args: tuple = (x_quant.data, x_quant.scale)
            else:
                args = (x,)
            if covered(gate_up.op, gate_up.blocker(*args)):
                out = gate_up(*args)
        if out is None:
            gate_up, _ = mlp.gate_up_proj(x if x_quant is None else x_quant)
            if not covered(
                "clamp_silu_mul_mxfp8", clamp_silu_mul_mxfp8_blocker(gate_up)
            ):
                return None
            out = clamp_silu_mul_mxfp8(gate_up, self.limit)
        codes, scale = out
        return quant_activation(codes, scale, x.dtype)

    def chain(
        self, mlp, x: torch.Tensor, x_quant: QuantizedActivation | None
    ) -> torch.Tensor | None:
        """`activation` and the stock down projection (the unfused form of the
        `mhc_ffn` epilogue's input; tests and warm-up)."""
        act = self.activation(mlp, x, x_quant)
        if act is None:
            return None
        out, _ = mlp.down_proj(act)
        return out

    def warmup(self, mlp) -> None:
        from amd_kernels.activation import warmup_clamp_silu_mul_mxfp8

        weight = self.gate_up.weight
        hidden = weight.shape[1]
        warmup_clamp_silu_mul_mxfp8(weight.shape[0] // 2, weight.device)
        for bound, _ in SHARED_PLAN:
            x = torch.zeros(bound, hidden, dtype=torch.bfloat16, device=weight.device)
            self.chain(mlp, x, None)
            if bound <= SWIGLU_CODES_MAX_ROWS:
                codes = torch.zeros(
                    bound, hidden, dtype=torch.float8_e4m3fn, device=weight.device
                )
                scale = torch.full(
                    (bound, hidden // 32), 127, dtype=torch.uint8, device=weight.device
                )
                self.chain(mlp, x, quant_activation(codes, scale, x.dtype))


def wants_x_quant(moe, m: int) -> bool:
    """Whether the FFN seam should also emit MXFP8 codes for `moe` at `m` rows:
    the fused EP8 experts read them, and so does the shared expert where its
    gate_up runs on codes (the route's plan, or the stock linear where the
    route does not serve)."""
    from vllm.models.deepseek_v41.amd import akr_experts

    if akr_experts.serves(getattr(moe, "experts", None), m):
        return True
    shared = getattr(moe, "shared_experts", None)
    if shared is None:
        return False
    if shared.akr is not None and shared.akr.serves(m):
        return shared_takes_codes(m)
    return _stock_takes_codes(shared)


def _stock_takes_codes(mlp) -> bool:
    """Whether the stock shared expert's gate_up reads an attached MXFP8 copy."""
    takes = getattr(mlp, "_akr_gate_up_codes", None)
    if takes is None:
        takes = mlp._gateup_scale is None and takes_rocm_mxfp8_input(mlp.gate_up_proj)
        mlp._akr_gate_up_codes = takes
    return takes


def forward_parts(
    moe,
    x: torch.Tensor,
    input_ids: torch.Tensor | None,
    x_quant: QuantizedActivation | None,
) -> tuple[torch.Tensor, QuantizedActivation] | None:
    """The routed output and the shared expert's MXFP8 activation, for a caller
    that runs the shared down projection in its own epilogue. None, having done
    nothing, where the shared-expert route does not serve."""
    shared = moe.shared_experts
    if not moe.use_mega_moe or shared is None or shared.akr is None:
        return None
    act = shared.akr.activation(shared, x, x_quant)
    if act is None:
        return None
    return moe._forward_mega_moe_routed(x, input_ids, x_quant), act


def _router(moe):
    from amd_kernels.moe import prepare_router_topk

    gate = moe.gate
    bias = gate.e_score_correction_bias
    if (
        gate.weight.dtype != torch.bfloat16
        or bias is None
        or bias.dtype != torch.float32
        or gate.tid2eid is not None
        or moe.scoring_func != "sqrtsoftplus"
        or not moe.renormalize
        # vision tokens pick experts with bias_vl, which the kernel lacks
        or (gate.bias_vl is not None and not _language_model_only())
    ):
        return None
    return prepare_router_topk(gate.weight.data, bias.data, moe.n_activated_experts)


def _language_model_only() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    mm = None if cfg is None else cfg.model_config.multimodal_config
    return bool(mm is not None and mm.language_model_only)


def _shared_gate_up(mlp):
    from amd_kernels.activation import clamp_silu_mul_mxfp8_shapes
    from amd_kernels.gemm import prepare_mxfp8_gate_up_swiglu_mxfp8

    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    stock = stock_mxfp8(mlp.gate_up_proj)
    # the entries clamp SwiGLU at 10; the stock down reads MXFP8 codes as is
    if (
        stock is None
        or not isinstance(mlp.act_fn, SiluAndMulWithClamp)
        or mlp.act_fn.swiglu_limit != 10.0
        or not takes_rocm_mxfp8_input(mlp.down_proj)
        or not stock[0].is_cuda
        or stock[0].shape[0] // 2 not in clamp_silu_mul_mxfp8_shapes()
    ):
        return None
    w, scale, shuffled = stock
    return prepare_mxfp8_gate_up_swiglu_mxfp8(w, scale, weight_preshuffled=shuffled)


def post_load(model, draft: bool) -> None:
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP, DeepseekV4MoE

    is_reload = getattr(model, "_akr_post_load_done", False)
    route = "draft_router" if draft else "router"
    routers = shared = 0
    first_shared = None
    for mod in model.modules():
        if isinstance(mod, DeepseekV4MoE) and mod.use_mega_moe:
            # any MoE route on: the shared expert runs serially (see above)
            mod.akr_serial_shared = True
            if ROUTES.on(route):
                if is_reload and mod.akr_router is not None:
                    from amd_kernels.moe import router_shuffle_gate

                    # Reload only re-shuffles gate weights; skip 61x kernel warmups.
                    mod.akr_router.weight.copy_(
                        router_shuffle_gate(
                            mod.gate.weight.data, mod.n_activated_experts
                        )
                    )
                    if (
                        mod.akr_router.bias.data_ptr()
                        != mod.gate.e_score_correction_bias.data.data_ptr()
                    ):
                        mod.akr_router.bias.copy_(mod.gate.e_score_correction_bias.data)
                else:
                    refill_derived(mod, "akr_router", prepared(route, _router(mod)))
                routers += mod.akr_router is not None
        elif isinstance(mod, DeepseekV4MLP) and ROUTES.on("shared_expert"):
            gate_up = prepared("shared_expert", _shared_gate_up(mod))
            if gate_up is not None:
                if mod.akr is None:
                    mod.akr = SharedExpert(mod, gate_up)
                else:
                    refill_derived(mod.akr, "gate_up", gate_up)
                shared += 1
                first_shared = first_shared or mod
    if first_shared is not None and not is_reload:
        first_shared.akr.warmup(first_shared)
    logger.info(
        "amd_kernels MoE block (%s): %s on %d layers, shared expert on %d",
        "draft" if draft else "target",
        route,
        routers,
        shared,
    )
    if not draft and ROUTES.on("router") and routers == 0:
        ROUTES.fail("router", "no sqrt-softplus router the entry covers")
    if not draft and ROUTES.on("shared_expert") and shared == 0:
        ROUTES.fail("shared_expert", "no FP8 clamped-SwiGLU shared expert")
