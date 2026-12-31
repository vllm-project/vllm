# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `fused_ep8`: DeepSeek-V4.1-Flash's routed experts under EP8 as one
persistent amd_kernels launch per rank (MXFP8 quant, dispatch, GEMM1 with
clamped SwiGLU, GEMM2, combine), behind `DeepseekV4AiterMegaMoEExperts`
(`moe.prepare_expert_parallel`).

The kernel reads the tensors MegaMoE already holds (no copy, so EPLB's in-place
weight migration covers it too), and MegaMoE stays the fallback of every call.
Dispatch and combine are collective: the branch is decided on the DP-group
maximum row count of the step, so all EP ranks take the same one; above
`MAX_ROWS` rows per rank MegaMoE runs. Building the expert-parallel context and
its warm-up are collectives too; both run at load on every rank in the same
order, before graph capture.

Route `fused_ep8_shared` (target layers): the layer's FP8 shared expert (E4M3
with E8M0 scales per 32 x 32 block or per row) runs in the same launch, so the
call returns routed + shared and the MoE block skips its own shared expert. The
kernel takes it on MXFP8 rows up to its bound (`ExpertParallel.
runs_shared_expert`, on the DP-group maximum as above); other calls run the
routed experts alone and the MoE block runs the stock shared expert. Its
context takes no bf16 rows, so the route fails at load unless every target
layer's MoE input is MXFP8 codes on every call. The kernel's weights hold the
routed experts followed by the shared one, and the MegaMoE tensors become views
of them, so the routed bytes stay single.

`kernel_config.amd_kernels.fused_ep8_fp8_return` (experimental, target
layers): the calls in the kernel's 128-row tier return the routed rows as
MXFP8 (`ExpertParallel(fp8_return=True)`); a context that cannot is built
without it. `kernel_config.amd_kernels.fused_ep8_fp4_dispatch` (experimental,
target layers): the calls above the kernel package's bound (DP-group maximum
rows per rank, the kernel's rows hint) send the routed rows as MXFP4
(`ExpertParallel(fp4_dispatch=True)`); a context that cannot is built without
it. `kernel_config.amd_kernels.fused_ep8_fp4_gemm2` (experimental, with
`fused_ep8_fp4_dispatch`): those calls also run the routed experts' second
GEMM as FP4 x FP4 on MXFP4 activations (`ExpertParallel(fp4_gemm2=True)`); a
context that cannot is built without it.
"""

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import dp_max_tokens
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.utils import refill_derived
from vllm.models.deepseek_v41.amd.akr_routes import (
    MAX_ROWS,
    ROUTES,
    SWIGLU_LIMIT,
    decode_rows,
    stock_mxfp8,
)

logger = init_logger(__name__)

# the kernel's expert weights, in `ExpertWeights` field order
_FIELDS = ("w13", "w13_scale", "w2", "w2_scale")


class FusedEp8:
    """`DeepseekV4AiterMegaMoEExperts.akr` of one layer. `routed`: the routed
    experts. `routed_and_shared` (route `fused_ep8_shared`): the routed experts
    followed by the shared one."""

    def __init__(self, ep, routed, routed_and_shared=None) -> None:
        self.ep = ep
        self.routed = routed
        self.routed_and_shared = routed_and_shared


def serves(experts, m: int) -> bool:
    return (
        getattr(experts, "akr", None) is not None
        and decode_rows(m)
        and dp_max_tokens(m) <= MAX_ROWS
    )


def runs_shared_expert(experts, m: int, x_quant: QuantizedActivation | None) -> bool:
    """Whether the fused call of `experts` on `m` rows also runs the shared
    expert, so the MoE block must not."""
    st = getattr(experts, "akr", None)
    return (
        st is not None
        and st.routed_and_shared is not None
        and x_quant is not None
        and serves(experts, m)
        and st.ep.runs_shared_expert(st.routed_and_shared, m, dp_max_tokens(m))
    )


def forward(
    experts,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_quant: QuantizedActivation | None,
) -> torch.Tensor | None:
    m = hidden_states.shape[0]
    if not serves(experts, m):
        return None
    st = experts.akr
    x, x_scale = (
        (hidden_states, None) if x_quant is None else (x_quant.data, x_quant.scale)
    )
    weights = (
        st.routed_and_shared if runs_shared_expert(experts, m, x_quant) else st.routed
    )
    return st.ep(
        x, x_scale, weights, topk_weights, topk_ids, rows_hint=dp_max_tokens(m)
    )


# expert-parallel contexts of this process, by layer geometry and whether
# their calls may run the shared expert
_contexts: dict[tuple[int, ...], Any] = {}


def post_load(model, draft: bool) -> None:
    """Attach the kernel to every eligible layer and build the expert-parallel
    context (collectives: same order on every rank, before graph capture)."""
    from vllm.distributed import get_ep_group
    from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts
    from vllm.models.deepseek_v41.amd.mono.common.peer_memory import tp_agree

    layers = []
    for experts in model.modules():
        if not isinstance(experts, DeepseekV4AiterMegaMoEExperts):
            continue
        if not experts._capacities:
            why = "not finalized"
        elif experts.fuse_shared_expert:
            why = "the shared expert is fused into the routed experts"
        elif experts.swiglu_limit not in (0.0, SWIGLU_LIMIT):
            why = f"SwiGLU limit {experts.swiglu_limit}"
        elif experts.quant != "a8w4":
            why = f"{experts.quant} activations (fused_ep8 runs a8w4)"
        else:
            why = None
            layers.append(experts)
        if why is not None:
            logger.info_once(
                "amd_kernels fused_ep8 off for %s: %s", experts.prefix, why
            )
    if not layers:
        if not draft:
            ROUTES.fail("fused_ep8", "no eligible MegaMoE layer")
        return
    # only the target tries the shared expert: ROUTES is process-wide, and the
    # draft must not take the route out
    shared = not draft and ROUTES.on("fused_ep8_shared")
    decoders = _decoder_layers(model) if shared else {}
    if shared and (why := _fused_ep8_shared_blocker(layers, decoders)) is not None:
        ROUTES.fail("fused_ep8_shared", why)
        shared = False
    first = layers[0]
    fp8_return = not draft and _option("fused_ep8_fp8_return")
    fp4_dispatch = not draft and _option("fused_ep8_fp4_dispatch")
    fp4_gemm2 = not draft and _option("fused_ep8_fp4_gemm2")
    if fp4_gemm2 and not fp4_dispatch:
        logger.warning(
            "amd_kernels fused_ep8: fused_ep8_fp4_gemm2 needs fused_ep8_fp4_dispatch"
        )
        fp4_gemm2 = False
    ctx = _context(first, shared, fp8_return, fp4_dispatch, fp4_gemm2)
    if fp4_gemm2 and isinstance(ctx, str):
        logger.warning("amd_kernels fused_ep8: no FP4 x FP4 GEMM2 (%s)", ctx)
        fp4_gemm2 = False
        ctx = _context(first, shared, fp8_return, fp4_dispatch)
    if fp4_dispatch and isinstance(ctx, str):
        logger.warning("amd_kernels fused_ep8: no MXFP4 dispatch (%s)", ctx)
        fp4_dispatch = False
        ctx = _context(first, shared, fp8_return)
    if fp8_return and isinstance(ctx, str):
        logger.warning("amd_kernels fused_ep8: no MXFP8 return (%s)", ctx)
        fp8_return = False
        ctx = _context(first, shared, False)
    if shared and isinstance(ctx, str):
        ROUTES.fail("fused_ep8_shared", ctx)
        shared = False
        ctx = _context(first, False, False)
    if isinstance(ctx, str):
        logger.info("amd_kernels fused_ep8: stock path (%s)", ctx)
        if not draft:
            ROUTES.fail("fused_ep8", ctx)
        return
    routed_and_shared: dict[int, Any] = {}
    if shared:
        try:
            for experts in layers:
                routed_and_shared[id(experts)] = _attach_shared(
                    experts, decoders[id(experts)].ffn
                )
                # the new tensors are larger than the freed ones, which the
                # load's allocator split limit does not reuse: return them now
                torch.accelerator.empty_cache()
        except Exception as e:
            logger.warning(
                "amd_kernels fused_ep8_shared: %s: %s: %s",
                experts.prefix,
                type(e).__name__,
                e,
            )
            routed_and_shared = {}
        # whether a call runs the shared expert must be decided alike on every
        # rank
        if not tp_agree(bool(routed_and_shared), get_ep_group().cpu_group):
            ROUTES.fail(
                "fused_ep8_shared", "the shared expert did not attach on every rank"
            )
            routed_and_shared = {}
    for experts in layers:
        w = routed_and_shared.get(id(experts))
        refill_derived(
            experts,
            "akr",
            FusedEp8(ctx, _weights(experts) if w is None else w.routed(), w),
        )
    # with the shared expert, the warm-up also covers the routed-only calls
    w = first.akr.routed_and_shared
    ctx.warm_up(first.akr.routed if w is None else w)
    logger.info(
        "amd_kernels fused_ep8 on %d layers, fused shared expert on %d%s%s%s",
        len(layers),
        len(routed_and_shared),
        ", MXFP8 return in the 128-row tier" if fp8_return else "",
        ", MXFP4 dispatch" if fp4_dispatch else "",
        ", FP4 x FP4 GEMM2" if fp4_gemm2 else "",
    )


def _option(name: str) -> bool:
    """The boolean `kernel_config.amd_kernels.<name>` of the current vLLM
    config (off without one)."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    akr = None if cfg is None else cfg.kernel_config.amd_kernels
    return akr is not None and getattr(akr, name)


def _context(
    first,
    shared: bool,
    fp8_return: bool = False,
    fp4_dispatch: bool = False,
    fp4_gemm2: bool = False,
) -> Any:
    """`moe.prepare_expert_parallel` for the layers' geometry (a collective:
    every rank gets the same answer from the same static arguments); with
    `shared`, the context whose calls may also run the shared expert; with
    `fp8_return`, the one whose 128-row-tier calls return MXFP8 rows; with
    `fp4_dispatch`, the one whose calls above its bound send MXFP4 rows; with
    `fp4_gemm2`, whose those calls also run GEMM2 as FP4 x FP4."""
    from amd_kernels.moe import prepare_expert_parallel

    from vllm.distributed import get_ep_group

    key = (
        first.hidden_size,
        first.intermediate_size,
        first.top_k,
        first.num_local_experts,
        shared,
        fp8_return,
        fp4_dispatch,
        fp4_gemm2,
    )
    if key not in _contexts:
        ep = get_ep_group()
        _contexts[key] = prepare_expert_parallel(
            ep.rank_in_group,
            ep.world_size,
            ep.cpu_group,
            torch.device("cuda", torch.accelerator.current_device_index()),
            hidden=first.hidden_size,
            inter=first.intermediate_size,
            top_k=first.top_k,
            experts_per_rank=first.num_local_experts,
            max_tokens=MAX_ROWS,
            shared_expert=shared,
            **({"fp8_return": True} if fp8_return else {}),
            **({"fp4_dispatch": True} if fp4_dispatch else {}),
            **({"fp4_gemm2": True} if fp4_gemm2 else {}),
        )
    return _contexts[key]


def _params(experts) -> tuple[torch.nn.Parameter, ...]:
    return (
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
    )


def _weights(experts, shared=None) -> Any:
    """`moe.fused_ep_expert_weights` on views of the MegaMoE tensors AITER
    already shuffled (no copy); with `shared`, followed by that FP8 shared
    expert (new tensors)."""
    from amd_kernels.moe import fused_ep_expert_weights

    return fused_ep_expert_weights(
        *(p.data.view(torch.uint8) for p in _params(experts)),
        world=experts.ep_size,
        top_k=experts.top_k,
        hidden=experts.hidden_size,
        inter=experts.intermediate_size,
        shuffled=True,
        shared_expert=shared,
    )


def _decoder_layers(model) -> dict[int, Any]:
    """The decoder layers, by `id(layer.ffn.experts)`."""
    inner: Any = getattr(model, "model", None)
    return {
        id(layer.ffn.experts): layer
        for layer in getattr(inner, "layers", ())
        if hasattr(getattr(layer, "ffn", None), "experts")
    }


def _fused_ep8_shared_blocker(layers, decoders) -> str | None:
    """None when every layer's shared expert fits the kernel and its MoE input
    is MXFP8 codes, else the first reason. All or none, on static shapes and
    config, so alike on every rank."""
    for experts in layers:
        layer = decoders.get(id(experts))
        if layer is None:
            return f"{experts.prefix}: no decoder layer"
        why = _shared_expert_blocker(layer.ffn) or _moe_input_blocker(layer)
        if why is not None:
            return f"{experts.prefix}: {why}"
    return None


def _moe_input_blocker(layer) -> str | None:
    """None when the MoE block of decoder `layer` takes MXFP8 codes on every
    call (a pool with the shared expert takes no bf16 rows), else why not. The
    amd_kernels mHC seam writes them and the stock FFN seam it falls back to
    too, but the mHC overlap seam does not, so where that may run the
    amd_kernels seam must cover its row counts."""
    from vllm.models.deepseek_v41.amd import akr_mhc
    from vllm.models.deepseek_v41.amd.mhc import MHC_OVERLAP_MAX_TOKENS

    if layer.akr_mhc is None or not layer.ffn_seam_mxfp8:
        return "the MoE input is not MXFP8 codes (no amd_kernels MXFP8 FFN seam)"
    if layer.mhc_overlap is not None and not (
        ROUTES.on("mhc_seam")
        and all(akr_mhc.seam_rows_ok(m) for m in range(1, MHC_OVERLAP_MAX_TOKENS + 1))
    ):
        return "the MoE input is not MXFP8 codes where the mHC overlap seam runs"
    return None


def _shared_linears(moe) -> tuple[tuple[str, tuple[int, int]], ...]:
    """The shared expert's (name, [N, K]) linears: gate_up, then down."""
    hidden, inter = moe.experts.hidden_size, moe.experts.intermediate_size
    return (("gate_up_proj", (2 * inter, hidden)), ("down_proj", (hidden, inter)))


def _shared_expert_blocker(moe) -> str | None:
    """None when the block's shared expert fits the kernel (SwiGLU clamped at
    `SWIGLU_LIMIT`, MXFP8 linears of the expected shapes), else why not."""
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    mlp = moe.shared_experts
    if mlp is None:
        return "no shared expert"
    act = mlp.act_fn
    if (
        not isinstance(act, SiluAndMulWithClamp)
        or act.swiglu_limit != SWIGLU_LIMIT
        or act.alpha != 1.0
        or act.beta != 0.0
    ):
        return f"shared expert activation is not SwiGLU clamped at {SWIGLU_LIMIT}"
    if mlp._gateup_scale is not None:
        return "shared gate_up is preshuffled for FP8 group scales"
    for name, (n, k) in _shared_linears(moe):
        stock = stock_mxfp8(getattr(mlp, name))
        if stock is None:
            return f"shared {name} is not an MXFP8 linear"
        w, scale, _ = stock
        if tuple(w.shape) != (n, k) or tuple(scale.shape) not in (
            (n // 32, k // 32),
            (n, k // 32),
        ):
            return (
                f"shared {name} {tuple(w.shape)} with scales "
                f"{tuple(scale.shape)}, want {(n, k)}"
            )
    return None


def _shared_fp8(moe) -> tuple[torch.Tensor, ...]:
    """The block's FP8 shared expert (`_shared_expert_blocker` holds) as
    `fused_ep_expert_weights(shared_expert=...)` takes it: row-major E4M3
    `w13` [2I, H] (gate rows, then up rows), its E8M0 scales, E4M3 `w2` [H, I],
    its E8M0 scales."""
    out: list[torch.Tensor] = []
    for name, (n, k) in _shared_linears(moe):
        stock = stock_mxfp8(getattr(moe.shared_experts, name))
        assert stock is not None
        w, scale, shuffled = stock
        if shuffled is not None and shuffled.data_ptr() == w.data_ptr():
            # AITER's (16, 16) shuffle done in place (by any linear kernel, not
            # only the one `row_major_weight` handles), undone the same way:
            # [N/16, 16, K/32, 2, 16] is stored as [N/16, K/32, 2, 16, 16]
            w = w.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4)
        out += [w.reshape(n, k).contiguous(), scale.contiguous()]
    return tuple(out)


def _attach_shared(experts, moe) -> Any:
    """The layer's experts followed by its FP8 shared expert. The first time,
    in new tensors: the MegaMoE parameters (and the runtimes bound to them)
    become views of their routed part, which holds the same bytes, so the old
    tensors are freed. On a rerun (a weight update) the attached tensors take
    the new values in place, so every address stays."""
    fresh = _weights(experts, _shared_fp8(moe))
    prev = getattr(experts, "akr", None)
    if prev is not None and prev.routed_and_shared is not None:
        for f in _FIELDS:
            getattr(prev.routed_and_shared, f).copy_(getattr(fresh, f))
        return prev.routed_and_shared
    routed = fresh.routed()
    for param, f in zip(_params(experts), _FIELDS):
        old, view = param.data, getattr(routed, f)
        if view.numel() != old.numel() * old.element_size():
            raise ValueError(f"routed {f} {tuple(view.shape)} vs MegaMoE {old.shape}")
        param.data = view.view(old.dtype).view(old.shape)
    # the MegaMoE runtimes, shared by the layers, keep the tensors they were
    # last bound to (MegaMoE rebinds them on each call): bind the views, so the
    # replaced tensors are freed
    for _, runtime in experts._runtimes:
        runtime._s1_w1 = experts.w13_weight
        runtime._s1_w1_scale = experts.w13_weight_scale
        runtime.w2 = experts.w2_weight
        runtime.w2_scale = experts.w2_weight_scale
    return fresh
