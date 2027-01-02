# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE ops: the per-route GEMM2 rows from AITER's ReLU² MXFP4 stages;
under TP, packing each token's partial route rows and shared-expert row densely
so one all-reduce yields whole rows for the per-expert norm; and the
`amd_kernels` routes of the FFN layers (`kernel_config.amd_kernels`):

- `moe_experts`: one EP rank's routed experts on MXFP8 rows with each expert's
  output RMSNorm and the weighted top-k sum (`moe.relu2_norm_experts`), in
  place of AITER's BF16-activation ReLU² stages and the Triton finalize.
- `moe_router`: the gate GEMM, sigmoid + bias top-8, renormalize and routed
  scaling and the MXFP8 rows in one launch at decode sizes
  (`moe.expert_routing`, up to `ROUTER_MAX_ROWS`), in place of the gate linear
  and vLLM's router, on its own copy of the gate (+4 MiB per layer). Where the
  installed release takes `sort=False` the launch leaves out the expert sort,
  which `moe_experts` does itself. Needs `moe_experts`, which reads its MXFP8
  rows.
- `moe_fused_ep`: on token-sharded prefill steps (`VLLM_RESIDUAL_SP_MIN_TOKENS`
  + `kernel_config.amd_kernels.ergo_fused_ep_prefill`), runs `amd_kernels`
  fused expert-parallel MoE (`moe.relu2_norm_expert_parallel`, BF16 combine)
  with replicated shared-expert weights (MXFP8 on CDNA4+ or BF16), removing
  both the TP all-gather and reduce-scatter around the MoE block.
- `shared_ffn` / `dense_ffn`: the shared expert's and the layer-0 dense FFN's
  ReLU² MLP shard at decode sizes (`decoder/bf16_relu2_mlp_h8192`), on a copy
  of their weights in the kernel layout, in the linears' own format (BF16 or
  online MXFP8): only with `kernel_config.amd_kernels.ergo_ffn_packed_weights`.
- `shared_overlap`: under `moe_experts`, the shared expert's GEMMs on the aux
  stream beside the routing and the experts.

Every route serves the rows its entry accepts; anything else runs the stock
path. `amd_kernels` imports are lazy.
"""

import importlib
import inspect
from collections.abc import Callable
from typing import Any

import torch

from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, covered
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from ..akr_glue import prepared

logger = init_logger(__name__)

ROUTES = AmdKernelsRoutes(
    "ergo_moe",
    (
        "moe_experts",
        "moe_router",
        "moe_fused_ep",
        "shared_ffn",
        "dense_ffn",
        "shared_overlap",
    ),
    needs={"moe_router": ("moe_experts",), "shared_overlap": ("moe_experts",)},
)

# Smallest step the MoE routes serve.
MIN_ROWS = 1
# Largest step of `moe_router`; below it the amd_kernels entry's rows decide.
# Above it, releases without `sort` run the routing's sorting prefill pair,
# whose sort the experts repeat.
ROUTER_MAX_ROWS = 1024
# Smallest per-rank row count where fused EP dispatch/combine beats all-gather
# + local experts + reduce-scatter on token-sharded prefill steps.
FUSED_EP_MIN_ROWS_PER_RANK = 64
# Largest step of the decode ReLU² MLP routes, by intermediate size: where the
# layer beats the stock linears (the shared expert beside the experts on the
# aux stream), measured on TP8 + EP8 MI355X with CUDA graphs.
RELU2_MLP_MAX_ROWS = {1024: 72, 4096: 72}


@triton.jit
def _pack_routes_kernel(
    rows_ptr,
    idx_ptr,
    shared_ptr,
    out_ptr,
    num_tokens,
    K,
    H,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    if k < K:
        row = tl.load(idx_ptr + t * K + k).to(tl.int64)
        x = tl.load(rows_ptr + row * H + offs, mask=mask & (row >= 0), other=0.0)
    else:
        x = tl.load(shared_ptr + t * H + offs, mask=mask)
    tl.store(out_ptr + (k * num_tokens + t) * H + offs, x, mask=mask)


def pack_routes(
    rows: torch.Tensor, permuted_idx: torch.Tensor, shared: torch.Tensor
) -> torch.Tensor:
    """`[K + 1, T, H]`: `rows[permuted_idx[t, k]]` (zero for `-1`) for each
    route, then `shared[t]`."""
    num_tokens, K = permuted_idx.shape
    H = shared.shape[-1]
    assert rows.stride(-1) == 1 and rows.stride(0) == H
    assert permuted_idx.is_contiguous() and shared.is_contiguous()
    out = shared.new_empty(K + 1, num_tokens, H)
    if num_tokens:
        _pack_routes_kernel[(num_tokens, K + 1)](
            rows,
            permuted_idx,
            shared,
            out,
            num_tokens,
            K,
            H,
            BLOCK_H=triton.next_power_of_2(H),
            num_warps=8,
        )
    return out


def _relu2_routes_block_m(num_routes: int) -> int:
    # Fastest CK-Tile block_m at Ergo's per-rank shapes on gfx950 (32 of 256
    # experts, hidden 8192, intermediate 4096); block_m 128 is not supported.
    return 16 if num_routes < 2048 else 32 if num_routes < 8192 else 64


def rocm_aiter_relu2_mxfp4_routes(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor | None,
) -> torch.Tensor:
    """One unweighted GEMM2 row per route, `[num_tokens * top_k, hidden]`, for
    gate-only ReLU² MXFP4 experts with bf16 activations.

    Stage 1 runs on the unexpanded input with the top-k sort and writes the
    `[num_tokens, top_k, intermediate]` activations. Stage 2 runs on them
    re-sorted as top-1 rows, so it writes each route's row instead of summing
    the routes. Rows of routes to experts on other ranks stay zero.
    """
    from aiter import ActivationType
    from aiter.fused_moe import (
        cktile_moe_stage1,
        cktile_moe_stage2,
        get_inter_dim,
        moe_sorting,
    )

    num_tokens, top_k = topk_ids.shape
    _, hidden_size, inter_dim = get_inter_dim(w1.shape, w2.shape)
    num_experts = w1.shape[0] if expert_mask is None else expert_mask.numel()
    block_m = _relu2_routes_block_m(num_tokens * top_k)
    topk_ids = topk_ids.to(torch.int32)
    ones = torch.ones(
        num_tokens, top_k, dtype=torch.float32, device=hidden_states.device
    )

    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids,
        ones,
        num_experts,
        hidden_size,
        hidden_states.dtype,
        block_size=block_m,
        expert_mask=expert_mask,
        accumulate=False,
    )
    act = torch.empty(
        num_tokens,
        top_k,
        inter_dim,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    cktile_moe_stage1(
        hidden_states,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        act,
        top_k,
        block_m,
        None,
        w1_scale,
        activation=ActivationType.Relu2,
        dtype=hidden_states.dtype,
    )
    # The second sort zeroes `routes`, which stage 2 accumulates into.
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, routes = moe_sorting(
        topk_ids.view(-1, 1),
        ones.view(-1, 1),
        num_experts,
        hidden_size,
        hidden_states.dtype,
        block_size=block_m,
        expert_mask=expert_mask,
    )
    cktile_moe_stage2(
        act.view(num_tokens * top_k, 1, inter_dim),
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        routes,
        1,
        w2_scale,
        None,
        block_m,
        activation=ActivationType.Relu2,
        sorted_weights=sorted_weights,
    )
    return routes


def ffn_packed_weights() -> bool:
    """`kernel_config.amd_kernels.ergo_ffn_packed_weights` of the current vLLM
    config (False without one)."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    akr = None if cfg is None else cfg.kernel_config.amd_kernels
    return akr is not None and akr.ergo_ffn_packed_weights


def relu2_mlp_format(up, down) -> str | None:
    """The weight format of the `shared_ffn` / `dense_ffn` copy: the linears'
    own, "bf16" when unquantized or "mxfp8" under online MXFP8; None for any
    other (or mixed) quantization."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.mxfp8 import (
        Mxfp8OnlineLinearMethod,
    )

    for cls, fmt in (
        (UnquantizedLinearMethod, "bf16"),
        (Mxfp8OnlineLinearMethod, "mxfp8"),
    ):
        if all(type(m.quant_method) is cls for m in (up, down)):
            return fmt
    return None


def _mxfp8_rows(linear) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`linear`'s MXFP8 codes [N, K] and per-row E8M0 scales [N, K / 32] as
    uint8, row-major; None when its kernel keeps them otherwise."""
    from vllm.model_executor.kernels.linear.mxfp8.aiter import row_major_weight

    w = row_major_weight(linear)
    s = linear.weight_scale.data
    n, k = w.shape
    if w.dtype != torch.float8_e4m3fn or tuple(s.shape) != (n, k // 32):
        return None
    return w.contiguous().view(torch.uint8), s.contiguous().view(torch.uint8)


_relu2_mlp_workspaces: dict[tuple, Any] = {}


class AkrRelu2Mlp:
    """Routes `shared_ffn` / `dense_ffn`: one TP rank's ReLU² MLP shard
    (`relu(x up^T)^2 down^T`, the partial before the all-reduce) on a copy of
    `up` and `down` in the kernel layout; the stock linears keep theirs. The
    copy holds the linears' own weights: BF16, or their online MXFP8 codes and
    scales, which the kernel dequantizes to BF16."""

    def __init__(self, ws: Any, w1: Any, w2: Any, max_rows: int) -> None:
        self.ws, self.w1, self.w2, self.max_rows = ws, w1, w2, max_rows

    @classmethod
    def prepare(cls, route: str, up, down) -> "AkrRelu2Mlp | None":
        from amd_kernels.decoder.bf16_relu2_mlp_h8192 import (
            Relu2MlpWorkspace,
            pack_mxfp8_weight,
            pack_weight,
        )

        fmt = relu2_mlp_format(up, down)
        fp8 = fmt == "mxfp8"
        inter, hidden = up.weight.shape
        rows = [r for m in (up, down) if fp8 and (r := _mxfp8_rows(m)) is not None]
        if fmt is None:
            reason = "linears neither unquantized nor online MXFP8"
        elif fp8 and len(rows) < 2:
            reason = "MXFP8 weights not row-major with per-row scales"
        elif not fp8 and {up.weight.dtype, down.weight.dtype} != {torch.bfloat16}:
            reason = "unquantized linears not in BF16"
        elif (
            hidden != 8192
            or tuple(down.weight.shape) != (hidden, inter)
            or inter not in RELU2_MLP_MAX_ROWS
        ):
            reason = f"up {list(up.weight.shape)} / down {list(down.weight.shape)}"
        elif fp8 and inter != 1024:
            reason = "MXFP8 weights only for the shared expert"
        else:
            reason = None
        if not covered(f"decoder relu2_mlp ({route})", reason):
            return None
        device = up.weight.device
        key = (inter, fp8, device)
        ws = _relu2_mlp_workspaces.get(key)
        if ws is None:
            ws = _relu2_mlp_workspaces[key] = Relu2MlpWorkspace(inter, device, fp8=fp8)
        if fp8:
            w1, w2 = (pack_mxfp8_weight(*r) for r in rows)
        else:
            w1, w2 = (pack_weight(m.weight.data.contiguous()) for m in (up, down))
        mlp = cls(ws, w1, w2, RELU2_MLP_MAX_ROWS[inter])
        # the first call compiles every row tier, before graph capture
        mlp(torch.zeros(MIN_ROWS, hidden, dtype=torch.bfloat16, device=device))
        return mlp

    def serves(self, x: torch.Tensor) -> bool:
        return (
            MIN_ROWS <= x.shape[0] <= self.max_rows
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.is_contiguous()
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from amd_kernels.decoder.bf16_relu2_mlp_h8192 import relu2_mlp

        return relu2_mlp(self.ws, x, self.w1, self.w2)


def contiguous_expert_offset(
    expert_map: torch.Tensor | None, num_local: int
) -> int | None:
    """The first global id of this rank's experts when they are one contiguous
    block in slot order (the kernels then take the router's global ids)."""
    if expert_map is None:
        return 0
    slots = expert_map.tolist()
    if 0 not in slots:
        return None
    first = slots.index(0)
    local = [s for s in slots if s >= 0]
    if slots[first : first + num_local] != list(range(num_local)):
        return None
    return first if len(local) == num_local else None


class AkrExperts:
    """Routes `moe_experts` and `moe_router` of one Ergo MoE layer."""

    _warmed = False

    def __init__(
        self,
        weights: Any,
        norm_scale: torch.Tensor,
        top_k: int,
        offset: int,
        routing: Any,
    ) -> None:
        self.weights, self.norm_scale, self.top_k = weights, norm_scale, top_k
        self.offset, self.routing = offset, routing
        self._serves: dict[tuple, bool] = {}
        self._routes: dict[int, bool] = {}

    @classmethod
    def prepare(cls, moe, experts, reason: str | None) -> "AkrExperts | None":
        from amd_kernels.moe import (
            prepare_expert_routing,
            prepare_relu2_norm_expert_weights,
        )

        routed = moe.experts.routed_experts
        offset = None
        if reason is None:
            offset = contiguous_expert_offset(
                routed._expert_map, moe.n_local_physical_experts
            )
            if offset is None:
                reason = "this rank's experts are not one contiguous block"
        if reason is None:
            qc = experts.quant_config
            weights = prepare_relu2_norm_expert_weights(
                routed.w13_weight,
                qc.w1_scale,
                routed.w2_weight,
                qc.w2_scale,
                moe.top_k,
                shuffled=True,
            )
            if isinstance(weights, str):
                reason = weights
        if not covered("moe.relu2_norm_experts", reason):
            return None
        assert offset is not None
        routing = None
        if ROUTES.on("moe_router"):
            # the experts sort the top-k themselves: the routing skips its sort
            # where the installed amd_kernels offers that
            no_sort = (
                {"sort": False}
                if "sort" in inspect.signature(prepare_expert_routing).parameters
                else {}
            )
            routing = prepared(
                "moe_router",
                prepare_expert_routing(
                    moe.gate.weight.data,
                    moe.router_bias.data,
                    moe.top_k,
                    float(moe.routed_scaling_factor),
                    expert_offset=offset,
                    **no_sort,
                ),
            )
        akr = cls(weights, routed.expert_output_norm_scale, moe.top_k, offset, routing)
        akr._warm_up(moe)
        return akr

    def _warm_up(self, moe) -> None:
        """Compile every variant and allocate the kernels' per-device counters
        and workspaces before graph capture: one bf16-row decode and prefill
        call, and the same on the router's MXFP8 rows."""
        if AkrExperts._warmed:
            return
        AkrExperts._warmed = True
        dev = self.norm_scale.device
        for n in (MIN_ROWS, 2048):
            x = torch.zeros(
                n, self.norm_scale.shape[1], dtype=torch.bfloat16, device=dev
            )
            ids = torch.full((n, self.top_k), self.offset, device=dev)
            w = torch.ones(n, self.top_k, device=dev)
            self(x, None, w, ids.int(), moe.eps)
            r = self.route(x)
            if r is not None:
                self(r.codes, r.scales, r.topk_weights, r.topk_ids, moe.eps)

    def serves(self, x: torch.Tensor) -> bool:
        """Whether the experts kernel takes this step's bf16 rows `x`."""
        n = x.shape[0]
        key = (n, x.dtype, x.dim(), x.is_contiguous())
        ok = self._serves.get(key)
        if ok is None:
            from amd_kernels.moe import relu2_norm_experts_blocker

            meta = dict(device="meta")
            k = self.top_k
            reason = (
                f"{n} rows"
                if n < MIN_ROWS
                else relu2_norm_experts_blocker(
                    x.to(**meta),
                    None,
                    self.weights,
                    torch.empty(n, k, dtype=torch.float32, **meta),
                    torch.empty(n, k, dtype=torch.int32, **meta),
                    self.norm_scale,
                    0.0,
                )
            )
            ok = self._serves[key] = covered("moe.relu2_norm_experts", reason)
        return ok

    def route(self, x: torch.Tensor) -> Any:
        """The `moe_router` routing of `x`, or None for the stock router."""
        h = self.routing
        if h is None:
            return None
        n = x.shape[0]
        ok = self._routes.get(n)
        if ok is None:
            reason = (
                f"{n} rows: above {ROUTER_MAX_ROWS}"
                if n > ROUTER_MAX_ROWS
                else h.blocker(x)
            )
            ok = self._routes[n] = covered(h.op, reason)
        return h(x) if ok else None

    def __call__(
        self,
        x: torch.Tensor,
        x_scales: torch.Tensor | None,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """This rank's routed output (each expert's output normed, the
        weighted top-k sum), before the all-reduce."""
        from amd_kernels.moe import relu2_norm_experts

        out = torch.empty(
            x.shape[0], self.norm_scale.shape[1], dtype=torch.bfloat16, device=x.device
        )
        return relu2_norm_experts(
            x,
            x_scales,
            self.weights,
            topk_weights,
            topk_ids,
            self.norm_scale,
            eps,
            out=out,
            expert_offset=self.offset,
        )


_fused_ep_runtimes: dict[tuple[int, int, int, int, int, int], Any] = {}
_replicated_shared_warmed: set[tuple[int, tuple[int, int], tuple[int, int]]] = set()


class AkrFusedEp:
    """Route `moe_fused_ep` of one Ergo MoE layer: fused EP dispatch/GEMM/combine
    on token-sharded prefill steps (`amd_kernels.moe.relu2_norm_expert_parallel`,
    strict BF16 combine)."""

    def __init__(
        self,
        runtime: Any,
        weights: Any,
        norm_scale: torch.Tensor,
        max_tokens: int,
    ) -> None:
        self.runtime = runtime
        self.weights = weights
        self.norm_scale = norm_scale
        self.max_tokens = max_tokens

    @classmethod
    def prepare(cls, moe, experts) -> "AkrFusedEp | None":
        from amd_kernels.moe import prepare_relu2_norm_expert_parallel

        routed = moe.experts.routed_experts
        ep = get_ep_group()
        epr = moe.n_local_physical_experts
        offset = contiguous_expert_offset(routed._expert_map, epr)
        if offset != ep.rank_in_group * epr:
            covered(
                "moe.relu2_norm_expert_parallel",
                f"non-rank-major expert offset {offset}",
            )
            return None
        dev = routed.w13_weight.device
        key = (
            id(ep),
            dev.index or 0,
            moe.hidden_size,
            moe.moe_intermediate_size,
            moe.top_k,
            epr,
        )
        first = key not in _fused_ep_runtimes
        rt = _fused_ep_runtimes.get(key)
        if rt is None:
            rt = prepared(
                "moe_fused_ep",
                prepare_relu2_norm_expert_parallel(
                    rank=ep.rank_in_group,
                    world=ep.world_size,
                    group=ep.cpu_group,
                    device=dev,
                    hidden=moe.hidden_size,
                    inter=moe.moe_intermediate_size,
                    top_k=moe.top_k,
                    experts_per_rank=epr,
                    max_tokens=1,
                ),
            )
            if rt is None:
                return None
            _fused_ep_runtimes[key] = rt
        mod = importlib.import_module(type(rt).__module__)
        qc = experts.quant_config
        weights = mod.ExpertWeights.from_shuffled(
            routed.w13_weight, qc.w1_scale, routed.w2_weight, qc.w2_scale
        )
        max_tokens = int(getattr(mod, "MAX_TOKENS", 1024))
        norm_scale = ep.all_gather(
            routed.expert_output_norm_scale.data.contiguous(), dim=0
        ).contiguous()
        if first:
            rt.warm_up(weights, fp8_return=False)
            logger.info_once(
                "Ergo moe_fused_ep: ON (world=%d, epr=%d, max_chunk=%d, BF16 combine)",
                ep.world_size,
                epr,
                max_tokens,
            )
        return cls(rt, weights, norm_scale, max_tokens)

    def serves(self, num_rows: int) -> bool:
        return num_rows >= FUSED_EP_MIN_ROWS_PER_RANK

    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        m = x.shape[0]
        if m <= self.max_tokens:
            return self.runtime(
                x,
                None,
                self.weights,
                topk_weights,
                topk_ids,
                self.norm_scale,
                eps,
                rows_hint=m,
                fp8_return=False,
            )
        out = torch.empty_like(x)
        for s in range(0, m, self.max_tokens):
            e = min(s + self.max_tokens, m)
            self.runtime(
                x[s:e],
                None,
                self.weights,
                topk_weights[s:e],
                topk_ids[s:e],
                self.norm_scale,
                eps,
                out=out[s:e],
                rows_hint=e - s,
                fp8_return=False,
            )
        return out


class ReplicatedSharedExpert:
    """Full shared-expert weights held on every rank for zero-collective
    token-sharded prefill MoE steps, stored as preshuffled MXFP8 on MX-capable
    ROCm GPUs (when requested) or BF16 otherwise."""

    def __init__(
        self,
        up_bf16: torch.Tensor | None = None,
        down_bf16: torch.Tensor | None = None,
        up_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        down_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.up_bf16 = up_bf16
        self.down_bf16 = down_bf16
        self.up_mxfp8 = up_mxfp8
        self.down_mxfp8 = down_mxfp8

    @classmethod
    def prepare(
        cls,
        up_proj: torch.nn.Module,
        down_proj: torch.nn.Module,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        prefer_mxfp8: bool,
    ) -> "ReplicatedSharedExpert | None":
        up_w = up_proj.weight.data
        down_w = down_proj.weight.data
        if {up_w.dtype, down_w.dtype} != {torch.bfloat16}:
            return None

        use_mxfp8 = False
        if prefer_mxfp8 and current_platform.supports_mx():
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                MXFP8_BLOCK_SIZE,
            )

            up_in = up_w.shape[1]
            # down_proj is RowParallelLinear: local K is 1/TP of full intermediate.
            down_in_full = down_w.shape[1] * get_tensor_model_parallel_world_size()
            use_mxfp8 = (
                rocm_aiter_ops.is_linear_enabled()
                and up_in % MXFP8_BLOCK_SIZE == 0
                and down_in_full % MXFP8_BLOCK_SIZE == 0
            )

        if use_mxfp8:
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            up_full = tensor_model_parallel_all_gather(up_w.contiguous(), 0)
            up_q, up_s = mxfp8_e4m3_quantize(up_full.contiguous())
            up_mxfp8 = (
                rocm_aiter_ops.shuffle_weight(up_q.contiguous()),
                up_s.contiguous().view(torch.float8_e8m0fnu),
            )
            del up_full, up_q, up_s

            down_full = tensor_model_parallel_all_gather(down_w.contiguous(), 1)
            down_q, down_s = mxfp8_e4m3_quantize(down_full.contiguous())
            down_mxfp8 = (
                rocm_aiter_ops.shuffle_weight(down_q.contiguous()),
                down_s.contiguous().view(torch.float8_e8m0fnu),
            )
            del down_full, down_q, down_s

            inst = cls(up_mxfp8=up_mxfp8, down_mxfp8=down_mxfp8)
            warm_key = (
                up_w.device.index or 0,
                tuple(up_mxfp8[0].shape),
                tuple(down_mxfp8[0].shape),
            )
            if warm_key not in _replicated_shared_warmed:
                _replicated_shared_warmed.add(warm_key)
                hidden_in = up_mxfp8[0].shape[1]
                for warm_m in (64, 128, 256, 512, 1024, 2048):
                    warm_x = torch.zeros(
                        (warm_m, hidden_in), dtype=torch.bfloat16, device=up_w.device
                    )
                    inst(warm_x, act_fn)
                    del warm_x
                torch.accelerator.synchronize()
                logger.info_once(
                    "Ergo moe_fused_ep replicated shared expert: MXFP8 "
                    "(up=%s, down=%s)",
                    tuple(up_mxfp8[0].shape),
                    tuple(down_mxfp8[0].shape),
                )
            return inst

        up_bf16 = tensor_model_parallel_all_gather(up_w.contiguous(), 0)
        down_bf16 = tensor_model_parallel_all_gather(down_w.contiguous(), 1)
        logger.info_once(
            "Ergo moe_fused_ep replicated shared expert: BF16 (up=%s, down=%s)",
            tuple(up_bf16.shape),
            tuple(down_bf16.shape),
        )
        return cls(up_bf16=up_bf16, down_bf16=down_bf16)

    def __call__(
        self,
        x: torch.Tensor,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if self.up_mxfp8 is not None:
            assert self.down_mxfp8 is not None
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            xq, xs = mxfp8_e4m3_quantize(x.contiguous())
            up = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
                xq,
                self.up_mxfp8[0],
                xs.view(torch.float8_e8m0fnu),
                self.up_mxfp8[1],
                torch.bfloat16,
            )
            act = act_fn(up)
            aq, as_ = mxfp8_e4m3_quantize(act.contiguous())
            return rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
                aq,
                self.down_mxfp8[0],
                as_.view(torch.float8_e8m0fnu),
                self.down_mxfp8[1],
                torch.bfloat16,
            )
        assert self.up_bf16 is not None and self.down_bf16 is not None
        up = torch.ops.vllm.rocm_unquantized_gemm(x, self.up_bf16, None)
        return torch.ops.vllm.rocm_unquantized_gemm(act_fn(up), self.down_bf16, None)


def rocm_triton_mxfp8_relu2_routes(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """One unweighted GEMM2 row per route for MXFP8 Triton (gfx942).

    Produces ``[num_tokens * top_k, hidden]`` rows in route-major order
    ``t * top_k + k`` (``route_major_moe_output`` contract). A synthetic
    ``[M*top_k, E]`` logit matrix drives AITER's ``routing`` so each row
    selects exactly its ``topk_ids[t,k]`` expert; GEMM1 uses ``gather_indx``
    and GEMM2 scatters back with ``scatter_indx`` to preserve the route order.
    Remote/padding rows are zeroed explicitly so CUDA-graphs need not rely
    on downstream masks.
    """
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
        apply_moe_activation,
    )
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe import (
        _mxfp8_quant,
    )

    assert hidden_states.dim() == 2, "hidden_states must be [M, H]"
    assert hidden_states.dtype in (torch.bfloat16, torch.float16), (
        f"unexpected hidden dtype {hidden_states.dtype}, expected bf16/fp16"
    )
    assert topk_ids.dim() == 2, "topk_ids must be [M, top_k]"
    num_tokens, top_k = topk_ids.shape
    assert hidden_states.shape[0] == num_tokens, (
        "hidden_states and topk_ids batch mismatch"
    )
    assert w1.dim() == 3 and w2.dim() == 3, "w1/w2 must be [E, K, N]"
    # For expert-parallel ranks the synthetic logits must only span the
    # local experts: the kernel indexes w1/w2 by expt_id, which is in the
    # LOCAL expert space. Remote routes are masked out below via the 0/1
    # expert_mask; padding rows carry topk_ids < 0.
    hidden_expanded = hidden_states.repeat_interleave(top_k, dim=0)
    # AITER routing emits int16 topk ids; normalize to int64 once so masking
    # arithmetic (>=0, <0) and the local-slot gather cannot silently wrap.
    topk_flat = topk_ids.view(-1).long()
    if expert_mask is not None:
        # expert_mask is the AITER 0/1 mask (consumes_expert_mask=True) with a
        # trailing sentinel slot; the first global_num_experts entries are
        # the 0/1 mask for the global expert ids (0 = not on this rank).
        global_mask = (
            expert_mask[:-1] if expert_mask.numel() > w1.shape[0] else expert_mask
        )
        local_num_experts = w1.shape[0]
        # Remap global expert ids to local ids for the synthetic routing.
        # global_mask[g] == 1 iff global expert g is local; local slot index
        # is the rank of the 1 within global_mask (0-based).
        # Tensor-only cumsum avoids GPU->CPU sync (.item()/nonzero scatter)
        # and keeps the function CUDA-graph capturable.
        # local_slot[g] = local index if global_mask[g]==1 else -1
        cumsum = torch.cumsum(global_mask.to(torch.int32), dim=0) - 1
        local_slot = torch.where(
            global_mask.bool(),
            cumsum.to(torch.int32),
            torch.full_like(cumsum, -1, dtype=torch.int32),
        )
        topk_flat = torch.where(
            topk_flat >= 0,
            local_slot[topk_flat.clamp(min=0).long()],
            torch.full_like(topk_flat, -1),
        )
    else:
        local_num_experts = w1.shape[0]
    logits = torch.full(
        (num_tokens * top_k, local_num_experts),
        -1e4,
        dtype=torch.float32,
        device=hidden_states.device,
    )
    valid = topk_flat >= 0
    if valid.any():
        rows = torch.arange(num_tokens * top_k, device=hidden_states.device)[valid]
        logits[rows, topk_flat[valid].long()] = 10.0
    else:
        return hidden_states.new_zeros(num_tokens * top_k, hidden_states.shape[1])
    from aiter.ops.triton.moe.moe_routing.routing import routing

    routing_data, gather_indx, scatter_indx = routing(
        logits,
        1,
        score_mode="sigmoid",
        bias=None,
        renorm=False,
        routed_scaling_factor=1.0,
        use_grouped_topk=False,
    )
    act_config = ApplyMoEActivationConfig()
    from aiter.ops.triton.moe.moe_op_gemm_a8w8 import moe_gemm_a8w8

    xq, xs = _mxfp8_quant(hidden_expanded)
    gate_up = moe_gemm_a8w8(
        xq,
        w1,
        xs,
        w1_scale,
        routing_data=routing_data,
        gather_indx=gather_indx,
        gammas=None,
        out_dtype=hidden_states.dtype,
    )
    act = gate_up.new_empty(gate_up.shape)
    apply_moe_activation(
        MoEActivation.RELU2_NO_MUL, act, gate_up, activation_config=act_config
    )
    aq, a_s = _mxfp8_quant(act)
    # Scatter back to route-major order (t*top_k+k). With scatter=None the
    # kernel leaves rows expert-sorted, which violates route_major_moe_output.
    routes = moe_gemm_a8w8(
        aq,
        w2,
        a_s,
        w2_scale,
        routing_data=routing_data,
        scatter_indx=scatter_indx,
        gammas=None,
        out_dtype=hidden_states.dtype,
    )
    # Explicitly zero padding and remote-expert rows. topk_flat carries
    # LOCAL expert ids for EP ranks (remapped above); for non-EP ranks it
    # already carries global = local ids. Remote routes were remapped to -1
    # above (so the routing never selects them) and padding rows carry -1;
    # both are zeroed by this pass.
    padding = topk_flat < 0
    if padding.any():
        routes[padding] = 0
    return routes
