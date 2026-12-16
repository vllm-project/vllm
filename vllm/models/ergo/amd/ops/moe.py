# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE ops: the per-route GEMM2 rows from AITER's ReLU² MXFP4 stages and
their route-major permute map; under TP, packing each token's partial route
rows and shared-expert row densely so one all-reduce yields whole rows for the
per-expert norm; and the `amd_kernels` routes of the FFN layers
(`kernel_config.amd_kernels`):

- `moe_experts`: one EP rank's routed experts on MXFP8 rows with each expert's
  output RMSNorm and the weighted top-k sum (`moe.relu2_norm_experts`), in
  place of AITER's BF16-activation ReLU² stages and the Triton finalize.
- `moe_router`: the gate GEMM, sigmoid + bias top-8, renormalize and routed
  scaling, the rank's expert sort and the MXFP8 rows in one launch at decode
  sizes (`moe.expert_routing`, up to `ROUTER_MAX_ROWS`), in place of the gate
  linear and vLLM's router, on its own copy of the gate (+4 MiB per layer).
  Needs `moe_experts`, which reads its MXFP8 rows.
- `shared_ffn` / `dense_ffn`: the shared expert's and the layer-0 dense FFN's
  ReLU² MLP shard at decode sizes (`decoder/bf16_relu2_mlp_h8192`), on a copy
  of their weights in the kernel layout, in the linears' own format (BF16 or
  online MXFP8): only with `kernel_config.amd_kernels.ergo_ffn_packed_weights`.
- `shared_overlap`: under `moe_experts`, the shared expert's GEMMs on the aux
  stream beside the routing and the experts.

Every route serves the rows its entry accepts; anything else runs the stock
path. `amd_kernels` imports are lazy.
"""

from typing import Any

import torch

from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, covered
from vllm.triton_utils import tl, triton

from ..akr_glue import prepared

ROUTES = AmdKernelsRoutes(
    "ergo_moe",
    ("moe_experts", "moe_router", "shared_ffn", "dense_ffn", "shared_overlap"),
    needs={"moe_router": ("moe_experts",), "shared_overlap": ("moe_experts",)},
)

# Smallest step the MoE routes serve.
MIN_ROWS = 1
# Largest step of `moe_router`: above it the experts re-sort the routing launch's
# rows, and at 2048 rows the stock gate + router are faster.
ROUTER_MAX_ROWS = 288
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


_ROUTE_BLOCK = 1024


@triton.jit(do_not_specialize=["num_routes", "topk_ids_stride_m"])
def _route_major_permuted_idx_kernel(
    topk_ids,
    expert_mask,
    permuted_idx,
    num_routes,
    topk_ids_stride_m,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = route < num_routes
    ids = tl.load(
        topk_ids + (route // TOP_K) * topk_ids_stride_m + route % TOP_K,
        mask=valid,
        other=-1,
    )
    local = ids >= 0
    if expert_mask is not None:
        local = tl.load(expert_mask + ids, mask=local, other=0) != 0
    tl.store(permuted_idx + route, tl.where(local, route, -1), mask=valid)


def route_major_permuted_idx(
    topk_ids: torch.Tensor, expert_mask: torch.Tensor | None
) -> torch.Tensor:
    """`[num_tokens, top_k]` int32: `t * top_k + k` for route (t, k), `-1` for
    padding (`topk_ids < 0`) and for experts AITER's 0/1 mask puts elsewhere."""
    num_tokens, top_k = topk_ids.shape
    assert topk_ids.stride(1) == 1
    num_routes = num_tokens * top_k
    permuted_idx = torch.empty(
        num_tokens, top_k, dtype=torch.int32, device=topk_ids.device
    )
    if num_routes:
        _route_major_permuted_idx_kernel[(triton.cdiv(num_routes, _ROUTE_BLOCK),)](
            topk_ids,
            expert_mask,
            permuted_idx,
            num_routes,
            topk_ids.stride(0),
            TOP_K=top_k,
            BLOCK=_ROUTE_BLOCK,
        )
    return permuted_idx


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
    ones: torch.Tensor,
) -> torch.Tensor:
    """One unweighted GEMM2 row per route, `[num_tokens * top_k, hidden]`, for
    gate-only ReLU² MXFP4 experts with bf16 activations. `ones` holds the
    `num_tokens * top_k` unit sort weights.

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

    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids,
        ones.view(num_tokens, top_k),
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
        ones,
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
            routing = prepared(
                "moe_router",
                prepare_expert_routing(
                    moe.gate.weight.data,
                    moe.router_bias.data,
                    moe.top_k,
                    float(moe.routed_scaling_factor),
                    expert_offset=offset,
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
                f"{n} rows: above {ROUTER_MAX_ROWS}, the stock router is faster"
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
