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
  scaling, the rank's expert sort and the MXFP8 rows in one launch at decode
  sizes (`moe.expert_routing`, up to `ROUTER_MAX_ROWS`), in place of the gate
  linear and vLLM's router, on its own copy of the gate (+4 MiB per layer).
  Needs `moe_experts`, which reads its MXFP8 rows.
- `moe_fused_ep`: with `kernel_config.amd_kernels.ergo_fused_ep_prefill`, the
  MoE of token-sharded steps from 1024 tokens (`ErgoShardingPlan`) as
  `amd_kernels` fused expert-parallel MoE (`moe.relu2_norm_expert_parallel`,
  BF16 combine) with replicated shared-expert weights in the shared linears'
  format, removing both the TP all-gather and reduce-scatter around the MoE
  block. Declined for the model when the shared expert cannot be replicated.
  On the ring placement (`ring_expert_copies`), the launch also holds the
  rank's copy slots and every rank balances its routes over the copies
  (`ring_routes`).
- `shared_ffn` / `dense_ffn`: the shared expert's and the layer-0 dense FFN's
  ReLU² MLP shard at decode sizes (`decoder/bf16_relu2_mlp_h8192`), on a copy
  of their weights in the kernel layout, in the linears' own format (BF16 or
  online MXFP8): only with `kernel_config.amd_kernels.ergo_ffn_packed_weights`.
- `shared_overlap`: under `moe_experts`, the shared expert's GEMMs on the aux
  stream beside the routing and the experts.

Every route serves the rows its entry accepts; anything else runs the stock
path. `amd_kernels` imports are lazy.
"""

import functools
import importlib
import inspect
from collections.abc import Callable
from typing import Any, ClassVar

import torch

from vllm.distributed import get_ep_group
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, available, covered
from vllm.model_executor.layers.activation import ReLUSquaredActivation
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


def relu2_row_skip_refusals(vllm_config) -> list[str]:
    """Why `AmdKernelsConfig.ergo_relu2_row_skip` cannot run in this deployment
    (every reason; none when it is off). The re-laid w2's readers are the
    `moe_experts` route and the fused-EP prefill, so every other MoE call
    must take the route."""
    kc = vllm_config.kernel_config
    akr = kc.amd_kernels
    if not akr.ergo_relu2_row_skip:
        return []
    reasons = []
    if "moe_experts" not in ROUTES.resolve(
        akr.enabled, akr.disabled_routes, available()
    ):
        reasons.append(
            "ergo_relu2_row_skip needs the amd_kernels moe_experts route (ROCm gfx950)"
        )
    if kc.monokernel:
        reasons.append(
            "ergo_relu2_row_skip and monokernel exclude each other: the monokernel "
            "reads the routed w2 in AITER's layout"
        )
    pc = vllm_config.parallel_config
    if not pc.enable_expert_parallel:
        reasons.append("ergo_relu2_row_skip needs expert parallelism")
    if pc.enable_eplb:
        # the route's fixed slot map would miss EPLB's rebalancing
        reasons.append("ergo_relu2_row_skip: no EPLB")
    if vllm_config.weight_transfer_config is not None:
        # transferred weights arrive in AITER's layout
        reasons.append("ergo_relu2_row_skip: no weight transfer")
    return reasons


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


def _linear_format(linear) -> str | None:
    """`linear`'s weight format: "bf16" when unquantized, "mxfp8" under online
    MXFP8, None for any other quantization."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.mxfp8 import (
        Mxfp8OnlineLinearMethod,
    )

    return {UnquantizedLinearMethod: "bf16", Mxfp8OnlineLinearMethod: "mxfp8"}.get(
        type(linear.quant_method)
    )


def relu2_mlp_format(up, down) -> str | None:
    """The weight format of the `shared_ffn` / `dense_ffn` copy: the linears'
    own (`_linear_format`); None for mixed formats."""
    fmt = _linear_format(up)
    return fmt if fmt == _linear_format(down) else None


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


@functools.cache
def _full_ring_tables(pool) -> torch.Tensor:
    """The full ring's tables (no host tables): every expert of block r - 1
    copied, at its own index, in both halves."""
    from .. import ring_policy as RP

    t = torch.zeros(RP.T_WORDS, dtype=torch.int32, device=pool.device)
    t[RP.T_MASK : RP.T_SLOT] = -1
    t[RP.T_SLOT : RP.T_COUNT] = torch.arange(pool.block).repeat(2 * RP.LAYERS)
    return t


class AkrExperts:
    """Routes `moe_experts` and `moe_router` of one Ergo MoE layer."""

    _warmed: ClassVar[set[bool]] = set()  # w2 layouts (`w2_rows`) warmed up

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
        # the ring placement (`attach_ring`)
        self.ring: Any = None
        self.ring_layer = 0
        self.ring_weights: Any = None
        self.ring_norm: torch.Tensor | None = None
        self.ring_tables: torch.Tensor | None = None

    def ring_supported(self) -> bool:
        """Whether the experts kernel runs the ring placement (`ring_tables`) on
        `ring_policy`'s table layout."""
        import importlib
        import inspect
        import sys

        from .. import ring_policy as RP

        host = sys.modules[type(self.weights).__module__]
        if "ring_tables" not in inspect.signature(host.mxfp4_experts).parameters:
            return False
        kernel = importlib.import_module(f"{host.__package__}.kernel")
        layout = ("T_PHASE", "T_MASK", "T_SLOT", "T_COUNT", "T_WORDS")
        return getattr(kernel, "RING_LAYERS", None) == RP.LAYERS and all(
            getattr(kernel, n, None) == getattr(RP, n) for n in layout
        )

    def attach_ring(self, pool: Any, layer: int) -> None:
        """Run MoE layer `layer`'s experts on the ring placement of `pool`
        (`mono.ring.RingPool`), whose allocation backs the routed-expert
        tensors: the rank's experts, then its copy slots."""
        from amd_kernels.moe import relu2_norm_expert_weights

        assert self.offset == pool.rank * pool.block, (self.offset, pool.rank)
        ext, n = pool.ext[layer], pool.block + pool.slots
        w = self.weights
        # only in the row layout: an amd_kernels without it takes no `w2_rows`
        rows = {"w2_rows": True} if self.w2_rows else {}
        self.ring_weights = relu2_norm_expert_weights(
            ext["w13"].view(torch.uint8).view(n, *w.w1.shape[1:]),
            ext["w13s"],
            ext["w2"].view(torch.uint8).view(n, *w.w2.shape[1:]),
            ext["w2s"],
            self.top_k,
            shuffled=True,
            **rows,
        )
        self.ring_norm = ext["enorm"].view(n, -1)
        self.ring, self.ring_layer = pool, layer
        self.ring_tables = _full_ring_tables(pool) if pool.static else pool.tables

    @property
    def w2_rows(self) -> bool:
        """w2 in the row layout (`AmdKernelsConfig.ergo_relu2_row_skip`)."""
        return getattr(self.weights, "w2_rows", False)

    @classmethod
    def prepare(
        cls, moe, experts, reason: str | None, relaid: bool = False
    ) -> "AkrExperts | None":
        """`relaid`: w2 is already in the row layout (the ring moved the storage
        of a layer prepared before), so it is wrapped as it is."""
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
        skip: dict[str, Any] = {}
        if moe.relu2_row_skip:
            # w2 is re-laid in place for the route's calls
            skip = {"tokens": moe.max_step_rows, "w2_rows": True}
            accepted = inspect.signature(prepare_relu2_norm_expert_weights).parameters
            if reason is None and not skip.keys() <= accepted.keys():
                reason = "the installed amd_kernels has no w2_rows"
        if reason is None:
            qc = experts.quant_config
            args = (
                routed.w13_weight,
                qc.w1_scale,
                routed.w2_weight,
                qc.w2_scale,
                moe.top_k,
            )
            if relaid:
                from amd_kernels.moe import relu2_norm_expert_weights

                weights = relu2_norm_expert_weights(*args, shuffled=True, w2_rows=True)
            else:
                weights = prepare_relu2_norm_expert_weights(
                    *args, shuffled=True, **skip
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
        if self.w2_rows in AkrExperts._warmed:
            return
        AkrExperts._warmed.add(self.w2_rows)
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
        if self.ring is not None:
            return relu2_norm_experts(
                x,
                x_scales,
                self.ring_weights,
                topk_weights,
                topk_ids,
                self.ring_norm,
                eps,
                out=out,
                expert_offset=self.offset,
                ring_tables=self.ring_tables,
                ring_layer=self.ring_layer,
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


# Below this many rows a rank, moving routes to copies saves less than the
# copies' extra weight reads cost.
RING_ROUTES_MIN_ROWS = 256
# The planner's routes a launch (one workgroup): fused-EP launches on the ring
# take at most this many rows a rank x top-k.
_RING_ROUTES_IDS = 8192


@triton.jit(do_not_specialize=["num_ids"])
def _ring_home_kernel(
    ids_ptr, out_ptr, num_ids, rows, EXPERTS: tl.constexpr, BLOCK: tl.constexpr
):
    """Every route at its own expert's row of a launch on the ring's storage."""
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    e = tl.load(ids_ptr + offs, mask=offs < num_ids, other=-1)
    routed = (e >= 0) & (e < EXPERTS)
    es = tl.where(routed, e, 0)
    home = es // BLOCK * rows + es % BLOCK
    tl.store(out_ptr + offs, tl.where(routed, home, -1), mask=offs < num_ids)


@triton.jit(do_not_specialize=["num_ids", "layer"])
def _ring_routes_kernel(
    ids_ptr,
    out_ptr,
    num_ids,
    copies_ptr,
    phase_ptr,
    layer,
    rows,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    RANKS: tl.constexpr,
    LAYERS: tl.constexpr,
    IDS: tl.constexpr,
):
    offs = tl.arange(0, IDS)
    e = tl.load(ids_ptr + offs, mask=offs < num_ids, other=-1)
    routed = (e >= 0) & (e < EXPERTS)
    # routes per expert; unrouted ids and padding lanes go to bins EXPERTS..
    # (a masked tl.histogram miscounts on ROCm)
    hist = tl.histogram(tl.where(routed, e, EXPERTS), 2 * EXPERTS)
    hist = tl.reshape(hist, [2, EXPERTS])
    count = tl.sum(tl.where(tl.arange(0, 2)[:, None] == 0, hist, 0), axis=0)
    half = tl.load(phase_ptr)
    copy = tl.load(
        copies_ptr + (half * LAYERS + layer) * EXPERTS + tl.arange(0, EXPERTS)
    )
    c = tl.reshape(count, [RANKS, BLOCK])
    held = tl.reshape(copy >= 0, [RANKS, BLOCK])
    load = tl.sum(c, axis=1)
    cap = tl.sum(tl.where(held, c, 0), axis=1)
    # arc[b, j]: the routes of blocks b, b - 1, .., b - j; at a busiest load T,
    # block b moves max_j(arc[b, j] - (j + 1) T) to rank b + 1 (`ring_policy.plan`)
    r = tl.arange(0, RANKS)
    roll = ((r[:, None] - r[None, :] + RANKS) % RANKS)[:, :, None] == r[None, None, :]
    arc = tl.cumsum(tl.sum(tl.where(roll, load[None, None, :], 0), axis=2), axis=1)
    span = r[None, :] + 1
    # the smallest T the copies allow, by bisection (T <= IDS)
    lo = (tl.sum(load, axis=0) + RANKS - 1) // RANKS
    hi = tl.max(load, axis=0)
    for _ in range(14):
        mid = (lo + hi) // 2
        moves = tl.maximum(tl.max(arc - span * mid, axis=1), 0)
        fits = tl.sum((moves > cap).to(tl.int32), axis=0) == 0
        hi = tl.where(fits, mid, hi)
        lo = tl.where(fits, lo, mid + 1)
    moves = tl.maximum(tl.max(arc - span * lo, axis=1), 0)
    # block b's copied experts take its moves, hottest first (ties: lower index)
    i = tl.arange(0, BLOCK)
    ci, cj = c[:, :, None], c[:, None, :]
    ahead = ((cj > ci) | ((cj == ci) & (i[None, None, :] < i[None, :, None]))) & held[
        :, None, :
    ]
    quota = tl.minimum(
        tl.maximum(moves[:, None] - tl.sum(tl.where(ahead, cj, 0), axis=2), 0), c
    )
    quota = tl.reshape(tl.where(held, quota, 0), [EXPERTS])
    # a route goes to the copy when its hash falls under the expert's quota
    es = tl.where(routed, e, 0)
    q = tl.gather(quota, es, 0).to(tl.uint32)
    n = tl.maximum(tl.gather(count, es, 0), 1).to(tl.uint32)
    h = (offs.to(tl.uint32) * tl.full([IDS], 0x9E3779B1, tl.uint32)) >> 8
    home = es // BLOCK * rows + es % BLOCK
    out = tl.where(h % n < q, tl.gather(copy, es, 0), home)
    tl.store(out_ptr + offs, tl.where(routed, out, -1), mask=offs < num_ids)


def ring_routes(topk_ids: torch.Tensor, ring: Any, layer: int) -> torch.Tensor:
    """`topk_ids` (global expert ids; < 0: not routed) as ids of a fused-EP
    launch on `ring`'s storage (`mono.ring.RingPool`; `block + slots` experts a
    rank, its own then its copies): at their own rows, except that from
    `RING_ROUTES_MIN_ROWS` rows the rank sends routes of copied experts to the
    copies so that its routes are balanced over the ranks, by the min-max flow
    formula of the ring's plan (`ring_policy.plan`) over each block's routes,
    the hottest copied experts first. The ranks plan on their own counts: the
    sum of balanced loads is balanced, and either holder of an expert computes
    the same output."""
    from .. import ring_policy as RP

    ids = topk_ids.reshape(-1)
    assert ids.numel() <= _RING_ROUTES_IDS, ids.shape
    out = torch.empty_like(ids)
    rows = ring.block + ring.slots
    if topk_ids.shape[0] < RING_ROUTES_MIN_ROWS:
        grid = (triton.cdiv(ids.numel(), 1024),)
        _ring_home_kernel[grid](
            ids, out, ids.numel(), rows, EXPERTS=RP.EXPERTS, BLOCK=ring.block
        )
        return out.view(topk_ids.shape)
    _ring_routes_kernel[(1,)](
        ids,
        out,
        ids.numel(),
        ring.copies,
        ring.tables[RP.T_PHASE :],
        layer,
        rows,
        EXPERTS=RP.EXPERTS,
        BLOCK=ring.block,
        RANKS=ring.world,
        LAYERS=RP.LAYERS,
        IDS=_RING_ROUTES_IDS,
        num_warps=8,
    )
    return out.view(topk_ids.shape)


_fused_ep_runtimes: dict[tuple[int, int, int, int, int, int], Any] = {}
_replicated_shared_warmed: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()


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
        ring: Any = None,
        layer: int = 0,
    ) -> None:
        self.runtime = runtime
        self.weights = weights
        self.norm_scale = norm_scale
        self.max_tokens = max_tokens
        # the ring placement whose copies the routes are balanced over
        self.ring, self.layer = ring, layer

    @classmethod
    def prepare(
        cls, moe, experts, ring: Any = None, layer: int = 0
    ) -> "AkrFusedEp | None":
        """With `ring` (`mono.ring.RingPool`), on its storage: MoE layer
        `layer`'s experts and copy slots, the routes balanced over the copies
        (`ring_routes`), when the ring is not the full one and the kernel takes
        that many experts a rank."""
        from amd_kernels.moe import (
            prepare_relu2_norm_expert_parallel,
            relu2_norm_expert_parallel_blocker,
        )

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
        shape = dict(
            hidden=moe.hidden_size, inter=moe.moe_intermediate_size, top_k=moe.top_k
        )
        if ring is not None and (
            ring.static  # (the full ring has no copy table: its copies never move)
            or relu2_norm_expert_parallel_blocker(
                ep.rank_in_group,
                ep.world_size,
                ep.cpu_group,
                dev,
                experts_per_rank=ring.block + ring.slots,
                **shape,
            )
        ):
            ring = None
        if ring is not None:
            epr = ring.block + ring.slots
        key = (id(ep), dev.index or 0, *shape.values(), epr)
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
                    experts_per_rank=epr,
                    max_tokens=1,
                    **shape,
                ),
            )
            if rt is None:
                return None
            _fused_ep_runtimes[key] = rt
        mod = importlib.import_module(type(rt).__module__)
        layout = {}
        if moe.relu2_row_skip:
            if (
                "w2_rows"
                not in inspect.signature(mod.ExpertWeights.from_shuffled).parameters
            ):
                covered(
                    "moe.relu2_norm_expert_parallel",
                    "amd_kernels fused EP without the row layout",
                )
                return None
            layout["w2_rows"] = True
        qc = experts.quant_config
        if ring is None:
            w = (routed.w13_weight, qc.w1_scale, routed.w2_weight, qc.w2_scale)
            norm_rows = routed.expert_output_norm_scale.data
        else:
            ext = ring.ext[layer]
            w = (ext["w13"], ext["w13s"], ext["w2"], ext["w2s"])
            norm_rows = ext["enorm"].view(epr, -1)
        weights = mod.ExpertWeights.from_shuffled(*w, **layout)
        max_tokens = int(getattr(mod, "MAX_TOKENS", 1024))
        if ring is not None:
            # a launch's routes fit one planner launch
            max_tokens = min(max_tokens, _RING_ROUTES_IDS // moe.top_k)
        # every rank's experts (and copies) in launch order
        norm_scale = ep.all_gather(norm_rows.contiguous(), dim=0).contiguous()
        if ring is not None:
            ring.norm_tables[layer] = norm_scale
            for n in (1, RING_ROUTES_MIN_ROWS):  # compile both launches
                ring_routes(
                    torch.zeros(n, moe.top_k, dtype=torch.int32, device=dev),
                    ring,
                    layer,
                )
        if first:
            rt.warm_up(weights, fp8_return=False)
            logger.info_once(
                "Ergo moe_fused_ep: ON (world=%d, epr=%d, max_chunk=%d, "
                "BF16 combine%s)",
                ep.world_size,
                epr,
                max_tokens,
                "" if ring is None else "; routes balanced over the ring's copies",
            )
        return cls(rt, weights, norm_scale, max_tokens, ring, layer)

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
                self._ids(topk_ids),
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
                self._ids(topk_ids[s:e]),
                self.norm_scale,
                eps,
                out=out[s:e],
                rows_hint=e - s,
                fp8_return=False,
            )
        return out

    def _ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        return (
            topk_ids
            if self.ring is None
            else ring_routes(topk_ids, self.ring, self.layer)
        )


# A replicated weight: BF16 [N, K], or MXFP8 (preshuffled codes, E8M0 scales).
ReplicatedWeight = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def _replicate(
    linear: torch.nn.Module, dim: int, quantize: bool, mx: bool
) -> ReplicatedWeight | None:
    """`linear`'s full weight on every rank, gathered on `dim`, in its own
    format (BF16 shards optionally quantized to MXFP8); None for any other."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        mxfp8_e4m3_quantize,
    )

    fmt = _linear_format(linear)
    if fmt == "mxfp8":
        rows = _mxfp8_rows(linear) if mx else None
        if rows is None:
            return None
        # MXFP8 blocks run along K, and a K shard is whole blocks: the
        # gathered codes and scales are the full weight's MXFP8 quantization.
        codes, scales = (tensor_model_parallel_all_gather(t, dim) for t in rows)
        q, s = codes.view(torch.float8_e4m3fn), scales
    elif fmt == "bf16" and linear.weight.dtype == torch.bfloat16:
        full = tensor_model_parallel_all_gather(linear.weight.data.contiguous(), dim)
        if not (quantize and full.shape[1] % MXFP8_BLOCK_SIZE == 0):
            return full
        q, s = mxfp8_e4m3_quantize(full)
        del full
    else:
        return None
    return (
        rocm_aiter_ops.shuffle_weight(q.contiguous()),
        s.contiguous().view(torch.float8_e8m0fnu),
    )


def _replicated_gemm(
    x: torch.Tensor, w: ReplicatedWeight, relu2: bool = False
) -> torch.Tensor:
    """`x @ w.T`; with `relu2` (MXFP8 `w` only), of ReLU²(x), applied in the
    activation quant."""
    assert not relu2 or isinstance(w, tuple)
    if not isinstance(w, tuple):
        return torch.ops.vllm.rocm_unquantized_gemm(x, w, None)
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
        mxfp8_e4m3_quantize_relu2,
    )

    quantize = mxfp8_e4m3_quantize_relu2 if relu2 else mxfp8_e4m3_quantize
    xq, xs = quantize(x.contiguous())
    return rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
        xq, w[0], xs.view(torch.float8_e8m0fnu), w[1], torch.bfloat16
    )


class ReplicatedSharedExpert:
    """Full shared-expert weights held on every rank for zero-collective
    token-sharded prefill MoE steps. Each of `up` / `down` follows its linear's
    format: online MXFP8 linears are gathered from their MXFP8 shards; BF16
    ones are gathered in BF16, or quantized to MXFP8 when requested on
    MX-capable ROCm GPUs. An MXFP8 weight is (preshuffled E4M3 codes, E8M0
    scales)."""

    def __init__(self, up: ReplicatedWeight, down: ReplicatedWeight) -> None:
        self.up = up
        self.down = down

    @classmethod
    def prepare(
        cls,
        up_proj: torch.nn.Module,
        down_proj: torch.nn.Module,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        prefer_mxfp8: bool,
    ) -> "ReplicatedSharedExpert | None":
        from vllm._aiter_ops import rocm_aiter_ops

        mx = current_platform.supports_mx() and rocm_aiter_ops.is_linear_enabled()
        # up is column-parallel (gathered on N), down row-parallel (on K).
        up = _replicate(up_proj, 0, prefer_mxfp8 and mx, mx)
        down = _replicate(down_proj, 1, prefer_mxfp8 and mx, mx)
        if up is None or down is None:
            return None
        inst = cls(up, down)
        up_shape, down_shape = (
            tuple((w[0] if isinstance(w, tuple) else w).shape) for w in (up, down)
        )
        logger.info_once(
            "Ergo moe_fused_ep replicated shared expert: up %s %s, down %s %s",
            "MXFP8" if isinstance(up, tuple) else "BF16",
            up_shape,
            "MXFP8" if isinstance(down, tuple) else "BF16",
            down_shape,
        )
        warm_key = (up_proj.weight.device.index or 0, up_shape, down_shape)
        if any(isinstance(w, tuple) for w in (up, down)) and (
            warm_key not in _replicated_shared_warmed
        ):
            _replicated_shared_warmed.add(warm_key)
            hidden = up_shape[1]
            for rows in (64, 128, 256, 512, 1024, 2048):
                x = torch.zeros(
                    (rows, hidden), dtype=torch.bfloat16, device=up_proj.weight.device
                )
                inst(x, act_fn)
            torch.accelerator.synchronize()
        return inst

    def __call__(
        self,
        x: torch.Tensor,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        h = _replicated_gemm(x, self.up)
        if isinstance(self.down, tuple) and isinstance(act_fn, ReLUSquaredActivation):
            # ReLU² in the down projection's MXFP8 quant: the same codes
            return _replicated_gemm(h, self.down, relu2=True)
        return _replicated_gemm(act_fn(h), self.down)
