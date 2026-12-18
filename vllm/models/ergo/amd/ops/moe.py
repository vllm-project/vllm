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
- `tp_stage1`: under TP-sharded experts, stage 1 of the MXFP8 prefill chain on
  copy-engine steps on MXFP8 rows, with the GEMM1 epilogue writing the MXFP8
  intermediate (`moe.relu2_gemm1_mxfp8`), in place of AITER's BF16-activation
  stage 1 and the separate quant.
- `tp_stage2`: under TP-sharded experts with the intermediate gathered on the
  copy engines, stage 2 reads every rank's MXFP8 intermediate where it landed
  (`moe.relu2_gemm2_mxfp8`), in place of the gather into rows, the sorts and
  AITER's stage 2.
- `tp_fused`: under TP-sharded experts with MXFP8 activations on a TP4 / TP8
  group of one node, the steps whose rows the entry takes run the routed
  experts and the shared expert's normed rows in one cross-rank launch after a
  sort launch (`moe.relu2_norm_tensor_parallel`), on the no-sort router's MXFP8
  rows and its own copy of the gate (+4 MiB per layer), in place of the whole
  TP chain after the shared up projection.

Every route serves the rows its entry accepts; anything else runs the stock
path. `amd_kernels` imports are lazy.
"""

import functools
import importlib
import inspect
from collections.abc import Callable
from typing import Any, ClassVar

import torch

from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, available, covered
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
        "tp_stage1",
        "tp_stage2",
        "tp_fused",
    ),
    needs={"moe_router": ("moe_experts",), "shared_overlap": ("moe_experts",)},
)


def relu2_row_skip_refusals(vllm_config) -> list[str]:
    """Why `AmdKernelsConfig.ergo_relu2_row_skip` cannot run in this deployment
    (every reason; none when it is off). The re-laid w2 has two readers, the
    `moe_experts` route and the expert-parallel monokernel, so every other MoE
    call must take the route."""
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
    if akr.ergo_fused_ep_prefill:
        reasons.append(
            "ergo_relu2_row_skip and ergo_fused_ep_prefill exclude each other: "
            "fused EP reads the routed w2 in AITER's layout"
        )
    pc = vllm_config.parallel_config
    if not pc.enable_expert_parallel:
        # (the monokernel's TP-sharded experts read AITER's layout too)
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
    gate-only ReLU² MXFP4 experts with bf16 activations. Rows of routes to
    experts on other ranks stay zero."""
    num_tokens, top_k = topk_ids.shape
    topk_ids = topk_ids.to(torch.int32)
    ones = torch.ones(
        num_tokens, top_k, dtype=torch.float32, device=hidden_states.device
    )
    act = relu2_mxfp4_stage1(
        hidden_states, w1, w2, w1_scale, topk_ids, ones, expert_mask
    )
    srt = relu2_route_sort(topk_ids, ones, w2, hidden_states.dtype, expert_mask)
    return relu2_mxfp4_stage2(
        act.view(num_tokens * top_k, -1), None, w1, w2, w2_scale, srt
    )


def relu2_topk_sort(
    topk_ids: torch.Tensor,
    ones: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    dtype: torch.dtype,
    expert_mask: torch.Tensor | None = None,
) -> tuple:
    """Stage 1's top-k sort (`relu2_mxfp4_stage1`): sorted ids, weights,
    expert ids and valid counts, at `_relu2_routes_block_m` of the routes."""
    from aiter.fused_moe import get_inter_dim, moe_sorting

    _, hidden_size, _ = get_inter_dim(w1.shape, w2.shape)
    num_experts = w1.shape[0] if expert_mask is None else expert_mask.numel()
    return moe_sorting(
        topk_ids,
        ones,
        num_experts,
        hidden_size,
        dtype,
        block_size=_relu2_routes_block_m(topk_ids.numel()),
        expert_mask=expert_mask,
        accumulate=False,
    )[:4]


def tp_stage1_blocker(
    w1: torch.Tensor, w1_scale: torch.Tensor, rows: int, top_k: int
) -> str | None:
    """Why route `tp_stage1` can't serve a call of `rows` tokens on this
    layer's TP-sharded experts, or None: `amd_kernels`'
    `relu2_gemm1_mxfp8_blocker`, from metadata."""
    try:
        from amd_kernels.moe import relu2_gemm1_mxfp8_blocker
    except ImportError:
        return "amd_kernels has no relu2_gemm1_mxfp8"
    hidden = 2 * w1.shape[-1]

    def meta(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device="meta")

    return relu2_gemm1_mxfp8_blocker(
        meta(rows, hidden, dtype=torch.float8_e4m3fn),
        meta(rows, hidden // 32, dtype=torch.uint8),
        w1,
        w1_scale,
        meta(rows, top_k, dtype=torch.int32),
    )


def relu2_tp_stage1_mxfp8(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route `tp_stage1`: the MXFP8 ReLU² stage-1 rows of every route over this
    rank's columns of `w1`, as `[routes, columns]` e4m3 codes and `[routes,
    columns / 32]` e8m0 (uint8, row-major): the bf16 rows quantized to MXFP8,
    then `amd_kernels`' `relu2_gemm1_mxfp8`."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip
    from amd_kernels.moe import relu2_gemm1_mxfp8

    xq, xs = per_1x32_mx_quant_hip(
        hidden_states, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0, shuffle=False
    )
    return relu2_gemm1_mxfp8(xq, xs.view(torch.uint8), w1, w1_scale, topk_ids)


def relu2_mxfp4_stage1(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    ones: torch.Tensor,
    expert_mask: torch.Tensor | None = None,
    srt: tuple | None = None,
) -> torch.Tensor:
    """Stage 1 of gate-only ReLU² MXFP4 experts on the unexpanded bf16 rows
    with the top-k sort (`srt`, else `relu2_topk_sort`): `[num_tokens, top_k,
    intermediate]` (`w2` for its shape only)."""
    from aiter import ActivationType
    from aiter.fused_moe import cktile_moe_stage1, get_inter_dim

    num_tokens, top_k = topk_ids.shape
    _, _, inter_dim = get_inter_dim(w1.shape, w2.shape)
    block_m = _relu2_routes_block_m(num_tokens * top_k)
    if srt is None:
        srt = relu2_topk_sort(topk_ids, ones, w1, w2, hidden_states.dtype, expert_mask)
    sorted_ids, _, sorted_expert_ids, num_valid_ids = srt
    act = hidden_states.new_empty(num_tokens, top_k, inter_dim)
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
    return act


def relu2_route_sort(
    topk_ids: torch.Tensor,
    ones: torch.Tensor,
    w2: torch.Tensor,
    dtype: torch.dtype,
    expert_mask: torch.Tensor | None = None,
    block_m: int | None = None,
) -> tuple:
    """Stage 2's sort of every route as its own top-1 row, so stage 2 writes
    each route's row instead of summing the routes; its last item is the
    zeroed `[routes, w2 rows]` output."""
    from aiter.fused_moe import moe_sorting

    num_experts = w2.shape[0] if expert_mask is None else expert_mask.numel()
    return moe_sorting(
        topk_ids.reshape(-1, 1),
        ones.reshape(-1, 1),
        num_experts,
        w2.shape[1],
        dtype,
        block_size=block_m or _relu2_routes_block_m(topk_ids.numel()),
        expert_mask=expert_mask,
    )


def tp_stage2_blocker(
    codes: torch.Tensor,
    scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
) -> str | None:
    """Why route `tp_stage2` can't serve stage 2 of `topk_ids`' routes on the
    intermediate `codes` / `scales`, or None: `amd_kernels`'
    `relu2_gemm2_mxfp8_blocker`, from metadata."""
    try:
        from amd_kernels.moe import relu2_gemm2_mxfp8_blocker
    except ImportError:
        return "amd_kernels has no relu2_gemm2_mxfp8"
    return relu2_gemm2_mxfp8_blocker(codes, scales, w2, w2_scale, topk_ids)


def relu2_tp_stage2_mxfp8(
    codes: torch.Tensor,
    scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Route `tp_stage2`: `[routes, w2 rows]` stage-2 rows of every route of
    `topk_ids` from the whole MXFP8 intermediate, as `[routes, I]` rows or as
    the `[tp, routes, I / tp]` K blocks of every rank's slot
    (`amd_kernels`' `relu2_gemm2_mxfp8`)."""
    from amd_kernels.moe import relu2_gemm2_mxfp8

    return relu2_gemm2_mxfp8(codes, scales, w2, w2_scale, topk_ids)


def relu2_mxfp4_stage2(
    act: torch.Tensor,
    act_scale: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    srt: tuple,
    block_m: int | None = None,
) -> torch.Tensor:
    """Stage 2 of the `[routes, intermediate]` rows `act` (bf16, or MXFP8
    codes with their unsorted e8m0 scales `act_scale`), sorted by `srt`
    (`relu2_route_sort`, the same `block_m`), into its output (`w1` for its
    shape only)."""
    from aiter import ActivationType, dtypes
    from aiter.fused_moe import cktile_moe_stage2
    from aiter.ops.quant import mxfp4_moe_sort_hip

    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, routes = srt
    rows, inter = act.shape
    if act_scale is not None:
        sorted_scale = torch.empty(
            triton.cdiv(sorted_ids.shape[0], 32) * 32,
            triton.cdiv(inter // 32, 8) * 8,
            dtype=dtypes.fp8_e8m0,
            device=act.device,
        )
        mxfp4_moe_sort_hip(
            sorted_scale,
            act_scale.view(dtypes.fp8_e8m0),
            sorted_ids,
            num_valid_ids,
            rows,
            inter,
        )
        act, act_scale = act.view(dtypes.fp8), sorted_scale
    cktile_moe_stage2(
        act.view(rows, 1, inter),
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        routes,
        1,
        w2_scale,
        act_scale,
        block_m or _relu2_routes_block_m(rows),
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
