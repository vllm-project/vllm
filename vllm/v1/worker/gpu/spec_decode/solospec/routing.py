# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared expert routing: every row of a draft block uses one set of experts.

An MoE pass costs by the distinct experts its rows select. The rows of a draft
block predict adjacent tokens of one request, so they can share a set chosen
for the whole block at a small loss of acceptance. Each row keeps its own
weights over that set. The rule, for a block of router probabilities `p`
(the sigmoid or the softmax of the logits, as the layer's own router scores):

- An expert's score is the mean of `p` over the block's rows, weighted by row
  (by default toward the first draft rows), plus the router's score bias if it
  has one.
- Rows can reserve places in the set for their own best experts, by `p` plus
  the bias. The first rows of a block decide how many drafts are accepted, so
  an adapter's settings usually reserve places for them.
- The set is the `top_k` best experts, reserved ones first. Row `r` weights
  expert `e` of the set with `p[r, e] ** weight_power`, normalized over the
  set.

The row weights, the reserved places and the weight power are settings of the
adapter (`SoloSpecOptions`), because an adapter is trained or tuned with them.
"""

import copy
from typing import Any

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.router.base_router import (
    BaseRouter,
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.solospec.config import SoloSpecOptions
from vllm.v1.worker.gpu.spec_decode.solospec.draft_pass import in_draft_pass

logger = init_logger(__name__)

# Default score weight of draft row 1, 2, ... of a block. The pending token,
# row 0, has none.
_DRAFT_ROW_WEIGHTS = (
    (10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5) + (1.0,) * 10 + (0.5,) * 12
)


def block_row_weights(
    block_len: int, device: torch.device, row_weights: list[float] | None = None
) -> torch.Tensor:
    """Each block row's share of the block's expert score."""
    if row_weights is None:
        last = len(_DRAFT_ROW_WEIGHTS) - 1
        row_weights = [0.0] + [
            _DRAFT_ROW_WEIGHTS[min(r, last)] for r in range(block_len - 1)
        ]
    if len(row_weights) < block_len or sum(row_weights[:block_len]) <= 0:
        raise ValueError(
            f"Shared expert routing needs a weight for each of the {block_len} "
            f"rows of a draft block, not {row_weights}."
        )
    weights = torch.tensor(row_weights[:block_len], dtype=torch.float32, device=device)
    return weights / weights.sum()


def reserved_places(
    block_len: int, top_k: int, device: torch.device, reserved: list[tuple[int, int]]
) -> torch.Tensor:
    """The (row, count) pairs of the rows a block has, `[num_pairs, 2]`."""
    if any(row < 0 or not 1 <= count <= top_k for row, count in reserved):
        raise ValueError(
            f"Shared expert routing can reserve 1 to {top_k} places of the set "
            f"for a row, not {reserved}."
        )
    pairs = [pair for pair in reserved if pair[0] < block_len]
    return torch.tensor(pairs, dtype=torch.int32, device=device).view(-1, 2)


def select_shared_experts_torch(
    # [num_blocks * block_len, num_experts]
    logits: torch.Tensor,
    # [block_len]
    row_weights: torch.Tensor,
    # [num_experts]
    bias: torch.Tensor,
    top_k: int,
    scale: float = 1.0,
    indices_dtype: torch.dtype = torch.int32,
    # [num_blocks * block_len]
    is_padding: torch.Tensor | None = None,
    # [num_pairs, 2]
    reserved: torch.Tensor | None = None,
    weight_power: float = 1.0,
    softmax: bool = False,
    out_k: int | None = None,
    max_reserved: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rule in torch operations: the reference for the kernel, and the
    path of devices without it. `max_reserved` only bounds the kernel's
    loops."""
    block_len = row_weights.shape[0]
    probs = logits.float().softmax(dim=-1) if softmax else logits.float().sigmoid()
    probs = probs.view(-1, block_len, logits.shape[-1])
    bias = bias.float()
    score = (probs * row_weights[:, None]).sum(dim=1) + bias
    bonus = torch.zeros_like(score)
    pairs = [] if reserved is None else reserved.tolist()
    # Lowest priority first, so that a higher one replaces it.
    for priority, (row, count) in reversed(list(enumerate(pairs))):
        own = (probs[:, row] + bias).topk(count).indices
        bonus.scatter_(1, own, 100.0 * (len(pairs) - priority))
    ids = (score + bonus).topk(top_k).indices[:, None].expand(-1, block_len, -1)
    weights = probs.gather(2, ids) ** weight_power
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20) * scale
    weights, ids = weights.reshape(-1, top_k), ids.reshape(-1, top_k)
    if is_padding is not None:
        weights = weights.masked_fill(is_padding[:, None], 0.0)
        ids = ids.masked_fill(is_padding[:, None], -1)
    if out_k is not None and out_k > top_k:
        weights = torch.nn.functional.pad(weights, (0, out_k - top_k), value=0.0)
        ids = torch.nn.functional.pad(ids, (0, out_k - top_k), value=-1)
    return weights, ids.to(indices_dtype)


@triton.jit
def _shared_experts_kernel(
    logits_ptr,
    row_weights_ptr,
    bias_ptr,
    reserved_ptr,
    is_padding_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    scale,
    BLOCK_LEN: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOP_K: tl.constexpr,
    OUT_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_RESERVED: tl.constexpr,
    MAX_COUNT: tl.constexpr,
    WEIGHT_POWER: tl.constexpr,
    SOFTMAX: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    """One program routes one block; see `select_shared_experts_torch`."""
    first_row = tl.program_id(0).to(tl.int64) * BLOCK_LEN
    rows = tl.arange(0, BLOCK_R)
    row_mask = rows < BLOCK_LEN
    experts = tl.arange(0, BLOCK_N)
    expert_mask = experts < NUM_EXPERTS

    row_offsets = (first_row + rows) * NUM_EXPERTS
    logits = tl.load(
        logits_ptr + row_offsets[:, None] + experts[None, :],
        mask=row_mask[:, None] & expert_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    if SOFTMAX:
        shifted = tl.where(expert_mask[None, :], logits, -float("inf"))
        shifted = shifted - tl.max(shifted, axis=1)[:, None]
        probs = tl.exp(shifted)
        probs = probs / tl.sum(probs, axis=1)[:, None]
    else:
        probs = 1.0 / (1.0 + tl.exp(-logits))
    bias = tl.load(bias_ptr + experts, mask=expert_mask, other=0.0).to(tl.float32)
    # Rows past the block have weight 0.
    row_weights = tl.load(row_weights_ptr + rows, mask=row_mask, other=0.0)
    score = tl.sum(probs * row_weights[:, None], axis=0) + bias

    # Pair i's `count` best experts of its row get the bonus of its priority.
    bonus = tl.zeros([BLOCK_N], dtype=tl.float32)
    for i in tl.static_range(NUM_RESERVED):
        row = tl.load(reserved_ptr + 2 * i)
        count = tl.load(reserved_ptr + 2 * i + 1)
        key = tl.sum(tl.where(rows[:, None] == row, probs, 0.0), axis=0) + bias
        key = tl.where(key == key, key, -1e30)
        key = tl.where(expert_mask, key, -float("inf"))
        # A row reserves at most MAX_COUNT places; its count is data. The
        # argmax takes the lowest expert id of equal keys.
        for rank in tl.static_range(MAX_COUNT):
            expert = tl.argmax(key, axis=0, tie_break_left=True)
            is_expert = (experts == expert) & (rank < count)
            bonus = tl.where(
                is_expert, tl.maximum(bonus, 100.0 * (NUM_RESERVED - i)), bonus
            )
            key = tl.where(is_expert, -float("inf"), key)
    score = score + bonus
    # A NaN score must still give TOP_K distinct, valid experts.
    score = tl.where(score == score, score, -1e30)
    score = tl.where(expert_mask, score, -float("inf"))

    slots = tl.arange(0, BLOCK_K)
    slot_mask = slots < TOP_K
    # Slots past TOP_K, up to the kernel's OUT_K, stay expert -1 with weight 0.
    ids = tl.full([BLOCK_K], -1, dtype=tl.int32)
    for slot in tl.static_range(TOP_K):
        expert = tl.argmax(score, axis=0, tie_break_left=True).to(tl.int32)
        ids = tl.where(slots == slot, expert, ids)
        score = tl.where(experts == expert, -float("inf"), score)

    out_mask = row_mask[:, None] & slot_mask[None, :]
    chosen = tl.load(
        logits_ptr + row_offsets[:, None] + ids[None, :], mask=out_mask, other=0.0
    ).to(tl.float32)
    if SOFTMAX:
        # The row's normalization cancels over the set: only the logits count.
        chosen = tl.where(out_mask, chosen, -float("inf"))
        weights = tl.exp(WEIGHT_POWER * (chosen - tl.max(chosen, axis=1)[:, None]))
    else:
        # sigmoid(x) ** power, which stays finite for any x.
        weights = tl.exp(-WEIGHT_POWER * tl.log(1.0 + tl.exp(-chosen)))
    weights = tl.where(out_mask, weights, 0.0)
    total = tl.maximum(tl.sum(weights, axis=1), 1e-20)
    weights = weights * (scale / total)[:, None]
    out_ids = tl.zeros([BLOCK_R, BLOCK_K], dtype=tl.int32) + ids[None, :]

    if HAS_PADDING:
        is_padding = tl.load(
            is_padding_ptr + first_row + tl.minimum(rows, BLOCK_LEN - 1)
        )
        weights = tl.where(is_padding[:, None], 0.0, weights)
        out_ids = tl.where(is_padding[:, None], -1, out_ids)

    out_offsets = ((first_row + rows) * OUT_K)[:, None] + slots[None, :]
    store_mask = row_mask[:, None] & (slots < OUT_K)[None, :]
    tl.store(topk_weights_ptr + out_offsets, weights, mask=store_mask)
    tl.store(topk_ids_ptr + out_offsets, out_ids, mask=store_mask)


def select_shared_experts(
    # [num_blocks * block_len, num_experts]
    logits: torch.Tensor,
    # [block_len]
    row_weights: torch.Tensor,
    # [num_experts]
    bias: torch.Tensor,
    top_k: int,
    scale: float = 1.0,
    indices_dtype: torch.dtype = torch.int32,
    # [num_blocks * block_len]
    is_padding: torch.Tensor | None = None,
    # [num_pairs, 2]
    reserved: torch.Tensor | None = None,
    weight_power: float = 1.0,
    softmax: bool = False,
    out_k: int | None = None,
    max_reserved: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row weights and the block's expert ids, both `[num_rows, out_k]`,
    in one kernel launch. Padding rows get weight 0 and expert -1, and so do
    the slots past `top_k` when `out_k` is larger."""
    num_rows, num_experts = logits.shape
    block_len = row_weights.shape[0]
    out_k = out_k or top_k
    assert out_k >= top_k
    assert logits.is_contiguous() and bias.is_contiguous()
    assert is_padding is None or is_padding.is_contiguous()
    topk_weights = logits.new_empty((num_rows, out_k), dtype=torch.float32)
    topk_ids = logits.new_empty((num_rows, out_k), dtype=indices_dtype)
    if num_rows > 0:
        _shared_experts_kernel[(num_rows // block_len,)](
            logits,
            row_weights,
            bias,
            reserved,
            is_padding,
            topk_weights,
            topk_ids,
            scale,
            BLOCK_LEN=block_len,
            BLOCK_R=triton.next_power_of_2(block_len),
            NUM_EXPERTS=num_experts,
            BLOCK_N=triton.next_power_of_2(num_experts),
            TOP_K=top_k,
            OUT_K=out_k,
            BLOCK_K=triton.next_power_of_2(out_k),
            NUM_RESERVED=0 if reserved is None else reserved.shape[0],
            # The largest count of a pair, if the caller knows it.
            MAX_COUNT=top_k if max_reserved is None else max_reserved,
            WEIGHT_POWER=weight_power,
            SOFTMAX=softmax,
            HAS_PADDING=is_padding is not None,
            # Fastest for 512 experts and 12-row blocks on GB200 (6 us, 2 warps 8 us).
            num_warps=4,
        )
    return topk_weights, topk_ids


class SharedExpertsRouter(BaseRouter):
    """Routes each draft block to one set of experts, with the scoring
    function, the score bias and the weight scale of the layer's own router.

    `kernel_top_k` is the number of slots for each token that the expert
    kernel takes; the slots past the set's `top_k` get expert -1."""

    def __init__(
        self,
        router: FusedTopKBiasRouter | GroupedTopKRouter | FusedTopKRouter,
        block_len: int,
        options: SoloSpecOptions,
        device: torch.device,
        kernel_top_k: int | None = None,
    ) -> None:
        super().__init__(options.moe_top_k or router.top_k, router.global_num_experts)
        self.kernel_top_k = kernel_top_k or self.top_k
        bias = getattr(router, "e_score_correction_bias", None)
        # A plain tensor, so that this module does not own the parameter.
        self.bias = (
            torch.zeros(router.global_num_experts, device=device)
            if bias is None
            else bias.detach()
        )
        self.scale = getattr(router, "routed_scaling_factor", 1.0)
        self.softmax = router.scoring_func == "softmax"
        self.row_weights = block_row_weights(
            block_len, device, options.moe_shared_row_weights
        )
        self.reserved = reserved_places(
            block_len, self.top_k, device, options.moe_shared_reserved
        )
        # The largest count of the pairs of rows that a block has.
        self.max_reserved = max(
            (count for row, count in options.moe_shared_reserved if row < block_len),
            default=0,
        )
        self.weight_power = options.moe_shared_weight_power
        self._routing_method_type = router.routing_method_type

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return self._routing_method_type

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_rows = router_logits.shape[0]
        block_len = self.row_weights.shape[0]
        if num_rows % block_len != 0:
            raise ValueError(
                f"Shared expert routing got {num_rows} rows, which is not a "
                f"whole number of {block_len}-row draft blocks."
            )
        select = (
            select_shared_experts
            if router_logits.is_cuda
            else select_shared_experts_torch
        )
        return select(
            router_logits,
            self.row_weights,
            self.bias,
            self.top_k,
            self.scale,
            torch.int32 if indices_type is None else indices_type,
            get_moe_padding_mask(num_rows),
            self.reserved,
            self.weight_power,
            self.softmax,
            self.kernel_top_k,
            self.max_reserved,
        )


def router_unsupported_reason(router: FusedMoERouter, shared: bool) -> str | None:
    """Why the draft pass cannot route a layer with this router itself (with a
    `SharedExpertsRouter` when `shared`, else with fewer experts), or None."""
    if isinstance(router, (RoutingSimulatorRouter, ZeroExpertRouter)):
        # The MoE runner acts on these router types themselves.
        return f"the layer routes with {type(router).__name__}"
    if not shared:
        return None
    if isinstance(router, FusedTopKRouter):
        if router.renormalize and router.scoring_func in ("sigmoid", "softmax"):
            return None
        return f"{type(router).__name__} does not normalize its weights"
    if not (
        isinstance(router, (FusedTopKBiasRouter, GroupedTopKRouter))
        and router.scoring_func == "sigmoid"
        and router.renormalize
        and router.e_score_correction_bias is not None
        and router.num_fused_shared_experts == 0
    ):
        return (
            f"{type(router).__name__} is not top-k routing with normalized "
            "sigmoid or softmax weights"
        )
    if (
        isinstance(router, GroupedTopKRouter)
        and router.topk_group < router.num_expert_group
    ):
        return "the router selects expert groups first"
    return None


def _kernel_top_k(runner: MoERunner, top_k: int) -> int | str:
    """The number of expert slots for each token that the layer's expert
    kernel takes when a token uses `top_k` experts, or why it cannot take
    them. Some expert kernels take a fixed number from their config; if such a
    kernel skips the slots of expert -1, the slots past `top_k` get -1."""
    kernel = runner.routed_experts.quant_method.moe_kernel
    if kernel is None:
        return top_k
    experts = kernel.fused_experts
    fixed_top_k = getattr(experts, "topk", top_k)
    if fixed_top_k == top_k:
        return top_k
    if fixed_top_k > top_k and experts.skips_invalid_expert_ids():
        return fixed_top_k
    return (
        f"the {type(experts).__name__} expert kernel takes {fixed_top_k} experts "
        f"for each token, not {top_k}"
    )


class DraftAwareRouter(BaseRouter):
    """A MoE layer's router once draft routing is installed: inside a draft
    pass it selects experts with the draft rule, otherwise with the layer's own
    router. Everything else comes from the layer's own router."""

    def __init__(self, own: BaseRouter, draft: BaseRouter) -> None:
        super().__init__(own.top_k, own.global_num_experts, own.eplb_state)
        self.own = own
        self.draft = draft

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return self.own.routing_method_type

    @property
    def kernel_routing_method_type(self) -> RoutingMethodType:
        return self.own.kernel_routing_method_type

    @property
    def supports_monolithic_kernels(self) -> bool:
        return self.own.supports_monolithic_kernels

    @property
    def masks_padding(self) -> bool:
        return self.own.masks_padding

    def prepare_monolithic_logits(self, router_logits: torch.Tensor) -> torch.Tensor:
        return self.own.prepare_monolithic_logits(router_logits)

    def set_capture_fn(self, capture_fn: Any) -> None:
        # Routing capture records the target's routing, not the draft's.
        self.own.set_capture_fn(capture_fn)

    def select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        topk_indices_dtype: torch.dtype | None = None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The MoE runner calls this inside its custom op, so the flag is read
        # at run time.
        router = self.draft if in_draft_pass() else self.own
        return router.select_experts(
            hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids
        )

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("DraftAwareRouter routes through select_experts")

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            own = self._modules.get("own")
            if own is None or name == "draft":
                raise
            return getattr(own, name)


class DraftRouting:
    """Expert routing that the target's MoE layers use only inside a draft
    pass: one set of experts for each draft block (`shared`), or fewer experts
    for each token. The layers keep their own routers for every other pass,
    and a layer that cannot take the draft routing also in a draft pass."""

    def __init__(
        self,
        model: nn.Module,
        block_len: int,
        options: SoloSpecOptions,
    ) -> None:
        shared = options.moe_routing == "shared"
        self._routers: list[tuple[MoERunner, BaseRouter]] = []
        for runner in model.modules():
            if not isinstance(runner, MoERunner):
                continue
            router = runner.router
            top_k = options.moe_top_k or router.top_k
            if top_k > router.global_num_experts:
                raise ValueError(
                    f"SoloSpec moe_top_k={top_k} is more than the "
                    f"{router.global_num_experts} experts of a MoE layer."
                )
            reason = None
            if runner.routed_experts.quant_method.is_monolithic:
                reason = "the MoE kernel selects the experts itself"
            else:
                reason = router_unsupported_reason(router, shared)
            kernel_top_k = top_k
            if reason is None:
                width = _kernel_top_k(runner, top_k)
                if isinstance(width, str):
                    reason = width
                elif width != top_k and not shared:
                    # The layer's own rule writes `top_k` slots.
                    reason = (
                        f"the expert kernel takes {width} experts for each "
                        f"token, not {top_k}"
                    )
                else:
                    kernel_top_k = width
            if reason is not None:
                logger.warning_once(
                    "SoloSpec drafts MoE layers with the target's routing: %s.",
                    reason,
                )
                continue
            draft_router: BaseRouter
            if shared:
                assert isinstance(
                    router, (FusedTopKBiasRouter, GroupedTopKRouter, FusedTopKRouter)
                )
                device = next(runner.parameters()).device
                draft_router = SharedExpertsRouter(
                    router, block_len, options, device, kernel_top_k
                )
            else:
                # The layer's own rule, over fewer experts.
                assert options.moe_top_k is not None
                draft_router = copy.copy(router)
                draft_router.top_k = options.moe_top_k
            self._routers.append((runner, draft_router))

    def install(self) -> None:
        """Gives each MoE layer its draft router, once, at load time: the
        layer's router becomes a `DraftAwareRouter`. No pass changes it."""
        for runner, draft_router in self._routers:
            runner.router = DraftAwareRouter(runner.router, draft_router)
