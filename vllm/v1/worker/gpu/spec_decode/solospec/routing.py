# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared routing: every row of a draft block uses one set of experts.

A MoE layer costs by the distinct experts that its rows select. The rows of a
draft block predict adjacent tokens of one request, so they can share one set
of experts, chosen for the whole block, at a small loss of acceptance. Each
row keeps its own weights over that set. The rule, for a block of router
probabilities `p` (the sigmoid of the router logits):

- An expert's score is the mean of `p` over the block's rows, weighted by row
  (by default toward the first draft rows), plus the router's score bias.
- Rows can reserve places in the set for their own best experts, by `p` plus
  the score bias. The first rows of a block decide how many drafts are
  accepted, so an adapter's settings usually reserve places for them.
- The set is the `top_k` best experts, reserved ones first. Row `r` weights
  expert `e` of the set by `p[r, e] ** weight_power`, normalized over the set
  (a softmax of `weight_power * log p`, which stays exact for small `p`).

The row weights, the reserved places and the weight power are settings of the
adapter (`solospec_config.json`), because the adapter is trained with them.

A reserved expert gets `RESERVED_BONUS` for each level of priority on top of
its score. The set holds the reserved experts first only if the bonus is larger
than any difference of two scores of the layer: 1 (the range of a mean of
probabilities) plus the spread of the layer's score bias (largest minus
smallest). A bias that is the same for all experts cancels. The score bias of
Nemotron-3.5 routers is large (34 to 56 in Nemotron-3.5-Lightning, 4 to 48 in
Nemotron-3.5-Super), but within one layer it spreads by at most 0.5, far below
the bonus. `check_score_bias` checks this for each layer whose rows reserve
experts.
"""

import math
from collections.abc import Sequence

import torch

from vllm.triton_utils import tl, triton

# Default score weight of draft row 1, 2, ... of a block: the loss weight of
# each draft position in SoloSpec training, largest for the first drafts,
# which decide how many drafts are accepted. Later rows take the last weight.
# The pending token, row 0, has none.
_DRAFT_ROW_WEIGHTS = (
    (10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5) + (1.0,) * 10 + (0.5,) * 12
)
# The score bonus of a reserved expert for each level of priority.
RESERVED_BONUS = 100.0


def block_row_weights(
    block_len: int, device: torch.device, row_weights: Sequence[float] | None = None
) -> torch.Tensor:
    """Each block row's share of the block's expert score."""
    if row_weights is None:
        last = len(_DRAFT_ROW_WEIGHTS) - 1
        row_weights = [0.0] + [
            _DRAFT_ROW_WEIGHTS[min(r, last)] for r in range(block_len - 1)
        ]
    weights = row_weights[:block_len]
    if (
        len(weights) < block_len
        or not all(math.isfinite(w) and w >= 0 for w in weights)
        or sum(weights) <= 0
    ):
        raise ValueError(
            f"Shared routing needs a finite, nonnegative weight for each of the "
            f"{block_len} rows of a draft block, one of them positive, not "
            f"{row_weights}."
        )
    # Scaled by the largest first, so that tiny weights stay nonzero in FP32.
    largest = max(weights)
    tensor = torch.tensor(
        [w / largest for w in weights], dtype=torch.float32, device=device
    )
    return tensor / tensor.sum()


def check_score_bias(bias: torch.Tensor, name: str) -> None:
    """Raises if the reserved places cannot outrank every other expert of a
    layer with this score bias (see the module docstring)."""
    spread = (bias.max() - bias.min()).item()
    if 1.0 + spread >= RESERVED_BONUS:
        raise ValueError(
            f"Shared routing cannot reserve experts of {name}: its score bias "
            f"spreads by {spread:.1f}, so a score can differ from another by "
            f"more than the bonus {RESERVED_BONUS} of a reserved expert."
        )


def select_shared_experts_torch(
    # [num_blocks * block_len, num_experts]
    logits: torch.Tensor,
    # [block_len]
    row_weights: torch.Tensor,
    # [num_experts]
    bias: torch.Tensor,
    # [num_pairs, 2] (row, count)
    reserved: torch.Tensor,
    top_k: int,
    weight_power: float,
    out_k: int,
    indices_dtype: torch.dtype,
    # [num_blocks * block_len]
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rule in torch operations: the reference of the kernel, and the
    path of devices without Triton."""
    block_len = row_weights.shape[0]
    logits = logits.float().view(-1, block_len, logits.shape[-1])
    probs = logits.sigmoid()
    bias = bias.float()
    score = (probs * row_weights[:, None]).sum(dim=1) + bias
    bonus = torch.zeros_like(score)
    pairs = reserved.tolist()
    # Lowest priority first, so that a higher one replaces it.
    for priority, (row, count) in reversed(list(enumerate(pairs))):
        own = (probs[:, row] + bias).topk(count).indices
        bonus.scatter_(1, own, RESERVED_BONUS * (len(pairs) - priority))
    ids = (score + bonus).topk(top_k).indices[:, None].expand(-1, block_len, -1)
    log_probs = torch.nn.functional.logsigmoid(logits.gather(2, ids))
    weights = torch.softmax(weight_power * log_probs, dim=-1)
    weights, ids = weights.reshape(-1, top_k), ids.reshape(-1, top_k)
    if is_padding is not None:
        weights = weights.masked_fill(is_padding[:, None], 0.0)
        ids = ids.masked_fill(is_padding[:, None], -1)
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
    bonus_unit,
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
    HAS_PADDING: tl.constexpr,
):
    """Shared routing of one draft block for each program: scores the experts
    over the block's rows, selects the set (reserved places first), and writes
    the weights of each row over the set. The rule is that of
    `select_shared_experts_torch`."""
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
                is_expert, tl.maximum(bonus, bonus_unit * (NUM_RESERVED - i)), bonus
            )
            key = tl.where(is_expert, -float("inf"), key)
    score = score + bonus
    # A NaN score must still give TOP_K distinct, valid experts.
    score = tl.where(score == score, score, -1e30)
    score = tl.where(expert_mask, score, -float("inf"))

    slots = tl.arange(0, BLOCK_K)
    slot_mask = slots < TOP_K
    # Slots past TOP_K, up to OUT_K, stay expert -1 with weight 0.
    ids = tl.full([BLOCK_K], -1, dtype=tl.int32)
    for slot in tl.static_range(TOP_K):
        expert = tl.argmax(score, axis=0, tie_break_left=True).to(tl.int32)
        ids = tl.where(slots == slot, expert, ids)
        score = tl.where(experts == expert, -float("inf"), score)

    out_mask = row_mask[:, None] & slot_mask[None, :]
    chosen = tl.load(
        logits_ptr + row_offsets[:, None] + ids[None, :], mask=out_mask, other=0.0
    ).to(tl.float32)
    # power * log(sigmoid(x)), finite for any x, and its softmax over the set.
    log_probs = tl.minimum(chosen, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(chosen)))
    log_weights = tl.where(out_mask, WEIGHT_POWER * log_probs, -float("inf"))
    row_max = tl.where(row_mask, tl.max(log_weights, axis=1), 0.0)
    weights = tl.exp(log_weights - row_max[:, None])
    # The largest weight of a row is 1; rows past the block have none.
    weights = weights / tl.maximum(tl.sum(weights, axis=1), 1.0)[:, None]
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
    # [num_pairs, 2] (row, count)
    reserved: torch.Tensor,
    top_k: int,
    weight_power: float,
    out_k: int,
    indices_dtype: torch.dtype,
    # [num_blocks * block_len]
    is_padding: torch.Tensor | None = None,
    max_count: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's weights and the block's expert ids, both `[num_rows,
    out_k]`, in one kernel launch. Padding rows get weight 0 and expert -1,
    and so do the slots past `top_k`. `max_count` bounds the reserved count of
    a pair (default `top_k`); it only shortens the kernel's loops."""
    num_rows, num_experts = logits.shape
    block_len = row_weights.shape[0]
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
            RESERVED_BONUS,
            BLOCK_LEN=block_len,
            BLOCK_R=triton.next_power_of_2(block_len),
            NUM_EXPERTS=num_experts,
            BLOCK_N=triton.next_power_of_2(num_experts),
            TOP_K=top_k,
            OUT_K=out_k,
            BLOCK_K=triton.next_power_of_2(out_k),
            NUM_RESERVED=reserved.shape[0],
            MAX_COUNT=top_k if max_count is None else max_count,
            WEIGHT_POWER=weight_power,
            HAS_PADDING=is_padding is not None,
            # Fastest for 512 experts and 12-row blocks on GB200 (6 us, 2 warps 8 us).
            num_warps=4,
        )
    return topk_weights, topk_ids


class SharedRouting:
    """The shared routing rule of an adapter, for draft blocks of
    `block_len` rows. A block's set has `top_k` experts, or as many as the
    layer routes a token to. `reserved` holds (row, count) pairs, highest
    priority first; the pairs of rows past the block are left out."""

    def __init__(
        self,
        block_len: int,
        device: torch.device,
        top_k: int | None = None,
        row_weights: Sequence[float] | None = None,
        reserved: Sequence[tuple[int, int]] = (),
        weight_power: float = 1.0,
    ) -> None:
        pairs = [(row, count) for row, count in reserved if row < block_len]
        if any(row < 0 or count < 1 for row, count in pairs):
            raise ValueError(
                f"Shared routing reserves `count >= 1` places for a `row >= 0`, "
                f"not {reserved}."
            )
        self.top_k = top_k
        self.row_weights = block_row_weights(block_len, device, row_weights)
        self.reserved = torch.tensor(pairs, dtype=torch.int32, device=device).view(
            -1, 2
        )
        self.max_count = max((count for _, count in pairs), default=0)
        self.weight_power = weight_power

    def select(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        out_k: int,
        indices_dtype: torch.dtype,
        is_padding: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's weights (summing to 1) and its block's `top_k` expert
        ids, both `[num_rows, out_k]`, for whole draft blocks of `logits`.
        Slots past `top_k` and padding rows get expert -1 with weight 0."""
        args = (
            logits,
            self.row_weights,
            bias,
            self.reserved,
            top_k,
            self.weight_power,
            out_k,
            indices_dtype,
            is_padding,
        )
        if not logits.is_cuda:
            return select_shared_experts_torch(*args)
        return select_shared_experts(*args, max_count=self.max_count)
