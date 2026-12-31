# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy draft selection across replicated Nemotron vocabulary heads."""

import torch

from vllm.distributed import GroupCoordinator
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_TILE = 4096


@triton.jit
def _tile_winners(Logits, Winners, width, TILE: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    offset = tl.arange(0, TILE)
    col = part * TILE + offset
    x = tl.load(Logits + row * width + col, col < width, -float("inf"))
    # Order BF16 bits like torch.argmax, including signed zero and NaN.
    bits = x.to(tl.uint16, bitcast=True).to(tl.int32)
    magnitude = bits & 0x7FFF
    key = tl.where(bits >= 0x8000, -magnitude, magnitude)
    key = tl.where(magnitude > 0x7F80, 0x7FFF, key)
    # Low bits prefer the earliest offset within a tile.
    best = tl.max(key * TILE + (TILE - 1 - offset), axis=0)
    tl.store(Winners + row * tl.num_programs(1) + part, best)


@triton.jit
def _winning_tokens(
    Winners,
    Tokens,
    start,
    rows,
    width,
    PARTS: tl.constexpr,
    RANKS: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    # Gathered candidates are [worker, global row, vocabulary tile].
    idx = (i // PARTS * rows + start + row) * PARTS + i % PARTS
    packed = tl.load(Winners + idx, i < PARTS * RANKS, -2147483648)
    # Compare only scores across tiles so an earlier tile wins any tie.
    score = packed & (-TILE)
    first = tl.argmax(score, 0, tie_break_left=True)
    offset = tl.sum(tl.where(i == first, packed & (TILE - 1), 0), 0)
    token = first // PARTS * width + first % PARTS * TILE + TILE - 1 - offset
    tl.store(Tokens + row, token)


def _tile_candidates(logits: torch.Tensor) -> torch.Tensor:
    rows, width = logits.shape
    parts = triton.cdiv(width, _TILE)
    winners = logits.new_empty((rows, parts), dtype=torch.int32)
    _tile_winners[(rows, parts)](logits, winners, width, _TILE)
    return winners


def _reduce_candidates(gathered: torch.Tensor, width: int, rank: int) -> torch.Tensor:
    ranks, rows, parts = gathered.shape
    local = rows // ranks
    tokens = gathered.new_empty(local, dtype=torch.int64)
    _winning_tokens[(local,)](
        gathered,
        tokens,
        rank * local,
        rows,
        width,
        parts,
        ranks,
        _TILE,
        triton.next_power_of_2(parts * ranks),
    )
    return tokens


def _local_plan(
    x: torch.Tensor, head: ParallelLMHead, vocab: int, group: GroupCoordinator
) -> tuple[int, int, int, bool] | None:
    from vllm.model_executor.kernels.linear.fp8.cutlass import CutlassFp8LinearKernel
    from vllm.model_executor.kernels.linear.fp8.flashinfer import (
        FlashInferFp8LinearKernel,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticTensorSym,
    )

    # Each worker needs a whole, 16-aligned shard. With smaller heads
    # the two gathers can cost more than reading the replicated weights.
    width = vocab // group.world_size
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or x.shape[1] % 16
        or vocab % (16 * group.world_size)
        or width < 64 * 1024
    ):
        return None

    kernel = getattr(head.quant_method, "kernel", None)
    if isinstance(kernel, FlashInferFp8LinearKernel):
        # Small projections can change FP8 reduction order. Larger batches
        # regressed above 176 rows on GB200, while Rubin gained through 256.
        rubin = current_platform.is_device_capability(107, device_id=x.get_device())
        max_rows = 256 if rubin else 176
        if x.shape[1] < 4608 or x.shape[1] % 128 or not 8 <= x.shape[0] <= max_rows:
            return None
    elif isinstance(kernel, CutlassFp8LinearKernel):
        # On Hopper the sharded multiply regressed starting at 193 rows.
        if not 1 <= x.shape[0] <= 192:
            return None
    else:
        return None

    if (
        kernel.input_quant_key() != kFp8StaticTensorSym
        or kernel.config.out_dtype != torch.bfloat16
    ):
        return None

    # Reject padded heads before either collective. A single static input
    # scale lets workers exchange FP8 rows without sending scales.
    weight = head.weight
    xs = getattr(head, "input_scale", None)
    ws = getattr(head, "weight_scale", None)
    if (
        weight.dtype != torch.float8_e4m3fn
        or weight.shape != (x.shape[1], vocab)
        or not weight.t().is_contiguous()
        or xs is None
        or xs.numel() != 1
        or ws is None
        or ws.numel() != 1
        or getattr(head, "bias", None) is not None
    ):
        return None

    return x.shape[0], x.shape[1], vocab, isinstance(kernel, CutlassFp8LinearKernel)


def sharded_top_tokens(
    x: torch.Tensor, head: ParallelLMHead, vocab: int, group: GroupCoordinator
) -> torch.Tensor | None:
    """Score one vocabulary shard for every worker, then return local winners."""
    # Full graphs synchronize batch sizes, but backend selection is local.
    # Agree on the CPU during capture only, before recording either GPU gather.
    plan = _local_plan(x, head, vocab, group)
    local = torch.tensor(plan or (0, 0, 0, 0), device="cpu", dtype=torch.int64)
    plans = [torch.empty_like(local) for _ in range(group.world_size)]
    torch.distributed.all_gather(plans, local, group=group.cpu_group)
    if plan is None or any(not torch.equal(other, local) for other in plans):
        return None

    _, _, _, use_cutlass = plan
    width = vocab // group.world_size
    kernel = head.quant_method.kernel
    q, scale = kernel.quant_fp8(x, head.input_scale)
    rows = group.all_gather(q.view(torch.uint8), dim=0).view(q.dtype)
    shard = head.weight.narrow(1, group.rank_in_group * width, width)
    ws = head.weight_scale
    if use_cutlass:
        # The layer wrapper reshapes to the full vocabulary width.
        from vllm import _custom_ops as ops

        logits = ops.cutlass_scaled_mm(rows, shard, scale, ws, x.dtype)
    else:
        logits = kernel.apply_scaled_mm(
            A=rows,
            B=shard,
            As=scale,
            Bs=ws,
            out_dtype=x.dtype,
            bias=None,
            output_shape=[rows.size(0), width],
        )
    candidates = _tile_candidates(logits)
    gathered = group.all_gather(candidates, dim=0).view(
        group.world_size, *candidates.shape
    )
    return _reduce_candidates(gathered, width, group.rank_in_group)
