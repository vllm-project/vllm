# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_READY_FOLD=1``: the BF16 target head's READY publication (and, with
``K31_BF16_CONTEXT_FC``, the four-way DSpark context reduction) run in extra
programs of the final AttnRes launch instead of a separate launch before the
vocabulary head.

Programs 0..7 are the original eight-row ``_attn_res_regtile_kernel``
dispatch (same program IDs, constants, warps and stages). Program 8 is
``bf16_fan._publish``: one system-scope tag store per peer. Programs 9..12
sum the four FP32 context parts in increasing K order and round
once to BF16. READY only requires that the stream consumed the
previous logits, which every earlier launch did; the parts are complete when
the final AttnRes starts. Folding thus only publishes READY two launches
earlier, and the head launch skips its READY kernel."""

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.ops.attn_res import _attn_res_regtile_kernel
from vllm.models.kimi_k3.amd.specialized_decode.runtime import head_fan
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

PARTS, CONTEXT, CHUNK = 4, 7168, 2048
READY = tl.constexpr(head_fan.READY)
MASK = tl.constexpr(head_fan.MASK)
GRID_READY = 9
GRID_CONTEXT = GRID_READY + triton.cdiv(CONTEXT, CHUNK)


def enabled() -> bool:
    return os.getenv("K31_READY_FOLD", "0") == "1"


@dataclass
class Ready:
    addresses: torch.Tensor
    local: int
    rank: int
    split: Any = None
    # A READY published by the final AttnRes whose head is still to come.
    folded: bool = False
    heads: int = 0


@triton.jit
def _publish_ready(addrs, local, rank):
    word = local.to(tl.pointer_type(tl.int32)) + READY + rank
    tag = (tl.load(word, cache_modifier=".cv") + 1) & MASK
    peers = tl.load(addrs + tl.arange(0, 8)).to(tl.pointer_type(tl.int32))
    tl.store(peers + READY + rank, tag, cache_modifier=".wt")


@triton.jit
def _reduce(parts, ctx, block):
    i = block * 2048 + tl.arange(0, 2048)
    m = i < 7168
    p0 = tl.load(parts + i, mask=m)
    p1 = tl.load(parts + 7168 + i, mask=m)
    p2 = tl.load(parts + 2 * 7168 + i, mask=m)
    p3 = tl.load(parts + 3 * 7168 + i, mask=m)
    acc = ((p0 + p1) + p2) + p3
    tl.store(ctx + i, acc.to(tl.bfloat16), mask=m)


@triton.jit
def _attn_res_ready(
    prefix,
    delta,
    bank,
    norm,
    qk,
    out,
    addrs,
    local,
    rank,
    parts,
    ctx,
    EPS: tl.constexpr,
    REDUCE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < 8:
        _attn_res_regtile_kernel(
            prefix,
            delta,
            bank,
            norm,
            qk,
            None,
            out,
            None,
            7168,
            7168,
            57344,
            7168,
            7168,
            8,
            7168,
            -1,
            EPS,
            0.0,
            HAS_DELTA=True,
            WRITE_BLOCK=False,
            APPLY_OUTPUT_NORM=False,
            QUANT_MAX=0.0,
            BLOCK_R=8,
            BLOCK_D=8192,
        )
    elif pid == 8:
        _publish_ready(addrs, local, rank)
    elif REDUCE:
        _reduce(parts, ctx, pid - 9)


def launch(ready: Ready, prefix, delta, bank, norm, qk, out, eps) -> None:
    split = ready.split
    reduce = split is not None
    _attn_res_ready[(GRID_CONTEXT if reduce else GRID_READY,)](
        prefix,
        delta,
        bank,
        norm,
        qk,
        out,
        ready.addresses,
        ready.local,
        ready.rank,
        split.parts if reduce else None,
        split.local if reduce else None,
        eps,
        reduce,
        num_warps=8,
        num_stages=2,
    )


def _warm(ready: Ready, eps: float) -> None:
    """Bind and check the launcher before capture on private dummy words."""
    device = ready.addresses.device
    dummy = torch.zeros((8, 8), dtype=torch.int32, device=device)
    table = torch.tensor(
        [row.data_ptr() for row in dummy], dtype=torch.int64, device=device
    )
    x = torch.zeros((8, 7168), dtype=torch.bfloat16, device=device)
    bank = torch.zeros((8, 8, 7168), dtype=torch.bfloat16, device=device)
    w = torch.ones(7168, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x)
    probe = Ready(table, dummy[ready.rank].data_ptr(), ready.rank)
    split = ready.split
    if split is not None:
        ctx = torch.empty_like(split.local)
        probe.split = SimpleNamespace(
            parts=torch.full_like(split.parts, 0.25), local=ctx
        )
    launch(probe, x, torch.zeros_like(x), bank, w, w, out, eps)
    expected = torch.zeros_like(dummy)
    expected[:, ready.rank] = 1
    if not torch.equal(dummy, expected):
        raise ValueError("K31_READY_FOLD READY mismatch")
    if split is not None and not torch.equal(ctx, torch.ones_like(ctx)):
        raise ValueError("K31_READY_FOLD context reduction mismatch")


def arm(fan, split, eps: float) -> Ready | None:
    """Before the FULL capture: the native BF16 head's READY can be folded."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.head_fan import Native

    if (
        not enabled()
        or fan is None
        or type(fan.mx) is not Native
        or fan.packed is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if split is not None and (
        split.parts.shape != (PARTS, 8, 896)
        or split.parts.dtype != torch.float32
        or split.local.shape != (8, 896)
        or split.local.dtype != torch.bfloat16
        or not split.parts.is_contiguous()
        or not split.local.is_contiguous()
    ):
        return None
    ready = Ready(fan.addresses, fan.local, fan.mx.rank, split)
    try:
        _warm(ready, eps)
    except Exception as exc:
        logger.warning("K31_READY_FOLD unavailable on this rank (%s)", exc)
        return None
    return ready


def fits(prefix, delta, bank, norm, qk, out, blocks) -> bool:
    if blocks != 8 or out is None:
        return False
    for t, shape in (
        (prefix, (8, 7168)),
        (delta, (8, 7168)),
        (out, (8, 7168)),
        (bank, (8, 8, 7168)),
        (norm, (7168,)),
        (qk, (7168,)),
    ):
        if (
            not isinstance(t, torch.Tensor)
            or t.shape != shape
            or t.dtype != torch.bfloat16
            or t.device != prefix.device
            or not t.is_contiguous()
        ):
            return False
    return True
