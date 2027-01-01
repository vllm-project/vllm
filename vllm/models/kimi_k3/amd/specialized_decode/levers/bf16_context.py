# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture-local DSpark projection split between DSA 91, 92 and BF16 READY."""

import os
from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm.logger import init_logger

from . import context_cat
from .vocab_head import _stamp

logger = init_logger(__name__)


def _pack(weight):
    # The original TP-sharded matrix remains available to ordinary calls.
    raw = weight.view(56, 16, 140, 8, 4, 8)
    bank = raw.permute(0, 2, 3, 4, 1, 5).contiguous()
    if not torch.equal(
        bank.permute(0, 4, 1, 2, 3, 5).view(torch.int16),
        raw.view(torch.int16),
    ):
        raise ValueError("Lossless BF16 FC packing failed")
    return bank


def _key(plan):
    return plan.key if plan.regs is None else plan.regs.key


@dataclass
class Split:
    first: Any
    last: Any
    keys: tuple[Any, Any]
    weight: torch.Tensor
    stamp: tuple
    bank: torch.Tensor
    parts: torch.Tensor
    local: torch.Tensor
    packed: torch.Tensor | None = None
    used: bool = False
    # K31_CTX_EARLY: the external event the target graph records right after
    # READY (head_fan._context_ready) in this capture.
    ready_event: Any = None

    def begin(self, plan, key, packed):
        # A decline before either producer runs keeps the existing BLAS
        # projection and both original K2 descriptors intact.
        if (
            plan is not self.first
            or key is not _key(self.first)
            or self.first.consumer.terminal_join is not self.last
            or _stamp(self.weight) != self.stamp
            or self.used
            or packed.shape != (8, 35840)
            or packed.device != self.bank.device
            or packed.dtype != torch.bfloat16
            or not packed.is_contiguous()
            or packed.data_ptr() % 16
        ):
            return key, ()
        self.used = True
        self.packed = packed
        return self.keys[0], (self.bank.data_ptr(), self.parts.data_ptr())

    def terminal(self, plan, key):
        if plan is not self.last or key is not _key(plan) or self.packed is None:
            raise RuntimeError("BF16 context terminal descriptor changed")
        return self.keys[1], (
            self.packed.data_ptr(),
            self.bank.data_ptr(),
            self.parts.data_ptr(),
        )


def _warm(split, rank):
    """Bind READY to private dummy addresses before capture, without IPC."""
    import flydsl.expr as fx

    from ..runtime.head_fan import _context_ready

    device = split.parts.device
    dummy = torch.zeros((8, 8), dtype=torch.int32, device=device)
    table = torch.tensor(
        [row.data_ptr() for row in dummy], dtype=torch.int64, device=device
    )
    split.parts.fill_(0.25)
    _context_ready(
        table,
        dummy[rank].data_ptr(),
        rank,
        split,
        fx.Stream(torch.cuda.current_stream(device)),
    )
    expected = torch.zeros_like(dummy)
    expected[:, rank] = 1
    if not torch.equal(dummy, expected) or not torch.equal(
        split.local, torch.ones_like(split.local)
    ):
        raise ValueError("BF16 context reduction or READY mismatch")


def _stage(linear, fan, middle):
    from ..mono import run
    from ..runtime.head_fan import Native
    from ..runtime.runs import compile_run

    sd = linear.specialized_decode
    runner, by = sd.runner, sd.kernels[8]
    first, last = by[91].final_join, by[92].terminal_join
    if (
        type(fan.mx) is not Native
        or fan.packed is None
        or fan.mx is not linear._k31_native_head
        or fan.mx.rank != runner.rank
        or runner.world != 8
        or runner.dcp != 1
        or runner.num_spec != 7
        or first is None
        or last is None
        or first.owner is not last.owner
        or first.consumer is not by[92]
        or (first.regs is None) != (last.regs is None)
        or middle.model is not linear.model
        or middle.weight.device != runner.scratch.device
        or not middle._same_fc()
        or torch.cuda.is_current_stream_capturing()
        or os.getenv("COMPILE_ONLY") == "1"
    ):
        raise ValueError("Expected a native TP8 terminal pair and BF16 target")
    keys = tuple(replace(_key(plan), bf16_fc=True) for plan in (first, last))
    for k in keys:
        compile_run(run, k)
    w = middle.weight
    split = Split(
        first,
        last,
        keys,
        w,
        _stamp(w),
        _pack(w),
        w.new_empty((4, 8, 896), dtype=torch.float32),
        w.new_empty((8, 896)),
    )
    if any(t.data_ptr() % 16 for t in (split.bank, split.parts, split.local)):
        raise ValueError("Unaligned BF16 context")
    _warm(split, runner.rank)
    return split


def setup(linear, fan, group):
    from ..runtime.peer import tp_agree

    ctx = context_cat._active.get()
    middle = ctx.middle if ctx is not None else None
    enabled = os.getenv("K31_BF16_CONTEXT_FC") == "1" and middle is not None
    if not tp_agree(enabled, group):
        return None
    split = None
    try:
        split = _stage(linear, fan, middle)
    except Exception as exc:
        logger.warning("K31_BF16_CONTEXT_FC unavailable on this rank (%s)", exc)
    if not tp_agree(split is not None, group):
        return None
    assert split is not None and middle is not None
    middle.bf16 = split
    logger.info("K31_BF16_CONTEXT_FC ready for the native DSA pair")
    return split
