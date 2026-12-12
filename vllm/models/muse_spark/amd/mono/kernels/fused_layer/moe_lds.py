# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E501
"""LDS flag helpers of the MoE phase."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm

NS = 8  # stream waves
W_RED, W_POL = 8, 9
NWT = 10
MAXP = 8  # full positions (D <= 64)
MAXU = MAXP + 1  # + one remainder unit
MAXR = 3  # remainder tiles a wave (<= 21 a CTA)
NAQ = MAXP + 2  # h_q slots in LDS: positions + 2 remainder slots


def lds_ld(ptr):
    return fx.Int32(fx.generic_load(ptr, dtype=fx.Int32, volatile=True))


def lds_st(ptr, v):
    fx.generic_store(ptr, fx.Int32(v), volatile=True)


def rel_wg():
    """LDS-only release inside the CTA: this wave's earlier LDS writes have completed (lgkmcnt(0)) before the flag
    write is issued; compiler memory barrier. NOT a workgroup fence: that compiles to vmcnt(0) as well and would wait
    for the whole load window (measured: it serialized the stream)."""
    llvm.InlineAsmOp(
        None, [], "s_waitcnt lgkmcnt(0)", "~{memory}", has_side_effects=True
    )


def acq_wg():
    """LDS-only acquire: compiler memory barrier after the flag poll (the poll's ds_read result was waited for)."""
    llvm.InlineAsmOp(None, [], "", "~{memory}", has_side_effects=True)
