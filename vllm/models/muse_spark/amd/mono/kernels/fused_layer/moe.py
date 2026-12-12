# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E501
"""Constants, the MXFP4 MFMA helper and the workspace of the MoE phase."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.communication_ops_utils import _to_ptr_global
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T

GRID = 256
WAVE = 64
E, PH, IR, M = 256, 4096, 512, 8
NR = 64
DCH = IR // 128  # 4 K chunks a down tile
W13_E = 2 * IR * PH // 2  # 2 MiB of fp4 an expert (gate | up rows)
S13_E = 2 * IR * PH // 32  # 128 KiB of e8m0
W2_E = PH * IR // 2  # 1 MiB
OOB = 0x3FFFFFFF
TIMEOUT_TICKS = 2 * 100_000_000
HLT_WORDS = 8 + 8 * GRID
H_WORDS = (
    64 * M * IR + 64 * 32
)  # tagged words of the hop buffer (2 MiB) + producer flags F[slot][32]
L2E = 1.4426950408889634  # f32 0x3fb8aa3b (the stock's s6)
INV6 = 1.0 / 6.0  # f32 0x3e2aaaab
DBG_PTS = 32


def _addr(p):
    return fx.Int64(fx.ptrtoint(p))


def _rs(addr, nbytes):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def hw_rcp(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.rcp.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def hw_max(a, b):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.maxnum.f32",
            [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
            [],
            [],
        )
    )


def fabs(x):
    return (fx.Float32(x).bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)).bitcast(fx.Float32)


def pow2_up(amax):
    """The stock scale rule: f32 bits of amax * f32(1/6), + 0x7fffff, min 0x7f800000, & 0x7f800000 (f32 power of
    two, as an i32 bit pattern)."""
    b = (amax * fx.Float32(INV6)).bitcast(fx.Int32) + fx.Int32(0x7FFFFF)
    b = fx.min(b, fx.Int32(0x7F800000))
    return b & fx.Int32(0x7F800000)


def st_tagged(addr_i64, val_f32, tag):
    w = (fx.Int64(tag) << fx.Int64(32)) | (
        fx.Int64(fx.Float32(val_f32).bitcast(fx.Int32)) & fx.Int64(0xFFFFFFFF)
    )
    fx.generic_store(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        w,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="agent",
    )


def ld_tagged(addr_i64):
    return fx.Int64(
        fx.generic_load(
            _to_ptr_global(addr_i64, fx.Int64, 8),
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="agent",
        )
    )


def mfma4(a4, b4, acc, sa, sb):
    """v_mfma_scale_f32_16x16x128_f8f6f4 with fp4 A (cbsz 4) and fp4 B (blgp 4); scale bytes = bits 7:0 of sa / sb."""
    z = fx.Int32(0)
    a8 = fx.Vector.from_elements([a4[0], a4[1], a4[2], a4[3], z, z, z, z], fx.Int32)
    b8 = fx.Vector.from_elements([b4[0], b4[1], b4[2], b4[3], z, z, z, z], fx.Int32)
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.f32x4, [a8, b8, acc, 4, 4, 0, fx.Int32(sa), 0, fx.Int32(sb)]
        )
    )


class MoEWorkspace:
    """The workspace one launch sequence owns: H (2 MiB tagged words, init all ones = tag 0xFFFFFFFF), LC[256],
    HLT, DBG. LC starts at E0 = 0."""

    def __init__(self, dev):
        import torch

        self.H = torch.full(
            (H_WORDS,), 0x7FC00000, dtype=torch.int64, device=dev
        )  # tag 0 = 'launch -1' (LC 0)
        self.lc = torch.zeros(GRID, dtype=torch.int32, device=dev)
        self.hlt = torch.zeros(HLT_WORDS, dtype=torch.int32, device=dev)
        self.dbg = torch.zeros(GRID * 16 * DBG_PTS * 2, dtype=torch.int32, device=dev)
        props = torch.cuda.get_device_properties(dev)
        assert props.multi_processor_count >= GRID

    def health(self):
        h = self.hlt.cpu()
        recs = [
            h[8 + 8 * b : 16 + 8 * b].tolist() for b in range(GRID) if h[8 + 8 * b] != 0
        ]
        return int(h[0]), recs
