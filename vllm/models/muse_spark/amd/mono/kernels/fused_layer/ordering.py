# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E501

# Cross-CTA ordering primitives, stated in the LLVM AMDGPU memory model with availability /
# visibility (llvm.org/docs/AMDGPUMemoryModel.html, "Availability and Visibility"): each wait
# pairs an agent-scope acquire with the producer's release.
#   producer payload : av_store_b128_f32  = llvm.amdgcn.av.store.b128, scope "agent"  (store-available, agent)
#   arrival          : rmw_add_acqrel_avnone = atomicrmw add acq_rel syncscope("agent") !mmra amdgcn-av:none
#                      (synchronizes; no make-available / make-visible = no buffer_wbl2 / buffer_inv)
#   poll             : poll_agent = load atomic monotonic volatile syncscope("agent")
#   consumer acquire : fence_acquire_agent_avnone = fence acquire syncscope("agent") !mmra amdgcn-av:none
#   CTA-internal     : wg_sync = fence release workgroup; s_barrier; fence acquire workgroup
#   consumer payload : load_vis_f32x2 (load atomic monotonic i64 syncscope("agent") = load-visible, agent) and
#                      av_load_b128_f32 (llvm.amdgcn.av.load.b128, scope "agent" = load-visible, agent)
# The LLVM in this FlyDSL build (24.0git) has only the b128 forms of the av intrinsics; 8-byte payload loads use an
# atomic monotonic load, which the model also defines as a load-visible operation at its syncscope.
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    _to_ptr_global,
    atomic_add_agent_acq_rel_av_none,
)
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, gpu
from flydsl.expr.typing import T

AVNONE = '#llvm.mmra_tag<"amdgcn-av":"none">'


def _llvm_gptr(addr_i64):
    return llvm.IntToPtrOp(
        llvm.PointerType.get(address_space=1), arith.unwrap(fx.Int64(addr_i64))
    ).result


def _scope(s="agent"):
    return llvm.MetadataAsValueOp(
        ir.Attribute.parse(f'#llvm.md_node<#llvm.md_string<"{s}">>')
    ).result


def av_store_b128_f32(addr_i64, vec_f32x4, scope="agent"):
    """Non-atomic store-available of 16 B (4 x f32) at `scope`."""
    v4i32 = ir.VectorType.get([4], T.i32)
    data = llvm.BitcastOp(v4i32, arith.unwrap(vec_f32x4)).res
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.av.store.b128",
        [_llvm_gptr(addr_i64), data, _scope(scope)],
        [],
        [],
    )


def av_load_b128_f32(addr_i64, scope="agent"):
    """Non-atomic load-visible of 16 B (4 x f32) at `scope`; returns fx.Vector f32 x 4."""
    v4i32 = ir.VectorType.get([4], T.i32)
    v4f32 = ir.VectorType.get([4], T.f32)
    r = llvm.call_intrinsic(
        v4i32, "llvm.amdgcn.av.load.b128", [_llvm_gptr(addr_i64), _scope(scope)], [], []
    )
    return fx.Vector(llvm.BitcastOp(v4f32, r).res)


def poll_agent(addr_i64):
    """One poll of an i32 counter: atomic monotonic volatile load, agent scope (not one-as: keeps hb transitive)."""
    return fx.Int32(
        fx.generic_load(
            _to_ptr_global(addr_i64),
            volatile=True,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="agent",
        )
    )


def rmw_add_acqrel_avnone(addr_i64, val):
    return fx.Int32(atomic_add_agent_acq_rel_av_none(addr_i64, fx.Int32(val)))


def fence_acquire_agent_avnone():
    op = llvm.FenceOp(llvm.AtomicOrdering.acquire, syncscope="agent")
    op.operation.attributes["llvm.mmra"] = ir.Attribute.parse(AVNONE)


def wg_sync():
    """CTA barrier that is also a workgroup-scope release / acquire (happens-before between the waves)."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    gpu.barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")
