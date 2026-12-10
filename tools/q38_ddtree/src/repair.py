"""Repair a V16/KC4 tree on device using the Triton tree builder and selector."""

import triton
import triton.language as tl

from vllm.v1.worker.gpu.spec_decode.tree_dyn import (
    _ddtree_build_kernel,
    _dyn_select_kernel,
)


@triton.jit
def q38_v16_repair(
    flag,
    cand,
    scores,
    req,
    tok,
    lp,
    par,
    dep,
    rnk,
    cix,
    wsreq,
    draft,
    parent,
    depth,
    anc,
    children,
):
    if tl.load(flag) != 0:
        _ddtree_build_kernel(
            cand,
            scores,
            req,
            tok,
            lp,
            par,
            dep,
            rnk,
            cix,
            wsreq,
            100,
            D=7,
            K=16,
            KC=4,
            W=4,
            KP=16,
            MP=128,
        )
        tl.debug_barrier()
        _dyn_select_kernel(
            tok,
            lp,
            par,
            dep,
            rnk,
            wsreq,
            draft,
            15,
            parent,
            depth,
            anc,
            children,
            100,
            0.0,
            0,
            wsreq,
            V=16,
            D=7,
            C=15,
            K=4,
            MP=128,
            VP=16,
            DP=8,
            CP=16,
            ADAPT=False,
        )
