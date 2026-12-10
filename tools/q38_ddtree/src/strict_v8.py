"""A single V8 request CTA running the Triton tree builder and selector on its own workspace."""

import triton
import triton.language as tl

from vllm.v1.worker.gpu.spec_decode.tree_dyn import (
    _ddtree_build_kernel,
    _dyn_select_kernel,
)


@triton.jit
def q38_async_v8(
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
        78,
        D=7,
        K=16,
        KC=6,
        W=2,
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
        7,
        parent,
        depth,
        anc,
        children,
        78,
        0.0,
        0,
        wsreq,
        V=8,
        D=7,
        C=7,
        K=6,
        MP=128,
        VP=8,
        DP=8,
        CP=8,
        ADAPT=False,
    )
