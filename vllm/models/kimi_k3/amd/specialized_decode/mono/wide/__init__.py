# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1's wide-row KDA layer launch (16 < rows <= 64), from
sgl-project/sgl-amd-mono at a04ceab (Apache-2.0), ``sgl_amd_mono/kimi_k31``:

    layer.py     the launch: MoE tail (layer i - 1) -> attention AttnRes ->
                 in_proj -> KDA -> o_proj -> reduce-scatter + residual -> MLP
                 AttnRes -> MoE front (router top-16, latent down, shared
                 experts) of layer i; the routed experts run between launches
    pre_attn.py  the MoE tail, the attention seam, in_proj, the KDA table
    chain.py     o_proj, the reduce-scatter, the MLP seam, the front GEMM
    plan.py      peer / scratch regions and the stage order check
    stages/      kda_wide (a task a request and head; the state write mode),
                 moe_front, attnres, coll, gemm_coll, tile, tile_mma
    common/      the device runtime these kernels were written on (guard, ops,
                 plan, sync, mx)
    k3/          Kimi-K3's KDA shapes and loads the stages share

The host side is ``runtime/wide.py``.
"""
