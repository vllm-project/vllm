# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA1 on AMD Instinct (ROCm). Kernels that replace CUDA-only paths of
`nvidia/` on gfx942 (MI300X), which has 64 KiB of LDS and no FlashAttention
4: the router tail in R x 64 weight tiles (`router_tiled`), the canvas
context as Triton split-K paged attention (`canvas_triton`), and the joint
verify+canvas pass in one Triton kernel (`joint_triton`). `rocm` holds the
glue the `nvidia/` call sites use when `current_platform.is_rocm()`.
"""
