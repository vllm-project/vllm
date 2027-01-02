# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FlyDSL kernels for RDNA 4 NVFP4 MoE.

Decode dot assigns token slots directly to subgroups. Grouped split-K
divides one expert tile's K reduction across waves and combines their
partial sums in LDS. Grouped WMMA gives waves disjoint output tiles and
keeps each K reduction local. Fused prefill uses the same WMMA loop.

Routing builds the expert worklist. FP8 quantization and top-k reduction
run separately when the corresponding projection leaves them to the plan.
"""
