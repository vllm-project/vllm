# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# This file is copied and modified from cutlass https://github.com/NVIDIA/cutlass/blob/main/python/CuTeDSL/cutlass/cute/core.py

# Vendored from FlashInfer 0.7.2.post1:
# flashinfer/fused_moe/cute_dsl/blackwell/utils.py (blk_reduce_bf16).

"""CuTeDSL kernel utilities for the vendored Blackwell (SM100) MoE GEMM kernels."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .. import ptx

# ============================================================================
# Blackwell-specific functions
# ============================================================================


@dsl_user_op
def blk_reduce_bf16(dst_gemm, src_smem, size, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            dst_gemm.iterator.llvm_ptr,
            src_smem.iterator.llvm_ptr,
            size.ir_value(),
        ],
        (
            "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16"
            " [$0], [$1], $2;"
        ),
        "l,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


_PREFETCH_CHUNK = 64 * 1024


@cute.jit
def _prefetch_l2_range(addr, nbytes):
    off = cutlass.Int64(0)
    while off < nbytes:
        ptx.bulk_prefetch_l2(addr + off, cutlass.min(nbytes - off, _PREFETCH_CHUNK))
        off += _PREFETCH_CHUNK


@cute.jit
def prefetch_b_tile(
    b_raw, sfb_raw, expert, n_tile, rows: int, n_dim, k_dim, sf_vec: int
):
    """qwen4_mega_moe: L2 prefetch of B rows `[n_tile * rows, +rows)` of one
    expert and their block scales (K-major rows; scales in 128-row blocks, so
    both ranges are contiguous)."""
    row0 = cutlass.Int64(expert) * n_dim + cutlass.Int64(n_tile) * rows
    _prefetch_l2_range(b_raw + row0 * (k_dim // 2), cutlass.Int64(rows) * (k_dim // 2))
    _prefetch_l2_range(
        sfb_raw + row0 * (k_dim // sf_vec), cutlass.Int64(rows) * (k_dim // sf_vec)
    )
