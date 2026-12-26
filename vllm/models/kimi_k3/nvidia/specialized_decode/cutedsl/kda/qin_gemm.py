# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA TP8 MXFP8 input projection with 64 x 128 contiguous B panels."""

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from flashinfer.gemm import gemm_base as gb
from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
    Sm100BlockScaledPersistentDenseGemmKernel,
)


class KdaPanelGemm(Sm100BlockScaledPersistentDenseGemmKernel):
    def _prepare_tma(self, a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor):
        args = super()._prepare_tma(
            a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor
        )
        # Leave logical B scales, tile scheduling and output boundaries intact.
        # B has 25 clusters of 56 panels of 4 tiles of 64 rows of 128 bytes.
        mma = args[0]
        packed = cute.make_tensor(
            b_tensor.iterator,
            layout=cute.make_ordered_layout((358400, 128, 1), order=(1, 0, 2)),
        )
        atom, coords = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, mma.thr_id),
            packed,
            cute.slice_(self.b_smem_layout_staged, (None, None, None, 0)),
            self.mma_tiler,
            mma,
            self.cluster_layout_vmnk.shape,
        )
        # Each logical N tile advances 64 physical rows, each cluster 14336.
        # A step of 128 along K advances 256 physical rows. This same map
        # is used by the stock prefetch and main-loop TMA loads.
        row, col, batch = coords.stride
        logical = cute.make_layout(
            ((64, 4, 25), (128, 56), 1),
            stride=((row, 64 * row, 14336 * row), (col, 256 * row), batch),
        )
        view = cute.make_tensor(coords.iterator, layout=logical)
        return args[:4] + (atom, view) + args[6:]


def compile_gemm(device):
    # Private compiler cache scoped to the hybrid runtime. Do not alias the
    # dense runner's in-memory or on-disk key for the same logical dimensions.
    gemm, _ = gb._compile_block_scaled_gemm(
        {},
        "kda_panel_v1",
        lambda: KdaPanelGemm(32, (128, 64), (1, 4), True, True),
        ab_cutlass_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_cutlass_dtype=cutlass.BFloat16,
        ab_assumed_align=16,
        cluster_shape_mn=(1, 4),
        swap_ab=False,
        sf_m=1,
        sf_n=50,
        sf_k=56,
        batch_size=1,
        cluster_shape_k=1,
        cache_module_name=None,
        device_index=device.index,
    )
    return gemm, gb._prepare_alpha_for_launch(None, device)
