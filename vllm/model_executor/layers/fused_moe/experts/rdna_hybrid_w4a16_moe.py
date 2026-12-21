# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid W4A16 MoE experts for RDNA 3.5 (gfx115x).

Both GEMMs read one copy of the weights in the skinny layout shared with
`RDNAHybridW4A16LinearKernel`:
  - Packed int32 `[E, N, K // 8]` with ExLlama shuffle
  - Scales `[E, N, K // group_size]` in activation dtype
  - Symmetric (uint4b8) only

Decode (M <= MAX_SKINNY_BATCH_SIZE) runs the `fused_moe_wvSplitK_int4_gemm`
HIP kernel; prefill runs the FlyDSL grouped GEMM of `flydsl_rdna_w4a16_moe`
when FlyDSL is installed (`KernelConfig.rdna_hybrid_w4a16_moe_prefill`), else
the Triton `fused_moe_kernel_gptq_awq` with `use_shuffle_w4a16`.
"""

import functools

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import flydsl_rdna_w4a16_moe as fly_moe
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.triton_utils import tl
from vllm.utils.math_utils import round_up
from vllm.utils.platform_utils import num_compute_units

logger = init_logger(__name__)

SUPPORTED_GROUP_SIZES = (128,)


def rdna_hybrid_w4a16_moe_kernel_available() -> bool:
    """Whether the hybrid W4A16 MoE HIP kernel is built and enabled here.

    Enabled only on gfx115x, the only targets it has been validated on.
    """
    if not current_platform.is_rocm():
        return False

    from vllm.platforms.rocm import on_gfx115x

    return (
        on_gfx115x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "fused_moe_wvSplitK_int4_gemm")
    )


@functools.cache
def flydsl_available() -> bool:
    """Whether FlyDSL 0.5.5+ (the API the kernels use) is installed and
    compiles for the current GPU."""
    from packaging.version import Version

    try:
        import flydsl
        from flydsl.runtime.device import get_rocm_arch

        if Version(flydsl.__version__) < Version("0.5.5"):
            return False
        target = get_rocm_arch()
    except (ImportError, RuntimeError):
        return False
    return target == torch.cuda.get_device_properties().gcnArchName.split(":")[0]


class RDNAHybridW4A16Experts(mk.FusedMoEExpertsModular):
    """W4A16 experts: HIP skinny GEMM for decode, FlyDSL or Triton for
    prefill."""

    # Above this many tokens the prefill kernels are used.
    MAX_SKINNY_BATCH_SIZE = 5

    # Alignment block size for moe_align_block_size and the Triton BLOCK_M;
    # the two must match. Padding adds up to E * (BLOCK_M - 1) slots, so for
    # large-E models a small BLOCK_M shrinks the workspace and skips padding
    # blocks.
    TRITON_BLOCK_SIZE_M = 32
    # Routed rows (tokens * top_k) from which GEMM1 leaves the narrow tile.
    TRITON_WIDE_TILE_MIN_ROWS = 192

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        assert quant_config.use_int4_w4a16, "Supports only int4_w4a16"
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )
        block_shape = self.quant_config.block_shape
        assert block_shape is not None
        self._group_size = block_shape[1]
        assert self._group_size in SUPPORTED_GROUP_SIZES
        self._cu_count = num_compute_units()
        prefill = get_current_vllm_config().kernel_config.rdna_hybrid_w4a16_moe_prefill
        self._flydsl = prefill == "flydsl" and flydsl_available()
        if prefill == "flydsl" and not self._flydsl:
            logger.info_once(
                "FlyDSL 0.5.5+ is not installed or does not support this GPU; "
                "rdna_hybrid MoE prefill runs on Triton."
            )
        self._cached_arange: torch.Tensor | None = None
        self._cached_inv_perm_buf: torch.Tensor | None = None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def _supports_current_device() -> bool:
        return rdna_hybrid_w4a16_moe_kernel_available()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return activation_key is None and weight_key == kInt4Static

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (MoEActivation.SILU, MoEActivation.GELU)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # With EP, padding blocks for non-local experts leave their output
        # slots unwritten, and the top-k reduction would read them.
        return not (
            moe_parallel_config.use_ep
            or moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @classmethod
    def _select_block_size_m(cls, num_tokens: int, topk: int, E: int) -> int:
        """Rows per expert block: 1-4 for the HIP kernel, BLOCK_M for Triton."""
        if num_tokens > cls.MAX_SKINNY_BATCH_SIZE:
            return cls.TRITON_BLOCK_SIZE_M
        if num_tokens > 1:
            avg = num_tokens * topk / E
            return 4 if avg >= 4 else 2 if avg >= 2 else 1
        return 1

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        block_size_m = self._select_block_size_m(M, topk, global_num_experts)
        num_slots = round_up(
            M * topk + global_num_experts * (block_size_m - 1), block_size_m
        )
        workspace2_rows = num_slots
        if block_size_m > 1 and M <= self.MAX_SKINNY_BATCH_SIZE:
            # Pre-permuted HIP decode gathers GEMM2's output back into slot
            # order after it in workspace2.
            workspace2_rows += M * topk
        workspace1 = (num_slots, max(activation_out_dim, K))
        workspace2 = (workspace2_rows, max(N, K))
        return (workspace1, workspace2, (M, K))

    def _triton_config(self, K: int, N: int, M_routed: int) -> dict:
        """Triton tile config for a GEMM with contraction `K` and output width
        `N` over `M_routed` routed rows, tuned on gfx1151 for the Qwen3.5-A3B
        shapes (gemm1 K=2048, gemm2 K=512)."""
        if K < 1024:
            # Short contraction: wider BN/BK amortize the short K loop.
            return {
                "BLOCK_SIZE_M": self.TRITON_BLOCK_SIZE_M,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 2,
                "num_stages": 1,
            }
        # Measured on gfx1151: few routed rows favor narrow tiles; beyond that
        # 64-wide tiles lose when N is a power of two, where 32 with 4 warps wins.
        if M_routed < self.TRITON_WIDE_TILE_MIN_ROWS:
            block_n, num_warps, group_m = 16, 2, 4
        elif N & (N - 1) == 0:
            block_n, num_warps, group_m = 32, 4, 1
        else:
            block_n, num_warps, group_m = 64, 2, 1
        return {
            "BLOCK_SIZE_M": self.TRITON_BLOCK_SIZE_M,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": self._group_size,
            "GROUP_SIZE_M": group_m,
            "num_warps": num_warps,
            "num_stages": 1,
        }

    def _arange(self, n: int, device: torch.device) -> torch.Tensor:
        if self._cached_arange is None or self._cached_arange.size(0) < n:
            self._cached_arange = torch.arange(n, dtype=torch.int32, device=device)
        return self._cached_arange[:n]

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        assert self.w1_scale is not None and self.w2_scale is not None
        assert w1.dtype == torch.int32 and w2.dtype == torch.int32
        assert hidden_states.dim() == 2 and hidden_states.is_contiguous()

        E, num_tokens, N, K, top_k = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if global_num_experts == -1:
            global_num_experts = E

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        block_size_m = self._select_block_size_m(num_tokens, top_k, global_num_experts)
        P = num_tokens * top_k
        prefill = num_tokens > self.MAX_SKINNY_BATCH_SIZE
        use_flydsl = (
            prefill
            and self._flydsl
            and fly_moe.fits_int32_offsets(
                P * max(N, K) * hidden_states.element_size(), w1, w2
            )
        )
        if use_flydsl:
            block_size_m = fly_moe.BLOCK_M
        scattered = block_size_m == 1
        device = hidden_states.device

        num_tokens_post_padded: torch.Tensor | None = None
        if scattered and expert_map is None:
            # Decode: one slot per (token, expert), no alignment needed.
            expert_ids = topk_ids.view(-1).to(torch.int32)
            sorted_token_ids = self._arange(P, device)
            num_slots = P
            gemm1_in = hidden_states
        else:
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                topk_ids,
                block_size_m,
                global_num_experts,
                expert_map,
                ignore_invalid_experts=True,
                # Whole blocks: the FlyDSL GEMM reads every row of a block.
                pad_sorted_ids=True,
            )
            num_slots = sorted_token_ids.size(0)
            if scattered or prefill:
                # The Triton kernel gathers rows via sorted_token_ids // top_k.
                gemm1_in = hidden_states
            else:
                source_rows = (sorted_token_ids // top_k).clamp(max=num_tokens - 1)
                gemm1_in = _resize_cache(workspace13, (num_slots, K))
                torch.index_select(hidden_states, 0, source_rows.long(), out=gemm1_in)

        gemm1_out = _resize_cache(workspace2, (num_slots, N))
        act_out = _resize_cache(workspace13, (num_slots, activation_out_dim))
        gemm2_out = _resize_cache(workspace2, (num_slots, K))

        if use_flydsl:
            self._prefill_flydsl(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                act_out[:P],
                gemm1_out[:P],
                gemm2_out[:P],
                apply_router_weight_on_input,
            )
            return

        if prefill:
            from vllm.model_executor.layers.fused_moe.fused_moe import (
                invoke_fused_moe_kernel_hybrid_triton,
            )

            assert num_tokens_post_padded is not None
            compute_type = (
                tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16
            )

            # GEMM1 scatters its output by slot id, so rows [0, P) are always
            # written and padding rows are never read: no zero-init needed.
            invoke_fused_moe_kernel_hybrid_triton(
                A=gemm1_in,
                B=w1,
                C=gemm1_out,
                B_scale=self.w1_scale,
                topk_weights=None,
                sorted_token_ids=sorted_token_ids,
                expert_ids=expert_ids,
                num_tokens_post_padded=num_tokens_post_padded,
                top_k=top_k,
                config=self._triton_config(K, N, P),
                compute_type=compute_type,
                group_size=self._group_size,
            )

            self.activation(activation, act_out[:P], gemm1_out[:P])

            # act_out[:P] is in slot space, so top_k=1 reads act_out[slot].
            invoke_fused_moe_kernel_hybrid_triton(
                A=act_out[:P],
                B=w2,
                C=gemm2_out,
                B_scale=self.w2_scale,
                topk_weights=None if apply_router_weight_on_input else topk_weights,
                sorted_token_ids=sorted_token_ids,
                expert_ids=expert_ids,
                num_tokens_post_padded=num_tokens_post_padded,
                top_k=1,
                config=self._triton_config(activation_out_dim, K, P),
                compute_type=compute_type,
                group_size=self._group_size,
            )
        else:
            slot_ids = sorted_token_ids if scattered else None
            ops.fused_moe_wvSplitK_int4_gemm(
                gemm1_in,
                w1,
                self.w1_scale,
                gemm1_out,
                expert_ids,
                block_size_m,
                self._cu_count,
                self._group_size,
                slot_ids,
                top_k,
            )

            self.activation(activation, act_out, gemm1_out)

            ops.fused_moe_wvSplitK_int4_gemm(
                act_out,
                w2,
                self.w2_scale,
                gemm2_out,
                expert_ids,
                block_size_m,
                self._cu_count,
                self._group_size,
                slot_ids,
                1,
            )

        if prefill:
            # GEMM2 applied the router weights; outputs are in slot order.
            # Rows of routes with expert -1 are not written.
            ops.moe_sum(gemm2_out[:P].view(num_tokens, top_k, K), output, topk_ids)
            return

        if scattered:
            # Outputs are already in (token, expert) slot order.
            expert_out = gemm2_out[:P]
        else:
            # Pre-permuted blocks: invert sorted_token_ids, then gather.
            if (
                self._cached_inv_perm_buf is None
                or self._cached_inv_perm_buf.size(0) < P + 1
            ):
                self._cached_inv_perm_buf = torch.empty(
                    P + 1, dtype=torch.int32, device=device
                )
            inv_perm_buf = self._cached_inv_perm_buf[: P + 1]
            inv_perm_buf.scatter_(
                0,
                sorted_token_ids.clamp(max=P).long(),
                self._arange(num_slots, device),
            )
            # Not workspace13: the output may alias it.
            expert_out = _resize_cache(workspace2, (num_slots + P, K))[num_slots:]
            torch.index_select(gemm2_out, 0, inv_perm_buf[:P], out=expert_out)

        TopKWeightAndReduceContiguous().apply(
            output=output,
            fused_expert_output=expert_out,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

    def _prefill_flydsl(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor | None,
        act_out: torch.Tensor,
        gemm1_out: torch.Tensor,
        gemm2_out: torch.Tensor,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Both GEMMs on the FlyDSL grouped GEMM; outputs are in routed-row
        order. `gemm2_out` must not alias `output`."""
        assert num_tokens_post_padded is not None
        route = (sorted_token_ids, expert_ids, num_tokens_post_padded)
        top_k = topk_ids.size(1)
        group = self._group_size
        if (
            activation == MoEActivation.SILU
            and self.activation_config == ApplyMoEActivationConfig()
        ):
            fly_moe.moe_gemm(
                act_out, hidden_states, w1, self.w1_scale, *route, top_k, group, True
            )
        else:
            fly_moe.moe_gemm(
                gemm1_out, hidden_states, w1, self.w1_scale, *route, top_k, group, False
            )
            self.activation(activation, act_out, gemm1_out)
        fly_moe.moe_gemm(gemm2_out, act_out, w2, self.w2_scale, *route, 1, group, False)
        if apply_router_weight_on_input:
            ops.moe_sum(gemm2_out.view(-1, top_k, gemm2_out.size(1)), output, topk_ids)
        else:
            ids = topk_ids.to(torch.int32).contiguous()
            fly_moe.topk_sum(output, gemm2_out, topk_weights, ids)


def _pad_rows_off_cache_cliff(w: torch.Tensor) -> torch.Tensor:
    """Offset a 2048-byte skinny row stride by one cache line on gfx115x.

    Rows (and experts) on power-of-2 byte strides collide in the L2/MALL
    caches. Returns a view with the logical shape of `w` over a buffer padded
    by 128 bytes per row; both hybrid kernels honor the row stride.
    """
    from vllm.platforms.rocm import on_gfx115x

    E, N, k8 = w.shape
    if not on_gfx115x() or (k8 * w.element_size()) % 2048 != 0:
        return w
    buf = torch.empty((E, N, k8 + 32), dtype=w.dtype, device=w.device)
    buf[:, :, :k8].copy_(w)
    return buf[:, :, :k8]


def _process_weights_rdna_hybrid(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[
    torch.Tensor,  # w13_qweight
    torch.Tensor,  # w2_qweight
    torch.Tensor,  # w13_scales
    torch.Tensor,  # w2_scales
    torch.Tensor | None,  # w13_qzeros
    torch.Tensor | None,  # w2_qzeros
    torch.Tensor | None,  # w13_bias
    torch.Tensor | None,  # w2_bias
]:
    """RDNA hybrid W4A16 weight post-processing.

    Re-packs the canonical N-first `[E, N, K // 8]` weights into the
    ExLlama shuffle nibble order the skinny kernels read; the shape and the
    `[E, N, K // group_size]` scales are kept. Symmetric only, so there are
    no zero points.
    """
    from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (  # noqa: E501
        pack_int4_exllama_shuffle,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        unpack_quantized_values_into_int32,
    )

    def _repack(w: torch.Tensor) -> torch.Tensor:
        # One expert at a time to bound the unpacked int32 temporary.
        experts = [
            pack_int4_exllama_shuffle(
                unpack_quantized_values_into_int32(
                    w[e], scalar_types.uint4, packed_dim=1
                )
            )
            for e in range(w.size(0))
        ]
        return _pad_rows_off_cache_cliff(torch.stack(experts))

    return (
        _repack(w13),
        _repack(w2),
        w13_scale.contiguous(),
        w2_scale.contiguous(),
        None,  # w13_qzeros
        None,  # w2_qzeros
        None,  # w13_bias
        None,  # w2_bias
    )
