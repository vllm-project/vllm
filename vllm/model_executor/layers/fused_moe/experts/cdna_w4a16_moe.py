# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A16 experts (group 32) on CDNA3 (gfx942): MFMA kernels on the nibbles.

The kernels live in csrc/rocm/moe_w4a16_mfma_cdna.cu and are JIT-built on
first use. Weights are repacked at load time by ``w4_cdna_pack``: w13 with its
gate and up tiles interleaved, so GEMM-1 writes silu(gate) * up directly, and
the zero points folded into the per-group scale words.
"""

import functools
from pathlib import Path

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.rdna3_moe import (
    _identity_routing,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static32,
    kInt4Static32Asym,
)
from vllm.platforms import current_platform

_SRC = Path(__file__).resolve().parents[5] / "csrc/rocm/moe_w4a16_mfma_cdna.cu"
_DECL = """
void moe_w4_gemm_cdna(torch::Tensor a, torch::Tensor c, torch::Tensor wd,
                      torch::Tensor sz, torch::Tensor topk_weights,
                      torch::Tensor sorted_token_ids, torch::Tensor expert_ids,
                      torch::Tensor num_tokens_post_padded, int64_t a_div,
                      int64_t output_topk, int64_t block_size_m, bool act);
"""
# Nibble p of a packed word holds k = 2p (p < 4) or 2(p - 4) + 1.
_PERM = (0, 2, 4, 6, 1, 3, 5, 7)


@functools.cache
def w4_cdna_ops():
    import os

    from torch.utils.cpp_extension import load_inline

    os.environ["PYTORCH_ROCM_ARCH"] = "gfx942"
    return load_inline(
        name="w4a16_mfma_cdna",
        cpp_sources=_DECL,
        cuda_sources=_SRC.read_text(),
        functions=["moe_w4_gemm_cdna"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def on_gfx942() -> bool:
    if not current_platform.is_rocm() or not torch.cuda.is_available():
        return False
    return "gfx942" in torch.cuda.get_device_properties(0).gcnArchName


def w4_cdna_pack(
    w: torch.Tensor,
    scales: torch.Tensor,
    zp: torch.Tensor | None,
    interleave: bool,
    chunk: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compressed-tensors W4 group-32 weights to the kernel layout.

    Args:
        w: ``[E, N, K / 8]`` int32, 8 nibbles per word along K.
        scales: ``[E, N, K / 32]`` fp16.
        zp: ``[E, N / 8, K / 32]`` int32 packed along N, or None (zero 8).
        interleave: w is ``[gate; up]``; reorder it to gate/up 16-column tile
            pairs for the fused activation.
        chunk: experts converted at a time, to bound the temporaries.

    Returns:
        ``wd`` viewed as ``[E, K / 32, 4, N]`` and ``sz`` as ``[E, K / 32, N]``,
        both int32.
    """
    E, N, K8 = w.shape
    K = K8 * 8
    dev = w.device
    sh = torch.arange(0, 32, 4, device=dev, dtype=torch.int32)
    perm = torch.tensor(_PERM, device=dev)
    idx = None
    if interleave:
        idx = torch.arange(N, device=dev).view(2, N // 32, 16).transpose(0, 1)
        idx = idx.reshape(-1)
    wd = torch.empty(E, K // 32, 4, N, dtype=torch.int32, device=dev)
    sz = torch.empty(E, K // 32, N, dtype=torch.int32, device=dev)
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        n = e1 - e0
        we, se = w[e0:e1], scales[e0:e1]
        if zp is None:
            ze = torch.full_like(se, 8, dtype=torch.int32)
        else:
            ze = ((zp[e0:e1, :, None, :] >> sh[:, None]) & 0xF).reshape(n, N, -1)
        if idx is not None:
            we, se, ze = we[:, idx], se[:, idx], ze[:, idx]
        nib = ((we[..., None] >> sh) & 0xF)[..., perm]
        words = (nib << sh).sum(-1, dtype=torch.int32)
        wd[e0:e1] = (
            words.view(n, N // 16, 16, K // 128, 4, 4)
            .permute(0, 1, 3, 4, 2, 5)
            .reshape(n, K // 32, 4, N)
        )
        zb = (ze.to(torch.float16) + 1024).view(torch.int16).to(torch.int32)
        sb = se.contiguous().view(torch.int16).to(torch.int32)
        v = (sb & 0xFFFF) | ((zb & 0xFFFF) << 16)
        sz[e0:e1] = (
            v.view(n, N // 16, 16, K // 128, 4)
            .permute(0, 1, 3, 4, 2)
            .reshape(n, K // 32, N)
        )
    return wd, sz


# Measured on the Qwen4-35B-A3B layer (E=256, top-8, K=2048, I=512): one
# (token, expert) pair per block up to 16 tokens, 16-row blocks up to 512,
# then the LDS-tiled GEMM.
def _block_size_m(num_tokens: int) -> int:
    if num_tokens <= 16:
        return 1
    return 16 if num_tokens <= 512 else 64


class CdnaWNA16Experts(mk.FusedMoEExpertsModular):
    """W4A16 group-32 experts on the CDNA3 MFMA kernels.

    GEMM-2 accumulates atomically into the zeroed output and reduces over
    top-k as it does, hence ``TopKWeightAndReduceNoOP``.
    """

    writes_output_from_zero = True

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
        self._empty_topk_weights: torch.Tensor | None = None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def _supports_current_device() -> bool:
        return on_gfx942() and _SRC.exists()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return activation_key is None and weight_key in (
            kInt4Static32,
            kInt4Static32Asym,
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # w1 is [E, K / 32, 4, 2N] and w2 is [E, N / 32, 4, K].
        assert w1.dim() == 4 and w2.dim() == 4 and a1.dim() == 2
        assert topk_ids.size(0) == a1.size(0), f"{topk_ids.size(0)} != {a1.size(0)}"
        return w1.size(0), a1.size(0), w2.size(1) * 32, a1.size(-1), topk_ids.size(1)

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
        # The output lives in workspace13, so the activation goes in
        # workspace2: GEMM-2 reads it while accumulating into the output.
        return ((M, K), (M * topk * N,), (M, K))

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
        # GEMM-1 fuses the activation, so the router weight can only be
        # applied by GEMM-2.
        assert not apply_router_weight_on_input
        ops = w4_cdna_ops()
        E, M, N, K, top_k = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        if global_num_experts == -1:
            global_num_experts = E
        rows = M * top_k

        block_size_m = _block_size_m(M)
        if block_size_m == 1 and expert_map is None:
            sorted_token_ids, num_tokens_post_padded = _identity_routing(
                rows, hidden_states.device
            )
            expert_ids = topk_ids.reshape(-1).to(torch.int32)
        else:
            block_size_m = max(block_size_m, 16)
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                topk_ids, block_size_m, global_num_experts, expert_map
            )

        if (
            self._empty_topk_weights is None
            or self._empty_topk_weights.device != hidden_states.device
        ):
            self._empty_topk_weights = torch.empty(
                0, dtype=torch.float32, device=hidden_states.device
            )
        act = workspace2.view(-1)[: rows * N].view(rows, N)
        ops.moe_w4_gemm_cdna(
            hidden_states,
            act,
            w1,
            self.w1_scale,
            self._empty_topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k,
            0,
            block_size_m,
            True,
        )
        output.zero_()
        ops.moe_w4_gemm_cdna(
            act,
            output,
            w2,
            self.w2_scale,
            topk_weights.reshape(-1).float(),
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            1,
            top_k,
            block_size_m,
            False,
        )
