# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation-sparse routed down projection for Ergo on Hopper.

After ReLU², most of an expert's intermediate channels are zero for every
token routed to it. Humming's gathered-K GEMM reads only the W2 rows (input
channels) that some route of the expert keeps; one prep launch applies ReLU²
to the GEMM1 output and builds the per-expert row lists and compacted inputs.
"""

import torch

from vllm.platforms import current_platform

# Ergo's per-expert intermediate size, which the prep kernel is built for.
_K = 4096
# Tile M 8 up to this many tokens, 16 above; both tiles take K blocks of 128.
_SMALL_M_TOKENS = 32
_BLOCK_K = 128


def _tuning(block_m: int, ctas_per_sm: int) -> dict:
    return {
        "mma_type": "mma",
        "block_shape": (block_m, 64, _BLOCK_K),
        "warp_shape": (block_m, 64, 32),
        "num_stages": 4,
        "num_ctas_per_sm": ctas_per_sm,
        "use_stream_k": False,
        "use_tma": False,
        "use_pdl": True,
        "use_warp_spec": False,
    }


def gathered_down_supported() -> bool:
    if not current_platform.is_device_capability(90):
        return False
    try:
        from humming.gathered import prepare_gathered_relu2_inputs  # noqa: F401
    except ImportError:
        return False
    return True


class ErgoGatheredDown:
    """Gathered-K GEMM2 for decode batches of up to `max_tokens` tokens.

    Holds its own row-addressable copy of W2 and a BF16 scale table, built from
    the checkpoint's MXFP4 W2 (`[E, N, K / 2]` uint8, E8M0 scales `[E, N, K / 32]`).
    """

    def __init__(
        self, w2: torch.Tensor, w2_scale: torch.Tensor, max_tokens: int, top_k: int
    ) -> None:
        from humming import dtypes
        from humming.config import ComputeConfig, GemmType, LayerConfig
        from humming.gathered import (
            gathered_prep_workspace_size,
            pack_gathered_weight,
            pack_gathered_weight_scale,
        )
        from humming.kernel.humming import HummingKernel

        experts, n, half_k = w2.shape
        assert half_k * 2 == _K and w2.dtype == w2_scale.dtype == torch.uint8
        device = w2.device
        layer = LayerConfig(
            shape_n=n,
            shape_k=_K,
            num_experts=experts,
            a_dtype=dtypes.bfloat16,
            b_dtype=dtypes.float4e2m1,
            c_dtype=dtypes.bfloat16,
            bs_dtype=dtypes.bfloat16,
            weight_scale_group_size=32,
        )
        compute = ComputeConfig(
            gemm_type=GemmType.GROUPED_CONTIGUOUS,
            use_gathered_k=True,
            use_gathered_pair_aligned=True,
        ).to_str()
        self.kernels = [
            HummingKernel.prepare_kernels(
                layer.to_str(), compute, _tuning(*shape), device=device
            )
            for shape in ((8, 4), (16, 3))
        ]
        self.max_tokens = max_tokens
        self.weight = pack_gathered_weight(w2)
        self.weight_scale = pack_gathered_weight_scale(w2_scale)
        self.rows = torch.zeros(experts, _K, dtype=torch.int16, device=device)
        self.counts = torch.zeros(experts, dtype=torch.int32, device=device)
        self.compact = torch.empty(
            max_tokens * top_k, _K, dtype=torch.bfloat16, device=device
        )
        # The prep's cross-CTA masks and counters; every call leaves it zero.
        self.workspace = torch.zeros(
            gathered_prep_workspace_size(experts, _K), dtype=torch.int32, device=device
        )
        self.locks = torch.zeros(1024, dtype=torch.int32, device=device)

    def __call__(
        self,
        num_tokens: int,
        gate_up_output: torch.Tensor,
        expert_offsets: torch.Tensor,
        down_output: torch.Tensor,
    ) -> bool:
        """`down_output` from the pre-activation GEMM1 output, or False for
        batches above `max_tokens` (the caller runs the dense GEMM2)."""
        from humming import ops
        from humming.gathered import prepare_gathered_relu2_inputs

        rows = gate_up_output.size(0)
        if num_tokens > self.max_tokens or rows > self.compact.size(0):
            return False
        compact = self.compact[:rows]
        kernel = self.kernels[num_tokens > _SMALL_M_TOKENS]
        prepare_gathered_relu2_inputs(
            gate_up_output,
            expert_offsets,
            _BLOCK_K,
            self.rows,
            self.counts,
            compact,
            self.workspace,
        )
        ops.launch_kernel(
            configs=kernel,
            inputs=compact,
            weight=self.weight,
            weight_scale=self.weight_scale,
            outputs=down_output,
            sorted_ids=self.rows,
            expert_ids=self.counts,
            expert_layout=expert_offsets,
            valid_shape_m=rows,
            locks=self.locks,
        )
        return True
