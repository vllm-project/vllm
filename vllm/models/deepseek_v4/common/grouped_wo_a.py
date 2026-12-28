# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped `wo_a` output projection for DeepSeek-V4."""

import torch

from vllm.config import ParallelGroup
from vllm.distributed import get_projection_group
from vllm.distributed.utils import divide
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
    fused_inv_rope_fp8_quant,
)


class DeepseekV4GroupedWoA(ColumnParallelLinear):
    """`wo_a` as one projection per attention head group.

    Group `g` of the inverse-rotated attention output only meets output rows
    `g * o_lora_rank : (g + 1) * o_lora_rank`.
    """

    def __init__(
        self, input_size: int, output_size: int, *, n_groups: int, **kwargs
    ) -> None:
        layout = get_projection_group(ParallelGroup.O_PROJ)
        if layout is not None:
            if n_groups % layout.tp_size:
                raise ValueError(
                    f"o_groups={n_groups} must be divisible by "
                    f"tp.o_proj={layout.tp_size}"
                )
            kwargs.update(tp_rank=layout.tp_rank, tp_size=layout.tp_size)
        super().__init__(input_size, output_size, **kwargs)
        self.n_local_groups = divide(n_groups, self.tp_size)

    def apply_shards(self, x: torch.Tensor, scale: torch.Tensor | None):
        groups = x.shape[1]
        if scale is None:
            w = self.weight.view(groups, -1, x.shape[-1])
            return (
                torch.bmm(x.transpose(0, 1), w.transpose(1, 2))
                .transpose(0, 1)
                .flatten(1)
            )
        from vllm.models.deepseek_v4.nvidia.ops.o_proj import compute_fp8_einsum_recipe
        from vllm.utils.deep_gemm import fp8_einsum, get_tma_aligned_size

        # Restore the group-major input and MN-major scale strides after exchange.
        block = 32 if getattr(self, "weight_block_size", None) == [1, 32] else 128
        recipe, _ = compute_fp8_einsum_recipe(block)
        n, _, k = scale.shape
        aligned = get_tma_aligned_size(n, scale.element_size())
        scales = scale.new_empty((groups, k, aligned)).permute(2, 0, 1)[:n]
        scales.copy_(scale)
        x = x.transpose(0, 1).contiguous().transpose(0, 1)
        z = x.new_empty(
            (n, groups, self.output_size_per_partition // groups), dtype=torch.bfloat16
        )
        w_scale = (
            self.weight_scale
            if hasattr(self, "weight_scale")
            else self.weight_scale_inv
        )
        fp8_einsum(
            "bhr,hdr->bhd", (x, scales), (self.weight, w_scale), z, recipe=recipe
        )
        return z.flatten(1)

    def project_shards(
        self,
        attn: torch.nn.Module,
        o: torch.Tensor | QuantizedActivation,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Rotate before exchanging groups so positions stay with token owners."""
        projection = attn.wo_b.o_projection
        groups = attn.n_local_groups
        use_fp8 = self.weight.dtype == torch.float8_e4m3fn
        if isinstance(o, QuantizedActivation):
            assert use_fp8
            x, scales = o.data[:, :groups], o.scale[:, :groups]
        else:
            recipe = getattr(attn, "_einsum_recipe", (1, 128, 128))
            x, scales = fused_inv_rope_fp8_quant(
                o[:, : attn.n_local_heads],
                positions,
                attn.rotary_emb.cos_sin_cache,
                n_groups=groups,
                heads_per_group=attn.n_local_heads // groups,
                nope_dim=attn.nope_head_dim,
                rope_dim=attn.rope_head_dim,
                quant_group_size=recipe[2],
                tma_aligned_scales=getattr(attn, "_tma_aligned_scales", False),
                quantize=use_fp8,
            )
        return projection(attn.wo_b, x, scales if use_fp8 else None)

    def grouped_input(
        self,
        o: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        *,
        n_groups: int,
        heads_per_group: int,
        nope_dim: int,
        rope_dim: int,
    ) -> torch.Tensor:
        """The BF16 inverse-rotated groups, `[num_tokens, n_groups, group_dim]`."""
        x, _ = fused_inv_rope_fp8_quant(
            o,
            positions,
            cos_sin_cache,
            n_groups=n_groups,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            quantize=False,
        )
        return x

    def grouped_forward(
        self,
        o: torch.Tensor | QuantizedActivation,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        *,
        n_groups: int,
        heads_per_group: int,
        nope_dim: int,
        rope_dim: int,
        o_lora_rank: int,
        einsum_recipe: tuple[int, int, int],
        tma_aligned_scales: bool,
    ) -> torch.Tensor:
        """Inverse RoPE plus grouped GEMM: `[num_tokens, n_groups, o_lora_rank]`."""
        # NVIDIA-only; the shared attention layer must not import nvidia/ops.
        from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj

        z = deep_gemm_fp8_o_proj(
            o,
            positions,
            cos_sin_cache,
            self,
            lambda flat: flat,
            n_groups=n_groups,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            o_lora_rank=o_lora_rank,
            einsum_recipe=einsum_recipe,
            tma_aligned_scales=tma_aligned_scales,
        )
        return z.view(z.shape[0], n_groups, o_lora_rank)
