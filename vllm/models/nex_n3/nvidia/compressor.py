# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.models.deepseek_v4.compressor import (
    CompressorBackend,
    CompressorMetadataBuilder,
    CompressorStateCache,
    DeepseekCompressor,
)
from vllm.platforms import current_platform


class NexN3CompressorMetadataBuilder(CompressorMetadataBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        context = self.vllm_config.compilation_config.static_forward_context
        # The BF16 cache planner can enlarge C128 state pages.
        self.track_c128_boundary = any(
            context[name].sliding_window == 128 for name in self.layer_names
        )


class NexN3CompressorBackend(CompressorBackend):
    @staticmethod
    def get_name() -> str:
        return "NexN3CompressorBackend"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [256, 512, 1024, 2048]

    @staticmethod
    def get_builder_cls() -> type[NexN3CompressorMetadataBuilder]:
        return NexN3CompressorMetadataBuilder


class NexN3CompressorStateCache(CompressorStateCache):
    def get_attn_backend(self) -> type[NexN3CompressorBackend]:
        return NexN3CompressorBackend


class NexN3Compressor(DeepseekCompressor):
    """Nex-N3 compressor for BF16 output pages and FP32 state."""

    kv_score_linear_cls = MergedColumnParallelLinear
    ape_dtype = torch.bfloat16
    plain_bf16_cache = True
    state_cache_cls = NexN3CompressorStateCache

    def __init__(
        self, vllm_config, compress_ratio, hidden_size, head_dim, *args, **kwargs
    ):
        self._use_shared_kernels = (
            current_platform.is_cuda()
            and current_platform.has_device_capability(90)
            and (
                (head_dim == 512 and compress_ratio in (4, 128))
                or (head_dim == 128 and compress_ratio == 4)
            )
        )
        if not self._use_shared_kernels and not current_platform.is_cpu():
            raise NotImplementedError(
                "Nex-N3 BF16 compression requires NVIDIA CUDA SM90+ with "
                "(head_dim=512, compress_ratio in (4, 128)) or "
                f"(head_dim=128, compress_ratio=4); got "
                f"head_dim={head_dim}, compress_ratio={compress_ratio}"
            )
        super().__init__(
            vllm_config, compress_ratio, hidden_size, head_dim, *args, **kwargs
        )

    def _init_cache_kernels(self, vllm_config: VllmConfig) -> None:
        if self._use_shared_kernels:
            super()._init_cache_kernels(vllm_config)

    def forward(
        self,
        kv_score: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb,
    ) -> None:
        if not self._use_shared_kernels:
            raise NotImplementedError(
                "Nex-N3 BF16 compression requires NVIDIA CUDA SM90+."
            )
        super().forward(kv_score, positions, rotary_emb)
