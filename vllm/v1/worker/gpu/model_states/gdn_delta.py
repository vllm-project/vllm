# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Self

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


class GDNDeltaState:
    """Keep the per-layer commit plan alive across graph replay and sampling."""

    def __init__(self, states: list[torch.Tensor], rows: torch.Tensor):
        self.states = states
        self.rows = rows

    @classmethod
    def create(
        cls,
        model: torch.nn.Module,
        config: VllmConfig,
        capacity: int,
        k: int,
        block_size: int,
        device: torch.device,
    ) -> Self | None:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            MAX_FUSED_GDN_MTP_TOKENS,
            QwenGatedDeltaNetAttention,
        )

        if (
            not current_platform.is_cuda()
            or config.parallel_config.world_size != 1
            or not config.cache_config.enable_prefix_caching
            or config.cache_config.use_replayssm
            or config.kv_transfer_config is not None
            or not 2 <= k < MAX_FUSED_GDN_MTP_TOKENS
        ):
            return None
        layers = [
            layer
            for layer in model.modules()
            if isinstance(layer, QwenGatedDeltaNetAttention)
            and layer.enable_fused_gdn_spec_decode
            and layer.num_v_heads == 2 * layer.num_k_heads
            and layer.kv_cache[1].dtype == torch.float32
        ]
        if not layers:
            return None
        rows = torch.zeros(
            (len(layers), capacity, k + 2), device=device, dtype=torch.int32
        )
        for layer, plan in zip(layers, rows):
            layer.gdn_delta = (plan, block_size)
        logger.info("GDN endpoint stores enabled for %d layers", len(layers))
        return cls([layer.kv_cache[1] for layer in layers], rows)

    def begin(self, seq_lens: torch.Tensor) -> None:
        self.rows.zero_()
        self.rows[:, : seq_lens.size(0), 0].copy_(seq_lens)

    def commit(self, lengths: torch.Tensor | int, n: int) -> None:
        if not n:
            return
        if isinstance(lengths, int):
            if lengths <= 1 or lengths >= self.rows.size(2) - 1:
                return
            lengths = self.rows.new_full((n,), lengths)
        else:
            lengths = lengths[:n]
            if lengths.dtype == torch.int64:
                lengths = lengths.clamp(0, self.rows.size(2) - 1).int()
            lengths = lengths.contiguous()
        for state, plan in zip(self.states, self.rows):
            torch.ops._C.commit_gdn_delta(state, plan[:n], lengths)
