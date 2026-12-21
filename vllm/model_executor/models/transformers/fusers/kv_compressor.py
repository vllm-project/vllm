# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV compressor fuser: Transformers' compressor on vLLM's compressed KV cache."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import fx, nn

from vllm.model_executor.models.transformers.fusers.base import BaseFuser
from vllm.model_executor.models.transformers.utils import Style
from vllm.model_executor.models.utils import ShardId, maybe_prefix

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v4.attention import CompressedAttention


class KVCompressor(nn.Module):
    """Compresses KV states into the cache of the layer's `CompressedAttention`. It
    replaces the Transformers module with the kernel layer name `KVCompressor`, whose
    parameter names and first three arguments are those of `DeepseekV4Compressor`.

    That attention selects the compressed entries and reads them from its cache, so
    this returns none for Transformers to append to the KV states."""

    attn: "CompressedAttention"

    def bind(self, attn: "CompressedAttention") -> None:
        """Set the layer to compress for, and expose the weights of its compressor
        under their Transformers names for weight loading."""
        assert attn.compressor is not None
        # Not a submodule here, the Transformers attention module holds it
        object.__setattr__(self, "attn", attn)
        compressors = [(self, attn.compressor)]
        if attn.indexer is not None:
            indexer, selector = nn.Module(), nn.Module()
            selector.register_module("weights_proj", attn.indexer.weights_proj)
            indexer.register_module("selector", selector)
            indexer.register_module("q_b_proj", attn.indexer.wq_b)
            self.register_module("indexer", indexer)
            compressors.append((indexer, attn.indexer.compressor))
        for module, compressor in compressors:
            module.register_parameter("position_bias", compressor.ape)
            module.register_module("kv_gate_proj", compressor.fused_wkv_wgate)
            module.register_module("kv_norm", compressor.norm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        position_ids: torch.Tensor,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # [batch=1, num_tokens, ...] -> [num_tokens, ...]
        self.attn.compress(
            *(x.flatten(0, 1) for x in (hidden_states, q_residual, position_ids))
        )
        batch_size, num_tokens = hidden_states.shape[:2]
        compressed_kv = hidden_states.new_empty(batch_size, 1, 0, self.attn.head_dim)
        block_mask = position_ids.new_empty(batch_size, num_tokens, 0, dtype=torch.bool)
        return compressed_kv, block_mask


@dataclass
class KVCompressorFuser(BaseFuser):
    """A Transformers KV compressor replaced with vLLM's, found by its kernel layer
    name. `_create_attention_instances` binds it to the attention it compresses for."""

    source_cls: str
    """Class of the HF module (for logging)."""

    def info(self, name: str) -> str:
        return f"Fused: {name} ({self.source_cls}) -> {KVCompressor.__name__}"

    @classmethod
    def match(cls, graph: fx.Graph, module: nn.Module) -> "KVCompressorFuser | None":
        kernel_layer_name = getattr(type(module), "kernel_layer_name", None)
        if kernel_layer_name != KVCompressor.__name__:
            return None
        return cls(source_cls=type(module).__name__)

    def validate(self, module: nn.Module, vllm_config: "VllmConfig") -> bool:
        return True

    def fuse(
        self,
        module: nn.Module,
        prefix: str,
        vllm_config: "VllmConfig",
        *,
        tp_plan: dict[str, Style] | None = None,
    ) -> nn.Module:
        return KVCompressor()

    def orig_to_new_stacked(self, prefix: str) -> dict[str, tuple[str, ShardId]]:
        return {
            maybe_prefix(owner, name): (maybe_prefix(owner, merged_name), shard_id)
            for owner in (prefix, maybe_prefix(prefix, "indexer"))
            for merged_name, names in self.packed_modules_mapping.items()
            for shard_id, name in enumerate(names)
        }

    @property
    def packed_modules_mapping(self) -> dict[str, list[str]]:
        return {"kv_gate_proj": ["kv_proj", "gate_proj"]}
