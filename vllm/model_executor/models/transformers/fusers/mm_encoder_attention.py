# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-modal encoder attention fuser: packed images are attended to in one call."""

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from torch import fx, nn

from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.model_executor.models.transformers.fusers.attention import (
    VLLM_ATTN_ATTR,
    VLLM_MM_ENCODER_ATTN_IMPL,
    InterfaceFuser,
    interface_calls,
    keyword_expr,
)
from vllm.model_executor.models.transformers.utils import Style

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass
class MMEncoderAttentionFuser(InterfaceFuser):
    """An in-tree encoder attention which requires `cu_seqlens`.

    Remote code may not follow the in-tree pattern, so it is left as it is."""

    def info(self, name: str) -> str:
        return f"Found: {name} ({self.source_cls}) -> MMEncoderAttention"

    # TODO: match the attention interface call instead of the signature once
    # https://github.com/huggingface/transformers/pull/51224 is released
    @classmethod
    def match(
        cls, graph: fx.Graph | None, module: nn.Module
    ) -> "MMEncoderAttentionFuser | None":
        in_tree = type(module).__module__.startswith("transformers.")
        has_heads = hasattr(module, "num_heads") and hasattr(module, "head_dim")
        if not (in_tree and has_heads):
            return None
        param = inspect.signature(module.forward).parameters.get("cu_seqlens")
        if param is None or param.default is not param.empty:
            return None
        # The call attending to all the images at once, not the one for each image
        calls = interface_calls(type(module).forward)
        call = next((c for c in calls if keyword_expr(c, "cu_seq_lens_q")), None)
        return cls(
            source_cls=type(module).__name__,
            scale_expr=keyword_expr(call, "scaling") if call else None,
        )

    def validate(self, module: Any, vllm_config: "VllmConfig") -> bool:
        """Whether `module` will actually dispatch to `MMEncoderAttention`."""
        return module.config._attn_implementation == VLLM_MM_ENCODER_ATTN_IMPL

    def fuse(
        self,
        module: Any,
        prefix: str,
        vllm_config: "VllmConfig",
        *,
        tp_plan: dict[str, Style] | None = None,
    ) -> nn.Module:
        num_heads = module.num_heads
        num_kv_heads = num_heads // getattr(module, "num_key_value_groups", 1)
        # Per rank, if `QKVFuser` sharded the projections
        for qkv in module.children():
            if isinstance(qkv, QKVParallelLinear):
                num_heads, num_kv_heads = qkv.num_heads, qkv.num_kv_heads
        attn = MMEncoderAttention(
            num_heads=num_heads,
            head_size=module.head_dim,
            scale=self.scale(module),
            num_kv_heads=num_kv_heads,
            prefix=f"{prefix}.{VLLM_ATTN_ATTR}",
        )
        setattr(module, VLLM_ATTN_ATTR, attn)
        return module
