# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA attention layer."""

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    unified_attention_with_output,
)
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .canvas import ZayaCanvas
from .cca import ZayaCCA
from .norm import gfx950_decode_fusions
from .single_forward_attention import (
    _zaya_single_forward_attend,
    _zaya_single_forward_attention,
)


class ZayaQKNorm(nn.Module):
    """Holds the key temperature; the L2 norm itself runs in the CCA kernel."""

    def __init__(self, config: ZayaConfig):
        super().__init__()
        self.temp = nn.Parameter(torch.zeros(config.num_key_value_heads))


direct_register_custom_op(
    op_name="zaya_single_forward_attention",
    op_func=_zaya_single_forward_attention,
    mutates_args=["output"],
)

direct_register_custom_op(
    op_name="zaya_single_forward_attend",
    op_func=_zaya_single_forward_attend,
    mutates_args=["qkv", "output"],
)


def _zaya_ar_decode_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    if current_platform.is_cuda():
        unified_attention_with_output(query, key, value, output, layer_name)
        return
    # Only with the CCA kernel storing keys and values (gfx950)
    from ..amd.rocm import ar_decode_attention

    ar_decode_attention(query, key, value, output, layer_name)


direct_register_custom_op(
    op_name="zaya_ar_decode_attention",
    op_func=_zaya_ar_decode_attention,
    mutates_args=["output"],
)


class ZayaAttention(nn.Module):
    def __init__(
        self,
        config: ZayaConfig,
        layer_idx: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        super().__init__()
        self.num_q_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.qkv_proj = ZayaCCA(config, quant_config, f"{prefix}.qkv_proj")
        self.qk_norm = ZayaQKNorm(config)
        self.o_proj = ReplicatedLinear(
            self.num_q_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_proj",
        )
        layer_type = config.layer_types[layer_idx]
        self.attn = Attention(
            self.num_q_heads,
            self.head_dim,
            self.head_dim**-0.5,
            self.num_kv_heads,
            per_layer_sliding_window=(
                config.sliding_window if layer_type == "hybrid_sliding" else None
            ),
            cache_config=get_current_vllm_config().cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        # Canvas rows run up to a block past the context's last position
        canvas = (getattr(config, "single_forward", None) or {}).get("block_size", 0)
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=max(
                config.max_position_embeddings,
                get_current_vllm_config().model_config.max_model_len + canvas,
            ),
            is_neox_style=True,
            rope_parameters=config.rope_parameters[layer_type],
        )
        self.q_size = self.num_q_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj.bind(self)
        # On gfx950 and SM100+ CUDA, AR steps (and gfx950 drafting, SM100 TF
        # verify steps) store their keys and values in the CCA kernel
        # (`cca_qkv`'s paged-cache output) instead of a separate cache-update
        # kernel; only with a BF16 cache and a backend that updates it apart, on
        # ROCm one whose cache `split_kv_cache` views (not ROCM_ATTN's x-packed
        # keys).
        ar_cuda_fused_kv = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        )
        gfx950_fused_kv = gfx950_decode_fusions(quant_config) and (
            self.attn.attn_backend.get_name()
            in ("TRITON_ATTN", "ROCM_AITER_UNIFIED_ATTN")
        )
        self.qkv_proj.stores_kv = (
            (gfx950_fused_kv or ar_cuda_fused_kv)
            and self.attn.kv_cache_dtype == "auto"
            and self.attn.kv_sharing_target_layer_name is None
            and not self.attn.attn_backend.forward_includes_kv_cache_update
        )
        self.prefix = prefix
        self.canvas: ZayaCanvas | None = None
        self._direct_fa4: bool | None = None
        self._kv_views: tuple[torch.Tensor, ...] | None = None

    def set_canvas(self, canvas: ZayaCanvas) -> None:
        self.canvas = self.qkv_proj.canvas = canvas
        compilation = get_current_vllm_config().compilation_config
        compilation.static_forward_context[self.prefix] = self

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return self.o_proj(self.attend(self.qkv_proj.proj(hidden_states), positions))

    def attend(self, proj: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Attention output before o_proj, from the QKV projection `proj`."""
        num_tokens = proj.shape[0]
        total_heads = self.num_q_heads + 2 * self.num_kv_heads
        output = proj.new_empty(num_tokens, total_heads * self.head_dim)
        if self.canvas is None:
            self.qkv_proj(proj, positions, output)
            q, k, v = output.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            if not self.qkv_proj.stores_kv:
                return self.attn(q, k, v)
            attn_output = proj.new_empty(num_tokens, self.q_size)
            torch.ops.vllm.zaya_ar_decode_attention(
                *(x.unflatten(1, (-1, self.head_dim)) for x in (q, k, v, attn_output)),
                self.attn.layer_name,
            )
            return attn_output
        attn_output = proj.new_empty(num_tokens, self.q_size)
        torch.ops.vllm.zaya_single_forward_attend(
            proj, positions, output, attn_output, self.prefix
        )
        return attn_output
