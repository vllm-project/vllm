# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QK-normed Multi-head Latent Attention (MLA) layer for text and concept clocks.

Purpose and Design
------------------
Each MLA layer projects stream 0 into low-rank queries and stream 1 into a
compressed KV latent plus a shared RoPE positional key (stream 2 is unused
because both keys and values descend from the key latent). Queries and latents
use zero-centered RMS norms, while per-head query content, key content, query
position, and key position use standard RMS norms.

After weight loading, `fold_absorbed()` precomputes the absorbed query-side
and output-side projections `(k_absorb, v_absorb)` together with the compact
key-content up-projection `w_k_up` used on decode steps. Attention execution
is registered as the splitting custom operator `vllm::ncp_concept_mla` so
`torch.compile` partitions the tower graph around host-driven cache metadata.

Public Classes and Functions
----------------------------
- `NCPMLAAttention(config, prefix, tokens_per_state, attn_backend)`:
  - Interface:
    - `bind_kv_cache(kv_cache) -> None`: Binds the engine-allocated KV cache.
    - `get_attn_backend() -> type[AttentionBackend]`: Returns `attn_backend`.
    - `get_kv_cache_spec(vllm_config) -> KVCacheSpec`: Declares an
      `MLAAttentionSpec` with `tokens_per_state` text positions per row.
    - `fold_absorbed() -> None`: Folds `kv_up` and `k_content_norm` into
      `(k_absorb, v_absorb, w_k_up)`.
    - `forward(streams, positions) -> torch.Tensor`: Maps `[3, rows, hidden]`
      normalized streams and `[rows]` clock positions to `[rows, hidden]`.
- `ncp_concept_mla(query_content, query_pos, latent, key_pos, output,
  layer_name) -> None`:
  Custom operator dispatching to `latent_mla.attend` (or zeroing `output`
  during metadata-free memory profiling).

Usage
-----
::

    layer = NCPMLAAttention(
        config,
        prefix="predictor.layers.3.attention",
        tokens_per_state=config.concept_stride,
        attn_backend=NCPConceptMLABackend,
    )
    out = layer(normed_streams, concept_positions)
"""

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    KVCacheLayerConfig,
    KVCacheSpec,
    MLAAttentionSpec,
)

from ..nvidia import latent_mla
from ..nvidia.latent_mla import Dims
from ..nvidia.ops import linear_kernels as _linear_kernels  # noqa: F401
from .config import SageNCPConfig
from .mudd import ZeroCenteredNorm


class NCPMLAAttention(nn.Module, AttentionLayerBase):
    def __init__(
        self,
        config: SageNCPConfig,
        prefix: str,
        tokens_per_state: int,
        attn_backend: type[AttentionBackend],
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.tokens_per_state = tokens_per_state
        self.backend = attn_backend
        self.eps = config.layernorm_epsilon
        self.heads = config.num_attention_heads
        self.content_dim = config.qk_head_dim
        self.pos_dim = config.qk_pos_emb_head_dim
        self.v_dim = config.v_head_dim
        self.latent_dim = config.kv_lora_rank
        self.scale = (self.content_dim + self.pos_dim) ** -0.5
        self.dims = Dims(
            heads=self.heads,
            content=self.content_dim,
            value=self.v_dim,
            latent=self.latent_dim,
            pos=self.pos_dim,
        )
        self.kv_cache: torch.Tensor | None = None
        self._absorbed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._out_bmm_t: torch.Tensor | None = None

        context = get_current_vllm_config().compilation_config
        if prefix in context.static_forward_context:
            raise ValueError(f"duplicate layer name: {prefix}")
        context.static_forward_context[prefix] = self
        if (
            context.splitting_ops is not None
            and "vllm::ncp_concept_mla" not in context.splitting_ops
        ):
            context.splitting_ops.append("vllm::ncp_concept_mla")

        self.q_down = ReplicatedLinear(
            config.hidden_size,
            config.q_lora_rank,
            bias=False,
            return_bias=False,
        )
        self.q_norm = ZeroCenteredNorm(config.q_lora_rank, self.eps)
        self.q_up = ColumnParallelLinear(
            config.q_lora_rank,
            self.heads * (self.content_dim + self.pos_dim),
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.q_up",
        )
        self.kv_down = ReplicatedLinear(
            config.hidden_size,
            self.latent_dim + self.pos_dim,
            bias=False,
            return_bias=False,
        )
        self.kv_norm = ZeroCenteredNorm(self.latent_dim, self.eps)
        self.kv_up = ColumnParallelLinear(
            self.latent_dim,
            self.heads * (self.content_dim + self.v_dim),
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.kv_up",
        )
        self.out_proj = RowParallelLinear(
            self.heads * self.v_dim,
            config.hidden_size,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.out_proj",
        )

        self.q_content_norm = nn.RMSNorm(self.content_dim, eps=self.eps)
        self.k_content_norm = nn.RMSNorm(self.content_dim, eps=self.eps)
        self.q_pos_norm = nn.RMSNorm(self.pos_dim, eps=self.eps)
        self.k_pos_norm = nn.RMSNorm(self.pos_dim, eps=self.eps)

        self.rotary_emb = get_rope(
            head_size=self.pos_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=config.mla_rope_parameters,
        )

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = kv_cache

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=latent_mla.page_row_slots(
                self.latent_dim, self.pos_dim, self.heads
            ),
            dtype=vllm_config.model_config.dtype,
            tokens_per_state=self.tokens_per_state,
            max_tp_shards=1,
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return FullAttentionManager.layer_config(self.get_kv_cache_spec(vllm_config))

    def fold_absorbed(self) -> None:
        self._absorbed = latent_mla.absorb(
            self.kv_up.weight, self.k_content_norm.weight, self.dims
        )
        if (
            getattr(self.out_proj, "tp_size", 1) == 1
            and hasattr(self.out_proj, "weight")
            and self.out_proj.weight.shape == (4096, 6144)
            and self.out_proj.weight.dtype == torch.bfloat16
            and getattr(self.out_proj, "bias", None) is None
        ):
            self._out_bmm_t = (
                self.out_proj.weight.data.contiguous()
                .reshape(2, 2048, 6144)
                .transpose(1, 2)
            )

    def _absorb(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._absorbed is None:
            raise RuntimeError(
                f"{self.prefix} weights have not been folded; "
                "call fold_absorbed() after loading weights"
            )
        return self._absorbed

    def forward(self, streams: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        query = self.q_up(self.q_norm(self.q_down(streams[0]))).unflatten(
            -1, (self.heads, self.content_dim + self.pos_dim)
        )
        query_content, query_pos = query.split([self.content_dim, self.pos_dim], -1)
        latent, key_pos = self.kv_down(streams[1]).split(
            [self.latent_dim, self.pos_dim], dim=-1
        )
        latent = self.kv_norm(latent)

        query_pos, key_pos = self.rotary_emb(
            positions, self.q_pos_norm(query_pos), self.k_pos_norm(key_pos)
        )
        query_content = self.q_content_norm(query_content)

        attended = query_content.new_empty(
            (query_content.shape[0], self.heads * self.dims.value)
        )
        torch.ops.vllm.ncp_concept_mla(
            query_content, query_pos, latent, key_pos, attended, self.prefix
        )
        if self._out_bmm_t is not None:
            return torch.ops.vllm.ncp_bmm_linear(
                attended, self.out_proj.weight, self._out_bmm_t, 2, 48
            )
        return self.out_proj(attended)


def ncp_concept_mla(
    query_content: torch.Tensor,
    query_pos: torch.Tensor,
    latent: torch.Tensor,
    key_pos: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    context = get_forward_context()
    layer = context.no_compile_layers[layer_name]
    step = context.attn_metadata
    step = step.get(layer_name) if isinstance(step, dict) else None
    if step is None:
        scratch = query_content.new_empty(
            (
                query_content.shape[0],
                layer.heads,
                layer.dims.content + layer.dims.pos,
            )
        )
        del scratch
        output.zero_()
        return
    k_absorb, v_absorb, w_k_up = layer._absorb()
    latent_mla.attend(
        step,
        layer.kv_cache,
        query_content,
        query_pos,
        latent,
        key_pos,
        layer.kv_up.weight,
        layer.k_content_norm.weight,
        k_absorb,
        v_absorb,
        w_k_up,
        layer.scale,
        layer.eps,
        layer.dims,
        out=output,
        name=layer_name,
    )


direct_register_custom_op(
    op_name="ncp_concept_mla",
    op_func=ncp_concept_mla,
    mutates_args=["output"],
    dispatch_key=current_platform.dispatch_key,
    tags=(torch.Tag.flexible_layout,),
)
