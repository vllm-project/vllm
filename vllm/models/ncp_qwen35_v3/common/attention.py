# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MLA layers of both clocks: six norms, a latent page, and two clocks on it.

This attention is latent and QK-normed. A head's query is `qk_head_dim` of
content plus `qk_pos_emb_head_dim` of position, so it is wider than its content
alone, and its scale is over the sum. Both the key and the value descend from
the key stream, so the value stream is never read. Six norms, not two: the two
latents are normalized with zero-centered gamma, and the query content, key
content, query position and key position each carry a plain norm, which is what
QK-normed means here.

What a page holds, and why it is not the tree's MLA

A token contributes 576 numbers -- a 512-wide latent and a 64-wide positional
key every head shares -- plus one RMS scale per head for its content. Those
scales are the only part of a key the up-projection cannot absorb into a query,
because the scale belongs to the key: with
`k = (W_k c) * gamma * r` and `r` a scalar per head and position,
`q . k = r * ((W_k^T (gamma * q)) . c)`, so gamma folds into the query and `r`
multiplies the score. `r` does not depend on the query, so it is computed once
when the position is written and read back at decode, and nothing is ever
expanded. That is why the page is wider than the tree's MLA page and why this
layer uses its own backend: the scale has to enter while scoring.

The clocks differ only in how many positions a page holds. A text-clock layer
stores one state per token, a concept-clock layer one per `concept_stride`
tokens, which vLLM expresses as `tokens_per_state` on the spec, the same field
DeepSeek sparse MLA uses. Declaring it hands block ownership, memory sizing and
prefix caching back to the engine.

Public classes

`NCPMLAAttention` is one MLA layer. Interface: constructed with the config, the
prefix and `tokens_per_state`; `forward(streams, positions)` takes the three
normalized streams as `[3, rows, hidden]` and returns `[rows, hidden]`.
Principle: the caller passes positions on this layer's clock, so no position
arithmetic happens here.

`NCPMLAAttention.get_kv_cache_spec(vllm_config)` publishes what the engine
allocates from. Interface: the vLLM config; returns an `MLAAttentionSpec` whose
state is the latent, the positional key and the per-head scales, at this layer's
rate. Principle: one spec per clock, so the two clocks become two KV cache
groups because their specs differ.

Usage

    layer = NCPMLAAttention(config, prefix=..., tokens_per_state=stride)
    out = layer(streams, concept_positions)
"""

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec

from ..nvidia import latent_mla
from ..nvidia.latent_mla import Dims
from .config import NCPQwen35V3Config
from .mudd import ZeroCenteredNorm


class NCPMLAAttention(nn.Module, AttentionLayerBase):
    def __init__(
        self,
        config: NCPQwen35V3Config,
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
        self._absorbed: tuple[torch.Tensor, torch.Tensor] | None = None
        # The engine addresses a layer by this name: its cache, its metadata
        # and its group are all keyed by it.
        context = get_current_vllm_config().compilation_config
        if prefix in context.static_forward_context:
            raise ValueError(f"duplicate layer name: {prefix}")
        context.static_forward_context[prefix] = self
        # And the graph is cut at this model's attention, as it is at the
        # engine's own: see `ncp_concept_mla` for why a compiler must not look
        # inside it. The engine fills this list with its own attention
        # operations before a model is built, and a model that has one of its
        # own adds it here.
        if (
            context.splitting_ops is not None
            and "vllm::ncp_concept_mla" not in context.splitting_ops
        ):
            context.splitting_ops.append("vllm::ncp_concept_mla")

        self.q_down = ReplicatedLinear(
            config.hidden_size, config.q_lora_rank, bias=False, return_bias=False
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

        # Plain norms, unlike the two above: the checkpoint stores these as
        # ordinary gamma, so the zero-centered offset does not belong here.
        self.q_content_norm = nn.RMSNorm(self.content_dim, eps=self.eps)
        self.k_content_norm = nn.RMSNorm(self.content_dim, eps=self.eps)
        self.q_pos_norm = nn.RMSNorm(self.pos_dim, eps=self.eps)
        self.k_pos_norm = nn.RMSNorm(self.pos_dim, eps=self.eps)

        # The served context is a YaRN extension of the trained one, so the
        # scaling the checkpoint states is passed through; without it the
        # positions a long context presents are ones the weights never saw.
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

    def fold_absorbed(self) -> None:
        """Fold the absorbed halves, once, after the weights are loaded.

        Called by the model when loading finishes rather than on the first
        forward. A tensor first allocated inside a CUDA graph capture belongs to
        that capture's memory pool, and a later graph or an eager step reading
        it reads memory the pool has since reused -- which is an illegal access
        several captures later, nowhere near its cause.
        """
        self._absorbed = latent_mla.absorb(
            self.kv_up.weight, self.k_content_norm.weight, self.dims
        )

    def _absorb(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._absorbed is None:
            raise ValueError(
                f"{self.prefix} was asked to attend before its weights were "
                "folded; the model folds them when loading finishes"
            )
        return self._absorbed

    def forward(self, streams: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        query = self.q_up(
            self.q_norm(self.q_down(streams[0]))
        ).unflatten(-1, (self.heads, self.content_dim + self.pos_dim))
        query_content, query_pos = query.split([self.content_dim, self.pos_dim], -1)
        latent, key_pos = self.kv_down(streams[1]).split(
            [self.latent_dim, self.pos_dim], dim=-1
        )
        latent = self.kv_norm(latent)

        query_pos, key_pos = self.rotary_emb(
            positions, self.q_pos_norm(query_pos), self.k_pos_norm(key_pos)
        )
        query_content = self.q_content_norm(query_content)

        # No branch on the step here, though one kind of step has no metadata
        # at all. A compiler traces this body once and keeps one graph of it:
        # the engine compiles during its memory probe, which is exactly the
        # step that has no metadata, and a branch here would make that graph
        # the only one there is -- its inputs asserted at every later step,
        # which have a different shape. So which kind of step this is becomes
        # the operation's business, where it is out of the graph's sight.
        attended = query_content.new_empty(
            (query_content.shape[0], self.heads * self.dims.value)
        )
        torch.ops.vllm.ncp_concept_mla(
            query_content, query_pos, latent, key_pos, attended, self.prefix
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
    """This model's MLA attention, as an operation a compiler cannot see into.

    Both towers reach here: a text layer every `mla_period` layers, and the
    concept tower's own. The name says "concept" because the backend they share
    is `NCPConceptMLABackend`, whose cache this reads.

    The engine wraps its own attention this way and names the wrapper in
    `splitting_ops`, so that the graph is cut at attention and the backend's
    own host-side work stays out of it. This attention needs the same treatment
    for a sharper reason: a prefill step slices its scratch by the context
    lengths the host read from the step metadata, and a traced graph would take
    those lengths for constants and bake them into the kernels it generates.
    Everything the operation needs besides its tensors is reached through the
    layer, which registered itself under this name, because a torch operation
    may carry only tensors and plain values.
    """
    context = get_forward_context()
    layer = context.no_compile_layers[layer_name]
    step = context.attn_metadata
    step = step.get(layer_name) if isinstance(step, dict) else None
    if step is None:
        # A profiling run: there is no cache to score against. The engine is
        # measuring what a step of this width costs, so the scratch a real
        # prefill would materialize is allocated and dropped, the way the
        # tree's own attention layers do it, and the attended value is zeros.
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
    k_absorb, v_absorb = layer._absorb()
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
