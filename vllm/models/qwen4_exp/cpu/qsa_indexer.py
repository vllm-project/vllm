# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU Qwen4Exp weight-free QSA indexer."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope

from ..common.qsa_indexer import (
    QSACompressedKeyCache,
    QSAIndexerMetadata,
    QSARawKeyCache,
    canonical_qsa_rope_positions,
)


def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply 1D or M-RoPE rotary embeddings to QSA heads."""
    if positions.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D positions, got {positions.ndim}D")
    rotary_dim = rotary_emb.rotary_dim
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    if positions.ndim == 2:
        if not mrope_section:
            positions = positions[0]
        elif positions.shape[0] == 1:
            positions = positions.expand(3, -1)
        elif positions.shape[0] != 3:
            raise ValueError(
                f"Expected 2D positions with 1 or 3 axes, got {positions.shape[0]}"
            )
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos, sin = cache[positions].chunk(2, dim=-1)
    if positions.ndim == 2:
        assert mrope_section
        if rotary_emb.mrope_interleaved:
            cos = apply_interleaved_rope(cos, mrope_section)
            sin = apply_interleaved_rope(sin, mrope_section)
        else:
            cos = torch.cat(
                [m[i] for i, m in enumerate(cos.split(mrope_section, dim=-1))],
                dim=-1,
            )
            sin = torch.cat(
                [m[i] for i, m in enumerate(sin.split(mrope_section, dim=-1))],
                dim=-1,
            )
    rotated = rotary_emb.apply_rotary_emb(
        tensor[..., :rotary_dim],
        cos,
        sin,
    )
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


class QSAIndexer(nn.Module):
    """Replicated Q/K projection plus paged, weight-free QSA selection.

    `prefix` must be the checkpoint's indexer prefix, normally
    `model.layers.N.self_attn.indexer`.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if vllm_config.cache_config is None:
            raise ValueError("QSA requires a paged KV cache")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")

        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.rotary_emb = rotary_emb
        self.prefix = prefix

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        # Plain e4m3 without scales: Q and compressed K are RMSNormed before
        # quantization, matching the GPU QSA indexer contract.
        self.indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype(
            default="bf16"
        )
        if self.indexer_kv_dtype == "fp8":
            indexer_dtype = torch.float8_e4m3fn
        elif self.indexer_kv_dtype == "bf16":
            indexer_dtype = torch.bfloat16
        else:
            raise NotImplementedError(
                f"indexer_kv_dtype={self.indexer_kv_dtype!r} is not supported "
                "by the CPU Qwen4Exp QSA indexer (only 'bf16' or 'fp8')."
            )
        self.indexer_dtype = indexer_dtype
        self.raw_key_cache = QSARawKeyCache(
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            cache_rope_positions=vllm_config.model_config.uses_mrope,
            prefix=f"{cache_prefix}raw_key_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
            vllm_config=vllm_config,
        )
        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=indexer_dtype,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )

    @property
    def output_width(self) -> int:
        return self.token_topk + self.compress_ratio - 1

    def _prepare_q(self, q_raw: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        q = q_raw.reshape(-1, self.index_n_heads, self.index_head_dim)
        q = self.q_layernorm(q.reshape(-1, self.index_head_dim)).reshape_as(q)
        return apply_qsa_rope(self.rotary_emb, positions, q).to(self.indexer_dtype)

    def normalize_compressed_keys(
        self,
        compressed_keys: torch.Tensor,
        first_rope_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize pooled K and apply the first token's group position."""
        keys = compressed_keys.reshape(-1, self.index_head_dim)
        keys = self.k_layernorm(keys).reshape(-1, 1, self.index_head_dim)
        if getattr(self.rotary_emb, "mrope_section", None):
            positions = first_rope_positions.transpose(0, 1)
        else:
            positions = first_rope_positions[:, 0]
        return apply_qsa_rope(self.rotary_emb, positions, keys)

    def _metadata(
        self,
    ) -> tuple[QSAIndexerMetadata, QSAIndexerMetadata] | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAIndexerMetadata, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAIndexerMetadata, metadata[self.compressed_key_cache.prefix]
        )
        if raw.num_actual_tokens != compressed.num_actual_tokens:
            raise RuntimeError("QSA side-cache metadata token counts disagree")
        return raw, compressed

    def _update_and_compress(
        self,
        token_k: torch.Tensor,
        positions: torch.Tensor,
        raw_metadata: QSAIndexerMetadata,
        compressed_metadata: QSAIndexerMetadata,
    ) -> None:
        raw_key_cache = self.raw_key_cache.key_cache
        rope_position_cache = self.raw_key_cache.rope_position_cache
        from .ops.qsa import qsa_compress_groups_with_ratio, qsa_store_cache_rows

        logical_positions = raw_metadata.logical_positions
        if rope_position_cache is None:
            position_rows = logical_positions.view(-1, 1, 1).expand(-1, 1, 3)
        else:
            position_rows = (
                canonical_qsa_rope_positions(positions)
                .to(device=raw_key_cache.device)
                .contiguous()
            )
        if torch.any(compressed_metadata.slot_mapping >= 0):
            pooled, first_positions = qsa_compress_groups_with_ratio(
                token_k,
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            normalized = self.normalize_compressed_keys(pooled, first_positions).to(
                self.indexer_dtype
            )
            qsa_store_cache_rows(
                self.compressed_key_cache.kv_cache,
                compressed_metadata.slot_mapping,
                normalized,
            )
        qsa_store_cache_rows(
            raw_key_cache,
            raw_metadata.slot_mapping,
            token_k,
        )
        if rope_position_cache is not None:
            qsa_store_cache_rows(
                rope_position_cache,
                raw_metadata.slot_mapping,
                position_rows,
            )

    def update_caches(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, QSAIndexerMetadata] | None:
        """Project Q/K and update raw + compressed key caches.

        Defers Q RMSNorm + RoPE so callers on the dense fast path
        (`max_seq_len <= token_topk`) skip them completely.
        """
        metadata = self._metadata()
        if metadata is None:
            return None
        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        positions = positions[..., :num_tokens]
        qk, _ = self.index_qk_proj(hidden_states[:num_tokens])
        q_raw, token_k = qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        self._update_and_compress(
            token_k.reshape(-1, 1, self.index_head_dim),
            positions,
            raw_metadata,
            compressed_metadata,
        )
        return q_raw, compressed_metadata

    def select_blocks(
        self,
        q_raw: torch.Tensor,
        positions: torch.Tensor,
        compressed_metadata: QSAIndexerMetadata,
        out_blocks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Norm/rotate Q and select top-k compressed block indices."""
        num_tokens = compressed_metadata.num_actual_tokens
        q = self._prepare_q(q_raw, positions[..., :num_tokens])

        from .ops.qsa import qsa_select_paged_blocks

        return qsa_select_paged_blocks(
            q,
            self.compressed_key_cache.kv_cache,
            compressed_metadata.block_table,
            compressed_metadata.token_to_req,
            compressed_metadata.logical_positions,
            compressed_metadata.seq_lens,
            self.token_topk,
            self.compress_ratio,
            out_blocks,
            visible_blocks=compressed_metadata.visible_blocks,
        )

    def _select(
        self,
        q: torch.Tensor,
        metadata: QSAIndexerMetadata,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        from .ops.qsa import qsa_select_paged_tokens

        return qsa_select_paged_tokens(
            q,
            self.compressed_key_cache.kv_cache,
            metadata.block_table,
            metadata.token_to_req,
            metadata.logical_positions,
            metadata.seq_lens,
            self.token_topk,
            self.compress_ratio,
            out,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return fixed-width request-relative token indices padded with `-1`."""
        updated = self.update_caches(hidden_states, positions)
        if updated is None:
            result = torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            )
            if out is not None:
                out.copy_(result)
                return out
            return result
        q_raw, compressed_metadata = updated
        num_tokens = compressed_metadata.num_actual_tokens
        q = self._prepare_q(q_raw, positions[..., :num_tokens])
        return self._select(q, compressed_metadata, out)


__all__ = ["QSAIndexer", "apply_qsa_rope"]
