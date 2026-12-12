# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 attention layer with SM90 decode attention.

It is the FlashMLA layer with one change: decode tokens attend through the
CuTe DSL sparse MLA (`ampere/sparse_mla.py`) instead of FlashMLA's decode
kernel. Each decode token attends to its window keys (the SWA cache) and to
the compressed keys its indexer selected (the compressed cache). By default
(`--kv-cache-dtype auto`), both caches stay on 584-byte V4 records
(`v4_records=True`). With opt-in `--kv-cache-dtype nvfp4_ds_mla`, the SWA
cache stores 528-byte V4.1 MXFP8 records and `HopperCompressor` writes
288-byte NVFP4 compressed records (`v4_records=False`). In both modes the
kernel leaves the output's RoPE dims rotated, as FlashMLA does, because the
stock FP8 output projection applies the inverse RoPE.

FlashMLA's decode kernel was the only reason to pad the queries to 64 heads:
its sparse prefill takes 8, 16 or 32 heads on SM90 as they are. For those
head counts the queries are no longer padded; otherwise the decode kernel
reads the padded queries' first `n_local_heads` heads. The SWA metadata
builder skips FlashMLA's decode tile scheduler, which nothing here reads.
The layer's indexer is `indexer.py`'s, whose candidate consumers score only
their candidate keys on decode steps. Prefill context parallelism keeps the
stock layer (the model selects it).
"""

from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Indexer,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
from vllm.models.deepseek_v41.compressor import DeepseekCompressor
from vllm.models.deepseek_v41.nvidia.flashmla import (
    DeepseekSparseSWAFlashMLABackend,
    DeepseekSparseSWAFlashMLAMetadataBuilder,
    DeepseekV4FlashMLAAttention,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4FlashMLABackend,
    DeepseekV4FlashMLAMetadata,
)

from ..ampere.attention import AmpereCompressor
from ..ampere.sparse_mla import sparse_mla
from .indexer import HopperIndexer, HopperIndexerCache

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)

# Query heads per rank that FlashMLA's SM90 sparse prefill takes unpadded.
UNPADDED_PREFILL_HEADS = (8, 16, 32)


class HopperSWAMetadataBuilder(DeepseekSparseSWAFlashMLAMetadataBuilder):
    """SWA metadata without FlashMLA's decode tile-scheduler plans."""

    def build_tile_scheduler(self, num_decode_tokens: int) -> dict[str, Any]:
        """No plans: the base builds none for a step without decode tokens."""
        return super().build_tile_scheduler(0)


class HopperSWABackend(DeepseekSparseSWAFlashMLABackend):
    """The SWA cache backend of the SM90 layer."""

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @staticmethod
    def get_builder_cls() -> type[HopperSWAMetadataBuilder]:
        return HopperSWAMetadataBuilder


class HopperPackedBackend(DeepseekV4FlashMLABackend):
    """Compressed-cache backend on SM90, declaring opt-in V4.1 528/288 support
    consistent with `AmpereSparseMLABackend` and `FlashMLAMegaAttnBackend`."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        *DeepseekV4FlashMLABackend.supported_kv_cache_dtypes,
        "nvfp4_ds_mla",
    ]

    @classmethod
    def supports_pcp(cls) -> bool:
        return False


class HopperCompressor(AmpereCompressor):
    """Writes 288-byte NVFP4 compressed records via `AmpereCompressor` when
    compact KV is active; delegates legacy 584-byte records to
    `DeepseekCompressor`. Shared by both decode and prefill."""

    strict_rope: ClassVar[bool] = True

    def insert_cache(
        self,
        latent: torch.Tensor | None,
        positions: torch.Tensor,
        rotary_emb,
    ) -> None:
        if latent is None:
            return
        # Shape-based dispatch keeps one compressor class across auto (584 B)
        # and nvfp4_ds_mla (288 B); the dtype/shape check is host-side O(1).
        kv_cache = self._static_forward_context[self.k_cache_prefix].kv_cache
        if kv_cache.dtype == torch.uint8 and kv_cache.shape[-1] == 288:
            super().insert_cache(latent, positions, rotary_emb)
            return
        DeepseekCompressor.insert_cache(self, latent, positions, rotary_emb)


class DeepseekV41HopperAttention(DeepseekV4FlashMLAAttention):
    """DeepSeek-V4.1 attention on SM90 with CuTe DSL decode attention."""

    swa_backend_cls = HopperSWABackend
    backend_cls = HopperPackedBackend
    compressor_cls = HopperCompressor
    supports_sm90_compact_cache = True

    def __init__(self, vllm_config: VllmConfig, **kwargs: Any) -> None:
        super().__init__(vllm_config, **kwargs)
        extra = vllm_config.additional_config
        requested = (
            isinstance(extra, dict)
            and extra.get("sm90_h64_fused_rope_prefill") is True
        )
        self._fuse_prefill_rope = (
            requested
            and vllm_config.lora_config is None
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and not self.use_pcp
            and self.layer_id < vllm_config.model_config.hf_config.num_hidden_layers
            and self.kv_mxfp8
            and (self.n_local_heads, self.padded_heads, self.head_dim, self.rope_head_dim)
            == (64, 64, 512, 64)
            and self.n_local_groups == 8
            and self.window_size == 128
            and (
                not self.compress_ratio
                or (
                    self.topk_indices_buffer is not None
                    and self.topk_indices_buffer.shape[1] == 512
                )
            )
            and hasattr(torch.ops._flashmla_C, "sparse_prefill_h64_fused_rope")
        )

    def _can_fuse_prefill_rope(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> bool:
        if (
            not self._fuse_prefill_rope
            or hidden_states.dtype != torch.bfloat16
            or self.wo_a.weight.dtype != torch.bfloat16
            or getattr(self.wo_a, "requires_unquantized_input", False)
            or positions.ndim != 1
            or positions.dtype != torch.int64
            or not positions.is_contiguous()
            or positions.numel() <= 1
            or positions.numel() != hidden_states.shape[0]
            or in_piecewise_cudagraph()
        ):
            return False
        context = get_forward_context()
        if context.cudagraph_runtime_mode != CUDAGraphMode.NONE or not isinstance(
            context.attn_metadata, dict
        ):
            return False
        swa = cast(
            "DeepseekSparseSWAMetadata | None",
            context.attn_metadata.get(self.swa_cache_layer.prefix),
        )
        if (
            swa is None
            or swa.num_decode_tokens
            or swa.num_prefill_tokens != positions.numel()
        ):
            return False
        swa_cache = self.swa_cache_layer.kv_cache
        if swa_cache.dtype != torch.uint8 or swa_cache.shape[-1] != 528:
            return False
        if self.compress_ratio:
            compressed = self._compressed_kv_cache()
            return compressed.dtype == torch.uint8 and compressed.shape[-1] == 288
        return True

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self._can_fuse_prefill_rope(positions, hidden_states):
            return super().forward(positions, hidden_states, llama_4_scaling)
        out = hidden_states.new_empty((8, positions.numel(), 8, 512))
        return self._forward_with_attn_out(
            positions, hidden_states, out, defer_prefill_q_rope=True
        )

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if output.ndim != 4:
            super().forward_mqa(q, kv, positions, output)
            return
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        compressed = self._compressed_kv_cache() if self.compress_ratio else None
        self._forward_prefill(
            q=q,
            positions=positions,
            compressed_k_cache=compressed,
            swa_k_cache=self.swa_cache_layer.kv_cache,
            output=output,
            attn_metadata=cast(
                DeepseekV4FlashMLAMetadata | None,
                metadata.get(self.compressed_cache_prefix)
                if self.compressed_cache_prefix is not None
                else None,
            ),
            swa_metadata=cast(
                "DeepseekSparseSWAMetadata", metadata[self.swa_cache_layer.prefix]
            ),
        )

    def _prefill_chunk(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        output: torch.Tensor,
        chunk: slice,
    ) -> None:
        if output.ndim != 4:
            super()._prefill_chunk(q, positions, kv, indices, lengths, output, chunk)
            return
        torch.ops._flashmla_C.sparse_prefill_h64_fused_rope(
            q[chunk],
            kv,
            indices.unsqueeze(1),
            self.scale,
            self.attn_sink,
            lengths,
            positions[chunk],
            self.rotary_emb.cos_sin_cache,
            output.flatten(2)[:, chunk],
        )
        logger.info_once("SM90 H64 sparse prefill used fused Q and output RoPE")

    def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if attn_out.ndim != 4:
            return super()._o_proj(attn_out, positions)
        weight = self.wo_a.weight.view(8, self.o_lora_rank, 4096)
        z = attn_out.new_empty((positions.numel(), 8, self.o_lora_rank))
        torch.bmm(
            attn_out.flatten(2), weight.transpose(1, 2), out=z.transpose(0, 1)
        )
        return self._wo_b_proj(z.flatten(1))

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        """No padding where FlashMLA's sparse prefill takes the heads as they
        are; otherwise FlashMLA's padding, which the prefill still needs."""
        if num_heads in UNPADDED_PREFILL_HEADS:
            return num_heads
        return super().get_padded_num_q_heads(num_heads)

    def _indexer_cls(
        self, k_cache: DeepseekV4IndexerCache | None
    ) -> type[DeepseekV4Indexer]:
        """The indexer with compact candidate consumers on decode steps."""
        return HopperIndexer

    def _indexer_cache_cls(self) -> type[DeepseekV4IndexerCache]:
        """The index K cache with the SM90 indexer metadata."""
        return HopperIndexerCache

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        """Sparse MLA of the decode tokens over their window and selected
        keys, the output's RoPE dims left rotated."""
        num_tokens = swa_metadata.num_decode_tokens
        heads = self.n_local_heads
        assert swa_metadata.decode_swa_indices is not None
        assert swa_metadata.decode_swa_lens is not None
        compressed_indices = compressed_lens = None
        if not swa_only:
            # Local indices filled by the index-source layer's indexer.
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            assert swa_metadata.token_to_req_indices is not None
            assert self.topk_indices_buffer is not None
            compressed_indices, compressed_lens = compute_global_topk_indices_and_lens(
                self.topk_indices_buffer[:num_tokens],
                swa_metadata.token_to_req_indices,
                attn_metadata.block_table[: swa_metadata.num_decodes],
                attn_metadata.block_size // self.compress_ratio,
                swa_metadata.is_valid_token[:num_tokens],
            )
        sparse_mla(
            q[:, :heads],
            self.swa_cache_layer.kv_cache,
            swa_metadata.decode_swa_indices.view(num_tokens, -1),
            swa_metadata.decode_swa_lens,
            kv_cache,
            compressed_indices,
            compressed_lens,
            self.attn_sink[:heads],
            self.scale,
            None,
            None,
            output[:, :heads],
            v4_records=not self.kv_mxfp8,
        )
