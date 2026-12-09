# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 attention layer with SM90 decode attention.

It is the FlashMLA layer with one change: decode tokens attend through the
CuTe DSL sparse MLA (`ampere/sparse_mla.py`) instead of FlashMLA's decode
kernel. Each decode token attends to its window keys (the SWA cache) and to
the compressed keys its indexer selected (the compressed cache), both stored
as 584-byte V4 records, which the kernel reads in place
(`v4_records=True`). The kernel leaves the output's RoPE dims rotated, as
FlashMLA does, because the stock FP8 output projection applies the inverse
RoPE.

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

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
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
from vllm.platforms import current_platform

from ..ampere import rope_table_f32
from ..ampere.quantize import store_compressed_records
from ..ampere.sparse_mla import sparse_mla
from .indexer import HopperIndexer, HopperIndexerCache

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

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
    """Compressed-cache backend on SM90, adding opt-in V4.1 528/288 support."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        *DeepseekV4FlashMLABackend.supported_kv_cache_dtypes,
        "nvfp4_ds_mla",
    ]


class HopperCompressor(DeepseekCompressor):
    """Writes 288-byte NVFP4 compressed records on SM90 when compact KV is
    active; delegates legacy 584-byte records to `DeepseekCompressor`.
    Shared by both decode and prefill."""

    def insert_cache(
        self,
        latent: torch.Tensor | None,
        positions: torch.Tensor,
        rotary_emb,
    ) -> None:
        if latent is None:
            return
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        k_cache_metadata = cast(Any, attn_metadata[self.k_cache_prefix])
        kv_cache = self._static_forward_context[self.k_cache_prefix].kv_cache
        if kv_cache.dtype == torch.uint8 and kv_cache.shape[-1] == 288:
            store_compressed_records(
                latent,
                positions,
                k_cache_metadata.slot_mapping,
                rope_table_f32(rotary_emb),
                self.compress_ratio,
                kv_cache,
                strict_rope=True,
            )
            return
        super().insert_cache(latent, positions, rotary_emb)


class DeepseekV41HopperAttention(DeepseekV4FlashMLAAttention):
    """DeepSeek-V4.1 attention on SM90 with CuTe DSL decode attention."""

    swa_backend_cls = HopperSWABackend
    backend_cls = HopperPackedBackend
    compressor_cls = HopperCompressor
    supports_sm90_compact_cache = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._validate_sm90_compact_cache(vllm_config)
        super().__init__(vllm_config, *args, **kwargs)

    @classmethod
    def _validate_sm90_compact_cache(cls, vllm_config: VllmConfig) -> None:
        """Fail closed before weight/context setup or KV allocation on
        unvalidated SM90 528/288 configs."""
        cache_config = vllm_config.cache_config
        if not (
            cache_config is not None
            and current_platform.is_device_capability_family(90)
            and cache_config.cache_dtype == "nvfp4_ds_mla"
        ):
            return
        if cache_config.enable_prefix_caching:
            raise ValueError(
                "nvfp4_ds_mla on SM90 does not yet support prefix caching; "
                "pass --no-enable-prefix-caching or use --kv-cache-dtype auto."
            )
        if cache_config.block_size is not None and cache_config.block_size != 64:
            raise ValueError(
                "nvfp4_ds_mla on SM90 currently requires block_size=64, "
                f"got {cache_config.block_size}."
            )
        if getattr(vllm_config, "kv_transfer_config", None) is not None:
            raise ValueError(
                "nvfp4_ds_mla on SM90 does not yet support cross-instance KV "
                "transfer without peer format validation."
            )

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
