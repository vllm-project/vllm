# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental ROCm dense attention with packed backing and a BF16 sidecar."""

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch

from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available
from vllm.v1.attention.backends.turboquant_attn import (
    TurboQuantAttentionBackend,
    TurboQuantAttentionImpl,
    TurboQuantMetadata,
    TurboQuantMetadataBuilder,
)
from vllm.v1.attention.ops.rocm_mixed_kv.attention import (
    FUSED_QUERY_TILE,
    fused_attention,
    native_decode,
    restored_attention,
    write_native,
)
from vllm.v1.attention.ops.rocm_mixed_kv.integration import (
    RESTORE_PLAN_BYTES,
    MixedKVWorkerState,
    flash_restore_workspace_bytes,
    fused_workspace_bytes,
    graph_restore_workspace_bytes,
)
from vllm.v1.attention.ops.rocm_mixed_kv.restore import (
    Tile,
    flash_restored_attention,
    plan_restoration,
    restore_descriptor_bytes,
)
from vllm.v1.attention.ops.triton_turboquant_store import triton_turboquant_store
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout, KVQuantMode
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)


@dataclass
class RocmMixedKVMetadata(TurboQuantMetadata):
    restore_tiles: tuple[Tile, ...] | None = None


@dataclass
class RocmMixedKVCaptureMetadata(RocmMixedKVMetadata):
    """Metadata for the fixed single-token decode capture."""


class RocmMixedKVMetadataBuilder(TurboQuantMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        return RocmMixedKVMetadata(**vars(metadata))

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> RocmMixedKVCaptureMetadata:
        metadata = super().build_for_cudagraph_capture(common_attn_metadata)
        return RocmMixedKVCaptureMetadata(**vars(metadata))

    def _reserve_workspace(self) -> None:
        config = self.vllm_config
        mixed = config.attention_config.rocm_mixed_kv
        if (
            config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            and mixed.execution_mode == "adaptive"
            and self.kv_cache_spec.head_size == 128
            and is_flash_attn_varlen_func_available()
            and is_workspace_manager_initialized()
        ):
            shape = (
                1,
                mixed.restore_tile_tokens or 1024,
                self.kv_cache_spec.num_kv_heads,
                self.kv_cache_spec.head_size,
            )
            current_workspace_manager().get_simultaneous(
                (shape, torch.bfloat16), (shape, torch.bfloat16)
            )


class RocmMixedKVAttentionBackend(AttentionBackend):
    forward_includes_kv_cache_update: bool = False
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "ROCM_MIXED_KV"

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx1151, on_gfx1201

        return on_gfx1151() or on_gfx1201()

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx1151

            if on_gfx1151():
                return [128]
        return [128, 256]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.head_size_v != spec.head_size:
            raise ValueError("ROCM_MIXED_KV requires equal K and V head sizes")
        packed = TurboQuantAttentionBackend.customize_spec(
            replace(
                spec, dtype=torch.uint8, kv_quant_mode=KVQuantMode.TURBOQUANT_4BIT_NC
            )
        )
        return replace(packed, kv_quant_mode=KVQuantMode.CUSTOM)

    @staticmethod
    def get_builder_cls() -> type[RocmMixedKVMetadataBuilder]:
        return RocmMixedKVMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["RocmMixedKVAttentionImpl"]:
        return RocmMixedKVAttentionImpl


class RocmMixedKVAttentionImpl(TurboQuantAttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs,
    ) -> None:
        if kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("ROCM_MIXED_KV requires an auto or BF16 KV dtype setting")
        if (
            alibi_slopes is not None
            or sliding_window is not None
            or logits_soft_cap is not None
            or attn_type != AttentionType.DECODER
            or kv_sharing_target_layer_name is not None
            or kwargs.get("sinks") is not None
        ):
            raise ValueError("ROCM_MIXED_KV supports standard causal full attention")
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            kv_cache_dtype="turboquant_4bit_nc",
            **kwargs,
        )
        from vllm.platforms.rocm import on_gfx1201

        self._gfx1201 = on_gfx1201()
        self._soa_store = False
        self._use_flydsl = False
        self.native_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        self.native_slot_by_block: torch.Tensor | None = None
        self.mixed_worker_state: MixedKVWorkerState | None = None
        config = get_current_vllm_config()
        self.mixed_config = config.attention_config.rocm_mixed_kv
        reserved_tile = self.mixed_config.restore_tile_tokens or 1024
        self.restore_tile_budget = config.scheduler_config.max_num_seqs * reserved_tile
        self.graph_enabled = (
            config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        )
        self.attention_workspace_budget = fused_workspace_bytes(
            config.scheduler_config.max_num_batched_tokens,
            self.num_heads,
            self.head_size,
            self.max_num_kv_splits,
        )
        self.adaptive_restore = (
            head_size == 128 and is_flash_attn_varlen_func_available()
        )
        if self.graph_enabled and self.adaptive_restore:
            self.attention_workspace_budget = max(
                self.attention_workspace_budget,
                graph_restore_workspace_bytes(
                    config.scheduler_config.max_num_batched_tokens,
                    config.scheduler_config.max_num_seqs,
                    reserved_tile,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_size,
                    self.max_num_kv_splits,
                    max_seq_len=self._max_model_len,
                ),
            )

    def _store_kv(self, key, value, kv_cache, slot_mapping, layer) -> None:
        inline_limit = 2048 if self.head_size == 128 else 64
        if key.shape[0] <= inline_limit and key.stride(-1) == value.stride(-1) == 1:
            triton_turboquant_store(
                key,
                value,
                kv_cache,
                slot_mapping,
                layer._tq_PiT,
                layer._tq_midpoints,
                mse_bits=4,
                key_packed_size=self.head_size // 2 + 2,
                value_quant_bits=4,
                inline_hadamard=True,
            )
            return
        super()._store_kv(key, value, kv_cache, slot_mapping, layer)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping) -> None:
        if kv_cache.numel() == 0 or slot_mapping.numel() == 0:
            return
        super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        if self.native_kv is not None:
            assert self.native_slot_by_block is not None
            n = slot_mapping.numel()
            write_native(
                key[:n].view(n, self.num_kv_heads, self.head_size),
                value[:n].view(n, self.num_kv_heads, self.head_size),
                self.native_kv,
                slot_mapping,
                self.native_slot_by_block,
            )

    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None
        if attn_metadata is None or attn_metadata.num_actual_tokens == 0:
            return output.zero_()
        md = attn_metadata
        n = md.num_actual_tokens
        q = query[:n].view(n, self.num_heads, self.head_size)
        self._ensure_on_device(layer, q.device)
        if isinstance(md, RocmMixedKVCaptureMetadata):
            # Capture a fixed consumer. Slot and block tables are updated in
            # place by the worker, including changes to native residency.
            self._fused(
                q,
                kv_cache.transpose(1, 2),
                output[:n].view_as(q),
                md.block_table,
                md.query_start_loc,
                md.seq_lens,
                self._max_model_len,
                layer,
                padded_decode=md.max_query_len == 1 and n == md.seq_lens.numel(),
            )
            return output

        q_starts = md.query_start_loc_cpu
        fresh = (
            q_starts is not None
            and md.seq_lens_cpu is not None
            and torch.equal(q_starts.diff(), md.seq_lens_cpu[: q_starts.numel() - 1])
        )
        if fresh:
            output[:n].view_as(q).copy_(
                self._prefill_attention(
                    q,
                    key[:n].view(n, self.num_kv_heads, self.head_size),
                    value[:n].view(n, self.num_kv_heads, self.head_size),
                    kv_cache.transpose(1, 2),
                    md,
                    layer._tq_Pi,
                    layer._tq_centroids,
                    layer._tq_PiT,
                    layer,
                )
            )
            return output

        mode = self.mixed_config.execution_mode
        if (
            mode == "adaptive"
            and md.max_query_len == 1
            and self.mixed_worker_state is not None
            and self.mixed_worker_state.all_native_decode
        ):
            assert self.native_kv is not None
            assert self.native_slot_by_block is not None
            native_decode(
                q,
                self.native_kv,
                self.native_slot_by_block,
                md.block_table,
                md.seq_lens,
                self.scale,
                self.max_num_kv_splits,
                output[:n].view_as(q),
            )
            return output

        cache = kv_cache.transpose(1, 2)
        out = output[:n].view_as(q)
        use_adaptive_restore = (
            mode == "adaptive"
            and self.adaptive_restore
            and md.max_query_len >= 128
            and md.max_seq_len >= 1024
            and (not self.graph_enabled or self._restore_fits_uncaptured(md))
        )
        if use_adaptive_restore:
            # Preserve the decode path in mixed decode/prefill steps.
            r, t = md.num_decodes, md.num_decode_tokens
            if r:
                self._fused(
                    q[:t],
                    cache,
                    out[:t],
                    md.block_table[:r],
                    md.query_start_loc[: r + 1],
                    md.seq_lens[:r],
                    md.max_seq_len,
                    layer,
                    decode_step=t == r and t >= 4,
                )
            self._restore(q[t:], cache, out[t:], md, layer, r, t)
        elif mode == "restore":
            self._restore(q, cache, out, md, layer, 0, 0)
        else:
            self._fused(
                q,
                cache,
                out,
                md.block_table,
                md.query_start_loc,
                md.seq_lens,
                md.max_seq_len,
                layer,
                decode_step=md.max_query_len == 1 and n == md.seq_lens.numel(),
            )
        return output

    def _fused(
        self,
        query,
        cache,
        out,
        block_table,
        query_offsets,
        seq_lens,
        max_seq_len,
        layer,
        *,
        decode_step: bool = False,
        padded_decode: bool = False,
    ) -> None:
        grouped_k4v4 = (
            self.head_size == 128
            and self.num_kv_groups in (4, 8)
            and (
                padded_decode
                or (
                    decode_step
                    and max_seq_len >= 2048
                    and (query.shape[0] >= 4 or max_seq_len >= 4096)
                )
            )
        )
        num_splits = self.max_num_kv_splits
        if (
            grouped_k4v4
            and padded_decode
            and query.shape[0] >= 64
            and self.num_kv_groups == 8
            and cache.shape[1] == 16
            and num_splits == 32
            and self._gfx1201
        ):
            # The padded batch size is fixed for this captured graph.
            num_splits = 16
        fused_attention(
            query,
            cache,
            self.native_kv,
            self.native_slot_by_block,
            block_table,
            query_offsets,
            seq_lens,
            layer._tq_PiT,
            layer._tq_centroids,
            self.scale,
            num_splits=num_splits,
            output=out,
            block_kv=4 if max_seq_len <= 1024 else 8,
            query_tile_tokens=FUSED_QUERY_TILE,
            uniform_decode=decode_step,
            padded_decode=padded_decode,
            grouped_k4v4=grouped_k4v4,
        )

    def _restore_fits_uncaptured(self, md: TurboQuantMetadata) -> bool:
        prefill_rows = md.seq_lens.numel() - md.num_decodes
        if (
            prefill_rows not in (1, 2)
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
        ):
            return False
        tile = self.mixed_config.restore_tile_tokens or 1024
        prefill_tokens = md.num_actual_tokens - md.num_decode_tokens
        metadata_bytes = RESTORE_PLAN_BYTES
        if prefill_rows > 1:
            metadata_bytes = restore_descriptor_bytes(
                prefill_rows, tile, prefill_tokens, md.max_seq_len
            )
            # The single-row worker tile remains resident during ragged restore.
            metadata_bytes += 4 * tile * self.num_kv_heads * self.head_size
        bytes_needed = (
            flash_restore_workspace_bytes(
                prefill_rows,
                tile,
                prefill_tokens,
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
            )
            + fused_workspace_bytes(
                md.num_decode_tokens,
                self.num_heads,
                self.head_size,
                self.max_num_kv_splits,
            )
            + metadata_bytes
        )
        return bytes_needed <= self.attention_workspace_budget

    def _restore(self, query, cache, out, md, layer, requests, tokens) -> None:
        tile = self.mixed_config.restore_tile_tokens or 1024
        args = (
            query,
            cache,
            self.native_kv,
            self.native_slot_by_block,
            md.block_table[requests:],
        )
        seq_lens = md.seq_lens[requests:]
        codec = (layer._tq_PiT, layer._tq_centroids, self.scale)
        if (
            md.query_start_loc_cpu is not None
            and md.seq_lens_cpu is not None
            and is_flash_attn_varlen_func_available()
        ):
            if (
                not self.graph_enabled
                and self.mixed_config.restore_tile_tokens is None
                and self.head_size == 128
                and md.max_seq_len > tile
                and 2 * seq_lens.numel() * tile <= self.restore_tile_budget
            ):
                # Tile buffers scale with the product of requests and tokens.
                tile *= 2
            if md.restore_tiles is None:
                query_offsets = md.query_start_loc_cpu[requests:] - tokens
                tiles = plan_restoration(
                    query_offsets.tolist(),
                    md.seq_lens_cpu[requests:].tolist(),
                    tile,
                    query.device,
                )
                # One request uses slice indices. At most 64 offset tensors
                # occupy this reservation at the allocator's 512-byte granularity.
                if (
                    self.graph_enabled
                    and seq_lens.numel() == 2
                    or (
                        seq_lens.numel() == 1
                        and tile >= 1024
                        and md.max_seq_len <= 16 * tile
                        and (
                            tokens == 0
                            or RESTORE_PLAN_BYTES
                            + fused_workspace_bytes(
                                tokens,
                                self.num_heads,
                                self.head_size,
                                self.max_num_kv_splits,
                            )
                            <= self.restore_tile_budget
                            * (48 * self.num_kv_heads * self.head_size + 32)
                        )
                    )
                ):
                    md.restore_tiles = tuple(tiles)
                    tiles = md.restore_tiles
            else:
                tiles = md.restore_tiles
            buffers = None
            if (
                self.graph_enabled
                and seq_lens.numel() == 1
                and is_workspace_manager_initialized()
            ):
                shape = (1, tile, self.num_kv_heads, self.head_size)
                keys, values = current_workspace_manager().get_simultaneous(
                    (shape, query.dtype), (shape, query.dtype)
                )
                buffers = (keys, values)
            out.copy_(
                flash_restored_attention(
                    *args,
                    seq_lens,
                    layer._tq_centroids,
                    self.scale,
                    tiles,
                    tile,
                    kv_workspace=buffers,
                )
            )
        else:
            out.copy_(
                restored_attention(
                    *args,
                    md.query_start_loc[requests:] - tokens,
                    seq_lens,
                    *codec,
                    max_seq_len=md.max_seq_len,
                    max_query_len=md.max_query_len,
                    tile_tokens=tile,
                )
            )
