# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-wide shared exact-LRU hot pool (PureLRU) for HiSparse."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Optional pluggable miss-filler callback signature:
#   miss_filler(miss_host_units_ptr, miss_dst_slots_ptr, num_to_copy_ptr,
#               layer_id, unit_bytes, stream_ptr) -> None
MissFiller = Callable[[int, int, int, int, int, int], None]


def _get_ext():
    try:
        from vllm import _hisparse_shared_lru_C as ext
    except ImportError as exc:
        raise RuntimeError(
            "HiSparse shared_hot_pool requires the compiled "
            "vllm._hisparse_shared_lru_C CUDA extension (csrc/hisparse_shared_lru.cu)."
        ) from exc
    return ext


@dataclass(frozen=True, slots=True)
class SharedPoolLayerBinding:
    layer_id: int
    layer_shared_base_unit: int


class HiSparseSharedLRUPool:
    """Single GPU-wide exact-LRU hot pool shared across all requests and layers.

    Backed by the MIT-licensed MFlashKV PureLRU cooperative CUDA kernel.
    Each slot holds one residency unit (e.g., 4 contiguous tokens = 4 KiB in
    FP8 for Qwen4 QSA). Keys encode `(layer_id, host_unit_id)` so all sparse
    layers and active requests dynamically share HBM capacity without static
    per-request / per-layer partitioning.
    """

    def __init__(
        self,
        *,
        shared_hot_slab: torch.Tensor,
        num_layers: int,
        num_host_units: int,
        max_batch_keys: int,
        unit_bytes: int,
        miss_filler: MissFiller | None = None,
        use_copy_engine_prefetch: bool = True,
    ) -> None:
        if shared_hot_slab.ndim != 2 or not shared_hot_slab.is_cuda:
            raise ValueError(
                "shared_hot_slab must be a 2D CUDA tensor [num_slots, unit_width]"
            )
        num_slots = int(shared_hot_slab.shape[0])
        if max_batch_keys > num_slots:
            raise ValueError(
                f"HiSparse shared_hot_pool has {num_slots} unit slots, which is "
                f"smaller than the worst-case single-layer decode batch "
                f"({max_batch_keys} units). Increase shared_hot_pool_gib or "
                f"reduce max_num_seqs / device_buffer_size."
            )
        num_keys = num_layers * num_host_units
        self._ext = _get_ext()
        self.shared_hot_slab = shared_hot_slab
        self.num_layers = num_layers
        self.num_host_units = num_host_units
        self.num_slots = num_slots
        self.max_batch_keys = max_batch_keys
        self.unit_bytes = unit_bytes
        self.miss_filler = miss_filler
        self.use_copy_engine_prefetch = use_copy_engine_prefetch
        self._handle: int = self._ext.create_pool(num_keys, num_slots, max_batch_keys)
        self._layer_bindings: dict[int, SharedPoolLayerBinding] = {}
        # Single pool-owned copy stream serializes async lookahead prefetches
        # and critical-path resolves across all layers without racing on
        # PureLRU or scratch buffers.
        self.copy_stream = torch.Stream(device=shared_hot_slab.device)
        # [prefetch_hits, prefetch_misses] accumulated off the critical path.
        self.prefetch_stats = torch.zeros(
            2, dtype=torch.int64, device=shared_hot_slab.device
        )
        logger.info(
            "HiSparse shared PureLRU hot pool initialized: %d layers, %d host "
            "units/layer (%d keys), %d shared slots (%.2f MiB HBM, %d B/unit).",
            num_layers,
            num_host_units,
            num_keys,
            num_slots,
            num_slots * unit_bytes / (1024**2),
            unit_bytes,
        )

    def register_layer(
        self, layer_id: int, layer_shared_base_unit: int
    ) -> SharedPoolLayerBinding:
        if not (0 <= layer_id < self.num_layers):
            raise ValueError(
                f"layer_id {layer_id} out of range [0, {self.num_layers})"
            )
        binding = SharedPoolLayerBinding(
            layer_id=layer_id,
            layer_shared_base_unit=layer_shared_base_unit,
        )
        self._layer_bindings[layer_id] = binding
        return binding

    def wait_pending_miss_filler(self) -> None:
        """Ensure any background async miss filler has finished queueing."""
        if self.miss_filler is not None and hasattr(self.miss_filler, "wait_pending"):
            self.miss_filler.wait_pending()

    def resolve_and_gather(
        self,
        *,
        binding: SharedPoolLayerBinding,
        host_cache: torch.Tensor,
        logical_units: torch.Tensor,
        req_id_per_token: torch.Tensor,
        req_state_indices: torch.Tensor,
        host_block_table: torch.Tensor,
        device_block_table: torch.Tensor | None,
        num_valid_rows: torch.Tensor | None,
        out_physical_units: torch.Tensor,
        valid_counts: torch.Tensor | None,
        swap_stats: torch.Tensor | None,
        host_block_units: int,
        dev_block_units: int,
        dev_attn_block_stride: int,
    ) -> None:
        self.wait_pending_miss_filler()
        use_custom_filler = self.miss_filler is not None
        self._ext.resolve_and_gather(
            self._handle,
            host_cache,
            self.shared_hot_slab,
            logical_units,
            req_id_per_token,
            req_state_indices,
            host_block_table,
            device_block_table,
            num_valid_rows,
            out_physical_units,
            valid_counts,
            swap_stats,
            binding.layer_id,
            self.num_host_units,
            host_block_units,
            dev_block_units,
            dev_attn_block_stride,
            binding.layer_shared_base_unit,
            use_custom_filler,
        )
        if use_custom_filler:
            assert self.miss_filler is not None
            miss_host_ptr, miss_dst_ptr, num_copy_ptr = self._ext.get_miss_buffers(
                self._handle
            )
            stream_ptr = int(torch.accelerator.current_stream().native_handle)
            self.miss_filler(
                miss_host_ptr,
                miss_dst_ptr,
                num_copy_ptr,
                binding.layer_id,
                self.unit_bytes,
                stream_ptr,
            )

    def prefetch_and_gather(
        self,
        *,
        binding: SharedPoolLayerBinding,
        host_cache: torch.Tensor,
        logical_units: torch.Tensor,
        req_id_per_token: torch.Tensor,
        req_state_indices: torch.Tensor,
        host_block_table: torch.Tensor,
        device_block_table: torch.Tensor | None,
        num_valid_rows: torch.Tensor | None,
        host_block_units: int,
        dev_block_units: int,
        dev_attn_block_stride: int,
    ) -> None:
        """Asynchronously warm predicted units into the shared PureLRU slab.

        When `use_copy_engine_prefetch=True` and no external `miss_filler` is
        configured, runs PureLRU + miss compaction on the caller stream (~12 us)
        and offloads H2D data movement to the GPU hardware Copy Engine (0% SM
        contention with concurrent GDN + MoE GEMMs).
        """
        self.wait_pending_miss_filler()
        use_custom_filler = self.miss_filler is not None
        if not use_custom_filler and self.use_copy_engine_prefetch:
            self._ext.prefetch_copy_engine(
                self._handle,
                host_cache,
                self.shared_hot_slab,
                logical_units,
                req_id_per_token,
                req_state_indices,
                host_block_table,
                device_block_table,
                num_valid_rows,
                self.prefetch_stats,
                binding.layer_id,
                self.num_host_units,
                host_block_units,
                dev_block_units,
                dev_attn_block_stride,
                binding.layer_shared_base_unit,
            )
            return
        self._ext.resolve_and_gather(
            self._handle,
            host_cache,
            self.shared_hot_slab,
            logical_units,
            req_id_per_token,
            req_state_indices,
            host_block_table,
            device_block_table,
            num_valid_rows,
            None,
            None,
            self.prefetch_stats,
            binding.layer_id,
            self.num_host_units,
            host_block_units,
            dev_block_units,
            dev_attn_block_stride,
            binding.layer_shared_base_unit,
            use_custom_filler,
        )
        if use_custom_filler:
            assert self.miss_filler is not None
            if hasattr(self.miss_filler, "submit_async"):
                self.miss_filler.submit_async(binding.layer_id)
            else:
                miss_host_ptr, miss_dst_ptr, num_copy_ptr = self._ext.get_miss_buffers(
                    self._handle
                )
                stream_ptr = int(torch.accelerator.current_stream().native_handle)
                self.miss_filler(
                    miss_host_ptr,
                    miss_dst_ptr,
                    num_copy_ptr,
                    binding.layer_id,
                    self.unit_bytes,
                    stream_ptr,
                )

    def get_miss_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return zero-copy CUDA views `(miss_host_units, miss_dst_slots, num_copy)`."""
        return self._ext.get_miss_tensors(self._handle)

    def wait_copy_engine(self) -> None:
        """Wait on the current CUDA stream for any in-flight Copy Engine DMA."""
        if self._handle:
            self._ext.wait_copy_engine(self._handle)

    def scatter_staged_units(
        self,
        staging_units: torch.Tensor,
        *,
        async_prefetch: bool = False,
        num_units: int = -1,
    ) -> None:
        """Scatter externally staged miss units into their assigned HBM slots."""
        self._ext.scatter_staged_units(
            self._handle,
            staging_units,
            self.shared_hot_slab,
            async_prefetch,
            num_units,
        )

    def mark_dirty(self, written_units: torch.Tensor) -> None:
        if written_units.numel() == 0:
            return
        self._ext.mark_dirty(
            self._handle,
            written_units,
            self.num_layers,
            self.num_host_units,
        )

    def reset(self) -> None:
        self.wait_pending_miss_filler()
        if self._handle:
            self._ext.reset_pool(self._handle)
            self.prefetch_stats.zero_()

    def close(self) -> None:
        if self.miss_filler is not None and hasattr(self.miss_filler, "close"):
            with contextlib.suppress(Exception):
                self.miss_filler.close()
        if getattr(self, "_handle", 0):
            self._ext.destroy_pool(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
