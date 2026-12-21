# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product as iprod
from typing import Any

import numpy as np
import torch

from vllm.config import CacheConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.mamba.mamba_mixer2 import share_replayssm_ring_trackers
from vllm.model_executor.layers.utils import warmup_rocm_skinny_gemm_workspaces
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_utils import MemorySnapshot, format_gib
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    UniformTypeKVCacheSpecs,
    create_kv_cache_views,
)
from vllm.v1.worker.block_table import get_block_table_width

logger = init_logger(__name__)


def raise_if_nan_logits(num_nans_in_logits: Mapping[str, int]) -> None:
    if not any(num_nans_in_logits.values()):
        return

    corrupted_requests = {
        req_id: num_nans
        for req_id, num_nans in num_nans_in_logits.items()
        if num_nans > 0
    }
    raise RuntimeError(f"NaNs detected in logits: {corrupted_requests}")


@triton.jit
def _kernel_slots_kernel(src, dst, n, block_size, shift, BLOCK: tl.constexpr):
    """``dst = src + src // block_size * shift`` over contiguous 1-D slots;
    negative (padded) slots stay."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    slot = tl.load(src + offs, mask=mask)
    mapped = tl.where(slot < 0, slot, slot + slot // block_size * shift)
    tl.store(dst + offs, mapped, mask=mask)


@triton.jit
def _zero_kv_blocks_kernel(
    seg_addrs_ptr,
    seg_block_strides_ptr,
    seg_page_sizes_ptr,
    block_ids_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """Zero KV cache blocks across all segments in a single launch.

    Each segment is a contiguous region of one block's data.  Layer-compact
    layouts have one segment per layer buffer; dimensions physically outside
    the block dim (separate head groups under LHBNC) and virtual block splits
    each get their own segment.

    Segments may have different block strides and page sizes (e.g. packed
    KV views or models with multiple KV cache groups like MLA + DSA
    indexer). Each segment's block stride determines where a logical block
    begins, while its page size determines how many elements are cleared.

    seg_addrs_ptr holds absolute byte addresses (int64) for each segment,
    allowing segments to live in different CUDA allocations.

    Programs are mapped directly onto a 3-D grid as
    (block_index, seg_index, chunk_index).
    """
    block_index = tl.program_id(0)
    seg_index = tl.program_id(1)
    chunk_index = tl.program_id(2)
    block_stride_el = tl.load(seg_block_strides_ptr + seg_index)
    page_size_el = tl.load(seg_page_sizes_ptr + seg_index)
    chunk_offset = chunk_index.to(tl.int64) * BLOCK_SIZE
    if chunk_offset >= page_size_el:
        return
    block_id = tl.load(block_ids_ptr + block_index)
    seg_addr = tl.load(seg_addrs_ptr + seg_index)
    ptr = tl.cast(seg_addr, tl.pointer_type(tl.int32))
    block_offset = block_id.to(tl.int64) * block_stride_el.to(tl.int64)
    cols = chunk_offset + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    tl.store(
        ptr + block_offset + cols,
        tl.zeros([BLOCK_SIZE], dtype=tl.int32),
        mask=cols < page_size_el,
    )


class KVBlockZeroer:
    """Manages efficient zeroing of KV cache blocks via a Triton kernel.

    Construct once after KV caches are allocated to precompute segment
    addresses, then call :meth:`zero_block_ids` each step to zero
    newly-allocated blocks.
    """

    def __init__(
        self,
        device: torch.device,
        attn_groups_iter: Iterable["AttentionGroup"],
        kernel_block_sizes: list[int],
        static_forward_context: dict[str, Any],
        num_blocks: int,
        runner_only_attn_layers: set[str] | None = None,
    ) -> None:
        """Precompute the absolute-address table for the Triton zeroing kernel.

        Each entry is the absolute byte address of a segment start on the
        GPU, so segments in different CUDA allocations work correctly.

        Per-layer views are standardized ``[B, H, N, C]`` with blocks at dim 0; dims
        physically outside B (separate head groups under LHBNC) each get their own
        segment. A segment's page spans everything inside its block, so under BHLNC it
        also covers the block's other layers -- safe, since block IDs are global pool
        indices and a newly allocated block owns its whole tile.

        Block IDs from the scheduler reference logical blocks whose size
        may differ from the kernel block size (virtual block splitting).
        Each virtual block is represented as an independent segment so its
        physical block stride and zeroed page span remain independent.

        Only AttentionSpec layers are processed; Mamba layers are skipped.
        """
        self.device = device
        self._meta: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int] | None
        ) = None

        if runner_only_attn_layers is None:
            runner_only_attn_layers = set()
        # Overlaid layers (packed layouts) share a base address but may have
        # different page sizes; keep the widest span per address so newly
        # allocated blocks are fully zeroed for every overlaying group.
        seen_ptrs: dict[int, int] = {}
        seg_addrs: list[int] = []
        seg_block_strides: list[int] = []
        seg_page_sizes: list[int] = []

        for group in attn_groups_iter:
            spec = group.kv_cache_spec
            if not isinstance(spec, AttentionSpec):
                continue
            if group.kv_cache_group_id >= len(kernel_block_sizes):
                continue
            kernel_bs = kernel_block_sizes[group.kv_cache_group_id]
            assert spec.block_size % kernel_bs == 0
            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                kv = static_forward_context[layer_name].kv_cache
                if not isinstance(kv, torch.Tensor):
                    continue
                if group.kernel_block_stride:
                    # Bound views address kernel blocks; zero by manager block.
                    kv = group.map_kv_cache_to_manager_blocks(kv, num_blocks)
                if kv.device.type != self.device.type:
                    continue
                dp = kv.data_ptr()

                assert kv.shape[0] % num_blocks == 0, (
                    f"{layer_name}: {kv.shape[0]} kernel blocks is not a "
                    f"multiple of {num_blocks} logical blocks"
                )
                ratio = kv.shape[0] // num_blocks

                el = kv.element_size()
                block_stride_bytes = kv.stride(0) * el
                assert block_stride_bytes % 4 == 0
                assert kv.shape[0] % ratio == 0
                outer_dims = [
                    d
                    for d in range(1, kv.ndim)
                    if kv.stride(d) * el > block_stride_bytes
                ]
                outer_strides = [kv.stride(d) * el for d in outer_dims]
                inner_dims = [d for d in range(1, kv.ndim) if d not in outer_dims]
                kernel_page_bytes = el + sum(
                    (kv.shape[d] - 1) * kv.stride(d) * el for d in inner_dims
                )
                assert kernel_page_bytes % 4 == 0
                logical_block_stride_bytes = block_stride_bytes * ratio
                for outer in iprod(*(range(kv.shape[d]) for d in outer_dims)):
                    off_bytes = sum(i * s for i, s in zip(outer, outer_strides))
                    assert (dp + off_bytes) % 4 == 0
                    for virtual_index in range(ratio):
                        addr = dp + off_bytes + virtual_index * block_stride_bytes
                        if (idx := seen_ptrs.get(addr)) is not None:
                            assert (
                                seg_block_strides[idx]
                                == logical_block_stride_bytes // 4
                            )
                            seg_page_sizes[idx] = max(
                                seg_page_sizes[idx], kernel_page_bytes // 4
                            )
                            continue
                        seen_ptrs[addr] = len(seg_addrs)
                        seg_addrs.append(addr)
                        seg_block_strides.append(logical_block_stride_bytes // 4)
                        seg_page_sizes.append(kernel_page_bytes // 4)

        if not seg_addrs:
            self._meta = None
            return

        max_page_size_el = max(seg_page_sizes)
        blk_size = min(1 << (max_page_size_el - 1).bit_length(), 1024)
        self._meta = (
            torch.tensor(seg_addrs, dtype=torch.uint64, device=self.device),
            torch.tensor(seg_block_strides, dtype=torch.int64, device=self.device),
            torch.tensor(seg_page_sizes, dtype=torch.int64, device=self.device),
            (max_page_size_el + blk_size - 1) // blk_size,
            blk_size,
            len(seg_addrs),
        )

    def zero_block_ids(self, block_ids: list[int]) -> None:
        """Zero the KV cache memory for the given block IDs."""
        if not block_ids or self._meta is None:
            return
        (
            seg_addrs,
            seg_block_strides,
            seg_page_sizes,
            max_chunks,
            blk_size,
            n_segs,
        ) = self._meta
        n_blocks = len(block_ids)
        idx = async_tensor_h2d(block_ids, device=self.device, dtype=torch.int64)
        grid = (n_blocks, n_segs, max_chunks)
        _zero_kv_blocks_kernel[grid](
            seg_addrs,
            seg_block_strides,
            seg_page_sizes,
            idx,
            BLOCK_SIZE=blk_size,
        )

    def warmup(self, num_kv_blocks: int) -> None:
        """JIT-compile the zeroing kernel before the first real request."""
        if num_kv_blocks > 0:
            self.zero_block_ids([0])


@dataclass(eq=False)
class AttentionGroup:
    backend: type[AttentionBackend]
    layer_names: list[str]
    kv_cache_spec: KVCacheSpec
    kv_cache_group_id: int
    # Set when the backend needs blocks smaller than the KV cache manager's: its
    # block tables and KV cache views then address kernel blocks, kernel block j
    # of block b being b * kernel_block_stride + j. The stride is set when a
    # packed KV cache is bound (other layers' pages sit between its blocks);
    # otherwise it stays 0 and the kernel blocks per block are used.
    kernel_block_size: int | None = None
    kernel_block_stride: int = 0
    # Persistent per ubatch: CUDA graphs capture the mapped block table.
    kernel_block_table: torch.Tensor | None = None
    kernel_block_offsets: torch.Tensor | None = None
    # Set by runners that also map token caches' slot mappings to kernel blocks
    # (map_to_kernel_slot_mapping), which lets packed token caches split.
    maps_slot_mapping: bool = False
    kernel_slot_mapping: torch.Tensor | None = None
    # Set while a model state's own kernel has already mapped this step's block
    # table into kernel_block_table: map_to_kernel_block_table then only returns it.
    # Such a kernel may write only the entries the real rows' blocks reach (the
    # Kimi K3 step prep does): the rest of each row and the padded rows keep stale
    # values, so while this is set nothing may read kernel block table entries past
    # a real row's blocks or in padded rows (attention kernels read only the blocks
    # of each row's sequence length).
    kernel_block_table_prestaged: bool = False
    # When ubatching is enabled we will have a metadata builder for each ubatch
    # so that if they use internal persistent buffers for cudagraphs, and they
    # won't have to worry about conflicting with the other ubatches.
    metadata_builders: list[AttentionMetadataBuilder] = field(
        default_factory=lambda: []
    )

    def create_metadata_builders(
        self,
        vllm_config,
        device,
        kernel_block_size: int | None = None,
        num_metadata_builders: int = 1,
    ):
        spec = self.kv_cache_spec
        if kernel_block_size is not None and isinstance(spec, AttentionSpec):
            # A backend in a packed KV cache group may need smaller blocks than
            # the group is split into.
            kernel_block_size = select_common_block_size(
                kernel_block_size, [self.backend], [spec]
            )
            if kernel_block_size != spec.block_size:
                self.kernel_block_size = kernel_block_size
        if kernel_block_size is None:
            kv_cache_spec_builder = self.kv_cache_spec
        else:
            kv_cache_spec_builder = self.kv_cache_spec.copy_with_new_block_size(
                kernel_block_size
            )
        builder_cls = self.backend.get_builder_cls()
        builder_kwargs = {}
        if builder_cls.requires_block_table_width or self.kernel_block_size is not None:
            max_num_blocks = self.kv_cache_spec.max_num_blocks_per_req(
                vllm_config, vllm_config.model_config.max_model_len
            )
            width = get_block_table_width(max_num_blocks, self.kv_cache_spec.block_size)
            if kernel_block_size is not None:
                width *= self.kv_cache_spec.block_size // kernel_block_size
            if builder_cls.requires_block_table_width:
                builder_kwargs["block_table_width"] = width
        if self.kernel_block_size is not None:
            self.kernel_block_table = torch.zeros(
                num_metadata_builders,
                vllm_config.scheduler_config.max_num_seqs,
                width,
                dtype=torch.int32,
                device=device,
            )
            self.kernel_block_offsets = torch.arange(
                spec.block_size // self.kernel_block_size,
                dtype=torch.int32,
                device=device,
            )
            if self.maps_slot_mapping and spec.tokens_per_state <= 1:
                self.kernel_slot_mapping = torch.zeros(
                    num_metadata_builders,
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    dtype=torch.int64,
                    device=device,
                )
        self.metadata_builders = [
            builder_cls(
                kv_cache_spec_builder,
                self.layer_names,
                vllm_config,
                device,
                **builder_kwargs,
            )
            for _ in range(num_metadata_builders)
        ]

    def build_metadata(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        ubatch_idx: int = 0,
        common_prefix_len: int = 0,
        **kwargs,
    ) -> Any:
        return self.get_metadata_builder(ubatch_idx).build(
            common_prefix_len,
            self._with_kernel_block_table(common_attn_metadata, ubatch_idx),
            **kwargs,
        )

    def build_metadata_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata, ubatch_idx: int = 0
    ) -> Any:
        return self.get_metadata_builder(ubatch_idx).build_for_cudagraph_capture(
            self._with_kernel_block_table(common_attn_metadata, ubatch_idx)
        )

    def build_metadata_for_drafting(
        self, common_attn_metadata: CommonAttentionMetadata, draft_index: int
    ) -> Any:
        return self.get_metadata_builder().build_for_drafting(
            self._with_kernel_block_table(common_attn_metadata), draft_index
        )

    def _with_kernel_block_table(
        self, common_attn_metadata: CommonAttentionMetadata, ubatch_idx: int = 0
    ) -> CommonAttentionMetadata:
        if self.kernel_block_size is None:
            return common_attn_metadata
        return replace(
            common_attn_metadata,
            block_table_tensor=self.map_to_kernel_block_table(
                common_attn_metadata.block_table_tensor, ubatch_idx
            ),
            slot_mapping=self.map_to_kernel_slot_mapping(
                common_attn_metadata.slot_mapping, ubatch_idx
            ),
        )

    def map_to_kernel_block_table(
        self, block_table: torch.Tensor, ubatch_idx: int = 0
    ) -> torch.Tensor:
        if self.kernel_block_size is None:
            return block_table
        assert self.kernel_block_table is not None
        blocks_per_kv_block = self.kv_cache_spec.block_size // self.kernel_block_size
        rows, cols = block_table.shape
        out = self.kernel_block_table[ubatch_idx, :rows, : cols * blocks_per_kv_block]
        if self.kernel_block_table_prestaged:
            return out
        torch.add(
            self.kernel_block_offsets,
            block_table.unsqueeze(-1),
            alpha=self.kernel_block_stride or blocks_per_kv_block,
            out=out.unflatten(1, (cols, -1)),
        )
        return out

    def map_to_kernel_slot_mapping(
        self,
        slot_mapping: torch.Tensor,
        ubatch_idx: int = 0,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """A token cache's slots in the kernel blocks of a packed cache: offset
        ``t`` of block ``b`` moves to ``b * kernel_block_stride * kernel_block_size
        + t``. Padded (negative) slots stay. Written into ``out`` or this group's
        persistent per-ubatch buffer."""
        if not self.kernel_block_stride or self.kernel_slot_mapping is None:
            return slot_mapping
        assert self.kernel_block_size is not None
        block_size = self.kv_cache_spec.block_size
        shift = self.kernel_block_stride * self.kernel_block_size - block_size
        if out is None:
            out = self.kernel_slot_mapping[ubatch_idx, : slot_mapping.shape[0]]
        if slot_mapping.is_cuda:
            # One launch instead of the five ops below: this runs per packed
            # group on every forward, the drafter's included.
            n = slot_mapping.numel()
            grid = (triton.cdiv(n, 1024),)
            _kernel_slots_kernel[grid](
                slot_mapping, out, n, block_size, shift, BLOCK=1024
            )
            return out
        torch.floor_divide(slot_mapping, block_size, out=out)
        out.mul_(shift).add_(slot_mapping)
        return torch.where(slot_mapping < 0, slot_mapping, out, out=out)

    def map_kv_cache_to_kernel_blocks(self, kv_cache: torch.Tensor) -> torch.Tensor:
        """Views a packed cache in manager blocks as kernel blocks."""
        assert self.kernel_block_size is not None
        spec = self.kv_cache_spec
        kernel_rows = spec.get_num_kernel_states(self.kernel_block_size)
        if kv_cache.shape[-2] == kernel_rows:
            return kv_cache
        # Token caches are written through manager-block slot mappings, so only
        # caches written from their block table (compressed ones, or as their
        # backend declares) or whose slot mappings are mapped too
        # (maps_slot_mapping) can be mapped.
        if (
            (
                spec.tokens_per_state <= 1
                and not self.backend.writes_kv_cache_from_block_table()
                and not self.maps_slot_mapping
            )
            or kv_cache.shape[1] != 1
            or kv_cache.stride(0) % (kernel_rows * kv_cache.stride(-2))
        ):
            raise ValueError(
                f"{self.backend.get_name()} needs {self.kernel_block_size}-token "
                f"kernel blocks, which packed {spec.block_size}-token KV cache "
                f"blocks cannot be split into. Reduce --block-size to "
                f"{self.kernel_block_size} or set VLLM_KV_CACHE_LAYOUT to a "
                "layer-compact layout (e.g. LBNHC)."
            )
        # Kernel block j of block b is b * kernel_block_stride + j. The view
        # spans the other layers' pages between blocks (never addressing them),
        # which ``view`` cannot express.
        page_stride = kernel_rows * kv_cache.stride(-2)
        self.kernel_block_stride = kv_cache.stride(0) // page_stride
        num_pages = (kv_cache.shape[0] - 1) * self.kernel_block_stride + (
            kv_cache.shape[-2] // kernel_rows
        )
        return kv_cache.as_strided(
            (num_pages, *kv_cache.shape[1:-2], kernel_rows, kv_cache.shape[-1]),
            (page_stride, *kv_cache.stride()[1:]),
        )

    def map_kv_cache_to_manager_blocks(
        self, kv_cache: torch.Tensor, num_blocks: int
    ) -> torch.Tensor:
        """Views a packed cache in kernel blocks as manager blocks."""
        assert self.kernel_block_stride
        spec = self.kv_cache_spec
        rows = spec.get_num_kernel_states(spec.block_size)
        return kv_cache.as_strided(
            (num_blocks, *kv_cache.shape[1:-2], rows, kv_cache.shape[-1]),
            (kv_cache.stride(0) * self.kernel_block_stride, *kv_cache.stride()[1:]),
        )

    def get_metadata_builder(self, ubatch_id: int = 0) -> AttentionMetadataBuilder:
        assert len(self.metadata_builders) > ubatch_id
        return self.metadata_builders[ubatch_id]

    @property
    def supports_draft_decode_metadata_update(self) -> bool:
        return self.get_metadata_builder().supports_draft_decode_metadata_update

    def update_draft_decode_metadata(
        self,
        attn_metadata: Mapping[str, Any],
    ) -> None:
        metadata = attn_metadata[self.layer_names[0]]
        self.get_metadata_builder().update_draft_decode_metadata(metadata)


def map_kv_caches_to_kernel_blocks(
    kv_caches: dict[str, torch.Tensor], attn_groups: Iterable[AttentionGroup]
) -> dict[str, torch.Tensor]:
    """The views to bind to layers. The manager views in ``kv_caches`` stay for
    KV connectors."""
    mapped = dict(kv_caches)
    for group in attn_groups:
        if group.kernel_block_size is not None:
            mapped.update(
                (name, group.map_kv_cache_to_kernel_blocks(kv_caches[name]))
                for name in group.layer_names
                if name in kv_caches
            )
    return mapped


def customize_attention_spec(
    backend: type[AttentionBackend], spec: AttentionSpec
) -> AttentionSpec:
    """The backend's spec. Blocks larger than every kernel block size a backend
    takes are split into kernel blocks, which packed blocks must keep whole."""
    spec = backend.customize_spec(spec)
    sizes = backend.get_supported_kernel_block_sizes(spec)
    fixed_sizes = [s for s in sizes if isinstance(s, int)]
    if spec.block_stride_alignment is None and sizes and fixed_sizes == sizes:
        spec = replace(spec, block_stride_alignment=MultipleOf(max(fixed_sizes)))
    return spec


def _block_size_is_supported(
    backends: list[type[AttentionBackend]],
    block_size: int,
    specs: Sequence[KVCacheSpec | None],
) -> bool:
    """Check if the block size is supported by all backends.

    An exact ``int`` declaration must match exactly; a ``MultipleOf``
    declaration accepts any multiple of its base.
    """
    for backend, spec in zip(backends, specs, strict=True):
        is_supported = False
        for supported_size in backend.get_supported_kernel_block_sizes(spec):
            if isinstance(supported_size, int):
                if block_size == supported_size:
                    is_supported = True
            elif isinstance(supported_size, MultipleOf):
                if block_size % supported_size.base == 0:
                    is_supported = True
            else:
                raise ValueError(f"Unknown supported size: {supported_size}")
        if not is_supported:
            return False
    return True


def select_common_block_size(
    kv_manager_block_size: int,
    backends: list[type[AttentionBackend]],
    kv_cache_specs: Sequence[KVCacheSpec | None] | None = None,
) -> int:
    """Select a block size that is supported by all backends and is a factor of
    kv_manager_block_size.

    If kv_manager_block_size is supported by all backends, return it directly.
    Otherwise, return the max supported size.

    Args:
        kv_manager_block_size: Block size of KV cache.
        backends: List of attention backend classes.
        kv_cache_specs: Per-backend cache specs for spec-specific constraints.

    Returns:
        The selected block size.

    Raises:
        ValueError: If no valid block size found.

    """
    specs = kv_cache_specs or [None] * len(backends)
    if _block_size_is_supported(backends, kv_manager_block_size, specs):
        return kv_manager_block_size

    # MultipleOf constraints also accept the manager size if they accept a divisor.
    # Any remaining candidate must therefore be an explicit size from a backend.
    candidates = {
        size
        for backend, spec in zip(backends, specs, strict=True)
        for size in backend.get_supported_kernel_block_sizes(spec)
        if isinstance(size, int) and kv_manager_block_size % size == 0
    }

    for size in sorted(candidates, reverse=True):
        if _block_size_is_supported(backends, size, specs):
            return size
    raise ValueError(
        f"No common block size for {kv_manager_block_size} ("
        + "; ".join(
            f"{b.get_name()}: {b.get_supported_kernel_block_sizes(s)}"
            for b, s in zip(backends, specs, strict=True)
        )
        + ")."
    )


def allocate_kv_cache(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: KVCacheLayout,
    kernel_block_sizes: list[int] | None = None,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Allocate the KV cache and view it as ``[B, H, N, C]`` per layer.

    Every KVCacheTensor places its layers in the same backing allocation: layer ``l`` of
    block ``b`` starts at ``offset + l * layer_stride + b * block_stride``. Cache
    groups overlay each other, so tensors may address the same bytes.

    allocate replaces the default zeroed backing allocation: it takes the
    size in bytes and returns a one-byte-per-element tensor.
    """
    if not kv_cache_config.kv_cache_tensors:
        return {}

    sizes = {tensor.size for tensor in kv_cache_config.kv_cache_tensors}
    assert len(sizes) == 1, "KV cache tensors must share one backing allocation."
    raw_size = sizes.pop()
    if allocate is not None:
        buf = allocate(raw_size)
    else:
        buf = _allocate_kv_cache_buffer(raw_size, device)

    kv_caches: dict[str, torch.Tensor] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        group_id, spec = layer_spec_for_tensor(kv_cache_config, tensor)
        if not spec.has_layer_views:
            kv_caches.update((name, buf) for name in tensor.layers)
            continue

        views = create_kv_cache_views(
            buf,
            spec,
            kv_cache_config.num_blocks_of(tensor),
            layout,
            tensor,
            kernel_block_size=layer_kernel_block_size(group_id, kernel_block_sizes),
        )
        kv_caches.update(zip(tensor.layers, views))
    return kv_caches


def layer_spec_for_tensor(
    kv_cache_config: KVCacheConfig, tensor: KVCacheTensor
) -> tuple[int, KVCacheSpec]:
    """Cache group index and per-layer spec of the layers tensor places."""
    layer_name = tensor.layers[0]
    group_id, group = next(
        (group_id, group)
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if layer_name in group.layer_names
    )
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.kv_cache_specs[layer_name]
    return group_id, spec


def layer_kernel_block_size(
    group_id: int, kernel_block_sizes: list[int] | None
) -> int | None:
    """Kernel block size to view the group's pages with, if it differs."""
    kernel_block_size = None
    if kernel_block_sizes is not None and group_id < len(kernel_block_sizes):
        kernel_block_size = kernel_block_sizes[group_id]
    return kernel_block_size


def _allocate_kv_cache_buffer(raw_size: int, device: torch.device) -> torch.Tensor:
    # wvSplitKrc's process-lifetime static workspaces (csrc/rocm/skinny_gemms.cu)
    # are created lazily on the first qualifying GEMM. Force that now, before
    # the giant backing allocation below: if one landed in this segment's
    # rounding tail it would pin the whole segment at engine shutdown.
    if current_platform.is_rocm():
        warmup_rocm_skinny_gemm_workspaces(device)
        # Pad to the page granularity MoRIIO needs to register the shared
        # backing as a single RDMA memory region. Other platforms keep the
        # exact-size allocation (see #53974), so anything reading
        # storage.nbytes() has to tolerate the tail on ROCm alone.
        page_size = 4096
        buf_size = ((raw_size + page_size - 1) // page_size) * page_size
    else:
        buf_size = raw_size
    return torch.zeros(buf_size, dtype=torch.int8, device=device)


def prepare_kernel_block_sizes(
    kv_cache_config: KVCacheConfig, attn_groups: list[list[AttentionGroup]]
) -> list[int]:
    """Generate kernel_block_sizes that matches each block_size.

    For attention backends that support virtual block splitting,
    use the supported block sizes from the backend.
    For other backends (like Mamba), use the same block size (no splitting).

    Args:
        kv_cache_config: The KV cache configuration.
        attn_groups: Attention groups indexed by KV cache group id.

    Returns:
        List of kernel block sizes for each cache group.

    """
    kernel_block_sizes = []
    for kv_cache_gid, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
        kv_cache_spec = kv_cache_group.kv_cache_spec
        if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
            # All layers in the UniformTypeKVCacheSpecs have the same type,
            # pick an arbitrary one to dispatch.
            kv_cache_spec = next(iter(kv_cache_spec.kv_cache_specs.values()))
        if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
            continue
        if not kv_cache_spec.has_layer_views:
            kernel_block_sizes.append(kv_cache_spec.block_size)
        elif isinstance(kv_cache_spec, AttentionSpec):
            # This is an attention backend that supports virtual block splitting.
            kv_manager_block_size = kv_cache_group.kv_cache_spec.block_size
            group_backends = [g.backend for g in attn_groups[kv_cache_gid]]
            group_specs = [g.kv_cache_spec for g in attn_groups[kv_cache_gid]]
            # Block-outermost packing puts other layers' pages between the
            # blocks, so they are never split group-wide.
            selected_kernel_size = (
                kv_manager_block_size
                if any(
                    t.block_stride > t.layer_stride
                    for t in kv_cache_config.kv_cache_tensors
                    if not set(t.layers).isdisjoint(kv_cache_group.layer_names)
                )
                else select_common_block_size(
                    kv_manager_block_size, group_backends, group_specs
                )
            )
            kernel_block_sizes.append(selected_kernel_size)
        elif isinstance(kv_cache_spec, MambaSpec):
            # This is likely Mamba or other non-attention cache, no splitting.
            kernel_block_sizes.append(kv_cache_spec.block_size)
        else:
            raise NotImplementedError(
                f"unknown kv cache spec {kv_cache_group.kv_cache_spec}"
            )
    return kernel_block_sizes


def sanity_check_mm_encoder_outputs(
    mm_embeddings: MultiModalEmbeddings,
    expected_num_items: int,
) -> None:
    """Perform sanity checks for the result of
    [`vllm.model_executor.models.SupportsMultiModal.embed_multimodal`][].
    """
    assert isinstance(mm_embeddings, (list, tuple, torch.Tensor)), (
        "Expected multimodal embeddings to be a list/tuple of 2D tensors, "
        f"or a single 3D tensor, but got {type(mm_embeddings)} "
        "instead. This is most likely due to incorrect implementation "
        "of the model's `embed_multimodal` method."
    )

    assert len(mm_embeddings) == expected_num_items, (
        "Expected number of multimodal embeddings to match number of "
        f"input items: {expected_num_items}, but got {len(mm_embeddings)=} "
        "instead. This is most likely due to incorrect implementation "
        "of the model's `embed_multimodal` method."
    )

    assert all(e.ndim == 2 for e in mm_embeddings), (
        "Expected multimodal embeddings to be a sequence of 2D tensors, "
        f"but got tensors with shapes {[e.shape for e in mm_embeddings]} "
        "instead. This is most likely due to incorrect implementation "
        "of the model's `embed_multimodal` method."
    )


def request_memory(
    init_snapshot: MemorySnapshot,
    cache_config: CacheConfig,
    external_weight_memory: int = 0,
) -> int:
    """Calculate the amount of memory required by vLLM, then validate
    that the current amount of free memory is sufficient for that.
    """
    gpu_memory_utilization = cache_config.resolved_gpu_memory_utilization
    requested_memory = math.ceil(init_snapshot.total_memory * gpu_memory_utilization)

    if external_weight_memory > 0:
        engine_memory = requested_memory - external_weight_memory
        if engine_memory <= 0:
            raise ValueError(
                f"Externally held weights on device {init_snapshot.device_} "
                f"({format_gib(external_weight_memory)}/"
                f"{format_gib(init_snapshot.total_memory)} GiB) exceed the "
                "desired GPU memory utilization "
                f"({gpu_memory_utilization}, "
                f"{format_gib(requested_memory)} GiB). Increase GPU memory "
                "utilization or reduce GPU memory used by other processes."
            )
        # With the extensible KV cache the budget is only a cap; exceeding free
        # memory over-reserves address space rather than pages.
        if (
            init_snapshot.free_memory < engine_memory
            and not cache_config.enable_extensible_kv_cache
        ):
            raise ValueError(
                f"Free memory on device {init_snapshot.device_} "
                f"({format_gib(init_snapshot.free_memory)}/"
                f"{format_gib(init_snapshot.total_memory)} GiB) on startup "
                "is less than the engine's budget after excluding "
                "external process's weights "
                f"({gpu_memory_utilization}, "
                f"{format_gib(engine_memory)} GiB). Decrease GPU memory "
                "utilization or reduce GPU memory used by other processes."
            )
        logger.info_once(
            "Weights are held outside this process: of the %s GiB "
            "utilization budget, %s GiB is externally held and "
            "%s GiB remains for the engine's own allocations.",
            format_gib(requested_memory),
            format_gib(external_weight_memory),
            format_gib(engine_memory),
        )
        return engine_memory

    if (
        init_snapshot.free_memory < requested_memory
        and not cache_config.enable_extensible_kv_cache
    ):
        # With the extensible KV cache the budget is only a cap; exceeding free
        # memory over-reserves address space rather than pages.
        raise ValueError(
            f"Free memory on device {init_snapshot.device_} "
            f"({format_gib(init_snapshot.free_memory)}/"
            f"{format_gib(init_snapshot.total_memory)} GiB) on startup "
            f"is less than desired GPU memory utilization "
            f"({gpu_memory_utilization}, "
            f"{format_gib(requested_memory)} GiB). Decrease GPU memory "
            f"utilization or reduce GPU memory used by other processes."
        )

    return requested_memory


def add_kv_sharing_layers_to_kv_cache_groups(
    shared_kv_cache_layers: dict[str, str],
    kv_cache_groups: list[KVCacheGroupSpec],
    runner_only_attn_layers: set[str] | None = None,
) -> None:
    """Sets up KV cache sharing by reusing the allocated KV caches in `kv_caches`
    for layers that do not allocate its own KV cache, based on the mapping in
    `shared_kv_cache_layers`. Adds these layers to the corresponding KV cache
    group, which is needed to ensure that attention metadata is assigned later.

    Args:
        shared_kv_cache_layers: Layer pairings for cross-layer KV sharing.
            If an Attention layer `layer_name` is in the keys of this dict, it
            means this layer will perform attention using the keys and values
            from the KV cache of `shared_kv_cache_layers[layer_name]`.
        kv_cache_groups: The KV cache groups of the model.
        runner_only_attn_layers: Attention layers handled by the runner only,
            which are excluded from the KV cache groups.

    """
    if not shared_kv_cache_layers:
        return

    layer_to_kv_cache_group: dict[str, KVCacheGroupSpec] = {}
    for kv_cache_group in kv_cache_groups:
        for layer_name in kv_cache_group.layer_names:
            layer_to_kv_cache_group[layer_name] = kv_cache_group

    for layer_name, target_layer_name in shared_kv_cache_layers.items():
        tgt_kv_cache_group = layer_to_kv_cache_group[target_layer_name]
        tgt_kv_cache_group.layer_names.append(layer_name)

        if runner_only_attn_layers is not None:
            runner_only_attn_layers.add(layer_name)


def bind_kv_cache(
    kv_caches: dict[str, torch.Tensor],
    forward_context: dict[str, Attention],
    runner_kv_caches: list[torch.Tensor],
    num_attn_module: int = 1,
    kv_cache_groups: Sequence[KVCacheGroupSpec] | None = None,
    layer_kv_caches: dict[str, torch.Tensor] | None = None,
) -> None:
    """Bind the allocated KV cache to both ModelRunner and forward context so
    that the KV cache can be used in the forward pass.

    This function:
      1) Fills the ModelRunner's kv cache list (`runner_kv_caches`) with
         kv_caches.
      2) Associates each attention layer in the `forward_context` with its
         corresponding KV cache in kv_caches.

    Args:
        kv_caches: The allocated kv_caches with layer names as keys.
        num_attn_module: Number of attention modules per layer entry.
        forward_context: The global forward context containing all Attention
            layers with layer names as keys.
        runner_kv_caches: The kv_cache declared by ModelRunner.
        kv_cache_groups: The KV cache groups of the model, used to resolve
            layers that share a KV cache.
        layer_kv_caches: The views to bind to layers when they differ from
            kv_caches (e.g. kernel-block views). The runner keeps kv_caches,
            which are addressed by scheduler block IDs.

    """
    # Bind kv_caches to ModelRunner
    assert len(runner_kv_caches) == 0

    # Convert kv_caches dict to a list of tensors in the order of layer_index.
    index2name = defaultdict(list)
    for layer_name in kv_caches:
        index2name[extract_layer_index(layer_name, num_attn_module)].append(layer_name)

    for layer_index in sorted(index2name.keys()):
        layer_names = index2name[layer_index]
        if len(layer_names) > 1:
            # One typical case is encoder-decoder model, e.g., bart.
            # The cross attention and self attention in the same decoder layer
            # has different layer_name but the same layer_index.

            # TODO - analyze where runner_kv_caches is used and the right
            # way to ensure it properly reflects multiple attention layers
            # in the same decoder block.
            current_platform.check_runner_kv_caches_multi_layer()
        for layer_name in layer_names:
            runner_kv_caches.append(kv_caches[layer_name])

    bind_kv_cache_to_layers(
        layer_kv_caches or kv_caches, forward_context, num_attn_module, kv_cache_groups
    )


def bind_kv_cache_to_layers(
    kv_caches: dict[str, torch.Tensor],
    forward_context: dict[str, Attention],
    num_attn_module: int = 1,
    kv_cache_groups: Sequence[KVCacheGroupSpec] | None = None,
) -> None:
    """Bind layer caches and share ReplaySSM trackers in model-layer order."""
    # Bind kv_caches to forward context. Each layer's bind_kv_cache unpacks
    # its raw allocation into the per-layer view(s) it needs (e.g. Mamba
    # splits conv/ssm), so the kv_caches dict can hold a single tensor per
    # layer for the KV connector to register.
    for layer_name, kv_cache in kv_caches.items():
        forward_context[layer_name].bind_kv_cache(kv_cache)

    ordered_layer_names = sorted(
        kv_caches, key=lambda name: extract_layer_index(name, num_attn_module)
    )
    share_replayssm_ring_trackers(ordered_layer_names, forward_context, kv_cache_groups)


def clear_layer_kv_caches(layers: Iterable[Any]) -> None:
    """Detach the KV/state cache tensors installed by bind_kv_cache().

    The model object can outlive the runner (e.g. LLMEngine's finalizer keeps
    it reachable until engine deletion), so dropping the runner's references
    alone does not release the KV cache memory on teardown paths.
    """
    for layer in layers:
        if not hasattr(layer, "kv_cache"):
            continue
        kv_cache = layer.kv_cache
        layer.kv_cache = torch.tensor([]) if isinstance(kv_cache, torch.Tensor) else []
        # Clean up quantized KV cache scale views
        # (int8_per_token_head, fp8_per_token_head)
        if hasattr(layer, "impl"):
            if hasattr(layer.impl, "_k_scale_cache"):
                layer.impl._k_scale_cache = None
            if hasattr(layer.impl, "_v_scale_cache"):
                layer.impl._v_scale_cache = None


@dataclass(frozen=True)
class KVBlockCopyGroups:
    """Per-KV-cache-group views and token geometry for group-scoped copies.

    ``views[g]`` holds the device views of group ``g``'s layers, and
    ``block_sizes[g]`` the tokens one rank holds per scheduler block.
    """

    views: Sequence[Sequence[torch.Tensor]]
    block_sizes: Sequence[int]
    dcp_sharded: Sequence[bool]
    cp_size: int = 1
    cp_rank: int = 0
    cp_interleave: int = 1
    # Scheduler blocks of each group per pool block: > 1 for a group packed as
    # slots of the pool blocks (``KVCacheGroupSpec.blocks_per_pool_block``),
    # whose block ids are slot ids and whose views hold that many blocks per
    # pool block. Empty: 1 for every group.
    blocks_per_pool_block: Sequence[int] = ()
    # group -> fused-copy segment table, or None for the indexing fallback.
    _segments: dict[int, "_CopySegments | None"] = field(
        default_factory=dict, compare=False, repr=False
    )

    def group_num_blocks(self, group: int, num_blocks: int) -> int:
        """Scheduler blocks of ``group`` in a pool of ``num_blocks`` blocks."""
        if group < len(self.blocks_per_pool_block):
            return num_blocks * max(self.blocks_per_pool_block[group], 1)
        return num_blocks

    def local_tokens(self, group: int, num_tokens: int) -> int:
        """This rank's valid slots in a block whose first ``num_tokens``
        positions (scheduler units, all DCP ranks) are valid."""
        block_size = self.block_sizes[group]
        if num_tokens <= 0:
            return block_size
        if self.cp_size == 1 or not self.dcp_sharded[group]:
            return min(num_tokens, block_size)
        interleave = self.cp_interleave
        if block_size % interleave:
            return block_size  # unexpected geometry: copy the whole block
        # Same mapping as the slot mapping: offset o of the block lives on rank
        # (o // interleave) % cp_size, which holds whole interleave chunks.
        rounds, rem = divmod(num_tokens, interleave * self.cp_size)
        partial = min(max(rem - self.cp_rank * interleave, 0), interleave)
        return min(rounds * interleave + partial, block_size)


def build_kv_block_copy_groups(
    kv_cache_groups: Sequence[Any],
    kv_caches_dict: dict[str, Any],
    device: torch.device,
    cp_size: int = 1,
    cp_rank: int = 0,
    cp_interleave: int = 1,
) -> KVBlockCopyGroups:
    """Per-group views (on ``device``) for copy-on-write copies bounded to the
    hit prefix, with each group's blocks per pool block (slot-packed groups)."""
    views: list[list[torch.Tensor]] = []
    for group in kv_cache_groups:
        group_views: list[torch.Tensor] = []
        for name in group.layer_names:
            cache = kv_caches_dict.get(name)
            caches = cache if isinstance(cache, (list, tuple)) else [cache]
            group_views += [
                c for c in caches if isinstance(c, torch.Tensor) and c.device == device
            ]
        views.append(group_views)
    return KVBlockCopyGroups(
        views=views,
        block_sizes=[g.kv_cache_spec.block_size for g in kv_cache_groups],
        dcp_sharded=[g.kv_cache_spec.dcp_sharded for g in kv_cache_groups],
        cp_size=cp_size,
        cp_rank=cp_rank,
        cp_interleave=cp_interleave,
        blocks_per_pool_block=[
            max(getattr(g, "blocks_per_pool_block", 1) or 1, 1)
            for g in kv_cache_groups
        ],
    )


def _widest_views(
    kv_caches: Iterable[torch.Tensor], num_blocks: int
) -> list[torch.Tensor]:
    def bytes_per_block(cache: torch.Tensor) -> int:
        per_kernel_block = cache[0].numel() * cache.element_size() if len(cache) else 0
        return per_kernel_block * (cache.shape[0] // num_blocks)

    # Layers sharing KV (cross-layer sharing) alias the same view; copy it
    # once. data_ptr distinguishes per-layer views of a shared allocation, but
    # hybrid models overlay views of different extents on one layer page: a
    # Mamba layer's conv-state view and an attention layer's full-page view
    # start at the same address. Keep the widest view per start address so the
    # whole page is copied, not just the narrower view's prefix.
    widest: dict[tuple[torch.device, int], torch.Tensor] = {}
    for cache in kv_caches:
        key = (cache.device, cache.data_ptr())
        best = widest.get(key)
        if best is None or bytes_per_block(cache) > bytes_per_block(best):
            widest[key] = cache
    return list(widest.values())


@dataclass(frozen=True)
class _CopySegments:
    """One group's views as int32 segments for ``_copy_kv_blocks_kernel``."""

    addrs: torch.Tensor  # absolute byte address of each segment
    block_strides: torch.Tensor  # per scheduler block, int32 elements
    kernel_block_els: torch.Tensor  # per kernel block, int32 elements
    ratio: int  # kernel blocks per scheduler block, shared by the views
    max_chunks: int
    chunk: int


def _build_copy_segments(
    views: Iterable[torch.Tensor], num_blocks: int
) -> _CopySegments | None:
    """Segments that copy a scheduler block's leading kernel blocks per view.

    A view's scheduler block is ``ratio`` kernel blocks at a fixed stride, so its
    first ``k`` kernel blocks are one byte range of ``k`` pages. A segment copies
    its page, never its stride: block-outer layouts (BLHNC) pack every layer's
    page into one block row, so a stride-long copy from a layer's offset would
    overwrite the next block. Dims laid out outside the kernel stride get a
    segment each. None (use the indexing fallback) for views off CUDA,
    unaligned, with padded kernel pages, or with differing ratios.
    """
    addrs: list[int] = []
    strides: list[int] = []
    kernel_els: list[int] = []
    ratios: set[int] = set()
    device = None
    for view in _widest_views(views, num_blocks):
        if view.device.type != "cuda" or view.ndim < 2:
            return None
        device = view.device
        ratio = view.shape[0] // num_blocks
        ratios.add(ratio)
        el = view.element_size()
        kstride = view.stride(0) * el
        outer = [d for d in range(1, view.ndim) if view.stride(d) * el > kstride]
        inner = [d for d in range(1, view.ndim) if d not in outer]
        page = el + sum((view.shape[d] - 1) * view.stride(d) * el for d in inner)
        if page > kstride or kstride % 4 or page % 4:
            return None
        if ratio > 1 and page != kstride:
            return None
        for index in iprod(*(range(view.shape[d]) for d in outer)):
            addr = view.data_ptr() + sum(
                i * view.stride(d) * el for i, d in zip(index, outer)
            )
            if addr % 4:
                return None
            addrs.append(addr)
            strides.append(kstride * ratio // 4)
            kernel_els.append(page // 4)
    if device is None or len(ratios) != 1:
        return None
    (ratio,) = ratios
    max_els = max(kernel_els) * ratio
    chunk = min(1 << (max_els - 1).bit_length(), 1024)
    return _CopySegments(
        addrs=torch.tensor(addrs, dtype=torch.uint64, device=device),
        block_strides=torch.tensor(strides, dtype=torch.int64, device=device),
        kernel_block_els=torch.tensor(kernel_els, dtype=torch.int64, device=device),
        ratio=ratio,
        max_chunks=cdiv(max_els, chunk),
        chunk=chunk,
    )


@triton.jit
def _copy_kv_blocks_kernel(
    seg_addrs_ptr,
    seg_block_strides_ptr,
    seg_kernel_block_els_ptr,
    copies_ptr,  # [n, 3]: src block, dst block, leading kernel blocks to copy
    BLOCK_SIZE: tl.constexpr,
):
    copy_index = tl.program_id(0)
    seg_index = tl.program_id(1)
    chunk_index = tl.program_id(2)
    num_kernel_blocks = tl.load(copies_ptr + copy_index * 3 + 2)
    num_els = num_kernel_blocks * tl.load(seg_kernel_block_els_ptr + seg_index)
    offset = chunk_index.to(tl.int64) * BLOCK_SIZE
    if offset >= num_els:
        return
    src = tl.load(copies_ptr + copy_index * 3).to(tl.int64)
    dst = tl.load(copies_ptr + copy_index * 3 + 1).to(tl.int64)
    stride = tl.load(seg_block_strides_ptr + seg_index).to(tl.int64)
    base = tl.cast(tl.load(seg_addrs_ptr + seg_index), tl.pointer_type(tl.int32))
    cols = offset + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = cols < num_els
    vals = tl.load(base + src * stride + cols, mask=mask)
    tl.store(base + dst * stride + cols, vals, mask=mask)


def _copy_group_blocks(
    groups: KVBlockCopyGroups,
    group: int,
    num_blocks: int,
    copies: Sequence[KVCacheBlockCopy],
) -> None:
    """Copy blocks through one group's views, each bounded to its valid prefix.

    A view splits a scheduler block into ``ratio`` kernel blocks. A copy moves
    the kernel blocks that hold any of this rank's valid positions; later
    kernel blocks keep the destination's alloc-time zeros. On CUDA every copy
    and view of the group is one kernel launch.
    """
    block_size = groups.block_sizes[group]
    local = [groups.local_tokens(group, c.num_tokens) for c in copies]
    # A slot-packed group's ids are slots: S per pool block, and its views
    # hold S blocks per pool block, so a view block is a slot (not a split
    # pool block) and a copy moves slot src to slot dst.
    num_blocks = groups.group_num_blocks(group, num_blocks)

    def prefix(num_local: int, ratio: int) -> int:
        if block_size % ratio:
            return ratio  # kernel blocks do not split the block evenly
        return min(cdiv(num_local * ratio, block_size), ratio)

    if group not in groups._segments:
        groups._segments[group] = _build_copy_segments(groups.views[group], num_blocks)
    segs = groups._segments[group]
    if segs is not None:
        rows = [
            (c.src_block_id, c.dst_block_id, prefix(n, segs.ratio))
            for c, n in zip(copies, local)
        ]
        rows = [r for r in rows if r[2] > 0]
        if rows:
            table = async_tensor_h2d(
                np.array(rows, dtype=np.int64), device=segs.addrs.device
            )
            grid = (len(rows), len(segs.addrs), segs.max_chunks)
            _copy_kv_blocks_kernel[grid](
                segs.addrs,
                segs.block_strides,
                segs.kernel_block_els,
                table,
                BLOCK_SIZE=segs.chunk,
            )
        return

    # Index tensors depend only on the prefix and ratio: upload each once.
    index_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, ...]] = {}
    for cache in _widest_views(groups.views[group], num_blocks):
        ratio, remainder = divmod(cache.shape[0], num_blocks)
        assert remainder == 0, (
            f"{cache.shape[0]} kernel blocks not divisible by "
            f"{num_blocks} scheduler blocks"
        )
        by_prefix: dict[int, list[tuple[int, int]]] = {}
        for copy, num_local in zip(copies, local):
            if (k := prefix(num_local, ratio)) > 0:
                by_prefix.setdefault(k, []).append(
                    (copy.src_block_id, copy.dst_block_id)
                )
        blocks = cache.unflatten(0, (num_blocks, ratio))
        for k, pairs in by_prefix.items():
            key = (k, ratio, cache.device)
            if key not in index_cache:
                index_cache[key] = async_tensor_h2d(
                    np.array(pairs, dtype=np.int64), device=cache.device
                ).unbind(dim=1)
            src, dst = index_cache[key]
            if k == ratio:
                blocks[dst] = blocks[src]
            else:
                blocks[dst, :k] = blocks[src, :k]


def warmup_kv_block_copies(groups: KVBlockCopyGroups | None, num_blocks: int) -> None:
    """Compile each group's ``_copy_kv_blocks_kernel`` variant before serving.

    The kernel is specialized per group (``BLOCK_SIZE``), so the first
    copy-on-write of a partial prefix hit would otherwise JIT-compile it during
    inference. A whole-block self-copy of the null block (id 0) launches every
    variant without changing any data.
    """
    if groups is None:
        return
    for group, views in enumerate(groups.views):
        if views:
            null_self_copy = KVCacheBlockCopy(0, 0, group)
            _copy_group_blocks(groups, group, num_blocks, [null_self_copy])


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor],
    num_blocks: int,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
    groups: KVBlockCopyGroups | None = None,
) -> None:
    """Apply block copies (prefix-hit copy-on-write, host block copies).

    With ``groups``, a copy that names its owning group moves only that group's
    views and only the valid prefix (see ``KVCacheBlockCopy``). Every other
    copy moves the block's whole page through the widest view at each address.
    """
    if not kv_cache_block_copies:
        return

    whole: list[KVCacheBlockCopy] = []
    by_group: dict[int, list[KVCacheBlockCopy]] = {}
    for copy in kv_cache_block_copies:
        copy = KVCacheBlockCopy(*copy)
        if groups is not None and 0 <= copy.group_id < len(groups.views):
            by_group.setdefault(copy.group_id, []).append(copy)
        else:
            whole.append(copy)
    for group, copies in by_group.items():
        assert groups is not None
        _copy_group_blocks(groups, group, num_blocks, copies)
    if not whole:
        return

    indices_np = np.array([c[:2] for c in whole], dtype=np.int64)
    indices: torch.Tensor | None = None

    copied_storages: set[tuple[torch.device, int]] = set()
    for cache in _widest_views(kv_caches, num_blocks):
        if indices is None:
            indices = async_tensor_h2d(indices_np, device=cache.device)
        assert cache.device == indices.device
        src, dst = indices.unbind(dim=1)

        kernel_blocks_per_block, remainder = divmod(cache.shape[0], num_blocks)
        assert remainder == 0, (
            f"{cache.shape[0]} kernel blocks not divisible by "
            f"{num_blocks} scheduler blocks"
        )
        storage = cache.untyped_storage()
        storage_key = (cache.device, storage.data_ptr())
        scheduler_block_stride = (
            cache.stride(0) * cache.element_size() * kernel_blocks_per_block
        )
        if storage.nbytes() == num_blocks * scheduler_block_stride:
            if storage_key in copied_storages:
                continue
            copied_storages.add(storage_key)
            blocks = torch.empty(0, dtype=torch.uint8, device=cache.device)
            blocks.set_(storage)
            blocks = blocks.view(num_blocks, -1)
        else:
            # Fold virtual block splitting into the shape so that dim 0 counts
            # scheduler blocks; unflatten of dim 0 is always a view.
            blocks = cache.unflatten(0, (num_blocks, kernel_blocks_per_block))
        blocks[dst] = blocks[src]


def is_uniform_query_len(num_reqs: int, num_tokens: int, max_query_len: int) -> bool:
    """Whether every request in the batch has the same query length.

    Shape test only; use ``get_uniform_decode_token_count`` to classify a
    scheduled batch, since a prompt chunk can have a decode batch's shape.
    """
    return num_reqs > 0 and num_tokens == max_query_len * num_reqs


def get_uniform_decode_token_count(
    num_reqs: int, num_tokens: int, max_query_len: int, decode_graph_eligible: bool
) -> int | None:
    """Per-request token count of a uniform decode batch, or None."""
    if decode_graph_eligible and is_uniform_query_len(
        num_reqs, num_tokens, max_query_len
    ):
        return max_query_len
    return None


@dataclass
class EncoderTimingStats:
    """Per-request timing statistics for encoder forward pass."""

    encoder_forward_secs: float = 0.0
    """Time spent in vision encoder forward pass (seconds)."""

    num_encoder_calls: int = 0
    """Number of times encoder was called for this request."""

    def to_dict(self) -> dict[str, float | int]:
        return {
            "encoder_forward_secs": self.encoder_forward_secs,
            "num_encoder_calls": self.num_encoder_calls,
        }
