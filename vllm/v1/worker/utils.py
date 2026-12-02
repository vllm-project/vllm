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
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    create_kv_cache_views,
    get_block_table_width,
)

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
    addresses, then call `zero_block_ids` each step to zero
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

        Per-layer views are standardized `[B, H, N, C]` with blocks at dim 0; dims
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


@dataclass(eq=False, slots=True)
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
    # Set while a model state's own kernel has already mapped this step's block
    # table into kernel_block_table (ModelState.defers_step_prep);
    # map_to_kernel_block_table then only returns it. Such a kernel may write
    # only the entries the real rows' blocks reach: the rest of each row and the
    # padded rows keep stale values, so while this is set nothing may read
    # kernel block table entries past a real row's blocks or in padded rows
    # (attention kernels read only the blocks of each row's sequence length).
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
        kv_cache_group: KVCacheGroup | None = None,
    ):
        spec = self.kv_cache_spec
        if kernel_block_size is not None and isinstance(spec, AttentionSpec):
            # A backend in a packed KV cache group may need smaller blocks than
            # the group is split into.
            kernel_block_size = select_common_block_size(
                kernel_block_size, [self.backend], [spec], [self.layer_names]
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
            assert kv_cache_group is not None
            max_num_blocks = kv_cache_group.max_num_blocks_per_req(vllm_config)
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

    def map_kv_cache_to_kernel_blocks(self, kv_cache: torch.Tensor) -> torch.Tensor:
        """Views a packed cache in manager blocks as kernel blocks."""
        assert self.kernel_block_size is not None
        spec = self.kv_cache_spec
        kernel_rows = spec.get_num_kernel_states(self.kernel_block_size)
        if kv_cache.shape[-2] == kernel_rows:
            return kv_cache
        # A padded page spreads its kernel blocks evenly.
        row_bytes = spec.num_heads * spec.state_content_size_bytes
        page_stride = (
            kernel_rows
            * kv_cache.stride(-2)
            * spec.page_size_bytes
            // (spec.num_states * row_bytes)
        )
        # Token and pooled caches are written through manager-block slot
        # mappings unless self-addressed, so only those and compressed caches
        # (written from their block table) can be mapped.
        if (
            (spec.tokens_per_state <= 1 and spec.uses_slot_mapping)
            or kv_cache.shape[1] != 1
            or kv_cache.stride(0) % page_stride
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
        rows = cdiv(
            spec.page_size_bytes, spec.num_heads * spec.state_content_size_bytes
        )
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


def groups_with_metadata_builders(
    groups: Iterable[AttentionGroup],
) -> list[AttentionGroup]:
    """The groups that build attention metadata: groups made only of
    init_attn_backend's no_attn_metadata_layer_names have no builders."""
    return [group for group in groups if group.metadata_builders]


def map_kv_caches_to_kernel_blocks(
    kv_caches: dict[str, torch.Tensor], attn_groups: Iterable[AttentionGroup]
) -> dict[str, torch.Tensor]:
    """The views to bind to layers. The manager views in `kv_caches` stay for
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
    backend: type[AttentionBackend], spec: AttentionSpec, layer_name: str
) -> AttentionSpec:
    """The backend's spec. Blocks larger than every kernel block size a backend
    takes are split into kernel blocks, which packed blocks must keep whole."""
    spec = backend.customize_spec(spec)
    sizes = backend.get_supported_kernel_block_sizes_for_layers(spec, [layer_name])
    fixed_sizes = [s for s in sizes if isinstance(s, int)]
    if spec.block_stride_alignment is None and sizes and fixed_sizes == sizes:
        spec = replace(spec, block_stride_alignment=MultipleOf(max(fixed_sizes)))
    return spec


def customize_layer_config(
    backend: type[AttentionBackend], layer_config: KVCacheLayerConfig, layer_name: str
) -> KVCacheLayerConfig:
    """Apply `customize_attention_spec` to an attention layer's spec."""
    if not isinstance(layer_config.spec, AttentionSpec):
        return layer_config
    return replace(
        layer_config,
        spec=customize_attention_spec(backend, layer_config.spec, layer_name),
    )


def _block_size_is_supported(
    supported_sizes: Sequence[list[int | MultipleOf]], block_size: int
) -> bool:
    """Check if the block size is supported by all backends.

    An exact `int` declaration must match exactly; a `MultipleOf`
    declaration accepts any multiple of its base.
    """
    for sizes in supported_sizes:
        is_supported = False
        for supported_size in sizes:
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
    layer_names: Sequence[list[str]] | None = None,
) -> int:
    """Select a block size that is supported by all backends and is a factor of
    kv_manager_block_size.

    If kv_manager_block_size is supported by all backends, return it directly.
    Otherwise, return the max supported size.

    Args:
        kv_manager_block_size: Block size of KV cache.
        backends: List of attention backend classes.
        kv_cache_specs: Per-backend cache specs for spec-specific constraints.
        layer_names: Per-backend layer names for layer-specific constraints.

    Returns:
        The selected block size.

    Raises:
        ValueError: If no valid block size found.

    """
    specs = kv_cache_specs or [None] * len(backends)
    if layer_names is None:
        supported_sizes = [
            b.get_supported_kernel_block_sizes(s)
            for b, s in zip(backends, specs, strict=True)
        ]
    else:
        supported_sizes = [
            b.get_supported_kernel_block_sizes_for_layers(s, names)
            for b, s, names in zip(backends, specs, layer_names, strict=True)
        ]
    if _block_size_is_supported(supported_sizes, kv_manager_block_size):
        return kv_manager_block_size

    # MultipleOf constraints also accept the manager size if they accept a divisor.
    # Any remaining candidate must therefore be an explicit size from a backend.
    candidates = {
        size
        for sizes in supported_sizes
        for size in sizes
        if isinstance(size, int) and kv_manager_block_size % size == 0
    }

    for size in sorted(candidates, reverse=True):
        if _block_size_is_supported(supported_sizes, size):
            return size
    raise ValueError(
        f"No common block size for {kv_manager_block_size} ("
        + "; ".join(
            f"{b.get_name()}: {sizes}"
            for b, sizes in zip(backends, supported_sizes, strict=True)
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
    """Allocate the KV cache and view it as `[B, H, N, C]` per layer.

    Every KVCacheTensor places its layers in the same backing allocation: layer `l` of
    block `b` starts at `offset + l * layer_stride + b * block_stride`. Cache
    groups overlay each other, so tensors may address the same bytes.

    allocate replaces the default zeroed backing allocation: it takes the
    size in bytes and returns a one-byte-per-element tensor.
    """
    if not kv_cache_config.kv_cache_tensors:
        return {}

    sizes = {tensor.size for tensor in kv_cache_config.kv_cache_tensors}
    assert len(sizes) == 1, "KV cache tensors must share one backing allocation."
    raw_size = sizes.pop()
    # Create the wvSplitKrc workspaces before the backing allocation and any capture.
    if current_platform.is_rocm():
        warmup_rocm_skinny_gemm_workspaces(device)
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
    return group_id, group.kv_cache_specs[layer_name]


def layer_kernel_block_size(
    group_id: int, kernel_block_sizes: list[int] | None
) -> int | None:
    """Kernel block size to view the group's pages with, if it differs."""
    kernel_block_size = None
    if kernel_block_sizes is not None and group_id < len(kernel_block_sizes):
        kernel_block_size = kernel_block_sizes[group_id]
    return kernel_block_size


def _allocate_kv_cache_buffer(raw_size: int, device: torch.device) -> torch.Tensor:
    if current_platform.is_rocm():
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
        if not kv_cache_group.kv_cache_specs:
            # A PP stage holding none of the group's layers splits no blocks.
            kernel_block_sizes.append(kv_cache_group.block_size)
            continue
        # All layers of a group have the same kind of spec; pick any to dispatch.
        kv_cache_spec = next(iter(kv_cache_group.kv_cache_specs.values()))
        if not kv_cache_spec.has_layer_views:
            kernel_block_sizes.append(kv_cache_spec.block_size)
        elif isinstance(kv_cache_spec, AttentionSpec):
            # This is an attention backend that supports virtual block splitting.
            kv_manager_block_size = kv_cache_group.block_size
            group_backends = [g.backend for g in attn_groups[kv_cache_gid]]
            group_specs = [g.kv_cache_spec for g in attn_groups[kv_cache_gid]]
            group_layer_names = [g.layer_names for g in attn_groups[kv_cache_gid]]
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
                    kv_manager_block_size,
                    group_backends,
                    group_specs,
                    group_layer_names,
                )
            )
            kernel_block_sizes.append(selected_kernel_size)
        elif isinstance(kv_cache_spec, MambaSpec):
            # This is likely Mamba or other non-attention cache, no splitting.
            kernel_block_sizes.append(kv_cache_spec.block_size)
        else:
            raise NotImplementedError(f"unknown kv cache spec {kv_cache_spec}")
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


def reserve_encoder_cache_residency(
    encoder_outputs: dict[str, torch.Tensor],
    dummy_outputs: Sequence[torch.Tensor],
    encoder_cache_size: int,
) -> int:
    """Reserve the encoder cache's resident footprint during profiling, in bytes.

    The dummy run only materialises one compute batch, so a cache larger than the
    compute budget would be under-reserved and the surplus handed to the KV cache.
    """
    if not dummy_outputs:
        return 0

    # `sanity_check_mm_encoder_outputs` guarantees 2-D (tokens, hidden) outputs.
    ref = dummy_outputs[0]
    bytes_per_token = ref.element_size() * ref.shape[1]
    shortfall = encoder_cache_size - sum(out.shape[0] for out in dummy_outputs)
    if shortfall > 0:
        encoder_outputs["tmp_residency"] = torch.empty(
            (shortfall, ref.shape[1]), dtype=ref.dtype, device=ref.device
        )
    return encoder_cache_size * bytes_per_token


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
    kv_cache_groups: list[KVCacheGroup],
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

    layer_to_kv_cache_group: dict[str, KVCacheGroup] = {}
    for kv_cache_group in kv_cache_groups:
        for layer_name in kv_cache_group.layer_names:
            layer_to_kv_cache_group[layer_name] = kv_cache_group

    for layer_name, target_layer_name in shared_kv_cache_layers.items():
        tgt_kv_cache_group = layer_to_kv_cache_group[target_layer_name]
        specs = tgt_kv_cache_group.kv_cache_specs
        specs[layer_name] = specs[target_layer_name]

        if runner_only_attn_layers is not None:
            runner_only_attn_layers.add(layer_name)


def bind_kv_cache(
    kv_caches: dict[str, torch.Tensor],
    forward_context: dict[str, Attention],
    runner_kv_caches: list[torch.Tensor],
    num_attn_module: int = 1,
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

    bind_kv_cache_to_layers(layer_kv_caches or kv_caches, forward_context)


def bind_kv_cache_to_layers(
    kv_caches: dict[str, torch.Tensor],
    forward_context: dict[str, Attention],
) -> None:
    """Bind layer cache views."""
    # Bind kv_caches to forward context. Each layer's bind_kv_cache unpacks
    # its raw allocation into the per-layer view(s) it needs (e.g. Mamba
    # splits conv/ssm), so the kv_caches dict can hold a single tensor per
    # layer for the KV connector to register.
    for layer_name, kv_cache in kv_caches.items():
        forward_context[layer_name].bind_kv_cache(kv_cache)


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
            if hasattr(layer.impl, "_kv_view_cache"):
                layer.impl._kv_view_cache = None


def _block_copy_runs(blocks: torch.Tensor, block_ids: np.ndarray) -> np.ndarray:
    """Split copies between the `[2, num_copies]` source and destination
    `block_ids` of `blocks` into contiguous runs.

    Returns:
        An int64 array of shape `[3, num_runs]` holding source addresses,
        destination addresses and sizes in bytes.

    """
    shape, strides = list(blocks.shape[1:]), list(blocks.stride()[1:])
    run_len = 1
    while shape and (shape[-1] == 1 or strides[-1] == run_len):
        run_len *= shape.pop()
        strides.pop()
    offsets = np.zeros(1, dtype=np.int64)
    for size, stride in zip(shape, strides):
        offsets = (offsets[:, None] + np.arange(size) * stride).ravel()
    elements = (block_ids[:, :, None] * blocks.stride(0) + offsets).reshape(2, -1)
    addresses = blocks.data_ptr() + elements * blocks.element_size()
    sizes = np.full((1, addresses.shape[1]), run_len * blocks.element_size())
    return np.concatenate([addresses, sizes])


@triton.jit(do_not_specialize=["num_runs"])
def _copy_runs_kernel(runs_ptr, num_runs, WORD: tl.constexpr, BLOCK: tl.constexpr):
    # runs_ptr holds `[3, num_runs]` source addresses, destination addresses
    # and sizes in words; program (i, j) copies the j-th BLOCK of run i.
    run = tl.program_id(0)
    offsets = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < tl.load(runs_ptr + 2 * num_runs + run)
    src = tl.load(runs_ptr + run).to(tl.pointer_type(WORD))
    dst = tl.load(runs_ptr + num_runs + run).to(tl.pointer_type(WORD))
    tl.store(dst + offsets, tl.load(src + offsets, mask=mask), mask=mask)


@dataclass(frozen=True)
class KVBlockCopyGroups:
    """Per-KV-cache-group views and token geometry for bounded block copies.

    `views[g]` holds the device views of group `g`'s layers, and
    `block_sizes[g]` the tokens one rank holds per scheduler block.
    `dcp_sharded[g]` says whether DCP interleaves the group's token positions
    across ranks (`cp_size` ranks, `cp_interleave` tokens per chunk).
    """

    views: Sequence[Sequence[torch.Tensor]]
    block_sizes: Sequence[int]
    dcp_sharded: Sequence[bool]
    cp_size: int = 1
    cp_rank: int = 0
    cp_interleave: int = 1
    # Scheduler blocks of each group per pool block: > 1 for a group packed as
    # slots of the pool blocks (`KVCacheGroup.blocks_per_pool_block`), whose
    # block ids are slot ids and whose views hold that many blocks per pool
    # block. Empty: 1 for every group.
    blocks_per_pool_block: Sequence[int] = ()

    def group_num_blocks(self, group: int, num_blocks: int) -> int:
        """Scheduler blocks of `group` in a pool of `num_blocks` blocks."""
        if group < len(self.blocks_per_pool_block):
            return num_blocks * max(self.blocks_per_pool_block[group], 1)
        return num_blocks

    def local_tokens(self, group: int, num_tokens: int) -> int:
        """This rank's valid slots in a block of `group` whose first
        `num_tokens` positions (scheduler units, all DCP ranks) are valid."""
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
    """Per-group views (on `device`) for copy-on-write copies bounded to the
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
        block_sizes=[group.block_size for group in kv_cache_groups],
        dcp_sharded=[group.dcp_sharded for group in kv_cache_groups],
        cp_size=cp_size,
        cp_rank=cp_rank,
        cp_interleave=cp_interleave,
        blocks_per_pool_block=[
            max(getattr(group, "blocks_per_pool_block", 1) or 1, 1)
            for group in kv_cache_groups
        ],
    )


def _view_key(cache: torch.Tensor) -> tuple[Any, ...]:
    # Layers sharing KV (cross-layer sharing) alias the same view; copy it
    # once. Hybrid models overlay layers of different kinds on one tensor,
    # so views at the same address can differ in geometry (a Mamba state
    # view spans only the leading bytes of a block that an attention view
    # spans in full); each geometry must be copied, so the key covers the
    # view's shape and strides and not just its address.
    return (
        cache.device,
        cache.data_ptr(),
        tuple(cache.shape),
        tuple(cache.stride()),
        cache.element_size(),
    )


def _kernel_blocks_per_block(cache: torch.Tensor, num_blocks: int) -> int:
    kernel_blocks_per_block, remainder = divmod(cache.shape[0], num_blocks)
    assert remainder == 0, (
        f"{cache.shape[0]} kernel blocks not divisible by "
        f"{num_blocks} scheduler blocks"
    )
    return kernel_blocks_per_block


def _bounded_copy_views(
    groups: KVBlockCopyGroups,
    num_blocks: int,
    copies: Sequence[KVCacheBlockCopy],
) -> list[tuple[torch.Tensor, np.ndarray]]:
    """(view, `[2, n]` source and destination block ids) pairs that copy each
    bounded copy through its owning group's views only.

    A view splits a scheduler block into `ratio` kernel blocks. A copy moves
    the leading kernel blocks that hold any of this rank's valid positions;
    later kernel blocks keep the destination's alloc-time contents.
    """
    by_group: dict[int, list[KVCacheBlockCopy]] = defaultdict(list)
    for copy in copies:
        by_group[copy.group_id].append(copy)
    pairs: list[tuple[torch.Tensor, np.ndarray]] = []
    for group, group_copies in by_group.items():
        block_size = groups.block_sizes[group]
        local = [groups.local_tokens(group, c.num_tokens) for c in group_copies]
        # A slot-packed group's ids are slots: S per pool block, and its views
        # hold S blocks per pool block, so a view block is a slot (not a split
        # pool block) and a copy moves slot src to slot dst.
        group_num_blocks = groups.group_num_blocks(group, num_blocks)
        seen: set[tuple[Any, ...]] = set()
        for cache in groups.views[group]:
            key = _view_key(cache)
            if key in seen:
                continue
            seen.add(key)
            ratio = _kernel_blocks_per_block(cache, group_num_blocks)
            by_prefix: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for copy, num_local in zip(group_copies, local):
                if block_size % ratio:
                    # Kernel blocks do not split the block evenly.
                    prefix = ratio
                else:
                    prefix = min(cdiv(num_local * ratio, block_size), ratio)
                if prefix > 0:
                    by_prefix[prefix].append((copy.src_block_id, copy.dst_block_id))
            # Fold virtual block splitting into the shape so that dim 0 counts
            # scheduler blocks; unflatten of dim 0 is always a view.
            blocks = cache.unflatten(0, (group_num_blocks, ratio))
            for prefix, block_pairs in by_prefix.items():
                pairs.append(
                    (blocks[:, :prefix], np.array(block_pairs, dtype=np.int64).T)
                )
    return pairs


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor],
    num_blocks: int,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
    groups: KVBlockCopyGroups | None = None,
) -> None:
    """Apply block copies (prefix-hit copy-on-write, host block copies).

    With `groups`, a copy bounded to its valid prefix (`num_tokens` > 0)
    moves only its owning group's views and only the kernel blocks holding
    that prefix (see `KVCacheBlockCopy`). Every other copy moves the block's
    whole page through every view of `kv_caches`.
    """
    if not kv_cache_block_copies:
        return

    whole: list[KVCacheBlockCopy] = []
    bounded: list[KVCacheBlockCopy] = []
    for copy in kv_cache_block_copies:
        copy = KVCacheBlockCopy(*copy)
        if (
            groups is not None
            and copy.num_tokens > 0
            and 0 <= copy.group_id < len(groups.views)
            and groups.views[copy.group_id]
        ):
            bounded.append(copy)
        else:
            whole.append(copy)

    # (view whose dim 0 counts scheduler blocks, `[2, n]` block ids) pairs.
    copy_views: list[tuple[torch.Tensor, np.ndarray]] = []
    if bounded:
        assert groups is not None
        copy_views += _bounded_copy_views(groups, num_blocks, bounded)
    if whole:
        whole_ids = np.array([c[:2] for c in whole], dtype=np.int64).T
        seen: set[tuple[Any, ...]] = set()
        copied_storages: set[tuple[torch.device, int]] = set()
        for cache in kv_caches:
            key = _view_key(cache)
            if key in seen:
                continue
            seen.add(key)

            kernel_blocks_per_block = _kernel_blocks_per_block(cache, num_blocks)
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
                # Fold virtual block splitting into the shape so that dim 0
                # counts scheduler blocks; unflatten of dim 0 is always a view.
                blocks = cache.unflatten(0, (num_blocks, kernel_blocks_per_block))
            copy_views.append((blocks, whole_ids))

    if not copy_views:
        return
    device = copy_views[0][0].device
    # Copy GPU blocks directly in one kernel: gathering the sources into a
    # temporary can take GiBs. The kernel copies runs concurrently, which is
    # safe because copy-on-write destinations are freshly allocated blocks.
    if device.type == "cuda":
        all_ids = np.array(
            [c[:2] for c in kv_cache_block_copies], dtype=np.int64
        ).T
        assert not np.intersect1d(*all_ids).size, "Chained block copies"
        runs = np.concatenate(
            [_block_copy_runs(blocks, block_ids) for blocks, block_ids in copy_views],
            axis=1,
        )
        # Copy in the widest word that divides every address and size.
        bits = int(np.bitwise_or.reduce(runs, axis=None))
        word_bytes = min(8, bits & -bits)
        runs[2] //= word_bytes
        block = 4096
        _copy_runs_kernel[(runs.shape[1], triton.cdiv(int(runs[2].max()), block))](
            async_tensor_h2d(runs, device=device),
            runs.shape[1],
            WORD={8: tl.int64, 4: tl.int32, 2: tl.int16, 1: tl.int8}[word_bytes],
            BLOCK=block,
        )
        return

    for blocks, block_ids in copy_views:
        src, dst = async_tensor_h2d(
            np.ascontiguousarray(block_ids), device=blocks.device
        )
        blocks[dst] = blocks[src]


def is_uniform_query_len(num_reqs: int, num_tokens: int, max_query_len: int) -> bool:
    """Whether every request in the batch has the same query length.

    Shape test only; use `get_uniform_decode_token_count` to classify a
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


@dataclass(slots=True)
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
