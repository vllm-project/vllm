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
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.platforms import current_platform
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.utils.mem_utils import MemorySnapshot, format_gib
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheTensor,
    MultiComponentSpec,
    create_kv_cache_views,
)
from vllm.v1.request import Request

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
        kv_caches: dict[str, torch.Tensor],
        num_blocks: Sequence[int],
        runner_only_attn_layers: set[str] | None = None,
    ) -> None:
        """Precompute the absolute-address tables for the Triton zeroing kernel,
        one per KV cache group (`num_blocks` holds each group's block count).

        Each entry is the absolute byte address of a segment start on the
        GPU, so segments in different CUDA allocations work correctly.

        Per-layer views are standardized `[B, H, N, C]` with blocks at dim 0; dims
        physically outside B (separate head groups under LHBNC) each get their own
        segment. A segment's page spans everything inside its block, so under BHLNC it
        also covers the block's other layers -- safe, since a newly allocated block
        owns its whole tile.

        Only AttentionSpec layers are processed; Mamba layers are skipped.
        """
        self.device = device
        self.num_blocks = num_blocks
        self._meta: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int] | None
        ] = [None] * len(num_blocks)

        if runner_only_attn_layers is None:
            runner_only_attn_layers = set()
        # Segments per KV cache group, whose block ids address only its layers.
        # Overlaid layers (packed layouts) share a base address but may have
        # different page sizes; keep the widest span per address so newly
        # allocated blocks are fully zeroed for every overlaying layer.
        segments: defaultdict[
            int, tuple[dict[int, int], list[int], list[int], list[int]]
        ] = defaultdict(lambda: ({}, [], [], []))

        for group in attn_groups_iter:
            spec = group.kv_cache_spec
            if not isinstance(spec, AttentionSpec):
                continue
            if group.kv_cache_group_id >= len(num_blocks):
                continue
            seen_ptrs, seg_addrs, seg_block_strides, seg_page_sizes = segments[
                group.kv_cache_group_id
            ]
            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                kv = kv_caches[layer_name]
                if kv.device.type != self.device.type:
                    continue
                dp = kv.data_ptr()
                assert kv.shape[0] == num_blocks[group.kv_cache_group_id], layer_name

                el = kv.element_size()
                block_stride_bytes = kv.stride(0) * el
                assert block_stride_bytes % 4 == 0
                outer_dims = [
                    d
                    for d in range(1, kv.ndim)
                    if kv.stride(d) * el > block_stride_bytes
                ]
                outer_strides = [kv.stride(d) * el for d in outer_dims]
                inner_dims = [d for d in range(1, kv.ndim) if d not in outer_dims]
                page_bytes = el + sum(
                    (kv.shape[d] - 1) * kv.stride(d) * el for d in inner_dims
                )
                assert page_bytes % 4 == 0
                for outer in iprod(*(range(kv.shape[d]) for d in outer_dims)):
                    addr = dp + sum(i * s for i, s in zip(outer, outer_strides))
                    assert addr % 4 == 0
                    if (idx := seen_ptrs.get(addr)) is not None:
                        assert seg_block_strides[idx] == block_stride_bytes // 4
                        seg_page_sizes[idx] = max(seg_page_sizes[idx], page_bytes // 4)
                        continue
                    seen_ptrs[addr] = len(seg_addrs)
                    seg_addrs.append(addr)
                    seg_block_strides.append(block_stride_bytes // 4)
                    seg_page_sizes.append(page_bytes // 4)

        for group_id, (
            _,
            seg_addrs,
            seg_block_strides,
            seg_page_sizes,
        ) in segments.items():
            if not seg_addrs:
                continue
            max_page_size_el = max(seg_page_sizes)
            blk_size = min(1 << (max_page_size_el - 1).bit_length(), 1024)
            self._meta[group_id] = (
                torch.tensor(seg_addrs, dtype=torch.uint64, device=self.device),
                torch.tensor(seg_block_strides, dtype=torch.int64, device=self.device),
                torch.tensor(seg_page_sizes, dtype=torch.int64, device=self.device),
                (max_page_size_el + blk_size - 1) // blk_size,
                blk_size,
                len(seg_addrs),
            )

    def zero_block_ids(self, block_ids: Sequence[list[int]]) -> None:
        """Zero the KV cache memory for the given block IDs of each group."""
        for ids, meta in zip(block_ids, self._meta, strict=True):
            if not ids or meta is None:
                continue
            (
                seg_addrs,
                seg_block_strides,
                seg_page_sizes,
                max_chunks,
                blk_size,
                n_segs,
            ) = meta
            idx = async_tensor_h2d(ids, device=self.device, dtype=torch.int64)
            grid = (len(ids), n_segs, max_chunks)
            _zero_kv_blocks_kernel[grid](
                seg_addrs,
                seg_block_strides,
                seg_page_sizes,
                idx,
                BLOCK_SIZE=blk_size,
            )

    def clear_null_slab(self, config: KVCacheConfig) -> None:
        self.zero_block_ids(
            [list(range(group.blocks_per_slab)) for group in config.kv_cache_groups]
        )

    def warmup(self, num_kv_blocks: int) -> None:
        """JIT-compile the zeroing kernel before the first real request."""
        if num_kv_blocks > 0:
            self.zero_block_ids([[0]] * len(self.num_blocks))


@dataclass(eq=False, slots=True)
class AttentionGroup:
    backend: type[AttentionBackend]
    layer_names: list[str]
    kv_cache_spec: KVCacheSpec
    kv_cache_group_id: int
    # When ubatching is enabled we will have a metadata builder for each ubatch
    # so that if they use internal persistent buffers for cudagraphs, and they
    # won't have to worry about conflicting with the other ubatches.
    metadata_builders: list[AttentionMetadataBuilder] = field(
        default_factory=lambda: []
    )
    # Set when the backend's kernels read each block as several kernel blocks.
    # Only its layers' bound KV cache views and block tables address them.
    kernel_block_size: int | None = None
    # Rows a block spans in those views, counted in tokens, which slots index.
    rows_per_block: int | None = None
    block_table_width: int | None = None
    # Persistent per ubatch: CUDA graphs capture the mapped block table.
    kernel_block_table: torch.Tensor | None = None
    kernel_block_offsets: torch.Tensor | None = None

    def create_metadata_builders(
        self,
        vllm_config,
        device,
        num_metadata_builders: int = 1,
        kv_cache_group: KVCacheGroup | None = None,
    ):
        spec = self.kv_cache_spec
        builder_spec = spec
        if isinstance(spec, AttentionSpec):
            size = select_common_block_size(
                spec.block_size, [self.backend], [spec], [self.layer_names]
            )
            if size != spec.block_size:
                self.kernel_block_size = size
                builder_spec = spec.copy_with_new_block_size(self.kernel_block_size)
        kernel_blocks_per_block = spec.block_size // builder_spec.block_size
        builder_cls = self.backend.get_builder_cls()
        builder_kwargs = {}
        width = self.block_table_width
        if width is None and kv_cache_group is not None:
            width = kv_cache_group.block_table_width(
                vllm_config, vllm_config.model_config.max_model_len
            )
        if builder_cls.requires_block_table_width:
            assert width is not None
            builder_kwargs["block_table_width"] = width * kernel_blocks_per_block
        if self.kernel_block_size is not None:
            assert width is not None
            self.kernel_block_table = torch.zeros(
                num_metadata_builders,
                vllm_config.scheduler_config.max_num_seqs,
                width * kernel_blocks_per_block,
                dtype=torch.int32,
                device=device,
            )
            self.kernel_block_offsets = torch.arange(
                kernel_blocks_per_block, dtype=torch.int32, device=device
            )
        self.metadata_builders = [
            builder_cls(
                builder_spec,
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
        self, common_attn_metadata: CommonAttentionMetadata, ubatch_idx: int
    ) -> CommonAttentionMetadata:
        """Expand each block of the block table to its kernel blocks."""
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
        """Refresh the kernel table in place, including before graph replay."""
        if self.kernel_block_size is None:
            return block_table
        assert self.kernel_block_table is not None
        assert self.kernel_block_offsets is not None
        assert self.rows_per_block is not None
        per_block = self.kernel_block_offsets.numel()
        reqs, cols = block_table.shape
        out = self.kernel_block_table[ubatch_idx, :reqs, : cols * per_block]
        assert out.shape == (reqs, cols * per_block)
        torch.add(
            self.kernel_block_offsets,
            block_table.unsqueeze(-1),
            alpha=self.rows_per_block // self.kernel_block_size,
            out=out.unflatten(1, (cols, -1)),
        )
        return out

    def map_kv_cache_to_kernel_blocks(
        self, kv_cache: torch.Tensor, kv_transfer: bool = False
    ) -> torch.Tensor:
        """View a layer's `[blocks, H, states, C]` KV cache as kernel blocks of
        `size` tokens. With strided kernel blocks, kernels read a block's state
        rows in place, so its bytes do not depend on the kernel block size;
        otherwise a block holds its kernel blocks as dense pages. A block spans
        `rows_per_block` rows of the view, counted in tokens: its kernel blocks
        are `b * rows_per_block // size + j`, and slot `b * rows_per_block + i`
        is its token `i`. Compressed caches take their states' rows from those
        kernel blocks; pooled ones expand slots into their states' rows."""
        size = self.kernel_block_size
        assert size is not None
        spec = self.kv_cache_spec
        name = self.backend.get_name()
        num_blocks, num_heads, states, content = kv_cache.shape
        block_stride, head_stride, state_stride, content_stride = kv_cache.stride()
        page = spec.copy_with_new_block_size(size).num_states
        pages = not self.backend.supports_strided_kernel_blocks()
        head_major = num_heads > 1 and head_stride > state_stride
        row = state_stride
        fits = states == spec.num_states and page * spec.block_size == size * states
        if pages and head_major:
            # A dense page holds each head as a run of its states.
            fits &= head_stride == states * state_stride
            head_stride, row = page * state_stride, num_heads * state_stride
        rows, rem = divmod(block_stride, row)
        tokens, token_rem = divmod(rows * spec.block_size, states)
        if (
            not fits
            or content_stride != 1
            or rows < states
            or (num_blocks - 1) * (rows // page) + states // page > 2**31
            or rem
            or token_rem
            or rows % page
            or self.rows_per_block not in (None, tokens)
        ):
            raise ValueError(
                f"{name} reads {size}-token kernel blocks, which the KV cache "
                f"layout cannot address in {spec.block_size}-token blocks. "
                f"Set --block-size {size}."
            )
        moves_heads = pages and (head_major or isinstance(spec, MultiComponentSpec))
        if kv_transfer and moves_heads:
            raise ValueError(
                f"{name}'s {size}-token kernel pages lay out a block's heads unlike "
                f"its KV cache spec, by which KV connectors shard it. "
                f"Set --block-size {size}."
            )
        self.rows_per_block = tokens
        return kv_cache.as_strided(
            ((num_blocks - 1) * rows // page + states // page, num_heads)
            + (page, content),
            (page * row, head_stride, state_stride, content_stride),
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


def customize_layer_config(
    backend: type[AttentionBackend], layer_config: KVCacheLayerConfig, layer_name: str
) -> KVCacheLayerConfig:
    """Collect per-rank kernel constraints before planning the global grid."""
    if not isinstance(layer_config.spec, AttentionSpec):
        return layer_config
    spec = backend.customize_spec(layer_config.spec)
    return replace(
        layer_config,
        spec=spec,
        kernel_block_sizes=tuple(
            backend.get_supported_kernel_block_sizes_for_layers(spec, [layer_name])
        ),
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
        spec = layer_spec_for_tensor(kv_cache_config, tensor)
        if not spec.has_layer_views:
            kv_caches.update((name, buf) for name in tensor.layers)
            continue

        views = create_kv_cache_views(
            buf, spec, kv_cache_config.num_blocks_of(tensor), layout, tensor
        )
        kv_caches.update(zip(tensor.layers, views))
    return kv_caches


def layer_spec_for_tensor(
    kv_cache_config: KVCacheConfig, tensor: KVCacheTensor
) -> KVCacheSpec:
    """Per-layer spec of the layers tensor places."""
    name = tensor.layers[0]
    return next(
        group.kv_cache_specs[name]
        for group in kv_cache_config.kv_cache_groups
        if name in group.kv_cache_specs
    )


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

    bind_kv_cache_to_layers(kv_caches, forward_context)


def bind_kv_cache_to_layers(
    kv_caches: dict[str, torch.Tensor],
    forward_context: dict[str, Attention],
    attn_groups: Sequence[Sequence[AttentionGroup]] = (),
    *,
    kv_transfer: bool = False,
) -> None:
    """Bind kernel views while preserving the logical views for transfer."""
    kernel_views: dict[str, torch.Tensor] = {}
    for groups in attn_groups:
        for group in groups:
            if group.kernel_block_size is not None:
                for name in kv_caches.keys() & group.layer_names:
                    kernel_views[name] = group.map_kv_cache_to_kernel_blocks(
                        kv_caches[name], kv_transfer
                    )

    # Bind kv_caches to forward context. Each layer's bind_kv_cache unpacks
    # its raw allocation into the per-layer view(s) it needs (e.g. Mamba
    # splits conv/ssm), so the kv_caches dict can hold a single tensor per
    # layer for the KV connector to register.
    for layer_name, kv_cache in kv_caches.items():
        forward_context[layer_name].bind_kv_cache(
            kernel_views.get(layer_name, kv_cache)
        )

    for groups in attn_groups:
        for group in groups:
            for name in group.layer_names:
                if name in kv_caches and group.metadata_builders:
                    group.backend.bind_kv_cache_geometry(
                        forward_context[name].kv_cache, group.metadata_builders
                    )
                    break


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


def copy_kv_cache_group_blocks(
    kv_cache_config: KVCacheConfig,
    kv_caches: Mapping[str, torch.Tensor],
    device: torch.device,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
) -> None:
    """Apply each KV cache group's block copies to its layer caches on `device`."""
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        copy_kv_cache_blocks_inplace(
            [
                kv_caches[name]
                for name in group.layer_names
                if name in kv_caches and kv_caches[name].device == device
            ],
            kv_cache_config.group_num_blocks(group_id),
            [c for c in kv_cache_block_copies if c.kv_cache_group_id == group_id],
        )


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor],
    num_blocks: int,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
) -> None:
    if not kv_cache_block_copies:
        return

    indices_np = np.array(kv_cache_block_copies, dtype=np.int64)[:, :2]
    block_views: list[torch.Tensor] = []
    seen: set[tuple[Any, ...]] = set()
    for cache in kv_caches:
        # Layers sharing KV (cross-layer sharing) alias the same view; copy it
        # once. Hybrid models overlay layers of different kinds on one tensor,
        # so views at the same address can differ in geometry (a Mamba state
        # view spans only the leading bytes of a block that an attention view
        # spans in full); each geometry must be copied, so the key covers the
        # view's shape and strides and not just its address.
        key = (
            cache.device,
            cache.data_ptr(),
            tuple(cache.shape),
            tuple(cache.stride()),
            cache.element_size(),
        )
        if key in seen:
            continue
        seen.add(key)

        assert cache.shape[0] == num_blocks
        block_views.append(cache)

    if not block_views:
        return
    device = block_views[0].device
    block_ids = indices_np.T
    # Copy GPU blocks directly in one kernel: gathering the sources into a
    # temporary can take GiBs. The kernel copies runs concurrently, which is
    # safe because copy-on-write destinations are freshly allocated blocks.
    if device.type == "cuda":
        assert not np.intersect1d(*block_ids).size, "Chained block copies"
        runs = np.concatenate(
            [_block_copy_runs(blocks, block_ids) for blocks in block_views], axis=1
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

    src, dst = async_tensor_h2d(indices_np, device=device).unbind(dim=1)
    for blocks in block_views:
        blocks[dst] = blocks[src]


def warmup_kv_cache_manager(runner: Any, num_blocks: int) -> KVCacheManager:
    """The scheduler's block allocator over the first `num_blocks` blocks, for
    hand-built scheduler outputs to hold the blocks that serving would."""
    vllm_config = runner.vllm_config
    kv_cache_config = replace(runner.kv_cache_config, num_blocks=num_blocks)
    kv_cache_manager = KVCacheManager(
        kv_cache_config,
        runner.max_model_len,
        kv_cache_config.block_size,
        max_in_flight_tokens=vllm_config.max_in_flight_tokens,
        enable_caching=False,
        dcp_world_size=vllm_config.parallel_config.decode_context_parallel_size,
    )
    if kv_cache_config.hisparse_host_num_blocks is not None:
        get_hisparse_coordinator(kv_cache_manager)
    return kv_cache_manager


def allocate_warmup_blocks(
    runner: Any, kv_cache_manager: KVCacheManager, request: Request, num_tokens: int
) -> KVCacheBlocks | None:
    """The blocks the scheduler would newly give `request` to compute `num_tokens`
    more, or None if they do not fit. The caller advances the request."""
    return kv_cache_manager.allocate_slots(
        request,
        num_tokens,
        num_lookahead_tokens=runner.vllm_config.num_lookahead_tokens,
        # Cross-attention blocks come with the request's first step.
        num_encoder_tokens=0
        if request.num_computed_tokens
        else getattr(runner.model_state, "max_encoder_len", 0),
    )


def prepare_warmup_requests(
    runner: Any,
    kv_cache_manager: KVCacheManager,
    num_reqs: int,
    prompt_len: int,
    decode_len: int,
    *,
    greedy: bool = False,
    commit_blocks: Callable[[], None] | None = None,
) -> tuple[list[Request], SchedulerOutput]:
    """Size the batch for the longest decode, then allocate only the prefill."""
    prompt_token_ids = list(range(prompt_len))
    # Only the length of the dummy encoder input is used for cross-attention.
    max_encoder_len = getattr(runner.model_state, "max_encoder_len", 0)
    warmup_mm_features: list[MultiModalFeatureSpec] = []
    if runner.is_encoder_decoder and max_encoder_len:
        warmup_mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="",
                identifier="_warmup_encoder",
                mm_position=PlaceholderRange(offset=0, length=max_encoder_len),
            )
        ]

    if runner.is_pooling_model:
        sampling_params = None
        pooling_task = runner.model_config.get_pooling_task(
            runner.get_supported_tasks()
        )
        pooling_params = PoolingParams(task=pooling_task)
        pooling_params.verify(runner.model_config)
    else:
        sampling_params = (
            SamplingParams(temperature=0)
            if greedy
            else SamplingParams.for_sampler_warmup()
        )
        pooling_params = None

    requests: list[Request] = []
    for i in range(num_reqs):
        request = Request(
            f"_warmup_{i}_",
            prompt_token_ids,
            sampling_params,
            pooling_params,
            mm_features=warmup_mm_features,
        )
        if (
            allocate_warmup_blocks(runner, kv_cache_manager, request, decode_len)
            is None
        ):
            break
        requests.append(request)
    if requests and commit_blocks is not None:
        commit_blocks()
    for request in requests:
        kv_cache_manager.free(request)

    prefill = SchedulerOutput.make_empty()
    for request in requests:
        allocate_warmup_blocks(runner, kv_cache_manager, request, prompt_len)
        prefill.scheduled_new_reqs.append(
            NewRequestData.from_request(
                request,
                block_ids=kv_cache_manager.get_block_ids(request.request_id),
                prefill_token_ids=prompt_token_ids,
            )
        )
        prefill.num_scheduled_tokens[request.request_id] = prompt_len
        request.num_computed_tokens = prompt_len
    prefill.total_num_scheduled_tokens = prompt_len * len(requests)
    return requests, prefill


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
