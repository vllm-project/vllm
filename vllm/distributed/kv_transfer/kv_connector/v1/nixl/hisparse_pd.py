# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transfer HiSparse host pages and device state over NIXL."""

from dataclasses import dataclass, replace
from hashlib import blake2b
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineTransferInfo,
    byte_view,
    contiguous_byte_ranges,
    deserialize_layer_meta_tensors,
    pair_shards,
    serialize_layer_meta_tensors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlHandshakePayload,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import _LAYER_DIM_H

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def validate_config(config: "VllmConfig") -> None:
    """Check the HiSparse NIXL options."""
    if config.model_config.checkpoint_prepare_on_startup:
        raise ValueError("hisparse_pd does not support checkpoint preparation")
    if config.model_config.enable_sleep_mode:
        raise ValueError("hisparse_pd does not support sleep mode")
    parallel = config.parallel_config
    transfer = config.kv_transfer_config
    if transfer is None:
        raise ValueError("hisparse_pd requires NIXL KV transfer")
    host = config.attention_config.hisparse_config is not None
    reverse = transfer.kv_role == ("kv_consumer" if host else "kv_producer")
    if reverse and config.cache_config.cache_dtype != "nvfp4":
        raise ValueError("hisparse_pd requires NVFP4 KV for HiSparse decode")
    speculative = config.speculative_config
    if speculative is not None and (
        speculative.method != "mtp"
        or speculative.parallel_drafting
        or speculative.kv_cache_dtype not in (None, config.cache_config.cache_dtype)
    ):
        raise ValueError(
            "hisparse_pd supports sequential MTP with the same KV dtype "
            "for target and draft layers"
        )
    if (
        config.model_config.dtype != torch.bfloat16
        or config.cache_config.cache_dtype
        not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4")
        or parallel.tensor_parallel_size not in (1, 2, 4, 8)
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.distributed_executor_backend != "mp"
        or transfer.kv_buffer_device != "cuda"
        or transfer.kv_connector not in ("NixlConnector", "NixlPullConnector")
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
        or transfer.get_from_extra_config("bidirectional_kv_xfer", False)
        or config.cache_config.kv_offloading_size is not None
    ):
        raise ValueError(
            "hisparse_pd requires BF16 model dtype with BF16, E4M3 or NVFP4 KV, "
            "divisible TP1, TP2, TP4 or TP8/PP1/PCP1/DCP1, mp, "
            "direct CUDA pull buffers, "
            "HiSparse on exactly one endpoint and native offload off"
        )


logger = init_logger(__name__)
PAGE = 64


@dataclass(frozen=True)
class Region:
    name: str
    layer: str
    base: int
    length: int
    block_stride: int
    page_stride: int
    capacity: int
    block_size: int
    pages_per_block: int
    group: int
    memory: str
    token_size: int = PAGE
    kernel_elements: int = 0
    kernel_stride: int = 0

    @property
    def end(self) -> int:
        elements = self.kernel_elements or self.pages_per_block
        kernel_stride = self.kernel_stride or self.block_stride
        last = self.pages_per_block - 1
        return (
            self.base
            + (self.capacity - 1) * self.block_stride
            + last // elements * kernel_stride
            + last % elements * self.page_stride
            + self.length
        )

    @property
    def count(self) -> int:
        return self.capacity * self.pages_per_block


def nvfp4_regions(name, spec, cache, group_id, host, capacity, manager_stride):
    if (
        spec.head_size != 256
        or spec.num_kv_heads != 1
        or cache.dtype != torch.uint8
        or spec.block_size % PAGE
    ):
        raise ValueError("hisparse_pd requires NVFP4 K256/V256 views")
    if host:
        packed = cache.transpose(1, 2).view(cache.shape[0], -1, 288)
        elements = spec.block_size // PAGE
        if packed.stride(-1) != 1 or packed.stride(-2) != 288:
            raise ValueError("hisparse_pd requires contiguous NVFP4 host rows")
    else:
        shapes = ((2, PAGE, 144), (1, spec.block_size, 288))
        if cache.shape[1:] not in shapes or not cache[0].is_contiguous():
            raise ValueError("hisparse_pd requires packed NVFP4 decode pages")
        elements = 1
    region = Region(
        f"{name}#packed",
        name,
        cache.data_ptr(),
        PAGE * 288,
        manager_stride,
        PAGE * 288,
        capacity,
        spec.block_size,
        spec.block_size // PAGE,
        group_id,
        "DRAM" if host else "VRAM",
        kernel_elements=elements,
        kernel_stride=PAGE * 288,
    )
    storage = cache.untyped_storage()
    if region.end > storage.data_ptr() + storage.nbytes():
        raise ValueError("hisparse_pd NVFP4 region exceeds its backing storage")
    return [region]


def swizzle_nvfp4_v_scales(
    cache: torch.Tensor, pages: list[int], *, inverse: bool = False
) -> None:
    """Match swizzle_scale_offset in csrc/nvfp4_kv_cache_kernels.cu."""
    from vllm.utils.torch_utils import async_tensor_h2d, nvfp4_split_data_scale

    if not pages:
        return
    _, value = cache.chunk(2, dim=1)
    _, scales = nvfp4_split_data_scale(value)
    scales = scales.view(torch.uint8)
    ids = async_tensor_h2d(pages, device=cache.device, dtype=torch.int64)
    selected = scales.index_select(0, ids)
    n, heads, tokens, width = selected.shape
    if inverse:
        swizzled = selected.reshape(n, heads, tokens // 4, 4, width // 4, 4).permute(
            0, 1, 2, 5, 3, 4
        )
    else:
        swizzled = selected.reshape(n, heads, tokens // 4, 4, 4, width // 4).permute(
            0, 1, 2, 4, 5, 3
        )
    swizzled = swizzled.contiguous().reshape_as(selected)
    scales.index_copy_(0, ids, swizzled)


def _state_views(spec: MambaSpec, cache: torch.Tensor) -> dict[str, torch.Tensor]:
    page = spec.page_size_bytes
    block = byte_view(cache).as_strided((1, 1, 1, page), (page, page, page, 1))
    return spec.slice_for_tp_transfer(block)


def describe_regions(
    config: KVCacheConfig,
    caches: dict[str, torch.Tensor],
    core_row_bytes: int,
) -> list[Region]:
    """Describe 64-token attention pages and indivisible GDP state parts."""
    regions = []
    core = indexer = gdp = 0
    for name in sorted(config.transfer_group_index_by_layer):
        group_id = config.transfer_group_index_by_layer[name]
        group = config.transfer_groups[group_id]
        spec = group.kv_cache_specs[name]
        cache = caches[name]
        capacity = (
            config.hisparse_host_num_blocks
            if group.host_resident
            else config.num_blocks
        )
        if capacity is None or capacity <= 0 or cache.shape[0] % capacity:
            raise ValueError("hisparse_pd requires a positive per-region capacity")
        memory = "DRAM" if group.host_resident else "VRAM"
        view_pages = cache.shape[0] // capacity
        manager_stride = cache.stride(0) * cache.element_size() * view_pages
        kernel_elements = kernel_stride = 0
        if isinstance(spec, MambaSpec):
            params = group.manager_config.params
            if (
                not isinstance(params, MambaManager.Params)
                or spec.tp_replicated
                or group.host_resident
                or view_pages != 1
            ):
                raise ValueError("hisparse_pd requires one running sharded GDP state")
            views = _state_views(spec, cache)
            if any(not view[0].is_contiguous() for view in views.values()):
                raise ValueError(
                    "hisparse_pd requires contiguous state component views"
                )
            parts = [
                (f"{name}#{component}", view.storage_offset(), view[0].numel())
                for component, view in views.items()
            ]
            ratio = 1
            page_stride = manager_stride
            gdp += 1
        elif isinstance(spec, AttentionSpec):
            if spec.kv_quant_mode.is_nvfp4 and not isinstance(spec, MLAAttentionSpec):
                regions.extend(
                    nvfp4_regions(
                        name,
                        spec,
                        cache,
                        group_id,
                        group.host_resident,
                        capacity,
                        manager_stride,
                    )
                )
                core += 1
                continue
            if spec.block_size % PAGE or not cache[0].is_contiguous():
                raise ValueError(
                    "hisparse_pd requires contiguous 64-token layer pages: "
                    f"{name=}, spec={type(spec).__name__}, "
                    f"cache_role={spec.cache_role}, block_size={spec.block_size}, "
                    f"shape={tuple(cache.shape)}, strides={cache.stride()}, "
                    f"{view_pages=}"
                )
            ratio = spec.block_size // PAGE
            if ratio % view_pages:
                raise ValueError(
                    "hisparse_pd layer view does not divide its manager block"
                )
            pages_per_view = ratio // view_pages
            length = cache[0].nbytes // pages_per_view
            if isinstance(spec, MLAAttentionSpec):
                if (
                    spec.cache_role != SparseCacheRole.INDEXER
                    or cache.ndim != 4
                    or cache.shape[1:3] != (1, PAGE * pages_per_view)
                    or spec.tokens_per_state != 1
                ):
                    raise ValueError(
                        "hisparse_pd requires token-ordered single-head indexer pages: "
                        f"{name=}, spec={type(spec).__name__}, "
                        f"cache_role={spec.cache_role}, block_size={spec.block_size}, "
                        f"tokens_per_state={spec.tokens_per_state}, "
                        f"shape={tuple(cache.shape)}, strides={cache.stride()}, "
                        f"{view_pages=}, {pages_per_view=}"
                    )
                indexer += 1
            else:
                if (
                    spec.num_kv_heads != 1
                    or spec.head_size != 256
                    or spec.head_size_v != 256
                    or length != PAGE * core_row_bytes
                    or spec.dtype not in (torch.bfloat16, torch.uint8)
                ):
                    raise ValueError("hisparse_pd requires BF16 or E4M3 K256/V256 rows")
                core += 1
            view_stride = cache.stride(0) * cache.element_size()
            page_stride = view_stride if pages_per_view == 1 else length
            if 1 < pages_per_view < ratio:
                kernel_elements = pages_per_view
                kernel_stride = view_stride
            parts = [(name, 0, length)]
        else:
            raise ValueError("hisparse_pd requires SDSA, indexer and GDP layers")
        storage = cache.untyped_storage()
        for region_name, offset, length in parts:
            base = cache.data_ptr() + offset
            region = Region(
                region_name,
                name,
                base,
                length,
                manager_stride,
                page_stride,
                capacity,
                spec.block_size,
                ratio,
                group_id,
                memory,
                kernel_elements=kernel_elements,
                kernel_stride=kernel_stride,
            )
            block_span = region.end - base - (capacity - 1) * manager_stride
            if (
                length <= 0
                or page_stride < length
                or kernel_elements
                and kernel_stride < (kernel_elements - 1) * page_stride + length
                or manager_stride < block_span
                or base < storage.data_ptr()
                or region.end > storage.data_ptr() + storage.nbytes()
            ):
                raise ValueError("hisparse_pd region exceeds its backing storage")
            regions.append(region)
    if not core or core != indexer or not gdp:
        raise ValueError("hisparse_pd requires core KV, indexer and GDP layers")
    return regions


@dataclass
class RegionLookup:
    """Look up values by region without storing one value per page."""

    ends: np.ndarray
    values: np.ndarray
    relative: bool = False

    def __getitem__(self, ids):
        values = self.values[np.searchsorted(self.ends, ids, side="right")]
        return values + ids if self.relative else values

    def any(self):
        return self.values.any()


@dataclass
class ShardedDlist:
    wrapper: Any
    ends: np.ndarray
    handles: list[Any]

    def release(self):
        for handle in self.handles:
            self.wrapper.release_dlist_handle(handle)

    def parts(self, ids):
        start = 0
        for end, handle in zip(self.ends, self.handles):
            yield (ids >= start) & (ids < end), handle, start
            start = int(end)


class HiSparsePD:
    """Register and pair source layers without changing their allocation."""

    def __init__(self, worker):
        validate_config(worker.vllm_config)
        if worker._TRANSFER_MODE != "pull":
            raise ValueError("hisparse_pd requires pull mode")
        self.worker = worker
        self.local: NixlAgentMetadata
        self.remote: dict[str, dict[int, NixlAgentMetadata]] = {}
        self.remote_descriptors: dict[
            str, dict[int, tuple[int | None, RegionLookup, RegionLookup]]
        ] = {}
        self._local_desc_keys = {}
        self._shared_local_descs = {}
        worker.block_size = PAGE
        worker.num_blocks = worker.kv_cache_config.num_blocks
        worker._logical_num_blocks = worker.num_blocks
        worker._physical_blocks_per_logical_kv_block = 1

    def prepare_dlist(self, agent, rows, memory):
        """Keep flattened indices representable by NIXL's signed C++ int."""
        wrapper = self.worker.nixl_wrapper
        ends = np.cumsum(rows[:, 4], dtype=np.int64)
        limit = np.iinfo(np.int32).max
        if ends[-1] <= limit:
            return wrapper.prep_xfer_dlist(agent, rows, mem_type=memory)
        handles, boundaries = [], []
        try:
            for start in range(0, int(ends[-1]), limit):
                stop = min(start + limit, int(ends[-1]))
                first, last = np.searchsorted(ends, [start, stop - 1], side="right")
                part = rows[first : last + 1].copy()
                offset = start - (int(ends[first - 1]) if first else 0)
                part[0, 0] += np.uint64(offset) * part[0, 3]
                part[0, 4] -= np.uint64(offset)
                part[-1, 4] -= np.uint64(int(ends[last]) - stop)
                handles.append(wrapper.prep_xfer_dlist(agent, part, mem_type=memory))
                boundaries.append(stop)
        except Exception:
            for handle in handles:
                wrapper.release_dlist_handle(handle)
            raise
        return ShardedDlist(wrapper, np.asarray(boundaries, dtype=np.int64), handles)

    def release_dlist(self, handle):
        if isinstance(handle, ShardedDlist):
            handle.release()
        else:
            self.worker.nixl_wrapper.release_dlist_handle(handle)

    def _acquire_local_descs(self, rows, is_dram, positions):
        key = tuple(
            (
                memory,
                data.shape,
                data.dtype.str,
                blake2b(data, digest_size=16).digest(),
            )
            for memory, data in sorted(rows.items())
        )
        if key in self._shared_local_descs:
            descs, refs = self._shared_local_descs[key]
            self._shared_local_descs[key] = descs, refs + 1
            return key, descs

        handles = {}
        try:
            for memory, data in rows.items():
                handles[memory] = self.prepare_dlist("NIXL_INIT_AGENT", data, memory)
        except Exception:
            for handle in handles.values():
                self.release_dlist(handle)
            raise

        from .base_worker import _LocalDescs

        descs = _LocalDescs(
            handles[self.worker.nixl_memory_type],
            {},
            handles.get("DRAM"),
            is_dram,
            positions,
        )
        self._shared_local_descs[key] = descs, 1
        return key, descs

    def _release_local_descs(self, key):
        descs, refs = self._shared_local_descs[key]
        if refs > 1:
            self._shared_local_descs[key] = descs, refs - 1
            return
        self._shared_local_descs.pop(key)
        for handle in (descs.handle, descs.dram_handle):
            if handle is not None:
                self.release_dlist(handle)

    def prepped_reads(self, local_handle, local_ids, remote_handle, remote_ids):
        def parts(handle, ids):
            if isinstance(handle, ShardedDlist):
                return handle.parts(ids)
            return [(np.ones(len(ids), dtype=bool), handle, 0)]

        for local_mask, local, local_start in parts(local_handle, local_ids):
            for remote_mask, remote, remote_start in parts(remote_handle, remote_ids):
                mask = local_mask & remote_mask
                if mask.any():
                    yield self.worker.nixl_wrapper.make_prepped_xfer(
                        "READ",
                        local,
                        (local_ids[mask] - local_start).astype(np.int32),
                        remote,
                        (remote_ids[mask] - remote_start).astype(np.int32),
                    )

    def descriptors(self, metadata):
        worker = self.worker
        rows = []
        for (
            base,
            length,
            stride,
            count,
            ratio,
            page_stride,
            memory,
            elements,
            kernel_stride,
        ) in zip(
            metadata.kv_caches_base_addr,
            metadata.block_lens,
            metadata.block_strides,
            metadata.region_num_blocks,
            metadata.region_pages_per_block,
            metadata.region_page_strides,
            metadata.region_mem_types,
            metadata.region_kernel_elements,
            metadata.region_kernel_strides,
            strict=True,
        ):
            capacity = count // ratio
            device = 0 if memory == "DRAM" else metadata.device_id
            if page_stride == length and elements == ratio:
                data = worker._block_strided_descs(
                    base, length, length, stride, capacity, ratio, device
                )
            else:
                kernels = ratio // elements
                data = np.empty((capacity * kernels, 5), dtype=np.uint64)
                index = np.arange(capacity * kernels, dtype=np.uint64)
                data[:, 0] = (
                    base + index // kernels * stride + index % kernels * kernel_stride
                )
                data[:, 1:] = [length, device, page_stride, elements]
            rows.append(data)
        all_rows = np.concatenate(rows)
        memories = np.asarray(metadata.region_mem_types)
        ends = np.cumsum(metadata.region_num_blocks, dtype=np.int64)
        offsets = np.empty(len(rows), dtype=np.int64)
        totals: dict[str, int] = {}
        start = 0
        for i, (memory, end) in enumerate(zip(memories, ends)):
            offsets[i] = totals.get(memory, 0) - start
            totals[memory] = totals.get(memory, 0) + int(end) - start
            start = int(end)
        is_dram = RegionLookup(ends, memories == "DRAM")
        positions = RegionLookup(ends, offsets, relative=True)
        split = {
            memory: np.concatenate(
                [row for row, kind in zip(rows, memories) if kind == memory]
            )
            for memory in totals
        }
        return all_rows, is_dram, positions, split

    def register(self, caches, compatibility_hash):
        worker = self.worker
        row_bytes = (
            288
            if worker.vllm_config.cache_config.cache_dtype == "nvfp4"
            else 512
            if worker.vllm_config.cache_config.cache_dtype in ("fp8", "fp8_e4m3")
            else 1024
        )
        regions = describe_regions(worker.kv_cache_config, caches, row_bytes)
        registrations = {}
        for region in regions:
            cache = caches[region.layer]
            host = region.memory == "DRAM"
            if host != (cache.device.type == "cpu"):
                raise ValueError(
                    "hisparse_pd requires GPU device groups and CPU host KV"
                )
            if host:
                layer = worker.vllm_config.compilation_config.static_forward_context[
                    region.layer
                ]
                storage = (
                    layer.hisparse_cache.runtime.registered_host_pool.untyped_storage()
                )
            else:
                storage = cache.untyped_storage()
                worker.device_id = max(cache.get_device(), 0)
            start, size = storage.data_ptr(), storage.nbytes()
            end = region.end
            if region.base < start or end > start + size:
                raise ValueError("hisparse_pd region exceeds its registered allocation")
            memory = "DRAM" if host else worker.nixl_memory_type
            registrations[start, size, memory] = (
                start,
                size,
                0 if host else worker.device_id,
                "",
            )
        metadata = NixlAgentMetadata(
            engine_id=worker.engine_id,
            agent_metadata=b"",
            device_id=worker.device_id,
            num_blocks=worker.num_blocks,
            block_size=PAGE,
            kv_cache_layout=worker.kv_cache_layout,
            physical_blocks_per_group=worker._physical_blocks_per_group,
            attn_backend_name=worker.backend_name,
            kv_caches_base_addr=[r.base for r in regions],
            block_lens=[r.length for r in regions],
            block_strides=[r.block_stride for r in regions],
            region_num_blocks=[r.count for r in regions],
            region_group_ids=[r.group for r in regions],
            region_names=[r.name for r in regions],
            region_mem_types=[
                "DRAM" if r.memory == "DRAM" else worker.nixl_memory_type
                for r in regions
            ],
            region_members=[[r.layer] for r in regions],
            layer_group_ids=worker.kv_cache_config.transfer_group_index_by_layer,
            layer_meta_tensors={
                name: serialize_layer_meta_tensors(_state_views(spec, caches[name]))
                for name, spec in worker._layer_specs.items()
                if isinstance(spec, MambaSpec)
            },
            hisparse_pd=True,
            hisparse_host=any(r.memory == "DRAM" for r in regions),
            region_block_sizes=[r.block_size for r in regions],
            region_pages_per_block=[r.pages_per_block for r in regions],
            region_page_strides=[r.page_stride for r in regions],
            region_token_sizes=[r.token_size for r in regions],
            region_kernel_elements=[
                r.kernel_elements or r.pages_per_block for r in regions
            ],
            region_kernel_strides=[r.kernel_stride or r.block_stride for r in regions],
        )
        all_rows, is_dram, _, split = self.descriptors(metadata)
        for memory in split:
            registration = [
                value for (*_, kind), value in registrations.items() if kind == memory
            ]
            descs = worker.nixl_wrapper.get_reg_descs(registration, memory)
            worker.nixl_wrapper.register_memory(descs, backends=worker.nixl_backends)
            worker._registered_descs.append(descs)
        worker._mixed_mem_types = bool(is_dram.any())
        from vllm.v1.hisparse.runtime import get_hisparse_host_leader_rank

        worker._skip_dram_xfer = (
            metadata.hisparse_host
            and worker.kv_cache_config.hisparse_shared_host_pool
            and worker.tp_rank
            != get_hisparse_host_leader_rank(worker.vllm_config, worker.tp_rank)
        )
        worker.device_kv_caches = caches
        worker.src_blocks_data = all_rows
        worker.region_names = metadata.region_names
        worker.region_num_blocks = metadata.region_num_blocks
        worker.region_group_ids = metadata.region_group_ids
        worker.region_mem_types = metadata.region_mem_types
        worker.block_len_per_layer = metadata.block_lens
        worker.block_stride_per_layer = metadata.block_strides
        worker._region_is_mla = [
            not isinstance(worker._layer_specs[r.layer], MambaSpec) for r in regions
        ]
        worker._set_region_layers(metadata.region_members)
        worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank] = (
            metadata.kv_caches_base_addr
        )
        worker.dst_num_blocks[worker.engine_id] = worker.num_blocks
        worker.num_regions = len(regions)
        worker.num_descs = sum(r.count for r in regions)
        metadata.agent_metadata = worker.nixl_wrapper.get_agent_metadata()
        worker.xfer_handshake_metadata = NixlHandshakePayload(
            compatibility_hash=compatibility_hash,
            agent_metadata_bytes=msgspec.msgpack.encode(metadata),
        )
        self.local = metadata

    def add_remote(self, metadata, rank, tp_size, dcp_size, pp_rank, pp_size):
        worker, local = self.worker, self.local
        assert local.region_names is not None
        assert local.region_group_ids is not None

        def require_admission(field, local_value, remote_value, valid, expected=None):
            if not valid:
                detail = f", expected={expected!r}" if expected is not None else ""
                raise ValueError(
                    f"hisparse_pd admission mismatch for {field}: "
                    f"local={local_value!r}, remote={remote_value!r}{detail}"
                )

        require_admission(
            "hisparse_pd",
            local.hisparse_pd,
            metadata.hisparse_pd,
            local.hisparse_pd and metadata.hisparse_pd,
            True,
        )
        require_admission(
            "hisparse_host",
            local.hisparse_host,
            metadata.hisparse_host,
            local.hisparse_host != metadata.hisparse_host,
            "exactly one endpoint is HiSparse",
        )
        if local.hisparse_host:
            require_admission(
                "cache_dtype (remote is not advertised)",
                worker.vllm_config.cache_config.cache_dtype,
                "not advertised",
                worker.vllm_config.cache_config.cache_dtype == "nvfp4",
                "nvfp4",
            )
            require_admission(
                "kv_cache_layout",
                local.kv_cache_layout,
                metadata.kv_cache_layout,
                local.kv_cache_layout in ("BLHNC", "BLNHC")
                and metadata.kv_cache_layout in ("LBHNC", "BLHNC", "BLNHC"),
                "local='BLHNC' or 'BLNHC', remote='LBHNC', 'BLHNC' or 'BLNHC'",
            )
        require_admission(
            "tp_size",
            worker.world_size,
            tp_size,
            tp_size > 0
            and (tp_size % worker.world_size == 0 or worker.world_size % tp_size == 0),
            worker.world_size,
        )
        require_admission(
            "rank",
            worker.tp_rank,
            rank,
            rank in worker.transfer_topo.handshake_target_ranks(tp_size),
            "overlapping rank",
        )
        require_admission("dcp_size", 1, dcp_size, dcp_size == 1, 1)
        require_admission(
            "remote_dcp_size", 1, metadata.dcp_size, metadata.dcp_size == 1, 1
        )
        require_admission(
            "remote_pcp_size", 1, metadata.pcp_size, metadata.pcp_size == 1, 1
        )
        require_admission("pp_size", 1, pp_size, pp_size == 1, 1)
        require_admission("pp_rank", 0, pp_rank, pp_rank == 0, 0)
        require_admission(
            "block_size",
            worker.block_size,
            metadata.block_size,
            metadata.block_size == worker.block_size,
            worker.block_size,
        )
        require_admission(
            "physical_blocks_per_group",
            worker._physical_blocks_per_group,
            metadata.physical_blocks_per_group,
            bool(metadata.physical_blocks_per_group),
            "non-empty",
        )
        require_admission(
            "region_names",
            local.region_names,
            metadata.region_names,
            metadata.region_names == local.region_names,
            local.region_names,
        )
        fields = (
            metadata.block_lens,
            metadata.kv_caches_base_addr,
            metadata.block_strides,
            metadata.region_num_blocks,
            metadata.region_group_ids,
            metadata.region_mem_types,
            metadata.region_members,
            metadata.region_block_sizes,
            metadata.region_pages_per_block,
            metadata.region_page_strides,
            metadata.region_token_sizes,
            metadata.region_kernel_elements,
            metadata.region_kernel_strides,
        )
        if any(
            values is None or len(values) != len(local.region_names)
            for values in fields
        ):
            raise ValueError("hisparse_pd peer region metadata is incomplete")

        def global_views(serialized, size):
            result = {}
            for layer, components in serialized.items():
                views = deserialize_layer_meta_tensors(components)
                result[layer] = {}
                for component, view in views.items():
                    if not view.is_contiguous():
                        raise ValueError("hisparse_pd requires contiguous state views")
                    shape = list(view.shape)
                    shape[_LAYER_DIM_H] *= size
                    result[layer][component] = (view.storage_offset() * size, shape)
            return result

        require_admission(
            "layer_meta_tensors",
            local.layer_meta_tensors,
            metadata.layer_meta_tensors,
            global_views(local.layer_meta_tensors, worker.world_size)
            == global_views(metadata.layer_meta_tensors, tp_size),
            "matching global state views",
        )
        state_ranges = {}
        for name, serialized in local.layer_meta_tensors.items():
            views = deserialize_layer_meta_tensors(serialized)
            remote_views = deserialize_layer_meta_tensors(
                metadata.layer_meta_tensors[name]
            )
            for component, view in views.items():
                paired = pair_shards(
                    {component: view},
                    worker.world_size,
                    worker.tp_rank,
                    {component: remote_views[component]},
                    tp_size,
                    receiving=True,
                )
                state_ranges[f"{name}#{component}"] = contiguous_byte_ranges(
                    paired.get(rank, [])
                )

        def require(i, field, valid, expected):
            if not valid:
                raise ValueError(
                    "hisparse_pd peer has unsupported region geometry: "
                    f"region {i} ({metadata.region_names[i]}), {field}: "
                    f"remote={getattr(metadata, field)[i]!r}, "
                    f"local={getattr(local, field)[i]!r}, expected={expected}"
                )

        for i, name in enumerate(metadata.region_names):
            width, ratio, count = (
                metadata.region_block_sizes[i],
                metadata.region_pages_per_block[i],
                metadata.region_num_blocks[i],
            )
            page_stride, length, stride = (
                metadata.region_page_strides[i],
                metadata.block_lens[i],
                metadata.block_strides[i],
            )
            spec = worker._layer_specs[name.split("#", 1)[0]]
            state = isinstance(spec, MambaSpec)
            token_size = metadata.region_token_sizes[i]
            elements = metadata.region_kernel_elements[i]
            kernel_stride = metadata.region_kernel_strides[i]
            host_core = not state and not isinstance(spec, MLAAttentionSpec)
            packed = name.endswith("#packed")

            if state:
                layer, component = name.split("#", 1)
                remote_view = deserialize_layer_meta_tensors(
                    metadata.layer_meta_tensors[layer]
                )[component]
                require(
                    i,
                    "block_lens",
                    length == remote_view.numel() and len(state_ranges[name]) == 1,
                    "one contiguous paired state component range",
                )
            else:
                require(
                    i, "block_lens", length == local.block_lens[i], local.block_lens[i]
                )
            require(
                i,
                "region_block_sizes",
                width > 0 and width % PAGE == 0,
                f"positive multiple of {PAGE}",
            )
            require(i, "region_token_sizes", token_size == PAGE, PAGE)
            expected_ratio = 1 if state else width // token_size
            require(
                i, "region_pages_per_block", ratio == expected_ratio, expected_ratio
            )
            require(
                i,
                "region_kernel_elements",
                elements > 0 and ratio % elements == 0,
                f"positive divisor of {ratio}",
            )
            require(
                i,
                "region_num_blocks",
                count > 0 and count % ratio == 0,
                f"positive multiple of {ratio}",
            )
            page_bytes = token_size * 288 if packed else length
            require(
                i,
                "block_lens" if packed else "region_page_strides",
                length == page_bytes if packed else page_stride >= length,
                page_bytes if packed else f">= {length}",
            )
            if packed:
                require(
                    i,
                    "region_page_strides",
                    page_stride >= page_bytes,
                    f">= {page_bytes}",
                )
                require(
                    i,
                    "region_kernel_strides",
                    kernel_stride >= page_bytes,
                    f">= {page_bytes}",
                )
                block_span = (ratio - 1) * page_stride + length
            else:
                kernel_span = (elements - 1) * page_stride + length
                require(
                    i,
                    "region_kernel_strides",
                    kernel_stride >= kernel_span,
                    f">= {kernel_span}",
                )
                block_span = (ratio // elements - 1) * kernel_stride + kernel_span
            require(i, "block_strides", stride >= block_span, f">= {block_span}")
            require(
                i, "kv_caches_base_addr", metadata.kv_caches_base_addr[i] > 0, "> 0"
            )
            require(i, "region_group_ids", metadata.region_group_ids[i] >= 0, ">= 0")
            memory = (
                "DRAM"
                if host_core and metadata.hisparse_host
                else worker.nixl_memory_type
            )
            require(
                i, "region_mem_types", metadata.region_mem_types[i] == memory, memory
            )
            require(
                i,
                "region_members",
                metadata.region_members[i] == local.region_members[i],
                local.region_members[i],
            )
        paired = []
        for endpoint, side in ((local, 0), (metadata, 1)):
            bases = list(endpoint.kv_caches_base_addr)
            lengths = list(endpoint.block_lens)
            for i, name in enumerate(local.region_names):
                if name not in state_ranges:
                    continue
                offset, length = state_ranges[name][0][side], state_ranges[name][0][2]
                layer, component = name.split("#", 1)
                base_offset = endpoint.layer_meta_tensors[layer][component][0]
                bases[i] += offset - base_offset
                lengths[i] = length
            paired.append(
                replace(endpoint, kv_caches_base_addr=bases, block_lens=lengths)
            )
        paired_local, paired_remote = paired
        if (0, rank) in worker._remote_agents.get(metadata.engine_id, {}):
            if self.remote[metadata.engine_id][rank] != metadata:
                raise ValueError("hisparse_pd peer changed a live registration")
            return worker._remote_agents[metadata.engine_id][0, rank]
        for peer in self.remote.get(metadata.engine_id, {}).values():
            if metadata.region_group_ids != peer.region_group_ids:
                raise ValueError("hisparse_pd peer ranks disagree on cache groups")
        pairs = [(i, i, group) for i, group in enumerate(local.region_group_ids)]
        remote_groups = list(range(len(worker._group_spec_types)))
        for i, group in enumerate(local.region_group_ids):
            remote_groups[group] = metadata.region_group_ids[i]
        _, is_dram, positions, rows = self.descriptors(paired_remote)
        _, local_dram, local_positions, local_rows = self.descriptors(paired_local)
        handles = {}
        agent = worker.nixl_wrapper.add_remote_agent(metadata.agent_metadata)
        local_key = None
        try:
            for memory, data in rows.items():
                handles[memory] = self.prepare_dlist(agent, data, memory)
            local_key, local_descs = self._acquire_local_descs(
                local_rows, local_dram, local_positions
            )
        except Exception:
            for handle in handles.values():
                self.release_dlist(handle)
            if local_key is not None:
                self._release_local_descs(local_key)
            worker.nixl_wrapper.remove_remote_agent(agent)
            raise

        worker._local_desc_lists[("hisparse_pd", metadata.engine_id, rank)] = (
            local_descs
        )
        self._local_desc_keys[(metadata.engine_id, rank)] = local_key
        stage = worker._add_remote_stage(metadata, pairs, 0, 1)
        stage.xfer_side_handles[rank] = handles[worker.nixl_memory_type]
        self.remote_descriptors.setdefault(metadata.engine_id, {})[rank] = (
            handles.get("DRAM"),
            is_dram,
            positions,
        )
        worker.transfer_topo.register_remote_engine(
            metadata.engine_id,
            EngineTransferInfo(
                remote_tp_size=tp_size,
                remote_block_size=PAGE,
                remote_block_len=metadata.block_lens[0],
                remote_physical_blocks_per_logical=1,
                remote_dcp_size=1,
            ),
        )
        worker.dst_num_blocks[metadata.engine_id] = metadata.num_blocks
        worker.remote_group_ids[metadata.engine_id] = remote_groups
        self.remote.setdefault(metadata.engine_id, {})[rank] = metadata
        with worker._handshake_lock:
            future = worker._handshake_futures.get(metadata.engine_id)
        if future is not None:

            def rollback(future):
                if future.exception() is None:
                    return
                engine = metadata.engine_id
                descs = worker._local_desc_lists.pop(
                    ("hisparse_pd", engine, rank), None
                )
                if descs is not None:
                    self._release_local_descs(self._local_desc_keys.pop((engine, rank)))
                for handle in handles.values():
                    self.release_dlist(handle)
                worker.nixl_wrapper.remove_remote_agent(agent)
                stage.xfer_side_handles.pop(rank, None)
                self.remote_descriptors[engine].pop(rank)
                self.remote[engine].pop(rank)
                if not self.remote[engine]:
                    self.remote.pop(engine)
                    self.remote_descriptors.pop(engine)
                    worker._remote_stages.pop(engine, None)
                    worker.remote_group_ids.pop(engine, None)
                    worker.dst_num_blocks.pop(engine, None)
                    worker.transfer_topo.unregister_remote_engine(engine)

            future.add_done_callback(rollback)
        return agent

    def remove_remote(self, engine):
        for handle, _, _ in self.remote_descriptors.pop(engine, {}).values():
            if handle is not None:
                self.release_dlist(handle)
        for rank in self.remote.pop(engine, {}):
            descs = self.worker._local_desc_lists.pop(
                ("hisparse_pd", engine, rank), None
            )
            if descs is not None:
                self._release_local_descs(self._local_desc_keys.pop((engine, rank)))

    def read(self, request_id, meta):
        worker = self.worker
        ranks = worker.transfer_topo.handshake_target_ranks(meta.tp_size)
        readers = worker.transfer_topo.dcp_consumer_count(meta.tp_size, 1)
        for rank in ranks:
            self.read_rank(request_id, meta, rank, ranks[0], readers)
            if request_id in worker._recv_failures:
                break

    def read_rank(self, request_id, meta, rank, replica_rank, readers):
        worker, local, remote_req = self.worker, self.local, meta.remote
        engine = remote_req.engine_id
        remote = self.remote[engine][rank]
        assert local.region_names is not None
        assert local.region_group_ids is not None
        assert local.region_num_blocks is not None
        assert remote.region_group_ids is not None
        assert remote.region_num_blocks is not None
        agent = worker._remote_agents[engine][0, rank]
        notification = f"{remote_req.request_id}:{readers}".encode()
        if not any(meta.local_block_ids):
            stage = worker._single_remote_stage(engine)
            worker._read_blocks(
                rank,
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                engine,
                request_id,
                remote_req.request_id,
                readers,
                meta.awaiting_kvs,
                stage,
            )
            return
        worker._recving_transfers.setdefault(request_id, [])
        try:
            if remote_req.num_tokens is None or remote_req.num_tokens <= 0:
                raise ValueError("hisparse_pd requires the exact remote token count")
            local_ids: list[int] = []
            remote_ids: list[int] = []
            local_offset = remote_offset = 0
            for i, name in enumerate(local.region_names):
                state = isinstance(
                    worker._layer_specs[name.split("#", 1)[0]], MambaSpec
                )
                if not state and rank != replica_rank:
                    local_offset += local.region_num_blocks[i]
                    remote_offset += remote.region_num_blocks[i]
                    continue
                local_group, remote_group = (
                    local.region_group_ids[i],
                    remote.region_group_ids[i],
                )
                lr, rr = (
                    local.region_pages_per_block[i],
                    remote.region_pages_per_block[i],
                )
                dst = [
                    block * lr + page
                    for block in meta.local_block_ids[local_group]
                    for page in range(lr)
                ]
                src = [
                    block * rr + page
                    for block in remote_req.block_ids[remote_group]
                    for page in range(rr)
                ]
                if state:
                    if len(dst) != 1 or len(src) != 1:
                        raise ValueError("hisparse_pd requires one running GDP state")
                else:
                    group_id = worker.kv_cache_config.transfer_group_ids[local_group]
                    start = meta.local_num_computed_blocks[group_id] * lr
                    end = cdiv(remote_req.num_tokens, local.region_token_sizes[i])
                    count = max(end - start, 0)
                    if len(dst) < count or len(src) < end:
                        raise ValueError(
                            "hisparse_pd pages do not cover the imported prefix"
                        )
                    dst, src = dst[:count], src[start:end]
                if any(
                    block < lr or block >= local.region_num_blocks[i] for block in dst
                ) or any(
                    block < rr or block >= remote.region_num_blocks[i] for block in src
                ):
                    raise ValueError("hisparse_pd block ID is outside its region")
                local_ids.extend(local_offset + block for block in dst)
                remote_ids.extend(remote_offset + block for block in src)
                local_offset += local.region_num_blocks[i]
                remote_offset += remote.region_num_blocks[i]
            dram_handle, is_dram, positions = self.remote_descriptors[engine][rank]
            worker._read_blocks_mixed(
                request_id=request_id,
                local_descs=worker._local_desc_lists[("hisparse_pd", engine, rank)],
                remote_xfer_side_handle=worker._single_remote_stage(
                    engine
                ).xfer_side_handles[rank],
                local_block_descs_ids=np.asarray(local_ids, dtype=np.int64),
                remote_block_descs_ids=np.asarray(remote_ids, dtype=np.int64),
                notif_agent=agent,
                notif_id=notification,
                remote_dram_handle=dram_handle,
                remote_desc_is_dram=is_dram,
                remote_desc_pos=positions,
            )
        except Exception as error:
            logger.exception("hisparse_pd import failed for %s", request_id)
            worker._handle_failed_transfer(
                request_id, None, worker._recv_failures, error=error
            )

    def finish_read(self, meta):
        from vllm.utils.torch_utils import async_tensor_h2d, nvfp4_split_data_scale

        if self.worker.vllm_config.cache_config.cache_dtype != "nvfp4":
            return
        local, config = self.local, self.worker.kv_cache_config
        if local.hisparse_host and self.worker._skip_dram_xfer:
            return
        assert local.region_names is not None and local.region_group_ids is not None
        assert local.region_num_blocks is not None
        for i, name in enumerate(local.region_names):
            if not name.endswith("#packed"):
                continue
            group = local.region_group_ids[i]
            ratio = local.region_block_sizes[i] // PAGE
            start = (
                meta.local_num_computed_blocks[config.transfer_group_ids[group]] * ratio
            )
            count = max(cdiv(meta.remote.num_tokens, PAGE) - start, 0)
            pages = [
                block * ratio + page
                for block in meta.local_block_ids[group]
                for page in range(ratio)
            ][:count]
            cache = self.worker.device_kv_caches[name.split("#", 1)[0]]
            manager_view = local.hisparse_host or cache.shape[1:] == (
                1,
                ratio * PAGE,
                288,
            )
            if local.hisparse_host:
                cache = cache.as_strided(
                    (local.region_num_blocks[i] // ratio, ratio, 2, PAGE, 144),
                    (local.block_strides[i], PAGE * 288, PAGE * 144, 144, 1),
                )
            elif manager_view:
                cache = cache.view(cache.shape[0], ratio, 2, PAGE, 144)
            # Repack in place with at most 256 pages per buffer.
            for offset in range(0, len(pages), 256):
                chunk = pages[offset : offset + 256]
                ids = async_tensor_h2d(chunk, device=cache.device, dtype=torch.int64)
                indices = (ids // ratio, ids % ratio) if manager_view else ids
                packed = cache[indices]
                converted = torch.empty_like(packed)
                rows = (converted if local.hisparse_host else packed).view(
                    -1, PAGE, 288
                )
                native = packed if local.hisparse_host else converted
                if local.hisparse_host:
                    swizzle_nvfp4_v_scales(
                        native, list(range(len(chunk))), inverse=True
                    )
                for side in range(2):
                    data, scales = nvfp4_split_data_scale(native[:, side : side + 1])
                    row_data = rows[..., side * 144 : side * 144 + 128]
                    row_scales = rows[..., side * 144 + 128 : (side + 1) * 144]
                    if local.hisparse_host:
                        row_data.copy_(data[:, 0])
                        row_scales.copy_(scales.view(torch.uint8)[:, 0])
                    else:
                        data[:, 0].copy_(row_data)
                        scales.view(torch.uint8)[:, 0].copy_(row_scales)
                if not local.hisparse_host:
                    swizzle_nvfp4_v_scales(native, list(range(len(chunk))))
                cache[indices] = converted
