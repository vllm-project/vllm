# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections import defaultdict
from itertools import groupby
from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _get_layer_block_stride,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
)


class GlmLoopKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Allocate TP-owned MLA KV without changing logical cache groups."""

    supports_extensible_kv_cache: ClassVar[bool] = False

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        tp = vllm_config.parallel_config.tensor_parallel_size
        tensors = []
        block_stride = 0
        transport_page = 0
        for group in kv_cache_groups:
            has_prefix = not issubclass(group.manager_cls, SlidingWindowManager)
            buckets: dict[KVCacheSpec, list[str]] = defaultdict(list)
            for name, spec in group.kv_cache_specs.items():
                buckets[spec].append(name)
            offset = 0
            for spec, names in buckets.items():
                page = _get_layer_block_stride(spec)
                if not (
                    isinstance(spec, MLAAttentionSpec)
                    and all(name.endswith(".self_attn.attn") for name in names)
                ):
                    tensors.append(
                        KVCacheTensor(
                            size=0,
                            layers=names,
                            layer_stride=page,
                            block_stride=page,
                            offset=offset,
                        )
                    )
                    offset += page * len(names)
                    continue
                transport_page = max(transport_page, page)
                owners = [extract_layer_index(name) % tp for name in names]
                owned_slots = max(owners.count(rank) for rank in range(tp))
                current = offset + owned_slots * page
                prefix = (current + 2 * page, current + 3 * page)
                used = [0] * tp
                for name, owner in zip(names, owners):
                    slot = extract_layer_index(name)
                    tensors.append(
                        KVCacheTensor(
                            size=0,
                            layers=[name],
                            layer_stride=page,
                            block_stride=page,
                            offset=offset + used[owner] * page,
                            tp_owner_rank=owner,
                            tp_remote_offset=current + (slot % 2) * page,
                            tp_prefix_offsets=prefix if has_prefix else None,
                        )
                    )
                    used[owner] += 1
                offset = current + (4 if has_prefix else 2) * page
            # Cache groups use disjoint block IDs.
            block_stride = max(block_stride, offset)
        alignment = math.lcm(
            *(
                spec.get_block_stride_alignment()
                for group in kv_cache_groups
                for spec in group.kv_cache_specs.values()
            )
        )
        block_stride = round_up(block_stride, alignment)
        for tensor in tensors:
            tensor.block_stride = block_stride
            tensor.size = (block_stride + transport_page) * num_blocks
            if tensor.tp_owner_rank is not None:
                tensor.tp_transfer_offset = block_stride * num_blocks
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )


def active_block_ranges(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_lens: torch.Tensor,
    block_size: int,
    window: int | None,
) -> list[tuple[int, int]]:
    """Union the batch's live pages into contiguous physical block ranges."""
    pages = set()
    for table, length, query in zip(
        block_table.tolist(), seq_lens.tolist(), query_lens.tolist()
    ):
        start = 0 if window is None else max(0, length - query - window + 1)
        pages.update(
            table[start // block_size : (length + block_size - 1) // block_size]
        )
    pages.discard(0)  # Block 0 is reserved by the scheduler.
    return [
        (run[0], run[-1] + 1)
        for _, values in groupby(enumerate(sorted(pages)), lambda x: x[1] - x[0])
        if (run := [value for _, value in values])
    ]


def gather_rows(rows: torch.Tensor, indices: torch.Tensor, out: torch.Tensor) -> None:
    """`out[i] = rows[indices.flatten()[i]]`, with -1 lanes reading row 0."""
    torch.index_select(rows, 0, indices.reshape(-1).clamp(min=0), out=out)


def staged_indices(indices: torch.Tensor, start: int) -> torch.Tensor:
    """Row numbers of `gather_rows`' output placed at row `start`."""
    tokens, width = indices.shape
    local = torch.arange(
        start, start + tokens * width, dtype=torch.int32, device=indices.device
    ).view(tokens, width)
    return torch.where(indices >= 0, local, -1)


class GlmLoopKVShards:
    """Bring TP-owned KV to the ranks that read it.

    A decode-only step sends just the rows each token's sparse attention reads
    (`rows`), in order on the compute stream, so it needs no host
    synchronization. Other steps prefetch the batch's live pages into
    separate current and prefix rings.
    """

    def __init__(
        self,
        config: KVCacheConfig,
        caches: dict[str, torch.Tensor],
        prefix_views: dict[str, tuple[torch.Tensor, torch.Tensor]],
        transfer_views: dict[str, torch.Tensor],
        layers: dict,
    ) -> None:
        self.tp = get_tp_group()
        self.comm = PyNcclCommunicator(
            self.tp.cpu_group, device=torch.accelerator.current_device_index()
        )
        if not self.comm.available:
            raise RuntimeError("GLM Loop KV prefetch requires PyNCCL")
        self.stream = torch.cuda.Stream()
        self.caches = {name: cache.squeeze(1) for name, cache in caches.items()}
        self.prefix_views = {
            name: (views[0].squeeze(1), views[1].squeeze(1))
            for name, views in prefix_views.items()
        }
        self.transfer_views = {
            name: view.squeeze(1) for name, view in transfer_views.items()
        }
        self.owners = {
            t.layers[0]: t.tp_owner_rank
            for t in config.kv_cache_tensors
            if t.tp_owner_rank is not None
        }
        self.names = sorted(self.owners, key=extract_layer_index)
        self.layers = layers
        self.group_ids = {
            name: i
            for i, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }
        self.windows = {
            name: getattr(layers[name], "sliding_window", None) for name in self.names
        }
        staging = next(iter(self.transfer_views.values()))
        self.staging_rows = staging.view(-1, staging.shape[-1])
        self.row_mode = False
        self._row_offset = 0
        self.context: ForwardContext | None = None
        self.pending: dict[tuple[str, str], torch.cuda.Event] = {}
        self.ranges: dict[int, list[tuple[int, int]]] = {}
        for name in self.names:
            layers[name].loop_kv_shards = self

    def _ranges(self, name: str) -> list[tuple[int, int]]:
        group = self.group_ids[name]
        if group not in self.ranges:
            md, *_ = get_attention_context(name)
            assert md is not None
            lengths = md.seq_lens[: md.num_reqs].cpu()
            queries = md.query_start_loc[: md.num_reqs + 1].cpu().diff()
            self.ranges[group] = active_block_ranges(
                md.block_table[: md.num_reqs].cpu(),
                lengths,
                queries,
                md.block_size,
                self.windows[name],
            )
        return self.ranges[group]

    def _prefetch(self, source: str, consumer: str, prefix: bool) -> None:
        key = (consumer, "prefix" if prefix else "current")
        if key in self.pending:
            return
        owner = self.owners[source]
        ranges = self._ranges(source)
        cache = self.caches[source]
        if prefix and self.tp.rank_in_group != owner:
            cache = self.prefix_views[source][extract_layer_index(consumer) % 2]
        staging = self.transfer_views[source]
        assert staging.is_contiguous()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            count = sum(last - first for first, last in ranges)
            offset = 0
            for first, last in ranges:
                if self.tp.rank_in_group == owner:
                    staging[offset : offset + last - first].copy_(cache[first:last])
                offset += last - first
            if count:
                self.comm.broadcast(staging[:count], src=owner, stream=self.stream)
            offset = 0
            for first, last in ranges:
                if self.tp.rank_in_group != owner:
                    cache[first:last].copy_(staging[offset : offset + last - first])
                offset += last - first
            ready = torch.cuda.Event()
            ready.record(self.stream)
        self.pending[key] = ready

    def _schedule(self, consumer: str, completed_before: int) -> None:
        source = getattr(self.layers[consumer], "loop_source_layer_name", None)
        if source is not None and extract_layer_index(source) < completed_before:
            self._prefetch(source, consumer, True)
        self._prefetch(consumer, consumer, False)

    def before_layer(self, name: str) -> None:
        context = get_forward_context()
        if context.attn_metadata is None:
            return
        if self.context is not context:
            self.context = context
            self.pending.clear()
            self.ranges.clear()
            self.row_mode = self._rows_fit()
        if self.row_mode:
            self._row_offset = 0
            return
        slot = extract_layer_index(name)
        self._schedule(name, slot)
        main = torch.cuda.current_stream()
        for bank in ("prefix", "current"):
            event = self.pending.get((name, bank))
            if event is not None:
                main.wait_event(event)
        index = self.names.index(name)
        if index + 1 < len(self.names):
            self._schedule(self.names[index + 1], slot)

    def finish_attention(self) -> None:
        """Complete prefetch to avoid allocator waits across TP communicators."""
        if not self.row_mode:
            self.stream.synchronize()

    def _rows_fit(self) -> bool:
        """Whether every layer of this step attends through `rows`."""
        rows = 0
        for name in self.names:
            md, *_ = get_attention_context(name)
            layer = self.layers[name]
            if md is None or not layer.row_transfer_ready(md):
                return False
            rows = max(rows, md.num_actual_tokens * layer.row_transfer_width())
        return rows <= self.staging_rows.shape[0]

    def rows(
        self, name: str, rows: torch.Tensor, indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(rows, indices)` holding layer `name`'s KV rows `indices` on
        this rank: the owner's cache, or the rows it gathered and broadcast."""
        count = indices.numel()
        start = self._row_offset
        self._row_offset += count
        owner = self.owners[name]
        staging = self.staging_rows[start : start + count]
        if self.tp.rank_in_group == owner:
            gather_rows(rows, indices, staging)
        if count:
            self.comm.broadcast(staging, src=owner, stream=torch.cuda.current_stream())
        if self.tp.rank_in_group == owner:
            return rows, indices
        return self.staging_rows, staged_indices(indices, start)

    def prefix_cache(self, source: str, consumer: str) -> torch.Tensor:
        if self.tp.rank_in_group == self.owners[source]:
            return self.caches[source]
        return self.prefix_views[source][extract_layer_index(consumer) % 2]
