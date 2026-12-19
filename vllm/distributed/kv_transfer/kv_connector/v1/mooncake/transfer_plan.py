# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import ReqId
from vllm.logger import init_logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    MLAAttentionSpec,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroup

logger = init_logger(__name__)

BlockRuns = dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, ...]]

# Follow NIXL (`nixl/base_worker.py`): HMA packed pages can put more than one
# KV group on a single allocation. group_index=-1 flattens every group's block
# ids onto that region. Hybrid KV manager assigns distinct ids per group, so
# flatten does not copy the same block twice.
_SHARED_REGION_GROUP_ID = -1


@dataclass(frozen=True, slots=True)
class TransferRegion:
    layer_name: str
    layer_index: int
    base_addr: int
    block_len: int
    kv_block_len: int
    group_index: int = 0
    # Groups that share this allocation. Empty unless group_index is -1.
    shared_group_ids: tuple[int, ...] = ()
    # Byte offset of this view from the start of its block row.
    row_offset: int = 0


@dataclass(frozen=True)
class TransferRequest:
    """One request's blocks on the two sides of a transfer.

    Attributes:
        key: Request id that a failed transfer is reported with.
        src_block_ids: Per KV group, the blocks that hold the bytes.
        dst_block_ids: Per KV group, the blocks that receive them.

    """

    key: ReqId
    src_block_ids: list[list[int]]
    dst_block_ids: list[list[int]]


def _concat_transfer_arrays(chunks: list[NDArray[np.uint64]]) -> NDArray[np.uint64]:
    if not chunks:
        return np.empty(0, dtype=np.uint64)
    if len(chunks) == 1:
        return chunks[0]
    return np.concatenate(chunks)


def _block_ids_for_region(
    block_ids_by_group: list[list[int]],
    group_index: int,
    shared_group_ids: tuple[int, ...] = (),
) -> list[int]:
    """Follow NIXL `_block_ids_by_region`.

    -1 flattens only the groups that share this allocation. NIXL can flatten
    every group because its packed flag means they all share one storage;
    Mooncake can still have a separate Mamba group in the same request.
    """
    if group_index == _SHARED_REGION_GROUP_ID:
        assert shared_group_ids, "Shared packed region is missing its group ids."
        return list(
            itertools.chain.from_iterable(
                block_ids_by_group[group] for group in shared_group_ids
            )
        )
    assert 0 <= group_index < len(block_ids_by_group), (
        "Transfer region references a missing KV group."
    )
    return list(block_ids_by_group[group_index])


def _contiguous_runs(
    src_ids: np.ndarray, dst_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Start index and length of each run that steps by +1 on both sides."""
    assert len(src_ids) == len(dst_ids), "Source and destination ids must pair up."
    if len(src_ids) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    breaks = np.flatnonzero((np.diff(src_ids) != 1) | (np.diff(dst_ids) != 1)) + 1
    starts = np.concatenate(([0], breaks))
    return starts, np.diff(np.append(starts, len(src_ids)))


def _normalize_paired_block_order(
    src_ids: list[int], dst_ids: list[int]
) -> tuple[list[int], list[int]]:
    """Reverse jointly descending consecutive runs without changing block pairs."""
    if len(src_ids) < 2:
        return src_ids, dst_ids

    descending = (np.diff(np.asarray(src_ids, dtype=np.int64)) == -1) & (
        np.diff(np.asarray(dst_ids, dtype=np.int64)) == -1
    )
    if not descending.any():
        return src_ids, dst_ids
    if descending.all():
        return src_ids[::-1], dst_ids[::-1]

    boundaries = np.flatnonzero(np.diff(descending, prepend=False, append=False))
    src_ids, dst_ids = src_ids.copy(), dst_ids.copy()
    for start, stop in boundaries.reshape(-1, 2):
        # A run of descending edges covers one more block than edges.
        src_ids[start : stop + 1] = src_ids[start : stop + 1][::-1]
        dst_ids[start : stop + 1] = dst_ids[start : stop + 1][::-1]
    return src_ids, dst_ids


def _get_tp_ratio(local_tp_size: int, remote_tp_size: int) -> int:
    """Return the TP ratio used by heterogeneous TP transfer planning.

    Positive values mean one local rank maps into a larger remote KV region.
    Negative values mean one local rank must gather from multiple remote KV
    regions.
    """
    if local_tp_size >= remote_tp_size:
        assert local_tp_size % remote_tp_size == 0, (
            f"Local tensor parallel size {local_tp_size} is not divisible "
            f"by remote tensor parallel size {remote_tp_size}."
        )
        return local_tp_size // remote_tp_size

    assert remote_tp_size % local_tp_size == 0, (
        f"Remote tensor parallel size {remote_tp_size} is not divisible "
        f"by local tensor parallel size {local_tp_size}."
    )
    return -(remote_tp_size // local_tp_size)


def _expand_transfer_regions(
    base_addrs: list[int],
    block_lens: list[int],
    kv_block_lens: list[int],
    layer_names: list[str],
    layer_indices: list[int],
    group_indices: list[int] | None = None,
    shared_group_ids: list[tuple[int, ...]] | None = None,
    row_offsets: list[int] | None = None,
) -> list[TransferRegion]:
    """Expand registered KV tensors into the regions transferred by Mooncake."""
    assert (
        len(base_addrs)
        == len(block_lens)
        == len(kv_block_lens)
        == len(layer_names)
        == len(layer_indices)
    ), (
        "Mooncake transfer regions require matching metadata lengths, got "
        f"base_addrs={len(base_addrs)}, block_lens={len(block_lens)}, "
        f"kv_block_lens={len(kv_block_lens)}, "
        f"layer_names={len(layer_names)}, "
        f"layer_indices={len(layer_indices)}."
    )
    if group_indices is None:
        group_indices = [0] * len(layer_names)
    assert len(group_indices) == len(layer_names), (
        "Mooncake transfer regions require matching group metadata lengths, "
        f"got group_indices={len(group_indices)}, layer_names={len(layer_names)}."
    )
    if shared_group_ids is None:
        shared_group_ids = [() for _ in layer_names]
    assert len(shared_group_ids) == len(layer_names)
    # Missing offsets must not look like row starts, or every run would be
    # promoted to the full row.
    if row_offsets is None:
        row_offsets = [-1] * len(layer_names)
    assert len(row_offsets) == len(layer_names)
    regions: list[TransferRegion] = []
    for (
        base_addr,
        block_len,
        kv_block_len,
        layer_name,
        layer_index,
        group_index,
        region_groups,
        row_offset,
    ) in zip(
        base_addrs,
        block_lens,
        kv_block_lens,
        layer_names,
        layer_indices,
        group_indices,
        shared_group_ids,
        row_offsets,
    ):
        regions.append(
            TransferRegion(
                layer_name=layer_name,
                layer_index=layer_index,
                base_addr=base_addr,
                block_len=block_len,
                kv_block_len=kv_block_len,
                group_index=group_index,
                shared_group_ids=region_groups,
                row_offset=row_offset,
            )
        )
    return regions


def _compute_sender_transfer_plan(
    local_tp_rank: int,
    local_tp_size: int,
    remote_tp_rank: int,
    remote_tp_size: int,
    local_kv_block_len: int,
    remote_kv_block_len: int,
    producer_cache_replicated: bool,
    total_num_kv_heads: int | None = None,
) -> tuple[bool, int, int, int]:
    """Plan one producer-rank to one consumer-rank copy for heterogeneous TP."""
    tp_ratio = _get_tp_ratio(local_tp_size, remote_tp_size)

    if tp_ratio == 1:
        return True, 0, 0, local_kv_block_len

    if total_num_kv_heads is not None:
        consumer_cache_replicated = remote_tp_size > total_num_kv_heads
        if producer_cache_replicated != consumer_cache_replicated:
            local_head_count = max(total_num_kv_heads // local_tp_size, 1)
            local_replica_count = max(local_tp_size // total_num_kv_heads, 1)

            local_head = local_tp_rank * total_num_kv_heads // local_tp_size
            remote_head = remote_tp_rank * total_num_kv_heads // remote_tp_size
            bytes_per_head = local_kv_block_len // local_head_count

            return (
                local_tp_rank % local_replica_count == 0,
                max(remote_head - local_head, 0) * bytes_per_head,
                max(local_head - remote_head, 0) * bytes_per_head,
                bytes_per_head,
            )

    if tp_ratio > 0:
        if producer_cache_replicated:
            return local_tp_rank % tp_ratio == 0, 0, 0, local_kv_block_len
        return (
            True,
            0,
            (local_tp_rank % tp_ratio) * local_kv_block_len,
            local_kv_block_len,
        )

    if producer_cache_replicated:
        return True, 0, 0, local_kv_block_len

    ratio_abs = -tp_ratio
    return (
        True,
        (remote_tp_rank % ratio_abs) * remote_kv_block_len,
        0,
        remote_kv_block_len,
    )


def _can_coalesce_block_transfers(
    local_region_block_len: int,
    remote_region_block_len: int,
    src_region_offset: int,
    dst_region_offset: int,
    transfer_len: int,
) -> bool:
    """Whether a contiguous block group can be emitted as one larger copy."""
    return (
        src_region_offset == 0
        and dst_region_offset == 0
        and transfer_len == local_region_block_len
        and transfer_len == remote_region_block_len
    )


def _validate_asymmetric_region_lengths(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    local_tp_size: int,
    remote_tp_size: int,
    producer_cache_replicated: bool,
    total_num_kv_heads: int | None = None,
) -> str | None:
    """Validate transfer-region metadata for a fixed producer/consumer pair.

    This checks registered KV regions, not per-request block counts. A region
    corresponds to one registered KV tensor, or one K/V half after expansion
    for layouts that store K and V together.
    """
    if len(local_regions) != len(remote_regions):
        return (
            "Mooncake asymmetric TP requires matching KV region counts between "
            "producer and consumer."
        )

    if total_num_kv_heads is not None:
        # TP ranks beyond the KV-head count replicate existing shards.
        local_tp_size = min(local_tp_size, total_num_kv_heads)
        remote_tp_size = min(remote_tp_size, total_num_kv_heads)
    elif producer_cache_replicated:
        return None

    tp_ratio = _get_tp_ratio(local_tp_size, remote_tp_size)
    for idx, (local_region, remote_region) in enumerate(
        zip(local_regions, remote_regions)
    ):
        if tp_ratio == 1:
            if local_region.kv_block_len != remote_region.kv_block_len:
                return (
                    "Mooncake KV region length mismatch for homogeneous TP at "
                    f"region {idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}."
                )
        elif tp_ratio > 0:
            if remote_region.kv_block_len != local_region.kv_block_len * tp_ratio:
                return (
                    "Mooncake destination KV region length does not match the "
                    "producer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )
        else:
            ratio_abs = -tp_ratio
            if local_region.kv_block_len != remote_region.kv_block_len * ratio_abs:
                return (
                    "Mooncake source KV region length does not match the "
                    "consumer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )

    return None


def validate_region_mapped_layout(
    source_regions: Sequence[TransferRegion],
    destination_regions: Sequence[TransferRegion],
    *,
    local_pp_size: int,
    remote_pp_size: int,
    blocks_per_logical: Sequence[int],
    use_mla: bool,
    layer_specs: Mapping[str, KVCacheSpec],
) -> str | None:
    """Validate endpoints before region-mapped (different-group) transfers."""
    if (
        local_pp_size != 1
        or remote_pp_size != 1
        or any(ratio != 1 for ratio in blocks_per_logical)
        or not use_mla
    ):
        return "Region-mapped imports require PP1 and unsplit MLA pages"
    if len(source_regions) != len(destination_regions):
        return "Region-mapped imports require the same layers on both endpoints"
    for region in (*source_regions, *destination_regions):
        if region.group_index < 0 or region.shared_group_ids not in (
            (),
            (region.group_index,),
        ):
            return "Region-mapped imports do not support opaque multi-group regions"
    source_by_name = {region.layer_name: region for region in source_regions}
    if len(source_by_name) != len(source_regions):
        return "Region-mapped MLA imports require one region per layer"
    for destination in destination_regions:
        source = source_by_name.get(destination.layer_name)
        if source is None:
            return "Destination has no matching producer layer"
        if source.kv_block_len != destination.kv_block_len:
            return (
                "Region-mapped source and destination payloads differ "
                f"for layer {destination.layer_name}: "
                f"source={source.kv_block_len}, "
                f"destination={destination.kv_block_len}"
            )
        spec = layer_specs[source.layer_name]
        if not isinstance(spec, MLAAttentionSpec):
            return "Region-mapped imports require MLA layers"
    return None


def validate_head_resharding_layout(
    local_tp_size: int,
    remote_tp_size: int,
    local_regions: Sequence[TransferRegion],
    *,
    total_num_kv_heads: int | None,
    layer_specs: Mapping[str, KVCacheSpec],
) -> str | None:
    """Reject unsupported layouts before splitting or gathering KV heads."""
    if total_num_kv_heads is None:
        return None
    if min(local_tp_size, total_num_kv_heads) == min(
        remote_tp_size, total_num_kv_heads
    ):
        return None

    for region in local_regions:
        spec = layer_specs[region.layer_name]
        if not isinstance(spec, AttentionSpec):
            continue
        if spec.page_size_bytes > spec.unpadded_page_size_bytes:
            return (
                "Mooncake KV-head re-sharding is not supported for padded "
                f"KV pages (layer {region.layer_name})."
            )
        if spec.kv_quant_mode.is_nvfp4:
            return "Mooncake KV-head re-sharding is not supported for NVFP4 KV cache."
    return None


def _align_transfer_regions(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    *,
    allow_partial_layers: bool = False,
) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
    """Align KV transfer regions by registered layer-name occurrence.

    PP shards own different layer subsets. Positional matching is therefore
    wrong once producer and consumer have different PP layouts. Multiple
    registered transfer buffers for the same layer are represented by repeated
    layer names and matched by occurrence order.
    """

    def keyed_regions(
        regions: list[TransferRegion],
    ) -> list[tuple[tuple[str, int], TransferRegion]]:
        counts: dict[str, int] = defaultdict(int)
        keyed: list[tuple[tuple[str, int], TransferRegion]] = []
        for region in regions:
            occurrence = counts[region.layer_name]
            counts[region.layer_name] += 1
            keyed.append(((region.layer_name, occurrence), region))
        return keyed

    local_keyed = keyed_regions(local_regions)
    remote_keyed = keyed_regions(remote_regions)
    remote_by_key = dict(remote_keyed)
    aligned_local: list[TransferRegion] = []
    aligned_remote: list[TransferRegion] = []
    for key, local_region in local_keyed:
        remote_region = remote_by_key.get(key)
        if remote_region is None:
            if (
                allow_partial_layers
                and (local_region.layer_name, 0) not in remote_by_key
            ):
                continue
            return (
                [],
                [],
                (
                    "Mooncake producer registered layer has no matching "
                    f"consumer occurrence: {key[0]} occurrence {key[1]}."
                ),
            )
        if local_region.layer_index != remote_region.layer_index:
            return (
                [],
                [],
                (
                    "Mooncake registered layer index mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.layer_index}, consumer="
                    f"{remote_region.layer_index}."
                ),
            )
        aligned_local.append(local_region)
        aligned_remote.append(remote_region)

    return aligned_local, aligned_remote, None


def _groups_match(
    local_regions: Sequence[TransferRegion],
    remote_regions: Sequence[TransferRegion],
) -> bool:
    """Whether paired regions can use the ordinary group-indexed planner."""
    return all(
        local.group_index == remote.group_index
        and (
            not local.shared_group_ids
            or not remote.shared_group_ids
            or local.shared_group_ids == remote.shared_group_ids
        )
        for local, remote in zip(local_regions, remote_regions)
    )


def _coalesce_contiguous_transfer_regions(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    *,
    promote_full_row: bool = False,
) -> tuple[list[TransferRegion], list[TransferRegion]]:
    """Merge aligned packed slices that are adjacent on both sides.

    Page-contiguous views stay addressable by layer name for hetero PP
    (#56033). KV groups overlay one row and must stay separate: each group
    owns a different block-id space. A run that starts at row offset 0 is
    lifted to the full row so consecutive blocks can coalesce.
    """
    if len(local_regions) != len(remote_regions):
        return local_regions, remote_regions

    def adjacent(
        run_start: TransferRegion, prev: TransferRegion, nxt: TransferRegion
    ) -> bool:
        # Page padding sits between unpadded payloads. Allow that gap, but
        # keep the whole run inside the row that `run_start` began. Anchoring
        # on `prev` would slide the bound forward as the run grows.
        return (
            prev.group_index == nxt.group_index
            and prev.shared_group_ids == nxt.shared_group_ids
            and prev.block_len == nxt.block_len
            and prev.base_addr + prev.kv_block_len <= nxt.base_addr
            and nxt.base_addr + nxt.kv_block_len
            <= run_start.base_addr + run_start.block_len
        )

    def span(region: TransferRegion, kv_block_len: int) -> TransferRegion:
        return TransferRegion(
            layer_name=region.layer_name,
            layer_index=region.layer_index,
            base_addr=region.base_addr,
            block_len=region.block_len,
            kv_block_len=kv_block_len,
            group_index=region.group_index,
            shared_group_ids=region.shared_group_ids,
            row_offset=region.row_offset,
        )

    def promote(
        merged_local: list[TransferRegion], merged_remote: list[TransferRegion]
    ) -> tuple[list[TransferRegion], list[TransferRegion]]:
        if not promote_full_row:
            return merged_local, merged_remote
        # Each KV group overlays the row from offset 0. Promoting that run to
        # the full row copies bytes the group's block ids exclusively own.
        # Equal block_len is the row-structure check: both peers packed the
        # same stride, so row_offset does not need a second compare in align.
        promoted_local: list[TransferRegion] = []
        promoted_remote: list[TransferRegion] = []
        for local_region, remote_region in zip(merged_local, merged_remote):
            if (
                local_region.row_offset == 0
                and remote_region.row_offset == 0
                and local_region.block_len == remote_region.block_len
                and local_region.kv_block_len <= local_region.block_len
                and remote_region.kv_block_len <= remote_region.block_len
            ):
                promoted_local.append(span(local_region, local_region.block_len))
                promoted_remote.append(span(remote_region, remote_region.block_len))
            else:
                promoted_local.append(local_region)
                promoted_remote.append(remote_region)
        return promoted_local, promoted_remote

    if len(local_regions) <= 1:
        return promote(list(local_regions), list(remote_regions))

    merged_local: list[TransferRegion] = []
    merged_remote: list[TransferRegion] = []
    run_local = [local_regions[0]]
    run_remote = [remote_regions[0]]

    def flush() -> None:
        if len(run_local) == 1:
            merged_local.append(run_local[0])
            merged_remote.append(run_remote[0])
            return
        for merged, run in ((merged_local, run_local), (merged_remote, run_remote)):
            span_len = run[-1].base_addr + run[-1].kv_block_len - run[0].base_addr
            merged.append(span(run[0], span_len))

    for local_region, remote_region in zip(local_regions[1:], remote_regions[1:]):
        if adjacent(run_local[0], run_local[-1], local_region) and adjacent(
            run_remote[0], run_remote[-1], remote_region
        ):
            run_local.append(local_region)
            run_remote.append(remote_region)
            continue
        flush()
        run_local = [local_region]
        run_remote = [remote_region]
    flush()
    return promote(merged_local, merged_remote)


def _has_opaque_packed_row(
    row_offsets: list[int], kv_block_lens: list[int], block_lens: list[int]
) -> bool:
    """Branch B is one row-sized region at offset 0, so later layer names are gone.

    Page-contiguous views keep kv_block_len below the stride until promotion,
    and promotion happens after this handshake check.
    """
    if (
        not row_offsets
        or len(row_offsets) != len(kv_block_lens)
        or len(row_offsets) != len(block_lens)
    ):
        return False
    return any(
        offset == 0 and length == stride
        for offset, length, stride in zip(row_offsets, kv_block_lens, block_lens)
    )


def _pp_mismatch_hides_packed_layers(
    local_pp_size: int,
    remote_pp_size: int,
    *,
    local_has_opaque_row: bool,
    remote_row_offsets: list[int],
    remote_kv_block_lens: list[int],
    remote_block_lens: list[int],
) -> bool:
    """A row that dropped per-layer names cannot be aligned across PP sizes.

    Either side may be the one that collapsed the row. Matching PP still
    lines up, because both stages keep the same first layer name.
    """
    if local_pp_size == remote_pp_size:
        return False
    return local_has_opaque_row or _has_opaque_packed_row(
        remote_row_offsets, remote_kv_block_lens, remote_block_lens
    )


def _region_group_ids(region: TransferRegion) -> tuple[int, ...]:
    if region.group_index == _SHARED_REGION_GROUP_ID:
        return region.shared_group_ids
    return (region.group_index,)


def _kernel_split_error(
    local_regions: Sequence[TransferRegion],
    remote_regions: Sequence[TransferRegion],
    local_splits: Sequence[int],
    remote_splits: Sequence[int],
) -> str | None:
    """Verify every aligned region pair uses the same kernel block split."""
    for local_region, remote_region in zip(local_regions, remote_regions, strict=True):
        local_gids = _region_group_ids(local_region)
        remote_gids = _region_group_ids(remote_region)
        if not local_gids or len(local_gids) != len(remote_gids):
            return (
                f"Mooncake transfer group mismatch for {local_region.layer_name}: "
                f"local={local_gids}, remote={remote_gids}."
            )
        for local_gid, remote_gid in zip(local_gids, remote_gids, strict=True):
            if not (0 <= local_gid < len(local_splits)) or not (
                0 <= remote_gid < len(remote_splits)
            ):
                return (
                    f"Mooncake missing kernel block split for "
                    f"{local_region.layer_name}: local={list(local_splits)}, "
                    f"remote={list(remote_splits)}."
                )
            local_split = local_splits[local_gid]
            remote_split = remote_splits[remote_gid]
            if local_split <= 0 or remote_split <= 0 or local_split != remote_split:
                return (
                    f"Mooncake requires matching kernel block splits for "
                    f"{local_region.layer_name}: local={local_split}, "
                    f"remote={remote_split}."
                )
    return None


def _kernel_block_ids(
    block_ids: list[list[int]],
    blocks_per_logical: Sequence[int],
) -> list[list[int]]:
    """Expand logical block ids to the kernel blocks that serve them."""
    return [
        group
        if blocks == 1 or not group
        else (np.array(group)[:, None] * blocks + np.arange(blocks).reshape(1, -1))
        .reshape(-1)
        .tolist()
        for blocks, group in zip(blocks_per_logical, block_ids, strict=True)
    ]


def _drop_mamba_placeholders(
    block_ids: list[list[int]], group_specs: Sequence["KVCacheGroup"]
) -> list[list[int]]:
    """Drop null blocks, which are prefix-cache placeholders without state."""
    return [
        (
            [block_id for block_id in group if block_id != NULL_BLOCK_ID]
            if issubclass(group_specs[index].manager_cls, MambaManager)
            else group
        )
        for index, group in enumerate(block_ids)
    ]


def _grouped_block_pairs(
    src_block_ids: list[list[int]],
    dst_block_ids: list[list[int]],
    group_specs: Sequence["KVCacheGroup"],
    blocks_per_logical: Sequence[int],
) -> tuple[list[list[int]], list[list[int]], str | None]:
    """Trim both sides to the blocks this transfer covers, then expand them."""
    src_groups = _drop_mamba_placeholders(src_block_ids, group_specs)
    dst_groups = _drop_mamba_placeholders(dst_block_ids, group_specs)
    trimmed_src: list[list[int]] = []
    trimmed_dst: list[list[int]] = []
    for src_group, dst_group in zip(src_groups, dst_groups):
        if len(src_group) < len(dst_group):
            return [], [], "P num blocks less than D"
        if len(src_group) > len(dst_group):
            # The destination already holds a prefix of the request, so the
            # transfer covers the source's last blocks.
            src_group = src_group[-len(dst_group) :] if dst_group else []
        trimmed_src.append(src_group)
        trimmed_dst.append(dst_group)
    # Normalize before kernel expansion so _contiguous_runs can coalesce the
    # resulting ascending kernel runs.
    for index, (src_group, dst_group) in enumerate(zip(trimmed_src, trimmed_dst)):
        if src_group:
            trimmed_src[index], trimmed_dst[index] = _normalize_paired_block_order(
                src_group, dst_group
            )
    return (
        _kernel_block_ids(trimmed_src, blocks_per_logical),
        _kernel_block_ids(trimmed_dst, blocks_per_logical),
        None,
    )


def _region_mapped_pair(
    src_block_ids: list[list[int]],
    dst_block_ids: list[list[int]],
    src_region: TransferRegion,
    dst_region: TransferRegion,
) -> tuple[list[int], list[int], str | None]:
    """Pick the blocks one source and destination region pair maps to."""
    source_group = src_region.group_index
    destination_group = dst_region.group_index
    if source_group < 0 or destination_group < 0:
        return [], [], "Opaque groups cannot use region-mapped planning"
    if not (
        0 <= source_group < len(src_block_ids)
        and 0 <= destination_group < len(dst_block_ids)
    ):
        return [], [], "Region-mapped imports reference a missing KV group"
    src_ids = src_block_ids[source_group]
    dst_ids = dst_block_ids[destination_group]
    if len(src_ids) < len(dst_ids):
        return [], [], "Producer has fewer pages than the destination"
    if any(block <= 0 for block in src_ids + dst_ids):
        return [], [], "Region-mapped imports cannot transfer null pages"
    src_ids = src_ids[-len(dst_ids) :] if dst_ids else []
    src_ids, dst_ids = _normalize_paired_block_order(src_ids, dst_ids)
    return src_ids, dst_ids, None


def _append_region_descriptors(
    src_region: TransferRegion,
    dst_region: TransferRegion,
    src_ids: np.ndarray,
    dst_ids: np.ndarray,
    run_starts: np.ndarray,
    run_lens: np.ndarray,
    plan: Callable[[TransferRegion, TransferRegion], tuple[bool, int, int, int]],
    src_chunks: list[NDArray[np.uint64]],
    dst_chunks: list[NDArray[np.uint64]],
    length_chunks: list[NDArray[np.uint64]],
) -> None:
    """Append coalesced pointer and length descriptors for one region pair."""
    if len(src_ids) == 0:
        return

    should_transfer, src_offset, dst_offset, transfer_len = plan(src_region, dst_region)
    if not should_transfer:
        # A replicated source cache: another rank holds these bytes.
        return

    assert src_offset + transfer_len <= src_region.kv_block_len, (
        "Computed transfer offset exceeds the source KV block size."
    )
    assert dst_offset + transfer_len <= dst_region.kv_block_len, (
        "Computed transfer offset exceeds the destination KV block size."
    )
    # Collapse a contiguous block run into one larger descriptor when every
    # block in it copies the same byte range.
    if _can_coalesce_block_transfers(
        local_region_block_len=src_region.block_len,
        remote_region_block_len=dst_region.block_len,
        src_region_offset=src_offset,
        dst_region_offset=dst_offset,
        transfer_len=transfer_len,
    ):
        src_ids = src_ids[run_starts]
        dst_ids = dst_ids[run_starts]
        length_chunks.append(run_lens.astype(np.uint64) * np.uint64(transfer_len))
    else:
        length_chunks.append(np.full(len(src_ids), transfer_len, dtype=np.uint64))
    src_chunks.append(
        src_ids.astype(np.uint64) * np.uint64(src_region.block_len)
        + np.uint64(src_region.base_addr + src_offset)
    )
    dst_chunks.append(
        dst_ids.astype(np.uint64) * np.uint64(dst_region.block_len)
        + np.uint64(dst_region.base_addr + dst_offset)
    )


def build_block_runs(
    local_blocks: list[list[int]],
    remote_blocks: list[list[int]],
    local_regions: Sequence[TransferRegion],
    blocks_per_logical: Sequence[int],
) -> BlockRuns:
    """Normalize, expand, and group contiguous block runs for aligned regions."""
    local_block_ids_by_group: list[list[int]] = []
    remote_block_ids_by_group: list[list[int]] = []
    # Normalize before kernel expansion so _contiguous_runs can coalesce the
    # resulting ascending kernel runs.
    for local_group, remote_group in zip(local_blocks, remote_blocks):
        normalized_local, normalized_remote = _normalize_paired_block_order(
            local_group, remote_group
        )
        local_block_ids_by_group.append(normalized_local)
        remote_block_ids_by_group.append(normalized_remote)
    local_block_ids_by_group = _kernel_block_ids(
        local_block_ids_by_group, blocks_per_logical
    )
    remote_block_ids_by_group = _kernel_block_ids(
        remote_block_ids_by_group, blocks_per_logical
    )

    block_runs: BlockRuns = {}
    for local_region in local_regions:
        group_key = (local_region.group_index, local_region.shared_group_ids)
        if group_key not in block_runs:
            local_ids = np.asarray(
                _block_ids_for_region(
                    local_block_ids_by_group,
                    local_region.group_index,
                    local_region.shared_group_ids,
                ),
                dtype=np.int64,
            )
            remote_ids = np.asarray(
                _block_ids_for_region(
                    remote_block_ids_by_group,
                    local_region.group_index,
                    local_region.shared_group_ids,
                ),
                dtype=np.int64,
            )
            block_runs[group_key] = (
                local_ids,
                remote_ids,
                *_contiguous_runs(local_ids, remote_ids),
            )
    return block_runs


def plan_block_descriptors(
    local_blocks: list[list[int]],
    remote_blocks: list[list[int]],
    *,
    local_regions: Sequence[TransferRegion],
    remote_regions: Sequence[TransferRegion],
    blocks_per_logical: Sequence[int],
    plan: Callable[[TransferRegion, TransferRegion], tuple[bool, int, int, int]],
    block_runs: BlockRuns | None = None,
) -> tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]]:
    """Build region addresses, reusing block runs within a send batch."""
    if block_runs is None:
        block_runs = {}
    missing_regions = [
        region
        for region in local_regions
        if (region.group_index, region.shared_group_ids) not in block_runs
    ]
    if missing_regions:
        block_runs.update(
            build_block_runs(
                local_blocks, remote_blocks, missing_regions, blocks_per_logical
            )
        )
    src_chunks: list[NDArray[np.uint64]] = []
    dst_chunks: list[NDArray[np.uint64]] = []
    length_chunks: list[NDArray[np.uint64]] = []
    for local_region, remote_region in zip(local_regions, remote_regions):
        assert local_region.group_index == remote_region.group_index, (
            "Aligned Mooncake transfer regions must belong to the same KV group."
        )
        group_key = (local_region.group_index, local_region.shared_group_ids)
        local_ids, remote_ids, run_starts, run_lens = block_runs[group_key]
        _append_region_descriptors(
            local_region,
            remote_region,
            local_ids,
            remote_ids,
            run_starts,
            run_lens,
            plan,
            src_chunks,
            dst_chunks,
            length_chunks,
        )

    return (
        _concat_transfer_arrays(src_chunks),
        _concat_transfer_arrays(dst_chunks),
        _concat_transfer_arrays(length_chunks),
    )


def plan_transfer_descriptors(
    requests: Sequence[TransferRequest],
    *,
    src_regions: Sequence[TransferRegion],
    dst_regions: Sequence[TransferRegion],
    group_specs: Sequence["KVCacheGroup"],
    blocks_per_logical: Sequence[int],
    plan: Callable[[TransferRegion, TransferRegion], tuple[bool, int, int, int]],
) -> tuple[
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    list[ReqId],
    str | None,
]:
    """Plan one transfer per request into source and destination descriptors.

    The source side holds the bytes: the prefiller in both connector modes, so
    a push plans from its local regions and a pull from the peer's. Pairing
    covers both handshakes: group-indexed regions, and the region-mapped
    regions of a HiSparse producer.

    Args:
        requests: Requests to transfer, each carrying both sides' block ids.
        src_regions: Aligned regions of the side that holds the bytes.
        dst_regions: Aligned regions of the side that receives them.
        group_specs: KV cache groups of the local worker.
        blocks_per_logical: Kernel blocks that serve one logical block, per
            KV cache group.
        plan: Callback returning whether to transfer at all, the source byte
            offset, the destination byte offset and the copy length.

    Returns:
        Source pointers, destination pointers, copy lengths, the request ids
        that cannot be transferred, and the reason for those failures.

    """
    src_chunks: list[NDArray[np.uint64]] = []
    dst_chunks: list[NDArray[np.uint64]] = []
    length_chunks: list[NDArray[np.uint64]] = []
    err_reqs: list[ReqId] = []
    err_msg: str | None = None
    groups_match = _groups_match(src_regions, dst_regions)

    for request in requests:
        if not any(request.dst_block_ids):
            # No blocks to copy: the transfer only releases the source's blocks.
            continue

        if groups_match:
            if len(request.src_block_ids) != len(request.dst_block_ids):
                logger.error(
                    "req %s: KV group count mismatch: src=%d, dst=%d",
                    request.key,
                    len(request.src_block_ids),
                    len(request.dst_block_ids),
                )
                err_reqs.append(request.key)
                err_msg = err_msg or "KV group count mismatch"
                continue
            if len(request.dst_block_ids) != len(group_specs):
                logger.error(
                    "req %s: KV group count mismatch: request=%d, local=%d",
                    request.key,
                    len(request.dst_block_ids),
                    len(group_specs),
                )
                err_reqs.append(request.key)
                err_msg = err_msg or "KV group count mismatch"
                continue
            src_groups, dst_groups, error = _grouped_block_pairs(
                request.src_block_ids,
                request.dst_block_ids,
                group_specs,
                blocks_per_logical,
            )
        else:
            # Region-mapped peers can hold a different number of groups; the
            # region group indices say which pair feeds which.
            src_groups = request.src_block_ids
            dst_groups = request.dst_block_ids
            error = None
        if error is not None:
            logger.error("req %s: %s", request.key, error)
            err_reqs.append(request.key)
            err_msg = err_msg or error
            continue

        # Regions of one group pair share block ids; pair them once.
        runs: dict[tuple, tuple[np.ndarray, ...]] = {}
        request_src: list[NDArray[np.uint64]] = []
        request_dst: list[NDArray[np.uint64]] = []
        request_len: list[NDArray[np.uint64]] = []
        for src_region, dst_region in zip(src_regions, dst_regions):
            group_key = (
                src_region.group_index,
                src_region.shared_group_ids,
                dst_region.group_index,
                dst_region.shared_group_ids,
            )
            pair = runs.get(group_key)
            if pair is None:
                if groups_match:
                    src_ids = _block_ids_for_region(
                        src_groups,
                        src_region.group_index,
                        src_region.shared_group_ids,
                    )
                    dst_ids = _block_ids_for_region(
                        dst_groups,
                        dst_region.group_index,
                        src_region.shared_group_ids,
                    )
                else:
                    src_ids, dst_ids, error = _region_mapped_pair(
                        src_groups, dst_groups, src_region, dst_region
                    )
                    if error is not None:
                        break
                src_array = np.asarray(src_ids, dtype=np.int64)
                dst_array = np.asarray(dst_ids, dtype=np.int64)
                pair = (src_array, dst_array, *_contiguous_runs(src_array, dst_array))
                runs[group_key] = pair
            src_ids, dst_ids, run_starts, run_lens = pair
            _append_region_descriptors(
                src_region,
                dst_region,
                src_ids,
                dst_ids,
                run_starts,
                run_lens,
                plan,
                request_src,
                request_dst,
                request_len,
            )

        if error is not None:
            logger.error("req %s: %s", request.key, error)
            err_reqs.append(request.key)
            err_msg = err_msg or error
            continue
        src_chunks.extend(request_src)
        dst_chunks.extend(request_dst)
        length_chunks.extend(request_len)

    return (
        _concat_transfer_arrays(src_chunks),
        _concat_transfer_arrays(dst_chunks),
        _concat_transfer_arrays(length_chunks),
        err_reqs,
        err_msg,
    )
