# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Symmetric-memory expert weight placement for PCLB."""

import time
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch

from vllm.distributed.parallel_state import GroupCoordinator, in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

_SLAB_ALIGN_BYTES = 256


def _is_dense(t: torch.Tensor) -> bool:
    expected = 1
    for stride, size in sorted(
        (stride, size) for stride, size in zip(t.stride(), t.shape) if size > 1
    ):
        if stride != expected:
            return False
        expected *= size
    return True


def _check_slot_major(t: torch.Tensor) -> None:
    if t.dim() == 0 or t.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty expert tensor, got shape {tuple(t.shape)}."
        )
    if t.stride(0) != t[0].numel() or not _is_dense(t[0]):
        raise ValueError(
            f"Expected dense slot-major expert tensor, got shape {tuple(t.shape)}, "
            f"stride {t.stride()}."
        )


def slot_bytes_view(t: torch.Tensor) -> torch.Tensor:
    """View a slot-major expert tensor as `[num_slots, slot_bytes]` uint8."""
    _check_slot_major(t)
    row_bytes = t[0].numel() * t.element_size()
    view = torch.empty(0, dtype=torch.uint8, device=t.device)
    view.set_(
        t.untyped_storage(),
        t.storage_offset() * t.element_size(),
        (t.shape[0], row_bytes),
        (row_bytes, 1),
    )
    return view


def _storage_ptr(t: torch.Tensor) -> int | None:
    try:
        return t.untyped_storage().data_ptr()
    except (NotImplementedError, RuntimeError):
        return None


def collect_storage_aliases(
    weights_by_layer: list[list[torch.Tensor]],
    roots: list[object],
    max_depth: int = 4,
) -> list[list[list[torch.Tensor]]]:
    """Find tensors reachable from `roots` sharing storage with `weights_by_layer`."""
    owners: dict[int | None, list[tuple[int, int]]] = {}
    skip: set[int] = set()
    for layer, weights in enumerate(weights_by_layer):
        for idx, w in enumerate(weights):
            skip.add(id(w))
            if w.is_cuda:
                owners.setdefault(_storage_ptr(w), []).append((layer, idx))
    owners.pop(None, None)
    aliases: list[list[list[torch.Tensor]]] = [
        [[] for _ in weights] for weights in weights_by_layer
    ]
    visited: set[int] = set()

    def visit(obj: Any, depth: int) -> None:
        if obj is None or depth > max_depth:
            return
        if isinstance(obj, torch.Tensor):
            if id(obj) in skip or not obj.is_cuda or obj.numel() == 0:
                return
            skip.add(id(obj))
            for layer, idx in owners.get(_storage_ptr(obj), ()):
                aliases[layer][idx].append(obj)
            return
        if id(obj) in visited:
            return
        visited.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            for module in obj.modules():
                if module is not obj:
                    if id(module) in visited:
                        continue
                    visited.add(id(module))
                for param in module._parameters.values():
                    visit(param, depth + 1)
                for buf in module._buffers.values():
                    visit(buf, depth + 1)
                for name, value in vars(module).items():
                    if name not in ("_parameters", "_buffers", "_modules"):
                        visit(value, depth + 1)
        elif isinstance(obj, (list, tuple, set, frozenset)):
            for item in obj:
                visit(item, depth + 1)
        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item, depth + 1)

    for root in roots:
        visit(root, 0)
    return aliases


def _peer_ptrs(handle: Any, local: torch.Tensor, rank: int) -> list[int]:
    offset = local.data_ptr() - handle.buffer_ptrs[rank]
    return [ptr + offset for ptr in handle.buffer_ptrs]


class SymmetricBoard:
    """Zero-initialized int32 symmetric-memory board across EP ranks."""

    def __init__(
        self, num_words: int, device: torch.device, group: GroupCoordinator
    ) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        local = symm_mem.empty(num_words, dtype=torch.int32, device=device)
        local.zero_()
        self._handle = symm_mem.rendezvous(local, group.device_group)
        self.local = local
        self.ptrs = _peer_ptrs(self._handle, local, group.rank_in_group)
        self.ptrs_tensor = torch.tensor(self.ptrs, dtype=torch.int64, device=device)


@dataclass
class PeerExpertWeights:
    """Per-layer peer/local pointer tables for NVLink replica pulls."""

    mirror_ptrs: torch.Tensor
    dst_ptrs: torch.Tensor
    slot_nbytes: torch.Tensor
    num_tensors: int
    _handles: list[Any] = field(default_factory=list, repr=False)


def pad_peer_expert_weights(
    peer_weights: PeerExpertWeights, num_layers: int
) -> PeerExpertWeights:
    """Zero-pad pointer tables of leading balanced layers up to `num_layers`."""
    padding = (0, 0, 0, 0, 0, num_layers - peer_weights.mirror_ptrs.shape[0])
    return PeerExpertWeights(
        mirror_ptrs=torch.nn.functional.pad(peer_weights.mirror_ptrs, padding),
        dst_ptrs=torch.nn.functional.pad(peer_weights.dst_ptrs, padding),
        slot_nbytes=peer_weights.slot_nbytes,
        num_tensors=peer_weights.num_tensors,
        _handles=peer_weights._handles,
    )


class _SlabLayout(NamedTuple):
    offsets: list[int]
    nbytes: list[int]
    slot_nbytes: list[int]
    total: int


class _Move(NamedTuple):
    old_storage: int
    old_offset: int
    nbytes: int
    new_offset: int


def _slab_layout(weights: list[torch.Tensor], routed_slots: int) -> _SlabLayout:
    offsets: list[int] = []
    nbytes: list[int] = []
    slot_nbytes: list[int] = []
    total = 0
    for w in weights:
        _check_slot_major(w)
        if w.shape[0] < routed_slots:
            raise ValueError(
                f"Expected >= {routed_slots} expert slots, got {tuple(w.shape)}."
            )
        size = w.numel() * w.element_size()
        offsets.append(total)
        nbytes.append(size)
        slot_nbytes.append(size // w.shape[0])
        total = round_up(total + size, _SLAB_ALIGN_BYTES)
    return _SlabLayout(offsets, nbytes, slot_nbytes, total)


def _byte_extent(t: torch.Tensor) -> int:
    span = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return (span + 1) * t.element_size()


def _rebind(t: torch.Tensor, storage: torch.UntypedStorage, move: _Move) -> bool:
    if t.numel() == 0 or _storage_ptr(t) != move.old_storage:
        return False
    elem = t.element_size()
    start = t.storage_offset() * elem - move.old_offset
    end = start + _byte_extent(t)
    if end <= 0 or start >= move.nbytes:
        return False
    if start < 0 or end > move.nbytes or (move.new_offset + start) % elem:
        raise ValueError(
            f"Tensor {tuple(t.shape)} partially aliases expert weight storage."
        )
    with torch.no_grad():
        t.set_(storage, (move.new_offset + start) // elem, t.shape, t.stride())
    if t.data_ptr() != storage.data_ptr() + move.new_offset + start:
        raise RuntimeError(f"Rebinding {tuple(t.shape)} into symmetric memory failed.")
    return True


def _check_nvlink_domain(group: GroupCoordinator, device_index: int) -> None:
    if not all(in_the_same_node_as(group.cpu_group, source_rank=0)):
        raise ValueError("PCLB requires all EP ranks on a single node.")
    physical_ids = [0] * group.world_size
    torch.distributed.all_gather_object(
        physical_ids,
        current_platform.visible_device_id_to_physical_device_id(device_index),
        group=group.cpu_group,
    )
    if not current_platform.is_fully_connected(physical_ids):
        raise ValueError("PCLB requires EP GPUs to be fully connected via NVLink.")


def migrate_expert_weights(
    weights: list[list[torch.Tensor]],
    aliases: list[list[list[torch.Tensor]]],
    *,
    routed_slots: int,
    experts_per_rank: int,
    group: GroupCoordinator,
    device: torch.device,
) -> PeerExpertWeights:
    """Move expert weights in place into per-layer symmetric-memory slabs."""
    import torch.distributed._symmetric_memory as symm_mem

    if not weights or not weights[0]:
        raise ValueError("PCLB requires at least one MoE layer with expert weights.")
    start_time = time.perf_counter()
    device_index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    _check_nvlink_domain(group, device_index)
    num_layers = len(weights)
    num_tensors = len(weights[0])
    replica_slots_per_rank = routed_slots - experts_per_rank
    rank = group.rank_in_group

    layouts = [_slab_layout(layer_weights, routed_slots) for layer_weights in weights]
    slot_nbytes = layouts[0].slot_nbytes
    for layer, layout in enumerate(layouts):
        if layout.slot_nbytes != slot_nbytes:
            raise ValueError(
                f"Expert slot bytes mismatch in layer {layer}: "
                f"{layout.slot_nbytes} vs {slot_nbytes}."
            )
    slab_sizes = [layout.total for layout in layouts]
    sizes_by_rank: list[list[int] | None] = [None] * group.world_size
    torch.distributed.all_gather_object(
        sizes_by_rank, slab_sizes, group=group.cpu_group
    )
    if any(sizes != slab_sizes for sizes in sizes_by_rank):
        raise ValueError(
            "PCLB requires identical expert weight layouts across EP ranks."
        )

    mirror_ptrs: list[list[list[int]]] = []
    dst_ptrs: list[list[list[int]]] = []
    handles: list[Any] = []
    num_rebound = 0
    freed_bytes = 0
    for layer, layout in enumerate(layouts):
        slab = symm_mem.empty(layout.total, dtype=torch.uint8, device=device)
        storage = slab.untyped_storage()
        allocated = torch.accelerator.memory_allocated(device)
        for idx, w in enumerate(weights[layer]):
            old_storage = _storage_ptr(w)
            if old_storage is None:
                raise ValueError(
                    f"Expert tensor {idx} of layer {layer} lacks plain storage."
                )
            move = _Move(
                old_storage=old_storage,
                old_offset=int(w.storage_offset()) * w.element_size(),
                nbytes=layout.nbytes[idx],
                new_offset=layout.offsets[idx],
            )
            src = torch.empty(0, dtype=torch.uint8, device=device)
            src.set_(w.untyped_storage(), move.old_offset, (move.nbytes,), (1,))
            slab[move.new_offset : move.new_offset + move.nbytes].copy_(src)
            del src
            if not _rebind(w, storage, move):
                raise RuntimeError(
                    f"Failed to rebind expert tensor {idx} in layer {layer}."
                )
            for alias in aliases[layer][idx]:
                num_rebound += _rebind(alias, storage, move)
        torch.accelerator.synchronize(device)
        torch.accelerator.empty_cache()
        freed_bytes += allocated - torch.accelerator.memory_allocated(device)
        del storage

        handle = symm_mem.rendezvous(slab, group.device_group)
        handles.append(handle)
        ptrs = _peer_ptrs(handle, slab, rank)
        del slab
        mirror_ptrs.append(
            [[ptr + offset for offset in layout.offsets] for ptr in ptrs]
        )
        dst_ptrs.append(
            [
                [
                    ptrs[rank] + offset + (experts_per_rank + k) * nbytes
                    for offset, nbytes in zip(layout.offsets, slot_nbytes)
                ]
                for k in range(replica_slots_per_rank)
            ]
        )

    total_bytes = sum(slab_sizes)
    if rank == 0:
        logger.info(
            "PCLB migrated %d layers (%d tensors/layer, %.2f GiB/rank, %.2f GiB freed, "
            "%d aliases) in %.2f s.",
            num_layers,
            num_tensors,
            total_bytes / 2**30,
            freed_bytes / 2**30,
            num_rebound,
            time.perf_counter() - start_time,
        )
    if freed_bytes < 0.95 * total_bytes:
        logger.warning(
            "PCLB freed %.2f/%.2f GiB of old expert weight storage; "
            "stale references may remain.",
            freed_bytes / 2**30,
            total_bytes / 2**30,
        )
    return PeerExpertWeights(
        mirror_ptrs=torch.tensor(mirror_ptrs, dtype=torch.int64, device=device),
        dst_ptrs=torch.tensor(dst_ptrs, dtype=torch.int64, device=device),
        slot_nbytes=torch.tensor(slot_nbytes, dtype=torch.int64, device=device),
        num_tensors=num_tensors,
        _handles=handles,
    )
