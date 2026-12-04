# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Symmetric-memory placement of expert weights for predict-and-correct EPLB.

PCLB copies replica experts straight from the owning rank's home rows over
NVLink. The expert tensors of each balanced MoE layer are therefore moved, in
place, into one symmetric-memory slab per layer that every EP rank can address.
The model keeps its tensor objects; only their storage changes.
"""

import gc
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
    """Whether ``t`` is non-overlapping and dense in some dimension order."""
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
        raise ValueError(f"PCLB expects expert tensors, got shape {tuple(t.shape)}.")
    if t.stride(0) != t[0].numel() or not _is_dense(t[0]):
        raise ValueError(
            "PCLB needs each expert slot of an expert tensor to be dense and the "
            f"slots to be contiguous in dim 0; got shape {tuple(t.shape)} with "
            f"stride {t.stride()}."
        )


def slot_bytes_view(t: torch.Tensor) -> torch.Tensor:
    """Return the memory of a slot-major expert tensor as uint8 rows.

    Args:
        t: Expert tensor whose dim 0 indexes expert slots.

    Returns:
        A ``[t.shape[0], slot_bytes]`` uint8 view of the same memory.

    Raises:
        ValueError: If a slot is not dense or the slots are not contiguous.

    """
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
        # Tensor subclasses and sparse tensors may have no plain storage.
        return None


def collect_storage_aliases(
    weights_by_layer: list[list[torch.Tensor]],
    roots: list[object],
    max_depth: int = 4,
) -> list[list[list[torch.Tensor]]]:
    """Find the tensors reachable from ``roots`` that share expert storage.

    One traversal covers all layers. It visits every module below a root
    module (parameters, buffers and attributes) and the items of lists,
    tuples, sets and dicts, down to ``max_depth`` levels below the root.

    Args:
        weights_by_layer: ``[num_layers][num_tensors]`` expert tensors.
        roots: Objects to search, typically the model.
        max_depth: Nesting depth below a root at which the search stops.

    Returns:
        ``[num_layers][num_tensors]`` lists of the other tensors whose storage
        is the storage of that expert tensor.

    """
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
    # Allocations are symmetric, so the local offset of the tensor within its
    # allocation holds on every rank.
    offset = local.data_ptr() - handle.buffer_ptrs[rank]
    return [ptr + offset for ptr in handle.buffer_ptrs]


class SymmetricBoard:
    """Zero-initialized int32 symmetric-memory board of the EP ranks.

    Attributes:
        local: This rank's board, int32 ``[num_words]``.
        ptrs: Base address of each EP rank's board, indexed by EP rank.
        ptrs_tensor: ``ptrs`` as an int64 tensor on the device.

    """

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
    """Pointer tables of the per-layer expert slabs used by the end-of-step pull.

    The rows of the MoE layers that stay out of symmetric memory are zero; see
    ``pad_peer_expert_weights``.

    Attributes:
        mirror_ptrs: int64 ``[num_layers, ep_size, num_tensors]``. Address of
            slot 0 of each expert tensor in each rank's slab.
        dst_ptrs: int64 ``[num_layers, K, num_tensors]``. Address of this
            rank's ``K`` (1 or 2) replica slots.
        slot_nbytes: int64 ``[num_tensors]``. Bytes of one expert slot.
        num_tensors: Expert tensors per layer.

    """

    mirror_ptrs: torch.Tensor
    dst_ptrs: torch.Tensor
    slot_nbytes: torch.Tensor
    num_tensors: int
    _handles: list[Any] = field(default_factory=list, repr=False)
    """Symmetric-memory handles; they keep the peer mappings alive."""


def pad_peer_expert_weights(
    peer_weights: PeerExpertWeights, num_layers: int
) -> PeerExpertWeights:
    """Extend the pointer tables of the leading MoE layers to ``num_layers``.

    The planner ops take tables over every MoE layer but read only the rows of
    the layers they balance, which lead ``model.moe_layers``. The other layers
    keep their expert weights where they are and get rows of zeros.

    Args:
        peer_weights: Pointer tables of the first MoE layers.
        num_layers: Number of MoE layers.

    Returns:
        Tables with ``num_layers`` rows that share ``slot_nbytes`` and the
        symmetric-memory handles of ``peer_weights``.

    """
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
                f"PCLB expects at least {routed_slots} expert slots per rank, "
                f"got an expert tensor of shape {tuple(w.shape)}."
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
    """Re-point ``t`` from the moved bytes of its old storage into the slab.

    Returns:
        Whether ``t`` was re-pointed. False if it does not alias the bytes.

    Raises:
        ValueError: If ``t`` covers the moved bytes only partly.
        RuntimeError: If ``t`` does not point to the new bytes afterwards.

    """
    if t.numel() == 0 or _storage_ptr(t) != move.old_storage:
        return False
    elem = t.element_size()
    start = t.storage_offset() * elem - move.old_offset
    end = start + _byte_extent(t)
    if end <= 0 or start >= move.nbytes:
        return False
    if start < 0 or end > move.nbytes or (move.new_offset + start) % elem:
        raise ValueError(
            f"Cannot move a tensor of shape {tuple(t.shape)} that only partly "
            "aliases an expert weight; PCLB needs expert tensors with their "
            "own storage."
        )
    with torch.no_grad():
        t.set_(storage, (move.new_offset + start) // elem, t.shape, t.stride())
    if t.data_ptr() != storage.data_ptr() + move.new_offset + start:
        raise RuntimeError(
            f"Moving a tensor of shape {tuple(t.shape)} into symmetric memory "
            "left it at the wrong address."
        )
    return True


def _heal_aliases(moves: list[_Move], storage: torch.UntypedStorage) -> int:
    """Re-point any live tensor still on moved bytes. Slow; a fallback only."""
    by_storage: dict[int, list[_Move]] = {}
    for move in moves:
        by_storage.setdefault(move.old_storage, []).append(move)
    healed = 0
    gc.collect()
    for obj in gc.get_objects():
        if not isinstance(obj, torch.Tensor) or not obj.is_cuda:
            continue
        ptr = _storage_ptr(obj)
        if ptr is None:
            continue
        for move in by_storage.get(ptr, ()):
            if _rebind(obj, storage, move):
                healed += 1
                break
    return healed


def _check_nvlink_domain(group: GroupCoordinator, device_index: int) -> None:
    if not all(in_the_same_node_as(group.cpu_group, source_rank=0)):
        raise ValueError(
            "eplb_config.mode='pclb' needs all EP ranks on one node; use "
            "eplb_config.mode='periodic' across nodes."
        )
    physical_ids = [0] * group.world_size
    torch.distributed.all_gather_object(
        physical_ids,
        current_platform.visible_device_id_to_physical_device_id(device_index),
        group=group.cpu_group,
    )
    if not current_platform.is_fully_connected(physical_ids):
        raise ValueError(
            "eplb_config.mode='pclb' needs the GPUs of the EP group fully "
            "connected by NVLink."
        )


def migrate_expert_weights(
    weights: list[list[torch.Tensor]],
    aliases: list[list[list[torch.Tensor]]],
    *,
    routed_slots: int,
    experts_per_rank: int,
    group: GroupCoordinator,
    device: torch.device,
) -> PeerExpertWeights:
    """Move expert weights into per-layer symmetric slabs and map the peers.

    Each layer's tensors are copied into one symmetric-memory slab at 256-byte
    aligned offsets and re-pointed there with ``Tensor.set_``, together with
    their aliases, so the old storage is freed layer by layer and the peak
    extra memory stays at one layer. A collective over the EP group.

    Args:
        weights: ``[num_layers][num_tensors]`` slot-major expert tensors, with
            dim 0 indexing this rank's expert slots.
        aliases: Other tensors sharing the storage of ``weights``, as returned
            by :func:`collect_storage_aliases`.
        routed_slots: Slots per rank that hold routed experts: the home
            experts followed by the replica slots.
        experts_per_rank: Home experts per rank. Replica slot ``k`` is row
            ``experts_per_rank + k``.
        group: The EP group.
        device: This rank's device.

    Returns:
        The pointer tables of the moved weights.

    Raises:
        ValueError: If the EP ranks are not one NVLink-connected node, or the
            expert tensors are not slot-major, or their layout differs across
            layers or ranks.

    """
    import torch.distributed._symmetric_memory as symm_mem

    if not weights or not weights[0]:
        raise ValueError("PCLB needs at least one MoE layer with expert weights.")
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
                f"PCLB needs the same expert tensor layout in every MoE layer; "
                f"slot bytes are {layout.slot_nbytes} in layer {layer} and "
                f"{slot_nbytes} in layer 0."
            )
    slab_sizes = [layout.total for layout in layouts]
    sizes_by_rank: list[list[int] | None] = [None] * group.world_size
    torch.distributed.all_gather_object(
        sizes_by_rank, slab_sizes, group=group.cpu_group
    )
    if any(sizes != slab_sizes for sizes in sizes_by_rank):
        raise ValueError("PCLB needs the same expert weight layout on every EP rank.")

    mirror_ptrs: list[list[list[int]]] = []
    dst_ptrs: list[list[list[int]]] = []
    handles: list[Any] = []
    num_rebound = 0
    num_healed = 0
    freed_bytes = 0
    heal = True
    for layer, layout in enumerate(layouts):
        slab = symm_mem.empty(layout.total, dtype=torch.uint8, device=device)
        storage = slab.untyped_storage()
        allocated = torch.accelerator.memory_allocated(device)
        moves: list[_Move] = []
        for idx, w in enumerate(weights[layer]):
            old_storage = _storage_ptr(w)
            if old_storage is None:
                raise ValueError(
                    f"PCLB cannot move expert tensor {idx} of MoE layer {layer}: "
                    f"a {type(w).__name__} without plain storage."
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
                    f"PCLB failed to move expert tensor {idx} of MoE layer {layer}."
                )
            for alias in aliases[layer][idx]:
                num_rebound += _rebind(alias, storage, move)
            moves.append(move)
        torch.accelerator.synchronize(device)
        torch.accelerator.empty_cache()
        layer_freed = allocated - torch.accelerator.memory_allocated(device)
        if heal and layer_freed < layout.total // 2:
            num_healed += _heal_aliases(moves, storage)
            torch.accelerator.empty_cache()
            layer_freed = allocated - torch.accelerator.memory_allocated(device)
            # A scan that cannot free this layer will not free the next ones.
            heal = layer_freed >= layout.total // 2
        freed_bytes += layer_freed
        del moves, storage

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
            "PCLB moved the expert weights of %d MoE layers (%d tensors each) "
            "into symmetric memory: %.2f GiB per rank, %.2f GiB of old storage "
            "freed, %d aliases re-pointed, in %.2f s.",
            num_layers,
            num_tensors,
            total_bytes / 2**30,
            freed_bytes / 2**30,
            num_rebound + num_healed,
            time.perf_counter() - start_time,
        )
    if num_healed:
        logger.warning(
            "PCLB re-pointed %d references to the old expert weights that only a "
            "GC scan of all tensors found.",
            num_healed,
        )
    if freed_bytes < 0.95 * total_bytes:
        logger.warning(
            "PCLB freed only %.2f of %.2f GiB of old expert weight storage; a MoE "
            "kernel that still reads the old weights computes stale replicas.",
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
