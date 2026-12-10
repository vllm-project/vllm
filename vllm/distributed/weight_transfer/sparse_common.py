# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sparse-patch geometry and in-place LoadPlan application helpers."""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.model_executor.model_loader.checkpoint_weight_patch import (
    CheckpointWeightPatch,
    load_checkpoint_weight_patches,
)
from vllm.model_executor.utils import storage_view

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.reload.plan import Box, LoadPlan

# Most patch elements mapped at once on device (used by sparse_disk).
_APPLY_CHUNK = 1 << 24
# Bounded chunk sizes for in-place GPU scatter and validation.
_INPLACE_APPLY_CHUNK = 1 << 22
_VALIDATE_CHUNK = 1 << 24


def chunk_elements(device: torch.device, max_chunk: int = _APPLY_CHUNK) -> int:
    """Patch elements to map at once: about 200 bytes each of free device
    memory, within bounds."""
    from vllm.platforms import current_platform

    if device.type == "cpu":
        return max_chunk
    free = current_platform.free_device_memory(device)
    free += torch.accelerator.memory_reserved(device)
    free -= torch.accelerator.memory_allocated(device)
    return max(1 << 20, min(max_chunk, free // 200))


def _compact_strided_dims(
    shape: tuple[int, ...], stride: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Drop size-1 dims and merge adjacent contiguous dims of a strided view."""
    dims: list[tuple[int, int]] = []
    for n, s in zip(shape, stride, strict=True):
        if n == 1:
            continue
        if dims and dims[-1][1] == s * n:
            dims[-1] = (dims[-1][0] * n, s)
        else:
            dims.append((n, s))
    if not dims:
        return (1,), (0,)
    return tuple(n for n, _ in dims), tuple(s for _, s in dims)


def _storage_1d_view(dst: torch.Tensor) -> torch.Tensor:
    """A 1-D contiguous view over `dst`'s entire storage in `dst.dtype`."""
    storage = dst.untyped_storage()
    return storage_view(
        storage,
        0,
        (storage.nbytes() // dst.element_size(),),
        (1,),
        dst.dtype,
    )


def _contiguous_flat_range(shape: tuple[int, ...], box: Box) -> tuple[int, int] | None:
    """Return `[flat_lo, flat_hi)` if `box` is a single contiguous flat range
    of a row-major tensor of `shape`, else `None`."""
    if not shape:
        return (0, 1)
    # Scan innermost -> outermost: trailing dims must be full, at most one
    # boundary dim may be partially sliced, and all outer dims must have
    # extent 1.
    d = len(shape) - 1
    while d >= 0 and box[d] == (0, shape[d]):
        d -= 1
    if d >= 0:
        for outer in range(d):
            if box[outer][1] - box[outer][0] != 1:
                return None
    flat_lo = 0
    stride = 1
    box_numel = 1
    for j in range(len(shape) - 1, -1, -1):
        a, b = box[j]
        flat_lo += a * stride
        stride *= shape[j]
        box_numel *= b - a
    return (flat_lo, flat_lo + box_numel)


def _validation_error(validate_unique_indices: bool) -> ValueError:
    reasons = (
        "NaN values, out-of-range indices, or duplicate indices"
        if validate_unique_indices
        else "NaN values or out-of-range indices"
    )
    return ValueError(f"Sparse checkpoint patches contain {reasons}")


def _any_not_increasing(
    indices: torch.Tensor, boundary_ends: torch.Tensor
) -> torch.Tensor:
    """Return a 0-D bool tensor that is True iff any patch in `indices` is not
    strictly increasing, computed in chunks on `indices`'s native dtype."""
    device = indices.device
    total = indices.numel()
    any_bad = torch.tensor(False, device=device)
    if total <= 1:
        return any_bad
    ends_list = boundary_ends.tolist()
    for lo in range(0, total - 1, _VALIDATE_CHUNK):
        hi = min(lo + _VALIDATE_CHUNK, total - 1)
        not_inc = indices[lo + 1 : hi + 1] <= indices[lo:hi]
        b_lo = bisect.bisect_left(ends_list, lo + 1)
        b_hi = bisect.bisect_right(ends_list, hi)
        if b_lo < b_hi:
            not_inc[boundary_ends[b_lo:b_hi] - 1 - lo] = False
        any_bad |= not_inc.any()
    return any_bad


def _validate_sparse_batch(
    indices: torch.Tensor,
    values_by_dtype: dict[torch.dtype, torch.Tensor],
    counts: Sequence[int],
    numels: Sequence[int],
    *,
    validate_unique_indices: bool = True,
) -> None:
    """Validate all patches in one received wire batch on device with bounded
    scratch memory and minimal CPU-GPU synchronization.

    Checks NaN values (consistent with `load_checkpoint_weight_patches`), index
    bounds `[0, numel)`, and (when enabled) uniqueness within each patch.
    """
    device = indices.device
    has_nan = torch.tensor(False, device=device)
    for values in values_by_dtype.values():
        if not (values.numel() and values.is_floating_point()):
            continue
        for lo in range(0, values.numel(), _VALIDATE_CHUNK):
            has_nan |= torch.isnan(values[lo : lo + _VALIDATE_CHUNK]).any()

    non_empty = [(c, n) for c, n in zip(counts, numels, strict=True) if c > 0]
    if not non_empty:
        if bool(has_nan.item()):
            raise _validation_error(validate_unique_indices)
        return

    ne_counts = torch.tensor([c for c, _ in non_empty], dtype=torch.long, device=device)
    ne_numels = torch.tensor([n for _, n in non_empty], dtype=torch.long, device=device)
    ends = ne_counts.cumsum(0)
    starts = ends - ne_counts

    any_unsorted = _any_not_increasing(indices, ends[:-1])
    # Endpoints bound every patch when strictly increasing; compute lazily on
    # device so the sorted fast path needs only ONE D2H sync for the whole batch.
    lowest = indices[starts].to(torch.long)
    highest = indices[ends - 1].to(torch.long)
    endpoints_bad = (lowest < 0).any() | (highest >= ne_numels).any()

    nan_flag, unsorted_flag, ep_bad_flag = torch.stack(
        [has_nan, any_unsorted, endpoints_bad]
    ).tolist()
    if nan_flag:
        raise _validation_error(validate_unique_indices)
    if not unsorted_flag:
        if ep_bad_flag:
            raise _validation_error(validate_unique_indices)
        return

    # Unsorted path: validate groups of whole patches up to `_INPLACE_APPLY_CHUNK`
    # elements at a time so scratch memory stays bounded while keeping each
    # patch intact for exact duplicate detection.
    unsorted_chunk = _INPLACE_APPLY_CHUNK
    p_start = 0
    elem_start = 0
    num_patches = len(non_empty)
    while p_start < num_patches:
        p_end = p_start
        chunk_elems = 0
        while p_end < num_patches:
            c = non_empty[p_end][0]
            if p_end > p_start and chunk_elems + c > unsorted_chunk:
                break
            chunk_elems += c
            p_end += 1

        chunk_idx = indices[elem_start : elem_start + chunk_elems]
        c_counts = ne_counts[p_start:p_end]
        c_numels = ne_numels[p_start:p_end]
        c_ends = c_counts.cumsum(0)

        if not bool(_any_not_increasing(chunk_idx, c_ends[:-1]).item()):
            c_starts = c_ends - c_counts
            c_bad = (chunk_idx[c_starts].to(torch.long) < 0).any() | (
                chunk_idx[c_ends - 1].to(torch.long) >= c_numels
            ).any()
            if bool(c_bad.item()):
                raise _validation_error(validate_unique_indices)
        elif p_end - p_start == 1:
            limit = non_empty[p_start][1]
            c_bad = (chunk_idx.min().to(torch.long) < 0) | (
                chunk_idx.max().to(torch.long) >= limit
            )
            if validate_unique_indices:
                sorted_idx = torch.sort(chunk_idx).values
                c_bad = c_bad | (sorted_idx[1:] == sorted_idx[:-1]).any()
            if bool(c_bad.item()):
                raise _validation_error(validate_unique_indices)
        else:
            patch_ids = torch.repeat_interleave(
                torch.arange(p_end - p_start, dtype=torch.int32, device=device),
                c_counts,
                output_size=chunk_elems,
            )
            c_bad = (chunk_idx < 0).any() | (
                chunk_idx.to(torch.long) >= c_numels[patch_ids.to(torch.long)]
            ).any()
            if validate_unique_indices:
                idx_order = torch.argsort(chunk_idx)
                s_idx = chunk_idx[idx_order]
                s_pid = patch_ids[idx_order]
                pid_order = torch.argsort(s_pid, stable=True)
                s_idx = s_idx[pid_order]
                s_pid = s_pid[pid_order]
                c_bad = (
                    c_bad
                    | ((s_pid[1:] == s_pid[:-1]) & (s_idx[1:] == s_idx[:-1])).any()
                )
            if bool(c_bad.item()):
                raise _validation_error(validate_unique_indices)

        elem_start += chunk_elems
        p_start = p_end


@dataclass(frozen=True, slots=True)
class _WriteGeometry:
    """Shared geometry key for fusing writes that target the same storage with
    identical checkpoint shape, box, and destination stride pattern."""

    sid: int
    ckpt_shape: tuple[int, ...]
    box: Box
    flat_range: tuple[int, int] | None  # [lo, hi) if box is contiguous in ckpt
    is_full_box: bool
    dst_is_contig: bool
    eff_shape: tuple[int, ...]
    eff_stride: tuple[int, ...]
    use_int32: bool


def _map_box_flat_to_rel(
    box_flat: torch.Tensor,
    eff_shape: tuple[int, ...],
    eff_stride: tuple[int, ...],
) -> torch.Tensor:
    """Convert row-major box offsets into strided destination relative offsets."""
    if len(eff_shape) == 1:
        st = eff_stride[0]
        if st == 1:
            return box_flat.to(torch.long)
        if st == 0:
            return torch.zeros_like(box_flat, dtype=torch.long)
        return box_flat.to(torch.long) * st
    rel = torch.zeros_like(box_flat, dtype=torch.long)
    rem = box_flat
    for i in range(len(eff_shape) - 1, -1, -1):
        sh = eff_shape[i]
        st = eff_stride[i]
        if i > 0:
            coord = rem % sh
            rem = rem // sh
        else:
            coord = rem
        if st:
            rel.add_(coord.to(torch.long), alpha=st)
    return rel


def _filter_and_map_nd(
    idx: torch.Tensor,
    ckpt_shape: tuple[int, ...],
    box: Box,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter `idx` to elements inside `box` and return `(chosen, box_flat)`
    using scalar dimension constants (in `int32` when safe)."""
    ndim = len(ckpt_shape)
    coords: list[torch.Tensor] = [idx] * ndim
    rest = idx
    selected: torch.Tensor | None = None
    for d in range(ndim - 1, -1, -1):
        extent = ckpt_shape[d]
        if d > 0:
            coord = rest % extent
            rest = rest // extent
        else:
            coord = rest
        coords[d] = coord
        a_d, b_d = box[d]
        if a_d > 0 or b_d < extent:
            if a_d == 0:
                cond = coord < b_d
            elif b_d == extent:
                cond = coord >= a_d
            else:
                cond = (coord >= a_d) & (coord < b_d)
            selected = cond if selected is None else (selected & cond)

    if selected is None:
        chosen = torch.arange(idx.numel(), dtype=torch.long, device=idx.device)
    else:
        chosen = selected.nonzero().view(-1)
        if chosen.numel() == 0:
            return chosen, chosen

    # Compute row-major box_flat only on surviving elements.
    box_flat = torch.zeros(chosen.numel(), dtype=idx.dtype, device=idx.device)
    box_stride = 1
    for d in range(ndim - 1, -1, -1):
        a_d, b_d = box[d]
        ext = b_d - a_d
        if ext > 1:
            c_sel = coords[d][chosen] if selected is not None else coords[d]
            if a_d:
                c_sel = c_sel - a_d
            if box_stride == 1:
                box_flat.add_(c_sel)
            else:
                box_flat.add_(c_sel, alpha=box_stride)
        box_stride *= ext
    return chosen, box_flat


class SparsePlanApplier:
    """Apply sparse checkpoint patches directly to live model tensors using a
    `LoadPlan`, skipping unneeded names and falling back only where the plan
    requires `model.load_weights`."""

    def __init__(self, plan: LoadPlan, device: torch.device) -> None:
        self.plan = plan
        self.device = device

        # Deduplicated 1-D storage views keyed by (storage data_ptr, dst dtype).
        storage_keys: dict[tuple[int, torch.dtype], int] = {}
        self._storage_views: list[torch.Tensor] = []

        # Per direct (non-empty) name: list of (geometry_key, dst_storage_offset).
        self._writes_by_name: dict[str, list[tuple[_WriteGeometry, int]]] = {}
        # Cache for identical `_WriteGeometry` instances so grouping uses fast
        # object/dataclass equality.
        geom_intern: dict[_WriteGeometry, _WriteGeometry] = {}

        for name, entry in plan.entries.items():
            dest = plan.get_dest(name)
            if not dest:  # None (fallback) or [] (unneeded on this rank)
                continue
            ckpt_shape = entry.shape
            numel = math.prod(ckpt_shape)
            use_int32 = numel < (1 << 31)
            write_specs: list[tuple[_WriteGeometry, int]] = []
            for box, dst in dest:
                key = (dst.untyped_storage().data_ptr(), dst.dtype)
                sid = storage_keys.get(key)
                if sid is None:
                    sid = len(self._storage_views)
                    storage_keys[key] = sid
                    self._storage_views.append(_storage_1d_view(dst))
                flat_range = _contiguous_flat_range(ckpt_shape, box)
                is_full = flat_range == (0, numel)
                eff_shape, eff_stride = _compact_strided_dims(
                    tuple(dst.shape), dst.stride()
                )
                dst_is_contig = len(eff_shape) == 1 and eff_stride[0] in (0, 1)
                geom = _WriteGeometry(
                    sid=sid,
                    ckpt_shape=ckpt_shape,
                    box=box,
                    flat_range=flat_range,
                    is_full_box=is_full,
                    dst_is_contig=dst_is_contig,
                    eff_shape=eff_shape,
                    eff_stride=eff_stride,
                    use_int32=use_int32,
                )
                geom = geom_intern.setdefault(geom, geom)
                write_specs.append((geom, dst.storage_offset()))
            self._writes_by_name[name] = write_specs

    @torch.no_grad()
    def apply_batch(
        self,
        model: torch.nn.Module,
        names: Sequence[str],
        shapes: Sequence[Sequence[int]],
        dtypes: Sequence[torch.dtype],
        counts: Sequence[int],
        indices: torch.Tensor,
        values_by_dtype: dict[torch.dtype, torch.Tensor],
        *,
        validate_unique_indices: bool = True,
    ) -> None:
        """Validate and apply one wire batch of sparse patches in input order."""
        numels = [math.prod(shape) for shape in shapes]
        _validate_sparse_batch(
            indices,
            values_by_dtype,
            counts,
            numels,
            validate_unique_indices=validate_unique_indices,
        )

        idx_cursor = 0
        val_cursors: dict[torch.dtype, int] = dict.fromkeys(values_by_dtype, 0)

        # Flush whenever a name repeats so later patches overwrite earlier ones
        # in input order. Direct writes are grouped by (src_dtype, geometry) so
        # patches targeting the same storage with identical geometry (e.g. all
        # local MoE experts in a layer) fuse into one vectorized scatter with no
        # GPU argsort over storage ids.
        seen_names: set[str] = set()
        pending_direct: dict[
            tuple[torch.dtype, _WriteGeometry],
            list[tuple[int, torch.Tensor, torch.Tensor]],
        ] = {}
        pending_fallbacks: list[CheckpointWeightPatch] = []

        def flush() -> None:
            if pending_direct:
                chunk = chunk_elements(self.device, _INPLACE_APPLY_CHUNK)
                for (_, geom), items in pending_direct.items():
                    self._apply_geom_group(geom, items, chunk)
                pending_direct.clear()
            if pending_fallbacks:
                load_checkpoint_weight_patches(
                    model,
                    pending_fallbacks,
                    validate_unique_indices=False,
                )
                pending_fallbacks.clear()
            seen_names.clear()

        for name, shape, dtype, count in zip(
            names, shapes, dtypes, counts, strict=True
        ):
            patch_indices = indices[idx_cursor : idx_cursor + count]
            idx_cursor += count
            v_cur = val_cursors[dtype]
            patch_values = values_by_dtype[dtype][v_cur : v_cur + count]
            val_cursors[dtype] = v_cur + count

            if count == 0:
                continue

            dest = self.plan.get_dest(name)
            if dest == []:
                # Not needed on this rank (non-local EP expert, other PP stage,
                # or skipped tied alias).
                continue

            if name in seen_names:
                flush()
            seen_names.add(name)

            if dest is None:
                pending_fallbacks.append(
                    CheckpointWeightPatch(
                        name=name,
                        shape=tuple(shape),
                        dtype=dtype,
                        values=patch_values,
                        indices=patch_indices,
                    )
                )
                continue

            for geom, base_offset in self._writes_by_name[name]:
                pending_direct.setdefault((dtype, geom), []).append(
                    (base_offset, patch_indices, patch_values)
                )

        flush()

    def _apply_geom_group(
        self,
        geom: _WriteGeometry,
        items: list[tuple[int, torch.Tensor, torch.Tensor]],
        chunk: int,
    ) -> None:
        """Apply all patches sharing `(src_dtype, geom)` into `geom.sid`'s
        storage in bounded-memory chunks."""
        dst_view = self._storage_views[geom.sid]
        pending: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        pending_elems = 0

        def flush_pending() -> None:
            nonlocal pending_elems
            if not pending:
                return
            if len(pending) == 1:
                base_offset, idx, val = pending[0]
                for lo in range(0, idx.numel(), chunk):
                    hi = min(lo + chunk, idx.numel())
                    self._scatter_chunk(
                        dst_view, geom, idx[lo:hi], val[lo:hi], base_offset, None, None
                    )
            else:
                counts = torch.tensor(
                    [idx.numel() for _, idx, _ in pending],
                    dtype=torch.long,
                    device=self.device,
                )
                bases = torch.tensor(
                    [base_offset for base_offset, _, _ in pending],
                    dtype=torch.long,
                    device=self.device,
                )
                all_idx = torch.cat([idx for _, idx, _ in pending])
                all_val = torch.cat([val for _, _, val in pending])
                self._scatter_chunk(dst_view, geom, all_idx, all_val, 0, bases, counts)
            pending.clear()
            pending_elems = 0

        for item in items:
            n = item[1].numel()
            if pending and pending_elems + n > chunk:
                flush_pending()
            pending.append(item)
            pending_elems += n
            if pending_elems >= chunk:
                flush_pending()
        flush_pending()

    def _scatter_chunk(
        self,
        dst_view: torch.Tensor,
        geom: _WriteGeometry,
        idx: torch.Tensor,
        val: torch.Tensor,
        single_base: int,
        bases: torch.Tensor | None,
        counts: torch.Tensor | None,
    ) -> None:
        """Filter and scatter one chunk of elements sharing `geom` into
        `dst_view`."""
        work_idx = idx if geom.use_int32 else idx.to(torch.long)

        if geom.is_full_box:
            # Fast path: every index hits; zero filtering and zero sync.
            box_flat = work_idx
            v_sel = val
            if bases is not None:
                assert counts is not None
                base_off = torch.repeat_interleave(
                    bases, counts, output_size=work_idx.numel()
                )
            else:
                base_off = None
        elif geom.flat_range is not None:
            # Fast path: contiguous flat range (e.g. row-TP slices, QKV,
            # gate/up_proj, embed_tokens, lm_head) -- no `%` or `//`.
            flat_lo, flat_hi = geom.flat_range
            if flat_lo == 0:
                mask = work_idx < flat_hi
            elif flat_hi == math.prod(geom.ckpt_shape):
                mask = work_idx >= flat_lo
            else:
                mask = (work_idx >= flat_lo) & (work_idx < flat_hi)
            chosen = mask.nonzero().view(-1)
            if chosen.numel() == 0:
                return
            box_flat = work_idx[chosen]
            if flat_lo:
                box_flat = box_flat - flat_lo
        else:
            # General N-D slice (e.g. column-TP down_proj / o_proj, arbitrary
            # multi-dim box) using scalar constants in native int32.
            chosen, box_flat = _filter_and_map_nd(work_idx, geom.ckpt_shape, geom.box)
            if chosen.numel() == 0:
                return

        if not geom.is_full_box:
            v_sel = val[chosen]
            if bases is not None:
                assert counts is not None
                pids = torch.repeat_interleave(
                    torch.arange(bases.numel(), dtype=torch.int32, device=self.device),
                    counts,
                    output_size=work_idx.numel(),
                )
                base_off = bases[pids[chosen].to(torch.long)]
            else:
                base_off = None

        if geom.dst_is_contig:
            if geom.eff_stride[0] == 0:
                dst_off = torch.zeros_like(box_flat, dtype=torch.long)
            else:
                dst_off = box_flat.to(torch.long)
        else:
            dst_off = _map_box_flat_to_rel(box_flat, geom.eff_shape, geom.eff_stride)

        if base_off is not None:
            dst_off.add_(base_off)
        elif single_base:
            dst_off.add_(single_base)

        if v_sel.dtype != dst_view.dtype:
            v_sel = v_sel.to(dst_view.dtype)
        dst_view.index_copy_(0, dst_off, v_sel)
