# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load plan: which part of each checkpoint tensor this rank needs, and where
in live memory those bytes go.

`plan_loads` traces the model's `load_weights` once (`bake.py`) on
the real tensors, between `start_reload` and `finish_reload` so that it
sees the layout direct mode actually restored (the NCCL engine does it at its
first target update), and reduces each traced `copy_` to a box of the
checkpoint tensor and a strided region of the target's storage
(`geometry.py`). A name is
direct only if every element it writes is a copy of one incoming element,
as bytes or through the loader's own `copy_` cast; anything else is a
fallback, which the engine sends in full through `load_weights`.
The plan holds for every later update of the same model.

`load_planned` loads full checkpoint tensors through `get_dest`; the NCCL
engine uses it. `SparsePlan` scatters sparse patches into the same
destinations (sparse NCCL). `get_boxes` (with `get_dest`) is for engines
that send or read only the slices a rank needs (sharded RDT, NCCL M2N).
"""

import functools
import heapq
import operator
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.sparse_scatter import (
    scatter_full_box,
    scatter_partial_box_1d,
    scatter_partial_box_2d,
)
from vllm.model_executor.model_loader.checkpoint_weight_patch import (
    CheckpointWeightPatch,
    load_checkpoint_weight_patches,
)
from vllm.model_executor.utils import storage_view

from .bake import Copy, Targets, Traced, trace_loads
from .direct import (
    check_checkpoint_layout_kept,
    direct_reload_active,
    mark_loaded,
    reloads_directly,
)
from .geometry import (
    Box,
    Fallback,
    Region,
    Write,
    box_and_region,
    byte_runs,
    byte_span,
    merge_writes,
)

if TYPE_CHECKING:
    from vllm.distributed.weight_transfer.base import ParamMeta

logger = init_logger(__name__)

__all__ = [
    "Box",
    "LoadPlan",
    "SparsePlan",
    "check_plannable",
    "check_sparse_plannable",
    "load_planned",
    "plan_loads",
]

Dest = tuple[tuple[Box, torch.Tensor], ...]


@dataclass(frozen=True, slots=True)
class Entry:
    name: str
    shape: tuple[int, ...]  # from the metadata
    dtype: torch.dtype
    boxes: tuple[Box, ...] | None  # what this rank needs; None: nothing
    writes: tuple[Write, ...] | None  # where it goes; None: fallback
    reason: str | None = None  # why it is a fallback


@dataclass(frozen=True, slots=True)
class LoadPlan:
    entries: dict[str, Entry]  # per declared name, in metadata order
    dests: dict[str, Dest]  # live tensors built at plan_loads; not data

    def get_boxes(self, name: str) -> tuple[Box, ...] | None:
        """Parts of the checkpoint tensor this rank needs; `None`: nothing.

        For engines that send or read only those slices (sharded RDT, NCCL
        M2N follow-ups); an engine that receives full tensors calls
        `load_planned` instead."""
        return self.entries[name].boxes

    def get_dest(self, name: str) -> list[tuple[Box, torch.Tensor]] | None:
        """(part of a box, live tensor) pairs: copying each part, reshaped to
        its tensor's shape, into that tensor is exactly what the loader would
        have written. `None`: fallback, send the full tensor through
        `load_weights`. Write only between `start_reload` and
        `finish_reload`, or anytime with an `in_place` plan; never read. A
        tensor may be in another dtype than the checkpoint tensor, so write
        it with `copy_`, not as raw bytes.

        `load_planned` copies full tensors through it; an engine that sends
        only `get_boxes` copies its slices the same way."""
        if self.entries[name].writes is None:
            return None
        return list(self.dests[name])


def plan_loads(
    model: torch.nn.Module,
    metadata: "Iterable[ParamMeta]",
    *,
    in_place: bool = False,
) -> LoadPlan:
    """Trace `model.load_weights` over the declared checkpoint tensors once
    and return where each lands on this rank.

    Call between `start_reload` and `finish_reload`: the plan traces the
    real tensors in the layout `begin_direct_reload` applied. With
    `in_place=True` (sparse updates), trace the live tensors instead, which
    `check_sparse_plannable` requires to hold checkpoint bytes. Incoming
    tensors are data-free traces, so nothing is loaded, and loaders' writes
    into checkpoint tensors (padding fills, `copy_(fn(param))`) are skipped.
    Writes into non-checkpoint tensors fed by a read of a checkpoint tensor
    (a mirror) land and are not restored: that name falls back and the
    update rewrites them. Module, parameter and buffer state a loader sets stays,
    as it would after `load_weights`.

    Raises:
        ValueError: a name is declared twice.
        RuntimeError: the model cannot be planned.

    """
    if in_place:
        check_sparse_plannable(model)
    else:
        check_plannable(model)
        if not direct_reload_active(model):
            raise RuntimeError(
                "load plan: call plan_loads between start_reload and finish_reload; "
                "the plan takes its layout from what the direct reload restored"
            )
    metas: dict[str, ParamMeta] = {}
    for meta in metadata:
        if meta.name in metas:
            raise ValueError(f"load plan: {meta.name!r} is declared twice")
        metas[meta.name] = meta
    # TODO(#54477 F2): refuse when a name of the required set (cold-start
    # checkpoint names minus `is_unused_checkpoint_weight` and
    # VLLM_DIRECT_RELOAD_EXCLUDE_REGEX) is missing from `metas`.

    t0 = time.perf_counter()
    targets = Targets(model)
    # the trace loads nothing: keep it out of the update's completeness record
    loaded = model.__dict__.pop("_loaded_params", None)
    try:
        traced = trace_loads(model, metas, targets)
    finally:
        if loaded is not None:
            model._loaded_params = loaded
    if traced.lonely:
        lonely = traced.lonely
        raise RuntimeError(
            f"load plan: {len(lonely)} fallback names write nothing themselves "
            f"(e.g. {lonely[:3]}); their loaders combine several checkpoint "
            "tensors. Move the combine into process_weights_after_loading."
        )
    for name, reason in _overlaps(traced, targets).items():
        traced.reasons.setdefault(name, reason)
    entries = {name: _entry(meta, traced, targets) for name, meta in metas.items()}
    dests = {
        name: tuple((w.src, _dest(targets, w, e.dtype)) for w in e.writes)
        for name, e in entries.items()
        if e.writes is not None
    }
    plan = LoadPlan(entries=entries, dests=dests)
    _report(plan, time.perf_counter() - t0)
    return plan


def load_planned(
    model: torch.nn.Module,
    plan: LoadPlan,
    weights: Iterable[tuple[str, torch.Tensor]],
) -> None:
    """Load full checkpoint tensors as `plan` says: copy each direct name's
    boxes into its destinations, skip names this rank needs nothing of, and
    pass fallbacks to `model.load_weights`. Call between `start_reload`
    and `finish_reload`.

    Copies are batched, so each tensor `weights` yields must stay unchanged
    until this call returns: do not reuse one buffer across items."""
    fallbacks = []
    # (name, k) -> (dst, src); a name sent again replaces its copies.
    batch: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
    held = 0
    for name, full in weights:
        dest = plan.get_dest(name)
        if dest is None:
            fallbacks.append((name, full))
            continue
        for k, (box, tensor) in enumerate(dest):
            part = full[tuple(slice(start, stop) for start, stop in box)]
            batch[name, k] = (tensor, part.reshape(tensor.shape))
        if dest:
            held += full.nbytes
        for w in plan.entries[name].writes or ():  # loaded without load_weights
            mark_loaded(model, f"{w.module}.{w.tensor}" if w.module else w.tensor)
        # Bounds how many source tensors a streaming caller keeps alive.
        if held > _FLUSH_BYTES:
            _copy_all(batch)
            batch.clear()
            held = 0
    if batch:
        _copy_all(batch)
    if fallbacks:
        model.load_weights(fallbacks)


_FLUSH_BYTES = 2 << 30


def _copy_all(batch: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]]) -> None:
    """One `_foreach_copy_` over the batch; on failure, copy pair by pair to
    finish it or name the checkpoint tensor that failed."""
    try:
        torch._foreach_copy_(*map(list, zip(*batch.values())))
    except Exception as batched:
        logger.debug("load_planned: _foreach_copy_ failed (%s); copying each", batched)
        for (name, _), (dst, src) in batch.items():
            try:
                dst.copy_(src)
            except Exception as e:
                raise RuntimeError(
                    f"load_planned: copying {name!r} into its destination failed: {e}"
                ) from e


_SCATTER_CHUNK = 1 << 22  # patch elements mapped at once


class SparsePlan:
    """Writes sparse checkpoint patches (flat indices) into a plan's live
    destinations. Writes that share a storage and geometry (the experts of one
    fused parameter) differ only in offset, so each such group is one
    `index_copy_`."""

    def __init__(self, plan: LoadPlan):
        self._flat: dict[tuple[int, torch.dtype], torch.Tensor] = {}
        self._fused_calls = 0
        self._fused_elements = 0
        self._index_copy_calls = 0
        self._index_copy_elements = 0
        self._loader_fallbacks = 0
        self._loader_fallback_elements = 0
        self._fused_skip_calls: defaultdict[str, int] = defaultdict(int)
        self._fused_skip_elements: defaultdict[str, int] = defaultdict(int)
        self._partial_box_nd_shape_calls: defaultdict[tuple[int, ...], int] = (
            defaultdict(int)
        )
        self._partial_box_nd_shape_elements: defaultdict[tuple[int, ...], int] = (
            defaultdict(int)
        )
        # None: fallback; []: not needed on this rank; non-empty: (geometry, offset)
        self._writes: dict[str, list[tuple[tuple, int]] | None] = {}
        for name, entry in plan.entries.items():
            dest = plan.get_dest(name)
            if dest is None:
                self._writes[name] = None
                continue
            writes: list[tuple[tuple, int]] = []
            for box, dst in dest:
                storage = dst.untyped_storage()
                key = (storage.data_ptr(), dst.dtype)
                if key not in self._flat:
                    numel = storage.nbytes() // dst.itemsize
                    self._flat[key] = storage_view(
                        storage, 0, (numel,), (1,), dst.dtype
                    )
                geometry = (key, *_merge_box(entry.shape, box))
                geometry += _merge_strided(tuple(dst.shape), dst.stride())
                writes.append((geometry, dst.storage_offset()))
            self._writes[name] = writes

    @torch.no_grad()
    def apply(
        self, model: torch.nn.Module, patches: Iterable[CheckpointWeightPatch]
    ) -> None:
        """Apply validated sparse patches in order: direct names by scatter,
        fallbacks through `load_checkpoint_weight_patches`, unneeded skipped."""
        self._fused_calls = 0
        self._fused_elements = 0
        self._index_copy_calls = 0
        self._index_copy_elements = 0
        self._loader_fallbacks = 0
        self._loader_fallback_elements = 0
        self._fused_skip_calls.clear()
        self._fused_skip_elements.clear()
        self._partial_box_nd_shape_calls.clear()
        self._partial_box_nd_shape_elements.clear()
        groups: dict[tuple, list] = {}
        fallbacks: list[CheckpointWeightPatch] = []
        names: set[str] = set()
        for patch in patches:
            writes = self._writes[patch.name]
            if writes == [] or not patch.values.numel():
                continue  # not needed on this rank
            if patch.name in names:  # applied after the earlier patch of the name
                self._flush(model, groups, fallbacks)
                names.clear()
            names.add(patch.name)
            if writes is None:
                fallbacks.append(patch)
                continue
            for geometry, offset in writes:
                groups.setdefault(geometry, []).append(
                    (offset, patch.indices, patch.values)
                )
        self._flush(model, groups, fallbacks)
        logger.info(
            "sparse scatter stats: fused=%d calls/%d elements, "
            "index_copy=%d calls/%d elements, loader_fallback=%d/%d elements",
            self._fused_calls,
            self._fused_elements,
            self._index_copy_calls,
            self._index_copy_elements,
            self._loader_fallbacks,
            self._loader_fallback_elements,
        )
        if self._fused_skip_calls:
            logger.info(
                "sparse scatter fused skips: calls=%s, elements=%s",
                dict(self._fused_skip_calls),
                dict(self._fused_skip_elements),
            )
        if self._partial_box_nd_shape_elements:
            top_shapes = sorted(
                self._partial_box_nd_shape_elements.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:10]
            logger.info(
                "sparse scatter partial-box ND top shapes: %s",
                [
                    {
                        "shape": shape,
                        "calls": self._partial_box_nd_shape_calls[shape],
                        "elements": elements,
                    }
                    for shape, elements in top_shapes
                ],
            )

    def _flush(self, model, groups, fallbacks) -> None:
        for geometry, writes in groups.items():
            chunk: list = []
            size = 0
            n = _SCATTER_CHUNK
            for offset, indices, values in writes:
                for part in zip(indices.split(n), values.split(n)):
                    if chunk and size + len(part[0]) > n:
                        self._scatter(geometry, chunk)
                        chunk, size = [], 0
                    chunk.append((offset, *part))
                    size += len(part[0])
            self._scatter(geometry, chunk)
        groups.clear()
        if fallbacks:
            self._loader_fallbacks += len(fallbacks)
            self._loader_fallback_elements += sum(
                patch.values.numel() for patch in fallbacks
            )
            load_checkpoint_weight_patches(
                model, fallbacks, validate_unique_indices=False
            )
            fallbacks.clear()

    def _scatter(self, geometry: tuple, writes: list) -> None:
        key, shape, box, dst_shape, dst_stride = geometry
        if len(writes) == 1:
            offset: int | torch.Tensor = writes[0][0]
            index = writes[0][1]
            values = writes[0][2]
        else:
            index = torch.cat([i for _, i, _ in writes]).long()
            values = torch.cat([v for _, _, v in writes])
            offset = torch.repeat_interleave(
                torch.tensor([o for o, _, _ in writes], device=index.device),
                torch.tensor([len(i) for _, i, _ in writes], device=index.device),
                output_size=len(index),
            )
        full_box = box == tuple((0, n) for n in shape)
        if full_box and dst_stride != (1,):
            self._fused_skip_calls["strided_destination"] += 1
            self._fused_skip_elements["strided_destination"] += index.numel()
        if (
            not full_box
            and len(shape) == 1
            and dst_stride == (1,)
            and scatter_partial_box_1d(self._flat[key], index, values, offset, box[0])
        ):
            self._fused_calls += 1
            self._fused_elements += index.numel()
            return
        if (
            not full_box
            and len(shape) == 2
            and dst_stride == (1,)
            and scatter_partial_box_2d(
                self._flat[key], index, values, offset, shape, box
            )
        ):
            self._fused_calls += 1
            self._fused_elements += index.numel()
            return
        if not full_box:
            index = index.long()  # bounds may pass 2**31
        if not full_box:  # keep what lands in the box
            coords = _unravel(index, shape)
            inside = [
                (c >= a) & (c < b)
                for c, (a, b), n in zip(coords, box, shape)
                if (a, b) != (0, n)
            ]
            keep = functools.reduce(operator.and_, inside).nonzero().squeeze(1)
            index = None  # row-major position in the box
            for c, (a, b) in zip(coords, box):
                c = c[keep] - a if a else c[keep]
                index = c if index is None else index * (b - a) + c
            values = values[keep]
            if isinstance(offset, torch.Tensor):
                offset = offset[keep]
        if (
            full_box
            and dst_stride == (1,)
            and scatter_full_box(self._flat[key], index, values, offset)
        ):
            self._fused_calls += 1
            self._fused_elements += index.numel()
            return
        if full_box and dst_stride == (1,):
            self._fused_skip_calls["kernel_unavailable"] += 1
            self._fused_skip_elements["kernel_unavailable"] += index.numel()
        elif not full_box:
            if len(shape) != 2:
                ndim = len(shape)
                reason = f"partial_box_ndim_{ndim}"
                self._partial_box_nd_shape_calls[shape] += 1
                self._partial_box_nd_shape_elements[shape] += index.numel()
            elif dst_stride != (1,):
                reason = "partial_box_strided"
            elif not self._flat[key].is_contiguous():
                reason = "partial_box_noncontiguous_destination"
            elif isinstance(offset, torch.Tensor) and not offset.is_contiguous():
                reason = "partial_box_noncontiguous_offset"
            else:
                reason = "partial_box_kernel_rejected"
            self._fused_skip_calls[reason] += 1
            self._fused_skip_elements[reason] += index.numel()
        index = index.long()  # bounds may pass 2**31
        for c, s in zip(_unravel(index, dst_shape), dst_stride):
            offset = (c * s if s != 1 else c) + offset
        flat = self._flat[key]
        self._index_copy_calls += 1
        self._index_copy_elements += index.numel()
        flat.index_copy_(0, offset, values.to(flat.dtype))


def _unravel(index: torch.Tensor, shape: tuple[int, ...]) -> list[torch.Tensor]:
    """Row-major coordinates of flat `index` in `shape`."""
    coords = []
    for n in reversed(shape[1:]):
        coords.append(index % n)
        index = index // n
    return [index, *reversed(coords)]


def _merge_box(shape: tuple[int, ...], box: Box) -> tuple[tuple, Box]:
    """Fold each dim the box spans whole into the dim outside it: a row slice
    becomes one flat range, a whole tensor one whole dim."""
    dims: list[tuple[int, tuple[int, int]]] = []
    for n, (a, b) in zip(shape, box):
        if dims and (a, b) == (0, n):
            m, (pa, pb) = dims[-1]
            dims[-1] = (m * n, (pa * n, pb * n))
        else:
            dims.append((n, (a, b)))
    return tuple(n for n, _ in dims), tuple(r for _, r in dims)


def _merge_strided(shape: tuple[int, ...], stride: tuple[int, ...]) -> tuple:
    """Drop size-1 dims and merge dims contiguous with each other."""
    dims: list[tuple[int, int]] = []
    for n, s in zip(shape, stride):
        if n == 1:
            continue
        if dims and dims[-1][1] == s * n:
            dims[-1] = (dims[-1][0] * n, s)
        else:
            dims.append((n, s))
    return tuple(n for n, _ in dims) or (1,), tuple(s for _, s in dims) or (1,)


def check_plannable(model: torch.nn.Module) -> None:
    """Refuse a configuration no load plan supports: a reload mode other than
    direct, EPLB, and online quantization (its loaders quantize what they
    load). Reads only configuration, so an engine can call it
    before `start_reload` changes the model. Direct reload's own refusals
    run in `begin_direct_reload`.

    Raises:
        RuntimeError: the configuration cannot be planned.

    """
    if not reloads_directly(model):
        raise RuntimeError(
            "load plan: requires direct reload; this rank reloads layerwise "
            "(see its startup log)"
        )
    for name, module in model.named_modules():
        moe_config = getattr(module, "moe_config", None)
        parallel = getattr(moe_config, "moe_parallel_config", None)
        if getattr(parallel, "enable_eplb", False):
            raise RuntimeError(f"load plan: EPLB is not supported ({name})")
        if getattr(module, "quantizes_on_load", False):
            raise RuntimeError(f"load plan: online quantization ({name})")


def check_sparse_plannable(model: torch.nn.Module) -> None:
    """Refuse a model whose live tensors are not its checkpoint bytes, beyond
    `check_plannable`: post-load processing changed a layout or loader
    attribute, quantized, or repacked MoE weights, so sparse writes would land
    wrong.

    Raises:
        RuntimeError: the model cannot take sparse in-place writes.

    """
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    check_plannable(model)
    check_checkpoint_layout_kept(model)
    # These repack, reorder or pad expert weights after loading.
    repacked = {
        UnquantizedMoeBackend.FLASHINFER_TRTLLM,
        UnquantizedMoeBackend.FLASHINFER_CUTLASS,
        UnquantizedMoeBackend.FLASHINFER_CUTEDSL,
        UnquantizedMoeBackend.AITER,
        UnquantizedMoeBackend.MOONEP,
        UnquantizedMoeBackend.CPU,
        UnquantizedMoeBackend.XPU,
        UnquantizedMoeBackend.OOT,
    }
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if getattr(module, "allow_rocm_bf16x3_router_gemm", False):
            reason = "ROCm BF16x3 router GEMM keeps derived weights"
        elif not isinstance(method, QuantizeMethodBase) or isinstance(
            method, (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
        ):
            continue
        elif isinstance(method, UnquantizedFusedMoEMethod):
            if method.unquantized_backend not in repacked:
                continue
            reason = f"MoE backend {method.unquantized_backend} repacks weights"
        else:
            reason = f"quant method {type(method).__name__}"
        raise RuntimeError(f"sparse load plan: {reason} ({name})")


def _entry(meta: "ParamMeta", traced: Traced, targets: Targets) -> Entry:
    name, shape = meta.name, tuple(meta.shape)
    full: Box = tuple((0, n) for n in shape)
    try:
        if name in traced.reasons:
            raise Fallback(traced.reasons[name])
        copies = traced.copies.get(name, ())
        found = [_write(c, shape, meta.dtype, targets) for c in copies]
    except Fallback as e:
        return Entry(name, shape, meta.dtype, (full,), None, str(e))
    writes = [w for w in found if w is not None]
    if not writes:  # another PP stage, a non-local expert, a tied alias
        return Entry(name, shape, meta.dtype, None, ())
    merged = merge_writes(writes)
    boxes = tuple(dict.fromkeys(w.src for w in merged))
    return Entry(name, shape, meta.dtype, boxes, tuple(merged))


def _write(
    copy: Copy, shape: tuple[int, ...], dtype: torch.dtype, targets: Targets
) -> Write | None:
    """`copy` as a box and region; `None` if it copies nothing.

    Raises:
        Fallback: it is not a copy of checkpoint elements.

    """
    src = copy.src
    if src._geom is None:
        raise Fallback(src._lost or "not a view of the checkpoint tensor")
    # A cast is replayed from the checkpoint dtype, so a cast of a view in
    # another dtype cannot be.
    if src.dtype == copy.dtype or _same_bits(src.dtype, copy.dtype):
        cast = None
    elif src.dtype == dtype:
        cast = copy.dtype
    else:
        raise Fallback(
            f"casts {src.dtype} (a view of the {dtype} checkpoint tensor) "
            f"to {copy.dtype} at copy_"
        )
    target = targets.by_storage.get(copy.storage)
    if target is None:
        raise Fallback("copies into a tensor that is not a checkpoint tensor")
    size = (cast or dtype).itemsize
    rel = copy.byte_offset - target.byte_offset
    if rel % size or target.byte_offset % size:
        raise Fallback("copies into a destination viewed with another element size")
    if 0 in copy.shape:
        return None
    geom = src._geom
    if tuple(geom.shape) != copy.shape:
        if geom.numel() != prod(copy.shape):
            raise Fallback("broadcasting copy_")
        try:
            geom = geom.view(copy.shape)
        except RuntimeError:
            raise Fallback("copy_ with a reshape that is not a view") from None
    dims = list(zip(copy.shape, geom.stride(), copy.stride))
    box, dst_shape, dst_stride = box_and_region(shape, geom.storage_offset(), dims)
    return Write(
        box,
        target.module,
        target.tensor,
        Region(rel // size, dst_shape, dst_stride),
        cast,
    )


def _same_bits(a: torch.dtype, b: torch.dtype) -> bool:
    """Integer casts between equal widths keep every bit."""
    return a.itemsize == b.itemsize and not any(
        d.is_floating_point or d.is_complex or d == torch.bool for d in (a, b)
    )


def _dest(targets: Targets, write: Write, dtype: torch.dtype) -> torch.Tensor:
    """The live tensor of `write`, in `write.dtype` or else `dtype`."""
    dtype = write.dtype or dtype
    target = targets.by_name[(write.module, write.tensor)]
    r = write.dst
    offset = target.byte_offset // dtype.itemsize + r.offset
    storage = target.real.untyped_storage()
    return storage_view(storage, offset, r.shape, r.stride, dtype)


def _overlaps(traced: Traced, targets: Targets) -> dict[str, str]:
    """Names whose writes share a byte with another write: direct writes land
    in any order, so these go through `load_weights` in arrival order."""
    # Sweep byte spans; expand into runs only copies whose spans intersect.
    spans: dict[int, list[tuple[int, int, int, str, Copy]]] = defaultdict(list)
    for name, copies in traced.copies.items():
        for c in copies:
            if c.storage in targets.by_storage and 0 not in c.shape:
                start, stop = byte_span(
                    c.byte_offset, c.shape, c.stride, c.dtype.itemsize
                )
                spans[c.storage].append((start, stop, len(spans[c.storage]), name, c))
    reasons: dict[str, str] = {}
    for items in spans.values():
        items.sort()
        runs: dict[int, list[tuple[int, int]]] = {}  # sorted runs, by item id
        active: list[tuple[int, int, str, Copy]] = []  # heap of (stop, id, name, copy)
        for start, stop, i, name, c in items:
            while active and active[0][0] <= start:
                runs.pop(heapq.heappop(active)[1], None)
            for _, j, other, oc in active:
                if (name not in reasons or other not in reasons) and _runs_intersect(
                    _sorted_runs(runs, i, c), _sorted_runs(runs, j, oc)
                ):
                    reasons.setdefault(name, f"writes overlap with {other!r}")
                    reasons.setdefault(other, f"writes overlap with {name!r}")
            heapq.heappush(active, (stop, i, name, c))
    return reasons


def _sorted_runs(
    cache: dict[int, list[tuple[int, int]]], i: int, c: Copy
) -> list[tuple[int, int]]:
    """The sorted byte runs of copy `c` (item `i`), computed once."""
    if i not in cache:
        cache[i] = sorted(byte_runs(c.byte_offset, c.shape, c.stride, c.dtype.itemsize))
    return cache[i]


def _runs_intersect(ra: list[tuple[int, int]], rb: list[tuple[int, int]]) -> bool:
    """Whether two sorted lists of [start, stop) runs share a byte."""
    i = j = 0
    while i < len(ra) and j < len(rb):
        if ra[i][0] < rb[j][1] and rb[j][0] < ra[i][1]:
            return True
        if ra[i][1] <= rb[j][1]:
            i += 1
        else:
            j += 1
    return False


def _nbytes(entry: Entry) -> int:
    """What the engine moves for `entry` on this rank."""
    if entry.writes is None:
        return prod(entry.shape) * entry.dtype.itemsize
    boxes = entry.boxes or ()
    return sum(prod(b - a for a, b in box) for box in boxes) * entry.dtype.itemsize


def _report(plan: LoadPlan, seconds: float) -> None:
    """Every name at debug; fallbacks grouped by reason and a summary at info."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # kind: [n, bytes]
    fallbacks: dict[str, list[str]] = defaultdict(list)
    for e in plan.entries.values():
        kind = "fallback" if e.writes is None else "direct" if e.boxes else "unneeded"
        nbytes = _nbytes(e)
        counts[kind][0] += 1
        counts[kind][1] += nbytes
        if e.reason is not None:
            fallbacks[e.reason].append(e.name)
        suffix = f": {e.reason}" if e.reason else ""
        logger.debug("load plan: %s %s (%d bytes)%s", kind, e.name, nbytes, suffix)
    for reason, names in fallbacks.items():
        logger.info(
            "load plan: %d fallback names, e.g. %s: %s", len(names), names[:3], reason
        )
    logger.info(
        "load plan: %d names: %d direct (%.1f MiB), %d fallback (%.1f MiB), "
        "%d not needed on this rank; traced in %.2f s",
        len(plan.entries),
        counts["direct"][0],
        counts["direct"][1] / (1 << 20),
        counts["fallback"][0],
        counts["fallback"][1] / (1 << 20),
        counts["unneeded"][0],
        seconds,
    )
