# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply dense or sparse weight updates in checkpoint coordinates.

The model's `load_weights` method still handles checkpoint-name mapping,
TP slicing, and packed parameters. Sparse patches use NaN to mark unchanged
checkpoint elements. The supported sparse-loader contract permits only final
same-shaped floating-point `Tensor.copy_` writes. A loader may transform the
incoming weight if the transform keeps NaN; loaders that transform the stored
parameter, multi-stage loaders, and custom-write loaders are unsupported.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from typing import NamedTuple

import torch

_DEFAULT_PATCH_CHUNK_BYTES = 512 << 20
_VALIDATE_CHUNK = 1 << 22  # unsorted indices checked at once

__all__ = [
    "CheckpointWeightPatch",
    "load_checkpoint_weight_patches",
    "validate_sparse_batch",
]


class CheckpointWeightPatch(NamedTuple):
    """Describe one dense or sparse checkpoint-coordinate update.

    Attributes:
        name: Checkpoint weight name passed to the model loader.
        shape: Full checkpoint tensor shape.
        dtype: Checkpoint tensor dtype.
        values: The flattened full tensor for a dense patch, or the values at
            `indices` for a sparse patch.
        indices: Flat indices into the full checkpoint tensor described by
            `shape`. `None` makes `values` a dense replacement.

    """

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    values: torch.Tensor
    indices: torch.Tensor | None = None


def _load_nan_masked_weights(
    model: torch.nn.Module,
    weights: list[tuple[str, torch.Tensor]],
) -> Iterable[str] | None:
    """Load NaN-masked checkpoint tensors while preserving runtime values at NaNs."""
    # Save the original copy_ so it can be restored after loading.
    original_copy = torch.Tensor.copy_

    # Enforce the sparse-loader contract and preserve destination values where
    # the corresponding source is NaN.
    def copy_non_nan_(
        destination: torch.Tensor,
        source: torch.Tensor,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        if not (
            destination.is_floating_point()
            and source.is_floating_point()
            and destination.shape == source.shape
        ):
            raise NotImplementedError(
                "Sparse checkpoint patches require a same-shaped "
                "floating-point final copy"
            )
        source = source.to(dtype=destination.dtype, device=destination.device)
        return torch.where(
            torch.isnan(source),
            destination,
            source,
            out=destination,
        )

    torch.Tensor.copy_ = copy_non_nan_
    try:
        return model.load_weights(weights)
    finally:
        torch.Tensor.copy_ = original_copy


def _validate_patch_structure(patch: CheckpointWeightPatch) -> int:
    if not patch.name:
        raise ValueError("Checkpoint weight name must be non-empty")
    if not isinstance(patch.dtype, torch.dtype):
        raise TypeError(f"{patch.name}: dtype must be a torch.dtype")
    if any(dim < 0 for dim in patch.shape):
        raise ValueError(f"{patch.name}: shape dimensions must be non-negative")
    if patch.values.ndim != 1:
        raise ValueError(f"{patch.name}: patch values must be a 1D tensor")

    numel = math.prod(patch.shape)
    if patch.indices is None:
        if patch.values.numel() != numel:
            raise ValueError(
                f"{patch.name}: dense patch has {patch.values.numel()} values "
                f"for a {numel}-element tensor"
            )
        return numel

    if not patch.dtype.is_floating_point:
        raise TypeError(
            f"{patch.name}: sparse checkpoint patches require a floating dtype "
            "because NaN is the unchanged-value sentinel"
        )
    if patch.indices.ndim != 1:
        raise ValueError(f"{patch.name}: sparse patch indices must be a 1D tensor")
    if patch.indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{patch.name}: sparse patch indices must be int32 or int64")
    if patch.indices.numel() != patch.values.numel():
        raise ValueError(
            f"{patch.name}: sparse indices and values must have matching lengths"
        )

    return numel


def _load_weight_chunk(
    model: torch.nn.Module,
    weights: list[tuple[str, torch.Tensor]],
    *,
    sparse: bool,
) -> set[str]:
    if not weights:
        return set()
    if sparse:
        loaded_names = _load_nan_masked_weights(model, weights)
    else:
        loaded_names = model.load_weights(weights)
    return set() if loaded_names is None else set(loaded_names)


def validate_sparse_batch(
    indices: torch.Tensor,
    values: Iterable[torch.Tensor],
    counts: Sequence[int],
    numels: Sequence[int],
    validate_unique_indices: bool = True,
) -> None:
    """Reject concatenated sparse patches (`counts[i]` indices into a tensor of
    `numels[i]` elements each) with NaN values, out-of-range indices or, if
    checked, an index repeated within a patch."""
    device = indices.device
    # NaN means "unchanged" on the native-loader path, so it is no value.
    invalid = torch.zeros((), dtype=torch.bool, device=device)
    for v in values:
        if v.is_floating_point():
            invalid |= torch.isnan(v).any()
    sizes = [(c, n) for c, n in zip(counts, numels, strict=True) if c]
    if sizes:
        lengths = torch.tensor([c for c, _ in sizes], device=device)
        limits = torch.tensor([n for _, n in sizes], device=device)
        ends = lengths.cumsum(0)
        not_increasing = indices[1:] <= indices[:-1]
        # A step from one patch into the next says nothing about either.
        not_increasing[ends[:-1] - 1] = False
        if not_increasing.any().item():
            # Whole patches at a time, so the int64 scratch stays bounded.
            end = first = 0
            while first < len(sizes):
                last, start = first, end
                while last < len(sizes) and (
                    last == first or end + sizes[last][0] - start <= _VALIDATE_CHUNK
                ):
                    end += sizes[last][0]
                    last += 1
                invalid |= _unsorted_invalid(
                    indices[start:end], sizes[first:last], validate_unique_indices
                )
                first = last
        else:
            # Strictly increasing indices cannot repeat, and the ends bound the rest.
            lowest, highest = indices[ends - lengths], indices[ends - 1]
            invalid |= (lowest < 0).any() | (highest >= limits).any()
    if invalid.item():
        reasons = (
            "NaN values, out-of-range indices, or duplicate indices"
            if validate_unique_indices
            else "NaN values or out-of-range indices"
        )
        raise ValueError(f"Sparse checkpoint patches contain {reasons}")


def _unsorted_invalid(
    indices: torch.Tensor, sizes: list[tuple[int, int]], validate_unique: bool
) -> torch.Tensor:
    device = indices.device
    patch = torch.repeat_interleave(
        torch.arange(len(sizes), device=device),
        torch.tensor([c for c, _ in sizes], device=device),
        output_size=len(indices),
    )
    limits = torch.tensor([n for _, n in sizes], device=device)
    index = indices.long()
    invalid = (index < 0).any() | (index >= limits[patch]).any()
    if validate_unique:
        key = torch.sort(patch * max(n for _, n in sizes) + index).values
        invalid |= (key[1:] == key[:-1]).any()
    return invalid


def _validate_sparse_patches(
    patches: list[CheckpointWeightPatch],
    max_chunk_bytes: int,
    validate_unique_indices: bool,
) -> None:
    """Check whole batches at once, since launching work per patch is slow."""
    batches: list[list[CheckpointWeightPatch]] = []
    batch_bytes = 0
    # A batch gets concatenated, so patches of one device and dtype go together.
    for patch in sorted(
        patches, key=lambda p: (str(p.values.device), str(p.values.dtype))
    ):
        assert patch.indices is not None
        if not patch.indices.numel():
            continue
        patch_bytes = patch.values.nbytes + patch.indices.nbytes
        first = batches[-1][0].values if batches else None
        if (
            first is None
            or (first.device, first.dtype) != (patch.values.device, patch.values.dtype)
            or batch_bytes + patch_bytes > max_chunk_bytes
        ):
            batches.append([])
            batch_bytes = 0
        batches[-1].append(patch)
        batch_bytes += patch_bytes

    for batch in batches:
        device = batch[0].values.device
        validate_sparse_batch(
            torch.cat([p.indices.to(device) for p in batch if p.indices is not None]),
            [torch.cat([p.values for p in batch])],
            [p.values.numel() for p in batch],
            [math.prod(p.shape) for p in batch],
            validate_unique_indices,
        )


def _sparse_weight_filter(
    model: torch.nn.Module,
) -> Callable[[CheckpointWeightPatch], bool] | None:
    """Use the opted-in backbone's name mapping before checking ownership."""
    # A subclass can replace load_weights and redirect a remote name locally.
    if "sparse_weight_filter_backbone" not in vars(type(model)):
        return None
    backbone = getattr(model, "model", None)
    if (
        backbone is None
        or type(backbone) is not model.sparse_weight_filter_backbone
        or "load_weights" in vars(backbone)
        or getattr(backbone, "quant_config", None) is not None
    ):
        return None
    if "load_weights" in vars(model):
        tracked = vars(model).get("_tracked_class_loader")
        if tracked is None or model.load_weights is not tracked:
            return None

    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.models.utils import PPMissingLayer, WeightsMapper

    mapper = getattr(backbone, "hf_to_vllm_mapper", None)
    if type(mapper) is not WeightsMapper or mapper.weights_transforms:
        return None

    # Never retain a placement decision across wire batches.
    @cache
    def remote_weights(layer: torch.nn.Module, block: str) -> set[str]:
        mlp = layer._modules.get(block)
        runner = getattr(mlp, "experts", None)
        if type(runner) is not MoERunner or "load_weights" in vars(runner):
            return set()
        routed = runner.routed_experts
        # Custom loaders (including expert substitution) can change ownership.
        if (
            type(routed) is not RoutedExperts
            or routed.quant_config is not None
            or "load_weights" in vars(routed)
        ):
            return set()
        manager = routed.expert_map_manager
        if (
            not manager.use_ep
            or manager.moe_parallel_config.enable_eplb
            or manager.num_fused_shared_experts
            or routed.moe_config.num_experts != routed.moe_config.num_logical_experts
            or manager.global_num_experts != routed.moe_config.num_experts
        ):
            return set()
        # Only exact per-expert projection weights, never scales or fused tensors.
        return {
            name + "weight"
            for _, name, expert_id, _ in routed.get_expert_mapping()
            if not manager.is_local_expert(expert_id)
        }

    def skip(patch: CheckpointWeightPatch) -> bool:
        name = patch.name
        if (
            len(patch.shape) != 2
            or patch.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or not name.startswith("model.layers.")
            or not name.endswith(".weight")
        ):
            return False
        relative = name.removeprefix("model.")
        mapped = mapper.map_name(relative)
        if mapped is None:
            return False
        index, _, tail = relative.removeprefix("layers.").partition(".")
        if not mapped.startswith(f"layers.{index}."):
            return False
        layer = backbone.layers._modules.get(index)
        if isinstance(layer, PPMissingLayer):
            return True
        block, _, key = tail.partition(".")
        return (
            layer is not None
            and key.startswith("experts.")
            and mapped == relative
            and key in remote_weights(layer, block)
        )

    return skip


@torch.no_grad()
def load_checkpoint_weight_patches(
    model: torch.nn.Module,
    patches: Iterable[CheckpointWeightPatch],
    *,
    max_chunk_bytes: int = _DEFAULT_PATCH_CHUNK_BYTES,
    validate_unique_indices: bool = True,
    filter_non_local: bool = False,
) -> set[str]:
    """Load ordered patches through the model's checkpoint loader.

    A call may contain either dense or sparse patches, but not both. A repeated
    name starts a new loader call, so patches for that weight are applied in input
    order. A later patch may update positions changed by an earlier patch. Each
    staged sparse patch creates a full checkpoint-shaped tensor whose NaNs mark
    unchanged elements. Each locally applied sparse patch must use one final same-shaped
    floating-point `Tensor.copy_`. Intermediate or unrelated `copy_` calls,
    loaders that transform the stored parameter, and custom write paths are
    unsupported. `max_chunk_bytes` is a batching target; one tensor may exceed
    it.

    Online checkpoint-format dense updates require the caller to manage vLLM's
    layerwise reload lifecycle. Sparse online updates modify initialized model
    tensors in place and must not use that lifecycle. Patch shapes, dtypes, value
    lengths, and sparse indices are validated before loading begins.

    This function does not roll back a partial update. If a loader fails after a
    write, some destinations may already be changed. Do not serve from the affected
    worker until a known baseline has been restored or the worker has been
    restarted.

    Args:
        model: Model whose native `load_weights` method applies the patches.
        patches: Dense replacements or sparse updates in checkpoint coordinates.
        max_chunk_bytes: Target checkpoint tensor bytes per
            `model.load_weights` call and patch bytes per sparse validation
            batch. A single tensor may exceed this target.
        validate_unique_indices: Whether to reject duplicate sparse indices within
            each patch. Repeated patches may update the same positions. Disable
            only for a trusted producer that already guarantees unique positions
            within each patch.
        filter_non_local: Skip staging validated non-local sparse weights on
            models that opt in. Leave disabled for plan fallbacks.

    Returns:
        Union of the weight names reported by all `model.load_weights` calls.

    """
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")

    patch_list = list(patches)
    patch_numels = [_validate_patch_structure(patch) for patch in patch_list]
    # All patches in one call must use the same dense or sparse representation.
    sparse_flags = {patch.indices is not None for patch in patch_list}
    if len(sparse_flags) > 1:
        raise ValueError("Dense and sparse checkpoint patches cannot be mixed")
    sparse = sparse_flags == {True}

    if sparse:
        _validate_sparse_patches(patch_list, max_chunk_bytes, validate_unique_indices)

    loaded_names: set[str] = set()
    # Collect checkpoint tensors for one model.load_weights() call.
    weight_chunk: list[tuple[str, torch.Tensor]] = []
    chunk_names: set[str] = set()
    chunk_bytes = 0

    skip = _sparse_weight_filter(model) if sparse and filter_non_local else None
    for patch, numel in zip(patch_list, patch_numels, strict=True):
        if skip is not None and skip(patch):
            continue
        # Count the full checkpoint tensor, including sparse NaN staging.
        checkpoint_tensor_bytes = (
            numel * torch.empty((), dtype=patch.dtype).element_size()
        )
        # Flush before exceeding the batching target. Repeated names also start a
        # new loader call so their patches are applied in input order.
        if weight_chunk and (
            chunk_bytes + checkpoint_tensor_bytes > max_chunk_bytes
            or patch.name in chunk_names
        ):
            loaded_names.update(_load_weight_chunk(model, weight_chunk, sparse=sparse))
            weight_chunk = []
            chunk_names = set()
            chunk_bytes = 0

        if patch.indices is None:
            checkpoint_tensor = patch.values.to(dtype=patch.dtype).view(patch.shape)
        else:
            # NaNs mark unchanged checkpoint positions; index_copy_ fills only
            # the positions supplied by this sparse patch.
            flat = torch.full(
                (numel,),
                float("nan"),
                dtype=patch.dtype,
                device=patch.values.device,
            )
            if patch.values.numel():
                flat.index_copy_(
                    0,
                    patch.indices.to(device=flat.device, dtype=torch.long),
                    patch.values.to(dtype=patch.dtype, device=flat.device),
                )
            checkpoint_tensor = flat.view(patch.shape)

        weight_chunk.append((patch.name, checkpoint_tensor))
        chunk_names.add(patch.name)
        chunk_bytes += checkpoint_tensor_bytes

    # Load the final partial chunk; the helper also accepts an empty chunk.
    loaded_names.update(_load_weight_chunk(model, weight_chunk, sparse=sparse))
    return loaded_names
