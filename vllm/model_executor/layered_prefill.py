# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal
from weakref import WeakKeyDictionary

from torch import nn

import vllm.distributed.parallel_state as parallel_state

LayerSlice = int | tuple[Literal["lower", "upper"], int] | None

_decoders: WeakKeyDictionary[nn.Module, nn.Module] = WeakKeyDictionary()


def get_layer_group_range(
    start_layer: int, end_layer: int, group_idx: int, num_groups: int
) -> tuple[int, int]:
    """Split the local PP partition into contiguous, nonempty groups."""
    num_layers = end_layer - start_layer
    if not 0 <= group_idx < num_groups <= num_layers:
        raise ValueError("Layer groups must be nonempty and lie within the PP rank.")
    size, remainder = divmod(num_layers, num_groups)
    start = start_layer + group_idx * size + min(group_idx, remainder)
    return start, start + size + (group_idx < remainder)


def get_layer_slice_range(
    start_layer: int, end_layer: int, layer_slice: LayerSlice, num_groups: int
) -> tuple[int, int, bool, bool]:
    """Return `(start, end, starts_rank, ends_rank)` for a local slice."""
    if layer_slice is None:
        return start_layer, end_layer, True, True
    if isinstance(layer_slice, int):
        start, end = get_layer_group_range(
            start_layer, end_layer, layer_slice, num_groups
        )
        return start, end, layer_slice == 0, layer_slice == num_groups - 1
    kind, group_idx = layer_slice
    group_start, group_end = get_layer_group_range(
        start_layer, end_layer, group_idx, num_groups
    )
    if kind == "lower":
        if group_idx == 0:
            raise ValueError("Lower decode slice is empty for group 0.")
        return start_layer, group_start, True, False
    if kind == "upper":
        if group_idx == num_groups - 1:
            raise ValueError("Upper decode slice is empty for the last group.")
        return group_end, end_layer, False, True
    raise ValueError(f"Unsupported layer slice: {layer_slice!r}")


def needs_intermediate_inputs(layer_slice: LayerSlice, is_first_pp_rank: bool) -> bool:
    """Whether `layer_slice` resumes from `intermediate_tensors`."""
    if not is_first_pp_rank:
        return True
    if layer_slice is None:
        return False
    if isinstance(layer_slice, int):
        return layer_slice > 0
    return layer_slice[0] == "upper"


def returns_intermediate_outputs(
    layer_slice: LayerSlice, num_groups: int, is_last_pp_rank: bool
) -> bool:
    """Whether `layer_slice` stops before the final norm and returns states."""
    if not is_last_pp_rank:
        return True
    if layer_slice is None:
        return False
    if isinstance(layer_slice, int):
        return layer_slice < num_groups - 1
    return layer_slice[0] == "lower"


def get_layered_decoder(model: nn.Module) -> nn.Module:
    """Return the module whose forward iterates `layers[start_layer:end_layer]`.

    Every model that supports PP this way can run local layer groups: a group
    is executed as if it were its own pipeline stage.
    """
    decoder = _decoders.get(model)
    if decoder is None:
        candidates = [
            module
            for module in model.modules()
            if isinstance(getattr(module, "layers", None), nn.ModuleList)
            and isinstance(getattr(module, "start_layer", None), int)
            and isinstance(getattr(module, "end_layer", None), int)
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Layered prefill requires {type(model).__name__} to contain one "
                "decoder with `layers`, `start_layer` and `end_layer`; found "
                f"{len(candidates)}."
            )
        decoder = _decoders[model] = candidates[0]
    return decoder


class _PPGroupView:
    def __init__(self, group: Any, is_first_rank: bool, is_last_rank: bool):
        self._group = group
        self.is_first_rank = is_first_rank
        self.is_last_rank = is_last_rank

    def __getattr__(self, name: str) -> Any:
        return getattr(self._group, name)


@contextmanager
def layer_group_context(
    model: nn.Module, layer_slice: LayerSlice, num_groups: int
) -> Iterator[None]:
    """Run only one local layer slice of `model`, or all layers if None.

    The decoder's layer range is narrowed and the PP group reports stage
    boundaries at the slice endpoints, so the model embeds only at the start
    of the rank and returns intermediate tensors before the end.
    """
    if layer_slice is None:
        yield
        return
    decoder = get_layered_decoder(model)
    pp = parallel_state.get_pp_group()
    full_range = decoder.start_layer, decoder.end_layer
    start, end, starts_rank, ends_rank = get_layer_slice_range(
        *full_range, layer_slice, num_groups
    )
    decoder.start_layer, decoder.end_layer = start, end
    parallel_state._PP = _PPGroupView(  # ty: ignore[invalid-assignment]
        pp,
        is_first_rank=pp.is_first_rank and starts_rank,
        is_last_rank=pp.is_last_rank and ends_rank,
    )
    try:
        yield
    finally:
        decoder.start_layer, decoder.end_layer = full_range
        parallel_state._PP = pp
