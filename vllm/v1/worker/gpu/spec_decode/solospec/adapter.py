# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Collection
from itertools import accumulate
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.lora.lora_model import LoRAModel
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.utils import get_adapter_absolute_path, get_supported_lora_modules
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.v1.worker.gpu.spec_decode.solospec.draft_pass import in_draft_pass

# A module of a LoRA adapter (see `_read_adapter`): the layer that computes it,
# the first output column of each part of the layer's output that it updates,
# its A, and its B with the adapter's scale.
_LoraModule = tuple[Any, list[int], torch.Tensor, torch.Tensor]


class DraftAdapter:
    """The SoloSpec adapter: a PEFT LoRA adapter that the target's linear
    layers apply only inside a draft pass.

    Every row of a draft pass uses the adapter. An adapted layer computes its
    draft product as its own product, with its own weight in its own format,
    plus the adapter's low-rank product (x Aᵀ) Bᵀ (`install`). No copy of a
    target weight is made: the adapter's factors are the only memory that the
    draft pass adds. vLLM's LoRA support instead selects an adapter per row,
    with kernels made for many small adapters.

    The layers of the decoder blocks in `skip_layers` (their module names) get
    no update: the draft pass does not run those blocks.
    """

    def __init__(
        self,
        model: nn.Module,
        adapter_path: str,
        dtype: torch.dtype,
        device: torch.device,
        skip_layers: Collection[str] = (),
    ) -> None:
        skipped = tuple(f"{name}." for name in skip_layers)
        path = get_adapter_absolute_path(adapter_path)
        modules: dict[Any, list[tuple[torch.Tensor, torch.Tensor, list[int]]]] = {}
        for layer, offsets, lora_a, lora_b in _read_adapter(
            model, path, dtype, skipped
        ):
            if isinstance(layer, GateLinear):
                raise ValueError(
                    "SoloSpec cannot apply an adapter to a router gate: GateLinear "
                    "computes its product from its own weight in kernels of its own."
                )
            modules.setdefault(layer, []).append((lora_a, lora_b, offsets))
        # (layer, its own method, its method inside a draft pass)
        self._methods: list[tuple[Any, Any, Any]] = [
            (
                layer,
                layer.quant_method,
                _LowRankUpdate(layer.quant_method, parts, device),
            )
            for layer, parts in modules.items()
        ]
        self.nbytes = sum(draft.nbytes for _, _, draft in self._methods)
        """Bytes of the adapter's factors on the device."""

    @property
    def replaced_layers(self) -> list[Any]:
        """The layers that the adapter changes: inside a draft pass they add
        the adapter's product to their own."""
        return [layer for layer, _, _ in self._methods]

    def install(self) -> None:
        """Gives each adapted layer its draft product, once, at load time: the
        layer's quant method becomes a `DraftLinearMethod`. No pass changes it."""
        for layer, own, draft in self._methods:
            layer.quant_method = DraftLinearMethod(own, draft)
            # The low-rank product takes the plain input, so the layer before
            # must not quantize it for the layer's own weight in a draft pass.
            layer.requires_unquantized_input = _UnquantizedInDraftPass(  # type: ignore[assignment]
                bool(layer.requires_unquantized_input)
            )


class DraftLinearMethod:
    """The quant method of an adapted linear layer. Inside a draft pass the
    layer computes its draft product, otherwise its own. Every other attribute
    is that of the layer's own method."""

    def __init__(self, own: Any, draft: Any) -> None:
        self.own = own
        self.draft = draft

    def apply(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        method = self.draft if in_draft_pass() else self.own
        return method.apply(layer, x, bias)

    def __getattr__(self, name: str) -> Any:
        if name in ("own", "draft"):
            raise AttributeError(name)
        return getattr(self.own, name)


class _UnquantizedInDraftPass:
    """`requires_unquantized_input` of an adapted layer: true inside a draft
    pass, the layer's own value outside. The callers that read it test its
    truth (see `get_input_quant_key`)."""

    def __init__(self, own: bool) -> None:
        self.own = own

    def __bool__(self) -> bool:
        return self.own or in_draft_pass()


class _LowRankUpdate:
    """Stands in for a linear layer's `quant_method` inside a draft pass: the
    layer's own product plus the adapter's low-rank product. Each adapter
    module of the layer adds (x Aᵀ) Bᵀ to the output columns that it updates.
    The A of all modules are stacked, so x Aᵀ is one product. The own product
    takes the plain input, as the low-rank product does."""

    def __init__(
        self,
        own: Any,
        modules: list[tuple[torch.Tensor, torch.Tensor, list[int]]],
        device: torch.device,
    ) -> None:
        # modules: (A, B with the adapter's scale, first output column of
        # each output part that the module updates).
        self.own = own
        self.lora_a = torch.cat([a for a, _, _ in modules]).to(device)
        self.lora_b = [b.to(device) for _, b, _ in modules]
        ranks = [0, *accumulate(a.shape[0] for a, _, _ in modules)]
        # (first and last column of x Aᵀ, B, first output column)
        self.parts = [
            (ranks[i], ranks[i + 1], self.lora_b[i], offset)
            for i, (_, _, offsets) in enumerate(modules)
            for offset in offsets
        ]

    @property
    def nbytes(self) -> int:
        return self.lora_a.nbytes + sum(b.nbytes for b in self.lora_b)

    def apply(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        output = self.own.apply(layer, x, bias)
        rows = output.view(-1, output.shape[-1])
        projected = F.linear(x, self.lora_a).view(rows.shape[0], -1)
        for start, end, lora_b, offset in self.parts:
            # One GEMM that adds to the output columns in place.
            rows[:, offset : offset + lora_b.shape[0]].addmm_(
                projected[:, start:end], lora_b.t()
            )
        return output


def _read_adapter(
    model: nn.Module, path: str, dtype: torch.dtype, skipped: tuple[str, ...]
) -> list[_LoraModule]:
    """The modules of the LoRA adapter in `path`, on the CPU, except the
    modules whose names start with one of `skipped`."""
    packed = getattr(model, "packed_modules_mapping", {})
    expected_modules: set[str] = set()
    for name in get_supported_lora_modules(model):
        expected_modules.update(packed.get(name, [name]))
    mapper = getattr(model, "hf_to_vllm_mapper", None)

    peft_helper = PEFTHelper.from_local_dir(path, None)
    # The adapter rules of vLLM's LoRA support, at any rank: SoloSpec applies
    # the adapter with products of its own, so no LoRA kernel limits its rank.
    errors = peft_helper._validate_features()
    if peft_helper.bias != "none":
        errors.append("Adapter bias is not supported.")
    if errors:
        raise ValueError(" ".join(errors))
    adapter = LoRAModel.from_local_checkpoint(
        path,
        expected_modules,
        peft_helper=peft_helper,
        device="cpu",
        dtype=dtype,
        weights_mapper=mapper.get_rename_mapper() if mapper else None,
        skip_prefixes=getattr(model, "lora_skip_prefixes", None),
    )

    modules: list[_LoraModule] = []
    for name, weights in adapter.loras.items():
        if name.startswith(skipped):
            continue
        lora_a, lora_b = weights.optimize().lora_a, weights.lora_b
        layer, offsets = _find_layer(model, name, packed, lora_b.shape[0])
        if lora_a.shape[1] != layer.input_size or not offsets:
            raise ValueError(
                f"The SoloSpec adapter's {name} maps {lora_a.shape[1]} to "
                f"{lora_b.shape[0]} features, which does not fit the target's "
                f"{type(layer).__name__} with {layer.input_size} inputs."
            )
        modules.append((layer, offsets, lora_a, lora_b))
    return modules


def _find_layer(
    model: nn.Module, name: str, packed: dict[str, list[str]], num_rows: int
) -> tuple[Any, list[int]]:
    """The layer that computes adapter module `name`, and the first output
    column of each part of the layer's output that the module's `num_rows`
    rows update. No column when the rows do not fit the layer."""
    layer: Any
    try:
        layer = model.get_submodule(name)
        return layer, [0] if layer.output_size == num_rows else []
    except AttributeError:
        pass
    parent, _, leaf = name.rpartition(".")
    for packed_name, children in packed.items():
        if leaf not in children:
            continue
        layer = model.get_submodule(f"{parent}.{packed_name}".lstrip("."))
        sizes = layer.output_sizes
        starts = [0, *accumulate(sizes)]
        # A layer can name the module of each output slice itself: a module
        # then updates every slice with its name.
        names = getattr(layer, "lora_packed_modules", None) or children
        if len(names) == len(sizes):
            return layer, [
                starts[i]
                for i, slice_name in enumerate(names)
                if slice_name == leaf and sizes[i] == num_rows
            ]
        # Fewer modules than slices: the first module covers slices from the
        # start, the last module slices up to the end.
        if leaf == children[0] and num_rows in starts:
            return layer, [0]
        if leaf == children[-1] and starts[-1] - num_rows in starts:
            return layer, [starts[-1] - num_rows]
        return layer, []
    raise ValueError(f"The SoloSpec adapter targets {name}, which the model lacks.")
