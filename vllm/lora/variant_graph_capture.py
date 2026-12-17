# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-variant CUDA graphs for LoRA (`--lora-variants`).

A variant is a set of module names. Graphs are captured per variant with LoRA
ops only on its modules, and a batch uses the smallest variant covering its
adapters' modules, else `ALL_VARIANT`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config.lora import LoRAConfig
    from vllm.lora.model_manager import LoRAModelManager

logger = init_logger(__name__)

ALL_VARIANT = "__all__"


def parse_variants(lora_config: LoRAConfig | None) -> dict[str, frozenset[str]]:
    """Variant name -> module names, from `"o_proj;q_proj,k_proj,v_proj"`."""
    spec = lora_config.lora_variants if lora_config is not None else None
    variants = {}
    for group in (spec or "").split(";"):
        mods = frozenset(m.strip() for m in group.split(",") if m.strip())
        if mods:
            variants[",".join(sorted(mods))] = mods
    return variants


class LoRAVariants:
    """The `--lora-variants` of one LoRA manager and the CPU flag of each of
    its linear LoRA layers, set while capturing or running a variant that
    leaves the layer out."""

    def __init__(
        self, manager: LoRAModelManager, variants: dict[str, frozenset[str]]
    ) -> None:
        from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA

        self.variants = variants
        self._flags_for = ALL_VARIANT
        # One flag per distinct target list, shared by its layers.
        self._layers: dict[tuple[str, ...], torch.Tensor] = {}
        leaves = set()
        for name, layer in manager.modules.items():
            if not isinstance(layer, BaseLinearLayerWithLoRA):
                continue
            leaf = name.rsplit(".", 1)[-1]
            leaves.add(leaf)
            targets = tuple(
                getattr(layer.base_layer, "lora_packed_modules", None)
                or manager.packed_modules_mapping.get(leaf, [leaf])
            )
            layer.variant_skip_cpu = self._layers.setdefault(
                targets, torch.zeros(1, dtype=torch.bool, device="cpu")
            )
        self.known = frozenset(t for targets in self._layers for t in targets)
        # Names of a linear LoRA layer; other adapter modules (e.g. MoE
        # experts, embeddings) run in every graph, so they do not limit the
        # variant. A layer's own name stays even when it is no target.
        self.linear_modules = self.known | leaves
        unknown = set().union(*variants.values()) - self.known
        if ALL_VARIANT in variants:
            raise ValueError(f"--lora-variants must not name {ALL_VARIANT}.")
        if unknown:
            msg = (
                f"--lora-variants names unknown modules {sorted(unknown)}; "
                f"this model's LoRA modules are {sorted(self.known)}."
            )
            # A pipeline stage may lack modules that other stages have.
            if get_pp_group().world_size > 1:
                logger.warning(msg)
            else:
                raise ValueError(msg)

    def set_flags(self, variant: str) -> None:
        """Skip LoRA on the layers outside `variant`."""
        if variant == self._flags_for:
            return
        modules = self.variants.get(variant)
        for targets, flag in self._layers.items():
            flag.fill_(modules is not None and modules.isdisjoint(targets))
        self._flags_for = variant


def install_variants(manager: LoRAModelManager, lora_config: LoRAConfig) -> None:
    variants = parse_variants(lora_config)
    if not variants:
        return
    if not current_platform.is_cuda():
        # Only the GPU punica wrapper skips LoRA on a layer's flag.
        raise ValueError("--lora-variants is only supported on CUDA.")
    if manager.moe_ep_load_spec is not None:
        # Each EP rank loads only its experts' weights, so ranks could see
        # different adapter modules and replay different graphs.
        raise ValueError(
            "--lora-variants is not supported with expert-parallel MoE LoRA."
        )
    manager.lora_variants = LoRAVariants(manager, variants)
    logger.info("LoRA variants: %s", sorted(variants))


def variant_for_modules(
    variants: dict[str, frozenset[str]],
    module_sets: Iterable[frozenset[str] | None],
) -> str:
    """Smallest variant covering every set, else `ALL_VARIANT`. `None` (not
    known) never fits a variant."""
    union: frozenset[str] = frozenset()
    for mods in module_sets:
        if mods is None:
            return ALL_VARIANT
        union |= mods
    covering = [n for n, mods in variants.items() if union <= mods]
    if not union or not covering:
        return ALL_VARIANT
    return min(covering, key=lambda n: len(variants[n]))
