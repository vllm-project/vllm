# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 expanded-slot layout helpers.

A GLM-5.4 checkpoint stores `P + L + C` physical decoder layers and is
executed as `P + K * L + C` effective layer slots:

* prelude slots `0 .. P-1`                  -> physical `0 .. P-1`
* cycle `0` slots `P .. P+L-1`            -> physical `P .. P+L-1`
* cycle `1..K-1` slots                      -> share physical `P .. P+L-1`
* coda slots `P+K*L .. P+K*L+C-1`           -> physical `P+L .. P+L+C-1`

Later-cycle slots share every weight-holding submodule with the first cycle
but own an independent MLA attention layer (and therefore KV cache).

Nothing in this module depends on vLLM runtime state; it only reads config
fields. Ported from SGLang `srt/configs/glm_loop.py`.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs

# DSA constraints of GLM-5.4.
GLM_LOOP_REQUIRED_INDEX_TOPK = 2048
# FlashMLA sparse kernels require the per-query index width (here the
# later-cycle sliding window) to be a multiple of 2 * B_TOPK.
GLM_LOOP_WINDOW_GRANULARITY = 128

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_GATE_RE = re.compile(r"^loop_region_gate_1_(\d+)\.(weight|bias)$")


@dataclass(frozen=True)
class GlmLoopLayout:
    """Frozen effective-slot layout derived once from model config fields."""

    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int
    physical_layers: int
    effective_layers: int
    first_cycle_start: int
    cycle_starts: tuple[int, ...]
    first_coda_slot: int
    # effective slot -> physical checkpoint layer
    effective_to_physical: tuple[int, ...]
    # (later-cycle slot, first-cycle slot) sharing pairs
    alias_pairs: tuple[tuple[int, int], ...]
    # effective slot ids that begin a loop cycle or the coda region
    region_boundaries: tuple[int, ...]

    @property
    def first_loop_end(self) -> int:
        return self.first_cycle_start + self.loop_layers

    @property
    def coda_shift(self) -> int:
        """Coda checkpoint layers are shifted by `(K-1) * L` on load."""
        return (self.cycles - 1) * self.loop_layers

    def is_cycle0_slot(self, slot: int) -> bool:
        return self.first_cycle_start <= slot < self.first_loop_end

    def cycle_index(self, slot: int) -> int:
        """0-based cycle owning `slot` (valid for loop slots)."""
        return (slot - self.first_cycle_start) // self.loop_layers


def _validate_glm_loop_config(config) -> tuple[int, int, int, int]:
    P = config.loop_prelude_layers
    L = config.loop_layers
    K = config.loop_cycles
    C = config.loop_coda_layers
    if not (isinstance(P, int) and P >= 0):
        raise ValueError(f"loop_prelude_layers must be an int >= 0, got {P!r}")
    if not (isinstance(L, int) and L > 0):
        raise ValueError(f"loop_layers must be an int > 0, got {L!r}")
    if not (isinstance(K, int) and K >= 2):
        raise ValueError(f"loop_cycles must be an int >= 2, got {K!r}")
    if not (isinstance(C, int) and C >= 0):
        raise ValueError(f"loop_coda_layers must be an int >= 0, got {C!r}")

    if config.index_topk != GLM_LOOP_REQUIRED_INDEX_TOPK:
        raise ValueError(
            f"GLM LoopLM requires index_topk={GLM_LOOP_REQUIRED_INDEX_TOPK}, "
            f"got {config.index_topk!r}"
        )
    if config.loop_swa_window <= 0:
        raise ValueError(
            "GLM LoopLM requires loop_swa_window > 0 for the dual-bank "
            f"attention, got {config.loop_swa_window!r}"
        )
    return P, L, K, C


def resolve_glm_loop_layout(config) -> GlmLoopLayout:
    """Build a `GlmLoopLayout` from config fields without mutating it."""
    P, L, K, C = _validate_glm_loop_config(config)
    effective_layers = P + K * L + C
    cycle_starts = tuple(P + cycle * L for cycle in range(K))
    first_coda_slot = P + K * L

    effective_to_physical = []
    for slot in range(effective_layers):
        if slot < P:
            effective_to_physical.append(slot)
        elif slot < first_coda_slot:
            effective_to_physical.append(P + (slot - P) % L)
        else:
            effective_to_physical.append(slot - (K - 1) * L)

    return GlmLoopLayout(
        prelude_layers=P,
        loop_layers=L,
        cycles=K,
        coda_layers=C,
        physical_layers=P + L + C,
        effective_layers=effective_layers,
        first_cycle_start=P,
        cycle_starts=cycle_starts,
        first_coda_slot=first_coda_slot,
        effective_to_physical=tuple(effective_to_physical),
        alias_pairs=tuple(
            (cycle_starts[cycle] + offset, P + offset)
            for cycle in range(1, K)
            for offset in range(L)
        ),
        region_boundaries=cycle_starts + (first_coda_slot,),
    )


def expand_glm_loop_config(config) -> GlmLoopLayout:
    """Expand a physical GLM-5.4 HF config in place (idempotent).

    Rewrites `num_hidden_layers` to the effective slot count, records
    `loop_physical_num_hidden_layers`, derives `index_topk_pattern` and
    maps per-layer quantization exclusions onto every slot that shares them.
    """
    layout = resolve_glm_loop_layout(config)
    physical = "".join("F" if kind == "full" else "S" for kind in config.indexer_types)
    recorded = getattr(config, "loop_physical_num_hidden_layers", None)
    if recorded is None:
        if config.num_hidden_layers != layout.physical_layers:
            raise ValueError(
                "num_hidden_layers does not match the physical LoopLM layout: "
                f"num_hidden_layers={config.num_hidden_layers}, expected "
                f"P + L + C = {layout.physical_layers}"
            )
        config.loop_physical_num_hidden_layers = layout.physical_layers
        _expand_quantization_exclusions(config, layout)
    config.num_hidden_layers = layout.effective_layers
    config.index_topk_pattern = (
        physical[: layout.first_loop_end]
        + "S" * layout.coda_shift
        + physical[layout.first_loop_end :]
    )
    return layout


def _expand_quantization_exclusions(config, layout: GlmLoopLayout) -> None:
    quant_config = getattr(config, "quantization_config", None)
    if quant_config is None:
        return
    quant_config = deepcopy(quant_config)
    # Any module prefix, so multimodal shells ("model.language_model.layers.N")
    # expand like text-only checkpoints ("model.layers.N").
    layer_re = re.compile(r"^(|.*\.)layers\.(\d+)(\..*)?$")

    def expand_name(name: str) -> list[str] | None:
        """Slot-space names for one physical-space name, or None to keep as-is."""
        match = layer_re.match(name)
        if match is None:
            return None
        prefix, physical, suffix = match.groups()
        physical_id = int(physical)
        if physical_id >= layout.physical_layers:
            # Target-side MTP/NextN layer: no effective slot owns it.
            return None
        return [
            f"{prefix}layers.{slot}{suffix or ''}"
            for slot, source in enumerate(layout.effective_to_physical)
            if source == physical_id
        ]

    for key in (
        "ignored_layers",
        "modules_to_not_convert",
        "ignore",
        "exclude_modules",
    ):
        if not quant_config.get(key):
            continue
        expanded: list[str] = []
        for name in quant_config[key]:
            names = expand_name(name)
            expanded.extend([name] if names is None else names)
        quant_config[key] = list(dict.fromkeys(expanded))

    # Per-layer recipes (ModelOpt MIXED_PRECISION) are keyed by module name and
    # must follow the same physical -> slot fan-out, or later-cycle and coda
    # slots silently fall back to the unquantized path.
    quantized_layers = quant_config.get("quantized_layers")
    if quantized_layers:
        expanded_layers: dict = {}
        for name, recipe in quantized_layers.items():
            names = expand_name(name)
            for slot_name in [name] if names is None else names:
                expanded_layers[slot_name] = recipe
        quant_config["quantized_layers"] = expanded_layers

    config.quantization_config = quant_config


def remap_glm_loop_weight_name(name: str, layout: GlmLoopLayout) -> str | None:
    """Rewrite one physical checkpoint key into the effective-slot namespace.

    Returns `None` for target-side MTP/NextN keys (physical layer id at or
    beyond `physical_layers`); they must be dropped BEFORE the coda shift,
    otherwise a physical MTP layer would masquerade as a later-cycle slot.
    """
    layer_match = _LAYER_RE.match(name)
    if layer_match is not None:
        layer_id = int(layer_match.group(1))
        if layer_id >= layout.physical_layers:
            return None
        if layer_id >= layout.first_loop_end:
            return f"model.layers.{layer_id + layout.coda_shift}.{layer_match.group(2)}"
        return name

    gate_match = _GATE_RE.match(name)
    if gate_match is not None:
        gate_index, param = gate_match.groups()
        return f"model.loop_damp_gates.{gate_index}.{param}"
    return name


def check_glm_loop_gate_weights(
    layout: GlmLoopLayout, weight_names: Iterable[str]
) -> None:
    """Require every trained cycle gate, including both weight and bias."""
    expected = {
        f"model.loop_damp_gates.{cycle}.{param}"
        for cycle in range(layout.cycles)
        for param in ("weight", "bias")
    }
    missing = expected.difference(weight_names)
    if missing:
        raise RuntimeError(
            f"GLM LoopLM checkpoint is missing damp gates: {sorted(missing)}"
        )


def compute_glm_loop_damp_beta(
    gate: nn.Module, cycle_input: torch.Tensor
) -> torch.Tensor:
    """Per-token `beta = sigmoid(gate(norm(x)))`.

    The RMSNorm is parameter-free and, matching the Megatron training
    reference, passes no explicit eps: PyTorch then adds FP32's eps, also for
    BF16 input (not BF16's).
    """
    gate_input = torch.nn.functional.rms_norm(cycle_input, (cycle_input.size(-1),))
    if envs.VLLM_BATCH_INVARIANT:
        # cuBLASLt rejects the one-column GEMM that batch invariance pins.
        from vllm.model_executor.determinism.batch_invariant import (
            linear_batch_invariant,
        )

        return torch.sigmoid(linear_batch_invariant(gate_input, gate.weight, gate.bias))
    return torch.sigmoid(gate(gate_input))
