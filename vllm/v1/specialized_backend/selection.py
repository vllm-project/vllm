# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which specialized backend (if any) a deployment selects, per side.

A specialized backend is model- and hardware-specific code (a decode or prefill
executor, attention/indexer implementations, scheduling policies) that plugs into
vLLM core through the hooks of this package, `ModelState`, the attention
registration slots and the scheduler/connector interfaces. It is selected per side
through `--additional-config`:

    --additional-config '{"decode_backend": "sm107_specialized",
                          "prefill_backend": "sm107_specialized"}'

Each side is selected on its own. Nothing is selected by default (`"auto"`), and
then no backend module is imported and every hook keeps vLLM's stock behaviour.

Decode values:
- `"auto"` (default): vLLM's decode.
- `"latency_specialized"`: the model's specialized decode, the same switch as
  `--monokernel` (`KernelConfig.monokernel`, RFC #60904).
- `"sm107_specialized"`: a named specialized decode backend. It does not set
  `--monokernel`, so models that only know the generic switch are unaffected; a
  model that implements it opts in through `specialized_decode_backend()`.

Prefill values: `"auto"` (default) and `"sm107_specialized"` (the Kimi K3
specialized prefill: its kernels are chosen by the model per shape, and its plugin
fills the prefill attention slots: FlashInferMLASparseBackend's prefill KV insert
and sparse MLA, MLAAttention's fused W_UK query and SparseAttnIndexer's prefill
step).

A named backend's hook plugin (scheduler and connector policies, start-up hooks,
attention registrations; see `plugin.SpecializedBackendPlugin`) is imported by its
module path only when selected, so generic code never imports a model package.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.specialized_backend.plugin import SpecializedBackendPlugin

AUTO = "auto"
LATENCY_SPECIALIZED = "latency_specialized"
SM107_SPECIALIZED = "sm107_specialized"

DECODE_BACKEND_KEY = "decode_backend"
PREFILL_BACKEND_KEY = "prefill_backend"

# Values accepted for each side. `latency_specialized` is upstream's generic monokernel
# switch and has no plugin of its own (the model reads `kernel_config.monokernel`).
DECODE_BACKENDS: tuple[str, ...] = (AUTO, LATENCY_SPECIALIZED, SM107_SPECIALIZED)
PREFILL_BACKENDS: tuple[str, ...] = (AUTO, SM107_SPECIALIZED)

# Named backend -> side -> module path of its `SpecializedBackendPlugin` (the module
# exposes `PLUGIN`). Resolved lazily and only for the selected backends. A side
# without an entry has no core hooks to install (the model implements it alone).
_PLUGIN_MODULES: dict[str, dict[str, str]] = {
    SM107_SPECIALIZED: {
        # Kimi K3 specialized prefill: the prefill attention slots (a module
        # path, not an import: loaded only when selected).
        "prefill": "vllm.models.kimi_k3.nvidia.specialized_prefill.plugin",
    },
}


def _extra(additional_config: Any) -> Mapping[str, Any]:
    return additional_config if isinstance(additional_config, Mapping) else {}


def _get_additional_config(config: Any) -> Any:
    """`config` is a VllmConfig, or the `additional_config` mapping itself."""
    if isinstance(config, Mapping):
        return config
    return getattr(config, "additional_config", None)


def decode_backend(config: Any) -> str:
    """The selected decode backend name (`"auto"` when none is selected)."""
    value = _extra(_get_additional_config(config)).get(DECODE_BACKEND_KEY, AUTO)
    return AUTO if value is None else str(value)


def prefill_backend(config: Any) -> str:
    """The selected prefill backend name (`"auto"` when none is selected)."""
    value = _extra(_get_additional_config(config)).get(PREFILL_BACKEND_KEY, AUTO)
    return AUTO if value is None else str(value)


def specialized_decode_backend(config: Any) -> str | None:
    """The specialized decode backend selected (`"latency_specialized"` or a named
    backend), or None for vLLM's decode. `--monokernel` reads as
    `"latency_specialized"` once `VllmConfig` has resolved it."""
    backend = decode_backend(config)
    if backend != AUTO:
        return backend
    kernel_config = getattr(config, "kernel_config", None)
    if kernel_config is not None and getattr(kernel_config, "monokernel", False):
        return LATENCY_SPECIALIZED
    return None


def specialized_prefill_backend(config: Any) -> str | None:
    """The named specialized prefill backend selected, or None for vLLM's prefill."""
    backend = prefill_backend(config)
    return None if backend == AUTO else backend


def validate_prefill_backend(config: Any) -> None:
    """Raise on an unknown `prefill_backend` value. (`decode_backend` values are
    validated by the model that reads them, as on upstream: some models define
    their own.) Backends declared for the prefill side through
    `register_plugin_module` are accepted too."""
    backend = prefill_backend(config)
    registered = tuple(
        b
        for b, sides in _PLUGIN_MODULES.items()
        if "prefill" in sides and b not in PREFILL_BACKENDS
    )
    if backend not in PREFILL_BACKENDS and backend not in registered:
        allowed = (*PREFILL_BACKENDS, *registered)
        raise ValueError(
            f"additional_config {PREFILL_BACKEND_KEY}={backend!r} is not one of "
            f"{', '.join(allowed)}"
        )


def register_plugin_module(backend: str, side: str, module: str) -> None:
    """Declare the module (exposing `PLUGIN`) that installs `backend`'s core hooks
    for `side` ("decode" or "prefill"). Called by backend packages' entry points
    or by out-of-tree plugins; in-tree backends add a row to `_PLUGIN_MODULES`."""
    if side not in ("decode", "prefill"):
        raise ValueError(f"side must be 'decode' or 'prefill', got {side!r}")
    _PLUGIN_MODULES.setdefault(backend, {})[side] = module


def selected_backends(config: Any) -> dict[str, str]:
    """`{side: backend}` for each side that selects a named (plugin-capable)
    backend. Empty by default."""
    selected: dict[str, str] = {}
    decode = decode_backend(config)
    if decode not in (AUTO, LATENCY_SPECIALIZED):
        selected["decode"] = decode
    prefill = prefill_backend(config)
    if prefill != AUTO:
        selected["prefill"] = prefill
    return selected


def resolve_indexer_logits_dtype(config: Any) -> None:
    """Settle `attention_config.indexer_logits_dtype="auto"` for a deployment that
    selects `sm107_specialized` on either side (Kimi K3; `config` is a VllmConfig).

    The backend's decode and prefill indexer kernels run the MQA logits the way
    the served dev build did: on SM10x (where the logits kernels take MX-scaled
    inputs) BF16 head weights reduce in BF16 and emit BF16 logits (the specialized
    decode's `IndexerStage.decode_logits` always does), elsewhere FP32. So "auto"
    resolves to that here, the same rule as upstream's DeepSeek default. An
    explicit `indexer_logits_dtype` is kept. With no backend selected nothing
    changes: stock consumers resolve "auto" to FP32."""
    if SM107_SPECIALIZED not in selected_backends(config).values():
        return
    attention_config = getattr(config, "attention_config", None)
    if attention_config is None or attention_config.indexer_logits_dtype != AUTO:
        return
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    attention_config.indexer_logits_dtype = (
        "bfloat16" if mqa_logits_use_mx_scales() else "float32"
    )


def load_plugins(config: Any) -> tuple[SpecializedBackendPlugin, ...]:
    """The hook plugins of the selected backends, imported on first use (one per
    distinct module). Empty, and nothing imported, when no backend is selected."""
    modules: list[str] = []
    for side, backend in selected_backends(config).items():
        module = _PLUGIN_MODULES.get(backend, {}).get(side)
        if module is not None and module not in modules:
            modules.append(module)
    return tuple(importlib.import_module(m).PLUGIN for m in modules)
