# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Specialized decode providers: a thin seam so that a specialized decode
implementation (a mono kernel, a fused stage, ...) can be plugged in for an
(architecture, platform) pair - in tree or from a ``vllm.general_plugins``
plugin - without overriding the model class.

The contract separates **static gates** (startup admission, fail-fast) from
**dynamic gates** (per-step routing, smooth fallback to stock):

1. Registration: ``register_decode_provider(arch, platform, provider)``.
2. Static selection & Stage-1 refusal: ``decode_backend`` in
   ``additional_config`` (or ``--monokernel`` = ``"latency_specialized"``).
   ``"auto"`` (default): no provider. ``"latency_specialized"``: the
   highest-priority automatic provider of the architecture whose
   ``config_reasons`` are empty. ``"<name>"``: that provider. Nothing fits:
   one ValueError listing every candidate's reasons. Only classes declaring
   ``supports_decode_provider = True`` participate, before weight allocation.
   Models with an existing ``--monokernel`` path can declare
   ``named_decode_providers_only = True`` to keep that path unchanged.
   Named providers do not change global kernel flags.
3. After loading, ``build`` returns an executor and attaches it to the
   backbone via ``attach_executor``. The model uses ``specialized_decode_layers``.
4. The GPU runner binds caches after every KV initialization and calls
   ``after_step`` after each non-dummy forward, including graph replay.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, Protocol

import torch
from torch import nn

from vllm.logger import init_logger

logger = init_logger(__name__)

AUTO = "auto"
LATENCY_SPECIALIZED = "latency_specialized"


class Step(Protocol):
    def layer(self, idx: int) -> Callable | None:
        """The callable replacing decoder layer ``idx`` in this step (called
        like the layer), or None to run the layer."""


class DecodeExecutor(Protocol):
    def plan(self, positions: torch.Tensor, intermediate_tensors: Any) -> Step | None:
        """This step's plan from host state that is identical on every rank;
        None runs the stock layers. FULL graphs plan only at capture: the
        plan must cover every replay of that graph, including padded batches."""

    def bind_caches(self) -> None: ...

    def after_step(self) -> None: ...


@dataclass
class DecodeProvider:
    name: str
    config_reasons: Callable[[Any], list[str]] = lambda vllm_config: []
    """Stage-1 refusal: why it cannot serve the deployment (empty: it can)."""
    build: Callable[[nn.Module, Any], DecodeExecutor] | None = None
    """(model, vllm_config) -> executor, after load; None: the provider wires
    itself (e.g. a model-local hook) and only uses the switch."""
    priority: int = 0
    auto: bool = True
    """Eligible for ``latency_specialized``; False: by name only."""
    description: str = ""


# (arch, platform) -> providers
_providers: dict[tuple[str, str], dict[str, DecodeProvider]] = {}


def _platform() -> str:
    from vllm.platforms import current_platform

    return current_platform.device_type


def register_decode_provider(
    arch: str, platform: str, provider: DecodeProvider
) -> None:
    """Registers ``provider`` for ``arch`` on ``platform`` (a
    ``current_platform.device_type``, e.g. "xpu", "cuda"). Same name:
    replaced."""
    _providers.setdefault((arch, platform), {})[provider.name] = provider


def decode_providers(arch: str, platform: str | None = None) -> list[DecodeProvider]:
    ps = _providers.get((arch, platform or _platform()), {})
    return sorted(ps.values(), key=lambda p: (-p.priority, p.name))


def decode_backend(vllm_config) -> str:
    extra = getattr(vllm_config, "additional_config", None)
    backend = extra.get("decode_backend") if isinstance(extra, dict) else None
    if backend is None and getattr(vllm_config.kernel_config, "monokernel", False):
        backend = LATENCY_SPECIALIZED
    return backend or AUTO


def _architecture(vllm_config) -> str:
    mc = vllm_config.model_config
    arch = getattr(mc, "_architecture", None)
    return arch or (mc.architectures or [""])[0]


def resolve_decode_provider(
    vllm_config, arch: str | None = None, *, named_only: bool = False
) -> DecodeProvider | None:
    """Validate an opted-in deployment; the loaded model owns the result."""
    backend = decode_backend(vllm_config)
    if backend in (AUTO, "stock") or (named_only and backend == LATENCY_SPECIALIZED):
        return None
    arch = arch or _architecture(vllm_config)
    candidates = decode_providers(arch)
    if backend != LATENCY_SPECIALIZED:
        candidates = [p for p in candidates if p.name == backend]
        if not candidates:
            names = ", ".join(p.name for p in decode_providers(arch)) or "none"
            raise ValueError(
                f"decode_backend={backend!r}: no such specialized decode "
                f"provider for {arch} on {_platform()} (available: {names})"
            )
    else:
        candidates = [p for p in candidates if p.auto]
    verdicts = {p.name: p.config_reasons(vllm_config) for p in candidates}
    fits = [p for p in candidates if not verdicts[p.name]]
    if not fits:
        detail = "; ".join(f"[{n}] " + "; ".join(r) for n, r in verdicts.items())
        raise ValueError(
            f"decode_backend={backend!r} cannot serve {arch} on "
            f"{_platform()}: {detail or 'no specialized decode provider'} "
            "(use decode_backend=auto for the stock decode)"
        )
    provider = fits[0]
    refused = {n: r for n, r in verdicts.items() if r}
    logger.info(
        "Specialized decode provider %s selected for %s%s",
        provider.name,
        arch,
        f" (refused: {refused})" if refused else "",
    )
    return provider


def selected_decode_provider(vllm_config) -> str | None:
    """Name of the selected provider (resolving if needed), for in-tree
    implementations that check whether they were picked."""
    provider = resolve_decode_provider(vllm_config)
    return None if provider is None else provider.name


# ---------------------------------------------------------------- execution

_EXECUTOR_ATTR = "specialized_decode_executor"


def attach_executor(module: nn.Module, executor: DecodeExecutor) -> None:
    """Makes ``specialized_decode_plan(module, ...)`` use ``executor``."""
    setattr(module, _EXECUTOR_ATTR, executor)


def specialized_decode_plan(
    module: nn.Module, positions, intermediate_tensors
) -> Step | None:
    """Called once per forward by models with a layer-mode seam."""
    executor = getattr(module, _EXECUTOR_ATTR, None)
    return None if executor is None else executor.plan(positions, intermediate_tensors)


def specialized_decode_layers(
    module: nn.Module,
    positions: torch.Tensor,
    intermediate_tensors: Any,
    *,
    layers: Sequence[nn.Module] | None = None,
    start_layer: int | None = None,
    end_layer: int | None = None,
) -> Iterator[tuple[int, Callable]]:
    """Yields ``(layer_idx, layer_or_kernel)`` for a model's decoder loop.

    Calls ``specialized_decode_plan`` once per step. When no executor is
    attached or the dynamic plan returns ``None`` (prefill, mixed, large
    batch), returns the plain stock iterator with zero per-layer overhead.
    """
    all_layers = module.layers if layers is None else layers
    start = module.start_layer if start_layer is None else start_layer
    end = module.end_layer if end_layer is None else end_layer
    stock = enumerate(islice(all_layers, start, end), start=start)
    specialized = specialized_decode_plan(module, positions, intermediate_tensors)
    if specialized is None:
        return stock

    def replacements() -> Iterator[tuple[int, Callable]]:
        for idx, layer in stock:
            replacement = specialized.layer(idx)
            yield idx, layer if replacement is None else replacement

    return replacements()


def build_decode_executor(model: nn.Module, vllm_config) -> DecodeExecutor | None:
    """Build once after loading, before profiling or graph capture."""
    provider = getattr(model, "decode_provider", None)
    if not isinstance(provider, DecodeProvider) or provider.build is None:
        return None
    return provider.build(model, vllm_config)
