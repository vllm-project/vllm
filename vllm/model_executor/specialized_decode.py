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
   one ValueError listing every candidate's reasons. Resolved once per process
   before the model is built (``model_loader.utils.initialize_model``), so
   stage-1 refusals happen before any weight is allocated.
3. Dynamic execution: the provider's ``build`` (after load, before memory
   profiling and graph capture; through the model runner state) returns an
   executor and attaches it to the module whose layer loop it serves
   (``attach_executor``). Models that opt in call
   ``specialized_decode_plan(self, positions, intermediate_tensors)`` once per
   forward and run ``step.layer(i) or layer`` in their layer loop.
4. Lifecycle: the model runner state calls ``executor.bind_caches()`` after
   every KV-cache bind (``initialize_kv_cache`` and ``rebind_kv_cache``) and
   ``executor.after_step()`` once per step (fail-stop).
5. Optional, for an executor that serves them: the MTP drafter
   (``register_drafter`` from the drafter's ``__init__``; the executor
   attaches itself to it and answers ``specialized_draft_plan`` with a step
   whose ``layer(i)`` and ``prologue`` replace the drafter's layer and its
   pre-fc norms + fc) and the logits (``executor.sampling``: the model state
   hands the sampler, the batch and the logits projection to it, so it can
   sample on a reduction of the logits instead of the all-gathered logits).

Without a provider every helper is a no-op and the default path is unchanged.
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


class DraftStep(Step, Protocol):
    def prologue(
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """The drafter's ``fc([norm(e); norm(h)])`` of this step."""


class LogitsSampling(Protocol):
    """The executor's hold on the sampling of a step (optional)."""

    def prepare_inputs(self, input_batch: Any) -> None:
        """The batch of the step about to run (None: a dummy step)."""

    def custom_sampler(
        self, sampler: Any, speculative_config: Any, device: Any
    ) -> tuple[Any, Any] | None:
        """Wraps the sampler and the rejection sampler (None: keep them)."""

    def compute_sample_logits(
        self, model: Any, hidden_states: torch.Tensor, fallback: Callable
    ) -> torch.Tensor:
        """The logits the sampler takes; ``fallback(hidden_states)`` is the
        stock projection (with the all-gather)."""


class DecodeExecutor(Protocol):
    sampling: LogitsSampling | None

    def plan(
        self, positions: torch.Tensor, intermediate_tensors: Any
    ) -> Step | None:
        """This step's plan from host state that is identical on every rank;
        None runs the stock layers. Under FULL graphs it runs at capture."""

    def plan_draft(self, positions: torch.Tensor) -> DraftStep | None:
        """The MTP drafter's plan (executors that serve it)."""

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
# id(vllm_config) -> (arch, selected provider or None)
_selected: dict[int, tuple[str, DecodeProvider | None]] = {}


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


def decode_providers(
    arch: str, platform: str | None = None
) -> list[DecodeProvider]:
    ps = _providers.get((arch, platform or _platform()), {})
    return sorted(ps.values(), key=lambda p: -p.priority)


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
    vllm_config, arch: str | None = None
) -> DecodeProvider | None:
    """The provider this deployment runs (cached per config), None for the
    stock decode. Raises when the switch asks for one that cannot serve."""
    arch = arch or _architecture(vllm_config)
    cached = _selected.get(id(vllm_config))
    if cached is not None and cached[0] == arch:
        return cached[1]
    backend = decode_backend(vllm_config)
    provider = None
    if backend != AUTO:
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
    _selected[id(vllm_config)] = (arch, provider)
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


_DRAFT_ATTR = "specialized_draft_executor"
# MTP drafters of this process, built before the target's executor
_drafters: list[nn.Module] = []


def register_drafter(module: nn.Module, vllm_config) -> None:
    """Called by an MTP drafter's ``__init__``: when a specialized decode is
    requested, its executor may serve the drafter too (``drafters()``)."""
    if decode_backend(vllm_config) != AUTO:
        _drafters.append(module)


def drafters() -> list[nn.Module]:
    """The drafters registered so far; the provider's ``build`` takes them."""
    return list(_drafters)


def attach_draft_executor(module: nn.Module, executor: DecodeExecutor) -> None:
    setattr(module, _DRAFT_ATTR, executor)


def specialized_draft_plan(module: nn.Module, positions) -> DraftStep | None:
    """Called once per drafter forward by a drafter that opted in."""
    executor = getattr(module, _DRAFT_ATTR, None)
    return None if executor is None else executor.plan_draft(positions)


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
    return ((idx, specialized.layer(idx) or layer) for idx, layer in stock)


def model_state_with_provider(state_cls: type, model: nn.Module) -> type:
    """``state_cls`` extended with the selected provider's lifecycle (build
    after load, bind at every KV-cache bind/rebind, after_step per step), or
    ``state_cls`` unchanged."""
    provider = getattr(model, "decode_provider", None)
    if provider is None or provider.build is None:
        return state_cls

    class SpecializedDecodeState(state_cls):  # type: ignore[valid-type,misc]
        def __init__(self, vllm_config, model, *args, **kwargs):
            super().__init__(vllm_config, model, *args, **kwargs)
            self.specialized_decode = provider.build(model, vllm_config)

        def initialize_kv_cache(self, *args, **kwargs):
            super().initialize_kv_cache(*args, **kwargs)
            self.specialized_decode.bind_caches()

        def rebind_kv_cache(self, *args, **kwargs):
            if hasattr(super(), "rebind_kv_cache"):
                super().rebind_kv_cache(*args, **kwargs)
            self.specialized_decode.bind_caches()

        def _sampling(self):
            return getattr(self.specialized_decode, "sampling", None)

        def prepare_inputs(self, input_batch, req_states):
            if self._sampling() is not None:
                self._sampling().prepare_inputs(input_batch)
            return super().prepare_inputs(input_batch, req_states)

        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            if self._sampling() is not None:
                self._sampling().prepare_inputs(None)
            return super().prepare_dummy_inputs(num_reqs, num_tokens)

        def custom_sampler(self, sampler):
            custom = super().custom_sampler(sampler)
            if custom is not None or self._sampling() is None:
                return custom
            return self._sampling().custom_sampler(
                sampler, self.vllm_config.speculative_config, self.device
            )

        def compute_sample_logits(self, hidden_states):
            if self._sampling() is None:
                logits = super().compute_sample_logits(hidden_states)
            else:
                logits = self._sampling().compute_sample_logits(
                    self.model, hidden_states, super().compute_sample_logits
                )
            self.specialized_decode.after_step()
            return logits

    SpecializedDecodeState.__name__ = f"{provider.name}_{state_cls.__name__}"
    return SpecializedDecodeState
