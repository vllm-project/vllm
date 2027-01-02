# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Abstract base class for MoE kernel oracles."""

from abc import ABC
from collections.abc import Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast, get_args

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config.kernel import InTreeMoEBackend, MoEBackend
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey

logger = init_logger(__name__)

# Sentinel for the per-call `activation_key` override: `None` is a legitimate
# key (BF16 activations), so absence needs its own value. Same idiom as
# `vllm.config.quantization._UNSET`.
_UNSET = cast("QuantKey | None", object())

BackendT = TypeVar("BackendT", bound=Enum)
Rejection = tuple[type[mk.FusedMoEExperts], str | None]


class RequantizationSourceExperts(mk.FusedMoEExperts):
    """Experts class selected for online requantization sources.

    Such a source only dequantizes its weights, so no kernel is ever built from
    it: it is returned as a class and never instantiated.
    """


class MoEKernelOracle(ABC, Generic[BackendT]):
    """Abstract base for MoE kernel-selection oracles.

    Concrete oracles provide `name` and `backend_to_kernel_cls` today; the
    remaining methods below are the #37753 migration target and are still
    implemented per module, so they are declared but not enforced.
    """

    # Display name for the shared log helpers below; subclasses must set it.
    name: ClassVar[str]

    # Backend returned (with `RequantizationSourceExperts`) when selection is
    # skipped for an online requantization source, which only dequantizes weights.
    # Oracles supporting requantization sources set it to their enum's `NONE`.
    # NB: `NONE` may carry other meanings in some enums (e.g. no backend on an
    # out-of-tree platform for fp8, kernel-less online mxfp4): see each enum.
    placeholder_backend: BackendT

    # Oracles opt in to platform-registered experts with their own enum member.
    oot_backend: BackendT | None = None
    # When True, an explicit OOT name with no candidates claiming this oracle's
    # quant scheme returns `None` instead of raising (e.g. unquantized layers on
    # a model pinned to a quantization-only OOT backend).
    fallback_on_unclaimed_oot: ClassVar[bool] = False
    # When True, `auto` quietly skips OOT backends with no candidates claiming
    # this oracle's quant scheme instead of probing and logging warnings.
    skip_unclaimed_oot_in_auto: ClassVar[bool] = False

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        weight_key: "QuantKey | None" = None,
        activation_key: "QuantKey | None" = None,
    ) -> None:
        # Deployment inputs shared by every backend probe of one selection.
        self.moe_config = moe_config
        self.weight_key = weight_key
        self.activation_key = activation_key

    def backend_enum_cls(self) -> type[BackendT]:
        """Return the concrete `Enum` class enumerating this oracle's
        backends (e.g. `UnquantizedMoeBackend`, `Fp8MoeBackend`)."""
        raise NotImplementedError

    @classmethod
    def maybe_skip_for_requantization_source(
        cls,
    ) -> tuple[BackendT, type[mk.FusedMoEExperts]] | None:
        """Skip backend selection for online requantization sources."""
        from vllm.model_executor.layers.quantization.online.requantization import (
            is_requantization_source,
        )

        if not is_requantization_source():
            return None
        return cls.placeholder_backend, RequantizationSourceExperts

    def get_priority_backends(self, moe_config: FusedMoEConfig) -> list[BackendT]:
        """Return platform-appropriate backends in priority order for
        this `moe_config`."""
        raise NotImplementedError

    def backend_to_kernel_cls(
        self, backend: BackendT
    ) -> list[type[mk.FusedMoEExperts]]:
        """Map a backend enum value to its concrete `FusedMoEExperts`
        subclasses, in selection priority order.

        Implementations must forward to the module-level function at call time,
        not alias it with `= staticmethod(fn)`, which snapshots it at import.
        """
        raise NotImplementedError

    @classmethod
    def get_oot_backends(cls) -> dict[str, list[type[mk.FusedMoEExperts]]]:
        """Return normalized platform registrations for an oracle that supports them."""
        if cls.oot_backend is None:
            return {}
        backends = current_platform.get_moe_backends()
        if collisions := backends.keys() & get_args(InTreeMoEBackend):
            raise ValueError(
                f"Platform MoE backends use reserved names: {sorted(collisions)}"
            )
        normalized: dict[str, list[type[mk.FusedMoEExperts]]] = {}
        for name, entry in backends.items():
            if isinstance(entry, type):
                classes: list[Any] = [entry]
            elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
                classes = list(entry)
            else:
                raise ValueError(
                    f"Platform MoE backend {name!r} must map to a FusedMoEExperts "
                    "subclass or a sequence of subclasses."
                )
            if not classes:
                raise ValueError(
                    f"Platform MoE backend {name!r} registered no experts classes."
                )
            for experts_cls in classes:
                if not (
                    isinstance(experts_cls, type)
                    and issubclass(experts_cls, mk.FusedMoEExperts)
                ):
                    raise ValueError(
                        f"Platform MoE backend {name!r} contains invalid experts "
                        f"entry {experts_cls!r}; expected FusedMoEExperts subclass."
                    )
            normalized[name] = classes
        return normalized

    def _filter_oot_by_scheme(
        self, experts_classes: Sequence[type[mk.FusedMoEExperts]]
    ) -> list[type[mk.FusedMoEExperts]]:
        """Return registered classes that claim this oracle's quantization scheme."""
        return [
            experts_cls
            for experts_cls in experts_classes
            if experts_cls._supports_quant_scheme(
                self.weight_key,
                experts_cls.executed_activation_key(
                    self.weight_key, self.activation_key
                ),
            )
        ]

    def has_eligible_oot_candidates(self) -> bool:
        """Whether any applicable OOT registration claims this oracle's scheme."""
        if self.oot_backend is None:
            return False
        requested = self.moe_config.moe_backend
        if requested != "auto" and requested in get_args(InTreeMoEBackend):
            return False
        backends = self.get_oot_backends()
        if requested != "auto":
            experts_classes = backends.get(requested)
            return bool(experts_classes and self._filter_oot_by_scheme(experts_classes))
        return any(self._filter_oot_by_scheme(classes) for classes in backends.values())

    def select_oot_backend(self) -> tuple[BackendT, type[mk.FusedMoEExperts]] | None:
        """Select a registered backend, or let the caller try in-tree selection.

        A named registration is required to support the configuration unless
        `fallback_on_unclaimed_oot` permits falling back when the backend
        registers no class for this oracle's quantization scheme. With `auto`,
        try registrations in order and warn if all probed backends are rejected.
        """
        backend = self.oot_backend
        if backend is None:
            return None
        requested = self.moe_config.moe_backend
        if requested != "auto" and requested in get_args(InTreeMoEBackend):
            return None

        backends = self.get_oot_backends()
        if requested != "auto":
            experts_classes = backends.get(requested)
            if experts_classes is None:
                return None
            eligible = self._filter_oot_by_scheme(experts_classes)
            if not eligible:
                if self.fallback_on_unclaimed_oot:
                    return None
                raise ValueError(
                    f"{self.name} MoE backend '{requested}' does not support this "
                    f"quantization scheme (registers no {self.name}-capable MoE "
                    f"experts class for weight_key={self.weight_key}, "
                    f"activation_key={self.activation_key})."
                )
            return self.return_or_raise(
                backend, kernel_classes=eligible, backend_name=requested
            )

        rejections = []
        for name, experts_classes in backends.items():
            eligible = self._filter_oot_by_scheme(experts_classes)
            if not eligible:
                if self.skip_unclaimed_oot_in_auto:
                    continue
                candidates = experts_classes
            else:
                candidates = eligible
            kernel_cls, rejected = self.try_backend(
                backend, candidates, backend_name=name
            )
            if kernel_cls is not None:
                logger.debug_once(self.make_log_backend(backend, backend_name=name))
                return backend, kernel_cls
            reason = rejected[-1][1] if rejected else None
            rejections.append(f"{name}: {reason or 'unsupported configuration'}")
        if rejections:
            logger.warning_once(
                "None of the platform's MoE backends support this %s MoE "
                "configuration: %s.",
                self.name,
                "; ".join(rejections),
            )
        return None

    def map_backend(self, runner_backend: MoEBackend) -> BackendT:
        """Map a user-facing `MoEBackend` (from the runner config) to
        this oracle's enum."""
        raise NotImplementedError

    def select_backend(
        self,
        moe_config: FusedMoEConfig,
        weight_key: "QuantKey | None" = None,
        activation_key: "QuantKey | None" = None,
    ) -> tuple[BackendT, type[mk.FusedMoEExperts] | None]:
        """Primary entry point: choose the best supported backend for
        the given `moe_config`.

        `weight_key` / `activation_key` carry the quantization scheme of
        the weights and activations and are consumed by quantized oracles
        (fp8, nvfp4, int8, ...) to disambiguate backends. The unquantized
        oracle ignores them. Subclasses with additional selection inputs
        (e.g. int_wna16 needs `weight_bits`, fp8 needs
        `allow_vllm_cutlass`) widen the signature in their override; a
        per-oracle config object is the longer-term target tracked in
        the #37753 follow-up PRs.
        """
        raise NotImplementedError

    def make_kernel(
        self,
        quant_config: FusedMoEQuantConfig,
        moe_config: FusedMoEConfig,
        backend: BackendT,
        experts_cls: type[mk.FusedMoEExperts],
        routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> mk.FusedMoEKernel:
        """Construct the `FusedMoEKernel` (Prepare/Finalize + Experts
        combinator) for the chosen backend."""
        raise NotImplementedError

    def convert_to_kernel_format(
        self,
        backend: BackendT,
        moe_config: FusedMoEConfig,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shuffle weights into the layout expected by `backend`.

        Default implementation returns the inputs unchanged. Oracles
        whose backends need weight permutation should override this
        (e.g. `UnquantizedMoEKernelOracle` handles AITER and FlashInfer
        layouts).

        `moe_config` carries MoE-layer state (e.g. `is_act_and_mul`)
        that the conversion needs without coupling the oracle to a
        `Module` reference. Quantized oracles whose conversion
        additionally needs scales / zero-points / block shapes will
        override with a wider signature (and ultimately a per-oracle
        config object — tracked in the #37753 follow-up PRs).
        """
        return w13_weight, w2_weight

    def make_quant_config(self, *args, **kwargs) -> FusedMoEQuantConfig:
        """Build a `FusedMoEQuantConfig` for this oracle.

        Quantized oracles (fp8, nvfp4, mxfp4, ...) override this with
        the appropriate signature for their quantization scheme.
        Unquantized oracles inherit the default, which raises because
        there is no quantization-specific config to build.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement make_quant_config; "
            "this oracle has no quantization-specific config to build."
        )

    def make_log_backend(
        self,
        backend: BackendT,
        available_backends: list[BackendT] | None = None,
        is_lora: bool = False,
        *,
        backend_name: str | None = None,
    ) -> str:
        """Message for the backend a select loop settled on."""
        available = (
            f" out of potential backends: {[b.value for b in available_backends]}"
            if available_backends is not None
            else ""
        )
        lora = "LoRA " if is_lora else ""
        name = backend.value if backend_name is None else backend_name
        return f"Using {name} {self.name} MoE {lora}backend{available}."

    def make_log_unsupported(
        self,
        backend: BackendT,
        reason: str | None,
        is_lora: bool = False,
        *,
        backend_name: str | None = None,
    ) -> str:
        """Message for a backend that does not support the configuration."""
        since = f" since {reason}" if reason else ""
        lora = "LoRA " if is_lora else ""
        name = backend.value if backend_name is None else backend_name
        return (
            f"{self.name} MoE {lora}backend '{name}' does not support the "
            f"deployment configuration{since}."
        )

    def try_backend(
        self,
        backend: BackendT,
        kernel_classes: list[type[mk.FusedMoEExperts]] | None = None,
        activation_key: "QuantKey | None" = _UNSET,
        *,
        backend_name: str | None = None,
    ) -> tuple[type[mk.FusedMoEExperts] | None, list[Rejection]]:
        """Probe `backend`'s candidate kernel classes, first supported wins.

        A miss logs a DEBUG line and yields to the next candidate; whether that
        is fatal stays with the caller. `activation_key` overrides this oracle's
        own key for oracles whose activation key varies per backend.

        Returns:
            `(kernel_cls, rejected)`: the winning class, or `None`, plus every
            `(kernel_cls, reason)` probed and rejected before it, in order, so
            that callers collecting reasons for a report keep one entry per
            candidate rather than only the last.

        """
        rejected: list[Rejection] = []
        act_quant_key = (
            self.activation_key if activation_key is _UNSET else activation_key
        )
        if kernel_classes is None:
            kernel_classes = self.backend_to_kernel_cls(backend)
        for kernel_cls in kernel_classes:
            supported, reason = kernel_cls.is_supported_config(
                kernel_cls,
                self.moe_config,
                self.weight_key,
                act_quant_key,
                self.moe_config.activation_format,
            )
            if supported:
                return kernel_cls, rejected
            logger.debug_once(
                self.make_log_unsupported(backend, reason, backend_name=backend_name)
            )
            rejected.append((kernel_cls, reason))
        return None, rejected

    def return_or_raise(
        self,
        backend: BackendT,
        available_backends: list[BackendT] | None = None,
        kernel_classes: list[type[mk.FusedMoEExperts]] | None = None,
        activation_key: "QuantKey | None" = _UNSET,
        is_lora: bool = False,
        *,
        backend_name: str | None = None,
    ) -> tuple[BackendT, type[mk.FusedMoEExperts]]:
        """Return `backend` with its first supported kernel class, or raise.

        Raises:
            ValueError: no candidate kernel class supports the deployment
                configuration; the message carries the last rejection reason.

        """
        kernel_cls, rejected = self.try_backend(
            backend, kernel_classes, activation_key, backend_name=backend_name
        )
        if kernel_cls is None:
            reason = rejected[-1][1] if rejected else None
            raise ValueError(
                self.make_log_unsupported(
                    backend, reason, is_lora, backend_name=backend_name
                )
            )
        logger.debug_once(
            self.make_log_backend(
                backend, available_backends, is_lora, backend_name=backend_name
            )
        )
        return backend, kernel_cls


def make_moe_kernel(
    moe_quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    experts_cls: type[mk.FusedMoEExperts],
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    prepare_finalize_kwargs: dict[str, Any] | None = None,
    experts_kwargs: dict[str, Any] | None = None,
    experts_log: str | None = None,
) -> mk.FusedMoEKernel:
    """Assemble a `FusedMoEKernel` from a prepare/finalize and an experts part.

    This is the step every MoE oracle runs once its backend is chosen, so it
    lives here rather than being copy-pasted into each oracle module.

    Args:
        moe_quant_config: Quantization configuration of the layer.
        moe_config: MoE layer configuration.
        experts_cls: Selected experts implementation.
        routing_tables: Optional pre-computed routing tables (EP).
        prepare_finalize_kwargs: Extra kwargs for `maybe_make_prepare_finalize`
            (e.g. `input_dtype`).
        experts_kwargs: Extra kwargs for the experts constructor (e.g. the W4A8
            `b_strides1` / `b_strides2` / `group_size`).
        experts_log: Optional `info_once` template for the selected experts
            class, e.g. `"Using %s MoE backend"`.

    """
    prepare_finalize = maybe_make_prepare_finalize(
        moe=moe_config,
        quant_config=moe_quant_config,
        routing_tables=routing_tables,
        allow_new_interface=True,
        use_monolithic=experts_cls.is_monolithic(),
        **(prepare_finalize_kwargs or {}),
    )
    assert prepare_finalize is not None
    if not experts_cls.activation_format().is_superset(
        prepare_finalize.activation_format
    ):
        raise ValueError(
            f"{experts_cls.__name__} expects "
            f"{experts_cls.activation_format().value[0]} activations but the selected "
            f"prepare/finalize uses {prepare_finalize.activation_format.value[0]}"
        )

    logger.info_once("Using %s", prepare_finalize.__class__.__name__)
    if experts_log is not None:
        logger.debug_once(experts_log, experts_cls.__name__)

    extra_kwargs = dict(experts_kwargs or {})
    if prepare_finalize.activation_format.is_batched:
        max_num_tokens = prepare_finalize.max_num_tokens_per_rank()
        assert max_num_tokens is not None
        extra_kwargs["max_num_tokens"] = max_num_tokens
        extra_kwargs["num_dispatchers"] = prepare_finalize.num_dispatchers()

    experts = experts_cls(
        moe_config=moe_config,
        quant_config=moe_quant_config,
        **extra_kwargs,
    )
    return mk.FusedMoEKernel(prepare_finalize, experts)
