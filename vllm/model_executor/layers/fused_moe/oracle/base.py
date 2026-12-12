# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Abstract base class for MoE kernel oracles."""

from abc import ABC
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, get_args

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


def moe_activation_override() -> tuple["QuantKey | None", bool]:
    """The user's MoE activation override, and whether it was set.

    An explicit `null` (BF16) counts as set, so callers can tell an omitted
    activation from a request for unquantized ones. Reads the layer's
    `quantization_config.targets` spec when there is one, else
    `quantization_config.moe`.
    """
    from vllm.config import get_current_vllm_config_or_none
    from vllm.config.quantization import user_activation_override

    return user_activation_override("moe", get_current_vllm_config_or_none())


def resolve_moe_activation_key(
    checkpoint_key: "QuantKey | None",
) -> "QuantKey | None":
    """Apply `--quantization-config.moe.activation` to `checkpoint_key`.

    An explicit override wins, `null` (BF16) included, it may replace:

    1. the activation a checkpoint declares,
    2. vLLM modeling declares by default (e.g. `qat_activation_key`).

    A requested key override must be dynamic.

    This is the single place MoE selections read the override from, online
    quantized and pre-quantized alike, so they all apply the same rules.
    """
    user_key, user_set = moe_activation_override()
    if not user_set:
        return checkpoint_key

    # Only a checkpoint can have static activation scales.
    if user_key is not None and user_key.scale.static:
        raise NotImplementedError(
            f"quantization_config.moe.activation={user_key} is not supported: "
            "static activation scales are not supported, as they are calibrated "
            "per checkpoint. Use a dynamic activation key, or 'activation: null'."
        )

    if checkpoint_key is not None and checkpoint_key.scale.static:
        raise NotImplementedError(
            "Activation override from a checkpoint using static activation "
            f"quantization is not yet supported, got {checkpoint_key=}. Please "
            "open an issue."
        )

    if checkpoint_key is not None and checkpoint_key != user_key:
        logger.warning_once(
            "Overriding the MoE activation=%s, declared by the checkpoint or "
            "defaulted by the model, with quantization_config.moe.activation=%s.",
            checkpoint_key,
            user_key,
        )
    return user_key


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
    def get_oot_backends(cls) -> dict[str, type[mk.FusedMoEExperts]]:
        """Return platform registrations for an oracle that supports them."""
        if cls.oot_backend is None:
            return {}
        backends = current_platform.get_moe_backends()
        if collisions := backends.keys() & get_args(InTreeMoEBackend):
            raise ValueError(
                f"Platform MoE backends use reserved names: {sorted(collisions)}"
            )
        return backends

    def select_oot_backend(self) -> tuple[BackendT, type[mk.FusedMoEExperts]] | None:
        """Select a registered backend, or let the caller try in-tree selection.

        A named registration is required to support the configuration. With
        `auto`, try registrations in order and warn if all are rejected.
        """
        backend = self.oot_backend
        if backend is None:
            return None
        requested = self.moe_config.moe_backend
        if requested != "auto" and requested in get_args(InTreeMoEBackend):
            return None

        backends = self.get_oot_backends()
        if requested != "auto":
            experts_cls = backends.get(requested)
            if experts_cls is None:
                return None
            return self.return_or_raise(
                backend, kernel_classes=[experts_cls], backend_name=requested
            )

        rejections = []
        for name, experts_cls in backends.items():
            kernel_cls, rejected = self.try_backend(
                backend, [experts_cls], backend_name=name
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

    def backend_activation_key(
        self,
        backend: BackendT,
        kernel_classes: list[type[mk.FusedMoEExperts]] | None = None,
    ) -> "QuantKey | None":
        """The activation quantization `backend` runs, None for fp16/bf16.

        The kernels answer this themselves, so the oracle asks the classes it is
        about to probe, which `try_backend` passes down: a backend may be a
        registration the oracle cannot map back to classes. An oracle whose
        backends differ only in the activation they run, while sharing a kernel
        class, overrides this with the per-backend variant (e.g. MXFP4's BF16 and
        MXFP8 backends).
        """
        if backend is self.placeholder_backend:
            return self.activation_key
        if kernel_classes is None:
            kernel_classes = self.backend_to_kernel_cls(backend)
        if not kernel_classes:
            return self.activation_key
        executed = {
            kernel_cls.executed_activation_key(self.weight_key, self.activation_key)
            for kernel_cls in kernel_classes
        }
        # TODO: `FusedMoEExperts.executed_activation_key` is optional and its
        # default echoes the requested key, so this only tells weight-only
        # classes (which return None) apart; whether a class runs the key at all
        # is left to `_supports_quant_scheme` in `try_backend`. It is also
        # per backend, while a backend may map to several classes (fused/unfused,
        # monolithic/modular): mixing a weight-only class with a quantizing one
        # raises below. No in-tree backend does today. Once every experts class
        # declares the activation it runs, evaluate it per probed class in
        # `try_backend` and drop this check.
        if len(executed) != 1:
            raise ValueError(
                f"{self.name} backend '{backend.value}' maps to kernel classes "
                f"that run different activations: {executed}; override "
                "`backend_activation_key` for it"
            )
        return executed.pop()

    def filter_by_activation(
        self, backends: list[BackendT], activation_key: "QuantKey | None"
    ) -> list[BackendT]:
        """Filters `backends` to keep only backends that run unquantized activation or
        `activation_key` activation. This does not reorder.
        """
        kept: list[BackendT] = []
        for backend in backends:
            executed_activation_key = self.backend_activation_key(backend)
            # The backend runs the activation the layer asks for
            runs_requested = activation_key == executed_activation_key

            # The backend falls back to unquantized activations for a layer asking
            # for a quantization, which `check_activation_fallback` warns about or
            # forbids under `VLLM_STRICT_QUANT_SCHEME`.
            fallback_to_unquantized = (
                activation_key is not None and executed_activation_key is None
            )
            if runs_requested or fallback_to_unquantized:
                kept.append(backend)

        return kept

    def check_activation_fallback(
        self,
        backend: BackendT,
        requested_activation_key: "QuantKey | None",
        executed_activation_key: "QuantKey | None",
        backend_name: str | None = None,
    ) -> str | None:
        """Why running `requested_activation_key` on `backend` is not acceptable.

        A requested activation is never traded for another quantization, and the
        drop to unquantized activations is a fallback: `VLLM_STRICT_QUANT_SCHEME`
        forbids it, it warns once otherwise, and it is an error when the user asked
        for a quantization. A backend that *adds* quantization to a layer asking
        for none is still allowed, strict mode included. `executed_activation_key`
        is what the probed kernel reports it runs, which is what `try_backend`
        passes.
        """
        if executed_activation_key == requested_activation_key:
            return None
        # e.g. the experts class name of a plugin (OOT) backend.
        name = backend.value if backend_name is None else backend_name
        label = f"{self.name} MoE backend '{name}'"
        runs = (
            "unquantized"
            if executed_activation_key is None
            else str(executed_activation_key)
        )
        if moe_activation_override()[1]:
            return (
                f"{label} cannot honour the requested "
                f"activation={requested_activation_key}: it runs {runs} activations"
            )
        if requested_activation_key is not None and executed_activation_key is not None:
            return (
                f"{label} runs activation={executed_activation_key} instead of the "
                f"declared activation={requested_activation_key}"
            )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            check_activation_quant_fallback,
        )

        return check_activation_quant_fallback(
            label, requested_activation_key, executed_activation_key
        )

    def try_backend(
        self,
        backend: BackendT,
        kernel_classes: list[type[mk.FusedMoEExperts]] | None = None,
        *,
        backend_name: str | None = None,
    ) -> tuple[type[mk.FusedMoEExperts] | None, list[Rejection]]:
        """Probe `backend`'s candidate kernel classes, first supported wins.

        A miss logs a DEBUG line and yields to the next candidate; whether that
        is fatal stays with the caller.

        Returns:
            `(kernel_cls, rejected)`: the winning class, or `None`, plus every
            `(kernel_cls, reason)` probed and rejected before it, in order, so
            that callers collecting reasons for a report keep one entry per
            candidate rather than only the last.

        """
        rejected: list[Rejection] = []
        if kernel_classes is None:
            kernel_classes = self.backend_to_kernel_cls(backend)
        executed_activation_key = self.backend_activation_key(backend, kernel_classes)
        for kernel_cls in kernel_classes:
            supported, reason = kernel_cls.is_supported_config(
                kernel_cls,
                self.moe_config,
                self.weight_key,
                executed_activation_key,
                self.moe_config.activation_format,
            )
            if supported:
                # The single place deciding whether this backend may run instead
                # of the requested activation.
                reason = self.check_activation_fallback(
                    backend,
                    self.activation_key,
                    executed_activation_key,
                    backend_name=backend_name,
                )
                if reason is None:
                    return kernel_cls, rejected
            logger.debug_once(
                self.make_log_unsupported(backend, reason, backend_name=backend_name)
            )
            rejected.append((kernel_cls, reason))
        return None, rejected

    def select_first(
        self, backends: list[BackendT]
    ) -> tuple[tuple[BackendT, type[mk.FusedMoEExperts]] | None, str]:
        """Select the first supported backend, or report why none matched."""
        reasons = []
        for backend in backends:
            kernel_cls, rejected = self.try_backend(backend)
            if kernel_cls is not None:
                logger.debug_once(self.make_log_backend(backend, backends))
                return (backend, kernel_cls), ""
            reasons.extend(
                f"backend: {backend.value}, reason: {reason}"
                for _, reason in rejected
                if reason
            )
        return None, "; ".join(reasons)

    def return_or_raise(
        self,
        backend: BackendT,
        available_backends: list[BackendT] | None = None,
        kernel_classes: list[type[mk.FusedMoEExperts]] | None = None,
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
            backend, kernel_classes, backend_name=backend_name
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
