# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM framework adapter for affinity selection and native delegation."""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from vllm.plugins.kpaffinity.adapters.vllm_commit import (
    commit_vllm_nodes,
    release_invalid_vllm_transaction,
    validate_inherited_vllm_transaction,
)
from vllm.plugins.kpaffinity.adapters.vllm_lifecycle import VllmAffinityAdapter
from vllm.plugins.kpaffinity.adapters.vllm_resolution import (
    resolve_automatic_nodes,
    revalidate_visibility,
)
from vllm.plugins.kpaffinity.config import (
    CpuPolicy,
    PluginMode,
    load_plugin_config,
    load_plugin_mode,
)
from vllm.plugins.kpaffinity.core.errors import AffinityIntegrationError

logger = logging.getLogger(__name__)

_HOOK_MARKER = "__kpaffinity_original__"
_EXPECTED_PARAMETERS = (
    "vllm_config",
    "local_rank",
    "dp_local_rank",
    "process_kind",
)
_FORCE_GENERIC_ENV = "KPAFFINITY_VLLM_FORCE_GENERIC"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _ensure_plugin_logging() -> None:
    """Keep plugin diagnostics visible after the framework configures logging."""
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    if logger.handlers:
        return

    handler = logging.StreamHandler()
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def _vllm_version() -> str:
    try:
        return version("vllm")
    except PackageNotFoundError:
        return "unknown"


def _force_generic_enabled() -> bool:
    return os.environ.get(_FORCE_GENERIC_ENV, "").strip().lower() in _TRUE_VALUES


def _current_platform() -> Any:
    from vllm.platforms import current_platform

    return current_platform


def install(*, mode: PluginMode | None = None) -> None:
    """Install the vLLM affinity decision Hook in the current process."""
    # Resolve plugin policy before importing framework or hardware-specific code.
    mode = mode or load_plugin_mode()
    if mode is PluginMode.OFF:
        return

    _ensure_plugin_logging()
    config = load_plugin_config()
    from vllm.utils import numa_utils

    # Reject configuration options that this adapter cannot preserve safely.
    if config.cpu_policy is CpuPolicy.EXACT:
        raise AffinityIntegrationError(
            "vLLM exact CPU policy is not implemented by this adapter",
            code="CPU_POLICY_UNSUPPORTED",
        )
    requested_provider = None if config.provider == "auto" else config.provider
    if requested_provider is not None:
        from vllm.plugins.kpaffinity.adapters.vllm_devices import (
            VLLM_PROVIDER_NAMES,
        )

        if requested_provider not in VLLM_PROVIDER_NAMES:
            raise AffinityIntegrationError(
                f"provider {requested_provider!r} is not registered for vLLM",
                code="PROVIDER_NOT_FOUND",
            )

    # Validate the original context-manager contract before replacing it.
    current = numa_utils.configure_subprocess
    if hasattr(current, _HOOK_MARKER):
        return

    signature_parameters = tuple(inspect.signature(current).parameters)
    missing = sorted(set(_EXPECTED_PARAMETERS) - set(signature_parameters))
    order_mismatch = (
        not missing
        and signature_parameters[: len(_EXPECTED_PARAMETERS)] != _EXPECTED_PARAMETERS
    )
    if missing or order_mismatch:
        if missing:
            message = (
                "Unsupported vLLM configure_subprocess signature; "
                "missing parameters: " + ", ".join(missing)
            )
        else:
            message = (
                "Unsupported vLLM configure_subprocess signature; "
                f"expected parameter order {_EXPECTED_PARAMETERS}, got "
                f"{signature_parameters[: len(_EXPECTED_PARAMETERS)]}"
            )
        if mode is PluginMode.STRICT:
            raise AffinityIntegrationError(
                message,
                code="HOOK_SIGNATURE_MISMATCH",
            )
        logger.warning("[kpaffinity] %s; plugin Hook not installed", message)
        return

    detected_version = _vllm_version()

    adapter = VllmAffinityAdapter(
        current=current,
        numa_utils=numa_utils,
        mode=mode,
        force_generic=_force_generic_enabled(),
        requested_provider=requested_provider,
        detected_version=detected_version,
        platform_factory=_current_platform,
        resolver=resolve_automatic_nodes,
        visibility_validator=revalidate_visibility,
        commit_nodes=commit_vllm_nodes,
        inherited_validator=validate_inherited_vllm_transaction,
        release_transaction=release_invalid_vllm_transaction,
        logger=logger,
        parameter_names=tuple(signature_parameters),
    )

    @contextmanager
    def configure_subprocess_wrapper(*args: Any, **kwargs: Any) -> Iterator[None]:
        with adapter.configure_subprocess(*args, **kwargs):
            yield

    setattr(configure_subprocess_wrapper, _HOOK_MARKER, current)
    numa_utils.configure_subprocess = configure_subprocess_wrapper
    logger.warning(
        "[kpaffinity] installed vLLM subprocess hook pid=%s vllm=%s mode=%s",
        os.getpid(),
        detected_version,
        config.mode.value,
    )
