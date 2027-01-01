# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM subprocess lifecycle and affinity decision orchestration."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from vllm.plugins.kpaffinity.adapters.vllm_commit import TRANSACTION_MARKER
from vllm.plugins.kpaffinity.config import PluginMode
from vllm.plugins.kpaffinity.core.errors import (
    AffinityDiscoveryError,
    AffinityIntegrationError,
)

DEFAULT_PARAMETER_NAMES = (
    "vllm_config",
    "local_rank",
    "dp_local_rank",
    "process_kind",
)


def should_resolve(parallel_config: Any, process_kind: str) -> bool:
    """Resolve only when binding is requested and no nodes are already set.

    ``numa_bind`` is tri-state upstream: ``None`` means automatic mode, where
    the framework resolves binding on its own. The plugin must not race that
    path; it only fills in topology for an explicit ``--numa-bind`` without
    ``--numa-bind-nodes`` and only while the framework has not committed its
    own auto-detected nodes.
    """
    if parallel_config is None:
        return False
    if getattr(parallel_config, "numa_bind", False) is not True:
        return False
    if getattr(parallel_config, "numa_bind_nodes", None) is not None:
        return False
    return process_kind in {"worker", "EngineCore"}


def strict_failure(error: AffinityDiscoveryError) -> AffinityIntegrationError:
    return AffinityIntegrationError(
        f"strict vLLM affinity discovery failed [{error.code}]: {error}",
        code=error.code,
    )


@dataclass(frozen=True)
class VllmCall:
    """Arguments and process metadata for one configure_subprocess call."""

    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    parallel_config: Any
    process_kind: str
    local_rank: int | None
    dp_local_rank: int | None

    @classmethod
    def from_invocation(
        cls,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        parameter_names: tuple[str, ...] = DEFAULT_PARAMETER_NAMES,
    ) -> VllmCall:
        bound = dict(zip(parameter_names, args))
        bound.update(kwargs)
        vllm_config = bound.get("vllm_config")
        return cls(
            args=args,
            kwargs=kwargs,
            parallel_config=getattr(vllm_config, "parallel_config", None),
            local_rank=bound.get("local_rank"),
            dp_local_rank=bound.get("dp_local_rank"),
            process_kind=bound.get("process_kind", "worker"),
        )

    @property
    def numa_bind(self) -> Any:
        return getattr(self.parallel_config, "numa_bind", "unknown")


@contextmanager
def automatic_affinity_context(
    *,
    current: Any,
    numa_utils: Any,
    mode: PluginMode,
    force_generic: bool,
    requested_provider: str | None,
    call: VllmCall,
    platform_factory: Callable[[], Any],
    resolver: Callable[..., Any],
    visibility_validator: Callable[..., None],
    commit_nodes: Callable[..., Any],
    logger: logging.Logger,
) -> Iterator[None]:
    """Resolve, commit, and delegate one automatic-affinity subprocess call."""
    platform = platform_factory()
    resolution: Any | None = None
    commit: Any | None = None
    fallback_to_current: bool | None = None
    try:
        resolution = resolver(
            numa_utils,
            platform,
            force_generic=force_generic,
            requested_provider=requested_provider,
            process_kind=call.process_kind,
            local_rank=call.local_rank,
            dp_local_rank=call.dp_local_rank,
        )
        visibility_validator(
            resolution,
            platform,
            process_kind=call.process_kind,
            local_rank=call.local_rank,
            dp_local_rank=call.dp_local_rank,
        )
        if resolution.source != "native":
            commit = commit_nodes(call.parallel_config, list(resolution.nodes))
    except AffinityDiscoveryError as exc:
        if force_generic or mode is PluginMode.STRICT:
            logger.error(
                "[kpaffinity] decision=fail source=generic "
                "generic_attempted=true fallback=none code=%s "
                "process_kind=%s local_rank=%s: %s",
                exc.code,
                call.process_kind,
                call.local_rank,
                exc,
            )
            raise strict_failure(exc) from exc
        fallback_to_current = (
            getattr(call.parallel_config, "numa_bind_cpus", None) is not None
        )
        if fallback_to_current:
            logger.warning(
                "[kpaffinity] decision=fallback source=generic "
                "generic_attempted=true fallback=framework_cpu code=%s: %s",
                exc.code,
                exc,
            )
        else:
            logger.warning(
                "[kpaffinity] decision=skip source=generic "
                "generic_attempted=true fallback=none code=%s: %s; "
                "launching without additional binding",
                exc.code,
                exc,
            )

    # Yield exactly once, outside the discovery try block, so an exception from
    # the delegated context cannot be mistaken for a discovery failure.
    if fallback_to_current is not None:
        if fallback_to_current:
            with current(*call.args, **call.kwargs):
                yield
        else:
            yield
        return

    if resolution.source == "native":
        logger.warning(
            "[kpaffinity] decision=delegate source=native "
            "generic_attempted=false process_kind=%s local_rank=%s nodes=%s",
            call.process_kind,
            call.local_rank,
            list(resolution.nodes),
        )
        with current(*call.args, **call.kwargs):
            yield
        return

    logger.warning(
        "[kpaffinity] selected NUMA nodes=%s source=%s%s",
        list(resolution.nodes),
        resolution.source,
        "; native GPU NUMA query bypassed" if force_generic else "",
    )
    try:
        manager = current(*call.args, **call.kwargs)
        manager.__enter__()
    except BaseException:
        commit.rollback()
        raise

    logger.warning(
        "[kpaffinity] decision=commit source=generic "
        "generic_attempted=true process_kind=%s local_rank=%s nodes=%s",
        call.process_kind,
        call.local_rank,
        list(resolution.nodes),
    )

    try:
        yield
    except BaseException:
        if not manager.__exit__(*sys.exc_info()):
            raise
    else:
        manager.__exit__(None, None, None)


@dataclass(frozen=True)
class VllmAffinityAdapter:
    """Run vLLM subprocess calls through the affinity decision pipeline."""

    current: Any
    numa_utils: Any
    mode: PluginMode
    force_generic: bool
    requested_provider: str | None
    detected_version: str
    platform_factory: Callable[[], Any]
    resolver: Callable[..., Any]
    visibility_validator: Callable[..., None]
    commit_nodes: Callable[..., Any]
    inherited_validator: Callable[..., None]
    release_transaction: Callable[[Any], None]
    logger: logging.Logger
    parameter_names: tuple[str, ...] = DEFAULT_PARAMETER_NAMES

    @contextmanager
    def configure_subprocess(self, *args: Any, **kwargs: Any) -> Iterator[None]:
        call = VllmCall.from_invocation(args, kwargs, self.parameter_names)
        self.logger.warning(
            "[kpaffinity] pid=%s vllm=%s process_kind=%s local_rank=%s "
            "dp_local_rank=%s numa_bind=%s",
            os.getpid(),
            self.detected_version,
            call.process_kind,
            call.local_rank,
            call.dp_local_rank,
            call.numa_bind,
        )

        if getattr(call.parallel_config, TRANSACTION_MARKER, None) is not None:
            try:
                self.inherited_validator(
                    call.parallel_config,
                    local_rank=call.local_rank,
                    dp_local_rank=call.dp_local_rank,
                    process_kind=call.process_kind,
                )
            except AffinityDiscoveryError as exc:
                if self.mode is PluginMode.STRICT:
                    raise strict_failure(exc) from exc
                self.logger.warning(
                    "[kpaffinity] inherited transaction released code=%s: %s",
                    exc.code,
                    exc,
                )
                self.release_transaction(call.parallel_config)
            else:
                self.logger.warning(
                    "[kpaffinity] decision=delegate source=generic "
                    "generic_attempted=false transaction=reused process_kind=%s "
                    "local_rank=%s nodes=%s",
                    call.process_kind,
                    call.local_rank,
                    getattr(call.parallel_config, "numa_bind_nodes", None),
                )
            with self.current(*args, **kwargs):
                yield
            return

        if (
            call.numa_bind
            and getattr(call.parallel_config, "numa_bind_nodes", None) is not None
        ):
            self.logger.warning(
                "[kpaffinity] decision=delegate source=explicit "
                "generic_attempted=false process_kind=%s local_rank=%s nodes=%s",
                call.process_kind,
                call.local_rank,
                call.parallel_config.numa_bind_nodes,
            )

        if should_resolve(call.parallel_config, call.process_kind):
            with automatic_affinity_context(
                current=self.current,
                numa_utils=self.numa_utils,
                mode=self.mode,
                force_generic=self.force_generic,
                requested_provider=self.requested_provider,
                call=call,
                platform_factory=self.platform_factory,
                resolver=self.resolver,
                visibility_validator=self.visibility_validator,
                commit_nodes=self.commit_nodes,
                logger=self.logger,
            ):
                yield
            return

        with self.current(*args, **kwargs):
            yield
