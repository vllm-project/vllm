# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side installation of the selected specialized backends' hooks, and the
start-up barrier hook.

`install_worker_hooks` runs once per worker before its model runner is built: it
imports the selected backends' plugins (none by default) and lets them fill the
registration slots. `run_startup_complete_hooks` runs when the worker's start-up
(compile, warmup, CUDA-graph capture) is over, whether it succeeded or not; a
backend uses it to relax start-up-only synchronization, e.g. a collective that
must hold a host barrier per call while ranks may still be compiling and can drop
to one per arrival generation once every rank serves.

Components may also register a start-up hook directly (`register_startup_hook`),
e.g. an attention op that owns its own start-up mode. A hook registered after
start-up is over (e.g. by a workspace first built while serving) runs at once with
the config start-up completed with, so it never keeps start-up-only behaviour.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from vllm.logger import init_logger
from vllm.v1.specialized_backend.plugin import SpecializedBackendPlugin
from vllm.v1.specialized_backend.selection import load_plugins

logger = init_logger(__name__)

_LOCK = threading.Lock()
_STARTUP_HOOKS: list[Callable[[Any], None]] = []
_INSTALLED: tuple[SpecializedBackendPlugin, ...] = ()
# The vllm_config start-up completed with; None while start-up is in progress.
_STARTED_CONFIG: Any = None


def install_worker_hooks(vllm_config: Any) -> tuple[SpecializedBackendPlugin, ...]:
    """Import the selected backends' plugins and register their attention impls.
    Returns the plugins (empty when no backend is selected: nothing imported)."""
    global _INSTALLED
    plugins = load_plugins(vllm_config)
    for plugin in plugins:
        logger.info("Specialized backend %r: installing core hooks", plugin.name)
        plugin.register_attention_impls(vllm_config)
    with _LOCK:
        _INSTALLED = plugins
    return plugins


def installed_plugins() -> tuple[SpecializedBackendPlugin, ...]:
    return _INSTALLED


def register_startup_hook(hook: Callable[[Any], None]) -> None:
    """Run `hook(vllm_config)` when this worker's start-up is over; at once (with
    the config start-up completed with) if it already is."""
    with _LOCK:
        if hook in _STARTUP_HOOKS:
            return
        _STARTUP_HOOKS.append(hook)
        started_config = _STARTED_CONFIG
    if started_config is not None:
        hook(started_config)


def run_startup_complete_hooks(vllm_config: Any) -> None:
    """Called by the worker at the end of `compile_or_warm_up_model` (also on
    failure). No-op unless a backend or component registered a hook. Hooks
    registered later run at once."""
    global _STARTED_CONFIG
    with _LOCK:
        hooks = list(_STARTUP_HOOKS)
        plugins = _INSTALLED
        _STARTED_CONFIG = vllm_config
    for plugin in plugins:
        plugin.on_worker_startup_complete(vllm_config)
    for hook in hooks:
        hook(vllm_config)
