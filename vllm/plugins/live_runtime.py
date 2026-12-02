# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-local worker RPC registry for opt-in live-runtime plugins.

Plugins loaded via `vllm.general_plugins` register worker RPC handlers here for
use when `VLLM_ENABLE_LIVE_RUNTIME=1` is set.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, overload

WorkerRpcHandler = Callable[..., Any]

_WORKER_RPCS: dict[str, WorkerRpcHandler] = {}


@overload
def register_worker_rpc(name: str, handler: WorkerRpcHandler) -> WorkerRpcHandler: ...


@overload
def register_worker_rpc(
    name: str, handler: None = None
) -> Callable[[WorkerRpcHandler], WorkerRpcHandler]: ...


def register_worker_rpc(
    name: str, handler: WorkerRpcHandler | None = None
) -> WorkerRpcHandler | Callable[[WorkerRpcHandler], WorkerRpcHandler]:
    """Register a worker RPC handler invoked as `handler(worker, *args, **kwargs)`.

    Can be called directly (`register_worker_rpc("foo", fn)`) or used as a
    decorator (`@register_worker_rpc("foo")`).
    """
    if not name or not name.isidentifier() or name.startswith("__"):
        raise ValueError(f"Invalid live runtime worker RPC name: {name!r}")

    def _bind(fn: WorkerRpcHandler) -> WorkerRpcHandler:
        if not callable(fn):
            raise TypeError(
                f"Live runtime worker RPC {name!r} must be callable, "
                f"got {type(fn).__name__}."
            )
        _WORKER_RPCS[name] = fn
        return fn

    return _bind if handler is None else _bind(handler)


def unregister_worker_rpc(name: str) -> bool:
    """Unregister a worker RPC handler by name; returns True if it existed."""
    return _WORKER_RPCS.pop(name, None) is not None


def get_worker_rpcs() -> dict[str, WorkerRpcHandler]:
    """Return a copy of registered live-runtime worker RPC handlers."""
    return dict(_WORKER_RPCS)


def clear_live_runtime_registry() -> None:
    """Clear all live-runtime worker RPC registrations (primarily for tests)."""
    _WORKER_RPCS.clear()
