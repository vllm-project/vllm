# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live changes: named functions, registered by plugins, that change a running
engine without a restart.

A `vllm.general_plugins` entry point registers them; the engine core process
runs them. `EngineClient.call_live_change(name, *args)` reaches every engine
core the client manages (one for each data parallel rank) and returns one
`LiveChangeResult` for each. In the engine core, `apply(engine_core, *args)`
runs between two steps and reaches every worker of its engine core (each tensor
and pipeline parallel rank) with `engine_core.collective_rpc`.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import msgspec

logger = logging.getLogger(__name__)


class LiveChangeNotApplied(Exception):
    """Raised by `apply` when the change is not in force and the engine core is
    as it was, so it can serve on. After any other exception its state is not
    known, and it stays paused."""


@dataclass(frozen=True)
class LiveChange:
    apply: Callable[..., Any]
    """Called as `apply(engine_core, *args)`. Its result goes to the caller,
    so it must be serializable by the engine core's utility output."""
    pause: bool = False
    """Run `apply` with the scheduler paused and its requests kept, once no
    step is in flight (`EngineCore.run_paused`)."""


class LiveChangeResult(msgspec.Struct):
    """What a live change did on one engine core."""

    status: Literal["applied", "not_applied", "unknown"]
    """`not_applied`: the engine core is as it was, and serves on. `unknown`:
    the change failed part way, and the engine core stays paused with its
    requests kept until the caller has put it right and resumes it."""
    value: Any = None
    """What `apply` returned."""
    error: str | None = None
    rank: int | None = None
    """The engine core's data parallel rank, set by the client."""


_LIVE_CHANGES: dict[str, LiveChange] = {}


def register_live_change(  # unref: ignore[unused-function]
    name: str, apply: Callable[..., Any], *, pause: bool = False
) -> None:
    """Register `apply` as the live change `name`. Registering a name again
    replaces it, so a re-entrant plugin can register more than once."""
    _LIVE_CHANGES[name] = LiveChange(apply, pause)


def get_live_change(name: str) -> LiveChange | None:
    return _LIVE_CHANGES.get(name)


def not_applied(reason: str) -> LiveChangeResult:
    return LiveChangeResult("not_applied", error=reason)


def attempt(change: Callable[[], Any]) -> LiveChangeResult:
    """Run `change` now and say what it did."""
    try:
        return LiveChangeResult("applied", change())
    except LiveChangeNotApplied as e:
        return not_applied(str(e))
    except Exception as e:
        logger.exception("A live change failed: its engine core stays paused")
        return LiveChangeResult("unknown", error=repr(e))
