# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract for `vllm.endpoint_plugins` entry points.

An endpoint plugin adds HTTP routes to the OpenAI compatible API server.
Its scope is HTTP surface only. It registers routes and optionally
per app state used by those routes. It must not open new paths into the
engine by reaching the engine the same way an in-tree serving handler does
via `EngineClient` (e.g. `engine_client.collective_rpc(...)`).

If a plugin also needs engine side behavior (a new worker side RPC method,
a custom stat, etc.) pair this entry point with one registered under
`vllm.general_plugins` (see `vllm/plugins/__init__.py`). The
`general_plugins` entry installs the engine side method and the
`endpoint_plugins` entry exposes it over HTTP. The two are registered and
loaded independently where neither implies the other.

Out-of-tree plugins are opt-in via `load_endpoint_plugins`. Built-in plugins
are enabled by default and can be disabled with `--disable-endpoint-plugins`.
See `docs/usage/security.md` for the security posture of plugin routes.

The CPU only render server (see `build_and_serve_renderer` in
`vllm/entrypoints/launchers/render`) has no `EngineClient`. A plugin
eligible for the `render` task (`required_tasks` is `None` or includes
`"render"`) still gets `attach_router` called but `init_state` receives
`engine_client=None`. Plugins that cannot function without an engine should
either exclude `"render"` from `required_tasks` or check for `None` in
`init_state`/their route handlers and degrade gracefully.
"""

import asyncio
import importlib
import inspect
from argparse import Namespace
from collections.abc import Iterable
from copy import copy
from functools import partial
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from fastapi import FastAPI
from fastapi.routing import APIRoute
from starlette.datastructures import State
from starlette.routing import BaseRoute

from vllm.engine.protocol import EngineClient
from vllm.entrypoints.launchers.utils.constants import (
    ENDPOINT_PLUGIN_STOP_TIMEOUT_DEFAULT,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.tasks import SupportedTask

logger = init_logger(__name__)

# Built-in endpoint plugins enabled by default for backward compatibility.
# Resolved lazily by import path so disabled plugins are never imported.
BUILTIN_ENDPOINT_PLUGINS: dict[str, str] = {
    "sagemaker": "vllm.entrypoints.serve.sagemaker.plugin:SageMakerEndpointPlugin",
}


def parse_disabled_builtin_endpoint_plugins(
    disabled_plugins: Iterable[str] | None,
) -> set[str]:
    """Parse and validate `--disable-endpoint-plugins` entries.

    Raises `ValueError` on empty or unknown built-in plugin names so typos and
    blank values fail closed instead of silently leaving built-in routes
    enabled.
    """
    if disabled_plugins is None:
        return set()
    valid_names = set(BUILTIN_ENDPOINT_PLUGINS) | {"all"}
    normalized: set[str] = set()
    for entry in disabled_plugins:
        for raw_name in entry.split(","):
            name = raw_name.strip()
            if not name:
                raise ValueError(
                    "Error: --disable-endpoint-plugins must not contain empty "
                    f"plugin names; valid values are {sorted(valid_names)}."
                )
            normalized.add(name)
    if unknown := sorted(normalized - valid_names):
        raise ValueError(
            "Error: --disable-endpoint-plugins has unknown built-in endpoint "
            f"plugin(s) {unknown}; valid values are {sorted(valid_names)}."
        )
    return normalized


def filter_and_validate_endpoint_plugin(
    plugin: "EndpointPlugin",
    name: str,
    supported_tasks: tuple["SupportedTask", ...] | None,
    *,
    kind: str = "endpoint plugin",
) -> bool:
    """Gate an endpoint plugin by `required_tasks` and validate its hooks."""
    required_tasks = plugin.required_tasks
    if required_tasks is not None and (
        supported_tasks is None or not set(required_tasks) & set(supported_tasks)
    ):
        logger.info(
            "Skipping %s %s: requires one of tasks %s, server supports %s",
            kind,
            name,
            required_tasks,
            supported_tasks,
        )
        return False

    validate_endpoint_plugin_hooks(plugin)
    return True


def load_builtin_endpoint_plugins(
    supported_tasks: tuple["SupportedTask", ...] | None = None,
    disabled_plugins: Iterable[str] | None = None,
) -> list["EndpointPlugin"]:
    """Load built-in endpoint plugins that are not disabled.

    Built-in plugins are enabled by default to preserve compatibility with
    existing integrations (such as AWS SageMaker) and can be disabled by name
    or with `"all"` via `--disable-endpoint-plugins`. Disabled plugins are not
    imported.
    """
    disabled = parse_disabled_builtin_endpoint_plugins(disabled_plugins)
    if "all" in disabled:
        return []

    plugins: list[EndpointPlugin] = []
    for name, target in BUILTIN_ENDPOINT_PLUGINS.items():
        if name in disabled:
            logger.info("Skipping disabled built-in endpoint plugin %s", name)
            continue

        module_path, attr_name = target.split(":", 1)
        module = importlib.import_module(module_path)
        factory = getattr(module, attr_name)
        plugin = factory()

        if not filter_and_validate_endpoint_plugin(
            plugin, name, supported_tasks, kind="built-in endpoint plugin"
        ):
            continue
        plugins.append(plugin)

    return plugins


@runtime_checkable
class EndpointPlugin(Protocol):
    """Protocol implemented by `vllm.endpoint_plugins` entry point factories.

    An entry point registered under the `vllm.endpoint_plugins` group must
    resolve to a zero argument callable (a class or factory function) that
    returns an object satisfying this protocol.
    """

    name: str
    """Unique plugin name used in logs and for `VLLM_PLUGINS` allowlisting."""

    required_tasks: "tuple[SupportedTask, ...] | None"
    """Tasks the server must support for this plugin to be loaded.

    The plugin is loaded only if this set intersects the server's
    `supported_tasks`. `None` means the plugin has no task requirement and
    is always eligible (subject to the `VLLM_PLUGINS` allowlist).
    """

    def attach_router(self, app: FastAPI) -> None:
        """Register this plugin's routes on `app`.

        Called once during `build_app()` after all core routers have been
        attached. HTTP routes registered here replace earlier routes with the
        same path template and method. Other methods remain available.
        """
        ...

    async def init_state(
        self, engine_client: "EngineClient | None", state: State, args: Namespace
    ) -> None:
        """Initialize per app state consumed by this plugin's routes.

        Called once during `init_app_state()` after core state has been
        initialized. Use `engine_client` (e.g. `collective_rpc`) to reach
        the engine. Do not open new engine access paths.

        `engine_client` is `None` on the CPU only render server which has
        no engine. This only happens for plugins eligible for the `render`
        task (`required_tasks` is `None` or includes `"render"`). Handle
        `None` explicitly (e.g. skip engine dependent setup, or have route
        handlers return an error) if the plugin is loadable for `render` but
        cannot function without an engine.
        """
        ...


@runtime_checkable
class SupportsConfigureApp(Protocol):
    """Optional endpoint plugin post-middleware app configuration capability."""

    def configure_app(self, app: FastAPI) -> FastAPI | None:
        """Configure `app` in place after core middleware is installed.

        Intended for middleware or non-route app configuration. Must modify
        `app` in place (returning `None` or the same `app` instance) and must
        not add, remove, or modify routes (register routes in `attach_router`
        instead). Middleware registered via `app.add_middleware()` wraps core
        middleware (including CORS and `AuthenticationMiddleware`) and runs
        before it on incoming requests.
        """
        ...


@runtime_checkable
class SupportsStart(Protocol):
    """Optional endpoint plugin startup capability."""

    async def start(self, state: State) -> None:
        """Acquire resources after state initialization, before HTTP accepts.

        If startup fails or is cancelled, clean up partially acquired resources
        before raising. The server only stops plugins whose startup completed.
        `start` and `stop` run in the same task, so a resource bound to the
        task that entered it, such as an anyio cancel scope, can be held from
        `start` until `stop`.
        """
        ...


@runtime_checkable
class SupportsStop(Protocol):
    """Optional endpoint plugin cleanup capability."""

    async def stop(self, state: State) -> None:
        """Release resources before app state is deleted.

        The engine may already be stopped. The hook must settle any background
        work owned by the plugin. All `stop` hooks share one time limit,
        `--endpoint-plugin-stop-timeout` (default 5 seconds). When it expires
        the server cancels the running hook, stops waiting for it and does not
        call the remaining hooks. Cleanup remains cooperative: a hook that
        ignores cancellation keeps running alongside later cleanup, and one
        that blocks the event loop cannot be bounded.
        """
        ...


def reconcile_endpoint_routes(
    all_routes: Iterable[BaseRoute],
    existing_route_ids: set[int],
    *,
    log_overrides: bool = True,
) -> list[BaseRoute]:
    """Resolve route overrides for newly added `APIRoute` entries.

    Later routes replace earlier routes with the same path template and
    overlapping HTTP methods while preserving non-overlapping methods and
    keeping replacements ahead of mounts.
    """
    routes: list[BaseRoute] = []
    for route in all_routes:
        if id(route) in existing_route_ids or not isinstance(route, APIRoute):
            routes.append(route)
            continue

        insert_at = len(routes)
        retained: list[BaseRoute] = []
        for previous in routes:
            if (
                isinstance(previous, APIRoute)
                and previous.path == route.path
                and previous.methods & route.methods
            ):
                if log_overrides:
                    logger.info(
                        "Endpoint plugin overrides %s %s",
                        ", ".join(sorted(previous.methods & route.methods)),
                        route.path,
                    )
                # Keep replacements ahead of mounts, preserving other methods.
                insert_at = min(insert_at, len(retained))
                methods = previous.methods - route.methods
                if not methods:
                    continue
                previous = copy(previous)
                previous.methods = methods
            retained.append(previous)
        retained.insert(insert_at, route)
        routes = retained
    return routes


def _route_snapshot(
    app: FastAPI,
) -> list[tuple[object, ...]]:
    snapshot: list[tuple[object, ...]] = []
    for route in app.router.routes:
        dependant = getattr(route, "dependant", None)
        dependant_deps = tuple(
            getattr(dep, "call", dep)
            for dep in (getattr(dependant, "dependencies", None) or ())
        )
        snapshot.append(
            (
                id(route),
                getattr(route, "path", None),
                getattr(route, "path_regex", None),
                frozenset(getattr(route, "methods", None) or ()),
                getattr(route, "endpoint", None),
                getattr(route, "app", None),
                getattr(dependant, "call", None),
                dependant_deps,
                tuple(getattr(route, "dependencies", None) or ()),
                getattr(route, "include_in_schema", None),
                getattr(route, "status_code", None),
                getattr(route, "response_model", None),
                repr(getattr(route, "responses", None)),
                repr(getattr(route, "openapi_extra", None)),
                tuple(getattr(route, "tags", None) or ()),
                getattr(route, "summary", None),
                getattr(route, "name", None),
            )
        )
    return snapshot


def attach_endpoint_plugins(
    app: FastAPI,
    supported_tasks: tuple["SupportedTask", ...],
    *,
    include_builtins: bool = False,
) -> None:
    """Phase A of endpoint plugin wiring: discover, gate and attach routes.

    Hooks run after all core routers have been attached. Built-in plugins
    attach before out-of-tree plugins allowlisted via `VLLM_PLUGINS`, so
    explicitly allowlisted external plugins take precedence on conflicting
    operations. Plugin HTTP routes replace earlier operations with the same
    path template and method in both routing and OpenAPI. No-ops when no
    plugins are discovered/allowlisted.
    """
    from vllm.plugins import load_endpoint_plugins

    endpoint_plugins: list[EndpointPlugin] = []
    if include_builtins:
        args = getattr(app.state, "args", None)
        disabled = getattr(args, "disable_endpoint_plugins", None)
        endpoint_plugins.extend(
            load_builtin_endpoint_plugins(supported_tasks, disabled_plugins=disabled)
        )
    endpoint_plugins.extend(load_endpoint_plugins(supported_tasks))
    existing_routes = {id(route) for route in app.routes}
    for plugin in endpoint_plugins:
        plugin.attach_router(app)

    app.router.routes[:] = reconcile_endpoint_routes(app.routes, existing_routes)
    if endpoint_plugins:
        app.openapi_schema = None
    app.state.endpoint_plugins = endpoint_plugins


def configure_endpoint_plugins_app(app: FastAPI) -> None:
    """Run optional post-middleware `configure_app(app)` hooks in place on
    attached endpoint plugins.

    `configure_app` is scoped to non-route app configuration (such as
    middleware). Returning a different `FastAPI` instance raises `TypeError`
    and mutating `app.router.routes` raises `RuntimeError`.
    """
    for plugin in getattr(app.state, "endpoint_plugins", []):
        if not isinstance(plugin, SupportsConfigureApp):
            continue
        configure_app = getattr(plugin, "configure_app", None)
        if configure_app is None:
            continue
        routes_before = _route_snapshot(app)
        configured = configure_app(app)
        if configured is not None and configured is not app:
            if inspect.iscoroutine(configured):
                configured.close()
            raise TypeError(
                f"Endpoint plugin {plugin.name!r} configure_app() must "
                "configure the FastAPI app in place rather than returning "
                "a different instance."
            )
        if _route_snapshot(app) != routes_before:
            raise RuntimeError(
                f"Endpoint plugin {plugin.name!r} configure_app() must not "
                "modify app routes; register routes in attach_router() instead."
            )


async def init_endpoint_plugins_state(
    engine_client: EngineClient | None, state: State, args: Namespace
) -> None:
    """Phase B of endpoint plugin wiring: initialize per app plugin state.

    `state.endpoint_plugins` is set by `_attach_endpoint_plugins` (Phase A)
    in `build_app`. Some `init_app_state` callers (e.g. `run_batch.py`)
    build their own bare `State` without going through `build_app`. As a result
    `endpoint_plugins` may be absent and are treated that the same as "none attached".

    `engine_client` is `None` for the CPU only render server which has no
    engine (see `init_render_app_state`). Plugins must handle a `None`
    `engine_client` themselves (see `EndpointPlugin.init_state`).
    """
    for plugin in getattr(state, "endpoint_plugins", []):
        await plugin.init_state(engine_client, state, args)


def validate_endpoint_plugin_hooks(plugin: EndpointPlugin) -> None:
    for name in ("start", "stop"):
        hook = getattr(plugin, name, None)
        if hook is not None and not inspect.iscoroutinefunction(hook):
            raise TypeError(
                f"Endpoint plugin {plugin.name}: `{name}` must be an `async def` "
                f"coroutine function; any other `{name}` is not supported. "
                "Rename the attribute if it is not a lifecycle hook."
            )

    configure_app = getattr(plugin, "configure_app", None)
    if configure_app is not None and (
        not callable(configure_app)
        or inspect.iscoroutinefunction(configure_app)
        or (
            not inspect.isclass(configure_app)
            and inspect.iscoroutinefunction(type(configure_app).__call__)
        )
    ):
        raise TypeError(
            f"Endpoint plugin {plugin.name}: `configure_app` must be a synchronous "
            "callable; async functions and non-callable attributes are not "
            "supported. Rename the attribute if it is not a lifecycle hook."
        )


def cancel_endpoint_plugin_startup(state: State) -> None:
    """Cancel acquisition once, without interrupting rollback or listener binding."""
    state.endpoint_plugin_startup_cancelled = True
    lifecycle = getattr(state, "endpoint_plugin_starting", None)
    if lifecycle is not None:
        lifecycle.cancel_start()


def _stop_timeout(state: State) -> int:
    # `build_app` is public, so its `args` may lack the field.
    return getattr(
        getattr(state, "args", None),
        "endpoint_plugin_stop_timeout",
        ENDPOINT_PLUGIN_STOP_TIMEOUT_DEFAULT,
    )


class _PluginLifecycle:
    """Runs one plugin's `start` and `stop` in one task.

    Some resources are bound to the task that entered them: anyio cancel
    scopes and task groups (an MCP `ClientSession` uses them) raise
    `RuntimeError` when exited from another task, `asyncio.timeout` and
    `asyncio.TaskGroup` cancel the task that entered them, and a context
    variable set in `start` is not visible to another task. A plugin may hold
    such a resource from `start` until `stop`, so the task runs `start`, waits
    for a stop request, then runs `stop`. Running the two hooks in one task
    also means `stop` cannot overlap `start`.
    """

    def __init__(self, plugin: EndpointPlugin, state: State) -> None:
        self.plugin = plugin
        self.state = state
        # Set once `start` has returned, raised or been cancelled.
        self._start_settled = asyncio.Event()
        self._start_error: BaseException | None = None
        self._start_cancelled = False
        self._stop_requested = asyncio.Event()
        self._skip_stop = False
        self._stop_called = False
        self.task = asyncio.create_task(self._run())
        # The task can be cancelled before its first step, when `_run` cannot
        # record the outcome itself.
        self.task.add_done_callback(self._settle_start_on_task_end)

    def _settle_start_on_task_end(self, task: asyncio.Task) -> None:
        if not task.cancelled():
            # `_run` records or logs every exception it raises; retrieve it so
            # the event loop does not report it again.
            task.exception()
        if not self._start_settled.is_set():
            self._start_cancelled = True
            self._start_settled.set()

    def cancel_start(self) -> None:
        """Cancel a running `start` once, so later calls cannot interrupt the
        cleanup it does before propagating the cancellation."""
        if not self._start_settled.is_set() and not self.task.cancelling():
            self.task.cancel()

    def request_stop(self) -> None:
        self._stop_requested.set()

    def end_without_stop(self) -> None:
        """End the waiting task without calling `stop`."""
        self._skip_stop = True
        self._stop_requested.set()

    async def wait_started(self) -> bool:
        """Wait until `start` returns, raises or is cancelled.

        Cancelling the caller cancels a running `start`; the wait continues
        until `start` ends, so repeated cancellation cannot leave it running.

        Returns:
            True if the caller was cancelled after `start` returned. The plugin
            is then started and the caller must stop it.

        Raises:
            asyncio.CancelledError: If `start` or the caller was cancelled.
            Exception: The exception that `start` raised.

        """
        caller_cancelled = False
        while not self._start_settled.is_set():
            try:
                await self._start_settled.wait()
            except asyncio.CancelledError:
                caller_cancelled = True
                self.cancel_start()
        if isinstance(self._start_error, (KeyboardInterrupt, SystemExit)):
            # The plugin task re-raised it, so it has already left the event
            # loop; asyncio is now cancelling the remaining tasks.
            raise asyncio.CancelledError
        if self._start_error is not None:
            raise self._start_error
        if self._start_cancelled:
            raise asyncio.CancelledError
        return caller_cancelled

    async def _run(self) -> None:
        plugin = self.plugin
        try:
            if isinstance(plugin, SupportsStart):
                await plugin.start(self.state)
        except asyncio.CancelledError:
            self._start_cancelled = True
            self._start_settled.set()
            raise
        except (KeyboardInterrupt, SystemExit) as e:
            # Re-raise so these keep leaving the event loop as asyncio does
            # for any task.
            self._start_error = e
            self._start_settled.set()
            raise
        except BaseException as e:
            # The caller re-raises the exception, so this task need not.
            self._start_error = e
            self._start_settled.set()
            return
        self._start_settled.set()
        try:
            await self._stop_requested.wait()
        except asyncio.CancelledError:
            if self._stop_requested.is_set():
                # Shutdown requested `stop` and the cancellation arrived before
                # this task woke up. Run `stop` as requested and absorb the
                # cancellation: the caller bounds `stop` with the time limit,
                # cancelling it again at the deadline, and `stop_endpoint_plugins`
                # re-raises the lifespan cancellation after cleanup.
                if not self._skip_stop:
                    await self._stop()
                return
            # Something other than shutdown cancelled the task: event loop
            # teardown, or a failed child of an anyio task group the plugin
            # opened in `start`. Release the plugin's resources before ending.
            if isinstance(plugin, SupportsStop):
                logger.warning(
                    "Endpoint plugin %s task was cancelled before shutdown; "
                    "calling its stop hook",
                    plugin.name,
                )
                try:
                    async with asyncio.timeout(_stop_timeout(self.state)):
                        await self._stop()
                except Exception:
                    logger.exception("Endpoint plugin %s failed to stop", plugin.name)
            raise
        if not self._skip_stop:
            await self._stop()

    async def _stop(self) -> None:
        if self._stop_called or not isinstance(self.plugin, SupportsStop):
            return
        self._stop_called = True
        await self.plugin.stop(self.state)


async def start_endpoint_plugins(state: State) -> None:
    """Start plugins in load order, recording those eligible for cleanup.

    Each plugin with a `start` or `stop` hook gets a task that runs both hooks
    (see `_PluginLifecycle`).
    """
    started: list[EndpointPlugin] = []
    # `lifecycles[i]` runs the hooks of `started[i]`; None for a plugin
    # without `start` or `stop`.
    lifecycles: list[_PluginLifecycle | None] = []
    state.started_endpoint_plugins = started
    state.endpoint_plugin_lifecycles = lifecycles
    for plugin in getattr(state, "endpoint_plugins", []):
        if getattr(state, "endpoint_plugin_startup_cancelled", False):
            raise asyncio.CancelledError
        # A separate name keeps `plugin` typed as `EndpointPlugin`.
        has_hooks = isinstance(plugin, (SupportsStart, SupportsStop))
        if not has_hooks:
            started.append(plugin)
            lifecycles.append(None)
            continue
        lifecycle = _PluginLifecycle(plugin, state)
        state.endpoint_plugin_starting = lifecycle
        try:
            caller_cancelled = await lifecycle.wait_started()
        finally:
            state.endpoint_plugin_starting = None
        started.append(plugin)
        lifecycles.append(lifecycle)
        # Shutdown can cancel startup after `start` returns but before this
        # task resumes, when `cancel_start` no longer cancels anything.
        if caller_cancelled or getattr(
            state, "endpoint_plugin_startup_cancelled", False
        ):
            raise asyncio.CancelledError


# Plugin tasks whose `stop` outlived the time limit, referenced until they end.
_abandoned_stop_tasks: set[asyncio.Task] = set()


def _discard_abandoned_stop_task(name: str, task: asyncio.Task) -> None:
    _abandoned_stop_tasks.discard(task)
    # Retrieve the exception so the event loop does not report it.
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.debug(
            "Endpoint plugin %s failed to stop after the time limit",
            name,
            exc_info=error,
        )


async def _stop_endpoint_plugin(lifecycle: _PluginLifecycle, deadline: float) -> bool:
    """Request one plugin's `stop` and wait until its task ends or the deadline
    expires.

    Returns:
        False if the task was still running at the deadline and was abandoned.

    """
    name = lifecycle.plugin.name
    task = lifecycle.task
    loop = asyncio.get_running_loop()
    lifecycle.request_stop()
    while not task.done() and (remaining := deadline - loop.time()) > 0:
        try:
            # Not `asyncio.wait_for`, which awaits the cancelled task.
            await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError:
            # The lifespan task was cancelled: pass it on to the hook and give
            # it the rest of the time limit to finish.
            task.cancel()
    if not task.done():
        task.cancel()
        _abandoned_stop_tasks.add(task)
        task.add_done_callback(partial(_discard_abandoned_stop_task, name))
        return False
    try:
        task.result()
    except (Exception, asyncio.CancelledError):
        logger.exception("Endpoint plugin %s failed to stop", name)
    return True


async def stop_endpoint_plugins(state: State) -> None:
    """Stop eligible plugins once in reverse order within one time limit,
    deferring cancellation."""
    started: list[EndpointPlugin] = getattr(state, "started_endpoint_plugins", [])
    lifecycles: list[_PluginLifecycle | None] = getattr(
        state, "endpoint_plugin_lifecycles", []
    )
    timeout = _stop_timeout(state)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    abandoned = None
    while started:
        plugin = started[-1]
        lifecycle = lifecycles[-1]
        if (
            lifecycle is None
            or lifecycle.task.done()
            or not isinstance(plugin, SupportsStop)
        ):
            # A task that already ended has called `stop` if it was going to
            # (see `_PluginLifecycle._run`); a start-only plugin's task just
            # ends.
            started.pop()
            lifecycles.pop()
            if lifecycle is not None:
                lifecycle.end_without_stop()
            continue
        if deadline <= loop.time():
            break
        started.pop()
        lifecycles.pop()
        if not await _stop_endpoint_plugin(lifecycle, deadline):
            abandoned = plugin.name
            break
    skipped = [p.name for p in reversed(started) if isinstance(p, SupportsStop)]
    for remaining in lifecycles:
        if remaining is not None:
            remaining.end_without_stop()
    lifecycles.clear()
    started.clear()
    if abandoned is not None or skipped:
        logger.warning(
            "Endpoint plugin stop hooks exceeded the %d second limit "
            "(--endpoint-plugin-stop-timeout); abandoned: %s; skipped: %s",
            timeout,
            abandoned or "none",
            ", ".join(skipped) or "none",
        )
    if (task := asyncio.current_task()) is not None and task.cancelling():
        raise asyncio.CancelledError
