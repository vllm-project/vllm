# Endpoint Plugins

Endpoint plugins let out-of-tree packages add HTTP routes to the OpenAI compatible API server. Their scope is
the **HTTP surface only** registering routes and optionally per app state used by those routes. A plugin reaches the engine the same way an in-tree serving handler does, through the `EngineClient` it is handed at startup (e.g. `engine_client.collective_rpc(...)`). No new engine access path is introduced.

!!! warning "Security"
    Endpoint plugins are **not loaded by default** and must be explicitly allowlisted. Read [Endpoint Plugins security posture](../usage/security.md#endpoint-plugins) before enabling one, especially the route shadowing warning.

## The `EndpointPlugin` protocol

Endpoint plugins implement the [`EndpointPlugin`][vllm.plugins.endpoint_plugins.interface.EndpointPlugin] runtime checkable `Protocol`:

```python
class EndpointPlugin(Protocol):
    name: str
    required_tasks: tuple[SupportedTask, ...] | None

    def attach_router(self, app: FastAPI) -> None: ...

    async def init_state(
        self, engine_client: EngineClient | None, state: State, args: Namespace
    ) -> None: ...
```

- `name`: a unique identifier used in logs and for `VLLM_PLUGINS` allowlisting
- `required_tasks`: the tasks the server must support for this plugin to load. `None` means the plugin has no task requirement
- `attach_router`: registers routes on `app`
- `init_state`: initializes per app state the routes read at request time

## The two phase lifecycle

Routes are registered before the engine exists. This means the interface has to expose two hooks that run at two different points in server startup:

| Phase | Called from | `engine_client` available? | Work |
| --- | --- | --- | --- |
| A. Route registration | `build_app()` | No | `attach_router(app)` add routes. Do not touch the engine here. |
| B. State init | `init_app_state()` | Usually but `None` on the CPU only render server | `init_state(engine_client, state, args)` build a serving handler holding `engine_client` and store it on `state`. |

Because `app.state` *is* the `state` object passed to `init_app_state()`, an object stored during phase A is visible in phase B and an object stored in phase B is visible to route handlers at request time via `request.app.state`. This is the same pattern in-tree endpoints already use.

### Engine less servers (the render server)

The CPU only render server (`init_render_app_state()`) has no `EngineClient`. It still runs both phases for any plugin eligible for the `render` task (`required_tasks` is `None` or includes `"render"`). `attach_router` is called as usual but `init_state` is called with `engine_client=None`.

A plugin that needs an engine to function has two options:

- Exclude `"render"` from `required_tasks` so it is never loaded on the render server in the first place
- Accept being loaded on `render` and check for `None` in `init_state` or in the route handler returning an error response (e.g. HTTP 503) instead of dereferencing a client that doesn't exist

`tests/plugins/vllm_add_dummy_endpoint_plugin` demonstrates the second option. Its route handler returns a 503 when `state.dummy_engine_client` is `None`.

### Reaching the engine from a route handler

`init_state` is where a plugin captures `engine_client` into a small serving handler and stashes it on `state`. The route added in `attach_router` reads that handler off `request.app.state` at request time and calls the engine through it, typically via `engine_client.collective_rpc(...)`.

This minimal example omits the `None` check from the previous section for brevity since `required_tasks` is `None` here. It is in fact eligible for `render` and should handle `engine_client=None` the way `tests/plugins/vllm_add_dummy_endpoint_plugin` does before shipping it:

```python
from fastapi import FastAPI, Request


class MyAdminEndpointPlugin:
    name = "my_admin_endpoint_plugin"
    required_tasks: tuple[str, ...] | None = None

    def attach_router(self, app: FastAPI) -> None:
        @app.get("/plugins/my_admin_endpoint_plugin/scheduler_config")
        async def scheduler_config(raw_request: Request):
            engine_client = raw_request.app.state.my_engine_client
            results = await engine_client.collective_rpc("get_scheduler_config")
            return {"scheduler_config": results}

    async def init_state(self, engine_client, state, args) -> None:
        state.my_engine_client = engine_client
```

A complete and tested version of this example is in-repo as `tests/plugins/vllm_add_dummy_endpoint_plugin` and is exercised e2e (including a real HTTP request) in `tests/plugins_tests/test_endpoint_plugins.py`.

## Startup and cleanup (Optional)

An endpoint plugin can implement [`SupportsStart`][vllm.plugins.endpoint_plugins.interface.SupportsStart], [`SupportsStop`][vllm.plugins.endpoint_plugins.interface.SupportsStop], or both. These capabilities are independent of `EndpointPlugin`; existing plugins need no new methods.

The server awaits `start(state)` during lifespan startup, after `init_state` and before accepting HTTP requests. Hooks run in load order. If a hook raises or is cancelled, startup fails and the server calls `stop(state)` on preceding eligible plugins in reverse order. The failing plugin must release its own partially acquired resources before raising. On Uvicorn 0.50 and later a failed or cancelled plugin startup exits the process with status 3; on earlier versions it exits with status 0. A plugin with only `stop` becomes eligible when startup reaches its position in load order.

The server gives each plugin with a `start` or `stop` hook its own asyncio task, which runs `start`, waits for shutdown, then runs `stop`. Some resources are bound to the task that entered them. anyio cancel scopes and task groups, which an MCP `ClientSession` uses, raise `RuntimeError` when exited from another task, and `asyncio.timeout` and `asyncio.TaskGroup` cancel the task that entered them. Because both hooks run in one task, a plugin can enter such a resource in `start` and exit it in `stop`, and a context variable set in `start` keeps its value in `stop`. The same task also means a plugin's `stop` cannot run while its `start` is running. Each task starts with a copy of the lifespan context, so a context variable set in one plugin's `start` is not visible to other plugins. If something other than server shutdown cancels the task after `start` returns, the task logs a warning and calls `stop` before it ends, with its own stop time limit. Event loop teardown cancels the task this way, and so does the failure of a child task in an anyio task group the plugin opened in `start`. The server calls each `stop` at most once.

SIGINT, SIGTERM and `request_shutdown()` cancel pending plugin startup after engine shutdown. Watchdog exit cancels pending startup without waiting for engine shutdown. Cancellation targets plugin startup, not listener binding; the server waits for binding to finish before HTTP teardown. A startup hook must propagate cancellation after releasing partially acquired resources. Cancellation remains cooperative: a `start` hook that ignores it can keep the process alive until a process manager kills it.

`start` and `stop` are reserved hook names on endpoint plugins. An attribute named `start` or `stop` that is not `None` must be an `async def` coroutine function. For any other value, such as a synchronous function or an object with an `async def __call__`, the plugin loader raises a `TypeError` that names the plugin and the hook, and server startup fails before routes are attached or state is initialized.

On shutdown, the server calls each eligible `stop(state)` once, in reverse order, while the time limit lasts, before deleting app state. An exception or cancellation from a stop hook does not skip other plugins or native serving cleanup. Cancellation of the lifespan task is re-raised after cleanup. Stop hooks must settle their owned background work.

All stop hooks share one time limit, set by `--endpoint-plugin-stop-timeout` (default 5 seconds; must be positive), which also applies to stops run after a failed startup. The limit bounds the wait for stop hooks, not process exit. When it expires the server cancels the running hook, stops waiting for it, does not call the remaining stop hooks, logs one warning naming the abandoned and skipped plugins, and continues with native serving cleanup. The limit is cooperative: a hook that ignores cancellation may keep running, overlap later cleanup and keep the process alive until a process manager kills it, and a hook that blocks the event loop synchronously cannot be bounded.

In multi-API-server mode the parent process stops its engines first, then its API server workers, and force-kills a worker that has not exited after 5 seconds, so worker stop hooks must finish within that time.

The server stops the engine before HTTP shutdown and plugin cleanup. **A stop hook cannot rely on a running engine.** Use the optional drain capability below to settle accepted plugin work before engine shutdown. The API server's `/health` behavior is unchanged.

For example, this subclass acquires and closes an HTTP client used by its routes:

```python
import httpx
from starlette.datastructures import State

from vllm.plugins.endpoint_plugins.interface import SupportsStart, SupportsStop


class ResourceEndpointPlugin(MyAdminEndpointPlugin):
    async def start(self, state: State) -> None:
        state.plugin_http_client = httpx.AsyncClient()

    async def stop(self, state: State) -> None:
        await state.plugin_http_client.aclose()


plugin = ResourceEndpointPlugin()
startup: SupportsStart = plugin
cleanup: SupportsStop = plugin
```

The assignments let a static type checker validate the hook signatures. Runtime protocol checks detect capability members; they do not validate signatures or whether methods are asynchronous.

### Requesting process shutdown

`serve_http` exposes the synchronous callback `state.request_shutdown()` before startup hooks run. Call it on the server's event loop to request the same process-local shutdown as SIGINT or SIGTERM. Repeated calls are idempotent. It is available to hooks and route handlers, but not during `init_state`; it does not request deployment-wide shutdown. A startup hook that calls it must still finish or release its partial resources and raise.

`--api-key` does not cover plugin routes such as `/plugins/<plugin-name>/...`. Because `state.request_shutdown()` requests process-local shutdown, a plugin that calls it from a route handler must authenticate that route; otherwise any client that reaches the port can stop the server. See [Endpoint Plugins security posture](../usage/security.md#endpoint-plugins).

## Readiness and draining (Optional)

[`SupportsReady`][vllm.plugins.endpoint_plugins.interface.SupportsReady] and [`SupportsDrain`][vllm.plugins.endpoint_plugins.interface.SupportsDrain] are independent capabilities. A plugin can implement either, both, or neither, independently of `start` and `stop`:

```python
class SupportsReady(Protocol):
    def ready(self, state: State) -> bool: ...

class SupportsDrain(Protocol):
    async def drain(self, state: State, timeout: float) -> None: ...
```

Plugin authors can assign an instance to `SupportsReady` or `SupportsDrain` in a type-checked module, as in the startup example above, to check signatures. Runtime checks only detect capability members.

### Readiness probes

The Python HTTP API server exposes `/ready` for engine health, plugin readiness and drain state. It returns 503 if `state.draining` is true, the engine raises `EngineDeadError`, or any loaded plugin's synchronous `ready(state)` returns false or raises an ordinary exception. Other engine health errors propagate as 500, matching `/health`. A plugin without `ready` is ready by default. Render servers check draining and plugins without an engine health check.

`ready` is a synchronous function that returns a `bool`. The server calls it on the event loop while it handles a `/ready` probe, so it must return quickly and must not block or perform I/O. The server skips plugin checks while draining or after an engine failure, and stops at the first plugin that is not ready. Run an expensive check outside `ready`, for example in a background task that refreshes a cached value, and have `ready` return the cached value. A result that is not a `bool`, such as a coroutine returned by a wrapper, counts as not ready; the server closes a returned coroutine and logs the error once per plugin. A `ready` that raises an ordinary exception also counts as not ready; the server logs the exception type once per plugin. The server logs a warning once per plugin when a `ready` call returns after more than 100 ms; it does not interrupt a slow call.

Use `/ready` for Kubernetes readiness and retain `/health` for liveness. `/health`, including SageMaker `/ping`, retains its existing engine-health behavior; plugin unreadiness and draining do not change it. Existing deployments keep their behavior until their readiness probes are reconfigured. See [Kubernetes deployment](../deployment/k8s.md).

These checks describe the built-in routes. Plugins retain their existing ability to override `/ready` or `/health`. Readiness applies to this API-server process; it does not aggregate across workers or change DP-supervisor or gRPC probes, and it does not detect generation stalls. `/health_generate` runs a generation probe and returns 503 while the server drains, but it does not check plugin readiness; see [Kubernetes deployment](../deployment/k8s.md#generation-readiness-probe).

### Draining accepted work

On SIGINT, SIGTERM or `state.request_shutdown()`, the server sets `state.draining = True` before awaiting any plugin. Each plugin must check that flag in its admission paths and reject **new work owners**, including new sessions on existing connections. Already accepted owners may continue submitting final engine requests. While plugins drain, `/v1/realtime` refuses new sessions, `/ready` and `/health_generate` return 503, and other core inference routes keep accepting new requests, so take the server out of load balancing through its readiness probe.

The server runs eligible plugins' `drain(state, timeout)` hooks concurrently before engine shutdown, each in a new task. `drain` does not run in the task that runs the plugin's `start` and `stop`, so it must not exit a task-bound resource that `start` entered. Eligibility follows startup: a plugin is eligible once its startup completes, or once startup reaches its position if it has no `start` hook. When `--shutdown-timeout` is positive, plugin drains get its first `--endpoint-plugin-drain-timeout` seconds (default half of `--shutdown-timeout`): each drain receives the seconds remaining until one monotonic deadline at that point. The server refuses an `--endpoint-plugin-drain-timeout` that is negative or not less than `--shutdown-timeout` before it loads the model. Ordinary drain errors are logged independently so healthy peers can finish. On completion, error or cancellation, a plugin must settle or abort and await its owned work before returning or raising. Core does not maintain a plugin session registry or provide an abort hook.

When that deadline expires, the server logs one warning naming the plugins whose drains are still running, then cancels them and waits for them to settle until `--shutdown-timeout` expires. Drains still running then are named in a second warning and left running. Engine shutdown starts when the drains end, or when `--shutdown-timeout` expires with drains left running, and gets the rest of `--shutdown-timeout`. When `--shutdown-timeout` expires, counted from the start of shutdown, the server aborts the requests still unfinished in its engine client, so each ends with the same retryable error that the engine gives requests at its own deadline (status 503, or an error event in a streaming response), and the engine processes get 5 more seconds to exit. An `EngineClient` implementation that does not override `abort_all` gets no such error. With `--shutdown-timeout 0` (the default), the server sets draining, skips drain hooks and proceeds with immediate engine shutdown and plugin cleanup. The CPU-only render server uses the same configured timeout for plugin drains.

This deadline covers engine processes that the API server starts. With Ray or a headless or external engine, the server does not control when the engine stops, so requests can end with a different error. In multi-API-server mode (`--api-server-count` above 1), **the server does not call `drain`**: the parent process stops its engines before it asks the API servers to exit, and then gives them only 5 seconds. On a signal, the parent tells each API server to set `state.draining` as it starts to stop the engines, so plugins can refuse new work owners. A SIGINT sent to the whole process group, such as Ctrl-C, reaches the engine processes at once, so they start their own `--shutdown-timeout` and reject requests submitted after it, including final requests of accepted owners. Engine work that follows an abort, such as freeing KV blocks held for a KV connector transfer, can be cut off when the engine processes are stopped.

`stop` hooks run only after drains settle or are left running, including after watchdog exit and startup rollback. The `--endpoint-plugin-stop-timeout` limit starts once the shutdown sequence, including drains and engine shutdown, has ended. Drain cancellation is cooperative: a drain that ignores it keeps running alongside engine shutdown and `stop` hooks, and a drain that blocks the event loop synchronously cannot be bounded.

## Registering the entry point

Register a zero argument factory (a class or function) under the `vllm.endpoint_plugins` group. The factory must return an object satisfying `EndpointPlugin`:

```toml
# pyproject.toml
[project.entry-points."vllm.endpoint_plugins"]
my_admin_api = "my_pkg.endpoints:MyAdminEndpointPlugin"
```

```python
# setup.py equivalent
setup(
    name="my_pkg",
    entry_points={
        "vllm.endpoint_plugins": [
            "my_admin_api = my_pkg.endpoints:MyAdminEndpointPlugin"
        ]
    },
)
```

The entry point name (`my_admin_api` above) is independent of the plugin's `name` attribute. `VLLM_PLUGINS` allowlisting matches on the **entry point name** following the same convention as `vllm.general_plugins` (see [Plugin System](plugin_system.md)).

## Gating: `VLLM_PLUGINS` and `required_tasks`

Endpoint plugins are discovered and gated by [`load_endpoint_plugins`][vllm.plugins.load_endpoint_plugins] which is stricter than the loader used for other plugin groups:

- **Nothing loads unless `VLLM_PLUGINS` is set and names the plugin.** Other plugin groups load everything unless `VLLM_PLUGINS` narrows the set. Endpoint plugins invert that default because they add network exposed surface. See [Security](../usage/security.md#endpoint-plugins).
- **`required_tasks` must intersect the server's supported tasks** unless it is `None`. Use this to keep a plugin from attaching routes on a server that can't service them (e.g. a pooling only deployment).
- A factory that raises an issue during instantiation is logged and skipped. It does not abort server startup.

Only the front end API server process loads endpoint plugins. There is no need to guard for worker or engine core processes.

## Pairing with `vllm.general_plugins`

Endpoint plugins cover the HTTP surface only. If a plugin also needs new engine side behavior (a new worker-side RPC method, a custom stat) that half ships separately through the existing `vllm.general_plugins` group which loads in worker processes (see [Plugin System](plugin_system.md)). The two entry points are registered and loaded **independently**. Neither implies the other. The recommended distribution shape is a single package exposing both:

```toml
[project.entry-points."vllm.general_plugins"]
my_admin_engine = "my_pkg.engine:register"      # adds the worker side method

[project.entry-points."vllm.endpoint_plugins"]
my_admin_api = "my_pkg.endpoints:MyAdminEndpointPlugin"  # adds the HTTP route
```

Do not expect a single endpoint plugin to also mutate engine/worker state. If your route needs a worker side method that doesn't already exist then add it via a paired `general_plugins` entry point.

## Path-prefix convention

Plugin hooks run after the core routers have been registered. HTTP routes added by plugins replace earlier routes with the same path template and HTTP method, including their OpenAPI description. Methods not overridden by the plugin remain available. When multiple plugins register the same operation, the last registered route takes precedence. Different path templates are not treated as equivalent.

There is currently no rejection of route conflicts (tracked as a follow-up to RFC [#46565](https://github.com/vllm-project/vllm/issues/46565)). To avoid surprising operators:

- Namespace your routes under a distinct prefix, e.g. `/plugins/<plugin-name>/...`, rather than reusing `/v1/...` or other core prefixes
- Only register routes under a core prefix (like the worked example's `/v1/admin/scheduler_config`) if you specifically intend to override or extend existing behavior and document that clearly for operators allowlisting your plugin

## Compatibility

`state`/serving handler internals (e.g. the shape of in-tree `OpenAIServing*` classes) are not a stable public contract yet. Treat them as use-at-your-own-risk and expect them to change between vLLM versions. `FastAPI`, `EngineClient` and the `EndpointPlugin` protocol itself are the supported surface.

### Upgrading existing plugins

An attribute named `start` or `stop` that is not `None` must be an `async def` coroutine function. A plugin with a synchronous `start` or `stop`, or any other non-`None` attribute with those names, now makes server startup fail. Make the attribute `async def`, or rename it if it is not a lifecycle hook.

The names `ready` and `drain` are reserved in the same way. An attribute named `drain` that is not `None` must be an `async def` coroutine function. An attribute named `ready` that is not `None` must be a synchronous callable: a plugin whose `ready` is an `async def` function or is not callable now makes server startup fail. Define `ready` with `def`, make `drain` `async def`, or rename an attribute that is not a readiness or drain hook.
