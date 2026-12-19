# Endpoint Plugins

Endpoint plugins let out-of-tree packages add HTTP routes to the OpenAI compatible API server. Their scope is
the **HTTP surface only** registering routes and optionally per app state used by those routes. A plugin reaches the engine the same way an in-tree serving handler does, through the `EngineClient` it is handed at startup (e.g. `engine_client.collective_rpc(...)`). No new engine access path is introduced.

!!! warning "Security"
    Out-of-tree endpoint plugins must be explicitly allowlisted. Read [Endpoint Plugins security posture](../usage/security.md#endpoint-plugins) before enabling one, especially the route shadowing warning.

The Python frontend also ships the built-in `sagemaker` endpoint plugin. It is enabled by default and can be disabled with `--disable-endpoint-plugins sagemaker` or `--disable-endpoint-plugins all`. `--disable-endpoint-plugins` applies only to built-in plugins (it does not affect out-of-tree plugins allowlisted via `VLLM_PLUGINS`) and fails closed at startup on empty or unknown names.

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

Because `app.state` *is* the `state` object passed to `init_app_state()`, an object stored during phase A is visible in phase B and an object stored in phase B is visible to route handlers at request time via `request.app.state`. This is the same pattern in-tree endpoints already use. `build_app()` populates `app.state.args`, `app.state.supported_tasks`, and `app.state.model_config` before phase A runs.

Plugins that need post-middleware app configuration can implement the optional [`SupportsConfigureApp`][vllm.plugins.endpoint_plugins.interface.SupportsConfigureApp] protocol (`configure_app(app: FastAPI) -> FastAPI | None`). The frontend calls `configure_app` after installing core exception handlers and middleware (including `CORSMiddleware`, `AuthenticationMiddleware`, request-ID/scaling/debug middleware, and `--middleware` user middlewares) and before initializing plugin state.

`configure_app` has a strict lifecycle boundary:

- **Synchronous callable only**: `configure_app` is a reserved hook name; any non-`None` attribute that is not a synchronous callable (including `async def` functions or async-callable objects) raises `TypeError` when the plugin is loaded.
- **In-place mutation only**: `configure_app` must mutate `app` in place and return `None` or the same `app` instance; returning a different `FastAPI` instance raises `TypeError` so `app.state`, lifespan, routes, and core middleware are preserved.
- **No route mutations**: All routes must be registered during Phase A (`attach_router`). Adding, removing, or modifying `app.router.routes` inside `configure_app` raises `RuntimeError`, ensuring every plugin participates in the single route conflict resolution pass and keeping HTTP routing consistent with the OpenAPI schema.
- **Middleware execution order**: Starlette applies `app.add_middleware()` in LIFO order (last added is outermost). Middleware added via `app.add_middleware()` in `configure_app` therefore wraps core middleware — including `AuthenticationMiddleware` — and runs **before** authentication on incoming requests and **after** it on outgoing responses. (The built-in `sagemaker` plugin uses SageMaker container-standards middleware ordering, placing `throttle` outside core middleware and `pre_post_process` inside core middleware.)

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

In multi-API-server mode the parent process force-kills its API server workers after `--shutdown-timeout` (default 0, meaning immediately), so worker stop hooks are only attempted when that timeout is positive; when the parent exits for a reason other than a signal it waits 5 seconds instead.

The existing shutdown order stops the engine before HTTP shutdown and plugin cleanup. **A stop hook cannot rely on a running engine.** These hooks do not drain accepted plugin sessions before engine shutdown. The API server's `/health` behavior is unchanged.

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

Out-of-tree endpoint plugins are discovered and gated by [`load_endpoint_plugins`][vllm.plugins.load_endpoint_plugins]:

- **An out-of-tree plugin loads only if `VLLM_PLUGINS` names it.** See [Security](../usage/security.md#endpoint-plugins).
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

Plugin hooks run after the core routers have been registered. Built-in plugins attach before out-of-tree plugins allowlisted via `VLLM_PLUGINS`, so route precedence follows a single consistent order: core routers < built-in plugins (including built-in SageMaker custom handlers resolved with env var > decorator > customer script > vLLM default) < out-of-tree allowlisted plugins. HTTP routes added by plugins replace earlier routes with the same path template and HTTP method, including their OpenAPI description. Methods not overridden by the plugin remain available. When multiple plugins register the same operation, the last registered route takes precedence. Different path templates are not treated as equivalent.

There is currently no rejection of route conflicts (tracked as a follow-up to RFC [#46565](https://github.com/vllm-project/vllm/issues/46565)). To avoid surprising operators:

- Namespace your routes under a distinct prefix, e.g. `/plugins/<plugin-name>/...`, rather than reusing `/v1/...` or other core prefixes
- Only register routes under a core prefix (like the worked example's `/v1/admin/scheduler_config`) if you specifically intend to override or extend existing behavior and document that clearly for operators allowlisting your plugin

## Compatibility

`state`/serving handler internals (e.g. the shape of in-tree `OpenAIServing*` classes) are not a stable public contract yet. Treat them as use-at-your-own-risk and expect them to change between vLLM versions. `FastAPI`, `EngineClient` and the `EndpointPlugin` protocol itself are the supported surface.

### Upgrading existing plugins

An attribute named `start` or `stop` that is not `None` must be an `async def` coroutine function. A plugin with a synchronous `start` or `stop`, or any other non-`None` attribute with those names, now makes server startup fail. Make the attribute `async def`, or rename it if it is not a lifecycle hook.
