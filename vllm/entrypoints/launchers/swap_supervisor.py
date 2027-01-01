# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve several models from one endpoint, swapping them in and out of GPU
memory with sleep mode.

Each model is an unmodified `vllm serve` child on a private Unix socket. A
request is routed by its `model` field; models that do not fit together on a
device are put to sleep (or stopped) to make room for the requested one.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import enum
import json
import os
import posixpath
import signal
import sys
import tempfile
import time
from collections import deque
from collections.abc import AsyncGenerator
from http import HTTPStatus
from pathlib import Path
from typing import Any, Literal

import aiohttp
import psutil
import uvicorn
import yaml
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Receive, Scope, Send

import vllm.envs as envs
from vllm.entrypoints.serve.engine.protocol import ModelCard, ModelList
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.entrypoints.serve.middleware.authenticate import AuthenticationMiddleware
from vllm.logger import init_logger
from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

from .dp_supervisor import CHILD_EXIT_GRACE_S
from .launcher import NoSignalServer

logger = init_logger(__name__)

IDLE_CHECK_INTERVAL_S = 1.0
SERVE_COMMAND = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
# Key of the host's memory in memory readings, next to the device IDs.
HOST = "host"
_HOP_BY_HOP_HEADERS = frozenset(
    {"connection", "content-length", "host", "keep-alive", "transfer-encoding"}
)


class SwapModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    serve: dict[str, Any]
    """`vllm serve` options for this model, as in a `--config` file."""

    sleep_level: Literal[1, 2] | None = Field(default=1, alias="sleep-level")
    """Sleep level used to free the model's GPU memory. `null` stops the
    server instead, which also frees its CPU memory."""

    idle_timeout: float | None = Field(default=None, gt=0, alias="idle-timeout")
    """Seconds without requests after which the model is put to sleep."""


class SwapConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[SwapModelConfig] = Field(min_length=1)


def free_memory(devices: frozenset[str] | None) -> dict[str, tuple[int, int]]:
    """Free and total bytes of host memory and of each of `devices` (`None`:
    every visible one). Devices are read through NVML, which creates no CUDA
    context, and are left out where that is unavailable."""
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import import_pynvml

    host = psutil.virtual_memory()
    memory = {HOST: (host.available, host.total)}
    if not current_platform.is_cuda():
        return memory
    pynvml = import_pynvml()
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return memory
    try:
        if devices is None:
            visible = os.environ.get(current_platform.device_control_env_var)
            count = len(visible.split(",")) if visible else pynvml.nvmlDeviceGetCount()
            devices = frozenset(map(str, range(count)))
        for device in devices:
            if device.isdigit():
                index = current_platform.visible_device_id_to_physical_device_id(
                    int(device)
                )
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            else:
                handle = pynvml.nvmlDeviceGetHandleByUUID(device)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            memory[device] = (info.free, info.total)
    except (pynvml.NVMLError, IndexError, ValueError):
        logger.debug("Failed to read device memory", exc_info=True)
    finally:
        pynvml.nvmlShutdown()
    return memory


class ModelState(enum.Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    AWAKE = "awake"
    SLEEPING = "sleeping"


class ModelServer:
    """One `vllm serve` child and the model names, devices and memory share
    it was configured with."""

    def __init__(self, config: SwapModelConfig, runtime_dir: Path, index: int):
        from vllm.entrypoints.common.cli_args import (
            make_arg_parser,
            validate_parsed_serve_args,
        )
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        self.config = config
        self.uds = str(runtime_dir / f"{index}.sock")
        self._config_path = str(runtime_dir / f"{index}.yaml")
        # Dev mode, which the sleep endpoints need, also changes these defaults.
        serve = {"log-error-stack": False, "enable-scale-out": False} | config.serve
        serve |= {"uds": self.uds, "enable-sleep-mode": config.sleep_level is not None}
        with open(self._config_path, "w") as f:
            yaml.safe_dump(serve, f)

        args = make_arg_parser(FlexibleArgumentParser()).parse_args(
            ["--config", self._config_path]
        )
        validate_parsed_serve_args(args)
        if "model" not in config.serve:
            raise ValueError("vllm swap needs a `model` under each `serve`")
        if args.grpc or args.headless or args.data_parallel_multi_port_external_lb:
            raise ValueError("vllm swap needs each model to run one HTTP server")
        self.model: str = args.model
        self.names: list[str] = [
            *(args.served_model_name or [self.model]),
            *(module.name for module in args.lora_modules or []),
        ]
        self.devices = (
            frozenset(str(i) for i in args.device_ids) if args.device_ids else None
        )
        self.utilization: float | None = args.gpu_memory_utilization

        self.state = ModelState.UNLOADED
        self.in_flight = 0
        # Arrival times of the requests waiting for this model.
        self.queue: deque[float] = deque()
        self.awake_since = 0.0
        self.last_used = 0.0
        self.failure: tuple[float, Exception] | None = None
        # Bytes of host memory that the last load took, and of each device's
        # memory that the last sleep released.
        self.load_host_memory = 0
        self.released: dict[str, int] = {}
        self._asleep = False
        # As for the servers of the DP supervisor.
        self._exit_timeout = CHILD_EXIT_GRACE_S + (
            get_engine_process_shutdown_timeout(
                args.shutdown_timeout, args.shutdown_timeout
            )
            or 0
        )
        self._process: asyncio.subprocess.Process | None = None
        self._session: aiohttp.ClientSession | None = None

    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = aiohttp.ClientSession(
                base_url="http://localhost",
                # Requests are admitted by the engine, not held back here.
                connector=aiohttp.UnixConnector(path=self.uds, limit=0),
                timeout=aiohttp.ClientTimeout(total=None),
                auto_decompress=False,
            )
        return self._session

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    def uses(self, device: str | None) -> bool:
        return self.devices is None or device in self.devices

    def overlaps(self, other: ModelServer) -> bool:
        if self.devices is None or other.devices is None:
            return True
        return not self.devices.isdisjoint(other.devices)

    @property
    def busy(self) -> bool:
        """Whether the model has requests in flight, or waiting since before it
        woke up. Either way it serves them before it sleeps again."""
        return self.in_flight > 0 or (bool(self.queue) and self.owes(self.queue[0]))

    def owes(self, arrived: float) -> bool:
        return self.state is ModelState.AWAKE and arrived <= self.awake_since

    def reap(self) -> None:
        """Mark the model unloaded if its server exited on its own."""
        exited = self._process is not None and self._process.returncode is not None
        if exited and self.state in (ModelState.AWAKE, ModelState.SLEEPING):
            logger.warning("%s: server exited unexpectedly", self.names[0])
            self._process = None
            self.state = ModelState.UNLOADED

    async def _post(self, path: str, **kwargs: Any) -> None:
        async with self.session.post(path, **kwargs) as response:
            if response.status != HTTPStatus.OK:
                raise RuntimeError(
                    f"{self.names[0]}: {path} returned {response.status}: "
                    f"{await response.text()}"
                )

    async def _launch(self) -> None:
        Path(self.uds).unlink(missing_ok=True)
        self._process = await asyncio.create_subprocess_exec(
            *SERVE_COMMAND,
            "--config",
            self._config_path,
            env=os.environ | {"VLLM_SERVER_DEV_MODE": "1"},
            start_new_session=True,
        )
        exited = asyncio.ensure_future(self._process.wait())
        while not exited.done():
            with contextlib.suppress(aiohttp.ClientError):
                async with self.session.get("/health") as response:
                    if response.status == HTTPStatus.OK:
                        exited.cancel()
                        return
            await asyncio.wait({exited}, timeout=0.5)
        raise RuntimeError(
            f"{self.names[0]}: server exited with code {exited.result()} while loading"
        )

    async def wake(self) -> None:
        """Load the model, or wake it up if its server is sleeping."""
        started = time.monotonic()
        self.state = ModelState.LOADING
        try:
            if not self.running:
                await self._launch()
            elif self.config.sleep_level == 2:
                await self._post("/wake_up", params={"tags": "weights"})
                await self._post("/collective_rpc", json={"method": "reload_weights"})
                await self._post("/wake_up", params={"tags": "kv_cache"})
            else:
                await self._post("/wake_up")
        except BaseException:
            await self.stop()
            raise
        self.state, self._asleep = ModelState.AWAKE, False
        self.awake_since = self.last_used = time.monotonic()
        elapsed = self.awake_since - started
        logger.info("%s is awake after %.1fs", self.names[0], elapsed)

    async def sleep(self) -> None:
        """Free the model's GPU memory. A server that fails to sleep is stopped."""
        if self.config.sleep_level is not None:
            try:
                await self._post("/sleep", params={"level": self.config.sleep_level})
                self.state, self._asleep = ModelState.SLEEPING, True
                return
            except Exception:
                logger.exception("%s failed to sleep; stopping it", self.names[0])
        await self.stop()

    async def stop(self) -> None:
        process, self._process = self._process, None
        # A server that is asleep has no requests to finish, and may not exit.
        asleep, self._asleep = self._asleep, False
        self.state = ModelState.UNLOADED
        if process is None:
            return
        try:
            if process.returncode is None and not asleep:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
                await asyncio.wait_for(process.wait(), self._exit_timeout)
        except TimeoutError:
            logger.warning("%s did not exit; force killing", self.names[0])
        finally:
            # `start_new_session` makes the child's PID its process group ID.
            # The group's memory is free once its last process is gone.
            with contextlib.suppress(OSError):
                os.killpg(process.pid, signal.SIGKILL)
                for _ in range(100):
                    os.killpg(process.pid, 0)
                    await asyncio.sleep(0.05)

    async def close(self) -> None:
        # Open connections would hold up the server's graceful shutdown.
        if self._session is not None:
            await self._session.close()
        await self.stop()


class SwapManager:
    """Admits requests to awake models and swaps models to serve queued ones.

    Models sharing a device stay awake together while their
    `gpu_memory_utilization` adds up to at most 1. Otherwise the least recently
    used ones sleep once their in-flight requests finish. Waiting models are
    served oldest request first, and a model serves the requests that were
    waiting for it before it can be put to sleep again.

    Sleeping models keep some memory. They are stopped, least recently used
    first, when a model is short of free memory to be loaded or woken up.
    """

    def __init__(self, servers: list[ModelServer]):
        self.servers = servers
        self.by_name: dict[str, ModelServer] = {}
        for server in servers:
            for name in server.names:
                if self.by_name.setdefault(name, server) is not server:
                    raise ValueError(f"Model name {name!r} is configured twice")
        self._cond = asyncio.Condition()
        self._swapping = False
        self._tasks: set[asyncio.Task] = set()

    def _evictions(self, target: ModelServer) -> list[ModelServer]:
        """The awake models that must sleep for `target` to fit, least recently
        used first."""
        awake = sorted(
            (
                s
                for s in self.servers
                if s.state is ModelState.AWAKE
                and s is not target
                and s.overlaps(target)
            ),
            key=lambda s: s.last_used,
        )

        def over_budget(device: str | None) -> bool:
            used = sum(s.utilization or 1 for s in awake if s.uses(device))
            return used + (target.utilization or 1) > 1 + 1e-6

        # `None` stands for the devices that no model names.
        devices: set[str | None] = {None}
        devices.update(*(s.devices or () for s in (target, *awake)))
        evictions = []
        for server in list(awake):
            if any(
                over_budget(d) for d in devices if server.uses(d) and target.uses(d)
            ):
                awake.remove(server)
                evictions.append(server)
        return evictions

    def _must_yield(self, server: ModelServer) -> bool:
        """Whether a model that needs `server` evicted is waiting."""
        return any(
            other.queue
            and other.state is not ModelState.AWAKE
            and server in self._evictions(other)
            for other in self.servers
        )

    def _is_next(self, server: ModelServer) -> bool:
        """Whether no model competing with `server` has waited longer."""
        arrived = server.queue[0]
        return all(
            not other.queue
            or other.state is ModelState.AWAKE
            or other.queue[0] >= arrived
            for other in self.servers
            if other.overlaps(server)
        )

    def _start(self, target: ModelServer | None, evictions: list[ModelServer]) -> None:
        self._swapping = True
        for server in evictions:
            server.state = ModelState.SLEEPING
        if target is not None:
            target.state = ModelState.LOADING
        task = asyncio.create_task(self._swap(target, evictions))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _make_room(self, server: ModelServer, needs: dict[str, int]) -> bool:
        """Stop sleeping models, least recently used first, until `needs`
        bytes of memory are free for `server`. Returns whether they are."""
        sleeping = sorted(
            (
                s
                for s in self.servers
                if s.state is ModelState.SLEEPING and s is not server
            ),
            key=lambda s: s.last_used,
        )
        while True:
            memory = free_memory(server.devices)
            short = [k for k, n in needs.items() if k in memory and memory[k][0] < n]
            holders = (s for s in sleeping if HOST in short or any(map(s.uses, short)))
            if not short or (holder := next(holders, None)) is None:
                return not short
            logger.info(
                "Stopping %s to free memory for %s (short on: %s)",
                holder.names[0],
                server.names[0],
                ", ".join(k if k == HOST else f"device {k}" for k in short),
            )
            sleeping.remove(holder)
            await holder.stop()

    async def _sleep(self, server: ModelServer) -> None:
        before = free_memory(server.devices)
        await server.sleep()
        after = free_memory(server.devices)
        server.released = {
            k: after[k][0] - before[k][0]
            for k in before.keys() & after.keys()
            if k != HOST
        }

    async def _wake(self, server: ModelServer) -> None:
        """Wake `server` up after freeing the memory that its sleep released,
        or load it after freeing the host memory that its last load took and
        the share of each device that it sets."""
        if server.running:
            if await self._make_room(server, server.released):
                return await server.wake()
            logger.warning(
                "%s cannot get back the memory it released; loading it again",
                server.names[0],
            )
            await server.stop()
        needs = {HOST: server.load_host_memory}
        if server.utilization is not None:
            needs |= {
                k: int(server.utilization * total)
                for k, (_, total) in free_memory(server.devices).items()
                if k != HOST
            }
        if not await self._make_room(server, needs):
            logger.warning("%s may not fit in the free memory", server.names[0])
        before = free_memory(server.devices)[HOST][0]
        await server.wake()
        server.load_host_memory = before - free_memory(server.devices)[HOST][0]

    async def _swap(
        self, target: ModelServer | None, evictions: list[ModelServer]
    ) -> None:
        failure = None
        try:
            for server in evictions:
                await self._sleep(server)
            if target is not None:
                await self._wake(target)
        except Exception as e:
            logger.exception("Failed to swap models")
            failure = (time.monotonic(), e)
        async with self._cond:
            if target is not None:
                target.failure = failure
            self._swapping = False
            self._cond.notify_all()

    @contextlib.asynccontextmanager
    async def use(self, server: ModelServer) -> AsyncGenerator[None]:
        """Hold `server` awake for one request."""
        arrived = time.monotonic()
        async with self._cond:
            server.queue.append(arrived)
            try:
                while True:
                    for other in self.servers:
                        other.reap()
                    if server.failure is not None and server.failure[0] >= arrived:
                        raise server.failure[1]
                    if server.state is ModelState.AWAKE:
                        if server.owes(arrived) or not self._must_yield(server):
                            break
                    elif not self._swapping and self._is_next(server):
                        evictions = self._evictions(server)
                        if not any(s.busy for s in evictions):
                            self._start(server, evictions)
                    await self._cond.wait()
                server.in_flight += 1
            finally:
                server.queue.remove(arrived)
                self._cond.notify_all()
        try:
            yield
        finally:
            async with self._cond:
                server.in_flight -= 1
                server.last_used = time.monotonic()
                self._cond.notify_all()

    async def sleep_idle_models(self) -> None:
        while True:
            await asyncio.sleep(IDLE_CHECK_INTERVAL_S)
            async with self._cond:
                now = time.monotonic()
                idle = [
                    s
                    for s in self.servers
                    if s.state is ModelState.AWAKE
                    and s.config.idle_timeout is not None
                    and s.in_flight == 0
                    and not s.queue
                    and now - s.last_used >= s.config.idle_timeout
                ]
                if idle and not self._swapping:
                    self._start(None, idle)

    async def close(self) -> None:
        logger.info("Stopping the model servers")
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*(server.close() for server in self.servers))


def _dev_routes() -> list[Any]:
    """The routes that dev mode adds to a `vllm serve` child."""
    from vllm.entrypoints.rl.factories import register_rl_api_routers
    from vllm.entrypoints.serve import register_vllm_dev_api_routers

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    register_vllm_dev_api_routers(app)
    register_rl_api_routers(app)
    return app.routes


def _error(message: str, err_type: str, status: HTTPStatus) -> JSONResponse:
    error = create_error_response(message, err_type, status)
    return JSONResponse(error.model_dump(), status_code=status)


async def _requested_model(request: Request) -> str | None:
    """The `model` of a JSON or multipart (audio upload) request."""
    model = None
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        async with request.form() as form:
            model = form.get("model")
    else:
        with contextlib.suppress(ValueError):
            body = json.loads(await request.body())
            model = body.get("model") if isinstance(body, dict) else None
    return model if isinstance(model, str) else None


class _ForwardedResponse(StreamingResponse):
    """The response of a model server, which stays in use until the client
    has the response or is gone, also if that is before the body is read."""

    def __init__(
        self, stack: contextlib.AsyncExitStack, upstream: aiohttp.ClientResponse
    ):
        self._stack = stack
        super().__init__(
            upstream.content.iter_any(),
            status_code=upstream.status,
            headers={
                k: v
                for k, v in upstream.headers.items()
                if k.lower() not in _HOP_BY_HOP_HEADERS
            },
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._stack.aclose()


def build_swap_app(manager: SwapManager, api_keys: list[str]) -> FastAPI:
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    if api_keys:
        app.add_middleware(AuthenticationMiddleware, tokens=api_keys)
    blocked_routes = [] if envs.VLLM_SERVER_DEV_MODE else _dev_routes()

    @app.get("/health", include_in_schema=False)
    async def health() -> Response:
        return Response(status_code=HTTPStatus.OK)

    @app.get("/v1/models")
    async def models() -> JSONResponse:
        cards = [
            ModelCard(id=name, root=server.model)
            for name, server in manager.by_name.items()
        ]
        return JSONResponse(ModelList(data=cards).model_dump())

    @app.post("/{path:path}")
    async def proxy(request: Request, path: str) -> Response:
        # Only the path that the API key check and the routes above saw.
        path = "/" + path
        if path != posixpath.normpath("/" + path.lstrip("/")) or any(
            route.path_regex.match(path) for route in blocked_routes
        ):
            return Response(status_code=HTTPStatus.NOT_FOUND)
        body = await request.body()
        name = await _requested_model(request)
        server = manager.by_name.get(name) if name is not None else None
        if server is None:
            return _error(
                f"The model `{name}` does not exist.",
                "NotFoundError",
                HTTPStatus.NOT_FOUND,
            )

        headers = [
            (k, v) for k, v in request.headers.items() if k not in _HOP_BY_HOP_HEADERS
        ]
        stack = contextlib.AsyncExitStack()
        try:
            await stack.enter_async_context(manager.use(server))
            upstream = await stack.enter_async_context(
                server.session.post(
                    path, params=request.url.query, data=body, headers=headers
                )
            )
        except Exception:
            await stack.aclose()
            logger.exception("Failed to forward a request to %s", name)
            return _error(
                f"The model `{name}` is unavailable.",
                "ServiceUnavailableError",
                HTTPStatus.SERVICE_UNAVAILABLE,
            )

        return _ForwardedResponse(stack, upstream)

    return app


async def run_swap_supervisor(args: argparse.Namespace) -> None:
    with open(args.config) as f:
        config = SwapConfig.model_validate(yaml.safe_load(f))
    with tempfile.TemporaryDirectory(prefix="vllm-swap-") as runtime_dir:
        manager = SwapManager(
            [
                ModelServer(model, Path(runtime_dir), index)
                for index, model in enumerate(config.models)
            ]
        )
        api_keys = [key for key in (args.api_key or [envs.VLLM_API_KEY]) if key]
        server = NoSignalServer(
            uvicorn.Config(
                build_swap_app(manager, api_keys),
                host=args.host or "0.0.0.0",
                port=args.port,
                log_level=args.uvicorn_log_level,
            )
        )
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, server.request_exit)
        idle_task = asyncio.create_task(manager.sleep_idle_models())
        try:
            await server.serve()
        finally:
            idle_task.cancel()
            await manager.close()
