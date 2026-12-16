# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worked example `vllm.endpoint_plugins` entry point.

Reports scheduler config via `collective_rpc`. Demonstrates the full
contract: `attach_router` registers the route at Phase A (`build_app`) and
`init_state` stashes the `EngineClient` the route handler needs at Phase B
(`init_app_state`).

`required_tasks` is `None`, so this plugin is also eligible on the CPU only
render server which has no `EngineClient`. `init_state` is called with
`engine_client=None` in that case and the route handler returns 503 rather
than reaching for a client that doesn't exist.

It also implements the optional `start`/`stop` capabilities and records each
call in `events`, so tests can check their order.
"""

from fastapi import FastAPI, HTTPException, Request

from vllm.entrypoints.launchers.api_server.route_audience import RouteAudience


class DummyAdminEndpointPlugin:
    route_audience = RouteAudience.OPERATOR
    name = "dummy_admin_endpoint_plugin"
    required_tasks: tuple[str, ...] | None = None

    def __init__(self, events: list[str] | None = None) -> None:
        self.events = [] if events is None else events

    def attach_router(self, app: FastAPI) -> None:
        @app.get("/v1/admin/scheduler_config")
        async def scheduler_config(raw_request: Request):
            engine_client = raw_request.app.state.dummy_engine_client
            if engine_client is None:
                raise HTTPException(
                    status_code=503,
                    detail="scheduler_config requires an engine, which this "
                    "server does not have",
                )
            results = await engine_client.collective_rpc("get_scheduler_config")
            return {"scheduler_config": results}

    async def init_state(self, engine_client, state, args) -> None:
        state.dummy_engine_client = engine_client

    async def start(self, state) -> None:
        self.events.append(f"start:{self.name}")

    async def stop(self, state) -> None:
        self.events.append(f"stop:{self.name}")
