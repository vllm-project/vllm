# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup metadata for the Python frontend. Audiences do not grant access."""

from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum

from fastapi import APIRouter, FastAPI
from starlette.routing import BaseRoute


class RouteAudience(StrEnum):
    PUBLIC = "public"  # Client inference, model discovery and API documentation
    HEALTH = "health"  # Liveness, readiness and version probes
    SERVICE = "service"  # Monitoring and disaggregated serving
    OPERATOR = "operator"  # Instance-wide operator and trainer controls
    DEV = "dev"  # Development and debugging tools

    def mark(self, route: BaseRoute) -> None:
        # Nested routers can declare a more specific audience.
        vars(route).setdefault("vllm_audience", self)

    @contextmanager
    def register(self, app: FastAPI) -> Generator[None, None, None]:
        """Label routes appended by a router, including mounts and WebSockets."""
        start = len(app.routes)
        yield
        for route in app.routes[start:]:
            self.mark(route)

    def include_router(self, app: FastAPI, router: APIRouter) -> None:
        with self.register(app):
            app.include_router(router)


def get_route_audience(route: BaseRoute) -> RouteAudience:
    audience = getattr(route, "vllm_audience", None)
    if not isinstance(audience, RouteAudience):
        raise ValueError(f"Missing or invalid route audience for {route!r}")
    return audience


def validate_route_audiences(app: FastAPI) -> None:
    """Check the final route table, including endpoint plugin overrides."""
    for route in app.routes:
        get_route_audience(route)
