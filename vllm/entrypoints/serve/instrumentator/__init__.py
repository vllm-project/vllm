# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import FastAPI

from vllm.entrypoints.launchers.api_server.route_audience import RouteAudience


def register_instrumentator_api_routers(app: FastAPI):
    from .basic import kv_events_router, load_router, version_router

    RouteAudience.SERVICE.include_router(app, load_router)
    RouteAudience.HEALTH.include_router(app, version_router)
    RouteAudience.SERVICE.include_router(app, kv_events_router)

    from .health import router as health_router

    RouteAudience.HEALTH.include_router(app, health_router)

    from .metrics import attach_router as metrics_attach_router

    with RouteAudience.SERVICE.register(app):
        metrics_attach_router(app)

    from .offline_docs import attach_router as offline_docs_attach_router

    with RouteAudience.PUBLIC.register(app):
        offline_docs_attach_router(app)
