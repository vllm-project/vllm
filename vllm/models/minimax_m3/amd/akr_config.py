# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which MiniMax-M3.1 routes run amd_kernels (`kernel_config.amd_kernels`): all by
default on ROCm gfx950 with the package installed."""

from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes

ROUTES: tuple[str, ...] = (
    "gemm",
    "moe",
    "qkv",
    "attention",
    "indexer",
    "norm",
)
# prerequisites, each listed before the routes that need it
_NEEDS = {
    "indexer": ("attention",),
    "norm": ("gemm", "moe"),
}

_ROUTES = AmdKernelsRoutes("minimax_m3", ROUTES, needs=_NEEDS)


def routes() -> frozenset[str]:
    """The routes on in this process, read from the current vLLM config at the first
    call under one (model build) and kept."""
    return _ROUTES.routes()


def on(route: str) -> bool:
    """Whether `route` (one of `ROUTES`) runs amd_kernels."""
    return _ROUTES.on(route)


def fail(route: str, reason: str) -> None:
    """Take `route` out for the rest of the process, at model build."""
    _ROUTES.fail(route, reason)
