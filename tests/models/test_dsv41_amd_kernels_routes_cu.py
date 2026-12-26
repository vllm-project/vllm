# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check of the temporary amd_kernels route guard below 256 CUs.

The guarded routes need up to 256 resident workgroups; turn only them off on a
GPU with fewer than 256 CUs. _cu_count is replaced so no GPU is needed."""

from vllm.model_executor import amd_kernels_routes as routes

WAIT_ROUTES = (
    "markov",
    "mhc_seam",
    "fused_ep8",
    "wq_b",
    "dense_gemm",
    "wo_b",
    "main_proj",
)


def _resolved(monkeypatch, cus: int) -> frozenset[str]:
    monkeypatch.setattr(routes, "_cu_count", lambda: cus)
    item = routes.AmdKernelsRoutes("cu_route_check", (*WAIT_ROUTES, "safe"))
    return item.resolve(True, (), True)


def test_mi350p_128_cu_turns_wait_routes_off(monkeypatch):
    assert _resolved(monkeypatch, 128) == frozenset({"safe"})


def test_255_cu_turns_wait_routes_off(monkeypatch):
    assert _resolved(monkeypatch, 255) == frozenset({"safe"})


def test_256_cu_keeps_all_routes(monkeypatch):
    assert _resolved(monkeypatch, 256) == frozenset((*WAIT_ROUTES, "safe"))


def test_mi300x_304_cu_keeps_all_routes(monkeypatch):
    assert _resolved(monkeypatch, 304) == frozenset((*WAIT_ROUTES, "safe"))
