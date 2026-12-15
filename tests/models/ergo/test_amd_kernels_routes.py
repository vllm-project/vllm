# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's amd_kernels routes: the host-side decisions, no GPU or `amd_kernels`
needed. Which routes a config turns on (a route is off with its prerequisite)
and which step sizes the boundary routes take; both must agree on every TP
rank."""

import pytest

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import AmdKernelsConfig
from vllm.model_executor import amd_kernels_routes
from vllm.models.ergo.amd import akr_attention, akr_glue, akr_spec
from vllm.models.ergo.amd.ops import moe as ops_moe

ALL_ROUTES = (akr_attention.ROUTES, akr_glue.ROUTES, akr_spec.ROUTES, ops_moe.ROUTES)


@pytest.fixture
def resolve(monkeypatch):
    """Resolve every Ergo route group from a config, as model build does."""
    monkeypatch.setattr(amd_kernels_routes, "available", lambda: True)

    def resolve_(**akr) -> set[str]:
        cfg = VllmConfig(
            kernel_config=KernelConfig(amd_kernels=AmdKernelsConfig(**akr))
        )
        on = set()
        with set_current_vllm_config(cfg):
            for routes in ALL_ROUTES:
                routes.reset()
                on |= {r for r in routes.names if routes.on(r)}
        return on

    yield resolve_
    for routes in ALL_ROUTES:
        routes.reset()


def test_route_switches(resolve):
    every = {r for routes in ALL_ROUTES for r in routes.names}
    assert resolve() == every
    assert resolve(enabled=False) == set()
    # a route is off with its prerequisite
    assert resolve(disabled_routes=["moe_experts"]) == every - {
        "moe_experts",
        "moe_router",
        "shared_overlap",
    }
    assert resolve(disabled_routes=["ergo_verify_sampler"]) == every - {
        "ergo_verify_sampler",
        "ergo_draft_markov_sharded",
    }


def test_failed_route_takes_its_dependents_out(resolve):
    resolve()
    ops_moe.ROUTES.fail("moe_experts", "test")
    akr_spec.ROUTES.fail("ergo_verify_sampler", "test")
    assert not ops_moe.ROUTES.on("moe_router")
    assert not ops_moe.ROUTES.on("shared_overlap")
    assert ops_moe.ROUTES.on("shared_ffn")
    assert not akr_spec.ROUTES.on("ergo_draft_markov_sharded")
    assert akr_spec.ROUTES.on("ergo_draft_markov")


def test_boundary_rows_without_mono():
    """Without VLLM_ERGO_AKR_MONO_ROWS the boundary routes take decode steps of
    every size up to their measured tables."""
    assert akr_glue.MIN_ROWS == 0
    assert all(akr_glue.step_rows(m) for m in (1, 16, 17, 288, 16384))
    assert not akr_glue.step_rows(16385)
    # without a shared-expert term only where the fused call measured faster
    assert [akr_glue.step_rows(m, shared=False) for m in (3, 4, 112, 113)] == [
        False,
        True,
        True,
        False,
    ]
    assert [akr_glue.step_rows(m, shared=False) for m in (4095, 4096, 16385)] == [
        False,
        True,
        False,
    ]


def test_mono_rows_refused_with_monokernel(monkeypatch):
    """`VLLM_ERGO_AKR_MONO_ROWS` with `--monokernel` is refused at model build:
    the mono runs its steps' attention through the routes."""
    from vllm.models.ergo.amd import model as ergo_model

    monkeypatch.setattr(ergo_model, "MIN_ROWS", 16)
    monkeypatch.setattr(ergo_model, "check_package", lambda: None)
    cfg = VllmConfig(kernel_config=KernelConfig(monokernel=True))
    with pytest.raises(ValueError, match="VLLM_ERGO_AKR_MONO_ROWS"):
        ergo_model.ErgoModel(vllm_config=cfg)
