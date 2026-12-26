# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fault-tolerance timeout warning."""

import dataclasses
import logging

import pytest
from fastapi import FastAPI

from vllm.config.fault_tolerance import FaultToleranceConfig, warn_ft_config_conflicts
from vllm.config.parallel import EPLBConfig, ParallelConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.launchers.api_server.routers import register_api_routers
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

RECOVERY = "engine_recovery_timeout_sec"
RPC = "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"


def _warnings(caplog_vllm, **overrides) -> list[str]:
    params = {
        "enable_fault_tolerance": True,
        "all2all_backend": "nixl_ep",
        "data_parallel_size": 4,
        "distributed_executor_backend": "mp",
        "cpu_distributed_timeout_seconds": 30,
        "fault_tolerance_config": FaultToleranceConfig(),
    }
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        warn_ft_config_conflicts(ParallelConfig(**{**params, **overrides}))
    return [
        r.getMessage()
        for r in caplog_vllm.records
        if r.getMessage().startswith("Fault tolerance")
    ]


@pytest.mark.parametrize(
    ("overrides", "rpc", "expected"),
    [
        ({}, 60, []),
        ({"enable_fault_tolerance": False}, 300, []),
        ({"cpu_distributed_timeout_seconds": None}, 60, [RECOVERY, RPC]),
        ({"all2all_backend": "deepep_low_latency"}, 60, [RECOVERY, RPC]),
        ({"all2all_backend": "deepep_v2"}, 60, [RPC]),
        ({"all2all_backend": "deepep_v2", "all2all_timeout_seconds": 5}, 60, []),
        ({"all2all_timeout_seconds": 5}, 60, []),
        ({"all2all_timeout_seconds": 60}, 60, [RPC]),
        ({"all2all_timeout_seconds": 200}, 60, [RECOVERY, RPC]),
        ({}, 300, [RECOVERY]),
        ({"distributed_executor_backend": "uni", "data_parallel_size": 1}, 300, []),
    ],
)
def test_ft_timeout_warnings(monkeypatch, caplog_vllm, overrides, rpc, expected):
    monkeypatch.setenv(RPC, str(rpc))
    messages = _warnings(caplog_vllm, **overrides)
    reported = [m.split(" not shorter than ")[1].split("=")[0] for m in messages]
    assert reported == expected


def test_ft_kernel_timeout_defaults():
    from vllm.config.fault_tolerance import _FT_KERNEL_TIMEOUT_SEC

    assert _FT_KERNEL_TIMEOUT_SEC == {
        "deepep_low_latency": 130,
        "deepep_v2": 100,
        "nixl_ep": 30,
        "flashinfer_nvlink_one_sided": 300,
    }


@pytest.mark.parametrize(
    ("communicator", "warned"),
    [("torch_nccl", True), ("pynccl", False), ("nixl", False), ("torch_gloo", False)],
)
def test_nccl_eplb_communicator_warns(monkeypatch, caplog_vllm, communicator, warned):
    monkeypatch.setenv(RPC, "60")
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    messages = _warnings(
        caplog_vllm,
        enable_eplb=True,
        enable_expert_parallel=True,
        eplb_config=EPLBConfig(communicator=communicator, use_async=False),
    )
    assert any("NCCL watchdog" in m for m in messages) is warned
    if warned:
        assert any("'nixl' or 'torch_gloo'" in m for m in messages)


def test_elastic_ep_promotes_torch_nccl(monkeypatch, caplog_vllm):
    monkeypatch.setenv(RPC, "60")
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    messages = _warnings(
        caplog_vllm,
        enable_eplb=True,
        enable_expert_parallel=True,
        enable_elastic_ep=True,
        eplb_config=EPLBConfig(communicator="torch_nccl", use_async=False),
    )
    assert not any("NCCL watchdog" in m for m in messages)


@pytest.mark.parametrize(
    ("cli_args", "expected_policy"),
    [
        (
            [
                "--fault-tolerance-config",
                '{"request_failure_policy": "recompute"}',
            ],
            "recompute",
        ),
        (["--fault-tolerance-config", "{}"], "fail"),
        (
            ["--fault-tolerance-config.request_failure_policy", "recompute"],
            "recompute",
        ),
    ],
)
def test_fault_tolerance_config_cli_auto_enables(
    caplog_vllm, cli_args: list[str], expected_policy: str
):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    ns = parser.parse_args(cli_args)
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        engine_args = EngineArgs.from_cli_args(ns)

    assert engine_args.enable_fault_tolerance is True
    assert isinstance(engine_args.fault_tolerance_config, FaultToleranceConfig)
    assert (
        engine_args.fault_tolerance_config.request_failure_policy == expected_policy
    )
    assert any(
        "--fault-tolerance-config was passed" in r.getMessage()
        for r in caplog_vllm.records
    )


def test_fault_tolerance_config_omitted_stays_disabled(caplog_vllm):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    ns = parser.parse_args([])
    assert ns.fault_tolerance_config is None
    assert ns.enable_fault_tolerance is False

    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        engine_args = EngineArgs.from_cli_args(ns)

    assert engine_args.enable_fault_tolerance is False
    assert engine_args.fault_tolerance_config is None
    assert not any(
        "--fault-tolerance-config was passed" in r.getMessage()
        for r in caplog_vllm.records
    )
    assert dataclasses.replace(engine_args, max_num_seqs=16).enable_fault_tolerance is (
        False
    )


def test_fault_tolerance_config_with_explicit_enable_does_not_warn(caplog_vllm):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    ns = parser.parse_args(
        [
            "--enable-fault-tolerance",
            "--fault-tolerance-config",
            '{"request_failure_policy": "recompute"}',
        ]
    )
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        engine_args = EngineArgs.from_cli_args(ns)

    assert engine_args.enable_fault_tolerance is True
    assert not any(
        "--fault-tolerance-config was passed" in r.getMessage()
        for r in caplog_vllm.records
    )


def test_fault_tolerance_config_dict_auto_enables(caplog_vllm):
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        engine_args = EngineArgs(
            fault_tolerance_config={"request_failure_policy": "recompute"}
        )

    assert engine_args.enable_fault_tolerance is True
    assert engine_args.fault_tolerance_config == FaultToleranceConfig(
        request_failure_policy="recompute"
    )
    assert any(
        "--fault-tolerance-config was passed" in r.getMessage()
        for r in caplog_vllm.records
    )


@pytest.mark.parametrize(
    ("cli_args", "expected_registered"),
    [
        ([], False),
        (["--enable-fault-tolerance"], True),
        (
            [
                "--fault-tolerance-config",
                '{"request_failure_policy": "recompute"}',
            ],
            True,
        ),
    ],
)
def test_register_api_routers_enables_fault_tolerance_from_config(
    cli_args: list[str], expected_registered: bool
):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    ns = parser.parse_args(cli_args)
    app = FastAPI()
    app.state.args = ns
    register_api_routers(ns, app, ("generate",))

    paths = {route.path for route in app.routes}
    assert ("/v1/fault_tolerance/status" in paths) is expected_registered
    assert ("/v1/fault_tolerance/apply" in paths) is expected_registered
