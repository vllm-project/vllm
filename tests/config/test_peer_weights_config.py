# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from vllm.config import LoadConfig, PeerWeightsConfig, VllmConfig
from vllm.config.peer_weights import parse_peer_addresses, resolve_token
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.kernels.linear.mxfp8.deep_gemm import (
    DeepGemmMxfp8BmmLinearKernel,
)
from vllm.model_executor.model_loader import (
    PeerWeightsModelLoader,
    get_model_loader_cls,
)
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_peer_weights_config_defaults_and_properties(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_WEIGHT_SEED_PORT", raising=False)
    monkeypatch.delenv("VLLM_WEIGHT_SEED_TOKEN", raising=False)
    cfg = PeerWeightsConfig()
    assert cfg.peers == []
    assert cfg.export is True
    assert cfg.transport == "auto"
    assert cfg.overlap is True
    assert cfg.slab is True
    assert cfg.compile_caches is False
    assert cfg.fallback is True
    assert cfg.timeout_s == 60.0
    assert cfg.rdma_gbps is None
    assert cfg.has_source is False
    assert cfg.effective_seed_port == 29700
    assert cfg.backends == ["vmm_fabric", "mooncake"]
    assert cfg.compile_factors() == {}
    assert resolve_token() == ""


def test_peer_weights_config_normalization_and_validation(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_WEIGHT_SEED_TOKEN", "env-secret")
    assert resolve_token() == "env-secret"

    cfg = PeerWeightsConfig(
        peers="10.0.0.1:29700, 10.0.0.2:29700, ",
        transport="mooncake",
        seed_port=30000,
    )
    assert cfg.peers == ["10.0.0.1:29700", "10.0.0.2:29700"]
    assert cfg.has_source is True
    assert cfg.effective_seed_port == 30000
    assert cfg.backends == ["mooncake"]

    empty_peers = PeerWeightsConfig(peers=None)
    assert empty_peers.peers == []
    assert empty_peers.has_source is False

    for bad_kwargs in (
        {"ranks_per_node": 0},
        {"seed_port": 0},
        {"seed_port": 70000},
        {"transport": "invalid"},
        {"timeout_s": 0.0},
        {"rdma_gbps": -5.0},
    ):
        with pytest.raises(ValidationError):
            PeerWeightsConfig(**bad_kwargs)


def test_parse_peer_addresses():
    assert parse_peer_addresses("10.0.0.1:29700, [::1]:29800") == [
        ("10.0.0.1", 29700),
        ("::1", 29800),
    ]
    assert parse_peer_addresses(["host-a:29700", ""]) == [("host-a", 29700)]
    with pytest.raises(ValueError, match="host:port"):
        parse_peer_addresses("no-port-here")


def test_cli_parsing_json_and_dot_notation():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    args_dot = parser.parse_args(
        [
            "--peer-weights-config.peers",
            "10.0.0.1:29700,10.0.0.2:29700",
            "--peer-weights-config.compile_caches",
            "true",
            "--peer-weights-config.overlap",
            "false",
            "--peer-weights-config.rdma_gbps",
            "12.5",
        ]
    )
    engine_args_dot = EngineArgs.from_cli_args(args_dot)
    assert isinstance(engine_args_dot.peer_weights_config, PeerWeightsConfig)
    assert engine_args_dot.peer_weights_config.peers == [
        "10.0.0.1:29700",
        "10.0.0.2:29700",
    ]
    assert engine_args_dot.peer_weights_config.compile_caches is True
    assert engine_args_dot.peer_weights_config.overlap is False
    assert engine_args_dot.peer_weights_config.rdma_gbps == 12.5

    args_json = parser.parse_args(
        [
            "--peer-weights-config",
            '{"peers": ["10.0.0.3:29700"], "transport": "mooncake"}',
        ]
    )
    engine_args_json = EngineArgs.from_cli_args(args_json)
    assert isinstance(engine_args_json.peer_weights_config, PeerWeightsConfig)
    assert engine_args_json.peer_weights_config.peers == ["10.0.0.3:29700"]
    assert engine_args_json.peer_weights_config.transport == "mooncake"

    # Dict coercion in EngineArgs.__post_init__
    engine_args_dict = EngineArgs(
        peer_weights_config={"peers": ["10.0.0.9:29700"], "export": False}
    )
    assert isinstance(engine_args_dict.peer_weights_config, PeerWeightsConfig)
    assert engine_args_dict.peer_weights_config.peers == ["10.0.0.9:29700"]
    assert engine_args_dict.peer_weights_config.export is False


def test_vllm_config_normalizes_peer_weights_config(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_WEIGHT_SEED_PORT", "31000")

    cfg_peers = VllmConfig(
        peer_weights_config=PeerWeightsConfig(peers=["10.0.0.1:29700"])
    )
    assert cfg_peers.load_config.load_format == "peer_weights"
    assert cfg_peers.peer_weights_config is not None
    assert cfg_peers.peer_weights_config.seed_port == 31000

    # Explicit non-auto load_format and explicit seed_port are preserved.
    cfg_explicit = VllmConfig(
        load_config=LoadConfig(load_format="dummy"),
        peer_weights_config=PeerWeightsConfig(
            peers=["10.0.0.1:29700"], seed_port=32000
        ),
    )
    assert cfg_explicit.load_config.load_format == "dummy"
    assert cfg_explicit.peer_weights_config is not None
    assert cfg_explicit.peer_weights_config.seed_port == 32000

    # Export-only config (no peers) keeps load_format="auto".
    cfg_export_only = VllmConfig(peer_weights_config=PeerWeightsConfig(export=True))
    assert cfg_export_only.load_config.load_format == "auto"
    assert cfg_export_only.peer_weights_config is not None
    assert cfg_export_only.peer_weights_config.seed_port == 31000


def test_get_draft_load_config_routes_peer_weights_for_any_spec_method():
    assert (
        get_model_loader_cls(LoadConfig(load_format="peer_weights"))
        is PeerWeightsModelLoader
    )
    assert DeepGemmMxfp8BmmLinearKernel.supports_pre_processed_weights is True

    vllm_cfg = SimpleNamespace(
        load_config=LoadConfig(load_format="peer_weights"),
        speculative_config=SimpleNamespace(
            draft_load_config=None,
            method="ngram",
        ),
    )
    draft_cfg = get_draft_load_config(vllm_cfg)
    assert draft_cfg.load_format == "peer_weights"
    assert draft_cfg.model_loader_extra_config == {"is_draft": True}


def test_eplb_state_hold_and_weights_version(monkeypatch: pytest.MonkeyPatch):
    @dataclass
    class _FakeModelState:
        rebalanced: bool = False
        expert_load_pass: MagicMock = field(default_factory=MagicMock)

    fake_model_state = _FakeModelState()
    state = EplbState.__new__(EplbState)
    state.model_states = {"m": cast(Any, fake_model_state)}
    state.rearrangement_hold = None
    state.weights_epoch = 0
    state._rearranging = False
    state.is_async = False
    state.expert_rearrangement_step = 0
    state.expert_rearrangement_step_interval = 1
    state.expert_load_window_step = 0
    state.expert_load_window_size = 10
    monkeypatch.setattr(state, "_update_layer_should_record", MagicMock())

    fake_ep_group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0),
        cpu_all_reduce_=lambda t: t,
    )
    monkeypatch.setattr(
        "vllm.distributed.eplb.eplb_state.get_ep_group", lambda: fake_ep_group
    )

    assert state.weights_version() == (0, False)

    # Hold defers rearrangement without incrementing weights_epoch.
    rearranged: list[tuple[int, bool]] = []

    def record_rearrange() -> None:
        rearranged.append(state.weights_version())

    monkeypatch.setattr(state, "rearrange", record_rearrange)
    state.rearrangement_hold = lambda: True
    state.step(is_dummy=True, is_profile=False)
    assert rearranged == []
    assert state.weights_version() == (0, False)
    assert state.expert_rearrangement_step == 1

    # Releasing hold lets rearrange() run, marking _rearranging=True & epoch=1 inside.
    state.rearrangement_hold = lambda: False
    state.step(is_dummy=True, is_profile=False)
    assert rearranged == [(1, True)]
    assert state.weights_version() == (1, False)

    # Async rebalanced flag reports moving=True.
    fake_model_state.rebalanced = True
    assert state.weights_version() == (1, True)
    fake_model_state.rebalanced = False

    # Exception inside rearrange() still clears _rearranging in finally.
    def boom() -> None:
        assert state.weights_version() == (2, True)
        raise RuntimeError("boom")

    monkeypatch.setattr(state, "rearrange", boom)
    with pytest.raises(RuntimeError, match="boom"):
        state.step(is_dummy=True, is_profile=False)
    assert state.weights_version() == (2, False)
    assert sys.modules["vllm.distributed.eplb.eplb_state"] is not None
