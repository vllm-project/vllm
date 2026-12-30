# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
from pydantic import ValidationError

from vllm.config import LoadConfig, ModelShareConfig, SpeculativeConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_model_share_config_tokens_and_peers(tmp_path: Path):
    token_file = tmp_path / "token"
    token_file.write_text("  file-secret\n", encoding="utf-8")
    assert ModelShareConfig(token_file=str(token_file)).resolve_token() == (
        "file-secret"
    )

    inline_config = ModelShareConfig(token="secret123")
    assert inline_config.resolve_token() == "secret123"
    assert "secret123" not in repr(inline_config) + repr(
        VllmConfig(model_share_config=inline_config)
    )
    with pytest.raises(ValidationError, match="at most one"):
        ModelShareConfig(token="a", token_file=str(token_file))

    assert ModelShareConfig(peers="a:1, [::1]:2, ").peers == ["a:1", "[::1]:2"]
    assert ModelShareConfig(warmup_cache_stores="mooncake, ").warmup_cache_stores == [
        "mooncake"
    ]
    with pytest.raises(ValidationError):
        ModelShareConfig(warmup_cache_stores=["bogus"])
    bad_peers = ("no-port", "[::1]", "::1:29700", "[]:29700", "host:0", "host:65536")
    for bad_peer in bad_peers:
        with pytest.raises(ValidationError):
            ModelShareConfig(peers=[bad_peer])


def test_model_share_config_addresses():
    cfg = ModelShareConfig(peers=["n0:10", "n1:20"], ranks_per_node=4)
    assert [cfg.peer_address(r) for r in (0, 3, 4, 7)] == [
        ("n0", 10),
        ("n0", 13),
        ("n1", 20),
        ("n1", 23),
    ]
    assert cfg.listen_address(5, device_index=3) == ("0.0.0.0", 29701)
    assert ModelShareConfig().listen_address(5, device_index=3) == ("0.0.0.0", 29703)
    with pytest.raises(ValueError, match="No static peer address"):
        cfg.peer_address(8)


def test_model_share_vllm_config_and_cli(tmp_path: Path):
    token_file = tmp_path / "token"
    token_file.write_text("file-secret\n", encoding="utf-8")

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    flag = "--model-share-config"
    cli_args = [
        f"{flag}.peers=a:1",
        f"{flag}.port=29800",
        f"{flag}.token_file={token_file}",
        f"{flag}.fallback=false",
        f"{flag}.warmup_cache_stores=mooncake",
    ]
    engine_args = EngineArgs.from_cli_args(parser.parse_args(cli_args))
    cfg = engine_args.model_share_config
    assert (
        cfg is not None
        and cfg.port == 29800
        and not cfg.fallback
        and cfg.warmup_cache_stores == ["mooncake"]
    )
    assert ModelShareConfig().warmup_cache_stores == []
    assert cfg.resolve_token() == "file-secret"
    vllm_cfg = VllmConfig(
        load_config=engine_args.create_load_config(), model_share_config=cfg
    )
    assert vllm_cfg.load_config.load_format == "model_share"

    assert isinstance(
        EngineArgs(model_share_config={"peers": ["a:1"]}).model_share_config,
        ModelShareConfig,
    )
    peer_cfg = ModelShareConfig(peers=["a:1"])
    dummy_cfg = VllmConfig(load_config=LoadConfig("dummy"), model_share_config=peer_cfg)
    assert dummy_cfg.load_config.load_format == "dummy"
    assert VllmConfig(
        model_share_config=ModelShareConfig()
    ).load_config.load_format == ("auto")

    spec_cfg = SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    draft_vllm_cfg = VllmConfig(
        model_share_config=peer_cfg, speculative_config=spec_cfg
    )
    assert get_draft_load_config(draft_vllm_cfg).load_format == "auto"
