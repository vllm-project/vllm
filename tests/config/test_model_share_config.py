# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
from pydantic import ValidationError

from vllm.config import LoadConfig, ModelShareConfig, SpeculativeConfig, VllmConfig
from vllm.config.model_share import parse_peer_addresses
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader import ModelShareLoader, get_model_loader_cls
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_model_share_config_and_cli(tmp_path: Path):
    default_config = ModelShareConfig()
    assert default_config.export and default_config.fallback
    assert not default_config.peers and default_config.ranks_per_node is None
    assert default_config.port == 29700 and not default_config.compile_factors()
    assert default_config.resolve_token() == ""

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

    assert ModelShareConfig(peers="a:1, b:2, ").peers == ["a:1", "b:2"]
    assert ModelShareConfig(peers=None).peers == []
    for bad in [{"ranks_per_node": 0}, {"port": 0}, {"peers": ["x"]}]:
        with pytest.raises(ValidationError):
            ModelShareConfig(**bad)

    assert parse_peer_addresses("a:1, [::1]:2") == [("a", 1), ("::1", 2)]
    for bad_address in ("no-port", "::1:29700", "[]:29700", "host:0", "host:65536"):
        with pytest.raises(ValueError):
            parse_peer_addresses(bad_address)

    multi_node_config = ModelShareConfig(peers=["n0:10", "n1:20"], ranks_per_node=4)
    resolved = [multi_node_config.peer_address(rank) for rank in (0, 3, 4, 7)]
    assert resolved == [("n0", 10), ("n0", 13), ("n1", 20), ("n1", 23)]
    assert multi_node_config.listen_address(5, device_index=1) == ("0.0.0.0", 29701)
    with pytest.raises(ValueError, match="No static peer address"):
        multi_node_config.peer_address(8)

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    flag = "--model-share-config"
    dot_args = [
        f"{flag}.peers=a:1",
        f"{flag}.port=29800",
        f"{flag}.token_file={token_file}",
        f"{flag}.fallback=false",
    ]
    dot_engine_args = EngineArgs.from_cli_args(parser.parse_args(dot_args))
    dot_config = dot_engine_args.model_share_config
    assert dot_config is not None and dot_config.port == 29800
    assert dot_config.resolve_token() == "file-secret"
    assert (
        VllmConfig(
            load_config=dot_engine_args.create_load_config(),
            model_share_config=dot_config,
        ).load_config.load_format
        == "model_share"
    )

    json_engine_args = EngineArgs.from_cli_args(
        parser.parse_args([flag, '{"peers": ["a:1"], "token": "j"}'])
    )
    assert (
        json_engine_args.model_share_config is not None
        and json_engine_args.model_share_config.resolve_token() == "j"
    )
    dict_engine_args = EngineArgs(model_share_config={"peers": ["a:1"]})
    assert isinstance(dict_engine_args.model_share_config, ModelShareConfig)
    assert (
        VllmConfig(
            model_share_config=dict_engine_args.model_share_config
        ).load_config.load_format
        == "model_share"
    )

    peer_config = ModelShareConfig(peers=["a:1"])
    assert (
        VllmConfig(
            load_config=LoadConfig("dummy"), model_share_config=peer_config
        ).load_config.load_format
        == "dummy"
    )
    assert (
        VllmConfig(model_share_config=ModelShareConfig()).load_config.load_format
        == "auto"
    )
    assert get_model_loader_cls(LoadConfig("model_share")) is ModelShareLoader

    speculative_config = SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    vllm_config = VllmConfig(
        model_share_config=peer_config, speculative_config=speculative_config
    )
    assert vllm_config.load_config.load_format == "model_share"
    draft_config = get_draft_load_config(vllm_config)
    assert draft_config.load_format == "auto"
