# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
from pydantic import ValidationError

from vllm.config import LoadConfig, SpeculativeConfig, VllmConfig, WeightSharingConfig
from vllm.config.weight_sharing import parse_peer_addresses
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader import WeightSharingLoader, get_model_loader_cls
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_weight_sharing_config_and_cli(tmp_path: Path):
    default_config = WeightSharingConfig()
    assert default_config.export and default_config.fallback
    assert not default_config.peers and default_config.ranks_per_node is None
    assert default_config.port == 29700 and not default_config.compile_factors()
    assert default_config.resolve_token() == ""

    token_file = tmp_path / "token"
    token_file.write_text("  file-secret\n", encoding="utf-8")
    assert WeightSharingConfig(token_file=str(token_file)).resolve_token() == (
        "file-secret"
    )
    inline_config = WeightSharingConfig(token="secret123")
    assert inline_config.resolve_token() == "secret123"
    assert "secret123" not in repr(inline_config) + repr(
        VllmConfig(weight_sharing_config=inline_config)
    )
    with pytest.raises(ValidationError, match="at most one"):
        WeightSharingConfig(token="a", token_file=str(token_file))

    assert WeightSharingConfig(peers="a:1, b:2, ").peers == ["a:1", "b:2"]
    assert WeightSharingConfig(peers=None).peers == []
    for bad in [{"ranks_per_node": 0}, {"port": 0}, {"peers": ["x"]}]:
        with pytest.raises(ValidationError):
            WeightSharingConfig(**bad)

    assert parse_peer_addresses("a:1, [::1]:2") == [("a", 1), ("::1", 2)]
    for bad_address in ("no-port", "::1:29700", "[]:29700", "host:0", "host:65536"):
        with pytest.raises(ValueError):
            parse_peer_addresses(bad_address)

    multi_node_config = WeightSharingConfig(peers=["n0:10", "n1:20"], ranks_per_node=4)
    resolved = [
        WeightSharingLoader._peer_address(rank, multi_node_config)
        for rank in (0, 3, 4, 7)
    ]
    assert resolved == [("n0", 10), ("n0", 13), ("n1", 20), ("n1", 23)]
    with pytest.raises(ValueError, match="No static peer address"):
        WeightSharingLoader._peer_address(8, multi_node_config)

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    flag = "--weight-sharing-config"
    dot_args = [
        f"{flag}.peers=a:1",
        f"{flag}.port=29800",
        f"{flag}.token_file={token_file}",
        f"{flag}.fallback=false",
    ]
    dot_engine_args = EngineArgs.from_cli_args(parser.parse_args(dot_args))
    dot_config = dot_engine_args.weight_sharing_config
    assert dot_config is not None and dot_config.port == 29800
    assert dot_config.resolve_token() == "file-secret"
    assert (
        VllmConfig(
            load_config=dot_engine_args.create_load_config(),
            weight_sharing_config=dot_config,
        ).load_config.load_format
        == "weight_sharing"
    )

    json_engine_args = EngineArgs.from_cli_args(
        parser.parse_args([flag, '{"peers": ["a:1"], "token": "j"}'])
    )
    assert (
        json_engine_args.weight_sharing_config is not None
        and json_engine_args.weight_sharing_config.resolve_token() == "j"
    )
    dict_engine_args = EngineArgs(weight_sharing_config={"peers": ["a:1"]})
    assert isinstance(dict_engine_args.weight_sharing_config, WeightSharingConfig)
    assert (
        VllmConfig(
            weight_sharing_config=dict_engine_args.weight_sharing_config
        ).load_config.load_format
        == "weight_sharing"
    )

    peer_config = WeightSharingConfig(peers=["a:1"])
    assert (
        VllmConfig(
            load_config=LoadConfig("dummy"), weight_sharing_config=peer_config
        ).load_config.load_format
        == "dummy"
    )
    assert (
        VllmConfig(weight_sharing_config=WeightSharingConfig()).load_config.load_format
        == "auto"
    )
    assert get_model_loader_cls(LoadConfig("weight_sharing")) is WeightSharingLoader

    speculative_config = SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    vllm_config = VllmConfig(
        weight_sharing_config=peer_config, speculative_config=speculative_config
    )
    assert vllm_config.load_config.load_format == "weight_sharing"
    draft_config = get_draft_load_config(vllm_config)
    assert draft_config.load_format == "auto"
