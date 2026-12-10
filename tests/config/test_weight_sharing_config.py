# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
from pydantic import ValidationError

from vllm.config import LoadConfig, SpeculativeConfig, VllmConfig, WeightSharingConfig
from vllm.config.load import parse_peer_addresses
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader import WeightSharingLoader, get_model_loader_cls
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_weight_sharing_config_and_cli(tmp_path: Path):
    default_cfg = WeightSharingConfig()
    assert default_cfg.export and default_cfg.fallback
    assert not default_cfg.peers and default_cfg.ranks_per_node is None
    assert default_cfg.port == 29700 and not default_cfg.compile_factors()
    assert default_cfg.resolve_token() == ""

    token_file = tmp_path / "tok"
    token_file.write_text("  file-secret\n", encoding="utf-8")
    assert WeightSharingConfig(token_file=str(token_file)).resolve_token() == (
        "file-secret"
    )
    inline_cfg = WeightSharingConfig(token="secret123")
    assert inline_cfg.resolve_token() == "secret123"
    assert "secret123" not in repr(inline_cfg) + repr(
        LoadConfig(weight_sharing_config=inline_cfg)
    )
    with pytest.raises(ValidationError, match="at most one"):
        WeightSharingConfig(token="a", token_file=str(token_file))

    assert WeightSharingConfig(peers="a:1, b:2, ").peers == ["a:1", "b:2"]
    assert WeightSharingConfig(peers=None).peers == []
    for bad in [{"ranks_per_node": 0}, {"port": 0}, {"peers": ["x"]}]:
        with pytest.raises(ValidationError):
            WeightSharingConfig(**bad)

    assert parse_peer_addresses("a:1, [::1]:2") == [("a", 1), ("::1", 2)]
    for bad_addr in ("no-port", "::1:29700", "[]:29700", "host:0", "host:65536"):
        with pytest.raises(ValueError):
            parse_peer_addresses(bad_addr)

    multi_node_cfg = WeightSharingConfig(peers=["n0:10", "n1:20"], ranks_per_node=4)
    loader = WeightSharingLoader(LoadConfig(weight_sharing_config=multi_node_cfg))
    resolved = [loader._peer_address(rank) for rank in (0, 3, 4, 7)]
    assert resolved == [("n0", 10), ("n0", 13), ("n1", 20), ("n1", 23)]
    with pytest.raises(ValueError, match="No static peer address"):
        loader._peer_address(8)

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    flag = "--weight-sharing-config"
    dot_args = [
        f"{flag}.peers=a:1",
        f"{flag}.port=29800",
        f"{flag}.token_file={token_file}",
        f"{flag}.fallback=false",
    ]
    dot_engine_args = EngineArgs.from_cli_args(parser.parse_args(dot_args))
    assert dot_engine_args.create_load_config().load_format == "weight_sharing"
    dot_ws = dot_engine_args.weight_sharing_config
    assert dot_ws is not None and dot_ws.port == 29800
    assert dot_ws.resolve_token() == "file-secret"

    json_engine_args = EngineArgs.from_cli_args(
        parser.parse_args([flag, '{"peers": ["a:1"], "token": "j"}'])
    )
    assert (
        json_engine_args.weight_sharing_config is not None
        and json_engine_args.weight_sharing_config.resolve_token() == "j"
    )
    dict_engine_args = EngineArgs(weight_sharing_config={"peers": ["a:1"]})
    assert dict_engine_args.create_load_config().load_format == "weight_sharing"

    peer_cfg = WeightSharingConfig(peers=["a:1"])
    assert LoadConfig("dummy", weight_sharing_config=peer_cfg).load_format == "dummy"
    assert LoadConfig(weight_sharing_config=WeightSharingConfig()).load_format == "auto"
    assert get_model_loader_cls(LoadConfig("weight_sharing")) is WeightSharingLoader

    spec_cfg = SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    load_cfg = LoadConfig(weight_sharing_config=peer_cfg)
    draft_cfg = get_draft_load_config(
        VllmConfig(load_config=load_cfg, speculative_config=spec_cfg)
    )
    assert (draft_cfg.load_format, draft_cfg.weight_sharing_config) == ("auto", None)
