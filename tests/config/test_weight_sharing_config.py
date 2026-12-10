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
    WS, LC, EA = WeightSharingConfig, LoadConfig, EngineArgs
    c = WS()
    assert c.export and c.fallback and not c.peers and c.ranks_per_node is None
    assert c.port == 29700 and c.timeout_s == 60.0 and not c.compile_factors()
    assert c.resolve_token() == ""
    tok = tmp_path / "tok"
    tok.write_text("  file-secret\n", encoding="utf-8")
    assert WS(token_file=str(tok)).resolve_token() == "file-secret"
    s = WS(token="secret123")
    assert s.resolve_token() == "secret123"
    assert "secret123" not in repr(s) + repr(LC(weight_sharing_config=s))
    with pytest.raises(ValidationError, match="at most one"):
        WS(token="a", token_file=str(tok))
    assert WS(peers="a:1, b:2, ").peers == ["a:1", "b:2"] and WS(peers=None).peers == []
    for bad in [{"ranks_per_node": 0}, {"port": 0}, {"timeout_s": 0}, {"peers": ["x"]}]:
        with pytest.raises(ValidationError):
            WS(**bad)
    assert parse_peer_addresses("a:1, [::1]:2") == [("a", 1), ("::1", 2)]
    for bad_addr in ("no-port", "::1:29700", "[]:29700", "host:0", "host:65536"):
        with pytest.raises(ValueError):
            parse_peer_addresses(bad_addr)
    ws_mn = WS(peers=["n0:10", "n1:20"], ranks_per_node=4)
    loader = WeightSharingLoader(LC(weight_sharing_config=ws_mn))
    got = [loader._peer_address(r) for r in (0, 3, 4, 7)]
    assert got == [("n0", 10), ("n0", 13), ("n1", 20), ("n1", 23)]
    with pytest.raises(ValueError, match="No static peer address"):
        loader._peer_address(8)

    p = EA.add_cli_args(FlexibleArgumentParser())
    k = "--weight-sharing-config"
    dot_args = [f"{k}.peers=a:1", f"{k}.port=29800", f"{k}.token_file={tok}"]
    dot = EA.from_cli_args(p.parse_args([*dot_args, f"{k}.fallback=false"]))
    assert dot.create_load_config().load_format == "weight_sharing"
    assert (dws := dot.weight_sharing_config) and dws.port == 29800
    assert dws.resolve_token() == "file-secret"
    js = EA.from_cli_args(p.parse_args([k, '{"peers": ["a:1"], "token": "j"}']))
    assert js.weight_sharing_config and js.weight_sharing_config.resolve_token() == "j"
    ea = EA(weight_sharing_config={"peers": ["a:1"]})
    assert ea.create_load_config().load_format == "weight_sharing"
    ws = WS(peers=["a:1"])
    assert LC("dummy", weight_sharing_config=ws).load_format == "dummy"
    assert LC(weight_sharing_config=WS()).load_format == "auto"
    assert get_model_loader_cls(LC("weight_sharing")) is WeightSharingLoader
    spec = SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    lws = LC(weight_sharing_config=ws)
    draft = get_draft_load_config(VllmConfig(load_config=lws, speculative_config=spec))
    assert (draft.load_format, draft.weight_sharing_config) == ("auto", None)
