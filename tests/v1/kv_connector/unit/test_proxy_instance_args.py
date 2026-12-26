# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Argument parsing and client setup for the P/D proxy scripts.

The proxy scripts accept backend endpoints either as parallel host/port lists
or as a single `host:port` list, so both forms must resolve to the same
(host, port) tuples and build the same backend URLs.
"""

import runpy
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[4]
_TOY_PROXY = (
    _REPO_ROOT
    / "tests"
    / "v1"
    / "kv_connector"
    / "nixl_integration"
    / "toy_proxy_server.py"
)
_MULTITURN_PROXY = (
    _REPO_ROOT
    / "examples"
    / "disaggregated"
    / "disaggregated_serving"
    / "disagg_proxy_multiturn.py"
)

PROXIES = {
    "toy": _TOY_PROXY,
    "multiturn": _MULTITURN_PROXY,
}


def _parse(proxy_path: Path, monkeypatch, argv: list[str]):
    """Run one proxy's `parse_args` with `argv` as the command line."""
    parse_args = runpy.run_path(str(proxy_path))["parse_args"]
    monkeypatch.setattr(sys, "argv", [proxy_path.name, *argv])
    return parse_args()


def _load_proxy(proxy_path: Path) -> dict:
    """The live globals of a proxy script, so its app can be driven."""
    return runpy.run_path(str(proxy_path))["parse_args"].__globals__


@pytest.mark.parametrize("proxy_path", PROXIES.values(), ids=PROXIES)
def test_defaults_when_no_endpoints_given(proxy_path, monkeypatch):
    args = _parse(proxy_path, monkeypatch, [])

    assert args.prefiller_instances == [("localhost", 8100)]
    assert args.decoder_instances == [("localhost", 8200)]


@pytest.mark.parametrize("proxy_path", PROXIES.values(), ids=PROXIES)
def test_ports_only_falls_back_to_default_hosts(proxy_path, monkeypatch):
    """CI scripts pass only ports, e.g. run_edge_case_test.sh."""
    args = _parse(
        proxy_path,
        monkeypatch,
        ["--prefiller-ports", "8101", "--decoder-ports", "8201"],
    )

    assert args.prefiller_instances == [("localhost", 8101)]
    assert args.decoder_instances == [("localhost", 8201)]


@pytest.mark.parametrize("proxy_path", PROXIES.values(), ids=PROXIES)
def test_legacy_hosts_pair_with_ports(proxy_path, monkeypatch):
    args = _parse(
        proxy_path,
        monkeypatch,
        [
            "--prefiller-hosts",
            "10.0.1.11",
            "10.0.1.12",
            "--prefiller-ports",
            "8100",
            "8101",
            "--decoder-hosts",
            "10.0.2.20",
            "--decoder-ports",
            "8200",
        ],
    )

    assert args.prefiller_instances == [("10.0.1.11", 8100), ("10.0.1.12", 8101)]
    assert args.decoder_instances == [("10.0.2.20", 8200)]


@pytest.mark.parametrize("proxy_path", PROXIES.values(), ids=PROXIES)
def test_instances_flag_pairs_host_and_port(proxy_path, monkeypatch):
    args = _parse(
        proxy_path,
        monkeypatch,
        [
            "--prefiller-instances",
            "10.0.1.11:4603",
            "10.0.1.12:4604",
            "--decoder-instances",
            "[::1]:8200",
        ],
    )

    assert args.prefiller_instances == [("10.0.1.11", 4603), ("10.0.1.12", 4604)]
    assert args.decoder_instances == [("::1", 8200)]


@pytest.mark.parametrize("proxy_path", PROXIES.values(), ids=PROXIES)
def test_instances_rejects_endpoint_without_port(proxy_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse(proxy_path, monkeypatch, ["--prefiller-instances", "10.0.1.11"])

    assert "HOST:PORT" in capsys.readouterr().err


@pytest.mark.parametrize("proxy_path", PROXIES.values(), ids=PROXIES)
def test_instances_and_host_port_lists_are_exclusive(proxy_path, monkeypatch):
    with pytest.raises(SystemExit):
        _parse(
            proxy_path,
            monkeypatch,
            [
                "--prefiller-instances",
                "10.0.1.11:8100",
                "--prefiller-hosts",
                "10.0.1.12",
            ],
        )


@pytest.mark.parametrize("proxy_path", PROXIES.values(), ids=PROXIES)
def test_host_and_port_counts_must_match(proxy_path, monkeypatch):
    with pytest.raises(SystemExit):
        _parse(
            proxy_path,
            monkeypatch,
            [
                "--prefiller-hosts",
                "10.0.1.11",
                "10.0.1.12",
                "--prefiller-ports",
                "8100",
            ],
        )


@pytest.mark.parametrize(
    "proxy_path,client_field",
    [
        (_TOY_PROXY, lambda c: c["client"]),
        (_MULTITURN_PROXY, lambda c: c.client),
    ],
    ids=["toy", "multiturn"],
)
def test_backend_urls_wrap_ipv6_hosts(proxy_path, client_field, monkeypatch):
    """An IPv6 backend must reach httpx as `[::1]`, not a bare `::1`."""
    args = _parse(proxy_path, monkeypatch, ["--prefiller-instances", "[::1]:8100"])
    proxy = _load_proxy(proxy_path)
    proxy["global_args"] = args

    with TestClient(proxy["app"]):
        base_url = str(client_field(proxy["app"].state.prefill_clients[0]).base_url)

    assert base_url == "http://[::1]:8100/v1/"
