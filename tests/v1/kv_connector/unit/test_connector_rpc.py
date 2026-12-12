# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the generic connector control RPC (RFC #51639).

Covers the `bytes -> bytes` control channel at the layers below the HTTP
transport:

* `KVConnectorBase_V1.on_rpc` default (not-implemented sentinel).
* `MultiConnector` child targeting (`on_rpc_to`, `check_rpc_target`), fan-out,
  and rejection of untargeted RPCs.
* `EngineCore.kv_connector_rpc` dispatch via `scheduler.get_kv_connector()`.
* `AsyncMPClient` DP-rank target resolution (single engine, never broadcast).
"""

from types import SimpleNamespace

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import AsyncMPClient


class _StubConnector(KVConnectorBase_V1):
    """Minimal concrete connector that skips the config-bound __init__.

    Only `on_rpc` behavior is under test, so the abstract methods are
    stubbed and no vllm_config is required.
    """

    def __init__(self):
        pass

    def start_load_kv(self, *args, **kwargs):
        pass

    def wait_for_layer_load(self, *args, **kwargs):
        pass

    def save_kv_layer(self, *args, **kwargs):
        pass

    def wait_for_save(self, *args, **kwargs):
        pass

    def get_num_new_matched_tokens(self, *args, **kwargs):
        return (0, False)

    def update_state_after_alloc(self, *args, **kwargs):
        pass

    def build_connector_meta(self, *args, **kwargs):
        return None

    def request_finished_all_groups(self, *args, **kwargs):
        return (False, None)

    def aggregate(self, *args, **kwargs):
        return None


class _EchoConnector(_StubConnector):
    def on_rpc(self, payload: bytes) -> bytes:
        return b"echo:" + payload


class _EmptyAckConnector(_StubConnector):
    def on_rpc(self, payload: bytes) -> bytes:
        return b""


class _RaisingConnector(_StubConnector):
    def on_rpc(self, payload: bytes) -> bytes:
        raise RuntimeError("boom")


def test_base_on_rpc_returns_none():
    # The base-class default signals "not implemented".
    assert _StubConnector().on_rpc(b"anything") is None


def test_on_rpc_override_returns_bytes():
    assert _EchoConnector().on_rpc(b"ping") == b"echo:ping"


def test_base_on_rpc_to_delegates_without_target():
    assert _EchoConnector().on_rpc_to(None, b"ping") == b"echo:ping"


def test_base_on_rpc_to_rejects_target():
    with pytest.raises(ValueError, match="configured KV connector is _Echo"):
        _EchoConnector().on_rpc_to("child", b"ping")


def _multi_ktc(names):
    return SimpleNamespace(
        kv_connector="MultiConnector",
        kv_connector_extra_config={"connectors": [{"kv_connector": n} for n in names]},
    )


def _make_multi(children) -> MultiConnector:
    """`children` is a list of (config `kv_connector` name, connector)."""
    mc = object.__new__(MultiConnector)
    mc._connectors = [c for _, c in children]
    mc._kv_transfer_config = _multi_ktc([n for n, _ in children])
    return mc


FANOUT = MultiConnector.RPC_FANOUT


def test_multi_connector_untargeted_on_rpc_is_rejected():
    # A payload with no target must not be offered to any child.
    mc = _make_multi([("Echo", _EchoConnector())])
    with pytest.raises(ValueError, match="must name a target child"):
        mc.on_rpc(b"x")


def test_multi_connector_targets_child_by_name():
    mc = _make_multi(
        [
            ("Stub", _StubConnector()),
            ("Ack", _EmptyAckConnector()),
            ("Echo", _EchoConnector()),
        ]
    )
    assert mc.on_rpc_to("Echo", b"ping") == b"echo:ping"
    assert mc.on_rpc_to("Ack", b"ping") == b""
    assert mc.on_rpc_to("Stub", b"ping") is None


def test_multi_connector_targeted_child_exception_propagates():
    mc = _make_multi([("Raise", _RaisingConnector()), ("Echo", _EchoConnector())])
    with pytest.raises(RuntimeError, match="boom"):
        mc.on_rpc_to("Raise", b"x")


def test_multi_connector_fanout_reports_every_child():
    # A raising child is reported in its entry and does not stop the fan-out.
    mc = _make_multi(
        [
            ("Raise", _RaisingConnector()),
            ("Stub", _StubConnector()),
            ("Echo", _EchoConnector()),
        ]
    )
    replies = MultiConnector.decode_fanout_reply(mc.on_rpc_to(FANOUT, b"p"))
    assert [(r.connector, r.result, r.error) for r in replies] == [
        ("Raise", None, "RuntimeError: boom"),
        ("Stub", None, None),
        ("Echo", b"echo:p", None),
    ]


@pytest.mark.parametrize(
    "connector, match",
    [(None, "is required"), ("Nope", "is unknown"), ("Echo", "is ambiguous")],
)
def test_check_rpc_target_rejects_bad_multi_target(connector, match):
    with pytest.raises(ValueError, match=match):
        MultiConnector.check_rpc_target(
            _multi_ktc(["Echo", "Echo", "Other"]), connector
        )


@pytest.mark.parametrize("connector", ["Other", FANOUT])
def test_check_rpc_target_accepts_valid_multi_target(connector):
    MultiConnector.check_rpc_target(_multi_ktc(["Echo", "Echo", "Other"]), connector)


def test_check_rpc_target_single_connector():
    ktc = SimpleNamespace(kv_connector="OffloadingConnector")
    MultiConnector.check_rpc_target(ktc, None)
    with pytest.raises(ValueError, match="configured KV connector is Offloading"):
        MultiConnector.check_rpc_target(ktc, "OffloadingConnector")


class _FakeScheduler:
    def __init__(self, connector):
        self._connector = connector

    def get_kv_connector(self):
        return self._connector


def _make_engine_core(connector) -> EngineCore:
    core = object.__new__(EngineCore)
    core.scheduler = _FakeScheduler(connector)
    return core


def test_engine_core_rpc_no_connector_returns_none():
    assert _make_engine_core(None).kv_connector_rpc(b"x") is None


def test_engine_core_rpc_delegates_to_connector():
    assert _make_engine_core(_EchoConnector()).kv_connector_rpc(b"ping") == b"echo:ping"


def test_engine_core_rpc_propagates_connector_exception():
    with pytest.raises(RuntimeError, match="boom"):
        _make_engine_core(_RaisingConnector()).kv_connector_rpc(b"x")


def test_engine_core_rpc_routes_connector_to_multi_child():
    mc = _make_multi([("Stub", _StubConnector()), ("Echo", _EchoConnector())])
    assert _make_engine_core(mc).kv_connector_rpc(b"hi", "Echo") == b"echo:hi"


def test_engine_core_rpc_rejects_connector_without_multi():
    with pytest.raises(ValueError, match="configured KV connector is _Echo"):
        _make_engine_core(_EchoConnector()).kv_connector_rpc(b"x", "Echo")


def _make_client(ranks: list[int]) -> AsyncMPClient:
    client = object.__new__(AsyncMPClient)
    client.core_engines = [r.to_bytes(2, "little") for r in ranks]
    return client


def test_rpc_target_single_engine_default():
    # External LB: the server fronts one engine (here DP rank 2).
    client = _make_client([2])
    assert client._rpc_target_engine(None) == (2).to_bytes(2, "little")
    assert client._rpc_target_engine(2) == (2).to_bytes(2, "little")


def test_rpc_target_requires_dp_rank_with_multiple_engines():
    with pytest.raises(ValueError, match="dp_rank is required"):
        _make_client([0, 1])._rpc_target_engine(None)


@pytest.mark.parametrize("dp_rank", [1, 5, 70000])
def test_rpc_target_rejects_unserved_rank(dp_rank):
    with pytest.raises(ValueError, match="not served"):
        _make_client([0] if dp_rank == 1 else [0, 1])._rpc_target_engine(dp_rank)


@pytest.mark.asyncio
async def test_rpc_sent_to_exactly_one_engine():
    client = _make_client([0, 1, 2])
    calls = []

    async def _fake_call(method, *args, engine):
        calls.append((method, args, engine))
        return b"ok"

    client._call_utility_async = _fake_call
    assert await client.kv_connector_rpc_async(b"p", dp_rank=1) == b"ok"
    assert calls == [("kv_connector_rpc", (b"p", None), (1).to_bytes(2, "little"))]
