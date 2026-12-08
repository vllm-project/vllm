# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""peer_weights for speculative drafts, static peer addressing, and session hooks."""

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.model_loader.peer_weights_loader as pwl
import vllm.preload.peer_weights.session as pws
from vllm.config.load import LoadConfig
from vllm.config.peer_weights import PeerWeightsConfig
from vllm.preload.peer_weights.session import PeerWeightsSession

KEY = {"model": "m", "is_draft": True, "eplb_redundant_experts": 2}


class _Disk:
    def __init__(self, load_config):
        pass

    def load_model(self, **kwargs):
        return torch.nn.Linear(1, 1)


def _vllm_config(*, export: bool = False, peers: list[str] | None = None):
    return SimpleNamespace(
        load_config=LoadConfig(load_format="peer_weights"),
        peer_weights_config=PeerWeightsConfig(
            peers=peers or [],
            export=export,
            fallback=False,
            overlap=True,
        ),
        model_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace()),
        cache_config=SimpleNamespace(enable_extensible_kv_cache=False),
        parallel_config=SimpleNamespace(enable_elastic_ep=False),
        compilation_config=SimpleNamespace(
            static_forward_context={}, static_all_moe_layers=[]
        ),
    )


@pytest.fixture
def draft_setup(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pwl, "check_ipc_platform_support", lambda: None)
    monkeypatch.setattr(pwl, "build_cache_key", lambda *a, **k: dict(KEY))
    monkeypatch.setattr(pws, "build_cache_key", lambda *a, **k: dict(KEY))
    monkeypatch.setattr(pwl, "DefaultModelLoader", _Disk)
    vllm_config = _vllm_config(export=False)
    session = PeerWeightsSession.maybe_create(vllm_config)
    assert session is not None
    loader = pwl.PeerWeightsModelLoader(
        LoadConfig(
            load_format="peer_weights",
            model_loader_extra_config={"is_draft": True},
        )
    )
    return loader, session, vllm_config


def test_draft_loads_from_disk_when_the_target_was_not_copied(draft_setup):
    loader, session, vllm_config = draft_setup
    with session.loading():
        model = loader.load_model(vllm_config, SimpleNamespace())
    assert isinstance(model, torch.nn.Linear)
    assert session.draft_cache_key == KEY


def test_draft_is_copied_from_the_targets_source(draft_setup, monkeypatch):
    loader, session, vllm_config = draft_setup
    session.target_source = {
        "address": ("src", 29800),
        "backend": "mooncake",
        "gbps": 20.0,
    }
    calls = []

    def load_from(address, backends, key, *args):
        calls.append((address, backends, key, loader.overlap, loader._gbps))
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(loader, "_load_from", load_from)
    with session.loading():
        model = loader.load_model(vllm_config, SimpleNamespace())
    assert isinstance(model, torch.nn.Linear)
    assert calls == [(("src", 29800), ["mooncake"], KEY, False, 20.0)]
    assert session.draft_cache_key == KEY
    assert loader.overlap is True


def test_a_failed_draft_copy_falls_back_to_disk(draft_setup, monkeypatch):
    loader, session, vllm_config = draft_setup
    session.target_source = {
        "address": ("src", 29800),
        "backend": "mooncake",
        "gbps": 0.0,
    }

    def fail(*args):
        raise RuntimeError("source has no draft")

    monkeypatch.setattr(loader, "_load_from", fail)
    with session.loading():
        model = loader.load_model(vllm_config, SimpleNamespace())
    assert isinstance(model, torch.nn.Linear)
    assert session.draft_cache_key == KEY


def test_the_draft_joins_the_targets_in_process_seed_transport():
    added = []
    vllm_config = _vllm_config(export=True)
    session = PeerWeightsSession.maybe_create(vllm_config)
    assert session is not None
    entry = pws._SeedEntry(
        role="draft",
        rank=3,
        cache_config=KEY,
        model="m",
        manifest={"storages": [], "tensors": {}},
        aliases={},
        attrs={},
        seeds={},
    )

    with pytest.raises(RuntimeError, match="does not share its target"):
        session._publish_entry(entry, token="", movers=[])

    session.weight_seed = SimpleNamespace(  # type: ignore[assignment]
        register_entry=lambda **kw: added.append((kw["role"], kw["rank"])),
        close=lambda: None,
    )
    session.address = "10.0.0.1:29803"
    where = session._publish_entry(entry, token="", movers=[])
    assert added == [("draft", 3)] and "10.0.0.1:29803" in where
    session.close()
    assert session.weight_seed is None
    assert session.address is None


def test_mooncake_registers_each_region_once():
    from vllm.preload.weight_seed.mooncake import MooncakeMover

    registered = []

    def _register(ptrs, sizes):
        registered.append(ptrs)
        return 0

    engine = SimpleNamespace(batch_register_memory=_register)
    mover = MooncakeMover(engine_getter=lambda: (engine, "session"))
    storages = [torch.zeros(4).untyped_storage(), torch.zeros(4).untyped_storage()]
    mover.prepare_seed(storages[:1])
    mover.prepare_seed(storages)
    assert registered == [[storages[0].data_ptr()], [storages[1].data_ptr()]]


def test_static_peer_address_offsets_by_local_rank():
    loader = pwl.PeerWeightsModelLoader(LoadConfig(load_format="peer_weights"))
    loader._apply_config(
        PeerWeightsConfig(
            peers=["node0:29700", "node1:29700"],
            ranks_per_node=4,
        )
    )
    assert loader._peer_address(0) == ("node0", 29700)
    assert loader._peer_address(3) == ("node0", 29703)
    assert loader._peer_address(4) == ("node1", 29700)
    assert loader._peer_address(6) == ("node1", 29702)


def test_session_clears_draft_eplb_key_when_draft_not_on_eplb(monkeypatch):
    monkeypatch.setattr(pws, "build_cache_key", lambda *a, **k: dict(KEY))
    vllm_config = _vllm_config(export=True)
    session = PeerWeightsSession.maybe_create(vllm_config)
    assert session is not None
    with session.loading():
        pass
    model = torch.nn.Linear(1, 1)
    draft = torch.nn.Linear(1, 1)
    session.after_load_model(model, draft_model=draft, draft_on_eplb=False)
    assert session.draft_cache_key is not None
    assert session.draft_cache_key["eplb_redundant_experts"] is None


@pytest.mark.parametrize(
    ("load_format", "expected"),
    [("peer_weights", "peer_weights"), ("ipc_cache", "auto")],
)
def test_peer_weights_handles_any_draft(load_format, expected):
    from vllm.model_executor.model_loader.utils import get_draft_load_config

    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_load_config=None,
            draft_model_config=object(),
            speculator_config=object(),
        ),
        load_config=LoadConfig(load_format=load_format),
    )
    config = get_draft_load_config(vllm_config)
    assert config.load_format == expected
    assert config.model_loader_extra_config.get("is_draft", False) == (
        expected == "peer_weights"
    )


def test_session_close_before_and_during_publish_leaks_nothing(monkeypatch):
    released: list[str] = []

    class _FakeMover:
        def __init__(self, name: str) -> None:
            self.name = name

        def prepare_seed(self, storages):
            return {"backend": self.name}

        def release(self) -> None:
            released.append(self.name)

    monkeypatch.setattr(pws, "build_cache_key", lambda *a, **k: dict(KEY))
    monkeypatch.setattr(pws, "rank_layout", lambda: (0, 1))
    monkeypatch.setattr(pws, "resolve_token", lambda: "tok")
    monkeypatch.setattr(pws, "get_mover", lambda name: _FakeMover(name))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

    # 1) Closing before publish runs bails out without preparing or binding.
    session = PeerWeightsSession.maybe_create(_vllm_config(export=True))
    assert session is not None
    publish = session._prepare_entry(
        SimpleNamespace(model="m"),
        torch.nn.Module(),
        is_draft=False,
        cache_key=KEY,
    )
    assert publish is not None
    session.close()
    assert publish() is False
    assert session.transport is None
    assert session.weight_seed is None
    assert session.movers == []

    # 2) Closing mid-flight while SeedTransport starts cleans up transport & movers.
    closed_transports: list[bool] = []
    session2 = PeerWeightsSession(_vllm_config(export=True), export_enabled=True)

    class _ClosingTransport:
        def __init__(self, seedables, cfg, **kwargs):
            self._seedables = seedables

        def start_listener(self):
            # Simulate close() racing with start_listener().
            session2.close()
            return ("127.0.0.1", 29700)

        def close(self):
            closed_transports.append(True)

    monkeypatch.setattr(pws, "SeedTransport", _ClosingTransport)
    publish2 = session2._prepare_entry(
        SimpleNamespace(model="m"),
        torch.nn.Module(),
        is_draft=False,
        cache_key=KEY,
    )
    assert publish2 is not None
    assert publish2() is False
    assert closed_transports == [True]
    assert set(released) == {"mooncake", "vmm_fabric"}
    assert session2.transport is None
    assert session2.weight_seed is None
    assert session2.movers == []
