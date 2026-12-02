# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The compile cache key follows the amd_kernels pieces that the set-up turned on
(CPU only, the set-up's checks and installs faked). The pieces replace modules after
the config is fixed (`DMLP` swaps the draft MLP for `AkrDenseMlp`, `CTXPROJ` the
context projection), so a draft graph cached with one set of pieces must not be loaded
with another: a stock MLP graph run on `AkrDenseMlp` fails with
`KeyError: 'gate_up_proj'`. The key must not change when the pieces are the same.

Run: python -m pytest tests/models/kimi_k3/akr/test_akr_compile_key.py
"""

import contextlib
import hashlib
from types import SimpleNamespace

import pytest
import torch

import vllm.config
import vllm.envs as envs
from vllm.compilation import caching
from vllm.compilation.compiler_interface import get_inductor_factors
from vllm.config.utils import hash_factors
from vllm.models.kimi_k3.amd import akr_config, akr_draft, akr_nonlayer, akr_sampling

ALL_ROUTES = frozenset(akr_config.ROUTES)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    # nothing recorded, every route on (as on gfx950 with amd_kernels installed)
    monkeypatch.setattr(caching, "_load_time_factors", {})
    monkeypatch.setattr(akr_nonlayer, "_installed", {})
    monkeypatch.setattr(akr_config, "_routes", ALL_ROUTES)


def _reset():
    caching._load_time_factors.clear()
    akr_nonlayer._installed.clear()


def _aot_key() -> str:
    """The AOT cache directory name (decorators.py) for a fixed config hash."""
    cfg = SimpleNamespace(compute_hash=lambda: "config-hash")
    factors = caching.aot_compile_hash_factors(cfg)  # type: ignore[arg-type]
    return hashlib.sha256(str(factors).encode()).hexdigest()


def test_nothing_recorded_keeps_the_key():
    """A model that records nothing keeps the key it had before load-time factors."""
    cfg = SimpleNamespace(compute_hash=lambda: "config-hash")
    factors = caching.aot_compile_hash_factors(cfg)  # type: ignore[arg-type]
    assert caching.load_time_factors() == []
    # the factors as computed before load-time factors existed
    expect = [hash_factors(envs.compile_factors()), "config-hash"]
    if envs.VLLM_USE_MEGA_AOT_ARTIFACT:
        expect += get_inductor_factors()
    assert factors == expect


def test_load_time_factor_changes_the_key():
    stock = _aot_key()
    caching.set_load_time_factor("x", {"a": 1})
    a1 = _aot_key()
    assert a1 != stock
    caching.set_load_time_factor("x", {"a": 2})
    assert _aot_key() not in (stock, a1)
    caching.set_load_time_factor("x", {"a": 1})  # replaces: back to the same key
    assert _aot_key() == a1


def test_pieces_key_the_cache():
    keys = {"nothing recorded": _aot_key()}
    akr_nonlayer.publish()
    keys["no piece on"] = _aot_key()
    akr_nonlayer.installed("CTXPROJ")
    keys["CTXPROJ"] = _aot_key()
    akr_nonlayer.installed("DMLP", 5)
    keys["CTXPROJ + DMLP"] = _aot_key()
    _reset()
    akr_nonlayer.installed("DMLP", 5)
    keys["DMLP"] = _aot_key()
    _reset()
    akr_nonlayer.installed("DMLP", 4)  # another number of layers replaced
    keys["DMLP x 4"] = _aot_key()
    assert len(set(keys.values())) == len(keys), keys


def test_same_pieces_same_key():
    akr_nonlayer.publish()
    akr_nonlayer.installed("CTXPROJ")
    akr_nonlayer.installed("DMLP", 5)
    a = _aot_key()
    akr_nonlayer.publish()  # publishing again changes nothing
    assert _aot_key() == a
    _reset()
    akr_nonlayer.installed("DMLP", 5)  # recorded in the other order
    akr_nonlayer.installed("CTXPROJ")
    assert _aot_key() == a


def test_routes_key_the_cache(monkeypatch):
    akr_nonlayer.publish()
    a = _aot_key()
    monkeypatch.setattr(akr_config, "_routes", ALL_ROUTES - {"draft"})
    akr_nonlayer.publish()
    assert _aot_key() != a


class _Ctx:
    w_packed = torch.empty(0)
    graph_stage = torch.empty(0)

    def warm_up(self, device):
        pass

    def install(self):
        pass


def _setup_key(monkeypatch, ctx_on: bool, mlp_on: bool) -> str:
    """Run `akr_draft.setup` with the start-up checks deciding CTXPROJ / DMLP as given
    (the other pieces off) and return the AOT key the draft's compile would use."""
    from vllm.models.kimi_k3.amd import akr_draft_gqa

    _reset()
    monkeypatch.setattr(
        vllm.config, "set_current_vllm_config", lambda cfg: contextlib.nullcontext()
    )
    monkeypatch.setattr(akr_draft, "_target_reason", lambda target: None)
    monkeypatch.setattr(akr_draft, "_setup_lmhead", lambda model, cfg: False)
    monkeypatch.setattr(
        akr_nonlayer, "switch", lambda name: name in ("CTXPROJ", "DMLP")
    )
    monkeypatch.setattr(
        akr_draft, "_context_proj", lambda spec, model: _Ctx() if ctx_on else None
    )
    monkeypatch.setattr(akr_draft, "_drop_stock_staging", lambda spec: None)
    monkeypatch.setattr(akr_draft, "_free_stock_weight", lambda model: 0)
    monkeypatch.setattr(
        akr_draft,
        "_mlp_reason",
        lambda spec, model: None if mlp_on else "mns 128 x 4 > 256 rows (test)",
    )
    monkeypatch.setattr(akr_draft, "_install_mlp", lambda spec, model: 5)
    monkeypatch.setattr(akr_draft, "_dar", lambda spec, model: None)
    monkeypatch.setattr(akr_sampling, "setup_speculator", lambda spec: None)
    monkeypatch.setattr(akr_draft_gqa, "setup", lambda spec, model: None)
    spec = SimpleNamespace(
        model=SimpleNamespace(),
        vllm_config=None,
        device=torch.device("cpu"),
        draft_model_config=SimpleNamespace(use_mla=False),
    )
    akr_draft.setup(spec, None)
    assert (spec._akr_ctx is not None) == ctx_on
    return _aot_key()


def test_setup_route_state_keys_the_draft_cache(monkeypatch):
    stock = _aot_key()  # the parent commit records nothing
    keys = {
        (c, m): _setup_key(monkeypatch, c, m)
        for c in (False, True)
        for m in (False, True)
    }
    assert len(set(keys.values())) == 4, keys
    assert stock not in keys.values()
    # deterministic: the same decisions give the same key
    for (c, m), k in keys.items():
        assert _setup_key(monkeypatch, c, m) == k
    assert akr_nonlayer._installed == {"CTXPROJ": 1, "DMLP": 5}
