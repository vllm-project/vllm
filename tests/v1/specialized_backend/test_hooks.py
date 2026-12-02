# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contracts of the specialized-backend extension points (CPU only): the
registration slots, plugin installation and start-up hooks, the scheduler owner
policy, the multicast-budgeted symmetric-memory rendezvous and the JIT extension
helper."""

import os
import sys
import types
from types import SimpleNamespace

import pytest

from vllm.v1.specialized_backend import selection, slots, startup
from vllm.v1.specialized_backend.plugin import SpecializedBackendPlugin

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def clean_slots():
    yield
    for s in slots.all_slots().values():
        s.clear()


def test_slot_register_get_clear(clean_slots):
    s = slots.slot("test.slot")
    assert s.get() is None and s.owner is None
    assert slots.slot("test.slot") is s

    def impl(*args):
        return None

    s.register(impl, owner="a")
    assert s.get() is impl and slots.registered_slots()["test.slot"] == "a"
    s.register(impl, owner="a")  # the same owner may re-register
    with pytest.raises(RuntimeError, match="already holds"):
        s.register(impl, owner="b")
    s.register(impl, owner="b", replace=True)
    assert s.owner == "b"
    s.clear()
    assert s.get() is None and "test.slot" not in slots.registered_slots()


def test_layer_registration_points(clean_slots):
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseTRTLLMBackend,
    )

    def impl(*args, **kwargs):
        return None

    backend = FlashInferMLASparseTRTLLMBackend
    points = [
        (backend.register_prefill_impl, slots.FLASHINFER_MLA_SPARSE_PREFILL),
        (
            backend.register_prefill_kv_insert,
            slots.FLASHINFER_MLA_SPARSE_PREFILL_KV_INSERT,
        ),
        (MLAAttention.register_fused_uk_query, slots.MLA_FUSED_UK_QUERY),
        (
            SparseAttnIndexer.register_prefill_indexer_step,
            slots.SPARSE_INDEXER_PREFILL_STEP,
        ),
        (
            SparseAttnIndexer.register_dcp_topk_exchange,
            slots.SPARSE_INDEXER_DCP_TOPK_EXCHANGE,
        ),
    ]
    for register, s in points:
        assert s.get() is None
        register(impl, owner="test")
        assert s.get() is impl and s.owner == "test"


def test_plugin_install_and_startup_hooks(monkeypatch, clean_slots):
    events = []

    class Plugin(SpecializedBackendPlugin):
        name = "test_backend"

        def register_attention_impls(self, vllm_config):
            slots.MLA_FUSED_UK_QUERY.register(lambda *a: None, owner=self.name)
            events.append("register")

        def on_worker_startup_complete(self, vllm_config):
            events.append("plugin_done")

    name = "_test_specialized_backend_plugin_hooks"
    module = types.ModuleType(name)
    module.PLUGIN = Plugin()
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(selection, "_PLUGIN_MODULES", {})
    monkeypatch.setattr(startup, "_STARTUP_HOOKS", [])
    monkeypatch.setattr(startup, "_INSTALLED", ())
    monkeypatch.setattr(startup, "_STARTED_CONFIG", None)
    selection.register_plugin_module("test_backend", "prefill", name)

    cfg = SimpleNamespace(additional_config={"prefill_backend": "test_backend"})
    assert startup.install_worker_hooks(cfg) == (module.PLUGIN,)
    assert slots.MLA_FUSED_UK_QUERY.owner == "test_backend"
    hook = lambda c: events.append(("hook", c))  # noqa: E731
    startup.register_startup_hook(hook)
    startup.register_startup_hook(hook)  # registered once
    startup.run_startup_complete_hooks(cfg)
    assert events == ["register", "plugin_done", ("hook", cfg)]

    # Nothing selected: no plugin, and only directly registered hooks run.
    events.clear()
    startup.install_worker_hooks(SimpleNamespace(additional_config={}))
    assert startup.installed_plugins() == ()
    startup.run_startup_complete_hooks(cfg)
    assert events == [("hook", cfg)]


def test_late_startup_hook_runs_immediately(monkeypatch):
    """A hook registered after start-up is over (e.g. by a DCP workspace first
    built while serving) runs at once with the start-up config, once."""
    monkeypatch.setattr(startup, "_STARTUP_HOOKS", [])
    monkeypatch.setattr(startup, "_INSTALLED", ())
    monkeypatch.setattr(startup, "_STARTED_CONFIG", None)
    events = []
    early = lambda c: events.append(("early", c))  # noqa: E731
    late = lambda c: events.append(("late", c))  # noqa: E731

    startup.register_startup_hook(early)
    assert events == []  # start-up still in progress: deferred
    cfg = SimpleNamespace(additional_config={})
    startup.run_startup_complete_hooks(cfg)
    assert events == [("early", cfg)]

    startup.register_startup_hook(late)
    assert events == [("early", cfg), ("late", cfg)]
    startup.register_startup_hook(late)  # already registered: not run again
    startup.register_startup_hook(early)
    assert events == [("early", cfg), ("late", cfg)]


def test_late_registered_dcp_guard_ends_strict_arrival(monkeypatch):
    """The DCP start-up guard queried for the first time after start-up still
    ends strict arrival (no host barrier left on every eager collective)."""
    import vllm.config
    from vllm.v1.attention.ops import cp_common

    monkeypatch.setattr(startup, "_STARTUP_HOOKS", [])
    monkeypatch.setattr(startup, "_INSTALLED", ())
    monkeypatch.setattr(startup, "_STARTED_CONFIG", None)
    monkeypatch.setattr(cp_common, "_guard_hook_registered", False)
    monkeypatch.setattr(cp_common, "_strict_arrival", True)
    cfg = SimpleNamespace(attention_config=SimpleNamespace(dcp_startup_guard=True))
    startup.run_startup_complete_hooks(cfg)
    assert cp_common._strict_arrival  # no hook yet: nothing relaxed
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)
    assert cp_common.direct_cp_startup_guard_enabled()
    assert not cp_common._strict_arrival


def test_symm_rendezvous_budget(monkeypatch):
    from vllm.distributed.device_communicators import symm_rendezvous as sr

    env = sr._DISABLE_MULTICAST
    seen = []

    def fake_rendezvous(tensor, group):
        seen.append(os.environ.get(env))
        return SimpleNamespace(multicast_ptr=0, buffer_ptrs=[1, 2])

    monkeypatch.setattr(sr, "_rendezvous", fake_rendezvous)
    for previous in (None, "0", "1"):
        if previous is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, previous)
        handle, mc = sr.symm_rendezvous(object(), "g", budget_multicast=True)
        assert mc == 0 and handle.buffer_ptrs == [1, 2]
        assert seen[-1] == "1"  # multicast disabled for this call only
        # Restored ("0", which binds like unset, where it was unset).
        assert os.environ.get(env) == (previous or "0")

    called = []
    monkeypatch.setattr(
        sr, "multicast_rendezvous", lambda t, g, what: called.append(what) or (1, 2)
    )
    out = sr.symm_rendezvous(object(), "g", budget_multicast=False, what="w")
    assert out == (1, 2)
    assert called == ["w"]

    # The Kimi K3 names are the generic functions.
    k3 = pytest.importorskip("vllm.models.kimi_k3.nvidia.specialized_decode.symm")
    assert k3.peer_rendezvous is sr.peer_rendezvous
    assert k3.multicast_rendezvous is sr.multicast_rendezvous


def test_jit_extension_digest_and_stable_copy(tmp_path, monkeypatch):
    from vllm.utils import jit_extension as jit

    root = tmp_path / "csrc"
    (root / "sub").mkdir(parents=True)
    (root / "k.cu").write_text("// kernel\n")
    (root / "sub" / "h.cuh").write_text("// header\n")
    shared = tmp_path / "guard.cuh"
    shared.write_text("// shared\n")

    d1 = jit.source_digest(root, ["k.cu", "sub/h.cuh"], [shared], ["-O3"])
    assert d1 == jit.source_digest(root, ["sub/h.cuh", "k.cu"], [shared], ["-O3"])
    assert d1 != jit.source_digest(root, ["k.cu", "sub/h.cuh"], [shared], ["-O2"])
    (root / "sub" / "h.cuh").write_text("// header v2\n")
    assert d1 != jit.source_digest(root, ["k.cu", "sub/h.cuh"], [shared], ["-O3"])

    build = tmp_path / "build" / "x-0123"
    src = jit.stable_copy(build, root, ["k.cu", "sub/h.cuh"], [shared])
    assert (src / "k.cu").read_text() == "// kernel\n"
    assert (src / "sub" / "h.cuh").is_file() and (src / "guard.cuh").is_file()
    mtime = (src / "k.cu").stat().st_mtime_ns
    (root / "k.cu").write_text("// kernel changed\n")
    # Written once: a second call keeps the first copy and its mtimes.
    assert jit.stable_copy(build, root, ["k.cu"]) == src
    assert (src / "k.cu").stat().st_mtime_ns == mtime
    assert not list(build.glob("src.tmp.*"))

    # load_jit_extension: builds under $VLLM_CACHE_ROOT/jit_extensions/<name>-<digest>
    # from the stable copy (torch's loader is stubbed: no compiler needed).
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    calls = []
    fake = types.ModuleType("torch.utils.cpp_extension")
    fake.load = lambda **kw: calls.append(kw) or "ext"
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", fake)
    out = jit.load_jit_extension(
        "test_ext", root, ["k.cu"], headers=["sub/h.cuh"], extra_cuda_cflags=["-O3"]
    )
    assert out == "ext"
    (kw,) = calls
    build_dir = kw["build_directory"]
    root_dir = tmp_path / "cache" / "jit_extensions"
    assert build_dir.startswith(str(root_dir / "test_ext-"))
    assert kw["sources"] == [os.path.join(build_dir, "src", "k.cu")]
    assert kw["extra_cuda_cflags"] == ["-O3"]
