# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for automatic post-load deferrable weight tracking and receiver guard."""

import logging
import threading
from contextlib import nullcontext
from typing import Any

import pytest
import torch
from torch import nn

from tests.config_utils import create_test_vllm_config
from vllm.config import DeviceConfig, LoadConfig
from vllm.model_executor import utils as me_utils
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe.router import (
    bf16x3_router_gemm_rocm,
)
from vllm.model_executor.layers.fused_moe.router import (
    gate_linear as gate_linear_mod,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import (
    GateLinear,
    _GateLinearMethod,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.model_loader import utils as model_loader_utils
from vllm.model_executor.model_loader.utils import _register_processed_tensors
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.preload import model_share
from vllm.preload import protocol as preload_protocol
from vllm.preload import utils as preload_utils
from vllm.preload.weight_seed import core as seed_core
from vllm.preload.weight_seed.utils import build_manifest
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

_SHAPE = (256, (seed_core.SYNC_STORAGE_MAX_BYTES // (256 * 4)) + 64)


class _Leaf(nn.Module):
    def __init__(self, val: float = 0.0, quant: Any = None) -> None:
        super().__init__()
        self.quant_method = quant or UnquantizedLinearMethod()
        self.weight = nn.Parameter(
            torch.full(_SHAPE, float(val), dtype=torch.float32), requires_grad=False
        )


class _AttnStub(nn.Module, AttentionLayerBase):
    def __init__(self) -> None:
        super().__init__()
        self.proj = _Leaf(3.0)

    def get_attn_backend(self) -> type[Any]:
        raise NotImplementedError

    def get_kv_cache_config(self, vllm_config: Any) -> Any:
        return None

    def process_weights_after_loading(self) -> None:
        pass


class _Hooked(nn.Module):
    def __init__(self, hook, **children: nn.Module) -> None:
        super().__init__()
        self._hook = hook
        for name, mod in children.items():
            setattr(self, name, mod)

    def process_weights_after_loading(self) -> None:
        self._hook(self)


class _GatedMover(seed_core.WeightMover):
    name, supports_async = "mooncake", True

    def __init__(self, src: list, gate: threading.Event, async_i: set[int]) -> None:
        self._src, self._gate, self._async = src, gate, async_i

    def prepare_seed(self, storages: list) -> dict[str, Any]:
        return {"indices": list(range(len(storages)))}

    def slice_seed(self, seed, indices) -> dict[str, Any]:
        return {"indices": [seed["indices"][i] for i in indices]}

    def copy_into(self, storages: list, seed, buffers: list) -> None:
        if any(i in self._async for i in seed["indices"]):
            assert self._gate.wait(timeout=10.0)
        for src_i, dst in zip(seed["indices"], buffers, strict=True):
            dst.copy_(self._src[src_i])


def _run_async(
    monkeypatch, make, *, src=None, force_defer=False, pre=None, track=False
):
    if not torch.accelerator.is_available():
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    src = make(True) if src is None else src
    if force_defer:
        tensors = dict(src.named_parameters())
        kinds: dict[str, Any] = dict.fromkeys(tensors, "deferrable_param")
        aliases: dict[str, str] = {}
    else:
        tensors, kinds, aliases = preload_utils.collect_tensors(src)
    manifest, storages = build_manifest(tensors, kinds)
    dev = torch.device("cpu")
    sync_i, async_i = seed_core.partition_storages(manifest, dev)
    bufs = [
        torch.empty(0, dtype=torch.uint8).set_(s, 0, (s.nbytes(),)) for s in storages
    ]
    gate, drains = threading.Event(), 0
    mover = _GatedMover(bufs, gate, set(async_i))
    loaded, wait_copy = mover.fill_async(manifest, mover.prepare_seed(storages), dev)
    deferred = preload_utils.deferred_storage_keys(loaded, manifest, async_i)

    def _drain() -> None:
        nonlocal drains
        drains += 1
        gate.set()
        wait_copy()

    try:
        with torch.device("meta"):
            dst = make(False)
        _register_processed_tensors(dst, loaded, manifest, aliases)
        with (
            preload_utils.track_post_load_param_access() if track else nullcontext(),
            me_utils.weights_already_processed(),
            preload_utils.guard_deferred_weight_access(deferred, _drain),
        ):
            if pre is not None:
                pre(dst)
            finalize_model_weights(dst)
        return src, dst, drains, not gate.is_set(), (len(sync_i), len(async_i))
    finally:
        gate.set()
        wait_copy()


def test_sender_tracking_exclusions_and_bulk_preservation() -> None:
    """Tracked post-load hooks exclude only accessed, attention, and dummy params."""
    sync_names = ("gate", "shared", "sliced", "inplace", "replaced", "out_dst")
    defer_names = ("view_only", "meta_only", "bulk")
    leaves = {n: _Leaf(i + 1) for i, n in enumerate(sync_names + defer_names)}
    leaves["tied_a"], leaves["tied_b"] = _Leaf(21), _Leaf(0)
    leaves["tied_b"].weight = leaves["tied_a"].weight
    leaves["dummy"] = _Leaf(22)
    leaves["dummy"].weight.dummy_weight_value = 0.0

    def _hook(m: _Hooked) -> None:
        me_utils.refill_derived(m, "fused", torch.cat([m.gate.weight, m.shared.weight]))
        me_utils.refill_derived(m, "slice", m.sliced.weight.t()[:4].clone())
        me_utils.refill_derived(m, "tied_cp", m.tied_b.weight.clone())
        m.inplace.weight.data.mul_(2.0)
        me_utils.replace_parameter(m.replaced, "weight", torch.full(_SHAPE, 23.0))
        torch.ops.aten.full_like.out(m.out_dst.weight, 9.0, out=m.out_dst.weight)
        m.weight_view = m.view_only.weight.t()
        m.scratch = torch.empty_like(m.meta_only.weight)

    inner = _Hooked(_hook, attn=_AttnStub(), **leaves)
    inner.norm = nn.Parameter(torch.ones(_SHAPE), requires_grad=False)
    model = _Hooked(lambda m: m.lm_head.weight.shape, inner=inner, lm_head=_Leaf(19))
    with preload_utils.track_post_load_param_access():
        finalize_model_weights(model)
    _, kinds, aliases = preload_utils.collect_tensors(model)
    assert aliases == {"inner.tied_b.weight": "inner.tied_a.weight"}
    assert {k for k, v in kinds.items() if v == "param"} == {
        *(f"inner.{n}.weight" for n in (*sync_names, "tied_a", "dummy")),
        "inner.attn.proj.weight",
        "inner.norm",
    }
    assert {k for k, v in kinds.items() if v == "deferrable_param"} == {
        *(f"inner.{n}.weight" for n in defer_names),
        "lm_head.weight",
    }


def test_untracked_fails_closed_and_reload_invalidates_stale_tracking() -> None:
    """Inactive tracking is a no-op; untracked hooks and reloads fail closed."""
    model = _Hooked(
        lambda m: me_utils.refill_derived(m, "cp", m.gate.weight.clone()),
        gate=_Leaf(1),
        experts=_Leaf(2),
    )
    all_sync = {"gate.weight": "param", "experts.weight": "param"}
    finalize_model_weights(model)
    assert model not in preload_utils._POST_LOAD_ACCESSED_PARAMS
    assert preload_utils.collect_tensors(model)[1] == all_sync
    assert preload_utils.collect_tensors(_Leaf(1))[1] == {"weight": "deferrable_param"}
    with preload_utils.track_post_load_param_access():
        finalize_model_weights(model)
    kinds = preload_utils.collect_tensors(model)[1]
    assert kinds == {"gate.weight": "param", "experts.weight": "deferrable_param"}
    model.gate.register_parameter(
        "weight", nn.Parameter(torch.full(_SHAPE, 4.0), False)
    )
    finalize_model_weights(model)
    assert model not in preload_utils._POST_LOAD_ACCESSED_PARAMS
    assert preload_utils.collect_tensors(model)[1] == all_sync


def test_async_fill_overlap_and_receiver_guard_drain(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Tracked async fills overlap bulk; receiver guard drains unexpected reads/.out."""

    def _overlap(m: _Hooked) -> None:
        me_utils.refill_derived(m, "cat", torch.cat([m.gate.weight, m.shared.weight]))
        m.bulk_view = m.bulk.weight.t()

    def _mk(f: bool) -> _Hooked:
        return _Hooked(
            _overlap, gate=_Leaf(3 * f), shared=_Leaf(6 * f), bulk=_Leaf(9 * f)
        )

    src = _mk(True)
    with preload_utils.track_post_load_param_access():
        finalize_model_weights(src)
    _, dst, drains, stayed_gated, counts = _run_async(monkeypatch, _mk, src=src)
    assert counts == (2, 1) and drains == 0 and stayed_gated
    assert torch.equal(dst.cat, torch.cat([src.gate.weight, src.shared.weight]))
    assert torch.equal(dst.bulk_view, src.bulk.weight.t())

    def _read(m: _Hooked) -> None:
        me_utils.refill_derived(m, "s1", m.owner.weight.t()[:8].clone())
        me_utils.refill_derived(m, "s2", m.bulk.weight[:4].clone())

    with caplog.at_level(logging.WARNING, logger="vllm.preload.utils"):
        r_src, r_dst, r_drains, _, r_counts = _run_async(
            monkeypatch,
            lambda f: _Hooked(_read, owner=_Leaf(7 * f), bulk=_Leaf(13 * f)),
            force_defer=True,
        )
    assert r_counts == (0, 2) and r_drains == 1
    assert "draining async model load synchronously" in caplog.text
    assert torch.equal(r_dst.s1, r_src.owner.weight.t()[:8])
    assert torch.equal(r_dst.s2, r_src.bulk.weight[:4])

    def _out(m: _Hooked) -> None:
        torch.ops.aten.full_like.out(m.t.weight, 9.0, out=m.t.weight)

    o_src, o_dst, o_drains, _, _ = _run_async(
        monkeypatch, lambda f: _Hooked(_out, t=_Leaf(3 * f)), force_defer=True
    )
    assert o_drains == 1 and torch.equal(
        o_dst.t.weight, torch.full_like(o_src.t.weight, 9.0)
    )


def test_quant_method_asymmetry_and_nested_receiver_exporter_chaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quant transforms stay deferrable; receiver guard + chained exporter compose."""

    class _ReadingMethod(UnquantizedLinearMethod):
        supports_pre_processed_weights = True

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            if me_utils.is_weights_pre_processed():
                me_utils.refill_derived(layer, "cached_sum", layer.weight.sum())
            else:
                layer.weight.data.mul_(2.0)

    def _make(f: bool) -> _Hooked:
        return _Hooked(
            lambda m: me_utils.refill_derived(m, "cp", m.gate.weight.clone()),
            quant=_Leaf(3 * f, _ReadingMethod()),
            gate=_Leaf(4 * f),
            bulk=_Leaf(8 * f),
        )

    src = _make(True)
    with preload_utils.track_post_load_param_access():
        src.quant.quant_method.process_weights_after_loading(src.quant)
        finalize_model_weights(src)
    exp = {
        "quant.weight": "deferrable_param",
        "gate.weight": "param",
        "bulk.weight": "deferrable_param",
    }
    assert preload_utils.collect_tensors(src)[1] == exp
    _, mid, drains, _, _ = _run_async(
        monkeypatch,
        _make,
        src=src,
        force_defer=True,
        pre=lambda m: m.quant.quant_method.process_weights_after_loading(m.quant),
        track=True,
    )
    assert drains == 1 and preload_utils.collect_tensors(mid)[1] == exp
    assert torch.equal(mid.quant.cached_sum, src.quant.weight.sum())
    assert torch.equal(mid.cp, src.gate.weight)


class _AutoGateMover(_GatedMover):
    """`_GatedMover` that releases its gate when `wait_copy()` is invoked."""

    def __init__(self, src: list, gate: threading.Event, async_i: set[int]) -> None:
        super().__init__(src, gate, async_i)
        self.wait_calls = 0

    def fill_async(
        self,
        manifest: Any,
        seed: Any,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], Any]:
        tensors, wait_copy = super().fill_async(manifest, seed, device)

        def _wait() -> None:
            self.wait_calls += 1
            self._gate.set()
            wait_copy()

        return tensors, _wait


class _StatefulModel(_Hooked):
    def __init__(
        self,
        hook: Any,
        state_cls: type[DefaultModelState],
        **children: nn.Module,
    ) -> None:
        super().__init__(hook, **children)
        self._state_cls = state_cls

    def get_model_state_cls(self) -> type[DefaultModelState]:
        return self._state_cls


def _load_via_model_share_engine(
    monkeypatch: pytest.MonkeyPatch,
    make_model: Any,
    *,
    src: nn.Module,
) -> tuple[Any, nn.Module, threading.Event, _AutoGateMover, Any]:
    vllm_config = create_test_vllm_config(
        model_config_kwargs={"dtype": torch.float32},
        load_config=LoadConfig(load_format="model_share"),
        device_config=DeviceConfig(device="cpu"),
    )
    engine = model_share.ModelShareEngine(vllm_config, vllm_config.model_config)
    tensors, kinds, aliases = preload_utils.collect_tensors(src)
    manifest, storages = build_manifest(tensors, kinds)
    dev = torch.device("cpu")
    _, async_i = seed_core.partition_storages(manifest, dev)
    bufs = [
        torch.empty(0, dtype=torch.uint8).set_(s, 0, (s.nbytes(),)) for s in storages
    ]
    gate = threading.Event()
    mover = _AutoGateMover(bufs, gate, set(async_i))
    acks = 0

    if not torch.accelerator.is_available():
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(preload_protocol, "check_ipc_platform_support", lambda: None)
    monkeypatch.setattr(model_share.current_platform, "device_type", "cpu")
    monkeypatch.setattr(model_share.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(model_share.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(model_share, "get_mover", lambda _backend: mover)
    monkeypatch.setattr(
        model_loader_utils, "initialize_model", lambda **_kw: make_model(False)
    )
    monkeypatch.setattr(
        engine.transport,
        "fetch",
        lambda _seedable, _ctx: {
            "manifest": manifest,
            "seed": {"backend": "mooncake", **mover.prepare_seed(storages)},
            "aliases": aliases,
            "attrs": {},
        },
    )

    def _request(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal acks
        if payload.get("acknowledge"):
            acks += 1
        return {"status": "ok"}

    monkeypatch.setattr(engine.transport, "request", _request)
    model = engine.load_model()
    return vllm_config, model, gate, mover, lambda: acks


def test_model_share_engine_load_model_and_init_model_state_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ModelShareEngine.load_model()` preserves overlap across `init_model_state()`,
    draining only when `init_model_state()` reads or rebinds deferred weights."""

    class _OverlapState(DefaultModelState):
        def __init__(self, vllm_config, model, encoder_cache, device):
            super().__init__(vllm_config, model, encoder_cache, device)
            self.gate_copy = model.gate.weight.clone()
            self.bulk_view = model.bulk.weight.t()

    class _PackingState(DefaultModelState):
        def __init__(self, vllm_config, model, encoder_cache, device):
            super().__init__(vllm_config, model, encoder_cache, device)
            # Mimics models (e.g. KimiK3 / Glm5Next) copying/rebinding a deferred
            # weight during init_model_state(), followed by a second deferred op.
            self.packed = model.bulk.weight.clone()
            model.bulk.weight.data = self.packed
            self.second_sum = model.bulk.weight.sum()

    def _post_load(m: _Hooked) -> None:
        me_utils.refill_derived(m, "gate_cached", m.gate.weight.clone())

    def _make(state_cls: type[DefaultModelState]):
        return lambda filled: _StatefulModel(
            _post_load,
            state_cls,
            gate=_Leaf(3 * filled),
            bulk=_Leaf(9 * filled),
        )

    # Case A: init_model_state() does not read deferred weights -> overlap preserved.
    src_a = _make(_OverlapState)(True)
    with preload_utils.track_post_load_param_access():
        finalize_model_weights(src_a)
    cfg_a, model_a, gate_a, mover_a, acks_a = _load_via_model_share_engine(
        monkeypatch, _make(_OverlapState), src=src_a
    )
    try:
        assert model_a in model_share._PENDING_ASYNC_LOADS
        assert mover_a.wait_calls == 0 and acks_a() == 0 and not gate_a.is_set()
        with model_share.guard_pending_async_model_load(model_a):
            state_a = init_model_state(cfg_a, model_a, None, torch.device("cpu"))
        assert isinstance(state_a, _OverlapState)
        assert model_a in model_share._PENDING_ASYNC_LOADS
        assert mover_a.wait_calls == 0 and acks_a() == 0 and not gate_a.is_set()
        assert torch.equal(state_a.gate_copy, src_a.gate.weight)

        model_share.wait_for_async_model_load(model_a)
        assert model_a not in model_share._PENDING_ASYNC_LOADS
        assert mover_a.wait_calls == 1 and acks_a() == 1 and gate_a.is_set()
        assert torch.equal(model_a.bulk.weight, src_a.bulk.weight)
        assert torch.equal(state_a.bulk_view, src_a.bulk.weight.t())
    finally:
        gate_a.set()
        model_share.abort_async_model_load(model_a)

    # Case B: init_model_state() copies/rebinds a deferred weight -> guard drains
    # synchronously before the copy so real weights (not zeros) are copied.
    src_b = _make(_PackingState)(True)
    with preload_utils.track_post_load_param_access():
        finalize_model_weights(src_b)
    cfg_b, model_b, gate_b, mover_b, acks_b = _load_via_model_share_engine(
        monkeypatch, _make(_PackingState), src=src_b
    )
    try:
        assert model_b in model_share._PENDING_ASYNC_LOADS
        assert mover_b.wait_calls == 0 and acks_b() == 0 and not gate_b.is_set()
        with model_share.guard_pending_async_model_load(model_b):
            state_b = init_model_state(cfg_b, model_b, None, torch.device("cpu"))
        assert isinstance(state_b, _PackingState)
        assert torch.equal(state_b.packed, src_b.bulk.weight)
        assert torch.equal(state_b.second_sum, src_b.bulk.weight.sum())
        assert model_b not in model_share._PENDING_ASYNC_LOADS
        assert mover_b.wait_calls == 1 and acks_b() == 1 and gate_b.is_set()

        # Subsequent wait and guard are clean idempotent no-ops.
        model_share.wait_for_async_model_load(model_b)
        with (
            model_share.guard_pending_async_model_load(None),
            model_share.guard_pending_async_model_load(model_b),
        ):
            pass
        assert mover_b.wait_calls == 1 and acks_b() == 1
    finally:
        gate_b.set()
        model_share.abort_async_model_load(model_b)


def test_rocm_gate_linear_pre_processed_skips_split_and_reload_rebuilds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-processed ROCm GateLinear skips split_bf16x3 when already populated,
    without touching deferred weight storage, while reloads still rebuild it."""
    for target in (
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.parameter",
    ):
        monkeypatch.setattr(f"{target}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{target}.get_tensor_model_parallel_world_size", lambda: 1)

    platform = gate_linear_mod.current_platform
    monkeypatch.setattr(platform, "is_cpu", lambda: False)
    monkeypatch.setattr(platform, "is_cuda", lambda: False)
    monkeypatch.setattr(platform, "is_rocm", lambda: False)
    monkeypatch.setattr(platform, "is_device_capability", lambda *a, **k: False)
    monkeypatch.setattr(platform, "is_device_capability_family", lambda *a, **k: False)
    monkeypatch.setattr(bf16x3_router_gemm_rocm, "platform_supported", lambda: True)

    gate = GateLinear(
        input_size=16,
        output_size=8,
        bias=False,
        params_dtype=torch.float32,
        out_dtype=torch.float32,
    )
    assert isinstance(gate.quant_method, _GateLinearMethod)
    assert gate.allow_rocm_bf16x3_router_gemm

    gate.weight.data.fill_(1.5)
    gate.quant_method.process_weights_after_loading(gate)
    expected_initial = bf16x3_router_gemm_rocm.split_bf16x3(gate.weight)
    assert gate._bf16x3_weight is not None
    assert torch.equal(gate._bf16x3_weight, expected_initial)

    # Pre-processed fast start with _bf16x3_weight already synced: skip split and
    # do not touch or drain guarded deferrable gate.weight.
    gate.weight.data.zero_()
    drains = 0

    def _drain_fill() -> None:
        nonlocal drains
        drains += 1
        gate.weight.data.fill_(2.25)

    weight_key = preload_utils._storage_key(gate.weight)
    assert weight_key is not None
    with (
        me_utils.weights_already_processed(),
        preload_utils.guard_deferred_weight_access({weight_key}, _drain_fill),
    ):
        gate.quant_method.process_weights_after_loading(gate)
    assert drains == 0
    assert torch.equal(gate._bf16x3_weight, expected_initial)

    # Missing _bf16x3_weight under weights_already_processed() still falls back
    # safely (draining the guarded weight before computing the split).
    gate._bf16x3_weight = None
    with (
        me_utils.weights_already_processed(),
        preload_utils.guard_deferred_weight_access({weight_key}, _drain_fill),
    ):
        gate.quant_method.process_weights_after_loading(gate)
    assert drains == 1
    assert gate._bf16x3_weight is not None
    assert torch.equal(
        gate._bf16x3_weight, bf16x3_router_gemm_rocm.split_bf16x3(gate.weight)
    )

    # Weight reload runs outside weights_already_processed(): must recompute in place.
    old_ptr = gate._bf16x3_weight.data_ptr()
    gate.weight.data.fill_(3.25)
    gate.quant_method.process_weights_after_loading(gate)
    assert torch.equal(
        gate._bf16x3_weight, bf16x3_router_gemm_rocm.split_bf16x3(gate.weight)
    )
    assert gate._bf16x3_weight.data_ptr() == old_ptr
