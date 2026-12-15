# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU KDA backend routing against mocked vllm-xpu-kernels and Triton modules.

Runs on any platform and without vllm-xpu-kernels: the kernels' interface is
replaced by a fake whose entry points reject inputs the way
`vllm_xpu_kernels.kda_interface` does (`KDAUnsupportedError`, before running
anything), and Triton by a recorder. test_xpu_kda_ops.py runs the real ones.
"""

import inspect
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.xpu.ops import kda

PREFILL = "chunk_kda_with_fused_gate"
RECURRENT = "fused_recurrent_kda"
PACKED = "fused_recurrent_kda_packed_decode"
ENTRIES = (PREFILL, RECURRENT, PACKED)
H = 2


class KDAUnsupportedError(NotImplementedError):
    def __init__(self, op, reason):
        super().__init__(f"{op}: {reason}")
        self.reason = reason


def _bind(name, args, kwargs):
    """Arguments by name, as the Triton signature (shared by both
    implementations and the vLLM functions) binds them."""
    bound = inspect.signature(getattr(kda, name)).bind(*args, **kwargs)
    bound.apply_defaults()
    return bound.arguments


def _reject_like_the_kernels(name, bound):
    """The rejections of `vllm_xpu_kernels.kda_interface` exercised here."""
    state = bound["initial_state"]
    if name == PACKED:
        K, V = state.shape[-1], state.shape[-2]
    else:
        K, V = bound["q"].shape[-1], bound["v"].shape[-1]
    extra = bound.get("kwargs")
    if extra:
        return f"unsupported arguments {sorted(extra)}"
    if K != V:
        return f"non-square heads K={K}, V={V}"
    if state is not None and not state.is_contiguous():
        return f"initial_state strides {state.stride()} are not dense"
    return None


class Kernels:
    """Fake `vllm_xpu_kernels.kda_interface`."""

    KDAUnsupportedError = KDAUnsupportedError

    def __init__(self, calls, prefill_reason=None, recurrent_reason=None, error=None):
        self.calls = calls
        self.reasons = {"prefill": prefill_reason, "recurrent": recurrent_reason}
        self.error = error
        for name in ENTRIES:
            setattr(self, name, self._entry(name))

    def prefill_unavailable_reason(self):
        return self.reasons["prefill"]

    def recurrent_unavailable_reason(self):
        return self.reasons["recurrent"]

    def _entry(self, name):
        def run(*args, **kwargs):
            bound = _bind(name, args, kwargs)
            reason = _reject_like_the_kernels(name, bound)
            if reason is not None:
                raise KDAUnsupportedError(name, reason)
            self.calls.append(("sycl", name, bound))
            if self.error is not None:
                raise self.error
            return "sycl"

        return run


@pytest.fixture
def calls():
    return []


@pytest.fixture
def triton(monkeypatch, calls):
    """Records Triton calls; `triton.loaded` tells whether it was imported."""
    state = SimpleNamespace(loaded=False)

    def entry(name):
        def run(*args, **kwargs):
            calls.append(("triton", name, _bind(name, args, kwargs)))
            return "triton"

        return run

    def load():
        state.loaded = True
        return SimpleNamespace(**{name: entry(name) for name in ENTRIES})

    monkeypatch.setattr(kda, "_triton_kda", load)
    return state


@pytest.fixture(autouse=True)
def _fresh_probes():
    for cached in (kda._sycl, kda._sycl_interface):
        cached.cache_clear()
    yield
    for cached in (kda._sycl, kda._sycl_interface):
        cached.cache_clear()


def _install(monkeypatch, kernels):
    monkeypatch.setattr(kda, "_sycl_interface", lambda: kernels)
    kda._sycl.cache_clear()


@pytest.fixture
def kernels(monkeypatch, calls, triton):
    fake = Kernels(calls)
    _install(monkeypatch, fake)
    return fake


def _inputs(name, K=8, V=8, lower_bound=None, strided_state=False, **extra):
    """Arguments for `name` as `(args, kwargs)`, on the CPU."""
    T = 3
    q, k = torch.randn(2, 1, T, H, K, dtype=torch.bfloat16)
    v = torch.randn(1, T, H, V, dtype=torch.bfloat16)
    raw_g = torch.randn(1, T, H, K, dtype=torch.bfloat16)
    raw_beta = torch.randn(1, T, H, dtype=torch.bfloat16)
    A_log, dt_bias = torch.randn(H), torch.randn(H * K)
    state = torch.zeros(4, H, V, K)
    if strided_state:
        state = torch.zeros(4, H, V, K + 4)[..., :K]
    cu_seqlens = torch.arange(T + 1, dtype=torch.int32)
    if name == PREFILL:
        args = (q, k, v, raw_g, raw_beta, A_log, dt_bias)
        kwargs = dict(
            lower_bound=lower_bound,
            initial_state=state[:T],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
        )
    elif name == RECURRENT:
        indices = torch.arange(T, dtype=torch.int32)
        args = (q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound, state)
        args += (cu_seqlens, indices)
        kwargs = {}
    else:
        mixed_qkv = torch.cat([x[0].flatten(1) for x in (q, k, v)], dim=-1)
        indices = torch.arange(T, dtype=torch.int32)
        args = (mixed_qkv, raw_g, raw_beta, A_log, dt_bias, lower_bound, state)
        args += (indices,)
        kwargs = {}
    kwargs.update(extra)
    return args, kwargs


def _assert_forwarded(call, args, kwargs):
    """The callee got the caller's own objects, unchanged."""
    _, name, got = call
    expected = _bind(name, args, kwargs)
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        if key == "kwargs":
            assert got[key] == value
        else:
            assert got[key] is value, key


def _run(name, args, kwargs, backend=None):
    fn = (
        getattr(kda, name)
        if backend is None
        else getattr(kda.get_kda_ops(backend), name)
    )
    return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# The kernels' module or ops are missing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing", ["vllm_xpu_kernels", "vllm_xpu_kernels.kda_interface"]
)
def test_missing_module_falls_back(monkeypatch, calls, triton, missing):
    """No vllm-xpu-kernels, or a wheel that predates `kda_interface` (whose
    raw ops are not used): SYCL is unavailable."""
    kda._sycl_interface.cache_clear()
    monkeypatch.delitem(sys.modules, "vllm_xpu_kernels.kda_interface", raising=False)
    monkeypatch.setitem(sys.modules, missing, None)
    try:
        assert not kda.xpu_kda_prefill_available()
        assert not kda.xpu_kda_recurrent_available()
        with pytest.raises(RuntimeError, match="no kda_interface"):
            kda.get_kda_ops("sycl")
        with pytest.raises(RuntimeError, match="gate_lower_bound"):
            kda.get_kda_ops("auto", bounded_gate=True)
        ops = kda.get_kda_ops("auto")
        for name in ENTRIES:
            args, kwargs = _inputs(name)
            assert getattr(ops, name)(*args, **kwargs) == "triton"
            _assert_forwarded(calls[-1], args, kwargs)
        assert [c[0] for c in calls] == ["triton"] * 3
        args, kwargs = _inputs(PREFILL, lower_bound=-5.0)
        with pytest.raises(RuntimeError, match="no kda_interface"):
            _run(PREFILL, args, kwargs)
        assert len(calls) == 3
    finally:
        kda._sycl_interface.cache_clear()


@pytest.mark.parametrize("error", [ModuleNotFoundError, ImportError])
def test_broken_module_is_not_treated_as_missing(monkeypatch, error):
    """Only the module itself being absent means "unavailable"."""

    def broken(name):
        if error is ModuleNotFoundError:
            raise ModuleNotFoundError("No module named 'dep'", name="dep")
        raise ImportError("undefined symbol: kda_prefill")

    kda._sycl_interface.cache_clear()
    monkeypatch.setattr(kda.importlib, "import_module", broken)
    try:
        with pytest.raises(error):
            kda.get_kda_ops("auto")
    finally:
        kda._sycl_interface.cache_clear()


@pytest.mark.parametrize(
    "reason",
    [
        "torch.ops._xpu_C.kda_prefill is not registered",
        # An older build whose op schema differs from the current one.
        "torch.ops._xpu_C.kda_prefill has an incompatible schema",
    ],
)
def test_unavailable_prefill_op(monkeypatch, calls, triton, reason):
    """Prefill falls back (unless bounded); recurrent keeps using SYCL."""
    _install(monkeypatch, Kernels(calls, prefill_reason=reason))
    assert not kda.xpu_kda_prefill_available()
    assert kda.xpu_kda_recurrent_available()
    with pytest.raises(RuntimeError, match="incompatible schema|not registered"):
        kda.get_kda_ops("sycl")
    with pytest.raises(RuntimeError, match="gate_lower_bound"):
        kda.check_bounded_gate_prefill_supported()
    ops = kda.get_kda_ops("auto")
    for name in ENTRIES:
        args, kwargs = _inputs(name)
        getattr(ops, name)(*args, **kwargs)
    assert [c[:2] for c in calls] == [
        ("triton", PREFILL),
        ("sycl", RECURRENT),
        ("sycl", PACKED),
    ]


def test_unavailable_recurrent_op(monkeypatch, calls, triton):
    _install(monkeypatch, Kernels(calls, recurrent_reason="not registered"))
    kda.get_kda_ops("auto", bounded_gate=True)
    with pytest.raises(RuntimeError, match="not registered"):
        kda.get_kda_ops("sycl")
    for name in ENTRIES:
        args, kwargs = _inputs(name, lower_bound=-5.0)
        _run(name, args, kwargs)
    assert [c[:2] for c in calls] == [
        ("sycl", PREFILL),
        ("triton", RECURRENT),
        ("triton", PACKED),
    ]


# ---------------------------------------------------------------------------
# auto
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("name", ENTRIES)
def test_auto_runs_sycl_without_loading_triton(
    kernels, calls, triton, name, lower_bound
):
    ops = kda.get_kda_ops("auto", bounded_gate=lower_bound is not None)
    args, kwargs = _inputs(name, lower_bound=lower_bound)
    assert getattr(ops, name)(*args, **kwargs) == "sycl"
    _assert_forwarded(calls[-1], args, kwargs)
    assert not triton.loaded


REJECTED = {
    "extra_kwargs": dict(chunk_size=64),
    "non_square": dict(K=16, V=8),
    "state_layout": dict(strided_state=True),
}


def _rejected_cases():
    for case, inputs in REJECTED.items():
        for name in ENTRIES:
            if case == "extra_kwargs" and name != PREFILL:
                continue  # Only the prefill signature takes **kwargs.
            yield pytest.param(name, inputs, id=f"{name}-{case}")


@pytest.mark.parametrize("name,inputs", list(_rejected_cases()))
def test_auto_falls_back_on_rejected_inputs(kernels, calls, triton, name, inputs):
    args, kwargs = _inputs(name, **inputs)
    assert _run(name, args, kwargs) == "triton"
    assert len(calls) == 1
    _assert_forwarded(calls[0], args, kwargs)


@pytest.mark.parametrize("name,inputs", list(_rejected_cases()))
def test_bounded_gate_on_rejected_inputs(kernels, calls, triton, name, inputs):
    """A bounded-gate prefill the SYCL op cannot run raises before Triton;
    the Triton recurrent kernels do support the bounded gate."""
    args, kwargs = _inputs(name, lower_bound=-5.0, **inputs)
    if name != PREFILL:
        assert _run(name, args, kwargs) == "triton"
        return
    with pytest.raises(RuntimeError) as e:
        _run(name, args, kwargs)
    assert not calls and not triton.loaded
    assert PREFILL in str(e.value) and "lower_bound=-5.0" in str(e.value)


def test_bounded_non_square_prefill_raises(kernels, calls, triton):
    """The SYCL op is present and the gate bounded, but K=128 != V=64: this
    used to run the Triton bounded-gate prefill."""
    args, kwargs = _inputs(PREFILL, K=128, V=64, lower_bound=-5.0)
    with pytest.raises(RuntimeError) as e:
        kda.chunk_kda_with_fused_gate(*args, **kwargs)
    message = str(e.value)
    for part in (
        PREFILL,
        "non-square heads K=128, V=64",
        "q=[1, 3, 2, 128] torch.bfloat16",
        "v=[1, 3, 2, 64] torch.bfloat16",
        "lower_bound=-5.0",
    ):
        assert part in message
    assert not calls and not triton.loaded


@pytest.mark.parametrize("backend", ["auto", "sycl"])
@pytest.mark.parametrize("name", ENTRIES)
def test_errors_after_sycl_started_propagate(monkeypatch, calls, triton, backend, name):
    """A failure once the op runs may have updated state: never retry."""
    _install(monkeypatch, Kernels(calls, error=RuntimeError("device lost")))
    args, kwargs = _inputs(name)
    with pytest.raises(RuntimeError, match="device lost"):
        _run(name, args, kwargs, backend)
    assert [c[0] for c in calls] == ["sycl"]
    assert not triton.loaded


# ---------------------------------------------------------------------------
# Explicit backends
# ---------------------------------------------------------------------------


def test_unknown_backend():
    with pytest.raises(ValueError, match="Unknown XPU KDA backend"):
        kda.get_kda_ops("cuda")


@pytest.mark.parametrize("name,inputs", list(_rejected_cases()))
def test_sycl_backend_never_falls_back(kernels, calls, triton, name, inputs):
    ops = kda.get_kda_ops("sycl")
    args, kwargs = _inputs(name, **inputs)
    with pytest.raises(RuntimeError, match="backend 'sycl' does not fall back") as e:
        getattr(ops, name)(*args, **kwargs)
    assert name in str(e.value)
    assert not calls and not triton.loaded


def test_triton_backend(monkeypatch, calls, triton):
    def unused():
        raise AssertionError("the triton backend probed the SYCL ops")

    monkeypatch.setattr(kda, "_sycl_interface", unused)
    with pytest.raises(ValueError, match="bounded gate"):
        kda.get_kda_ops("triton", bounded_gate=True)
    ops = kda.get_kda_ops("triton")
    for name in ENTRIES:
        args, kwargs = _inputs(name)
        assert getattr(ops, name)(*args, **kwargs) == "triton"
        _assert_forwarded(calls[-1], args, kwargs)
    # A bounded gate is still refused at run time for the prefill only.
    args, kwargs = _inputs(PREFILL, lower_bound=-5.0)
    with pytest.raises(RuntimeError, match="backend 'triton'"):
        ops.chunk_kda_with_fused_gate(*args, **kwargs)
    args, kwargs = _inputs(RECURRENT, lower_bound=-5.0)
    assert ops.fused_recurrent_kda(*args, **kwargs) == "triton"
    assert len(calls) == 4


def test_keyword_calls(kernels, calls, triton):
    """The selected functions take the model's keyword arguments."""
    args, kwargs = _inputs(PACKED)
    names = (
        "mixed_qkv", "raw_g", "raw_beta", "A_log", "dt_bias", "lower_bound",
        "initial_state", "state_indices",
    )  # fmt: skip
    for backend in ("auto", "sycl", "triton"):
        ops = kda.get_kda_ops(backend)
        ops.fused_recurrent_kda_packed_decode(**dict(zip(names, args)), scale=0.5)
    assert [c[0] for c in calls] == ["sycl", "sycl", "triton"]
    assert all(c[2]["scale"] == 0.5 for c in calls)


# ---------------------------------------------------------------------------
# Per-stage backends
# ---------------------------------------------------------------------------


def _stages(ops, lower_bound=None):
    """Run every entry of `ops`; return which implementation served each."""
    served = []
    for name in ENTRIES:
        args, kwargs = _inputs(name, lower_bound=lower_bound)
        served.append(getattr(ops, name)(*args, **kwargs))
    return served


@pytest.mark.parametrize(
    "backend,stages,expected",
    [
        ("auto", dict(prefill_backend="triton"), ["triton", "sycl", "sycl"]),
        ("auto", dict(recurrent_backend="triton"), ["sycl", "triton", "triton"]),
        (
            "triton",
            dict(prefill_backend="sycl", recurrent_backend=None),
            ["sycl", "triton", "triton"],
        ),
        (
            "sycl",
            dict(prefill_backend="triton", recurrent_backend="auto"),
            ["triton", "sycl", "sycl"],
        ),
    ],
)
def test_per_stage_backends(kernels, calls, triton, backend, stages, expected):
    """A stage keyword overrides `backend` for that stage only."""
    assert _stages(kda.get_kda_ops(backend, **stages)) == expected
    assert [c[0] for c in calls] == expected


def test_per_stage_auto_keeps_the_public_functions(kernels):
    ops = kda.get_kda_ops(prefill_backend="triton")
    assert ops.fused_recurrent_kda is kda.fused_recurrent_kda
    assert ops.fused_recurrent_kda_packed_decode is (
        kda.fused_recurrent_kda_packed_decode
    )
    ops = kda.get_kda_ops(recurrent_backend="triton")
    assert ops.chunk_kda_with_fused_gate is kda.chunk_kda_with_fused_gate


def test_per_stage_bounded_gate(kernels, calls, triton):
    """Only a Triton prefill refuses the bounded gate."""
    for stages in (
        dict(prefill_backend="triton"),
        dict(prefill_backend="triton", recurrent_backend="sycl"),
        dict(backend="triton", recurrent_backend="auto"),
    ):
        with pytest.raises(ValueError, match="prefill backend 'triton'.*bounded"):
            kda.get_kda_ops(bounded_gate=True, **stages)
    ops = kda.get_kda_ops(bounded_gate=True, recurrent_backend="triton")
    assert _stages(ops, lower_bound=-5.0) == ["sycl", "triton", "triton"]


def test_per_stage_sycl_needs_only_its_op(monkeypatch, calls, triton):
    _install(monkeypatch, Kernels(calls, recurrent_reason="not registered"))
    ops = kda.get_kda_ops(prefill_backend="sycl", recurrent_backend="triton")
    assert _stages(ops) == ["sycl", "triton", "triton"]
    with pytest.raises(RuntimeError, match="recurrent backend 'sycl'.*not registered"):
        kda.get_kda_ops(prefill_backend="triton", recurrent_backend="sycl")


@pytest.mark.parametrize("stage", ["prefill_backend", "recurrent_backend"])
def test_unknown_stage_backend(stage):
    with pytest.raises(ValueError, match="Unknown XPU KDA backend 'flashkda'"):
        kda.get_kda_ops(**{stage: "flashkda"})
