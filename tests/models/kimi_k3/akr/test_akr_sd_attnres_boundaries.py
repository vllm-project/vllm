# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused all-reduce + AttnRes (akr_attnres) under the specialized decode (CPU).

`KimiLinearModel.forward` decides per step which layer boundaries keep the deferred
all-reduce: the fused kernel where a vLLM layer hands its MoE partial to a vLLM layer
(or to the final AttnRes), the stock all-reduce in front of a specialized decode kernel
(`Step.layer`), and no partial out of a kernel. The real decoder layer flow runs on
fakes: a "TP partial" holds 1 and the reduced sum holds 8 (8 ranks), so every consumer
checks what it was handed.
"""

import types

import pytest
import torch

PART, FULL = 1.0, 8.0  # a rank's partial / the 8-rank sum
H = 4
N_LAYERS = 93  # Kimi-K3.1
# Kimi-K3.1's DSA layers (0-based; config `dsa_layers` 4, 8, .., 92, 93), the rest
# past layer 0 are KDA layers
DSA = frozenset([*range(3, 92, 4), 92])
KDA = frozenset(range(1, N_LAYERS)) - DSA


def _lin():
    from vllm.models.kimi_k3.amd import linear

    return linear


def _val(t: torch.Tensor) -> float:
    v = float(t.flatten()[0])
    assert torch.all(t == v), t
    return v


class Log:
    def __init__(self):
        self.reduces = 0
        self.fused = []  # (layer or "final", "pre" | "mlp")
        self.calls = []  # (layer, prev_partial, defer_out) of vLLM layers


@pytest.fixture
def log(monkeypatch):
    lin = _lin()
    from vllm.models.kimi_k3.amd import akr_attnres

    lg = Log()

    def reduce(x):
        assert _val(x) == PART, "all-reduce of a reduced tensor"
        lg.reduces += 1
        return x * 8

    def attn_res(prefix_sum, block_residual, proj, norm, nvb, *, delta=None, **kw):
        assert delta is None or _val(delta) == FULL, "stock AttnRes on a partial"
        return torch.zeros_like(block_residual[:, 0])

    def attn_res_partial(prefix_sum, block_residual, proj, norm, nvb, *, partial,
                         return_prefix=False, **kw):  # fmt: skip
        assert _val(partial) == PART, "fused all-reduce of a reduced tensor"
        lg.fused.append(norm)
        hidden = torch.zeros_like(block_residual[:, 0])
        prefix = partial * 8 if prefix_sum is None else prefix_sum
        return (hidden, prefix) if return_prefix else hidden

    monkeypatch.setattr(akr_attnres, "reduce", reduce)
    monkeypatch.setattr(lin, "_apply_attn_res", attn_res)
    monkeypatch.setattr(lin, "_apply_attn_res_partial", attn_res_partial)
    monkeypatch.setattr(lin.akr_final, "applied", lambda model: False)
    monkeypatch.setattr(lin.sequence_parallel, "eligible", lambda *a: False)
    monkeypatch.setattr(
        lin,
        "get_pp_group",
        lambda: types.SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    return lg


def _fake_layer(idx: int, fused_ar: bool):
    """A decoder layer running the real `KimiDecoderLayer.forward`; the deferral
    flags as `_akr_setup` sets them (layer 0's MLP is dense, never deferred)."""
    lin = _lin()
    block = 12
    tag = lambda name: (idx, name)  # noqa: E731  (norms identify the call site)
    f = types.SimpleNamespace(
        layer_idx=idx,
        use_attn_residuals=True,
        self_attn=object(),
        is_block_write_layer=idx % block == 0,
        block_write_idx=idx // block,
        prev_valid_blocks=-(-idx // block),
        self_attention_res_proj=None,
        self_attention_res_norm=tag("pre"),
        mlp_res_proj=None,
        mlp_res_norm=tag("mlp"),
        input_layernorm=None,
        post_attention_layernorm=None,
        _akr_attn_deferred=fused_ar,
        _akr_mlp_deferred=fused_ar and idx > 0,
        _akr_prev_deferred=fused_ar and idx > 1,
    )
    # o_proj / the MoE return a partial when deferred (reduce_results=False,
    # runner._akr_defer_final), else the reduced sum
    f._run_self_attn = lambda pos, h: torch.full_like(
        h, PART if f._akr_attn_deferred else FULL
    )
    f.mlp = lambda h: torch.full_like(h, PART if f._akr_mlp_deferred else FULL)
    f.forward_attn_residual = lambda *a, **kw: (
        lin.KimiDecoderLayer.forward_attn_residual(f, *a, **kw)
    )
    return f


class _Layer:
    def __init__(self, idx, lg, fused_ar):
        self.f = _fake_layer(idx, fused_ar)
        self._lg, self._idx = lg, idx
        self._akr_mlp_deferred = self.f._akr_mlp_deferred

    def __call__(self, *args, **kw):
        lin = _lin()
        self._lg.calls.append(
            (self._idx, kw.get("prev_partial", False), kw.get("defer_out", False))
        )
        return lin.KimiDecoderLayer.forward(self.f, *args, **kw)


def _kernel(idx: int, seen: list):
    """A specialized decode kernel: takes and returns the reduced delta."""

    def launch(positions, prefix_sum, block_residual, prefix_delta):
        assert prefix_delta is None or _val(prefix_delta) == FULL, (
            f"kernel {idx} handed a partial"
        )
        seen.append(idx)
        return prefix_sum, block_residual, torch.full_like(prefix_sum, FULL)

    return launch


def _unserved_kernel(idx: int, layers, seen: list):
    """`WideDsaLayer` falling back to vLLM's layer (`unserved`)."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.dsa import WideDsaLayer

    me = types.SimpleNamespace(layer=layers[idx])

    def launch(positions, prefix_sum, block_residual, prefix_delta):
        assert prefix_delta is None or _val(prefix_delta) == FULL
        seen.append(idx)
        out = WideDsaLayer.unserved(
            me, None, positions, prefix_sum, block_residual, prefix_delta
        )
        assert _val(out[2]) == FULL, "unserved layer returned a partial"
        return out

    return launch


class _Step:
    def __init__(self, kernels):
        self.kernels = kernels

    def layer(self, idx):
        return self.kernels.get(idx)


def _model(lg: Log, fused_ar: bool, aux=()):
    layers = [_Layer(i, lg, fused_ar) for i in range(N_LAYERS)]
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(attn_res_block_size=12),
        start_layer=0,
        end_layer=N_LAYERS,
        layers=layers,
        aux_hidden_state_layers=set(aux),
        output_attn_res_proj=None,
        output_attn_res_norm=("final", "pre"),
        norm=None,
    )

    def add(out, idx, hidden, residual):
        if idx in model.aux_hidden_state_layers:
            out.append((idx, _val(hidden)))
        return out

    model._maybe_add_hidden_state = add
    return model


def _run(model, step):
    lin = _lin()
    emb = torch.zeros(2, H)
    return lin.KimiLinearModel.forward(model, None, None, None, emb, step)


def _expected(owned: frozenset, fused_ar: bool):
    """The oracle: (fused call sites, all-reduces in front of kernels)."""
    fused, reduces = set(), 0
    if not fused_ar:
        return fused, 0
    vllm = [i not in owned for i in range(N_LAYERS)]
    for i in range(N_LAYERS):
        if vllm[i]:
            fused.add((i, "mlp"))  # o_proj -> MLP AttnRes inside the layer
    for i in range(1, N_LAYERS + 1):
        producer_partial = vllm[i - 1] and i - 1 > 0  # MoE layers defer
        if not producer_partial:
            continue
        if i == N_LAYERS:
            fused.add(("final", "pre"))
        elif vllm[i]:
            fused.add((i, "pre"))
        else:
            reduces += 1
    return fused, reduces


STEPS = {
    # no plan: a width sd did not build, prefill, PIECEWISE, eager dummy runs
    "fallback": frozenset(),
    # <= 16 rows: every MoE layer is a kernel (K1/K2, DsaM1Layer)
    "narrow": frozenset(range(1, N_LAYERS)),
    # wide, the DSA layers on vLLM's layer (VLLM_KIMI_SD_WIDE_DSA misses the width)
    "wide": KDA,
    # wide at a VLLM_KIMI_SD_WIDE_DSA width (WideDsaLayer)
    "wide_dsa": frozenset(range(1, N_LAYERS)),
    # VLLM_KIMI_SD_WIDE_LAYERS=1,2,5,6 (debugging): the other KDA layers vLLM's
    "wide_layers": frozenset({1, 2, 5, 6}),
}


@pytest.mark.parametrize("fused_ar", [True, False], ids=["ar_on", "ar_off"])
@pytest.mark.parametrize("name", list(STEPS))
def test_boundaries_follow_the_step_plan(log, name, fused_ar):
    owned = STEPS[name]
    model = _model(log, fused_ar)
    seen: list[int] = []
    step = (
        None if name == "fallback"
        else _Step({i: _kernel(i, seen) for i in owned})
    )  # fmt: skip
    _run(model, step)
    assert seen == sorted(owned)
    fused, reduces = _expected(owned, fused_ar)
    assert set(log.fused) == fused
    assert len(log.fused) == len(fused)
    assert log.reduces == reduces
    # every vLLM layer is told whether its delta is a partial and may defer
    assert [c[0] for c in log.calls] == [i for i in range(N_LAYERS) if i not in owned]
    assert all(defer for _, _, defer in log.calls)


def test_counts_at_the_measured_c16_plan(log):
    """The I034 c16 steps (>8 requests: no wide width at q=5 here) are fallback
    steps and fuse as `decode_backend=auto` does; the wide steps keep 26 fused
    launches (layer 0, the 24 DSA layers' MLP AttnRes, 91 -> 92) and the final."""
    model = _model(log, True)
    _run(model, None)
    assert len(log.fused) == 93 + 91 + 1 and log.reduces == 0
    log.fused.clear()
    seen: list[int] = []
    _run(_model(log, True), _Step({i: _kernel(i, seen) for i in KDA}))
    assert len(log.fused) == 1 + 24 + 1 + 1
    # a reduce in front of each KDA run entered from a DSA layer (3, 7, .., 87)
    assert log.reduces == 22


def test_unserved_wide_dsa_layer_reduces_inside(log):
    """`WideDsaLayer.unserved` runs vLLM's layer as a kernel: reduced in and out,
    its o_proj deferral still fused inside the layer."""
    model = _model(log, True)
    seen: list[int] = []
    kernels = {i: _kernel(i, seen) for i in KDA}
    kernels.update({i: _unserved_kernel(i, model.layers, seen) for i in DSA})
    _run(model, _Step(kernels))
    assert seen == list(range(1, N_LAYERS))
    # layer 0 and every DSA layer: the o_proj partial into the MLP AttnRes
    assert set(log.fused) == {(0, "mlp")} | {(i, "mlp") for i in DSA}
    # the DSA layers' MoE all-reduce runs in the layer (defer_out False)
    assert log.reduces == len(DSA)
    dsa_calls = [c for c in log.calls if c[0] in DSA]
    assert dsa_calls == [(i, False, False) for i in sorted(DSA)]


@pytest.mark.parametrize("name", ["fallback", "wide"])
def test_aux_hidden_states_get_the_reduced_sum(log, name):
    """DSpark capture points: the captured stream adds the reduced delta even where
    the next layer still gets the partial."""
    aux = (2, 4, 8, 93)
    model = _model(log, True, aux)
    owned = STEPS[name]
    step = None if name == "fallback" else _Step({i: _kernel(i, []) for i in owned})
    _, captured = _run(model, step)
    # prefix_sum (0, or 8 past a block-write layer) + the delta: a partial is 1
    assert [i for i, _ in captured] == list(aux)
    assert all(v % FULL == 0 for _, v in captured), captured


def test_direct_layer_call_returns_the_reduced_sum(log):
    """`layer(...)` without the loop's flags: reduced delta in, reduced sum out."""
    model = _model(log, True)
    layer = model.layers[5]
    p, b = torch.zeros(2, H), torch.zeros(2, 8, H)
    out = layer(None, p, b, torch.full((2, H), FULL))
    assert _val(out[2]) == FULL
    assert log.fused == [(5, "mlp")] and log.reduces == 1


def test_load_time_flags_without_overrides(log):
    """`forward_attn_residual` without the per-step flags keeps the load-time chain
    (`_akr_prev_deferred`, the MoE partial returned)."""
    lin = _lin()
    model = _model(log, True)
    f = model.layers[5].f
    p, b = torch.zeros(2, H), torch.zeros(2, 8, H)
    out = lin.KimiDecoderLayer.forward_attn_residual(
        f, None, p, b, torch.full((2, H), PART)
    )
    assert _val(out[2]) == PART
    assert set(log.fused) == {(5, "pre"), (5, "mlp")} and log.reduces == 0


@pytest.mark.parametrize(
    "value,on",
    [(None, True), ("1", True), ("0", False), ("off", False), ("false", False)],
)
def test_sd_gate(monkeypatch, value, on):
    from vllm.models.kimi_k3.amd import akr_attnres

    if value is None:
        monkeypatch.delenv("VLLM_KIMI_SD_ATTNRES_AR", raising=False)
    else:
        monkeypatch.setenv("VLLM_KIMI_SD_ATTNRES_AR", value)
    assert akr_attnres.sd_allowed() is on


@pytest.mark.parametrize(
    "sd,gate,on",
    [(False, "0", True), (True, "1", True), (True, "0", False), (False, "1", True)],
)
def test_setup_defers_under_sd_with_the_gate(monkeypatch, sd, gate, on):
    """`_akr_setup`: the specialized decode keeps the route unless the gate is 0
    (the stock decode ignores the gate)."""
    lin = _lin()
    from vllm.models.kimi_k3.amd import akr_attnres, akr_runtime

    monkeypatch.setenv("VLLM_KIMI_SD_ATTNRES_AR", gate)
    monkeypatch.setattr(akr_runtime, "attnres_comm", None)

    def init_comms(attnres, latent, **kw):
        if attnres:
            akr_runtime.attnres_comm = object()

    monkeypatch.setattr(akr_runtime, "init_comms", init_comms)
    monkeypatch.setattr(akr_runtime, "install_capture_hook", lambda: None)
    monkeypatch.setattr(akr_attnres, "enabled", lambda cfg: True)
    monkeypatch.setattr(akr_attnres, "warm_up", lambda layer: None)
    monkeypatch.setattr(lin, "get_tensor_model_parallel_world_size", lambda: 8)
    layers = [
        types.SimpleNamespace(
            use_attn_residuals=True,
            self_attn=types.SimpleNamespace(o_proj=types.SimpleNamespace(
                reduce_results=True)),
            mlp=object(),
            _akr_attn_deferred=False,
            _akr_mlp_deferred=False,
            _akr_prev_deferred=False,
        )
        for _ in range(3)
    ]  # fmt: skip
    model = types.SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=3,
        config=types.SimpleNamespace(attn_res_block_size=12, hidden_size=7168),
    )
    me = types.SimpleNamespace(
        model=model,
        specialized_decode_config=object() if sd else None,
        vllm_config=types.SimpleNamespace(speculative_config=None),
    )
    lin.KimiLinearForCausalLM._akr_setup(me)
    assert all(lay._akr_attn_deferred is on for lay in layers)
    assert all(lay.self_attn.o_proj.reduce_results is (not on) for lay in layers)
