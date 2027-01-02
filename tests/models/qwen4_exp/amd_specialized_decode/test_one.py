# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wide decode's single launch (`wide/one.py`) at Qwen4-35B-A3B's sizes against
the float64 references, on random weights (gfx950, 256 CUs): a GDN layer and a QSA
layer's two launches, stage by stage; a step of three layers as `OneDecode` runs it, up
to 8 rows on `wide/layer.py`'s launches; two steps across a prefix-cache block boundary;
and a late workgroup."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.models.qwen4_exp.amd_specialized_decode import reference as ref
from tests.models.qwen4_exp.amd_specialized_decode.test_one_dispatch import (
    _Model,
    one_rank,
)
from tests.models.qwen4_exp.amd_specialized_decode.test_stages import (
    EPS,
    GDN_RTOL,
    HC_INJ_RTOL,
    HC_RTOL,
    MOE_LOGIT_MARGIN,
    MOE_MEDIAN_RTOL,
    MOE_ROUTE_AGREE_MIN,
    MOE_RTOL,
    MOE_WS_ATOL,
    _lazy_expert_weights,
    _padded_states,
    _split_assignments,
    rel,
    row_rel_l2,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K
from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
from vllm.models.qwen4_exp.amd.specialized_decode.wide import one, runtime

pytestmark = pytest.mark.skipif(
    bool(runtime.platform_reasons(1)) or L.BLOCKS != 256,
    reason="the launch needs gfx950 with 256 CUs",
)

MODEL = L.QWEN4_35B
SH = L.shard(1, MODEL)
BF = torch.bfloat16
RIP = 512
SLOTS = 137  # GDN state slots, the null block 0 among them
PADS = [2, 7]  # rows without a state
LAYER = 5
TAG = 1 * 128 + LAYER * 2 + 2  # the first step's marks in this layer (`one`)


def _randn(gen, *shape, scale=1.0, dtype=BF):
    return (torch.randn(*shape, generator=gen) * scale).to(dtype)


IX = 5 * 128  # the indexer's projections
EXPERTS = ("w13", "w13s", "w2", "w2s")
EXPERT_SHIFT = 3


def _experts(gen, n):
    """`n` experts: the kernel's four tensors, then the dequantized gate / up and
    down weights, about as large as a checkpoint's."""
    ri, hidden = SH.RI, SH.HIDDEN
    w13, w13s, w13d = _lazy_expert_weights(gen, n, 2 * RIP, hidden, ri, hidden)
    w2, w2s, w2d = _lazy_expert_weights(gen, n, hidden, RIP, hidden, ri)
    for scales, dequantized in ((w13s, w13d), (w2s, w2d)):
        scales -= EXPERT_SHIFT  # exponents; the dequantized ones are made on use
        dequantized.scales = dequantized.scales - EXPERT_SHIFT
    return (w13, w13s, w2, w2s), w13d, w2d


class _WithShared:
    """The routed experts' dequantized weights with the shared one behind them."""

    def __init__(self, routed, shared):
        self.routed, self.shared = routed, shared

    def __getitem__(self, e):
        return self.shared if e == SH.EXPERTS else self.routed[e]


def _weights(gen, kind: str) -> dict:
    """A layer's random weights but the MoE's, by their names in `one.TABLE`."""
    w, hc = {}, SH.HC_HIDDEN
    for m in "am":
        w[f"{m}_norm"] = _randn(gen, hc, scale=0.1)
        w[f"{m}_di"] = _randn(gen, SH.DOWN_ROWS, hc, scale=0.02)
        w[f"{m}_up"] = _randn(gen, hc, SH.LOWRANK, scale=0.1)
    w["w_out"] = _randn(gen, SH.HIDDEN, SH.VALUE_DIM, scale=0.02)
    if kind == "qsa":
        w["w_qkv"] = _randn(gen, SH.QKV, SH.HIDDEN, scale=0.02)
        w["w_ix"] = _randn(gen, IX, SH.HIDDEN, scale=0.02)
        return w
    w["w_qkvz"] = _randn(gen, SH.QKVZ, SH.HIDDEN, scale=0.02)
    w["w_ba"] = _randn(gen, SH.BA, SH.HIDDEN, scale=0.02)
    w["w_conv"] = _randn(gen, SH.CONV_DIM, 1, L.CONV_TAPS, scale=0.5)
    w["a_log"] = _randn(gen, SH.NV, scale=0.5, dtype=torch.float32)
    w["dt_bias"] = _randn(gen, SH.NV, scale=0.5)
    w["gdn_norm"] = 1 + _randn(gen, L.GDN_DV, scale=0.1)
    return w


def _states(gen, rows) -> dict:
    """The GDN states, and every row's slot: another one, but none for `PADS`."""
    idx = torch.randperm(SLOTS - 1, generator=gen)[:rows] + 1
    idx[[r for r in PADS if r < rows]] = 0
    return {
        "st_idx": idx.to(torch.int32),
        "conv_state": _randn(gen, SLOTS, L.CONV_TAPS - 1, SH.CONV_DIM),
        "ssm": torch.randn(SLOTS, SH.NV, L.GDN_DV, L.GDN_DK, generator=gen) * 0.05,
    }


# the references


def _mix(w, m: str, state):
    """(`x`, injection scales) of block `m` ("a" or "m") on `state`."""
    y = torch.zeros(len(state), SH.HIDDEN)
    weights = w[f"{m}_norm"], w[f"{m}_di"], w[f"{m}_up"]
    x, inj, *_ = ref.gated_residual(state, *weights, y, L.HC, SH.LOWRANK, EPS)
    return x, inj


def _add(state, y, inj):
    x = state.double().view(-1, L.HC, SH.HIDDEN)
    new = ref.bf(x + ref.bf(y.double())[:, None, :] * inj[..., None])
    return new.view(-1, SH.HC_HIDDEN)


def _gdn(w, x, states):
    """The conv states, recurrent states, core and output of a GDN block."""
    names = ("w_qkvz", "w_ba", "w_conv", "a_log", "dt_bias", "gdn_norm", "w_out")
    args = [states[n] for n in ("st_idx", "conv_state", "ssm")]
    return ref.gated_delta_net(x, *(w[n] for n in names), *args, EPS)[2:]


def _qsa_out(w, attn, gate):
    core = ref.bf(attn.double() * ref.bf(torch.sigmoid(gate.double())))
    return ref.bf(core @ w["w_out"].double().T)


class Layer:
    """A layer's random weights and the buffers of a step of `rows` rows, those of
    `nans` NaNs."""

    def __init__(self, rows: int, kind: str, nans=()):
        from vllm.models.qwen4_exp.amd.specialized_decode.wide import one
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import health_words
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import grid

        gen = torch.Generator().manual_seed(7)
        self.rows = rows
        w = _weights(gen, kind)
        w["state"] = _randn(gen, rows, SH.HC_HIDDEN, scale=2.0)
        w["state"][list(nans)] = float("nan")
        if kind == "gdn":
            w |= _states(gen, rows)
        else:
            w["qkv_out"] = torch.zeros(rows, SH.QKV, dtype=BF)
            w["ix_out"] = torch.zeros(rows, IX, dtype=BF)
            w["attn"] = _randn(gen, rows, SH.QSA_CORE)
            w["gate"] = _randn(gen, rows, SH.QSA_CORE)
        routed, w13d, w2d = _experts(gen, SH.EXPERTS)
        shared, own13d, own2d = _experts(gen, 1)
        w |= dict(zip(EXPERTS, routed))
        w |= dict(zip((f"shared_{n}" for n in EXPERTS), shared))
        self.experts = _WithShared(w13d, own13d[0]), _WithShared(w2d, own2d[0])
        self.w = w
        self.d = {n: v.cuda() for n, v in w.items()}

        def zeros(*shape, dtype=torch.int32):
            return torch.zeros(*shape, dtype=dtype, device="cuda")

        layout = one.scratch_layout(SH, rows)
        self.layout = layout
        self.sync, self.health = zeros(grid.sync_words()), zeros(health_words(L.BLOCKS))
        self.epoch = zeros(4)
        self.scratch = zeros(max(o + n for o, n in layout.values()), dtype=torch.uint8)
        # the step before marked every assignment as run in halves; its sums are gone
        self._bytes("split").view(torch.int32).fill_(TAG - 128)
        self._bytes("mpart2").view(torch.float32).fill_(float("nan"))
        self.x = zeros(rows, SH.HIDDEN, dtype=BF)
        self.key = one.Build(MODEL, rows, RIP)
        self.launches = 0

    def _bytes(self, name):
        at, n = self.layout[name]
        return self.scratch[at : at + n]

    def buffer(self, name, dtype=torch.float32):
        """A scratch buffer's contents."""
        return self._bytes(name).view(dtype).cpu()

    def squares(self):
        from vllm.models.qwen4_exp.amd.specialized_decode.wide import squares

        launch = squares.build(squares.Build(MODEL, self.rows))
        launch(
            self.d["state"].data_ptr(),
            self.scratch.data_ptr() + self.layout["rsq"][0],
            self.epoch.data_ptr(),
            1,
            torch.cuda.current_stream(),
        )

    def run(self, which: int, w_gate):
        """Launch `which` of the layer, with the router's weights `w_gate`."""
        from vllm.models.qwen4_exp.amd.specialized_decode.wide import one
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import grid

        gate = w_gate.cuda()
        named = {n: v.data_ptr() for n, v in self.d.items()}
        named |= dict(
            x=self.x.data_ptr(),
            scratch=self.scratch.data_ptr(),
            folds=self.sync.data_ptr() + 4 * grid.FOLD_BASE,
            health=self.health.data_ptr(),
            epoch=self.epoch.data_ptr(),
            w_gate=gate.data_ptr(),
        )
        if "ssm" in self.d:
            named["conv_stride"] = self.d["conv_state"].stride(0)
            named["ssm_stride"] = self.d["ssm"].stride(0)
        table = torch.tensor([named.get(n, 0) for n in one.TABLE], dtype=torch.int64)
        table = table.cuda()
        base, n = self.sync.data_ptr(), self.launches
        slots = [base + 4 * grid.SLOT_WORDS * ((n + i) % 2) for i in range(2)]
        one.build(self.key)(
            table.data_ptr(), *slots, LAYER, which, torch.cuda.current_stream()
        )
        torch.accelerator.synchronize()
        self.launches += 1
        assert self.health[0].item() == 0

    def check_mlp(self, state, w_gate, skip=()):
        """`_check_mlp` on `state`, all rows but `skip`, then the injection scales
        and the state's sums of squares. Returns how many of the step's assignments
        ran in halves of a unit."""
        keep = [b for b in range(self.rows) if b not in skip]
        route = self.buffer("route", torch.int32).view(2, self.rows, SH.SLOTS)
        x, got = self.x.cpu()[keep], self.d["state"].cpu()[keep]
        inj_r = _check_mlp(
            self.w, w_gate, self.experts, state[keep], x, route[:, keep], got
        )
        inj = self.buffer("inj_m").view(-1, L.HC)[keep]
        assert rel(inj, inj_r) < 2 * HC_RTOL
        rsq = got.double().view(len(keep) * L.HC, -1, 64).pow(2).sum(-1)
        sums = self.buffer("rsq").view(self.rows, -1)[keep]
        assert rel(sums.view(len(keep) * L.HC, -1), rsq) < HC_INJ_RTOL
        halves = (self.buffer("split", torch.int32) == TAG).sum().item()
        assert halves == _split_assignments(route[0])
        return halves


def _check_mlp(w, w_gate, experts, state, x, route, got):
    """A launch's second half on `state` (the reference's attention block output):
    its mix `x`, its routing and its output in the state `got`. The experts are
    compared on the launch's own `x` and routing: MXFP4 activations turn a last bit
    of `x` into percents. Returns the reference's injection scales."""
    x_r, inj = _mix(w, "m", state)
    assert rel(x, x_r) < 2 * HC_RTOL
    ids, ws = route[0], route[1].contiguous().view(torch.float32)
    args = *experts, SH.EXPERTS, SH.TOPK, SH.RI, RIP
    _, ids_r, ws_r = ref.moe(x, w_gate, *args)
    agree = (ids.sort(1).values == ids_r.int().sort(1).values).all(1)
    top = ref.bf(x.double() @ w_gate.double().T)[:, : SH.EXPERTS]
    top = top.topk(SH.TOPK + 1).values
    clear = top[:, -2] - top[:, -1] > MOE_LOGIT_MARGIN
    assert agree.float().mean().item() >= MOE_ROUTE_AGREE_MIN
    assert agree[clear].all()
    ws_err = (ws.sort(1).values - ws_r.float().sort(1).values).abs()[agree]
    assert ws_err.max().item() < MOE_WS_ATOL
    y, _, _ = ref.moe(x, w_gate, *args, ids=ids.long(), ws=ws.double())
    # what the block added to each stream, over its scale
    added = (got.double() - state.double()).view(-1, L.HC, SH.HIDDEN)
    err = row_rel_l2((added / inj.double()[..., None]).mean(1), y)
    assert err.median().item() < 2 * MOE_MEDIAN_RTOL
    assert err.max().item() < MOE_RTOL
    return inj


def _picks(routing: str, rows: int, gen):
    """Every row's experts. `hot`: the same ones in every row. `skewed`: a few in
    many rows and more in one or two each, so that the last round of units is at
    most half full (`moe.pieces`)."""
    if routing == "hot":
        return [list(range(3, 3 + SH.TOPK))] * rows
    left = torch.zeros(SH.EXPERTS)
    left[:16], left[16:] = rows // 4, (rows * SH.TOPK - 4 * rows) / (SH.EXPERTS - 16)
    picks = []
    for _ in range(rows):
        pick = torch.topk(left + torch.rand(SH.EXPERTS, generator=gen), SH.TOPK)
        left[pick.indices] -= 1
        picks.append(pick.indices.tolist())
    return picks


def _gate(x, routing: str, gen):
    """Router weights, random or with the experts of `_picks` on top for `x`."""
    if routing == "random":
        return _randn(gen, SH.E_ALL, SH.HIDDEN, scale=0.05)
    picks = _picks(routing, len(x), gen)
    logits = torch.randn(len(picks), SH.E_ALL, generator=gen).double()
    for b, pick in enumerate(picks):
        logits[b, pick] = 8 + torch.rand(len(pick), generator=gen).double()
    return (torch.linalg.pinv(x.double()) @ logits).T.contiguous().to(BF)


@pytest.mark.parametrize(
    "rows, routing",
    [
        (9, "random"),
        (16, "random"),
        (17, "random"),
        (32, "random"),
        (64, "hot"),
        (128, "random"),
        (128, "skewed"),
    ],
)
def test_gdn_launch(rows, routing):
    """A GDN layer: mix, recurrence, output, routing, experts, and the states.
    `hot` runs every unit in halves, `skewed` some of them."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import one

    t = Layer(rows, "gdn")
    w = t.w
    x_a, inj_a = _mix(w, "a", w["state"])
    conv_r, ssm_r, core_r, y = _gdn(w, x_a, w)
    after = _add(w["state"], y, inj_a)
    gate = _gate(_mix(w, "m", after)[0], routing, torch.Generator().manual_seed(3))
    t.squares()
    t.run(one.GDN, gate)
    assert rel(t.buffer("inj_a").view(rows, L.HC), inj_a) < HC_INJ_RTOL
    core = t.buffer("core", BF).view(rows, SH.VALUE_DIM)
    assert (core[PADS] == 0).all()
    assert rel(core, core_r) < 2 * GDN_RTOL
    assert rel(t.d["conv_state"].cpu(), conv_r) < GDN_RTOL
    assert rel(t.d["ssm"].cpu(), ssm_r) < GDN_RTOL
    halves = t.check_mlp(after, gate)
    if routing == "hot":
        assert halves == rows * SH.SLOTS
    if routing == "skewed":
        assert 0 < halves < rows * SH.SLOTS


@pytest.mark.parametrize(
    "rows, nans",
    [(9, []), (16, [5]), (17, []), (32, [5]), (64, []), (96, []), (128, [])],
)
def test_qsa_launches(rows, nans):
    """A QSA layer's launches around vLLM's attention: the projections, then o_proj
    on the gated attention output and the second half. Rows of NaNs, which have no
    top experts, leave the others alone."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import one

    t = Layer(rows, "qsa", nans)
    w, keep = t.w, [b for b in range(rows) if b not in nans]
    gate = _gate(None, "random", torch.Generator().manual_seed(3))
    x_a, inj_a = _mix(w, "a", w["state"])
    t.squares()
    t.run(one.FRONT, gate)
    x = t.x.cpu()
    assert rel(x[keep], x_a[keep]) < HC_RTOL
    for out, weight in (("qkv_out", "w_qkv"), ("ix_out", "w_ix")):
        want = ref.bf(x.double() @ w[weight].double().T)
        assert rel(t.d[out].cpu()[keep], want[keep]) < GDN_RTOL
    t.run(one.BACK, gate)
    after = _add(w["state"], _qsa_out(w, w["attn"], w["gate"]), inj_a)
    t.check_mlp(after, gate, nans)


# --------------------------------------------------------------------------
# steps, as `OneDecode` runs them
# --------------------------------------------------------------------------


class Step:
    """`OneDecode` over three layers of random weights. In place of vLLM's
    parts: a PLE block that halves the state, an attention that hands two slices of
    its projections on, and a mixer that returns the state."""

    def __init__(self, rows: int):
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import one as R

        self.gen = gen = torch.Generator().manual_seed(11)
        self.rows, self.model = rows, _Model()
        self.w = [_weights(gen, kind) for kind in ("gdn", "gdn", "qsa")]
        for layer, w in zip(self.model.layers, self.w):
            self._load(gen, layer, w)
        # slots as far apart as vLLM's: a slot, then what pads it to a block
        self.raw, self.states, self.st_idx = [], [], []
        for layer in self.model.layers[:2]:
            *raw, conv, ssm = _padded_states(SH, SLOTS, gen, 96, 1024)
            raw = [t.cuda() for t in raw]
            layer.linear_attn.kv_cache = [
                t[:, : v[0].numel()].view(v.shape) for t, v in zip(raw, (conv, ssm))
            ]
            states = _states(gen, rows) | {"conv_state": conv, "ssm": ssm}
            self.raw.append(raw)
            self.states.append(states)
            self.st_idx.append(states["st_idx"].cuda())
        self.model.layers[1].ple = lambda state, *args: state * 0.5
        self.model.layers[2].self_attn.__dict__["_run_qsa"] = self._run_qsa
        self.model.hyper_connection_mixer.mix = lambda state: (
            None,
            state.clone(),
            None,
        )
        self.model.embed_tokens.weight = torch.zeros(1, device="cuda")
        self.decode = R.build(self.model, runtime.DecodeConfig((rows,), MODEL))
        self.decode.bind_caches()
        self.seen: list = []
        launch = self.decode.launch.launch
        self.decode.launch.launch = lambda *a, **k: self._watch(launch(*a, **k), *a)

    @staticmethod
    def _load(gen, layer, w):
        """`layer`'s modules on the weights `w`, and its MoE's."""
        for m, hc in (
            ("a", layer.attn_hyper_connection),
            ("m", layer.mlp_hyper_connection),
        ):
            hc.hc_norm.weight = w[f"{m}_norm"].cuda()
            hc.input_mix_weight_down_block_inject.weight = w[f"{m}_di"].cuda()
            hc.input_mix_weight_up.weight = w[f"{m}_up"].cuda()
        if "w_qkv" in w:
            attn = layer.self_attn
            attn.o_proj.weight = w["w_out"].cuda()
            attn.qkv_proj.weight = w["w_qkv"].cuda()
            attn.indexer.index_qk_proj.weight = w["w_ix"].cuda()
        else:
            g = layer.linear_attn
            g.in_proj_qkvz.weight, g.in_proj_ba.weight = (
                w["w_qkvz"].cuda(),
                w["w_ba"].cuda(),
            )
            g.conv1d.weight, g.norm.weight = w["w_conv"].cuda(), w["gdn_norm"].cuda()
            g.A_log, g.dt_bias = w["a_log"].cuda(), w["dt_bias"].cuda()
            g.out_proj.weight = w["w_out"].cuda()
        mlp, ri, hidden = layer.mlp, SH.RI, SH.HIDDEN
        # few experts to choose from: a row's top ones then seldom tie
        gate = _randn(gen, SH.E_ALL, hidden, scale=0.05)
        gate[torch.randperm(SH.EXPERTS, generator=gen)[32:]] = 0
        mlp.gate.weight = gate[: SH.EXPERTS].cuda()
        mlp.shared_expert_gate.weight = gate[SH.EXPERTS :].cuda()
        tensors, w13d, w2d = _experts(gen, SH.EXPERTS)
        names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
        for name, t in zip(names, tensors):
            setattr(mlp.experts.routed_experts, name, t.cuda())
        mlp.experts.routed_experts.w13_weight.is_shuffled = True
        own = (
            _randn(gen, 2 * ri, hidden, scale=0.05),
            _randn(gen, hidden, ri, scale=0.05),
        )
        mlp.shared_expert.gate_up_proj.weight = own[0].cuda()
        mlp.shared_expert.down_proj.weight = own[1].cuda()
        shared = [ref.dequant_mx(*ref.mxfp4_quant(t)).float() for t in own]
        w["w_gate"] = gate
        w["experts"] = _WithShared(w13d, shared[0]), _WithShared(w2d, shared[1])

    @staticmethod
    def _attend(qkv, index_qk):
        core = SH.QSA_CORE
        attn, gate = qkv[:, :core], qkv[:, core : 2 * core]
        return attn, torch.cat([index_qk, gate[:, IX:]], 1)

    def _run_qsa(self, x, positions, q, k, v, out, *, qkv, gate, index_qk):
        attn, g = self._attend(qkv, index_qk)
        out.copy_(attn.view_as(out))
        gate.copy_(g.view_as(gate))

    def _watch(self, seq: int, *args) -> int:
        """Behind every launch: its `x`, routing and state. `args` are the launch's."""
        la, rows = self.decode.launch, self.rows
        if rows < L.ONE_MIN_TOKENS:  # `layers.Launcher`'s come with the launch
            layout, x, state = K.scratch_layout, args[-1]["x"], args[-1]["state"]
        else:
            layout, x, state = one.scratch_layout, la.x[:rows], la.state[:rows]
        at, n = layout(SH, rows)["route"]
        route = la.scratch[at : at + n].view(torch.int32).view(2, rows, SH.SLOTS)
        self.seen.append([t.cpu().clone() for t in (x, route, state)])
        return seq

    def run(self):
        """A step of random rows, every launch against the float64 reference of its
        layer on the state in front of it; the reference's states move on."""
        self.seen.clear()
        md = {
            f"layers.{i}.linear_attn": SimpleNamespace(non_spec_state_indices_tensor=at)
            for i, at in enumerate(self.st_idx)
        }
        ids = torch.zeros(self.rows, dtype=torch.int64, device="cuda")
        embedded = _randn(self.gen, self.rows, SH.HIDDEN, scale=2.0)
        plan = SimpleNamespace(width=self.rows, attn_metadata=md)
        out = self.decode.run(plan, ids, ids, embedded.cuda(), None, None)
        torch.accelerator.synchronize()
        assert self.decode.launch.health[0].item() == 0
        state = embedded.repeat(1, L.HC)
        *_, front, back = self.seen
        for i, w in enumerate(self.w):
            state = state * 0.5 if i == 1 else state
            x, inj = _mix(w, "a", state)
            if i < 2:
                states = self.states[i]
                states["conv_state"], states["ssm"], _, y = _gdn(w, x, states)
                conv, ssm = self.model.layers[i].linear_attn.kv_cache
                assert rel(conv.cpu(), states["conv_state"]) < GDN_RTOL
                assert rel(ssm.cpu(), states["ssm"]) < GDN_RTOL
            else:
                assert rel(front[0], x) < HC_RTOL
                qkv = ref.bf(x @ w["w_qkv"].double().T)
                y = _qsa_out(w, *self._attend(qkv, ref.bf(x @ w["w_ix"].double().T)))
            x, route, got = self.seen[i] if i < 2 else back
            args = w, w["w_gate"], w["experts"], _add(state, y, inj), x, route, got
            _check_mlp(*args)
            state = got
        assert torch.equal(out.cpu(), state)


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 9, 16, 17, 128])
def test_step(monkeypatch, rows):
    """Three layers: each launch reads its own layer's tensors, the state goes from
    launch to launch and through vLLM's parts, and a bf16 shared expert runs from its
    MXFP4 copy."""
    one_rank(monkeypatch)
    Step(rows).run()


def test_prefix_cache_boundary(monkeypatch):
    """GDN prefix caching across a block boundary, as
    `test_gated_delta_net_prefix_cache_boundary`: between two steps vLLM copies every
    state to its new block's slot and names the slot in the same index buffer. The
    second step moves the new slots on and leaves the old ones, the cached prefix,
    and every slot's padding alone."""
    one_rank(monkeypatch)
    t = Step(32)
    t.run()
    before = []
    for i, layer in enumerate(t.model.layers[:2]):
        old = t.states[i]["st_idx"].long()
        live = old > 0
        free = torch.tensor(sorted({*range(1, SLOTS)} - {*old.tolist()}))
        new = torch.where(live, free[: len(old)], 0)
        for cache in (layer.linear_attn.kv_cache, t.states[i]):
            keys = (0, 1) if cache is not t.states[i] else ("conv_state", "ssm")
            for k in keys:
                cache[k][new[live]] = cache[k][old[live]]
        t.states[i]["st_idx"] = new.to(torch.int32)
        t.st_idx[i].copy_(new)
        kept = torch.ones(SLOTS, dtype=torch.bool)
        kept[new[live]] = False
        before.append((kept, [raw.cpu() for raw in t.raw[i]]))
    t.run()
    for raw, cache, (kept, were) in zip(
        t.raw, (ly.linear_attn.kv_cache for ly in t.model.layers[:2]), before
    ):
        for now, was, view in zip(raw, were, cache):
            assert torch.equal(now.cpu()[kept], was[kept])
            assert torch.equal(
                now.cpu()[:, view[0].numel() :], was[:, view[0].numel() :]
            )


# Every phase of the late workgroup starts this much after the others', so whatever
# they read ahead of a barrier they read before it is written.
LATE_US = 100


@contextmanager
def _late_workgroup(bid: int):
    """Kernels built inside run workgroup `bid` late behind every grid barrier and at
    every fold arrival. The delay is part of their JIT cache key."""
    import flydsl.expr as fx

    from vllm.models.qwen4_exp.amd.specialized_decode.wide import one
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import grid, ops, plan
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import tiled

    fold_arrive, barrier_wait = tiled.fold_arrive, grid._wait
    digest = f"{plan.source_digest()} late {bid}"

    @ops.traced
    def delay(g):
        if g.bid == bid:
            start = ops.memrealtime()
            now = start
            while now - start < fx.Int64(LATE_US * 100):  # a 100 MHz clock
                now = ops.memrealtime()

    def late_wait(g, target):
        barrier_wait(g, target)
        delay(g)

    def late_arrive(g, counter, arrivals):
        delay(g)
        return fold_arrive(g, counter, arrivals)

    one.build.cache_clear()
    try:
        with (
            patch.object(tiled, "fold_arrive", late_arrive),
            patch.object(grid, "_wait", late_wait),
            patch.object(plan, "source_digest", lambda: digest),
        ):
            yield
    finally:
        one.build.cache_clear()


@pytest.mark.parametrize("bid", [0, 100, 255])
def test_late_workgroup(bid):
    """A workgroup late in every phase changes no bit and leaves no wait without its
    arrival: nothing read between a barrier's arrival and its wait, or without one,
    is still being written."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import one

    gate = _gate(None, "random", torch.Generator().manual_seed(3))

    def run(kind, launches):
        t = Layer(32, kind)
        t.squares()
        for which in launches:
            t.run(which, gate)
        names = {"gdn": ("conv_state", "ssm"), "qsa": ("qkv_out", "ix_out")}[kind]
        return [t.x.cpu(), *(t.d[n].cpu() for n in ("state", *names))]

    for case in (("gdn", [one.GDN]), ("qsa", [one.FRONT, one.BACK])):
        on_time = run(*case)
        with _late_workgroup(bid):
            late = run(*case)
        assert all(torch.equal(a, b) for a, b in zip(on_time, late)), case
