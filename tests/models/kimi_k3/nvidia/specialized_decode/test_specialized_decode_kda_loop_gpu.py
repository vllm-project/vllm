# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Kimi K3 specialized decode plain KDA verify with an FP32 recurrent state on Rubin:

* every plain verify row of an FP32 state runs a stock-math kernel
  (`KdaVerifyLoopStock` at the `kda.prepared.FP32_VERIFY_WIDE` wide rows, or
  `KdaVerifyFeed` at its `FP32_FEED` rows; `KdaSplitStock` elsewhere;
  TP16's 6 heads at q4 / q8, other q and the SP decode's 24 heads, with and
  without a conv bias) and matches the stock verify of the layer
  (`KimiK3DeltaAttention._forward`, native Triton backend: `causal_conv1d_update`
  -> `fused_recurrent_kda` -> `o_norm`; FlashInfer's packed decode does not take
  6 heads) to FP32 reduction order: the conv window bit for bit, every token's
  checkpoint within relerr 2e-7 (measured <= 4.6e-8), the BF16 outputs within relerr
  2e-4 (measured <= 1.2e-4) and at most 1 in 4000 of them a rounding apart (measured
  <= 1.5e-4);
* `KdaVerifyPacked` and `KdaVerifyLoop` (`KdaVerifyWide`'s math: KdaSplit's;
  LoopStock's bases, never selected for an FP32 state) equal `KdaVerifyWide` bit
  for bit;
* `KdaVerifyFeed` (LoopStock with feed warps: per-item prologue and gated norm
  beside the recurrence warps, operands staged in shared memory) equals
  `KdaVerifyLoopStock` bit for bit, with and without padding requests, and
  refuses q > 4;
* padding requests (slot -1) leave the caches untouched and output zeros, and the
  live requests' results do not depend on them.

One GPU; a few minutes of CuTe compiles on a cold cache."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass")

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("needs a Rubin GPU (compute capability 10.7)", allow_module_level=True)

os.environ.setdefault("VLLM_SSM_CONV_STATE_LAYOUT", "DS")  # the decode's conv layout

from tests.models.kimi_k3.nvidia.specialized_decode.kda_protocol import (  # noqa: E402
    accepted_states,
    record_input,
)
from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.models.kimi_k3.nvidia import kda as kda_module  # noqa: E402
from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention  # noqa: E402
from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadata  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import (  # noqa: E402
    prepared,
    verify_defer,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (  # noqa: E402
    providers,
)
from vllm.third_party.flash_linear_attention.ops.kda import (  # noqa: E402
    FusedRMSNormGated,
)

DEVICE = torch.device("cuda", 0)
RUBIN = (10, 7)
HEADS, DIM = 6, 768  # TP16: 6 of 96 KDA heads per rank
PITCH = 3216  # packed in-projection rows: Q | K | V | gate | F_A 128 | beta 6 | pad
PREFIX = "model.layers.0.self_attn"

Module = SimpleNamespace

# The FP32_VERIFY_WIDE rows (q, requests): one and several items per SM.
LOOP_SHAPES = [
    pytest.param(4, 12, id="q4-B12"),
    pytest.param(4, 35, id="q4-B35"),
    pytest.param(4, 41, id="q4-B41"),
    pytest.param(4, 128, id="q4-B128"),
    pytest.param(4, 512, id="q4-B512"),
    pytest.param(8, 12, id="q8-B12"),
    pytest.param(8, 65, id="q8-B65"),
    pytest.param(8, 128, id="q8-B128"),
]
# (q, requests, heads, conv bias): every FP32 verify kernel kind, TP16 and the SP
# decode's 24 heads, q without an FP32_VERIFY_WIDE row, a conv bias.
STOCK_SHAPES = [
    *(pytest.param(q, b, HEADS, False, id=f"q{q}-B{b}") for q, b in (
        (4, 1), (4, 4), (4, 8), (4, 14), (4, 36), (4, 40),
        (8, 1), (8, 4), (8, 8), (8, 14), (8, 16),
    )),
    *(pytest.param(*p.values, HEADS, False, id=p.id) for p in LOOP_SHAPES),
    pytest.param(4, 8, HEADS, True, id="q4-B8-bias"),
    pytest.param(4, 128, HEADS, True, id="q4-B128-bias"),
    pytest.param(5, 8, HEADS, False, id="q5-B8"),
    pytest.param(5, 40, HEADS, False, id="q5-B40"),
    pytest.param(4, 4, 24, False, id="q4-B4-h24"),
    pytest.param(4, 32, 24, False, id="q4-B32-h24"),
]  # fmt: skip


CONV_DTYPE = torch.bfloat16  # the KDA conv state (--mamba-cache-dtype): BF16 or FP32

def pitch_of(heads):
    """The packed in-projection row: Q | K | V | gate | F_A 128 | betas | pad to 16."""
    return -(-(4 * 128 * heads + 128 + heads) // 16) * 16


def kda_attention(seed=0, heads=HEADS, bias=False):
    """The fields `PreparedKda` and the stock verify read from a KDA layer with
    `heads` local heads (stock dtypes: FP32 conv weight / bias, A_log, dt bias;
    BF16 F_B; the norm weight)."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    dim = 128 * heads

    def randn(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, generator=g, device=DEVICE) * scale).to(dtype)

    with set_current_vllm_config(VllmConfig()):  # o_norm picks its forward here
        norm = FusedRMSNormGated(128, eps=1e-5, activation="sigmoid").to(DEVICE)
    with torch.no_grad():
        norm.weight.copy_(1 + randn(128, scale=0.1))
    conv_bias = randn(3 * dim, scale=0.5) if bias else None
    return Module(
        conv1d=Module(weight=randn(3 * dim, 1, 4, scale=0.5), bias=conv_bias),
        dt_bias=randn(dim, scale=0.5),
        A_log=randn(heads, scale=0.5),
        f_b_proj=Module(weight=randn(dim, 128, dtype=torch.bfloat16, scale=128**-0.5)),
        o_norm=norm,
        gate_lower_bound=-5.0,
    )


def caches(slots, q, seed=1, heads=HEADS):
    """The DS conv window [slot, 3 dim, q + 2] (BF16) and the FP32 state."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    conv = torch.randn(slots, 3 * 128 * heads, q + 2, generator=g, device=DEVICE)
    state = torch.randn(slots, heads, 128, 128, generator=g, device=DEVICE) * 0.1
    return conv.bfloat16().to(CONV_DTYPE), state  # the window holds BF16 in-proj inputs


def spec_inputs(requests, q, slots, seed=2):
    """Distinct slots [requests, q] (> 0) and accepted counts in 1..q."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(slots - 1, generator=g)[: requests * q] + 1
    table = order.view(requests, q).to(torch.int32).to(DEVICE)
    accepted = torch.randint(1, q + 1, (requests,), generator=g)
    return table, accepted.to(torch.int32).to(DEVICE)


def projected_rows(rows, seed=4, pitch=PITCH):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    values = torch.randn(rows, pitch, generator=g, device=DEVICE)
    return values.to(torch.bfloat16)


def bits(tensor):
    return tensor.view({2: torch.int16, 4: torch.int32}[tensor.element_size()])


def assert_bitwise(name, got, want):
    assert got.shape == want.shape, name
    diff = bits(got) != bits(want)
    assert not diff.any(), f"{name}: {int(diff.sum())} of {diff.numel()} differ"


def core_of(attention, requests, q, kind, base, monkeypatch):
    """`PreparedKda` at (requests, q) compiled with plain verify kind `kind`."""
    index = prepared.WIDE_NAMES.index(kind)
    prepared.executable.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(prepared, "wide_kind", lambda *args, **kwargs: index)
        core = prepared.PreparedKda(attention, {(requests, q): (PITCH, 0)}, True)
        core.prepare_caches(base)
    prepared.executable.cache_clear()
    return core


def run(core, projected, base, table, accepted):
    state = tuple(t.clone() for t in base)
    out = torch.empty(projected.shape[0], core.dim, dtype=torch.bfloat16, device=DEVICE)
    core.run(projected, out, caches=state, slots=table, accepted=accepted)
    torch.cuda.synchronize()
    return out, state


def stock_verify(attention, projected, base, table, accepted, q, monkeypatch):
    """Seam S1: the stock layer's verify (`_forward`, native Triton) from the
    in-projection rows, as `providers.Attention.stock_kda` runs it."""
    requests = table.shape[0]
    rows = requests * q
    heads = attention.A_log.numel()
    metadata = KimiK3KDAMetadata(
        num_prefills=0, num_prefill_tokens=0, num_decodes=0, num_decode_tokens=0,
        num_spec_decodes=requests, num_spec_decode_tokens=rows,
        num_actual_tokens=rows,
        spec_query_start_loc=torch.arange(
            0, rows + 1, q, dtype=torch.int32, device=DEVICE
        ),
        spec_state_indices_tensor=table, num_accepted_tokens=accepted,
    )  # fmt: skip
    context = Module(attn_metadata={PREFIX: metadata})
    monkeypatch.setattr(kda_module, "get_forward_context", lambda: context)
    state = tuple(t.clone() for t in base)
    layer = Module(
        prefix=PREFIX, kv_cache=state, kda_spec_decode_backend="native",
        kda_decode_backend="triton", kda_prefill_backend="triton",
        decode_conv1d_weight=None, decode_norm_weight=None, conv1d=attention.conv1d,
        local_projection_size=128 * heads, local_num_heads=heads, head_dim=128,
        use_recoverssm=False, A_log=attention.A_log, dt_bias=attention.dt_bias,
        gate_lower_bound=attention.gate_lower_bound, o_norm=attention.o_norm,
        specialized_prefill=False,
    )  # fmt: skip
    fb = attention.f_b_proj.weight
    layer.f_b_proj = lambda t: (F.linear(t, fb), None)
    layer._forward = lambda **kw: KimiK3DeltaAttention._forward(layer, **kw)
    out = torch.empty(rows, 128 * heads, dtype=torch.bfloat16, device=DEVICE)
    providers.Attention.stock_kda(layer, projected, out)
    torch.cuda.synchronize()
    return out, state


def relative_error(got, want):
    got, want = got.float(), want.float()
    return ((got - want).norm() / want.norm()).item()


@pytest.mark.parametrize("q,requests,heads,bias", STOCK_SHAPES)
def test_fp32_verify_rows_match_stock(monkeypatch, q, requests, heads, bias):
    """The production kernel at this shape (`PreparedKda` with an FP32 state: a
    stock-math kind) against the stock verify."""
    name = prepared.verify_kernel(requests, q, RUBIN, False, 0, heads)
    assert name in ("loopstock", "feed", "kdasplit", "halfstock"), name
    schedule = prepared.schedule_of(heads, requests, 0, q, RUBIN, False)
    kernel = prepared.make_kernel((heads, requests, 0, bias, schedule, q, False), RUBIN)
    stock_kinds = (
        prepared.KdaVerifyLoopStock, prepared.KdaVerifyFeed, prepared.KdaSplitStock,
        prepared.KdaVerifyHalfPair,
        # their deferred-verify record forms (the FP32 default)
        verify_defer.KdaVerifyLoopDefer, prepared.KdaVerifyLoopDefer4, prepared.KdaSplitDefer,
        prepared.KdaVerifyHalfDefer,
    )  # fmt: skip
    assert type(kernel) in stock_kinds, type(kernel)
    attention = kda_attention(heads=heads, bias=bias)
    slots = requests * q + 1
    base = caches(slots, q, heads=heads)
    table, accepted = spec_inputs(requests, q, slots)
    projected = projected_rows(requests * q, pitch=pitch_of(heads))
    core = prepared.PreparedKda(attention, {(requests, q): (pitch_of(heads), 0)}, True)
    core.prepare_caches(base)  # the production kernel at this shape
    start = base
    if type(kernel) in prepared.RECORD_FORMS.values() or type(kernel) is (
        prepared.SPLIT_RECORD
    ):  # a record form starts from the same accepted states in its format
        start = record_input(tuple(t.clone() for t in base)[1], table, accepted)
        start = (base[0], start)
    out, state = run(core, projected, start, table, accepted)
    want, want_state = stock_verify(
        attention, projected, base, table, accepted, q, monkeypatch
    )
    assert_bitwise("conv window", state[0], want_state[0])
    used = table.view(-1).long()
    untouched = torch.ones(slots, dtype=torch.bool, device=DEVICE)
    untouched[used] = False
    assert_bitwise("untouched slots", state[1][untouched], base[1][untouched])
    # the accepted states a = 1 .. q (either state protocol: kda_protocol)
    state_error = relative_error(
        accepted_states(state[1], table), accepted_states(want_state[1], table)
    )
    assert state_error < 2e-7, state_error  # FP32 order; KdaSplit's math: ~2.1e-3
    torch.testing.assert_close(out.float(), want.float(), rtol=1e-2, atol=1e-2)
    off = (bits(out) != bits(want)).sum().item()
    assert off <= max(4, out.numel() // 4000), f"{off} of {out.numel()} differ"
    out_error = relative_error(out, want)
    assert out_error < 2e-4, out_error  # KdaSplit's math: ~3.4e-3


@pytest.mark.parametrize(
    "q,requests", [(4, 16), (4, 128), (8, 12), (8, 64)], ids=lambda v: str(v)
)
@pytest.mark.parametrize("kind", ["packed", "loop"])
def test_packed_and_loop_equal_wide(monkeypatch, q, requests, kind):
    # stock-format kernels compared with each other (no record forms: the stock
    # protocol)
    monkeypatch.setattr(prepared, "RECORDS", False)
    attention = kda_attention()
    slots = requests * q + 1
    base = caches(slots, q)
    table, accepted = spec_inputs(requests, q, slots)
    projected = projected_rows(requests * q)
    got = run(
        core_of(attention, requests, q, kind, base, monkeypatch),
        projected, base, table, accepted,
    )  # fmt: skip
    want = run(
        core_of(attention, requests, q, "wide", base, monkeypatch),
        projected, base, table, accepted,
    )  # fmt: skip
    assert_bitwise("output", got[0], want[0])
    assert_bitwise("recurrent state", got[1][1], want[1][1])
    assert_bitwise("conv state", got[1][0], want[1][0])


# Feed vs LoopStock (q4): one item per CTA (B16 / B35), CTA ranges across a head
# boundary and two to four items per CTA (B41, C256's B90 / B140, B256).
FEED_SHAPES = [(4, 16), (4, 35), (4, 41), (4, 90), (4, 140), (4, 256)]


@pytest.mark.parametrize("q,requests", FEED_SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("pad", [False, True], ids=["live", "padded"])
def test_feed_equals_loopstock(monkeypatch, q, requests, pad):
    attention = kda_attention()
    slots = requests * q + 1
    base = caches(slots, q)
    table, accepted = spec_inputs(requests, q, slots)
    if pad:  # every third request is padding
        padded = torch.arange(requests, device=DEVICE) % 3 == 1
        table[padded] = -1
        accepted[padded] = 0
    projected = projected_rows(requests * q)
    got = run(
        core_of(attention, requests, q, "feed", base, monkeypatch),
        projected, base, table, accepted,
    )  # fmt: skip
    want = run(
        core_of(attention, requests, q, "loopstock", base, monkeypatch),
        projected, base, table, accepted,
    )  # fmt: skip
    assert_bitwise("output", got[0], want[0])
    assert_bitwise("recurrent state", got[1][1], want[1][1])
    assert_bitwise("conv state", got[1][0], want[1][0])


# HalfStock vs LoopStock: its production rows (q8 B16 / B17), a short batch (B4), and
# q4 / odd q (the conv window is written after both halves read its taps: at q4 / q5
# an early writer raced the other half's tap loads before that fix).
HALF_SHAPES = [(8, 16), (8, 17), (8, 11), (8, 15), (8, 4), (4, 16), (5, 8)]


@pytest.mark.parametrize("q,requests", HALF_SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("pad", [False, True], ids=["live", "padded"])
@pytest.mark.parametrize("kind", ["halfstock", "halfscratch"])  # DSMEM pair / scratch
def test_half_equals_loopstock(monkeypatch, q, requests, pad, kind):
    # the stock-format kernels (HalfPair's DSMEM / HalfStock's scratch exchange) vs
    # LoopStock; their record form (HalfDefer) is checked by the record-protocol runs
    monkeypatch.setattr(prepared, "RECORDS", False)
    attention = kda_attention()
    slots = requests * q + 1
    base = caches(slots, q)
    table, accepted = spec_inputs(requests, q, slots)
    if pad:  # every third request is padding
        padded = torch.arange(requests, device=DEVICE) % 3 == 1
        table[padded] = -1
        accepted[padded] = 0
    projected = projected_rows(requests * q)
    half = core_of(attention, requests, q, kind, base, monkeypatch)
    want = run(
        core_of(attention, requests, q, "loopstock", base, monkeypatch),
        projected, base, table, accepted,
    )  # fmt: skip
    for _ in range(2):  # the second call: counters re-armed by the first
        got = run(half, projected, base, table, accepted)
        assert_bitwise("output", got[0], want[0])
        assert_bitwise("recurrent state", got[1][1], want[1][1])
        assert_bitwise("conv state", got[1][0], want[1][0])
    # scratch: two arrivals per live item and call, none for a padding request; the
    # DSMEM pair never touches the counters
    counts = set(half.halves[(requests, q)][1].tolist())
    if kind == "halfscratch":
        assert counts <= {0, 4} and 4 in counts, counts
    else:
        assert counts == {0}, counts


def test_half_policy_rows(monkeypatch):
    """q8 B11-17 run HalfStock (the DSMEM pair) for an FP32 state; a BF16 state never
    does. FP32_LOOP's served rows (TP16 q8 B9-23: LoopStock) take precedence, so the
    FP32_HALF rows are read with that table empty."""
    for requests in range(9, 24):
        assert prepared.verify_kernel(requests, 8, RUBIN, False) == "loopstock"
    monkeypatch.setattr(prepared, "FP32_LOOP", {})
    for requests in range(11, 18):
        assert prepared.verify_kernel(requests, 8, RUBIN, False) == "halfstock"
        assert prepared.verify_kernel(requests, 8, RUBIN, True) != "halfstock"
    for requests in (9, 10, 18, 32, 64):
        assert prepared.verify_kernel(requests, 8, RUBIN, False) != "halfstock"


def test_feed_refuses_long_verify():
    """Its operand buffers fit shared memory up to q = 4 (the policy has no q8 row)."""
    with pytest.raises(AssertionError, match="KdaVerifyFeed"):
        prepared.KdaVerifyFeed(HEADS, 64, 0, False, (1, 8, 0, 1), 8, False)
    assert prepared.verify_kernel(64, 8, RUBIN, False) == "loopstock"


@pytest.mark.parametrize("kind", ["loopstock", "feed", "loop", "kdasplit"])
def test_loop_padding_requests(monkeypatch, kind):
    """Every third request is padding (slots -1): zero outputs, no cache
    writes, and the live requests' results equal a batch of the live ones alone."""
    # KdaSplit: 48 and the 32 live requests share one schedule (its lanes per row set
    # the reduction order)
    q, requests = 4, 48 if kind == "kdasplit" else 96
    attention = kda_attention()
    slots = requests * q + 1
    base = caches(slots, q)
    table, accepted = spec_inputs(requests, q, slots)
    projected = projected_rows(requests * q)
    padded = torch.arange(requests, device=DEVICE) % 3 == 1
    table[padded] = -1
    # vLLM pads accepted counts with 1; the loop kernels also take 0 (KdaSplit reads
    # slot accepted - 1)
    accepted[padded] = 1 if kind == "kdasplit" else 0
    live = ~padded
    got, state = run(
        core_of(attention, requests, q, kind, base, monkeypatch),
        projected, base, table, accepted,
    )  # fmt: skip
    rows = got.view(requests, q, DIM)
    assert not rows[padded].any(), "padding rows output zeros"
    n = int(live.sum())
    alone_projected = projected.view(requests, q, PITCH)[live].reshape(n * q, PITCH)
    alone, alone_state = run(
        core_of(attention, n, q, kind, base, monkeypatch),
        alone_projected.contiguous(), base, table[live].contiguous(),
        accepted[live].contiguous(),
    )  # fmt: skip
    assert_bitwise("live outputs", rows[live].reshape(n * q, DIM), alone)
    assert_bitwise("recurrent state", state[1], alone_state[1])
    assert_bitwise("conv state", state[0], alone_state[0])


# LoopDefer4 (4 rows per thread) vs LoopDefer: one item per CTA (B32), two (B64),
# CTA ranges across a head boundary (B40 / B100), short (B12); two verify steps so
# the second folds the first's real records.
ROWS4_SHAPES = [(8, 12), (8, 32), (8, 40), (8, 64), (8, 100)]


@pytest.mark.parametrize("q,requests", ROWS4_SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("pad", [False, True], ids=["live", "padded"])
def test_loopdefer4_equals_loopdefer(monkeypatch, q, requests, pad):
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda.verify_defer import (  # noqa: E501
        KdaVerifyLoopDefer,
        KdaVerifyLoopDefer4,
    )

    attention = kda_attention()
    slots = requests * q + 1
    base = caches(slots, q)
    table, accepted = spec_inputs(requests, q, slots)
    if pad:  # every third request is padding
        padded = torch.arange(requests, device=DEVICE) % 3 == 1
        table[padded] = -1
        accepted[padded] = 0
    start = (base[0], record_input(base[1].clone(), table, accepted))
    steps = [projected_rows(requests * q, seed=s) for s in (4, 5)]
    second = spec_inputs(requests, q, slots, seed=3)[1]
    if pad:
        second[padded] = 0

    def two_steps(kind):
        forms = {
            k: (kind if v in (KdaVerifyLoopDefer, KdaVerifyLoopDefer4) else v)
            for k, v in prepared.RECORD_FORMS.items()
        }
        monkeypatch.setattr(prepared, "RECORD_FORMS", forms)
        core = core_of(attention, requests, q, "loopstock", start, monkeypatch)
        index = prepared.WIDE_NAMES.index("loopstock")
        with monkeypatch.context() as patch:
            patch.setattr(prepared, "wide_kind", lambda *args, **kwargs: index)
            schedule = prepared.schedule_of(HEADS, requests, 0, q, RUBIN, False)
            options = (HEADS, requests, 0, False, schedule, q, False)
            assert type(prepared.make_kernel(options, RUBIN)) is kind
        out0, state = run(core, steps[0], start, table, accepted)
        out1, state = run(core, steps[1], state, table, second)
        return out0, out1, state

    want = two_steps(KdaVerifyLoopDefer)
    got = two_steps(KdaVerifyLoopDefer4)
    assert_bitwise("step 0 output", got[0], want[0])
    assert_bitwise("step 1 output", got[1], want[1])
    assert_bitwise("recurrent state + records", got[2][1], want[2][1])
    assert_bitwise("conv state", got[2][0], want[2][0])
