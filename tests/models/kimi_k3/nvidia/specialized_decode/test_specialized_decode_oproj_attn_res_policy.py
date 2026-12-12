# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 specialized decode: AttnRes, o-projection and their exchanges, the host
side (no GPU).

- `oproj.prepared`: the Rubin (compute capability 10.7) schedule tables are off on
  every other device; `compile_oproj` routes each kind to its own cache with the
  arguments that kind reads (the wide and row-owner producers included);
  `compile_oproj_l1` compiles its own kernel for the carve-out attribute;
  `bind_ahead` leaves out rows that may run another fused variant, and
  `enable_lamport` leaves out the statistics rows.
- `attn_res.prepared`: `choose` per wide shape, the token-batched rows, and the ring
  launches that read precomputed statistics and also re-arm the WS_XPOLL x rows.
- `runtime.decode.SpecializedDecode.prepare_ws_xpoll`: off on every device but
  Rubin, the served Rubin rows (B8), and the wiring when a batch is listed.
"""

import functools
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res import (
    prepared as attn_res_prepared,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.oproj import (
    prepared as oproj_prepared,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.shapes import (
    Context,
    Path,
    Shape,
)

pytestmark = pytest.mark.cpu_test

CPU = torch.device("cpu")


@pytest.fixture
def capability(monkeypatch):
    """Set the device's compute capability the tables read."""

    def set_capability(cap):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cap)

    return set_capability


# ------------------------------------------------------------ o-projection tables


@pytest.mark.parametrize("cap", [(10, 0), (10, 3)])
def test_rubin_tables_off_elsewhere(capability, cap):
    capability(cap)
    for b in range(1, 65):
        assert not oproj_prepared.shared_x(16, b, CPU)
        assert not oproj_prepared.drain(16, b, CPU)
        assert not oproj_prepared.prefer_l1(16, b, CPU)
        assert not oproj_prepared.oproj_vote(16, b, CPU)
        assert not oproj_prepared.twoshot_batched(16, b, CPU)
        assert not oproj_prepared.producer_reduce(16, b, CPU)
        assert oproj_prepared.consumer_carveout(16, b, CPU) is None
        assert oproj_prepared.producer_carveout(16, b, CPU) is None
        assert oproj_prepared.producer_ring(16, b, CPU) == (False, 1)
        assert oproj_prepared.oneshot_ring(16, b, CPU) == (False, 1)
        # the upstream fused schedule: TP16 B<=8, MLA from B5
        assert oproj_prepared.fused_schedule(16, b, False, CPU) == (b <= 8)
        assert oproj_prepared.fused_schedule(16, b, True, CPU) == (5 <= b <= 8)
        assert not oproj_prepared.fused_schedule(8, b, False, CPU)


def test_rubin_tables(capability):
    capability((10, 7))
    # B1-4 KDA run the split pair on Rubin (fused_schedule docstring)
    assert not oproj_prepared.fused_schedule(16, 4, False, CPU)
    assert oproj_prepared.fused_schedule(16, 5, False, CPU)
    assert [b for b in range(1, 65) if oproj_prepared.shared_x(16, b, CPU)] == [
        5,
        6,
        7,
        8,
    ]
    assert oproj_prepared.drain(16, 8, CPU) and not oproj_prepared.drain(16, 7, CPU)
    assert oproj_prepared.consumer_carveout(16, 32, CPU) == 100
    # TP16 17-40 rows: the served K31CH_CONSUMER_CARVEOUT
    carve = [b for b in range(1, 65) if oproj_prepared.consumer_carveout(16, b, CPU)]
    assert carve == [*range(17, 41), 64]
    assert oproj_prepared.consumer_carveout(8, 33, CPU) is None
    assert oproj_prepared.producer_carveout(8, 40, CPU) == 80
    assert oproj_prepared.producer_ring(16, 64, CPU) == (True, 4)
    # x multicast needs whole 8-row slices per cluster CTA: 20 rows -> 24, not 32
    assert oproj_prepared.producer_ring(16, 20, CPU) == (True, 1)
    assert oproj_prepared.oneshot_ring(16, 16, CPU) == (True, 2)
    assert oproj_prepared.oneshot_ring(16, 8, CPU) == (False, 1)


@pytest.mark.parametrize("cap", [(10, 0), (10, 3)])
def test_warp_push_off_elsewhere(capability, cap):
    capability(cap)
    assert not any(oproj_prepared.oproj_warp_push(16, b, CPU) for b in range(1, 65))


def test_warp_push_rubin(capability):
    """The dev branch's K31CH_OPROJ_WARP_PUSH=8-16:1 (served), now the (10, 7) row."""
    capability((10, 7))
    on = [b for b in range(1, 65) if oproj_prepared.oproj_warp_push(16, b, CPU)]
    assert on == list(range(8, 17))
    assert not any(oproj_prepared.oproj_warp_push(8, b, CPU) for b in range(1, 65))


def test_oproj_choose():
    ctx = lambda arch: Context(  # noqa: E731
        arch, 16, 0, 16, 212, 8, 1024, 1 << 17, False
    )
    for rows in (1, 8, 64):
        assert oproj_prepared.choose(Shape(rows, 8), ctx("rubin")).path is Path.GENERIC
    assert oproj_prepared.choose(Shape(128, 8), ctx("gb300")) is None
    wide = oproj_prepared.choose(Shape(72, 8), ctx("rubin"))
    assert wide.path is Path.GENERIC and wide.tactic == ("rows", 80)
    assert oproj_prepared.choose(Shape(256, 8), ctx("rubin")).tactic == ("rows", 96)
    assert oproj_prepared.choose(Shape(512, 8), ctx("rubin")).tactic == ("rows", 64)


# ------------------------------------------------------- o-projection compiles


@pytest.fixture
def kinds(monkeypatch):
    """Each per-kind compile replaced by a recorder (cached like the real ones)."""
    calls = []

    def recorder(name):
        @functools.cache
        def compile_kind(*args):
            calls.append((name, args))
            return (name, args)

        return compile_kind

    for name in (
        "_compile_owners_producer",
        "_compile_owners_consumer",
        "_compile_wide_producer",
        "_compile_producer",
        "_compile_consumer",
        "_compile_fused",
    ):
        monkeypatch.setattr(oproj_prepared, name, recorder(name))
    return calls


def test_compile_oproj_routes_kinds(kinds):
    shape = (768, 8, 16, 3, True, False)  # k, batch, tp, nb, delta, mla
    compile_oproj = oproj_prepared.compile_oproj
    assert compile_oproj("producer", *shape)[0] == "_compile_producer"
    assert compile_oproj("producer_umma", *shape)[1][0] == "producer_umma"
    wide = compile_oproj("producer", 768, 128, 16, 3, True, False, cap=256, chunk=96)
    assert wide == ("_compile_wide_producer", (768, 128, 16, 256, 96))
    owners = compile_oproj("producer_owners", 768, 256, 16, 3, True, False, cap=16)
    assert owners == ("_compile_owners_producer", (768, 256, 16, 16))
    consumer = compile_oproj("consumer_owners", 768, 256, 16, 3, True, False, cap=16)
    assert consumer == ("_compile_owners_consumer", (16, 3, True, 16))
    # consumer groups: 4 up to 32 rows one-shot, 1 above or two-shot
    assert compile_oproj("consumer", *shape)[1][6] == 4
    assert compile_oproj("consumer", 768, 64, 16, 3, True, False)[1][6] == 1
    assert compile_oproj("consumer", *shape, False, 64, True)[1][6] == 1
    # the consumer reads no K, rows or MLA flag: layers share one compile
    before = len(kinds)
    compile_oproj("consumer", 1536, 8, 16, 3, True, True)
    assert len(kinds) == before
    fused = compile_oproj("fused", *shape, ahead=8, drain=True)
    assert fused[1][:8] == (768, 8, 16, 3, True, False, 64, 8)
    assert fused[1][10] is True  # drain


def test_compile_oproj_fresh_fused_is_uncached(kinds):
    shape = (768, 8, 16, 3, True, False)
    first = oproj_prepared.compile_oproj("fused", *shape)
    count = len(kinds)
    assert oproj_prepared.compile_oproj("fused", *shape) is first
    assert len(kinds) == count
    fresh = oproj_prepared.compile_oproj("fused", *shape, fresh=True)
    assert len(kinds) == count + 1 and fresh == first and fresh is not first


def test_compile_oproj_l1_own_kernel(kinds, monkeypatch):
    carved = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        oproj_prepared,
        "prepare_shared_carveout",
        lambda code, device, value: carved.append((code, device, value)),
    )
    oproj_prepared.compile_oproj_l1.cache_clear()
    shape = (768, 8, 16, 3, True, False)
    shared = oproj_prepared.compile_oproj("fused", *shape)
    own = oproj_prepared.compile_oproj_l1("fused", *shape)
    assert own is not shared and carved == [(own, 0, 0)]
    assert oproj_prepared.compile_oproj_l1("fused", *shape) is own  # cached
    oproj_prepared.compile_oproj_l1.cache_clear()


def _oproj_with_fused(rows):
    op = oproj_prepared.PreparedOproj.__new__(oproj_prepared.PreparedOproj)
    tail = (64, False, False, False, False, False, False, False, 1, False)
    op.fused_args = {
        b: (("fused", 768, b, 16, 3, True, False, False, *tail), {}) for b in rows
    }
    op.codes = {b: (f"code{b}",) for b in rows}
    op.ahead, op.ahead_views = {}, ()
    op.after_head, op.polled, op.head_polled = {}, {}, {}
    op.lamport, op.lamport_storage = {}, None
    op.fused_made = {id(op.codes[b]): (op.codes[b], None, (), {}) for b in rows}
    return op


def _target():
    norm = SimpleNamespace(weight=torch.ones(7168), variance_epsilon=1e-6)
    return SimpleNamespace(
        self_attention_res_norm=norm,
        self_attention_res_proj=SimpleNamespace(weight=torch.ones(1, 7168)),
    )


def test_bind_ahead_skips_variant_rows(monkeypatch):
    op = _oproj_with_fused(range(5, 9))
    op.after_head = {8: ("l1",)}  # behind KdaHead: no statistics kernel
    op.polled = {7: ("polled",)}
    compiled = []
    monkeypatch.setattr(
        oproj_prepared,
        "compile_oproj",
        lambda *a, **k: compiled.append((a, k)) or "ahead",
    )
    monkeypatch.setattr(oproj_prepared, "to_cute", lambda t: t)
    mixture, scal = torch.zeros(8, 7168), torch.zeros(8, 2)
    assert op.bind_ahead(_target(), mixture, scal, {5, 6, 7, 8}) == (5, 6)
    assert [k for _, k in compiled] == [{"ahead": 8}] * 2


def test_enable_lamport_skips_statistics_rows(monkeypatch):
    op = _oproj_with_fused(range(5, 9))
    op.ahead = {8: "ahead"}
    twins = []
    for codes in op.codes.values():
        compile_fn = lambda *a, **k: twins.append(k) or "twin"  # noqa: E731
        op.fused_made[id(codes)] = (codes, compile_fn, (), {})
    storage = torch.zeros(2, 8, 7168)
    assert op.enable_lamport({7, 8}, storage) == {7}
    assert twins == [{"lamport": True}]


# ------------------------------------------------------------------- AttnRes


def test_attn_res_choose():
    ctx = Context("rubin", 16, 0, 16, 212, 8, 1024, 1 << 17, False)
    plain = attn_res_prepared.choose(Shape(256, 8), ctx)
    assert plain.path is Path.GENERIC and plain.tactic == "plain"  # SHARDED empty
    assert attn_res_prepared.choose(Shape(384, 8), ctx).path is Path.STOCK
    assert attn_res_prepared.choose(Shape(2048, 4), ctx).path is Path.STOCK


def test_attn_res_rows_tokens():
    assert attn_res_prepared.rows_tokens(192) == 1
    assert attn_res_prepared.rows_tokens(193) == 2
    assert attn_res_prepared.rows_tokens(256) == 2
    assert attn_res_prepared.rows_tokens(257) == 1


def _attn_res(monkeypatch):
    prepared = attn_res_prepared.PreparedAttnRes.__new__(
        attn_res_prepared.PreparedAttnRes
    )
    prepared.code, prepared.views, prepared.eps = "code", ("v",), ("e0", "e1")
    prepared.ring = ("ring", "ring_view", (2, 64))
    prepared.aux = ("aux", "aux_ring", None)
    prepared.stats = prepared.shard = prepared.xrearm = None
    prepared.stats_rearm, prepared.stats_cap = [None] * 4, 0
    compiled = []

    def compile_variant(slots, cap, aux=False, out_mc=False, tokens=1, **k):
        compiled.append((slots, cap, aux, k))
        return f"c{len(compiled) - 1}"

    monkeypatch.setattr(prepared, "_compile", compile_variant)
    monkeypatch.setattr(attn_res_prepared, "to_cute", lambda t: ("cute", t.shape))
    launched = []

    def launch(code, source, prefix, blocks, out, aux=None, stats=(), tail=()):
        launched.append((code, source, bool(stats), len(tail)))
        return out

    monkeypatch.setattr(prepared, "_launch", launch)
    return prepared, compiled, launched


@pytest.mark.parametrize("statistics_first", [True, False])
def test_attn_res_rearm_with_statistics(monkeypatch, statistics_first):
    """A ring row bound to both the precomputed statistics and the WS_XPOLL re-arm
    runs a code doing both, whichever binder came first; others keep their code."""
    prepared, compiled, launched = _attn_res(monkeypatch)
    mixture, scal = torch.zeros(8, 7168), torch.zeros(8, 2)
    buffer = torch.zeros(8, 7168)
    binders = [
        lambda: prepared.bind_statistics(mixture, scal, (5, 8)),
        lambda: prepared.bind_rearm(buffer, (8, 4)),
    ]
    for bind in binders if statistics_first else binders[::-1]:
        bind()
    both = [c for c in compiled if c[3].get("rearm") and c[3].get("stats")]
    assert [(c[0], c[1], c[2]) for c in both] == [(2, 64, False), (2, 64, True)]
    assert all(c[3]["ring"] for c in both)
    rows = {r: torch.empty(r, 1) for r in (4, 5, 8, 6)}
    for r, t in rows.items():
        prepared.run_ring(t, t, t)
    got = {r: entry for r, entry in zip(rows, launched)}
    assert got[8][2] and got[8][3] == 2 and got[8][0] == prepared.stats_rearm[1]
    assert got[5][2] and got[5][3] == 0  # statistics only
    assert not got[4][2] and got[4][3] == 2  # re-arm only
    assert got[6] == ("ring", "ring_view", False, 0)


# -------------------------------------------------------------- WS_XPOLL wiring


def _decode_stub(batches, moe_layers, served=None):
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.prepared import (
        PreparedMoE,
    )

    layers = [
        SimpleNamespace(layer_idx=i, is_moe_layer=i in moe_layers) for i in range(4)
    ]
    calls = []
    feed_forward, fused_before, attention = {}, {}, {}
    for layer in layers:
        i = layer.layer_idx
        output = oproj_prepared.PreparedOproj.__new__(oproj_prepared.PreparedOproj)

        def enable_lamport(b, box, i=i):
            calls.append(("oproj", i))
            return set(served if served is not None else b)

        output.enable_lamport = enable_lamport
        attention[i] = SimpleNamespace(output=output)
        if not layer.is_moe_layer:
            continue
        moe = PreparedMoE.__new__(PreparedMoE)
        moe.front = SimpleNamespace(
            enable_ws_xpoll=lambda b, box, i=i: calls.append(("front", i)) or set(b)
        )
        feed_forward[i] = moe
        after = SimpleNamespace(
            ring=("ring",),
            bind_rearm=lambda buf, b, i=i: calls.append(("rearm", i, tuple(b))),
        )
        fused_before[i] = after
    decode = SimpleNamespace(
        batches=batches, layers=layers, feed_forward=feed_forward,
        fused_before=fused_before, attention=attention, device=CPU,
    )  # fmt: skip
    return decode, calls


@pytest.mark.parametrize("cap", [(10, 0), (10, 3)])
def test_ws_xpoll_off_elsewhere(capability, cap):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.decode import (
        SpecializedDecode,
    )

    capability(cap)
    decode, calls = _decode_stub((1, 8, 16), {1, 3})
    SpecializedDecode.prepare_ws_xpoll(decode)
    assert decode.x_poll == {} and calls == []
    assert not hasattr(decode, "x_poll_box")


def test_ws_xpoll_rubin_rows(capability):
    """The served K31CH_WS_XPOLL=8:1: B8 (the direct-x front) on Rubin."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.front import (
        ws_xpoll_batches,
    )

    capability((10, 7))
    assert ws_xpoll_batches((1, 4, 8, 16, 64), CPU) == {8}


def test_ws_xpoll_wiring(monkeypatch):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import decode as mod

    monkeypatch.setattr(mod, "ws_xpoll_batches", lambda batches, device: {8})
    decode, calls = _decode_stub((1, 8, 16), {1, 3})
    mod.SpecializedDecode.prepare_ws_xpoll(decode)
    assert set(decode.x_poll) == {8}
    box = decode.x_poll_box
    assert box.shape == (2, 8, 7168)
    assert (box.view(torch.int32) == -0x80000000).all()
    # MoE layer o polls buffer o % 2; the AttnRes after it re-arms that buffer
    assert decode.x_poll[8][1].data_ptr() == box[0].data_ptr()
    assert decode.x_poll[8][3].data_ptr() == box[1].data_ptr()
    assert ("rearm", 1, (8,)) in calls and ("rearm", 3, (8,)) in calls
    # a layer whose o-projection serves no Lamport kernel turns it off everywhere
    decode, calls = _decode_stub((1, 8, 16), {1, 3}, served=())
    mod.SpecializedDecode.prepare_ws_xpoll(decode)
    assert decode.x_poll == {} and not any(c[0] == "rearm" for c in calls)
