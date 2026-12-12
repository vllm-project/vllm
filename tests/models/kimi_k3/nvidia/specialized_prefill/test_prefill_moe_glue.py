# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill model glue of the sm107_specialized backend around the MegaMoE (CPU):

- the MegaMoE front overlap (router + top-k beside the latent down GEMM, the
  shared experts on their own stream) from 4096-token prefill chunks, only with
  the prefill backend, never with a collective on the side stream or under CUDA
  graph capture;
- the MoE side of prefill AttnRes dataflow C (`forward_resid`: the shared
  down_proj adds into the prefix, the latent up-projection beta-adds into it)
  and its step policy;
- the DSpark aux capture under dataflow C (`_aux_copy_keeps_prefix`);
- the post-attention MXFP8 AttnRes and the GEMM-AR workspace copy at AttnRes
  block-write layers;
- the packed MoE GEMMs' gating (TP1 only) and the per-layer decision reset.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.cpu_test


def _fake_mlp(**attrs):
    from vllm.models.kimi_k3.nvidia import model as km

    mlp = km.KimiMLP.__new__(km.KimiMLP)
    nn.Module.__init__(mlp)
    defaults = dict(
        shard_sequence_parallel=False,
        gemm_rs_ar=None,
        down_proj=SimpleNamespace(tp_size=1, reduce_results=False),
    )
    defaults.update(attrs)
    for name, value in defaults.items():
        object.__setattr__(mlp, name, value)
    return mlp


def _moe(**attrs):
    stream = object()
    ns = SimpleNamespace(
        specialized_prefill=True,
        use_mega_moe=True,
        _down_proj_stream="aux",
        _prefill_shared_side_stream=stream,
        _shared_overlap=False,
        shared_experts=_fake_mlp(),
        routed_expert_down_proj=object(),
    )
    for name, value in attrs.items():
        setattr(ns, name, value)
    return ns


def test_router_down_proj_overlap_thresholds():
    from vllm.models.kimi_k3.nvidia import model as km

    pick = km.KimiMoE._down_proj_stream_for
    assert km._ROUTED_DOWN_PROJ_STREAM_PREFILL_TOKENS == 4096
    for backend in (False, True):
        moe = _moe(specialized_prefill=backend)
        assert pick(moe, 1) == "aux"
        assert pick(moe, km._ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD) == "aux"
        assert pick(moe, 257) is None
        assert pick(moe, 4095) is None
        want = "aux" if backend else None
        assert pick(moe, 4096) == want
        assert pick(moe, 16384) == want
    # Not a MegaMoE: the stock decode-only overlap.
    assert km.KimiMoE._down_proj_stream_for(_moe(use_mega_moe=False), 8192) is None


def test_prefill_shared_stream_policy():
    from vllm.models.kimi_k3.nvidia import model as km

    side = km.KimiMoE._prefill_shared_stream
    moe = _moe()
    stream = moe._prefill_shared_side_stream
    assert side(moe, 4095) is None
    assert side(moe, 4096) is stream
    assert side(moe, 16384) is stream
    # Without the prefill backend the side stream is never built.
    no_stream = SimpleNamespace(**{**vars(moe), "_prefill_shared_side_stream": None})
    assert side(no_stream, 16384) is None
    # The SP shared-expert overlap keeps its own stream.
    assert side(_moe(_shared_overlap=True), 16384) is None
    assert side(_moe(routed_expert_down_proj=None), 16384) is None
    assert side(_moe(shared_experts=None), 16384) is None
    # A shared expert that issues a collective stays on the main stream.
    for mlp in (
        _fake_mlp(shard_sequence_parallel=True),
        _fake_mlp(gemm_rs_ar=object()),
        _fake_mlp(down_proj=SimpleNamespace(tp_size=8, reduce_results=True)),
    ):
        assert side(_moe(shared_experts=mlp), 16384) is None
    # A TP-sharded partial without a reduction (the caller reduces) may overlap.
    mlp = _fake_mlp(down_proj=SimpleNamespace(tp_size=8, reduce_results=False))
    moe = _moe(shared_experts=mlp)
    assert side(moe, 16384) is moe._prefill_shared_side_stream


def test_prefill_shared_stream_off_during_graph_capture(monkeypatch):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.models.kimi_k3.nvidia import model as km

    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "is_active", classmethod(lambda c: True)
    )
    assert km.KimiMoE._prefill_shared_stream(_moe(), 16384) is None


def test_moe_forward_resid_adds_into_the_prefix():
    """Dataflow C, MoE side: the shared expert's down_proj adds into the prefix
    (`forward_resid`), the latent up-projection beta-adds the routed output into
    the same tensor, and the layer returns the prefix."""
    from vllm.models.kimi_k3.nvidia import model as km

    calls = []
    prefix = torch.zeros(4, 8)
    hidden = torch.randn(4, 8)
    mxfp8 = object()

    def forward_resid(x, p):
        calls.append(("shared", x, p))
        p.add_(1.0)
        return p

    shared = _fake_mlp()
    object.__setattr__(shared, "forward_resid", forward_resid)

    def transform(routed, residual=None):
        calls.append(("up", routed, residual))
        return residual.add_(routed)

    routed = torch.full((4, 8), 2.0)
    moe = SimpleNamespace(
        moe_token_shard=False,
        _packed_moe=None,
        use_mega_moe=True,
        shared_experts=shared,
        routed_output_transform=transform,
        _shared_mxfp8_input=lambda: False,
        _prefill_shared_stream=lambda n: None,
        _maybe_overlap_router_and_down_proj=lambda h, q: ("lat", "w", "ids"),
        _routed_experts=lambda h, w, ids: routed,
    )
    out = km.KimiMoE.forward(moe, hidden, shared_mxfp8_input=mxfp8, resid_prefix=prefix)
    assert out.data_ptr() == prefix.data_ptr()
    assert calls[0][0] == "shared" and calls[0][1] is mxfp8 and calls[0][2] is prefix
    assert calls[1][0] == "up" and calls[1][2] is prefix
    torch.testing.assert_close(prefix, torch.full((4, 8), 3.0))


def test_mlp_forward_resid_needs_the_resid_gemm(monkeypatch):
    from vllm.models.kimi_k3.nvidia import model as km
    from vllm.models.kimi_k3.nvidia.specialized_prefill import attn_res_resid

    mlp = _fake_mlp(_prefill_situ=None)
    object.__setattr__(mlp, "gate_up_proj", lambda x: (x, None))
    object.__setattr__(mlp, "_act_mxfp8", lambda g: "qa")
    prefix = torch.zeros(2, 4)
    monkeypatch.setattr(attn_res_resid, "gemm_for", lambda linear: None)
    with pytest.raises(RuntimeError):
        km.KimiMLP.forward_resid(mlp, torch.zeros(2, 4), prefix)
    seen = {}

    class Gemm:
        def add_into(self, qa, p):
            seen.update(qa=qa, p=p)
            return p

    monkeypatch.setattr(attn_res_resid, "gemm_for", lambda linear: Gemm())
    assert km.KimiMLP.forward_resid(mlp, torch.zeros(2, 4), prefix) is prefix
    assert seen == {"qa": "qa", "p": prefix}


def test_decoder_layer_gates_the_moe_producer_on_rows(monkeypatch):
    from vllm.models.kimi_k3.nvidia import model as km
    from vllm.models.kimi_k3.nvidia.specialized_prefill import (
        attn_res_dielocal,
        attn_res_lp,
    )
    from vllm.models.kimi_k3.nvidia.specialized_prefill import attn_res_resid as rr

    monkeypatch.setattr(attn_res_lp, "active", lambda *a: True)
    monkeypatch.setattr(attn_res_dielocal, "is_prefix", lambda *a: True)
    producer = km.KimiDecoderLayer._resid_mlp
    for cap in (True, False):
        layer = SimpleNamespace(specialized_prefill=True, _resid_mlp_cap=cap)
        for rows, want in ((1024, False), (rr.MIN_ROWS - 1, False), (rr.MIN_ROWS, cap)):
            prefix = torch.empty(rows, 8, dtype=torch.bfloat16)
            assert producer(layer, prefix, prefix) is want, (cap, rows)
    big = torch.empty(16384, 8, dtype=torch.bfloat16)
    layer = SimpleNamespace(specialized_prefill=False, _resid_mlp_cap=True)
    assert producer(layer, big, big) is False
    layer = SimpleNamespace(specialized_prefill=True, _resid_mlp_cap=True)
    assert producer(layer, None, big) is False
    monkeypatch.setattr(attn_res_lp, "active", lambda *a: False)
    assert producer(layer, big, big) is False


def test_aux_capture_keeps_the_dataflow_c_prefix(monkeypatch):
    """An AttnRes call writing the DSpark aux capture: without a delta on the
    die-local prefix (dataflow C) the capture is a copy and the prefix stays;
    with a delta the updated prefix moves to the capture."""
    from vllm.models.kimi_k3.nvidia import model as km
    from vllm.models.kimi_k3.nvidia.specialized_prefill import (
        attn_res_dielocal,
        attn_res_lp,
    )

    monkeypatch.setattr(attn_res_lp, "active", lambda *a: True)
    monkeypatch.setattr(attn_res_dielocal, "is_prefix", lambda *a: True)
    monkeypatch.setattr(attn_res_dielocal, "prefix_out", lambda *a: None)
    monkeypatch.setattr(
        attn_res_lp,
        "attn_res",
        lambda prefix, *a, **k: (torch.zeros_like(prefix), None),
    )
    layer = SimpleNamespace(specialized_prefill=True)
    prefix, capture, blocks = torch.randn(4, 8), torch.empty(4, 8), torch.empty(4, 2, 8)
    kwargs = dict(num_blocks=2, block_write_idx=-1, output_norm_eps=1e-6, call=3)
    args = (None, None, torch.ones(8))
    _, kept = km.KimiDecoderLayer._attn_res(
        layer, prefix, None, blocks, *args, prefix_out=capture, **kwargs
    )
    assert kept is prefix
    _, moved = km.KimiDecoderLayer._attn_res(
        layer, prefix, torch.randn(4, 8), blocks, *args, prefix_out=capture, **kwargs
    )
    assert moved is capture
    monkeypatch.setattr(attn_res_dielocal, "is_prefix", lambda *a: False)
    assert not km._aux_copy_keeps_prefix(prefix, None, blocks)


@pytest.mark.parametrize("block_write", [False, True])
@pytest.mark.parametrize("attn_resid", [False, True])
def test_post_attention_mxfp8_attn_res(monkeypatch, block_write, attn_resid):
    """The post-attention AttnRes with the BF16 and MXFP8 outputs: no delta at
    block-write layers and under dataflow C; a GEMM-AR workspace view that
    becomes the prefix at a block-write layer is copied first."""
    from vllm.models.kimi_k3.nvidia import model as km
    from vllm.models.kimi_k3.nvidia.specialized_prefill import (
        attn_res_dielocal,
        attn_res_lp,
    )

    seen = {}

    def lp(prefix, delta, blocks, call, nb, widx, onw, oeps, **kw):
        seen.update(prefix=prefix, delta=delta, call=call, nb=nb, widx=widx, **kw)
        return torch.zeros_like(prefix), "qa"

    monkeypatch.setattr(attn_res_lp, "active", lambda *a: True)
    monkeypatch.setattr(attn_res_lp, "attn_res", lp)
    monkeypatch.setattr(attn_res_dielocal, "prefix_out", lambda *a: None)
    owned = []
    monkeypatch.setattr(km, "_gemm_ar_owns", lambda t: owned.append(t) or True)
    norm = SimpleNamespace(weight=torch.ones(8), variance_epsilon=1e-6)
    layer = SimpleNamespace(
        is_block_write_layer=block_write,
        prev_valid_blocks=2,
        layer_idx=4,
        post_attention_layernorm=norm,
    )
    attn_out, old_prefix = torch.randn(4, 8), torch.randn(4, 8)
    out, qa, new_prefix = km.KimiDecoderLayer._post_attn_res_mxfp8(
        layer, old_prefix, attn_out, torch.empty(4, 3, 8), attn_resid=attn_resid
    )
    assert qa == "qa" and seen["bf16_out"] and seen["quant_out"]
    assert seen["call"] == 9 and seen["nb"] == 2 + block_write and seen["widx"] == -1
    if attn_resid:
        assert seen["delta"] is None and seen["prefix"] is old_prefix and not owned
    elif block_write:
        assert seen["delta"] is None and owned == [attn_out]
        assert seen["prefix"] is not attn_out
        torch.testing.assert_close(seen["prefix"], attn_out)
    else:
        assert seen["delta"] is attn_out and seen["prefix"] is old_prefix
    assert new_prefix is seen["prefix"]


def test_shared_mxfp8_input_and_packing_gates():
    from vllm.models.kimi_k3.nvidia import model as km

    mlp = _fake_mlp()
    object.__setattr__(mlp, "mxfp8_input", lambda: True)
    moe = SimpleNamespace(
        moe_token_shard=False,
        use_mega_moe=True,
        _packed_moe=None,
        shared_experts=mlp,
        _shared_mxfp8_input=lambda: False,
    )
    assert km.KimiMoE.takes_shared_mxfp8_input(moe)
    for change in (
        {"moe_token_shard": True},
        {"use_mega_moe": False},
        {"_packed_moe": ("n", "k", 1, 1)},
        {"_shared_mxfp8_input": lambda: True},
    ):
        assert not km.KimiMoE.takes_shared_mxfp8_input(
            SimpleNamespace(**{**vars(moe), **change})
        ), change
    # The packed MoE GEMMs are TP1 only; a rerun drops the old pack first.
    packed = SimpleNamespace(
        _packed_moe=("old",),
        shared_experts=mlp,
        routed_output_transform=object(),
        moe_token_shard=False,
        use_mega_moe=True,
        tp_size=2,
        routed_expert_down_proj=object(),
    )
    km.KimiMoE.pack_projections(packed)
    assert packed._packed_moe is None


def test_reset_mxfp8_decisions():
    from vllm.models.kimi_k3.nvidia import model as km

    layer = km.KimiDecoderLayer.__new__(km.KimiDecoderLayer)
    nn.Module.__init__(layer)
    mlp = _fake_mlp()
    layer.mlp = mlp
    layer._attn_res_mxfp8_caps = (True, True)
    layer._resid_mlp_cap = True
    mlp._fused_act_quant = True
    km._reset_mxfp8_decisions(layer)
    assert "_attn_res_mxfp8_caps" not in layer.__dict__
    assert "_resid_mlp_cap" not in layer.__dict__
    assert "_fused_act_quant" not in mlp.__dict__
