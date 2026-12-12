# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill sparse MLA, fused W_UK query and prefill indexer step hooks of the
`sm107_specialized` prefill backend and their generic call sites (CPU).

- `mla.bind_prefill_sparse_mla` binds only the layers the sm_107 96-head kernel
  covers; `mla.fused_uk_query` only takes the prefill-sized calls of bound layers.
- FLASHINFER_MLA_SPARSE hands the prefill-sized calls of a bound layer to the
  binding (request-relative top-k, or physical slots from `_forward_mqa_kernel`),
  keeps its stock path otherwise, and leaves those calls' query quant to the
  layer.
- MLAAttention takes the fused W_UK query from its slot and runs its stock
  passes when the slot declines.
- The prefill indexer step's policy (`indexer_step.applicable`) and reservation.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_prefill import indexer_step, mla
from vllm.v1.specialized_backend import slots

pytestmark = pytest.mark.cpu_test

SPARSE_MLA = "vllm.models.kimi_k3.nvidia.specialized_prefill.sparse_mla"


@pytest.fixture
def sm107(monkeypatch):
    """A Rubin (sm_107) CUDA platform, and a stand-in for the CuTe DSL kernel
    module (its `supported` is the shape check only)."""
    from vllm.models.kimi_k3.nvidia import specialized_prefill
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda c: c in (107, (10, 7))
    )
    stub = ModuleType(SPARSE_MLA)
    stub.supported = lambda heads, dtype, rank, rope: (
        (heads, rank, rope)
        == (
            96,
            512,
            64,
        )
        and dtype in ("fp8", "fp8_e4m3")
    )
    monkeypatch.setitem(sys.modules, SPARSE_MLA, stub)
    monkeypatch.setattr(specialized_prefill, "sparse_mla", stub, raising=False)
    return stub


def _layer(**kw):
    base = dict(
        use_prims_ts=False,
        dcp_world_size=1,
        use_shardq=False,
        num_heads=96,
        kv_cache_dtype="fp8",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_bind_covers_only_the_dep_prefill_layers(sm107):
    assert isinstance(mla.bind_prefill_sparse_mla(_layer(), None), mla.PrefillSparseMla)
    assert mla.bind_prefill_sparse_mla(_layer(kv_cache_dtype="fp8_e4m3"), None)
    for declined in (
        dict(dcp_world_size=8),
        dict(use_shardq=True),
        dict(use_prims_ts=True),
        dict(num_heads=128),
        dict(num_heads=12),
        dict(kv_cache_dtype="auto"),
        dict(kv_cache_dtype="fp8_ds_mla"),
        dict(kv_lora_rank=256),
        dict(qk_rope_head_dim=0),
    ):
        assert mla.bind_prefill_sparse_mla(_layer(**declined), None) is None, declined


def test_bind_sink_first_is_opt_in(sm107):
    """The sink-first key order (not bitwise) is off unless the deployment sets
    `additional_config["kimi_k3_prefill_sparse_mla_sink_first"]`."""
    assert mla.bind_prefill_sparse_mla(_layer(), None).sink_first is False
    off = SimpleNamespace(additional_config={})
    assert mla.bind_prefill_sparse_mla(_layer(), off).sink_first is False
    for value in (True, "1", "true"):
        cfg = SimpleNamespace(additional_config={mla.SINK_FIRST_KEY: value})
        assert mla.bind_prefill_sparse_mla(_layer(), cfg).sink_first is True
    for value in (False, "0", "false"):
        cfg = SimpleNamespace(additional_config={mla.SINK_FIRST_KEY: value})
        assert mla.bind_prefill_sparse_mla(_layer(), cfg).sink_first is False
    bad = SimpleNamespace(additional_config={mla.SINK_FIRST_KEY: "g3sf"})
    with pytest.raises(ValueError):
        mla.sink_first(bad)


def test_binding_hands_sink_first_to_the_logical_kernel(sm107):
    """forward_logical passes the binding's key order to the kernel entry;
    forward_physical has no sink-first form."""
    seen = []
    sm107.sparse_mla_prefill_logical = lambda *a, **kw: seen.append(kw) or "out"
    t = mla.MIN_ROWS
    q8 = torch.zeros(t, 96, 576, dtype=torch.float8_e4m3fn)
    kv = torch.zeros(64, 576, dtype=torch.float8_e4m3fn)
    topk = torch.zeros(t, 2048, dtype=torch.int32)
    req = torch.zeros(t, dtype=torch.int32)
    bt = torch.zeros(1, 4, dtype=torch.int32)
    for order in (False, True):
        psm = mla.PrefillSparseMla(sink_first=order)
        assert psm.forward_logical(q8, kv, topk, req, bt, 64, 64, 1.0, 1.0) == "out"
        assert seen.pop() == {"sink_first": order}


def test_bind_declines_off_rubin(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda c: False)
    assert mla.bind_prefill_sparse_mla(_layer(), None) is None


def test_binding_takes_prefill_sized_fp8_calls():
    psm = mla.PrefillSparseMla()
    assert not psm.covers(mla.MIN_ROWS - 1)
    assert psm.covers(mla.MIN_ROWS)
    q8 = torch.zeros(4, 96, 576, dtype=torch.float8_e4m3fn)
    assert psm.query(q8) is q8
    # the trtllm-gen head padding (128 heads) is sliced off
    padded = torch.zeros(4, 128, 576, dtype=torch.float8_e4m3fn)
    assert psm.query(padded).shape == (4, 96, 576)
    assert psm.query(padded).is_contiguous()
    assert psm.query(q8.to(torch.bfloat16)) is None
    assert psm.query(torch.zeros(4, 96, 512, dtype=torch.float8_e4m3fn)) is None
    # below the row threshold: the stock kernel
    kv = torch.zeros(64, 576, dtype=torch.float8_e4m3fn)
    topk = torch.zeros(4, 2048, dtype=torch.int32)
    assert psm.forward_physical(q8, kv, topk, topk[:, 0], 1.0, 1.0) is None
    req = torch.zeros(4, dtype=torch.int32)
    bt = torch.zeros(1, 4, dtype=torch.int32)
    assert psm.forward_logical(q8, kv, topk, req, bt, 64, 64, 1.0, 1.0) is None


def test_binding_declines_logical_shapes_it_does_not_take():
    psm = mla.PrefillSparseMla()
    t = mla.MIN_ROWS
    q8 = torch.zeros(t, 96, 576, dtype=torch.float8_e4m3fn)
    kv = torch.zeros(64, 576, dtype=torch.float8_e4m3fn)
    req = torch.zeros(t, dtype=torch.int32)
    bt = torch.zeros(1, 4, dtype=torch.int32)
    for topk, block_size, stride in (
        (torch.zeros(t, 2112, dtype=torch.int32), 64, 64),  # wider than 2048
        (torch.zeros(t, 100, dtype=torch.int32), 64, 64),  # not a multiple of 64
        (torch.zeros(t, 2048, dtype=torch.int64), 64, 64),
        (torch.zeros(t, 2048, dtype=torch.int32), 48, 64),  # not a power of two
        (torch.zeros(t, 2048, dtype=torch.int32), 128, 64),  # past the stride
    ):
        assert (
            psm.forward_logical(q8, kv, topk, req, bt, block_size, stride, 1.0, 1.0)
            is None
        )


def test_fused_uk_query_only_for_bound_prefill_calls(monkeypatch):
    calls = []
    fake = ModuleType("uk_query")
    fake.fused_query = lambda q, w, s: calls.append(q.shape[0]) or "fp8 query"
    from vllm.models.kimi_k3.nvidia import specialized_prefill

    monkeypatch.setitem(
        sys.modules, "vllm.models.kimi_k3.nvidia.specialized_prefill.uk_query", fake
    )
    monkeypatch.setattr(specialized_prefill, "uk_query", fake, raising=False)
    w, s = torch.zeros(96, 128, 512), torch.ones(1)
    big = torch.zeros(mla.MIN_ROWS, 96, 192)
    bound = SimpleNamespace(prefill_sparse_mla=mla.PrefillSparseMla())
    assert mla.fused_uk_query(SimpleNamespace(), big, w, s) is None
    unbound = SimpleNamespace(prefill_sparse_mla=None)
    assert mla.fused_uk_query(unbound, big, w, s) is None
    assert mla.fused_uk_query(bound, big[:-1], w, s) is None
    assert mla.fused_uk_query(bound, big, w, s) == "fp8 query"
    assert calls == [mla.MIN_ROWS]


# FLASHINFER_MLA_SPARSE call sites ------------------------------------------------


class _Binding:
    """A prefill sparse MLA binding that records its calls."""

    min_rows = 8

    def __init__(self, result=True):
        self.calls = []
        self.result = result

    def covers(self, num_rows):
        return num_rows >= self.min_rows

    def _out(self, q):
        if not self.result:
            return None
        return torch.full((q.shape[0], q.shape[1], 512), 7.0, dtype=torch.bfloat16)

    def forward_logical(self, q, kv_rows, topk, req_ids, bt, bs, stride, s1, s2):
        self.calls.append(("logical", q.shape[0], topk.shape, bs, stride, s1, s2))
        return self._out(q)

    def forward_physical(self, q, kv_rows, slots, lengths, s1, s2):
        self.calls.append(("physical", q.shape[0], slots.shape, s1, s2))
        return self._out(q)


def _impl(binding, **state):
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi

    impl = object.__new__(fi.FlashInferMLASparseImpl)
    impl.__dict__.update(
        dict(
            prefill_sparse_mla=binding,
            dcp_world_size=1,
            use_shardq=False,
            use_prims_ts=False,
            need_to_return_lse_for_decode=False,
            index_group=None,
            # SparseMLACommonImpl.topk_indices_buffer is a property over this.
            _topk_indices_buffer=torch.zeros(16, 2048, dtype=torch.int32),
            bmm1_scale=0.5,
            bmm2_scale=2.0,
            _workspace_buffer=torch.zeros(8, dtype=torch.uint8),
        )
        | state
    )
    impl._prepare_mqa_kernel = lambda layer, device: None
    return impl


def _meta(**kw):
    base = dict(
        block_size=64,
        req_id_per_token=torch.zeros(16, dtype=torch.int32),
        block_table=torch.zeros(2, 4, dtype=torch.int32),
        topk_start=0,
        kv_gathered=False,
        dcp_context=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _kv_cache():
    return torch.zeros(4, 64, 576, dtype=torch.uint8)


def test_unbound_layer_keeps_the_stock_paths():
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi

    impl = object.__new__(fi.FlashInferMLASparseImpl)
    # class default: no binding
    assert impl.prefill_sparse_mla is None
    assert not impl._runs_prefill_sparse_mla(1 << 20)


def test_fa4_subclass_takes_no_binding():
    pytest.importorskip("vllm.v1.attention.backends.mla.flashattn_mla_sparse")
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi
    from vllm.v1.attention.backends.mla.flashattn_mla_sparse import (
        FlashAttnMLASparseFA4Impl,
    )

    assert fi.FlashInferMLASparseImpl.supports_prefill_sparse_mla
    assert not FlashAttnMLASparseFA4Impl.supports_prefill_sparse_mla


def test_forward_mqa_hands_prefill_calls_to_the_binding(monkeypatch):
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonImpl,
    )

    stock = []
    monkeypatch.setattr(
        SparseMLACommonImpl,
        "forward_mqa",
        lambda self, q, kv, meta, layer: stock.append(q.shape[0]) or ("stock", None),
    )
    binding = _Binding()
    impl = _impl(binding)
    q = torch.zeros(12, 96, 576, dtype=torch.float8_e4m3fn)
    out, lse = impl.forward_mqa(q, _kv_cache(), _meta(), None)
    assert lse is None and out.shape == (12, 96, 512)
    assert binding.calls == [("logical", 12, (12, 2048), 64, 64, 0.5, 2.0)]
    assert stock == []

    # Below the row threshold, past a ShardQ / DCP slice, with LSE, a non
    # power-of-two block or a binding that declines: the stock path.
    for impl2, q2, meta in (
        (_impl(_Binding()), q[:4], _meta()),
        (_impl(_Binding()), q, _meta(topk_start=2)),
        (_impl(_Binding()), q, _meta(kv_gathered=True)),
        (_impl(_Binding()), q, _meta(dcp_context=object())),
        (_impl(_Binding(), need_to_return_lse_for_decode=True), q, _meta()),
        (_impl(_Binding()), q, _meta(block_size=48)),
        (_impl(_Binding(result=False)), q, _meta()),
        (_impl(None), q, _meta()),
    ):
        assert impl2.forward_mqa(q2, _kv_cache(), meta, None) == ("stock", None)
    assert len(stock) == 8


def test_mqa_kernel_hands_physical_prefill_calls_to_the_binding():
    binding = _Binding()
    impl = _impl(binding)
    q = torch.zeros(12, 96, 576, dtype=torch.float8_e4m3fn)
    slots_ = torch.zeros(12, 2048, dtype=torch.int32)
    lens = torch.zeros(12, dtype=torch.int32)
    out, lse = impl._forward_mqa_kernel(
        q, _kv_cache(), slots_, lens, layer=None, block_size=64, is_decode=False
    )
    assert lse is None and out.shape == (12, 96, 512)
    assert binding.calls == [("physical", 12, (12, 2048), 0.5, 2.0)]


def test_joined_query():
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi

    q = torch.randn(3, 4, 8)
    assert fi._joined_query(q) is q
    nope, pe = torch.randn(3, 4, 6), torch.randn(3, 4, 2)
    assert torch.equal(fi._joined_query((nope, pe)), torch.cat((nope, pe), -1))
    assert fi._joined_query((nope, pe[..., :0])) is nope


# MLAAttention fused W_UK query ---------------------------------------------------


def _mla_layer(uk_result_calls):
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    h, p, r, lat = 4, 8, 2, 16
    impl = SimpleNamespace(
        supports_quant_query_input=True,
        dcp_world_size=1,
    )
    layer = SimpleNamespace(
        kv_cache_dtype="fp8",
        qk_nope_head_dim=p,
        qk_rope_head_dim=r,
        kv_lora_rank=lat,
        impl=impl,
        q_pad_num_heads=None,
        W_UK_T=torch.randn(h, p, lat),
        W_UK_T_dcp_qrep=None,
        _q_scale=torch.ones(1),
        kv_b_proj=SimpleNamespace(),
        is_aiter_triton_fp4_bmm_enabled=False,
        is_aiter_triton_fp8_bmm_enabled=False,
        is_amx_bmm_enabled=False,
        dcp_manager=None,
        use_pcp=False,
    )
    layer._apply_lora_projection = lambda *a, **k: None

    def concat_quant(ql_nope, q_pe, scale):
        uk_result_calls.append("stock")
        return torch.cat((ql_nope, q_pe), -1)

    layer._decode_concat_quant_fp8_op = concat_quant
    return MLAAttention._prepare_mqa_query, layer, h, p + r


def test_mla_query_takes_the_fused_uk_query_slot():
    calls = []
    prepare, layer, h, d = _mla_layer(calls)
    q = torch.randn(5, h, d)
    slot = slots.MLA_FUSED_UK_QUERY
    slot.clear()
    try:
        # Empty slot: the stock bmm / concat / quant.
        out = prepare(layer, q, qrep_decode=False)
        assert calls == ["stock"] and out.shape == (5, h, 16 + 2)
        seen = []
        sentinel = torch.zeros(5, h, 18)
        slot.register(
            lambda impl, mqa_q, w, s: seen.append((impl, mqa_q, w, s)) or sentinel,
            owner="test",
        )
        calls.clear()
        assert prepare(layer, q, qrep_decode=False) is sentinel
        assert calls == []
        [(impl, mqa_q, w, s)] = seen
        assert impl is layer.impl and mqa_q is q
        assert w is layer.W_UK_T and s is layer._q_scale
        # A replicated-query decode and LoRA adapters keep the stock passes.
        layer.W_UK_T_dcp_qrep = layer.W_UK_T
        calls.clear()
        prepare(layer, q, qrep_decode=True)
        assert calls == ["stock"] and len(seen) == 1
        layer.kv_b_proj = SimpleNamespace(apply_mla_absorbed_kv_b_lora=print)
        calls.clear()
        prepare(layer, q, qrep_decode=False)
        assert calls == ["stock"] and len(seen) == 1
        # The slot declines: the stock passes.
        slot.register(lambda *a: None, owner="test", replace=True)
        layer.kv_b_proj = SimpleNamespace()
        calls.clear()
        prepare(layer, q, qrep_decode=False)
        assert calls == ["stock"]
    finally:
        slot.clear()


# Prefill indexer step --------------------------------------------------------------


def _chunks(n=2, pcp=None):
    return [SimpleNamespace(pcp_deinterleave_idx=pcp) for _ in range(n)]


@pytest.fixture
def rubin(monkeypatch):
    monkeypatch.setattr(
        indexer_step.current_platform,
        "is_device_capability",
        lambda c: c in (107, (10, 7)),
    )


def _applicable(**kw):
    args = dict(
        use_fp4_cache=True,
        topk_tokens=2048,
        q_quant=torch.zeros(4, 32, 64, dtype=torch.uint8),
        q_scale=torch.zeros(4, 32, dtype=torch.int32),
        dcp_world_size=1,
        has_shardq=False,
        has_candidate_blocks=False,
        chunks=_chunks(),
        logits_dtype=torch.bfloat16,
    )
    args.update(kw)
    return indexer_step.applicable(**args)


def test_indexer_step_policy(rubin):
    assert _applicable()
    for declined in (
        dict(use_fp4_cache=False),
        dict(topk_tokens=1024),
        dict(logits_dtype=torch.float32),  # the scores reproduce BF16 logits
        dict(q_scale=None),
        dict(q_quant=torch.zeros(4, 64, 64, dtype=torch.uint8)),
        dict(dcp_world_size=2),
        dict(has_shardq=True),
        dict(has_candidate_blocks=True),
        dict(chunks=[]),
        dict(chunks=_chunks(pcp=torch.zeros(1))),
    ):
        assert not _applicable(**declined), declined


def test_indexer_step_off_rubin(monkeypatch):
    monkeypatch.setattr(
        indexer_step.current_platform, "is_device_capability", lambda c: False
    )
    assert not _applicable()
    step = indexer_step.make_slot_impl()
    assert (
        step.reserved_bytes(
            use_fp4_cache=True,
            topk_tokens=2048,
            dcp_world_size=1,
            logits_dtype=torch.bfloat16,
        )
        == 0
    )


def test_indexer_step_slot_impl(rubin, monkeypatch):
    ran = []
    monkeypatch.setattr(indexer_step, "layer_topk", lambda *a: ran.append(a))
    step = indexer_step.make_slot_impl()
    q = torch.zeros(4, 32, 64, dtype=torch.uint8)
    qs = torch.zeros(4, 32, dtype=torch.int32)
    kw = dict(
        topk_tokens=2048,
        use_fp4_cache=True,
        dcp_world_size=1,
        has_shardq=False,
        has_candidate_blocks=False,
        logits_dtype=torch.bfloat16,
    )
    chunks, cache, w, buf = _chunks(), torch.zeros(1), torch.zeros(4, 32), object()
    assert step(chunks, cache, q, qs, w, buf, **kw) is True
    assert ran == [(chunks, cache, q, qs, w, buf)]
    assert step(chunks, cache, q, qs, w, buf, **(kw | {"dcp_world_size": 8})) is None
    assert step(chunks, cache, q, None, w, buf, **kw) is None
    assert len(ran) == 1
    reserve = dict(
        use_fp4_cache=True, topk_tokens=2048, dcp_world_size=1,
        logits_dtype=torch.bfloat16,
    )  # fmt: skip
    assert step.reserved_bytes(**reserve) == indexer_step.SCRATCH_BUDGET
    assert step.reserved_bytes(**(reserve | {"dcp_world_size": 2})) == 0
    assert step.reserved_bytes(**(reserve | {"logits_dtype": torch.float32})) == 0
