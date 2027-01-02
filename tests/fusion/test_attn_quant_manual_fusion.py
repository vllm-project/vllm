# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for manual attention + output quantization fusion via
`maybe_fused_attn_quant` and the `QuantizedActivation` contract."""

from types import SimpleNamespace

import pytest
import torch
import torch._dynamo

import vllm.model_executor.layers.attention.attention as attention_module
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CompilationConfig,
    CompilationMode,
    ModelConfig,
    PassConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.fused_attn_quant import (
    FP4_DTYPE,
    FP8_DTYPE,
    maybe_fused_attn_quant,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    expose_input_quant_key,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.registry import AttentionBackendEnum


class _RecAttn(torch.nn.Module):
    def __init__(self, nh=8, hs=128, keys=(), attn_type=AttentionType.DECODER):
        super().__init__()
        self.num_heads, self.head_size, self.head_size_v = nh, hs, hs
        self.attn_type = attn_type
        sup = set(keys)
        self.impl = SimpleNamespace(fused_output_quant_supported=lambda k: k in sup)
        self.calls: list[dict] = []

    def forward(self, q, k, v, **kw):
        self.calls.append(kw)
        dt = kw.get("output_dtype") or q.dtype
        shape = kw.get("output_shape")
        if shape is None:
            is_fp4 = dt == FP4_DTYPE and kw.get("output_block_scale") is not None
            hd = self.head_size_v // 2 if is_fp4 else self.head_size_v
            shape = torch.Size((q.shape[0], self.num_heads * hd))
        return torch.zeros(shape, dtype=dt, device=q.device).view(-1, shape[-1])


class _MockLinear(torch.nn.Module):
    def __init__(self, qk=None, **attrs):
        super().__init__()
        if qk is not None:
            self._input_quant_key = qk
        for k, v in attrs.items():
            if v is not None:
                setattr(self, k, v)


def _stub_attn(nh, nkv, hs, keys, *, direct=True) -> Attention:
    attn = Attention.__new__(Attention)
    torch.nn.Module.__init__(attn)
    attn.num_heads, attn.num_kv_heads = nh, nkv
    attn.num_output_heads = nh
    attn.head_size = attn.head_size_v = hs
    attn.layer_name = "model.layers.0.self_attn.attn"
    attn.attn_type = AttentionType.DECODER
    attn.query_quant = attn.kv_sharing_target_layer_name = None
    attn.use_direct_call = direct
    attn.attn_backend = SimpleNamespace(forward_includes_kv_cache_update=True)
    attn.impl = SimpleNamespace(fused_output_quant_supported=lambda k: k in keys)
    return attn


class _AttnLinear(torch.nn.Module):
    def __init__(self, attn, o_proj, manual=True):
        super().__init__()
        self.attn, self.o_proj, self.manual = attn, o_proj, manual

    def forward(self, q, k, v):
        if self.manual:
            return self.o_proj(maybe_fused_attn_quant(self.attn, q, k, v, self.o_proj))
        return self.o_proj(self.attn(q, k, v))


def _assert_compiled_guard(mod, cfg, q, k, v, ref, *, tol=1e-2, bs=False, no_fp8=False):
    from tests.compile.backend import LazyInitPass, TestBackend
    from vllm.compilation.passes.fusion.attn_quant_fusion import (
        ATTN_OP,
        AttnQuantFusionPass,
    )
    from vllm.compilation.passes.fusion.matcher_utils import QUANT_OPS
    from vllm.compilation.passes.fx_utils import find_op_nodes
    from vllm.compilation.passes.utility.noop_elimination import NoOpEliminationPass
    from vllm.compilation.passes.utility.post_cleanup import PostCleanupPass

    attn_pass = LazyInitPass(AttnQuantFusionPass, cfg)
    be = TestBackend(NoOpEliminationPass(cfg), attn_pass, PostCleanupPass(cfg))
    for t in (q, k, v):
        torch._dynamo.mark_dynamic(t, 0)
    compiled = torch.compile(mod, backend=be, fullgraph=True)
    torch.testing.assert_close(compiled(q, k, v), ref, atol=tol, rtol=tol)
    assert attn_pass.pass_.matched_count == 0
    pre = list(find_op_nodes(ATTN_OP, be.graph_pre_pass))
    post = list(find_op_nodes(ATTN_OP, be.graph_post_pass))
    assert len(pre) == len(post) == 1
    assert pre[0].kwargs.get("output_scale") is not None
    assert post[0].kwargs.get("output_scale") is not None
    assert (pre[0].kwargs.get("output_block_scale") is not None) == bs
    if no_fp8:
        op = QUANT_OPS[kFp8StaticTensorSym]
        assert be.op_count(op, before=True) == 0 and be.op_count(op) == 0
    return compiled


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_3d", [False, True])
def test_fp8_static_dispatch_and_pre_quantized_query(dtype, is_3d):
    m, nh, hs = 11, 8, 128
    hidden = nh * hs
    q = torch.randn((m, nh, hs) if is_3d else (m, hidden), dtype=dtype)
    kv = torch.randn(m, hidden, dtype=dtype)
    scale = torch.tensor([0.25], dtype=torch.float32)
    attn = _RecAttn(nh, hs, (kFp8StaticTensorSym,))
    o_proj = _MockLinear(kFp8StaticTensorSym, input_scale=scale)

    qa = maybe_fused_attn_quant(attn, q, kv, kv, o_proj)
    assert isinstance(qa, QuantizedActivation)
    assert as_quantized_activation(qa, kFp8StaticTensorSym) is qa
    assert qa.data.dtype == FP8_DTYPE and qa.data.shape == (m, hidden)
    assert qa.scale is scale and qa.orig_dtype == dtype
    assert qa.orig_shape == torch.Size((m, hidden))
    assert attn.calls[-1]["output_scale"] is scale
    assert attn.calls[-1].get("output_block_scale") is None

    q_fp8 = torch.zeros(m, hidden, dtype=FP8_DTYPE)
    assert isinstance(maybe_fused_attn_quant(attn, q_fp8, kv, kv, o_proj), torch.Tensor)
    qa_pre = maybe_fused_attn_quant(attn, q_fp8, kv, kv, o_proj, output_dtype=dtype)
    assert isinstance(qa_pre, QuantizedActivation) and qa_pre.orig_dtype == dtype


@pytest.mark.parametrize("m", [0, 1, 7, 127, 128, 129])
@pytest.mark.parametrize("nh, hs", [(8, 128), (4, 64)])
def test_nvfp4_dynamic_dispatch_and_block_scale_shapes(m, nh, hs):
    hidden = nh * hs
    x = torch.randn(m, hidden, dtype=torch.bfloat16)
    s_inv = torch.tensor([2.5], dtype=torch.float32)
    attn = _RecAttn(nh, hs, (kNvfp4Dynamic,))
    o_proj = _MockLinear(kNvfp4Dynamic, input_global_scale_inv=s_inv)

    qa = maybe_fused_attn_quant(attn, x, x, x, o_proj)
    assert isinstance(qa, QuantizedActivation)
    assert as_quantized_activation(qa, kNvfp4Dynamic) is qa
    assert qa.data.dtype == FP4_DTYPE and qa.data.shape == (m, hidden // 2)
    assert qa.orig_shape == torch.Size((m, hidden)) and qa.scale.dtype == FP8_DTYPE
    assert qa.scale.shape == (round_up(m, 128), round_up(hidden // 16, 4))
    assert attn.calls[0]["output_scale"] is s_inv
    assert attn.calls[0]["output_block_scale"] is qa.scale


_S = torch.tensor([0.5], dtype=torch.float32)
_FP8, _FP4 = kFp8StaticTensorSym, kNvfp4Dynamic
_FALLBACKS = [
    ("no_key", None, {}, {}),
    ("lora", _FP8, {}, {"requires_unquantized_input": True}),
    ("dyn_token", kFp8DynamicTokenSym, {}, {}),
    ("dyn_block", kFp8Dynamic128Sym, {}, {}),
    ("static_block", kFp8Static128BlockSym, {}, {}),
    ("unsupported_be", _FP8, {"keys": ()}, {}),
    ("encoder_only", _FP8, {"attn_type": AttentionType.ENCODER_ONLY}, {}),
    ("encoder", _FP8, {"attn_type": AttentionType.ENCODER}, {}),
    ("missing_fp8_scale", _FP8, {}, {"input_scale": None}),
    ("fp16_scale", _FP8, {}, {"input_scale": _S.half()}),
    ("vec_scale", _FP8, {}, {"input_scale": torch.tensor([0.5, 0.25])}),
    ("missing_fp4_scale", _FP4, {}, {}),
    ("fp4_unaligned", _FP4, {"nh": 1, "hs": 10}, {"input_global_scale_inv": _S}),
    ("fp4_bad_shape", _FP4, {"osh": (6, 128)}, {"input_global_scale_inv": _S}),
    ("non_parallel_tp1", _FP8, {}, {"input_is_parallel": False, "tp_size": 1}),
    ("non_parallel_tp2", _FP8, {}, {"input_is_parallel": False, "tp_size": 2}),
    ("fp32_query", _FP8, {"dtype": torch.float32}, {}),
]


@pytest.mark.parametrize(
    "name, qk, akw, lkw", _FALLBACKS, ids=[c[0] for c in _FALLBACKS]
)
def test_fallback_invariants(name, qk, akw, lkw):
    nh, hs = akw.get("nh", 4), akw.get("hs", 64)
    x = torch.randn(6, nh * hs, dtype=akw.get("dtype", torch.bfloat16))
    lin_kw = {"input_scale": _S, **lkw} if qk == _FP8 else dict(lkw)
    keys = akw.get("keys", (_FP8, _FP4))
    attn = _RecAttn(nh, hs, keys, akw.get("attn_type", AttentionType.DECODER))
    osh = torch.Size(akw["osh"]) if "osh" in akw else None
    out = maybe_fused_attn_quant(attn, x, x, x, _MockLinear(qk, **lin_kw), osh)
    assert isinstance(out, torch.Tensor) and not isinstance(out, QuantizedActivation)
    assert attn.calls[0].get("output_scale") is None
    assert attn.calls[0].get("output_block_scale") is None


def test_attention_forward_plumbing_and_piecewise_split_graph(monkeypatch):
    """Verify `Attention.forward` forwarding and FX `split_graph` piecewise
    splitting across `vllm::unified_attention_with_output`."""
    from vllm.compilation.backends import split_graph

    rec: list[tuple] = []

    def fake_attn(q, k, v, out, ln, output_scale=None, output_block_scale=None, **_):
        rec.append((tuple(out.shape), out.dtype, output_scale, output_block_scale))
        out.zero_()

    monkeypatch.setattr(attention_module, "unified_attention_with_output", fake_attn)

    m, nh, nkv, hs = 5, 4, 2, 16
    attn = _stub_attn(nh, nkv, hs, {_FP8, _FP4})
    q = torch.randn(m, nh * hs, dtype=torch.bfloat16)
    kv = torch.randn(m, nkv * hs, dtype=torch.bfloat16)
    s8, s4 = torch.tensor([0.25]), torch.tensor([4.0])

    assert isinstance(
        maybe_fused_attn_quant(attn, q, kv, kv, _MockLinear()), torch.Tensor
    )
    assert rec[-1] == ((m, nh, hs), torch.bfloat16, None, None)

    qa8 = maybe_fused_attn_quant(attn, q, kv, kv, _MockLinear(_FP8, input_scale=s8))
    assert isinstance(qa8, QuantizedActivation)
    assert rec[-1] == ((m, nh, hs), FP8_DTYPE, s8, None)

    qa4 = maybe_fused_attn_quant(
        attn, q, kv, kv, _MockLinear(_FP4, input_global_scale_inv=s4)
    )
    assert isinstance(qa4, QuantizedActivation)
    assert rec[-1] == ((m, nh, hs // 2), FP4_DTYPE, s4, qa4.scale)

    dev = torch.device(
        current_platform.device_type if current_platform.is_cuda_alike() else "cpu"
    )
    q_d, kv_d = q.to(dev), kv.to(dev)
    attn_ops = (
        torch.ops.vllm.unified_attention_with_output,
        torch.ops.vllm.unified_attention_with_output.default,
    )

    class _Consumer(_MockLinear):
        def forward(self, x):
            qa = as_quantized_activation(x, self._input_quant_key)
            assert qa is not None
            return qa.data.to(qa.orig_dtype) + qa.scale.to(qa.orig_dtype).sum()

    try:
        for qk, kw in (
            (_FP8, {"input_scale": s8.to(dev)}),
            (_FP4, {"input_global_scale_inv": s4.to(dev)}),
        ):
            torch._dynamo.reset()
            items_out: list = []

            def _cap(gm, ex, _out=items_out):
                _, items = split_graph(gm, ["vllm::unified_attention_with_output"])
                _out.extend(items)
                return lambda *_: torch.zeros(1, device=dev)

            mod = _AttnLinear(
                _stub_attn(nh, nkv, hs, {qk}, direct=False), _Consumer(qk, **kw)
            )
            torch.compile(mod, backend=_cap, fullgraph=True)(q_d, kv_d, kv_d)
            splitting = [it for it in items_out if it.is_splitting_graph]
            assert len(splitting) == 1 and len(items_out) >= 2
            nodes = [n for n in splitting[0].graph.graph.nodes if n.target in attn_ops]
            assert len(nodes) == 1
            a = nodes[0].args
            out_s = nodes[0].kwargs.get("output_scale", a[5] if len(a) > 5 else None)
            out_bs = nodes[0].kwargs.get(
                "output_block_scale", a[6] if len(a) > 6 else None
            )
            assert out_s is not None and (out_bs is not None) == (qk == _FP4)
            assert not any(
                isinstance(v, QuantizedActivation)
                for it in items_out
                for n in it.graph.graph.nodes
                for v in (*n.args, *n.kwargs.values(), n.meta.get("example_value"))
            )
    finally:
        torch._dynamo.reset()


def test_backend_fused_output_quant_supported_guards(monkeypatch):
    """Test real backend __init__ capability precomputation and guards."""
    pytest.importorskip("triton")
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionImpl
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    for at in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
        t_enc = TritonAttentionImpl(4, 64, 0.125, 4, None, None, "auto", attn_type=at)
        assert not t_enc.fused_output_quant_supported(_FP8)
        r_enc = RocmAttentionImpl.__new__(RocmAttentionImpl)
        r_enc.attn_type = at
        assert not r_enc.fused_output_quant_supported(_FP8)

    t_dec = TritonAttentionImpl(4, 64, 0.125, 4, None, None, "auto")
    assert t_dec.fused_output_quant_supported(_FP8) == current_platform.is_cuda_alike()
    assert not t_dec.fused_output_quant_supported(_FP4)

    if not has_flashinfer():
        return

    import vllm.v1.attention.backends.flashinfer as fi

    st: dict = {"sm100": True, "cfg": None}
    for attr, fn in (
        ("can_use_trtllm_attention", lambda *a, **kw: True),
        ("_get_multi_ctas_kv_counter_buffer", lambda *a: None),
        ("get_device_sm_count", lambda *a: 132),
        ("_native_mm_prefix", lambda *a: False),
        ("_nvfp4_kv_on_fa2", lambda: True),
        ("get_current_vllm_config_or_none", lambda: st["cfg"]),
    ):
        monkeypatch.setattr(fi, attr, fn)
    monkeypatch.setattr(
        fi.current_platform,
        "is_device_capability_family",
        lambda c: st["sm100"] and c == 100,
    )

    def _fi(kv="fp8", disable_q=False, non_causal=False, diff=None, sm100=True):
        st["sm100"] = sm100
        ac = SimpleNamespace(
            disable_flashinfer_q_quantization=disable_q,
            flashinfer_paged_backend="trtllm-gen",
            use_non_causal=non_causal,
        )
        sc = SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=8)
        pc = SimpleNamespace(decode_context_parallel_size=1, dcp_comm_backend="ag_rs")
        st["cfg"] = SimpleNamespace(
            attention_config=ac,
            diffusion_config=diff,
            scheduler_config=sc,
            parallel_config=pc,
        )
        return fi.FlashInferImpl(8, 128, 128**-0.5, 2, None, None, kv)

    ok = _fi("fp8")
    assert ok.fused_output_quant_supported(_FP8) and ok.fused_output_quant_supported(
        _FP4
    )
    assert not ok.fused_output_quant_supported(kFp8Dynamic128Sym)

    for bad in (
        _fi("fp8_e5m2"),
        _fi(disable_q=True),
        _fi(non_causal=True),
        _fi(diff=object()),
        _fi(sm100=False),
    ):
        assert not bad.fused_output_quant_supported(_FP8)
        assert not bad.fused_output_quant_supported(_FP4)

    nv100 = _fi("nvfp4", sm100=True)
    assert (
        nv100.fused_output_quant_supported(_FP8)
        and not nv100._warned_nvfp4_kv_output_quant
    )
    assert (
        not nv100.fused_output_quant_supported(_FP4)
        and nv100._warned_nvfp4_kv_output_quant
    )
    nv90 = _fi("nvfp4", sm100=False)
    assert (
        not nv90.fused_output_quant_supported(_FP4)
        and not nv90._warned_nvfp4_kv_output_quant
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch_size", [7, 64])  # 7 hits 3D split-KV; 64 hits 2D
@pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not current_platform.supports_fp8(),
    reason="CUDA/ROCm FP8 only",
)
def test_triton_attn_fp8_parity_lora_and_double_fusion_guard(
    dtype, batch_size, disable_vllm_compile_cache
):
    from tests.utils import TestFP8Layer
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

    dev = torch.device(f"{current_platform.device_type}:0")
    torch.manual_seed(42)
    nh, nkv, hs, bs, sl, n_seg = 8, 4, 128, 16, 4, 16
    hidden = nh * hs
    cfg = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            backend="eager",
            custom_ops=["+quant_fp8"],
            pass_config=PassConfig(fuse_attn_quant=True, eliminate_noops=True),
        ),
        cache_config=CacheConfig(cache_dtype="auto"),
        attention_config=AttentionConfig(backend=AttentionBackendEnum.TRITON_ATTN),
    )
    cfg.model_config = SimpleNamespace(  # type: ignore[assignment]
        dtype=dtype, is_mm_prefix_lm=False, rswa_window=None
    )

    q = torch.randn(batch_size, hidden, dtype=dtype, device=dev) * 0.5
    k = torch.randn(batch_size, nkv * hs, dtype=dtype, device=dev) * 0.5
    v = torch.randn(batch_size, nkv * hs, dtype=dtype, device=dev) * 0.5
    base_kv = torch.randn(batch_size, nkv, bs, 2 * hs, dtype=dtype, device=dev) * 0.5
    slots = torch.arange(batch_size, dtype=torch.int64, device=dev) * bs + (sl - 1)
    qsl = torch.arange(batch_size + 1, dtype=torch.int32, device=dev)
    sls = torch.full((batch_size,), sl, dtype=torch.int32, device=dev)
    bt = torch.arange(batch_size, dtype=torch.int32, device=dev).view(-1, 1)
    seg_o = torch.empty((batch_size, nh, n_seg, hs), dtype=torch.float32, device=dev)
    seg_m = torch.empty((batch_size, nh, n_seg), dtype=torch.float32, device=dev)
    seg_e = torch.empty((batch_size, nh, n_seg), dtype=torch.float32, device=dev)
    meta = TritonAttentionMetadata(
        batch_size, 1, qsl, sl, sls, bt, 128 // nkv, n_seg, seg_o, seg_m, seg_e, True
    )

    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with set_current_vllm_config(cfg):
            attn = Attention(
                nh,
                hs,
                hs**-0.5,
                num_kv_heads=nkv,
                cache_config=cfg.cache_config,
                prefix="model.layers.0.self_attn.attn",
            ).to(dev)
            o_proj = TestFP8Layer(
                (hidden, hidden),
                _FP8,
                _FP8,
                input_dtype=dtype,
                out_dtype=dtype,
                device=dev,
            )
            assert o_proj.input_scale is not None
            o_proj.input_scale.fill_(0.25)
            expose_input_quant_key(o_proj, o_proj.kernel)
            if get_input_quant_key(o_proj) is None:
                pytest.skip(f"{type(o_proj.kernel).__name__} has no input_quant_key")

            with set_forward_context(attn_metadata=meta, vllm_config=cfg):
                get_forward_context().slot_mapping = {attn.layer_name: slots}
                attn.kv_cache = base_kv.clone()
                ref = _AttnLinear(attn, o_proj, manual=False)(q, k, v)
                assert ref.abs().max() > 0

                attn.kv_cache = base_kv.clone()
                qa = maybe_fused_attn_quant(attn, q, k, v, o_proj)
                assert isinstance(qa, QuantizedActivation)
                fused_out = o_proj(qa)
                # Fused Triton attention quantizes FP32 accumulators directly to
                # FP8 whereas the unfused path rounds FP32 -> BF16/FP16 -> FP8.
                torch.testing.assert_close(fused_out, ref, atol=0.1, rtol=0.05)
                o_proj.input_scale.fill_(2.0)
                attn.kv_cache = base_kv.clone()
                qa2 = maybe_fused_attn_quant(attn, q, k, v, o_proj)
                assert isinstance(qa2, QuantizedActivation) and not torch.equal(
                    qa.data, qa2.data
                )
                o_proj.input_scale.fill_(0.25)

                o_proj.requires_unquantized_input = True
                try:
                    attn.kv_cache = base_kv.clone()
                    lora_out = maybe_fused_attn_quant(attn, q, k, v, o_proj)
                    assert isinstance(lora_out, torch.Tensor)
                    torch.testing.assert_close(o_proj(lora_out), ref, atol=0, rtol=0)
                finally:
                    o_proj.requires_unquantized_input = False

                attn.kv_cache = base_kv.clone()
                _assert_compiled_guard(
                    _AttnLinear(attn, o_proj),
                    cfg,
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    fused_out,
                    no_fp8=True,
                )
    finally:
        torch.set_default_dtype(prev)
        torch._dynamo.reset()


@pytest.mark.parametrize("quant_key", [_FP8, _FP4])
@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100)
    or not has_flashinfer(),
    reason="FlashInfer fused attn output quant requires SM100 family and FlashInfer",
)
def test_flashinfer_sm100_fp8_and_nvfp4_parity_and_double_fusion_guard(
    quant_key, dist_init, disable_vllm_compile_cache
):
    from tests.compile.passes.test_fusion_attn import (
        TestAttentionFp8StaticQuantPatternModel,
        TestAttentionNvfp4QuantPatternModel,
    )
    from vllm._custom_ops import cutlass_scaled_fp4_mm, scaled_fp4_quant

    dtype, dev, is_fp8 = torch.bfloat16, torch.device("cuda:0"), quant_key == _FP8
    nh, nkv, hs, batch_size = 64, 8, 128, 7
    torch.manual_seed(42)

    fi = AttentionBackendEnum.FLASHINFER
    mname = (
        "RedHatAI/Meta-Llama-3.1-8B-FP8"
        if is_fp8
        else "nvidia/Llama-3.1-8B-Instruct-NVFP4"
    )
    mcfg = ModelConfig(model=mname, max_model_len=2048, dtype=dtype)
    sc = SchedulerConfig(
        max_num_seqs=1024,
        max_model_len=mcfg.max_model_len,
        is_encoder_decoder=mcfg.is_encoder_decoder,
    )
    cfg = VllmConfig(
        model_config=mcfg,
        scheduler_config=sc,
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["+quant_fp8"] if is_fp8 else [],
            pass_config=PassConfig(fuse_attn_quant=True, eliminate_noops=True),
        ),
        cache_config=CacheConfig(cache_dtype="fp8"),
        attention_config=AttentionConfig(backend=fi),
    )
    q = torch.randn(batch_size, nh * hs, dtype=dtype, device=dev)
    k = torch.randn(batch_size, nkv * hs, dtype=dtype, device=dev)
    v = torch.randn(batch_size, nkv * hs, dtype=dtype, device=dev)

    class _Nvfp4OProj(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self._input_quant_key, self.w = _FP4, w
            self.input_global_scale_inv = (1.0 / w["scale"]).to(torch.float32)

        def forward(self, x):
            qa = as_quantized_activation(x, _FP4)
            q_out, bs_a, dt = (
                (qa.data, qa.scale, qa.orig_dtype)
                if qa is not None
                else (*scaled_fp4_quant(x, self.input_global_scale_inv), x.dtype)
            )
            w = self.w
            return cutlass_scaled_fp4_mm(
                q_out,
                w["weight"],
                bs_a,
                w["wscale_swizzled"],
                w["scale"] * w["wscale"],
                dt,
            )

    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with (
            set_current_vllm_config(cfg),
            set_forward_context(attn_metadata=None, vllm_config=cfg),
        ):
            cls = (
                TestAttentionFp8StaticQuantPatternModel
                if is_fp8
                else TestAttentionNvfp4QuantPatternModel
            )
            bs = fi.get_class().get_preferred_block_size(16)
            base = cls(nh, nkv, hs, dev, cfg, bs).to(dev)
            get_forward_context().attn_metadata = base.build_attn_metadata(batch_size)
            kv = (
                torch.randn(base.attn.kv_cache.shape, dtype=dtype, device=dev)
                .clamp(-1, 1)
                .to(FP8_DTYPE)
            )
            base.attn.kv_cache.copy_(kv.view(base.attn.kv_cache.dtype))

            if is_fp8:
                o_proj: torch.nn.Module = base.fp8_linear
                assert o_proj.input_scale is not None
                o_proj.input_scale.fill_(0.25)
                expose_input_quant_key(o_proj, o_proj.kernel)
                assert get_input_quant_key(o_proj) == _FP8
            else:
                o_proj = _Nvfp4OProj(base.w)

            ref = o_proj(base.attn(q, k, v))
            assert ref.abs().max() > 0

            assert base.attn._o_scale_float is None
            tol = 1e-2 if is_fp8 else 1e-1
            compiled = _assert_compiled_guard(
                _AttnLinear(base.attn, o_proj),
                cfg,
                q,
                k,
                v,
                ref,
                tol=tol,
                bs=not is_fp8,
            )
            assert base.attn._o_scale_float is not None
            torch.testing.assert_close(compiled(q, k, v), ref, atol=tol, rtol=tol)
    finally:
        torch.set_default_dtype(prev)
        torch._dynamo.reset()
