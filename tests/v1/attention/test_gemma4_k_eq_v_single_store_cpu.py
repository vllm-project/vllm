# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of Gemma 4's K == V single store (VLLM_GEMMA4_K_EQ_V_SINGLE_STORE):
KV spec and planner grouping, FlashInfer's overlapping K/V views, the dim
permutations, and the startup guards."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.models.gemma4 import (
    Gemma4Attention,
    check_k_eq_v_single_store_layout,
    fold_k_norm_into_k_scale,
    k_eq_v_single_store_spans,
    permute_head_dims,
    permute_o_proj_inputs_on_load,
)
from vllm.v1.attention.backend import AttentionType
from vllm.v1.core import kv_cache_planning as kp
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    SlidingWindowSpec,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

HEAD_DIM, ROPE_ANGLES, ROW = 512, 64, 640
FULL_LAYERS = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]
P_V, P_K = k_eq_v_single_store_spans(HEAD_DIM, ROPE_ANGLES)
ROT = list(range(0, 64)) + list(range(256, 320))
UNROT = [d for d in range(HEAD_DIM) if d not in set(ROT)]


def _index(spans) -> torch.Tensor:
    return torch.cat([torch.arange(a, b) for a, b in spans])


def _full_spec(row_bytes: int | None, kv_cache_dtype: str = "fp8"):
    """The spec Attention.get_kv_cache_spec builds for a Gemma 4 31B full layer
    (4 KV heads, head 512, FP8, block 32)."""
    layer = SimpleNamespace(
        attn_type=AttentionType.DECODER,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_torch_dtype=torch.uint8,
        sliding_window=None,
        num_kv_heads=4,
        head_size=HEAD_DIM,
        head_size_v=HEAD_DIM,
        k_eq_v_row_bytes=row_bytes,
        layer_name="model.layers.5.self_attn.attn",
    )
    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=32))
    return Attention.get_kv_cache_spec(layer, vllm_config)


def _specs(row_bytes: int | None) -> dict:
    """Gemma 4 31B under --kv-cache-dtype nvfp4 --block-size 32: 50 NVFP4
    sliding layers (16 KV heads, 32 slots of 144 B, window 1024) and 10 FP8
    full layers."""
    out = {}
    for i in range(60):
        name = f"model.layers.{i}.self_attn.attn"
        if i in FULL_LAYERS:
            out[name] = _full_spec(row_bytes)
        else:
            out[name] = SlidingWindowSpec(
                block_size=32,
                num_kv_heads=16,
                head_size=256,
                head_size_v=256,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.NVFP4,
                sliding_window=1024,
                num_head_slots=32,
                state_content_bytes=144,
            )
    return out


def _planner_config(layout: KVCacheLayout):
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
    )


def _plan(layout: KVCacheLayout, row_bytes: int | None, available: int):
    cfg = _planner_config(layout)
    groups = kp.get_kv_cache_groups(cfg, _specs(row_bytes))
    kp.validate_kv_cache_layout(layout, groups)
    config = kp.get_kv_cache_config_from_groups(cfg, groups, available)
    return groups, config, kp._get_kv_cache_bytes_per_block(groups, layout)


def test_full_layer_spec_row_bytes():
    assert _full_spec(None).page_size_bytes == 4 * 32 * 1024
    spec = _full_spec(ROW)
    assert spec.state_content_bytes == ROW
    assert spec.page_size_bytes == 4 * 32 * ROW == 81_920
    with pytest.raises(ValueError, match="FP8 E4M3"):
        _full_spec(ROW, kv_cache_dtype="nvfp4")


def test_planner_blhnc_640_vs_lbhnc_1024():
    available = 140 * 2**30
    groups, today, today_bpb = _plan(KVCacheLayout.LBHNC, None, available)
    assert len(groups) == 6
    assert today_bpb == 1_474_560
    groups, b4, b4_bpb = _plan(KVCacheLayout.BLHNC, ROW, available)
    # 10 sliding groups of 5 layers + the 10 full layers in one group.
    assert len(groups) == 11
    assert b4_bpb == 819_200
    assert {t.block_stride for t in b4.kv_cache_tensors} == {819_200}
    assert b4.num_blocks == available // 819_200
    assert today.num_blocks == available // 1_474_560
    assert 1.79 < b4.num_blocks / today.num_blocks < 1.81


def _full_layer_view(num_blocks: int = 4) -> tuple[torch.Tensor, object]:
    """One full layer's [B, H, N, C] view as the worker builds it under BLHNC."""
    _, config, _ = _plan(KVCacheLayout.BLHNC, ROW, 140 * 2**30)
    full_name = f"model.layers.{FULL_LAYERS[-1]}.self_attn.attn"
    tensor = next(t for t in config.kv_cache_tensors if full_name in t.layers)
    raw = torch.zeros(num_blocks * tensor.block_stride, dtype=torch.uint8)
    views = create_kv_cache_views(
        raw, _full_spec(ROW), num_blocks, KVCacheLayout.BLHNC, tensor
    )
    return views[tensor.layers.index(full_name)], tensor


def _flashinfer_impl():
    pytest.importorskip("flashinfer")
    from vllm.v1.attention.backends.flashinfer import FlashInferImpl

    fake = SimpleNamespace(
        _kv_cache_views=None,
        is_kvcache_nvfp4=False,
        kv_cache_dtype="fp8",
        head_size=HEAD_DIM,
        num_kv_heads=4,
        kv_sharing_target_layer_name=None,
    )
    return FlashInferImpl, fake


def test_flashinfer_overlapping_views():
    impl_cls, impl = _flashinfer_impl()
    view, tensor = _full_layer_view()
    assert view.shape == (4, 4, 32, ROW)
    assert view.stride() == (819_200, 32 * ROW, ROW, 1)
    # Row bytes 0..639 hold their own index mod 251, per (block, head, token).
    pattern = torch.arange(ROW, dtype=torch.int64) % 251
    view.copy_(pattern.to(torch.uint8).expand_as(view))

    views = impl_cls._get_kv_cache_views(impl, view, KVCacheLayout.BLHNC, ROW)
    k, v = views.kv
    assert k.dtype == v.dtype == torch.float8_e4m3fn
    assert k.shape == v.shape == (4, 4, 32, HEAD_DIM)
    assert k.stride() == v.stride() == (819_200, 32 * ROW, ROW, 1)
    base = views.permute.data_ptr()
    assert v.data_ptr() == base and k.data_ptr() == base + 128
    assert views.inner_dims_contiguous and views.layout_name == "HND"
    assert torch.equal(v.view(torch.uint8)[1, 2, 3].long(), pattern[:512])
    assert torch.equal(k.view(torch.uint8)[1, 2, 3].long(), pattern[128:])
    # The per-layer cache (#21) returns the same views on the next call.
    again = impl_cls._get_kv_cache_views(impl, view, KVCacheLayout.BLHNC, ROW)
    assert again is views

    impl._kv_cache_views = None
    with pytest.raises(ValueError, match="1024-byte"):
        impl_cls._get_kv_cache_views(impl, view, KVCacheLayout.BLHNC, 1024)


def test_flashinfer_refuses_kv_cache_update():
    impl_cls, impl = _flashinfer_impl()
    view, _ = _full_layer_view()
    layer = SimpleNamespace(k_eq_v_row_bytes=ROW)
    key = torch.zeros(1, 4, HEAD_DIM, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="do_kv_cache_update"):
        impl_cls.do_kv_cache_update(
            impl, layer, key, key, view, torch.zeros(1, dtype=torch.int64)
        )


def test_flashinfer_refuses_non_trtllm_paths():
    impl_cls, impl = _flashinfer_impl()
    view, _ = _full_layer_view()
    layer = SimpleNamespace(
        k_eq_v_row_bytes=ROW,
        _q_scale=torch.tensor(1.0),
        _q_scale_float=1.0,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
        _o_scale_float=None,
    )
    impl.bmm1_scale = 1.0
    impl.bmm2_scale = 1.0
    impl.o_sf_scale = None
    impl.scale = 1.0
    impl.sliding_window = (-1, -1)
    impl.dcp_world_size = 1
    impl.is_kvcache_nvfp4 = False
    impl.nvfp4_trtllm = False
    impl.logits_soft_cap = 0.0
    impl.alibi_slopes = None
    impl.sinks = None
    impl.q_data_type = torch.bfloat16
    impl.kv_cache_dtype = "fp8"
    impl.maybe_quant_query = lambda q, dtype, scale: q
    impl._get_kv_cache_views = lambda kv_cache, layout, row_bytes=None: (
        impl_cls._get_kv_cache_views(impl, kv_cache, layout, row_bytes)
    )
    query = torch.zeros(1, 32, HEAD_DIM, dtype=torch.bfloat16)
    output = torch.zeros_like(query)

    prefill_meta = SimpleNamespace(
        num_actual_tokens=1,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=1,
        kv_cache_layout=KVCacheLayout.BLHNC,
        prefill=SimpleNamespace(wrapper=SimpleNamespace()),
        decode=None,
        q_data_type_prefill=torch.bfloat16,
        q_data_type_decode=torch.bfloat16,
        causal=True,
    )
    with pytest.raises(NotImplementedError, match="TRTLLM FlashInfer prefill"):
        impl_cls.forward(impl, layer, query, None, None, view, prefill_meta, output)

    decode_meta = SimpleNamespace(
        num_actual_tokens=1,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        kv_cache_layout=KVCacheLayout.BLHNC,
        prefill=None,
        decode=SimpleNamespace(wrapper=SimpleNamespace()),
        q_data_type_prefill=torch.bfloat16,
        q_data_type_decode=torch.bfloat16,
        causal=True,
    )
    with pytest.raises(NotImplementedError, match="TRTLLM FlashInfer decode"):
        impl_cls.forward(impl, layer, query, None, None, view, decode_meta, output)


def test_spans():
    assert P_V == ((0, 64), (256, 320), (64, 256), (320, 512))
    assert P_K == ((64, 256), (320, 512), (0, 64), (256, 320))
    assert _index(P_V).tolist() == ROT + UNROT
    assert _index(P_K).tolist() == UNROT + ROT
    # Every boundary is a multiple of 64: lane chunks of 8 dims, NVFP4 blocks of
    # 16 columns and FP8 rows of 16 bytes stay whole.
    assert all(a % 64 == 0 and b % 64 == 0 for a, b in P_V + P_K)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    a, b = x[..., 0:64], x[..., 256:320]
    y[..., 0:64] = a * cos - b * sin
    y[..., 256:320] = b * cos + a * sin
    return y


def test_permutation_algebra():
    gen = torch.Generator().manual_seed(0)
    tokens, heads = 7, 3
    u = torch.randn(tokens, heads, HEAD_DIM, generator=gen, dtype=torch.float64)
    q = torch.randn(tokens, heads, HEAD_DIM, generator=gen, dtype=torch.float64)
    ang = torch.rand(tokens, 1, 64, generator=gen, dtype=torch.float64) * 6
    rope_u = _rope(u, ang.cos(), ang.sin())
    rot, unrot = torch.tensor(ROT), torch.tensor(UNROT)

    # The 640-byte row and its two views.
    row = torch.cat([u[..., rot], u[..., unrot], rope_u[..., rot]], dim=-1)
    assert row.shape[-1] == ROW
    v_view, k_view = row[..., :HEAD_DIM], row[..., ROW - HEAD_DIM :]
    assert torch.equal(
        v_view, permute_head_dims(u.flatten(1), HEAD_DIM, P_V).view_as(u)
    )
    assert torch.equal(k_view, rope_u[..., _index(P_K)])

    # q . k is unchanged when both take P_K order (the slice + cat of the
    # drafter equals an index gather).
    q_k = permute_head_dims(q.flatten(1), HEAD_DIM, P_K).view_as(q)
    assert torch.equal(q_k, q[..., _index(P_K)])
    torch.testing.assert_close(
        (q_k * k_view).sum(-1), (q * rope_u).sum(-1), rtol=1e-12, atol=1e-12
    )

    # o_proj with input columns permuted by P_V per head takes the attention
    # output in V-view order.
    out_natural = torch.randn(
        tokens, heads * HEAD_DIM, generator=gen, dtype=torch.float64
    )
    out_view = permute_head_dims(out_natural, HEAD_DIM, P_V)
    w = torch.randn(11, heads * HEAD_DIM, generator=gen, dtype=torch.float64)
    w_perm = permute_head_dims(w, HEAD_DIM, P_V)
    torch.testing.assert_close(out_view @ w_perm.T, out_natural @ w.T)
    # Inverse: un-permuting the V-view order gives natural order back.
    inv = torch.argsort(_index(P_V))
    assert torch.equal(
        out_view.view(tokens, heads, HEAD_DIM)[..., inv].flatten(1), out_natural
    )

    # NVFP4 (#24 draft body) quantizes 16-column blocks along the input dim:
    # each permuted block is one whole, aligned source block.
    src = _index(P_V)
    for blk in range(HEAD_DIM // 16):
        cols = src[blk * 16 : (blk + 1) * 16]
        assert cols[0] % 16 == 0 and torch.equal(
            cols, torch.arange(cols[0], cols[0] + 16)
        )


class _FakeRowLinear(nn.Module):
    """The attributes permute_o_proj_inputs_on_load reads from a
    RowParallelLinear, with an emulated TP rank's input narrowing."""

    def __init__(self, heads: int, out: int, tp_size: int, tp_rank: int, dtype):
        super().__init__()
        self.prefix = "model.layers.5.self_attn.o_proj"
        self.input_size = heads * HEAD_DIM
        self.input_size_per_partition = self.input_size // tp_size
        self.weight = nn.Parameter(
            torch.empty(out, self.input_size_per_partition, dtype=dtype),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(torch.ones(out), requires_grad=False)
        self.weight_scale.output_dim = 0
        start = tp_rank * self.input_size_per_partition

        def load(param, loaded):
            param.data.copy_(loaded[:, start : start + param.shape[1]])

        self.weight.weight_loader = load


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 1)])
def test_o_proj_load_permutation(dtype, tp_size, tp_rank):
    heads, out = 4, 6
    o_proj = _FakeRowLinear(heads, out, tp_size, tp_rank, dtype)
    permute_o_proj_inputs_on_load(o_proj, HEAD_DIM, ROPE_ANGLES)
    gen = torch.Generator().manual_seed(1)
    ckpt = torch.randn(out, heads * HEAD_DIM, generator=gen).to(dtype)
    o_proj.weight.weight_loader(o_proj.weight, ckpt)

    local_heads = heads // tp_size
    expected = (ckpt.view(torch.uint8) if dtype.itemsize == 1 else ckpt).view(
        out, heads, HEAD_DIM
    )[:, tp_rank * local_heads : (tp_rank + 1) * local_heads]
    expected = expected[..., _index(P_V)].flatten(1)
    got = o_proj.weight.data
    got = got.view(torch.uint8) if dtype.itemsize == 1 else got
    assert torch.equal(got, expected)

    with pytest.raises(ValueError, match="input columns"):
        o_proj.weight.weight_loader(o_proj.weight, ckpt[:, :HEAD_DIM])


def test_o_proj_refuses_input_dim_scales():
    o_proj = _FakeRowLinear(4, 6, 1, 0, torch.bfloat16)
    o_proj.weight_scale.input_dim = 1
    with pytest.raises(NotImplementedError, match="input dim"):
        permute_o_proj_inputs_on_load(o_proj, HEAD_DIM, ROPE_ANGLES)
    o_proj = _FakeRowLinear(4, 6, 1, 0, torch.bfloat16)
    o_proj.weight.packed_dim = 1
    with pytest.raises(NotImplementedError, match="packed"):
        permute_o_proj_inputs_on_load(o_proj, HEAD_DIM, ROPE_ANGLES)
    o_proj = _FakeRowLinear(4, 6, 1, 0, torch.bfloat16)
    o_proj.quant_method = SimpleNamespace(uses_meta_device=True)
    with pytest.raises(NotImplementedError, match="online quantization"):
        permute_o_proj_inputs_on_load(o_proj, HEAD_DIM, ROPE_ANGLES)
    o_proj = _FakeRowLinear(4, 6, 1, 0, torch.bfloat16)

    def online_process_loader(param, loaded):
        pass

    o_proj.weight.weight_loader = online_process_loader
    with pytest.raises(NotImplementedError, match="online quantization"):
        permute_o_proj_inputs_on_load(o_proj, HEAD_DIM, ROPE_ANGLES)


@pytest.mark.parametrize("layout", [None, "LBHNC", "LBNHC", "BLNHC"])
def test_layout_guard_refuses_non_blhnc(monkeypatch, layout):
    if layout is None:
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout)
    with pytest.raises(ValueError, match="BLHNC"):
        check_k_eq_v_single_store_layout()
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLHNC")
    check_k_eq_v_single_store_layout()


def _attn(k_scale: float = 1.0, v_scale: float = 1.0):
    return SimpleNamespace(
        layer_name="model.layers.59.self_attn.attn",
        _k_scale=torch.tensor(k_scale),
        _k_scale_float=k_scale,
        _k_scale_cpu=torch.tensor(k_scale),
        _v_scale_float=v_scale,
        impl=SimpleNamespace(bmm1_scale=0.123),
    )


def test_fold_k_norm_into_k_scale():
    attn = _attn()
    g = fold_k_norm_into_k_scale(
        attn, torch.full((HEAD_DIM,), 0.0601, dtype=torch.bfloat16), False
    )
    assert g == float(torch.tensor(0.0601, dtype=torch.bfloat16))
    assert attn._k_scale_float == g and attn._k_scale.item() == pytest.approx(g)
    assert attn._k_scale_cpu.item() == pytest.approx(g)
    assert attn.impl.bmm1_scale is None
    # Reload with the same or a changed k_norm value updates k_scale and clears
    # cached bmm1_scale.
    attn.impl.bmm1_scale = 0.456
    g2 = fold_k_norm_into_k_scale(
        attn, torch.full((HEAD_DIM,), 0.08, dtype=torch.bfloat16), False
    )
    assert g2 == float(torch.tensor(0.08, dtype=torch.bfloat16))
    assert attn._k_scale_float == g2 and attn._k_scale.item() == pytest.approx(g2)
    assert attn.impl.bmm1_scale is None

    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            fold_k_norm_into_k_scale(
                _attn(), torch.full((HEAD_DIM,), bad, dtype=torch.bfloat16), False
            )

    w = torch.full((HEAD_DIM,), 0.0625, dtype=torch.bfloat16)
    w[17] = 0.0654
    with pytest.raises(ValueError, match="one value for every dim"):
        fold_k_norm_into_k_scale(_attn(), w, False)
    with pytest.raises(ValueError, match="scale 1.0"):
        fold_k_norm_into_k_scale(
            _attn(v_scale=0.5),
            torch.full((HEAD_DIM,), 0.0625, dtype=torch.bfloat16),
            False,
        )

    # Dummy weights are random: k_norm gets one value first.
    dummy = torch.rand(HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)
    g = fold_k_norm_into_k_scale(_attn(), dummy, True)
    assert torch.equal(dummy, torch.full_like(dummy, g))


def _attention_stub(**overrides):
    stub = SimpleNamespace(
        is_kv_shared_layer=False,
        is_k_eq_v=True,
        head_dim=HEAD_DIM,
        _rope_angles=ROPE_ANGLES,
        _use_fused_qkv=True,
        _q_out_fp8=True,
        o_proj=_FakeRowLinear(4, 6, 1, 0, torch.bfloat16),
        attn=SimpleNamespace(
            kv_cache_dtype="fp8",
            attn_backend=SimpleNamespace(get_name=lambda: "FLASHINFER"),
            layer_name="model.layers.5.self_attn.attn",
        ),
    )
    for key, value in overrides.items():
        setattr(stub, key, value)
    return stub


def test_init_guard_lists_what_is_missing(monkeypatch):
    from vllm.model_executor.models import gemma4 as gemma4_mod

    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLHNC")
    cfg = SimpleNamespace(
        load_config=SimpleNamespace(load_format="sharded_state"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=2),
        lora_config=SimpleNamespace(),
    )
    monkeypatch.setattr(gemma4_mod, "get_current_vllm_config", lambda: cfg)
    stub = _attention_stub(
        is_k_eq_v=False,
        _rope_angles=128,
        _use_fused_qkv=False,
        _q_out_fp8=False,
        attn=SimpleNamespace(
            kv_cache_dtype="nvfp4",
            attn_backend=SimpleNamespace(get_name=lambda: "TRITON_ATTN"),
        ),
    )
    with pytest.raises(ValueError) as err:
        Gemma4Attention._init_k_eq_v_single_store(stub, "model.layers.5.self_attn")
    for missing in (
        "attention_k_eq_v",
        "128 rotated dims",
        "FP8 E4M3",
        "FlashInfer",
        "fused QKV kernel",
        "FP8 query quantization",
        "decode_context_parallel_size == 1",
        "LoRA disabled",
        "sharded_state",
    ):
        assert missing in str(err.value)

    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "LBHNC")
    with pytest.raises(ValueError, match="BLHNC"):
        Gemma4Attention._init_k_eq_v_single_store(
            _attention_stub(), "model.layers.5.self_attn"
        )

    # Missing CUDA launcher symbol fails at init, not on the first forward.
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLHNC")
    ok_cfg = SimpleNamespace(
        load_config=SimpleNamespace(load_format="auto"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        lora_config=None,
    )
    monkeypatch.setattr(gemma4_mod, "get_current_vllm_config", lambda: ok_cfg)

    def missing_symbol():
        raise RuntimeError("missing single-store symbol")

    monkeypatch.setattr(gemma4_mod, "_load_qkv_single_store_launcher", missing_symbol)
    with pytest.raises(RuntimeError, match="single-store symbol"):
        Gemma4Attention._init_k_eq_v_single_store(
            _attention_stub(), "model.layers.5.self_attn"
        )


def test_speculator_kv_sharing_checks_row_bytes():
    from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator

    target_name = "model.layers.0.self_attn.attn"
    draft_attn = SimpleNamespace(
        kv_sharing_target_layer_name=None,
        k_eq_v_row_bytes=ROW,
        _k_scale=torch.tensor(1.0),
        _v_scale=torch.tensor(1.0),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
        _k_scale_cpu=torch.tensor(1.0),
        _v_scale_cpu=torch.tensor(1.0),
    )
    target_attn = SimpleNamespace(
        k_eq_v_row_bytes=None,
        _k_scale=torch.tensor(1.0),
        _v_scale=torch.tensor(1.0),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
        _k_scale_cpu=torch.tensor(1.0),
        _v_scale_cpu=torch.tensor(1.0),
    )
    text_cfg = SimpleNamespace(
        layer_types=["full_attention"],
        num_hidden_layers=1,
        num_kv_shared_layers=0,
    )
    hf_cfg = SimpleNamespace(get_text_config=lambda: text_cfg)
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=draft_attn))]
        )
    )
    spec = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=hf_cfg)
        ),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_config=hf_cfg),
            compilation_config=SimpleNamespace(
                static_forward_context={target_name: target_attn}
            ),
        ),
    )
    with pytest.raises(ValueError, match="k_eq_v_row_bytes"):
        Gemma4Speculator._setup_gemma4_kv_sharing(spec, model, [target_name])


def test_unfused_fallback_refused():
    stub = _attention_stub(
        _use_fused_qkv=False,
        k_eq_v_single_store=True,
        qkv_proj=lambda x: (torch.zeros(2, (32 + 4) * HEAD_DIM), None),
    )
    with pytest.raises(RuntimeError, match="fused QKV kernel"):
        Gemma4Attention._project_qkv(stub, torch.zeros(2, dtype=torch.long), None)


def test_gemma4_env_defaults_on_and_opt_out(monkeypatch):
    from vllm import envs

    for name in (
        "VLLM_GEMMA4_LAST_LAYER_SKIP",
        "VLLM_GEMMA4_DRAFT_ROW_SKIP",
        "VLLM_GEMMA4_K_EQ_V_SINGLE_STORE",
        "VLLM_GEMMA4_H512_2CTA_PREFILL",
    ):
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) is True
        monkeypatch.setenv(name, "0")
        assert getattr(envs, name) is False
        monkeypatch.setenv(name, "1")
        assert getattr(envs, name) is True


def test_expected_layout_and_auto_eligibility(monkeypatch):
    from vllm.model_executor.models import gemma4 as gemma4_mod

    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    blhnc_backend = SimpleNamespace(
        get_name=lambda: "FLASHINFER",
        supported_kv_cache_layouts=lambda: (KVCacheLayout.BLHNC, KVCacheLayout.LBHNC),
    )
    lbhnc_backend = SimpleNamespace(
        get_name=lambda: "FLASHINFER",
        supported_kv_cache_layouts=lambda: (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC),
    )
    ok_cfg = SimpleNamespace(
        load_config=SimpleNamespace(load_format="auto"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        lora_config=None,
        cache_config=SimpleNamespace(kv_cache_layout=None),
        kv_transfer_config=None,
    )
    monkeypatch.setattr(gemma4_mod, "get_current_vllm_config", lambda: ok_cfg)
    monkeypatch.setattr(gemma4_mod, "_load_qkv_single_store_launcher", lambda: object())

    # Without VLLM_KV_CACHE_LAYOUT set, a BLHNC-preferring backend auto-enables.
    stub = _attention_stub(
        attn=SimpleNamespace(
            kv_cache_dtype="fp8",
            attn_backend=blhnc_backend,
            layer_name="model.layers.5.self_attn.attn",
        )
    )
    assert (
        Gemma4Attention._init_k_eq_v_single_store(
            stub, "model.layers.5.self_attn", strict=False
        )
        is True
    )
    assert stub.attn.k_eq_v_row_bytes == ROW

    # Non-BLHNC preferred backend or explicit non-BLHNC layout skips cleanly.
    lbhnc_stub = _attention_stub(
        attn=SimpleNamespace(
            kv_cache_dtype="fp8",
            attn_backend=lbhnc_backend,
            layer_name="model.layers.5.self_attn.attn",
        )
    )
    assert (
        Gemma4Attention._init_k_eq_v_single_store(
            lbhnc_stub, "model.layers.5.self_attn", strict=False
        )
        is False
    )
    assert not hasattr(lbhnc_stub.attn, "k_eq_v_row_bytes")

    # Connector requiring LBHNC prevents auto-enable even when backend prefers BLHNC.
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.utils.get_kv_connector_cache_layout",
        lambda _cfg: "LBHNC",
    )
    conn_cfg = SimpleNamespace(
        load_config=SimpleNamespace(load_format="auto"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        lora_config=None,
        cache_config=SimpleNamespace(kv_cache_layout=None),
        kv_transfer_config=SimpleNamespace(kv_connector="OffloadingConnector"),
    )
    monkeypatch.setattr(gemma4_mod, "get_current_vllm_config", lambda: conn_cfg)
    conn_stub = _attention_stub(
        attn=SimpleNamespace(
            kv_cache_dtype="fp8",
            attn_backend=blhnc_backend,
            layer_name="model.layers.5.self_attn.attn",
        )
    )
    assert (
        Gemma4Attention._init_k_eq_v_single_store(
            conn_stub, "model.layers.5.self_attn", strict=False
        )
        is False
    )

    # Packed o_proj or missing launcher skips cleanly in auto mode.
    monkeypatch.setattr(gemma4_mod, "get_current_vllm_config", lambda: ok_cfg)
    packed_o_proj = _FakeRowLinear(4, 6, 1, 0, torch.bfloat16)
    packed_o_proj.weight.packed_dim = 1
    packed_stub = _attention_stub(
        o_proj=packed_o_proj,
        attn=SimpleNamespace(
            kv_cache_dtype="fp8",
            attn_backend=blhnc_backend,
            layer_name="model.layers.5.self_attn.attn",
        ),
    )
    assert (
        Gemma4Attention._init_k_eq_v_single_store(
            packed_stub, "model.layers.5.self_attn", strict=False
        )
        is False
    )

    def missing_launcher():
        raise RuntimeError("missing launcher")

    monkeypatch.setattr(gemma4_mod, "_load_qkv_single_store_launcher", missing_launcher)
    no_launcher_stub = _attention_stub(
        attn=SimpleNamespace(
            kv_cache_dtype="fp8",
            attn_backend=blhnc_backend,
            layer_name="model.layers.5.self_attn.attn",
        )
    )
    assert (
        Gemma4Attention._init_k_eq_v_single_store(
            no_launcher_stub, "model.layers.5.self_attn", strict=False
        )
        is False
    )


def test_mtp_auto_single_store_mirrors_target(monkeypatch):
    from vllm.model_executor.models import gemma4_mtp as mtp_mod

    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    blhnc_backend = SimpleNamespace(
        get_name=lambda: "FLASHINFER",
        supported_kv_cache_layouts=lambda: (KVCacheLayout.BLHNC, KVCacheLayout.LBHNC),
    )

    def make_draft():
        return SimpleNamespace(
            head_dim=HEAD_DIM,
            rotary_emb=SimpleNamespace(rope_angles=ROPE_ANGLES),
            o_proj=_FakeRowLinear(4, 6, 1, 0, torch.bfloat16),
            _q_spans_k=(),
            attn=SimpleNamespace(
                kv_cache_dtype="fp8",
                attn_backend=blhnc_backend,
                impl=SimpleNamespace(supports_quant_query_input=True),
                k_eq_v_row_bytes=None,
            ),
        )

    # Target without single-store: draft auto mode stays disabled.
    target_off = SimpleNamespace(k_eq_v_row_bytes=None)
    cfg_off = SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_layout=None),
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(
            static_forward_context={"model.layers.59.self_attn.attn": target_off}
        ),
    )
    monkeypatch.setattr(mtp_mod, "get_current_vllm_config", lambda: cfg_off)
    draft_off = make_draft()
    assert (
        mtp_mod.Gemma4MTPAttention._init_k_eq_v_single_store(
            draft_off, "model.layers.1.self_attn", strict=False
        )
        is False
    )
    assert draft_off.attn.k_eq_v_row_bytes is None

    # Target with single-store: draft auto mode enables and matches row bytes.
    target_on = SimpleNamespace(k_eq_v_row_bytes=ROW)
    cfg_on = SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_layout=None),
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(
            static_forward_context={"model.layers.59.self_attn.attn": target_on}
        ),
    )
    monkeypatch.setattr(mtp_mod, "get_current_vllm_config", lambda: cfg_on)
    draft_on = make_draft()
    assert (
        mtp_mod.Gemma4MTPAttention._init_k_eq_v_single_store(
            draft_on, "model.layers.1.self_attn", strict=False
        )
        is True
    )
    assert draft_on.attn.k_eq_v_row_bytes == ROW
    assert draft_on._q_spans_k == P_K
