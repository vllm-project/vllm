# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 decode on AITER's prebuilt gfx942 kernels against the default path."""

import functools
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers import utils
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.kimi_k3.amd import gfx942_decode
from vllm.models.kimi_k3.amd import mla as amd_mla
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

SWITCH = "VLLM_ROCM_USE_AITER_GFX942_DECODE"
HEADS, LQ, L, P, R, V = 96, 1536, 512, 128, 64, 128
HIDDEN, SLOTS = 64, 40

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="AITER kernels require ROCm"
)


def _bf16(*shape: int, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(shape, device="cuda") * scale).to(torch.bfloat16)


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.uint8)


def _replayed(call) -> torch.Tensor:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    graph.replay()
    return out


@pytest.mark.parametrize("shape", sorted(utils._AITER_LARGE_NK))
def test_projection_has_the_bits_of_the_default(monkeypatch, shape) -> None:
    find, rows = utils._aiter_large_nk_gemm, []
    if find(16, *shape) is None:
        pytest.skip("needs AITER's gemm_a16w16_large_nk and an MI300X")

    def counted(n, m, k):
        if find(n, m, k) is not None:
            rows.append(n)
        return find(n, m, k)

    monkeypatch.setattr(utils, "_aiter_large_nk_gemm", counted)
    set_random_seed(0)
    weight = _bf16(*shape, scale=0.02)
    for m in range(1, 18):
        run = functools.partial(
            utils.rocm_unquantized_gemm_impl, _bf16(m, shape[1]), weight
        )
        monkeypatch.setenv(SWITCH, "1")
        out = _replayed(run)
        monkeypatch.setenv(SWITCH, "0")
        assert torch.equal(_bits(out), _bits(_replayed(run))), m
    assert rows[-11:] == list(range(6, 17))
    monkeypatch.setenv(SWITCH, "1")
    rows.clear()
    utils.rocm_unquantized_gemm_impl(_bf16(16, shape[1]), weight)
    assert not rows


class _Impl:
    def __init__(self) -> None:
        self.query_heads: list[int] = []

    def decode_96h(self, metadata):
        return object()

    def forward_mqa(self, q, kv_cache, metadata, layer):
        self.query_heads.append(q.stride(0) // q.stride(1))
        return (q[..., :L].float() * 0.01).to(torch.bfloat16), None


class _WholeAttention:
    def __init__(self, attn: SimpleNamespace) -> None:
        self.__dict__.update(attn.__dict__)

    def __call__(self, q: torch.Tensor, *_, **__) -> torch.Tensor:
        return _bf16(q.shape[0], HEADS * V)


def _layer(gate_fused: bool) -> nn.Module:
    set_random_seed(0)
    layer = object.__new__(amd_mla.KimiK3MultiHeadLatentAttentionWrapper)
    nn.Module.__init__(layer)
    widths = LQ + L + R + (HEADS * V if gate_fused else 0)
    w_a, w_g, w_o = (
        _bf16(n, k, scale=0.05)
        for n, k in ((widths, HIDDEN), (HEADS * V, HIDDEN), (HIDDEN, HEADS * V))
    )
    norms = [RMSNorm(size, eps=1e-6).to("cuda", torch.bfloat16) for size in (LQ, L)]
    for norm in norms:
        nn.init.normal_(norm.weight, 1.0, 0.1)
    kv_b, q_b = _bf16(HEADS * (P + V), L, scale=0.03), _bf16(HEADS * (P + R), LQ)
    split = kv_b.view(HEADS, P + V, L).transpose(1, 2)
    attn = SimpleNamespace(
        layer_name="test",
        kv_b_proj=SimpleNamespace(weight=kv_b),
        impl=_Impl(),
        num_heads=HEADS,
        kv_lora_rank=L,
        v_head_dim=V,
        W_UV=split[..., P:].contiguous(),
        is_aiter_triton_fp4_bmm_enabled=False,
        is_aiter_triton_fp8_bmm_enabled=False,
        is_aiter_triton_bf16_bmm_enabled=False,
        is_amx_bmm_enabled=False,
    )
    attn._apply_lora_projection = lambda *_, **__: None
    attn._v_up_proj = functools.partial(MLAAttention._v_up_proj, attn)
    fields = dict(
        fused_qkv_a_proj=lambda x: (x @ w_a.T, None),
        g_proj=None if gate_fused else lambda x: (x @ w_g.T, None),
        o_proj=lambda x: (x @ w_o.T, None),
        q_a_layernorm=norms[0],
        kv_a_layernorm=norms[1],
        q_b_proj=SimpleNamespace(weight=q_b),
        rotary_emb=None,
        indexer=None,
        mla_attn=attn,
        num_heads=HEADS,
        q_lora_rank=LQ,
        kv_lora_rank=L,
        qk_nope_head_dim=P,
        qk_rope_head_dim=R,
        qk_head_dim=P + R,
        v_head_dim=V,
        dcp_q_replicate=False,
        _use_eager_qk_rmsnorm_fusion=True,
        _fused_qk_prep=True,
        _identity_rope=None,
        _qkv_gate_fused=gate_fused,
        _fused_q_heads=HEADS,
        _zero_positions=torch.zeros(64, dtype=torch.int64, device="cuda"),
        _fold_qb_uk=True,
        _w_fold=layer._compute_w_fold(
            q_b * 0.02, split[..., :P].transpose(0, 1), HEADS, P, R
        ),
    )
    for name, value in fields.items():
        object.__setattr__(layer, name, value)
    return layer


def _run(monkeypatch, layer, x, slots, switch: str, mode=CUDAGraphMode.NONE):
    m = x.shape[0]
    calls = {"query": 0, "value_gate": 0}
    aiter = gfx942_decode._aiter()

    def counted(name):
        def call(*args):
            calls[name] += 1
            return getattr(aiter, name)(*args)

        return call

    fakes = SimpleNamespace(
        supports=aiter.supports, **{name: counted(name) for name in calls}
    )
    metadata = SimpleNamespace(
        num_actual_tokens=m,
        num_decode_tokens=m,
        decode=SimpleNamespace(padded_num_heads=128),
    )
    cache = torch.zeros(SLOTS, 1, L + R, dtype=torch.uint8, device="cuda")
    one = torch.ones(1, device="cuda")
    scales = SimpleNamespace(_q_scale=one * 0.02, _k_scale=one * 0.03)

    def context(_):
        return metadata, scales, cache, slots

    with monkeypatch.context() as patch:
        patch.setenv(SWITCH, switch)
        patch.setattr(gfx942_decode, "_aiter", lambda: fakes)
        patch.setattr(gfx942_decode, "get_attention_context", context)
        patch.setattr(amd_mla, "get_attention_context", context)
        with override_forward_context(SimpleNamespace(cudagraph_runtime_mode=mode)):
            out = layer.forward(torch.arange(m, device="cuda"), x)
    return out, cache, calls


needs_kernels = pytest.mark.skipif(
    gfx942_decode._aiter() is None
    or not gfx942_decode._aiter().supports(1, HEADS, L, LQ, V),
    reason="needs AITER's mla_decode_96h and an MI300X",
)


@needs_kernels
@pytest.mark.parametrize("gate_fused", [True, False])
@pytest.mark.parametrize("m", [1, 4, 16])
def test_layer_has_the_bits_of_the_default(
    monkeypatch, default_vllm_config, m, gate_fused
) -> None:
    layer = _layer(gate_fused)
    x, slots = _bf16(m, HIDDEN), torch.randperm(SLOTS, device="cuda")[:m]
    out, cache, calls = _run(monkeypatch, layer, x, slots, "1")
    want, want_cache, off = _run(monkeypatch, layer, x, slots, "0")
    assert calls == {"query": 1, "value_gate": 1}
    assert off == {"query": 0, "value_gate": 0}
    assert want.isfinite().all() and want.any() and want_cache.any()
    assert torch.equal(_bits(out), _bits(want))
    assert torch.equal(cache, want_cache)
    assert layer.mla_attn.impl.query_heads == [128, 128]


@needs_kernels
@pytest.mark.parametrize("reason", ["rows", "piecewise", "lora", "decode"])
def test_layer_keeps_the_default_path(monkeypatch, default_vllm_config, reason) -> None:
    layer = _layer(True)
    m = 17 if reason == "rows" else 4
    mode = CUDAGraphMode.PIECEWISE if reason == "piecewise" else CUDAGraphMode.NONE
    if reason == "piecewise":
        object.__setattr__(layer, "mla_attn", _WholeAttention(layer.mla_attn))
        object.__setattr__(layer, "q_b_proj", lambda q: (_bf16(m, HEADS * (P + R)), 0))
    if reason == "lora":
        layer.mla_attn.kv_b_proj.apply_mla_absorbed_kv_b_lora = None
    if reason == "decode":
        layer.mla_attn.impl.decode_96h = lambda _: None
    slots = torch.arange(m, device="cuda")
    _, _, calls = _run(monkeypatch, layer, _bf16(m, HIDDEN), slots, "1", mode)
    assert calls == {"query": 0, "value_gate": 0}
