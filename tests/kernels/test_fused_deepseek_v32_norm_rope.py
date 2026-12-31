# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the horizontally-fused deepseek_v32 (NVIDIA SM100) Triton
kernels used by the specialized DSA model:

  fused_norm_rope
    - q  : q_lora RMSNorm
    - kv : kv_lora RMSNorm + (interleaved) RoPE on k_pe + MLA cache insert
           (bf16 or per-tensor fp8)
    - idx: indexer-K LayerNorm + RoPE (interleaved or NeoX) + UE8M0 fp8 quant +
           packed indexer cache insert; plus the top-k buffer (-1) fill
  fused_q
    - mqa: ql_nope + (interleaved) RoPE'd q_pe, concat-quantized to the fp8 MQA
           query
    - idx: indexer-Q RoPE (interleaved or NeoX) + UE8M0 fp8 quant + folded
           index weights
  fused_eh_norm (MTP): zero-at-pos-0 + enorm RMSNorm(embeds) + hnorm
           RMSNorm(prev), concatenated side-by-side

Each kernel is compared against a PyTorch reference. The kernel keeps the whole
pipeline in fp32 and rounds once, so it can land on the opposite side of a
round-to-nearest tie from the reference for a few elements: deterministic fp8
outputs are checked within 1 representable-step (ULP); bf16 norm/RoPE outputs use
rtol/atol=1e-2 (the tolerance the sibling deepseek_v4 fused-kernel test uses).
"""

import sys
from functools import partial
from typing import NamedTuple

import pytest
import torch

from vllm.models.common.ops.fused_eh_norm import fused_eh_norm
from vllm.models.deepseek_v32.common import kernels as K
from vllm.platforms import current_platform
from vllm.utils import import_utils
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0

EPS = 1e-6


class ModelConfig(NamedTuple):
    """Per-model attention dims (num_heads is the TP8 local count)."""

    q_lora: int
    kv_lora: int
    rope_dim: int
    num_heads: int
    index_heads: int
    index_head_dim: int
    hidden: int


MODEL_CONFIGS = [
    ModelConfig(2048, 512, 64, 8, 32, 128, 6144),  # GLM-5.2
    ModelConfig(1536, 512, 64, 16, 64, 128, 7168),  # DeepSeek-V3.2
]
MODEL_IDS = ["glm5.2", "dsv3.2"]

pytestmark = pytest.mark.skipif(
    not current_platform.supports_fp8(),
    reason="deepseek_v32 fused kernels require fp8 support",
)


# ── reference helpers ────────────────────────────────────────────────────────


def make_cos_sin(max_pos: int, rot_dim: int, device) -> torch.Tensor:
    """cos||sin cache: row[pos] = [cos(theta)(rot/2), sin(theta)(rot/2)]."""
    half = rot_dim // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
    )
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla"])
@pytest.mark.parametrize("interleave", [False, True])
def test_local_query_rows_preserve_full_cache_writes(cache_dtype, interleave):
    """SP's gathered cache inputs must preserve the fused writer's values."""
    torch.manual_seed(63956)
    tokens = 129
    device = "cuda"
    q = torch.randn(tokens, 256, device=device, dtype=torch.bfloat16)
    kv = torch.randn(tokens, 512, device=device, dtype=torch.bfloat16)
    pe = torch.randn(tokens, 64, device=device, dtype=torch.bfloat16)
    ik = torch.randn(tokens, 128, device=device, dtype=torch.bfloat16)
    qw = torch.ones(256, device=device, dtype=torch.bfloat16)
    kvw = torch.ones(512, device=device, dtype=torch.bfloat16)
    ikw = torch.ones(128, device=device, dtype=torch.float32)
    ikb = torch.zeros_like(ikw)
    positions = torch.arange(tokens, device=device)
    slots = positions.flip(0)
    cos_sin = make_cos_sin(tokens, 64, device)
    topk = torch.empty(tokens, 2048, device=device, dtype=torch.int32)
    storage_dtype = torch.bfloat16 if cache_dtype == "auto" else torch.uint8
    width = 576 if cache_dtype == "auto" else 656
    fused_cache = torch.zeros(3, 64, width, device=device, dtype=storage_dtype)
    fused_index = torch.zeros(3, 64, 132, device=device, dtype=torch.uint8)
    scale = torch.ones(1, device=device, dtype=torch.float32)
    reference_q = K.fused_norm_rope(
        positions,
        q,
        qw,
        EPS,
        kv,
        kvw,
        EPS,
        pe,
        cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        cos_sin,
        topk,
        slot_mapping=slots,
        indexer_slot_mapping=slots,
        mla_kv_cache=fused_cache,
        mla_kv_cache_dtype=cache_dtype,
        mla_k_scale=scale,
        indexer_k_cache=fused_index,
        index_rope_interleave=interleave,
    )
    packed = torch.cat((kv, pe, ik), dim=-1)
    actual_cache = torch.zeros_like(fused_cache)
    actual_index = torch.zeros_like(fused_index)
    # Full backing storage exposes accidental writes beyond local Q rows.
    query_storage = torch.full_like(q, 123)
    local_tokens = 65
    actual_q = K.fused_norm_rope(
        positions,
        q[:local_tokens],
        qw,
        EPS,
        packed[:, :512],
        kvw,
        EPS,
        packed[:, 512:576],
        cos_sin,
        packed[:, 576:],
        ikw,
        ikb,
        EPS,
        cos_sin,
        topk,
        slot_mapping=slots,
        indexer_slot_mapping=slots,
        mla_kv_cache=actual_cache,
        mla_kv_cache_dtype=cache_dtype,
        mla_k_scale=scale,
        indexer_k_cache=actual_index,
        index_rope_interleave=interleave,
        q_c_out=query_storage[:local_tokens],
    )
    torch.testing.assert_close(actual_q, reference_q[:local_tokens], rtol=0, atol=0)
    assert torch.all(query_storage[local_tokens:] == 123)
    torch.testing.assert_close(actual_cache, fused_cache, rtol=0, atol=0)
    torch.testing.assert_close(actual_index, fused_index, rtol=0, atol=0)


def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """RMSNorm matching kernels._rms_norm (fp32, eps inside rsqrt). Returns fp32."""
    xf = x.float()
    ms = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(ms + EPS) * w.float()


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    return (xf - mean) * torch.rsqrt(var + EPS) * w.float() + b.float()


def rope(
    x: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor, interleave: bool
) -> torch.Tensor:
    """Apply RoPE to the first `rot_dim` elements of x's last dim.

    x: [..., head_dim] fp32. `cos_sin` is [max_pos, rot_dim]. `interleave`
    selects adjacent-pair (GLM) vs split-half NeoX (DeepSeek-V3.2) layout.
    """
    rot = cos_sin.shape[-1]
    half = rot // 2
    cs = cos_sin[pos.long()]
    cos, sin = cs[..., :half], cs[..., half:]
    out = x.float().clone()
    r = out[..., :rot]
    if interleave:
        x1, x2 = r[..., 0::2].clone(), r[..., 1::2].clone()
        r[..., 0::2] = x1 * cos - x2 * sin
        r[..., 1::2] = x2 * cos + x1 * sin
    else:
        x1, x2 = r[..., :half].clone(), r[..., half:].clone()
        r[..., :half] = x1 * cos - x2 * sin
        r[..., half:] = x2 * cos + x1 * sin
    return out


def indexer_scales(scale_bytes: torch.Tensor) -> torch.Tensor:
    """Per-token fp32 scales from the indexer cache's 4 scale bytes per token."""
    if not mqa_logits_use_mx_scales():
        return scale_bytes.view(torch.float32)
    # MX scales: the power-of-two scale's exponent as 4 equal UE8M0 bytes.
    ue8m0 = scale_bytes.view(-1, 4)
    assert (ue8m0 == ue8m0[:, :1]).all(), "MX scale bytes differ within a token"
    return (ue8m0[:, 0].to(torch.int32) << 23).view(torch.float32)


def ue8m0_quant(vals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row (last dim) UE8M0 fp8 quant matching kernels._fp8_ue8m0_quantize."""
    amax = vals.float().abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax, min=1e-4) / FP8_MAX
    scale = torch.exp2(torch.ceil(torch.log2(scale)))
    q = (vals.float() / scale).to(FP8)
    return q, scale.squeeze(-1)


def _bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    def key(t):
        u = t.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        return torch.where(u >= 0x8000, 0xFFFF - u, u + 0x8000)

    return int((key(a) - key(b)).abs().max().item())


def _fp8_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    def key(t):
        u = t.contiguous().view(torch.uint8).to(torch.int64)
        return torch.where(u >= 0x80, 0xFF - u, u + 0x80)

    return int((key(a) - key(b)).abs().max().item())


def assert_bf16(got: torch.Tensor, ref_fp32: torch.Tensor, msg: str):
    # Kernel keeps RMSNorm/RoPE in fp32 and rounds to bf16 once; the fp32
    # reduction/FMA order differs from torch, so a few elements land on the
    # opposite side of a round-to-nearest tie. Use the same tolerance the
    # sibling deepseek_v4 fused-kernel test uses for this bf16 norm+rope class.
    torch.testing.assert_close(
        got.float(), ref_fp32.float(), rtol=1e-2, atol=1e-2, msg=lambda m: f"{msg}: {m}"
    )


def assert_fp8(got: torch.Tensor, ref: torch.Tensor, msg: str):
    assert _fp8_ulp(got, ref) <= 1, f"{msg}: >1 fp8 ULP"


# ── fused_norm_rope ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 512, 4096])
@pytest.mark.parametrize("index_interleave", [True, False])
@pytest.mark.parametrize("mla_dtype", ["auto", "bfloat16", "fp8"])
def test_fused_norm_rope(
    num_tokens: int, index_interleave: bool, mla_dtype: str, cfg: ModelConfig
):
    torch.manual_seed(0)
    dev = "cuda"
    max_pos = 8192
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64) % max_pos

    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    ik = torch.randn(num_tokens, cfg.index_head_dim, device=dev, dtype=torch.bfloat16)
    ikw = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    ikb = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)

    mla_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)  # MLA k_pe: interleaved
    idx_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)

    bs = max_pos  # single block covering all tokens
    mla_dim = cfg.kv_lora + cfg.rope_dim
    mla_fp8 = mla_dtype == "fp8"
    unit_scale = (
        mla_fp8 and cfg == MODEL_CONFIGS[0] and num_tokens == 4 and index_interleave
    )
    if mla_fp8:
        mla_cache = torch.zeros(1, bs, mla_dim, device=dev, dtype=torch.uint8)
        mla_k_scale = torch.tensor(
            [1.0 if unit_scale else 0.3], device=dev, dtype=torch.float32
        )
    else:
        mla_cache = torch.zeros(1, bs, mla_dim, device=dev, dtype=torch.bfloat16)
        mla_k_scale = None
    idx_row = cfg.index_head_dim + cfg.index_head_dim // 128 * 4  # 132
    idx_cache = torch.zeros(1, bs, idx_row, device=dev, dtype=torch.uint8)
    slot = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    topk = torch.full((num_tokens, 2048), 7, device=dev, dtype=torch.int32)

    q_out = K.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        mla_cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        idx_cos_sin,
        topk,
        slot_mapping=slot,
        indexer_k_cache=idx_cache,
        mla_kv_cache=mla_cache,
        mla_kv_cache_dtype=mla_dtype,
        mla_k_scale=mla_k_scale,
        skip_scale=unit_scale,
        has_indexer=True,
        index_rope_interleave=index_interleave,
    )

    # q_lora RMSNorm
    assert_bf16(q_out, rms_norm(q_c, qw), "q_c rmsnorm")

    # MLA cache: [kv_c_normed | k_pe_roped(interleaved)]
    kv_ref = rms_norm(kv_c, kvw)
    kpe_ref = rope(k_pe.float(), pos, mla_cos_sin, interleave=True)
    if mla_fp8:
        cache = mla_cache.view(FP8)[0, :num_tokens]
        s = mla_k_scale.item()
        assert_fp8(cache[:, : cfg.kv_lora], (kv_ref / s).to(FP8), "MLA kv fp8")
        assert_fp8(cache[:, cfg.kv_lora :], (kpe_ref / s).to(FP8), "MLA k_pe fp8")
    else:
        cache = mla_cache[0, :num_tokens]
        assert_bf16(cache[:, : cfg.kv_lora], kv_ref, "MLA kv bf16")
        assert_bf16(cache[:, cfg.kv_lora :], kpe_ref, "MLA k_pe bf16")

    # Indexer-K cache (packed [bs*head_dim fp8 | bs*4 fp32 scale]).
    ik_ref = layer_norm(ik, ikw, ikb)
    ik_ref = rope(ik_ref, pos, idx_cos_sin, interleave=index_interleave)
    q_ref, s_ref = ue8m0_quant(ik_ref)
    flat = idx_cache[0].reshape(-1)
    vals = flat[: bs * cfg.index_head_dim].view(FP8).reshape(bs, cfg.index_head_dim)
    scales = indexer_scales(flat[bs * cfg.index_head_dim :])
    assert_fp8(vals[:num_tokens], q_ref, "indexer-K fp8")
    torch.testing.assert_close(scales[:num_tokens], s_ref, rtol=0, atol=0)

    # Top-k buffer cleared to -1 on indexer layers.
    assert (topk == -1).all(), "topk buffer not cleared on indexer layer"


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
def test_fused_norm_rope_packed_indexer_block_stride(cfg: ModelConfig):
    """Indexer writes use their HMA block stride and independent slot map."""
    torch.manual_seed(7)
    dev = "cuda"
    num_tokens = block_size = 2
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    ik = torch.randn(num_tokens, cfg.index_head_dim, device=dev, dtype=torch.bfloat16)
    ikw = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    ikb = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    cos_sin = make_cos_sin(32, cfg.rope_dim, dev)

    idx_row = cfg.index_head_dim + cfg.index_head_dim // 128 * 4
    packed_block_stride = block_size * idx_row + 64
    backing = torch.zeros(2 * packed_block_stride, device=dev, dtype=torch.uint8)
    idx_cache = torch.as_strided(
        backing,
        (2, block_size, idx_row),
        (packed_block_stride, idx_row, 1),
    )
    mla_cache = torch.zeros(
        1,
        block_size,
        cfg.kv_lora + cfg.rope_dim,
        device=dev,
        dtype=torch.bfloat16,
    )
    topk = torch.zeros(num_tokens, 8, device=dev, dtype=torch.int32)

    K.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        cos_sin,
        topk,
        slot_mapping=torch.arange(num_tokens, device=dev, dtype=torch.int64),
        indexer_slot_mapping=torch.arange(
            block_size, block_size + num_tokens, device=dev, dtype=torch.int64
        ),
        indexer_k_cache=idx_cache,
        mla_kv_cache=mla_cache,
        has_indexer=True,
    )

    ik_ref = rope(layer_norm(ik, ikw, ikb), pos, cos_sin, interleave=False)
    q_ref, s_ref = ue8m0_quant(ik_ref)
    packed = idx_cache[1].reshape(-1)
    values = (
        packed[: block_size * cfg.index_head_dim]
        .view(FP8)
        .view(block_size, cfg.index_head_dim)
    )
    scales = indexer_scales(packed[block_size * cfg.index_head_dim :])
    assert_fp8(values, q_ref, "packed indexer-K fp8")
    torch.testing.assert_close(scales, s_ref, rtol=0, atol=0)
    assert (backing[block_size * idx_row : packed_block_stride] == 0).all()


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("owner", [None, "mla", "indexer"])
def test_fused_norm_rope_independent_cache_slots(cfg: ModelConfig, owner):
    """DCP needs Q and K on every rank, but each cache writes only its slots."""
    torch.manual_seed(7)
    dev = "cuda"
    num_tokens = 4
    max_pos = 16
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)

    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    ik = torch.randn(num_tokens, cfg.index_head_dim, device=dev, dtype=torch.bfloat16)
    ikw = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    ikb = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)

    mla_cache = torch.zeros(
        1, max_pos, cfg.kv_lora + cfg.rope_dim, device=dev, dtype=torch.bfloat16
    )
    idx_row = cfg.index_head_dim + cfg.index_head_dim // 128 * 4
    # A guard block catches writes to the -1 sentinel.
    idx_cache = torch.zeros(2, max_pos, idx_row, device=dev, dtype=torch.uint8)
    no_local_slots = torch.full((num_tokens,), -1, device=dev, dtype=torch.int64)
    topk = torch.full((num_tokens, 2048), 7, device=dev, dtype=torch.int32)
    kv_out = torch.empty_like(kv_c)
    kpe_out = torch.empty_like(k_pe)

    q_out = K.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        cos_sin,
        topk,
        slot_mapping=pos if owner == "mla" else no_local_slots,
        indexer_slot_mapping=pos if owner == "indexer" else no_local_slots,
        indexer_k_cache=idx_cache[1:],
        mla_kv_cache=mla_cache,
        mla_kv_cache_dtype="auto",
        mla_k_scale=None,
        has_indexer=True,
        index_rope_interleave=True,
        kv_c_out=kv_out,
        k_pe_out=kpe_out,
    )

    assert_bf16(q_out, rms_norm(q_c, qw), "q_c rmsnorm without local cache slots")
    assert_bf16(kv_out, rms_norm(kv_c, kvw), "kv_c rmsnorm without local slots")
    assert_bf16(
        kpe_out,
        rope(k_pe.float(), pos, cos_sin, interleave=True),
        "k_pe RoPE without local slots",
    )
    assert bool(mla_cache.any()) == (owner == "mla")
    assert bool(idx_cache[1].any()) == (owner == "indexer")
    assert not idx_cache[0].any()
    assert (topk == -1).all(), "topk buffer not cleared on non-owner rank"


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 17, 512])
def test_fused_norm_rope_no_indexer(num_tokens: int, cfg: ModelConfig):
    """Shared (no-indexer) layer: q + kv/MLA only; top-k buffer untouched."""
    torch.manual_seed(1)
    dev = "cuda"
    max_pos = 8192
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)

    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    mla_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)

    bs = max_pos
    mla_cache = torch.zeros(
        1, bs, cfg.kv_lora + cfg.rope_dim, device=dev, dtype=torch.bfloat16
    )
    slot = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    topk = torch.full((num_tokens, 2048), 7, device=dev, dtype=torch.int32)

    q_out = K.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        mla_cos_sin,
        None,
        None,
        None,
        EPS,
        None,
        topk,
        slot_mapping=slot,
        indexer_k_cache=None,
        mla_kv_cache=mla_cache,
        mla_kv_cache_dtype="auto",
        mla_k_scale=None,
        has_indexer=False,
        index_rope_interleave=False,
    )

    assert_bf16(q_out, rms_norm(q_c, qw), "q_c rmsnorm (no-indexer)")
    cache = mla_cache[0, :num_tokens]
    assert_bf16(cache[:, : cfg.kv_lora], rms_norm(kv_c, kvw), "MLA kv (no-indexer)")
    assert_bf16(
        cache[:, cfg.kv_lora :],
        rope(k_pe.float(), pos, mla_cos_sin, interleave=True),
        "MLA k_pe (no-indexer)",
    )
    # Shared layers reuse the previous indexer's top-k: buffer must be untouched.
    assert (topk == 7).all(), "topk buffer should be untouched on shared layer"


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("has_indexer", [False, True])
def test_fused_norm_rope_materializes_pcp_cache_inputs(
    has_indexer: bool, cfg: ModelConfig
):
    """PCP gets local normalized/rotated K rows without direct cache writes."""
    torch.manual_seed(6)
    dev = "cuda"
    num_tokens = 17
    max_pos = 8192
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    ik = (
        torch.randn(num_tokens, cfg.index_head_dim, device=dev, dtype=torch.bfloat16)
        if has_indexer
        else None
    )
    ikw = (
        torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
        if has_indexer
        else None
    )
    ikb = (
        torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
        if has_indexer
        else None
    )
    mla_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)
    idx_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev) if has_indexer else None
    q_out = torch.empty_like(q_c)
    kv_out = torch.empty_like(kv_c)
    kpe_out = torch.empty_like(k_pe)
    ik_out = torch.empty_like(ik) if ik is not None else None
    topk = torch.full((num_tokens, 2048), 7, device=dev, dtype=torch.int32)

    actual_q = K.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        mla_cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        idx_cos_sin,
        topk,
        has_indexer=has_indexer,
        index_rope_interleave=True,
        q_c_out=q_out,
        kv_c_out=kv_out,
        k_pe_out=kpe_out,
        index_k_out=ik_out,
    )

    assert actual_q.data_ptr() == q_out.data_ptr()
    assert_bf16(actual_q, rms_norm(q_c, qw), "PCP q norm")
    assert_bf16(kv_out, rms_norm(kv_c, kvw), "PCP kv norm")
    assert_bf16(
        kpe_out,
        rope(k_pe.float(), pos, mla_cos_sin, interleave=True),
        "PCP k_pe RoPE",
    )
    if has_indexer:
        assert ik is not None and ikw is not None and ikb is not None
        assert ik_out is not None and idx_cos_sin is not None
        ik_ref = rope(layer_norm(ik, ikw, ikb), pos, idx_cos_sin, interleave=True)
        assert_bf16(ik_out, ik_ref, "PCP indexer-K")


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 512])
def test_fused_norm_rope_ds_mla(num_tokens: int, cfg: ModelConfig):
    """fp8_ds_mla MLA cache layout (FlashMLA sparse, bf16-query path; SM90/SM100).

    Per-token 656-byte entry: 512 fp8 NoPE (4 per-128 tiles, power-of-two scales
    stored as float32) | 4 float32 scales | 64 bf16 (unquantized) RoPE.
    """
    torch.manual_seed(5)
    dev = "cuda"
    max_pos = 8192
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64) % max_pos

    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    mla_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)

    bs = max_pos
    mla_cache = torch.zeros(1, bs, 656, device=dev, dtype=torch.uint8)
    slot = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    topk = torch.full((num_tokens, 2048), 7, device=dev, dtype=torch.int32)

    q_out = K.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        mla_cos_sin,
        None,
        None,
        None,
        EPS,
        None,
        topk,
        slot_mapping=slot,
        indexer_k_cache=None,
        mla_kv_cache=mla_cache,
        mla_kv_cache_dtype="fp8_ds_mla",
        mla_k_scale=None,
        has_indexer=False,
        index_rope_interleave=False,
    )

    assert_bf16(q_out, rms_norm(q_c, qw), "q_c rmsnorm (ds_mla)")

    kv_ref = rms_norm(kv_c, kvw)  # [N, 512] fp32
    kpe_ref = rope(k_pe.float(), pos, mla_cos_sin, interleave=True)  # [N, 64]
    tiles = kv_ref.view(num_tokens, 4, 128)
    ref_scale = torch.clamp(tiles.abs().amax(dim=-1) / FP8_MAX, min=1e-4)
    ref_scale = torch.exp2(torch.ceil(torch.log2(ref_scale)))
    ref_nope = (tiles / ref_scale[..., None]).reshape(num_tokens, cfg.kv_lora).to(FP8)

    cache = mla_cache[0, :num_tokens]  # [N, 656] uint8
    nope = cache[:, : cfg.kv_lora].view(FP8)
    scales = cache.view(torch.float32)[:, cfg.kv_lora // 4 : cfg.kv_lora // 4 + 4]
    rope_off = cfg.kv_lora // 2 + 8
    rope_vals = cache.view(torch.bfloat16)[:, rope_off : rope_off + cfg.rope_dim]

    torch.testing.assert_close(scales, ref_scale, rtol=0, atol=0)
    assert_fp8(nope, ref_nope, "ds_mla NoPE fp8")
    assert_bf16(rope_vals, kpe_ref, "ds_mla RoPE bf16")
    # No indexer on this call: top-k buffer must be untouched.
    assert (topk == 7).all(), "topk buffer should be untouched (no indexer)"


E2M1_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def quantize_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest e2m1, saturating to +-6 like cvt.rn.satfinite.e2m1x2.f32."""
    mags = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float32, device=x.device)
    a = x.float().abs().clamp_max(6.0)
    mids = (mags[:-1] + mags[1:]) / 2
    code = torch.bucketize(a, mids, right=True)
    on_tie = (a.unsqueeze(-1) == mids).any(dim=-1)
    tie_code = torch.bucketize(a, mids, right=False)
    code = torch.where(on_tie, tie_code + (tie_code & 1), code)
    return (torch.signbit(x).to(torch.uint8) << 3) | code.to(torch.uint8)


def nvfp4_sf_byte(s: torch.Tensor) -> torch.Tensor:
    """Scale-factor byte permutation shared with FlashMLA: 8*(s&3) + (s>>2)."""
    return 8 * (s % 4) + (s // 4)


@pytest.mark.skipif(
    not (current_platform.is_device_capability_family(100)),
    reason="nvfp4_ds_mla requires SM100 family",
)
@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 512])
def test_fused_norm_rope_nvfp4_ds_mla(num_tokens: int, cfg: ModelConfig):
    """nvfp4_ds_mla MLA cache layout (FlashMLA sparse, SM100 family).

    Per-token 352-byte entry: 256 B of 512 e2m1 NoPE packed 2/byte (low nibble
    = even element) | 64 B unscaled e4m3 RoPE | 32 B byte-permuted e4m3 tile
    scales, one per 16 NoPE elements.
    """
    torch.manual_seed(5)
    dev = "cuda"
    max_pos = 8192
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64) % max_pos

    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    # Tile 0 is deliberately low-magnitude: amax/6 lands between two e4m3
    # subnormals (spaced a flat 2^-9 there), so round-to-nearest picks a scale
    # BELOW amax/6 and the tile's peak saturates at +-6. Asserted below, so a
    # future change to the scale rule cannot silently stop covering this.
    # amax must land in (6, 9) * 2^-9 after rms_norm; 7.5 sits mid-band, with
    # margin for the per-token RMS to vary.
    kv_c[:, :16] = (
        7.5 * (2.0**-9) * torch.linspace(0.2, 1.0, 16, device=dev, dtype=torch.bfloat16)
    )
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.ones(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    mla_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)

    bs = max_pos
    mla_cache = torch.zeros(1, bs, 352, device=dev, dtype=torch.uint8)
    slot = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    topk = torch.full((num_tokens, 2048), 7, device=dev, dtype=torch.int32)

    q_out = K.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        mla_cos_sin,
        None,
        None,
        None,
        EPS,
        None,
        topk,
        slot_mapping=slot,
        indexer_k_cache=None,
        mla_kv_cache=mla_cache,
        mla_kv_cache_dtype="nvfp4_ds_mla",
        mla_k_scale=None,
        has_indexer=False,
        index_rope_interleave=False,
    )

    assert_bf16(q_out, rms_norm(q_c, qw), "q_c rmsnorm (nvfp4_ds_mla)")

    kv_ref = rms_norm(kv_c, kvw)  # [N, 512] fp32
    kpe_ref = rope(k_pe.float(), pos, mla_cos_sin, interleave=True)  # [N, 64]
    tiles = kv_ref.view(num_tokens, 32, 16)
    amax = tiles.abs().amax(dim=-1)
    scale_target = torch.clamp_min(amax / 6.0, 2.0**-9)
    ref_scale = scale_target.to(FP8)  # round-to-nearest

    # The crafted tile must actually exercise the saturating path.
    assert (ref_scale[:, 0].float() < scale_target[:, 0]).all(), (
        "tile 0 should round its scale DOWN; adjust the crafted magnitude"
    )
    assert (amax[:, 0] / ref_scale[:, 0].float() > 6.0).all(), (
        "tile 0 should saturate e2m1; adjust the crafted magnitude"
    )

    ref_codes = quantize_to_e2m1(tiles / ref_scale.float().unsqueeze(-1))
    ref_codes = ref_codes.reshape(num_tokens, cfg.kv_lora)

    cache = mla_cache[0, :num_tokens]  # [N, 352] uint8
    packed = cache[:, : cfg.kv_lora // 2]
    got_codes = torch.stack([packed & 0xF, packed >> 4], dim=-1)
    got_codes = got_codes.reshape(num_tokens, cfg.kv_lora)  # low nibble = even elem
    torch.testing.assert_close(got_codes, ref_codes, rtol=0, atol=0)

    got_rope = cache[:, cfg.kv_lora // 2 : cfg.kv_lora // 2 + cfg.rope_dim].view(FP8)
    assert_fp8(got_rope, kpe_ref.to(FP8), "nvfp4_ds_mla RoPE e4m3")

    perm = nvfp4_sf_byte(torch.arange(32, device=dev))
    got_scale = cache[:, cfg.kv_lora // 2 + cfg.rope_dim :].view(FP8)[:, perm]
    torch.testing.assert_close(got_scale.float(), ref_scale.float(), rtol=0, atol=0)

    # No indexer on this call: top-k buffer must be untouched.
    assert (topk == 7).all(), "topk buffer should be untouched (no indexer)"


@pytest.mark.parametrize("write_cache", [False, True])
def test_fused_norm_rope_supports_large_token_count(write_cache):
    """Cover warmup without cache slots and cache writes at the grid-y limit."""
    num_tokens = 65536
    dev = "cuda"
    dtype = torch.bfloat16
    positions = torch.zeros(num_tokens, device=dev, dtype=torch.int64)
    q_c = torch.ones((num_tokens, 1), device=dev, dtype=dtype)
    kv_c = torch.ones((num_tokens, 1), device=dev, dtype=dtype)
    k_pe = torch.ones((num_tokens, 2), device=dev, dtype=dtype)
    norm_w = torch.ones(1, device=dev, dtype=dtype)
    cos_sin = torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float32)
    topk = torch.empty((num_tokens, 1), device=dev, dtype=torch.int32)
    slot_mapping = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    mla_cache = torch.empty((1, num_tokens, 3), device=dev, dtype=dtype)

    q_out = K.fused_norm_rope(
        positions,
        q_c,
        norm_w,
        EPS,
        kv_c,
        norm_w,
        EPS,
        k_pe,
        cos_sin,
        None,
        None,
        None,
        EPS,
        None,
        topk,
        slot_mapping=slot_mapping if write_cache else None,
        mla_kv_cache=mla_cache if write_cache else None,
        has_indexer=False,
    )

    rows = torch.tensor([0, num_tokens - 1], device=dev)
    assert_bf16(q_out[rows], rms_norm(q_c[rows], norm_w), "large-token q norm")


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950(), reason="the paged MXFP4 indexer cache is gfx950-only"
)


def mxfp4_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[..., D] fp32 -> (e2m1 codes [..., D], e8m0 [..., D // 32]) with the
    2^ceil(log2(amax / 6)) block scale, so nothing saturates."""
    blocks = x.float().unflatten(-1, (-1, 32))
    ratio = blocks.abs().amax(-1).clamp_min(6.0 * 2**-126) / 6.0
    e8m0 = (ratio.view(torch.int32) + 0x7FFFFF) >> 23
    inv_scale = ((254 - e8m0) << 23).view(torch.float32)
    codes = quantize_to_e2m1(blocks * inv_scale.unsqueeze(-1)).flatten(-2)
    return codes, e8m0.to(torch.uint8)


def e2m1_pairs(codes: torch.Tensor) -> torch.Tensor:
    """Pack e2m1 codes two per byte, the even element in the low nibble."""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def mxfp4_dequant(packed: torch.Tensor, e8m0: torch.Tensor) -> torch.Tensor:
    mags = torch.tensor(E2M1_MAGNITUDES, device=packed.device)
    table = torch.cat([mags, -mags])
    vals = torch.stack([table[(packed & 0xF).long()], table[(packed >> 4).long()]], -1)
    scale = torch.exp2(e8m0.float() - 127)
    return (vals.flatten(-2).unflatten(-1, (-1, 32)) * scale[..., None]).flatten(-2)


def unshuffle_mxfp4_page(page: torch.Tensor, entries: int, layout, head_dim: int):
    """One paged MXFP4 cache page back to token order. Written from the layout's
    description, not from the writer: in each run of n_per_tile tokens the
    values are [chunk, token, byte] and the scales [scale % lanes, token,
    scale // lanes]."""
    npt, dpt, lanes = layout
    vals = page[: entries * head_dim // 2].view(entries // npt, -1, npt, dpt)
    vals = vals.permute(0, 2, 1, 3).reshape(entries, head_dim // 2)
    scales = page[entries * head_dim // 2 :].view(entries // npt, lanes, npt, -1)
    scales = scales.permute(0, 2, 3, 1).reshape(entries, head_dim // 32)
    return vals, scales


@requires_gfx950
@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 17, 300])
@pytest.mark.parametrize("block_size", [64, 128])
def test_fused_norm_rope_mxfp4_indexer_cache(
    num_tokens: int, block_size: int, cfg: ModelConfig
):
    """The indexer-K MXFP4 write: exact bytes in the page order aiter's kernel
    reads, each 32-value block keeping its own scale, nothing outside the
    pages touched, and the kernel scoring the cache like the reference."""
    from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import (
        _aiter,
        _kv_view,
        rocm_paged_mxfp4_cache_layout,
    )

    torch.manual_seed(3)
    dev = "cuda"
    head_dim = cfg.index_head_dim
    row = head_dim // 2 + head_dim // 32
    pos = torch.randint(0, 4096, (num_tokens,), device=dev, dtype=torch.int64)
    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    ik = torch.randn(num_tokens, head_dim, device=dev, dtype=torch.bfloat16)
    # Blocks of the head span 1x..64x, so a scale read for the wrong block or
    # token is off by a power of two the scores show.
    ikw = torch.randn(head_dim, device=dev) * 4.0 ** torch.arange(
        head_dim, device=dev
    ).div(32, rounding_mode="floor")
    ikb = torch.randn(head_dim, device=dev)
    cos_sin = make_cos_sin(4096, cfg.rope_dim, dev)

    # A block-major pool: each page sits a padded block stride apart.
    num_blocks = -(-num_tokens // block_size) + 2
    stride = block_size * row + 512
    pool = torch.zeros(num_blocks * stride, device=dev, dtype=torch.uint8)
    cache = torch.as_strided(pool, (num_blocks, block_size, row), (stride, row, 1))
    slots = torch.randperm(num_blocks * block_size, device=dev)[:num_tokens]
    if num_tokens > 1:
        slots[num_tokens // 2] = -1  # padding row, never written
    live = [t for t, slot in enumerate(slots.tolist()) if slot >= 0]
    layout = tuple(rocm_paged_mxfp4_cache_layout(cfg.index_heads, head_dim, block_size))
    ik_out = torch.empty(num_tokens, head_dim, device=dev, dtype=torch.float32)
    topk = torch.zeros(num_tokens, 8, device=dev, dtype=torch.int32)

    K.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        cos_sin,
        topk,
        slot_mapping=slots,
        indexer_k_cache=cache,
        indexer_cache_mxfp4=layout,
        has_indexer=True,
        index_rope_interleave=True,
        index_k_out=ik_out,
    )

    ref = rope(layer_norm(ik, ikw, ikb), pos, cos_sin, interleave=True)
    torch.testing.assert_close(ik_out[live], ref[live], rtol=1e-4, atol=1e-3)
    codes, e8m0 = mxfp4_quant(ik_out)
    want_vals, want_scales = e2m1_pairs(codes), e8m0
    written = torch.zeros_like(pool, dtype=torch.bool)
    for t, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        block, entry = divmod(slot, block_size)
        page = pool[block * stride : block * stride + block_size * row]
        vals, scales = unshuffle_mxfp4_page(page, block_size, layout, head_dim)
        assert torch.equal(vals[entry], want_vals[t]), f"token {t} values"
        assert torch.equal(scales[entry], want_scales[t]), f"token {t} scales"
        written[block * stride : block * stride + block_size * row] = True
    assert int(pool[~written].count_nonzero()) == 0, "wrote outside its pages"

    # aiter's kernel reads every written key back: one query row per token,
    # each over a one-page table, scored against the dequantized reference.
    slot_live = slots[live]
    heads = cfg.index_heads
    q = torch.randint(0, 256, (len(live), heads, head_dim // 2), dtype=torch.uint8)
    q_e8m0 = torch.randint(124, 130, (len(live), heads, head_dim // 32))
    q, q_e8m0 = q.to(dev), q_e8m0.to(torch.uint8).to(dev)
    w = torch.randn(len(live), heads, device=dev)
    logits = torch.full((len(live), block_size), float("-inf"), device=dev)
    entries = (slot_live % block_size).int()
    _aiter().paged_mxfp4_mqa_logits(
        q.unsqueeze(1),
        q_e8m0.unsqueeze(1),
        _kv_view(cache, head_dim),
        w,
        entries + 1,
        (slot_live // block_size).int().unsqueeze(1),
        block_size,
        out_logits=logits,
    )
    keys = mxfp4_dequant(want_vals[live], want_scales[live])
    q_ref = mxfp4_dequant(q, q_e8m0)
    for i, entry in enumerate(entries.tolist()):
        score = (torch.relu(q_ref[i] @ keys[i]) * w[i]).sum()
        torch.testing.assert_close(logits[i, entry], score, rtol=1e-4, atol=1e-3)


@requires_gfx950
@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 17, 512])
def test_fused_q_mxfp4(num_tokens: int, cfg: ModelConfig):
    """The MXFP4 index query: RoPE'd and quantized per 32 values, its four
    e8m0 bytes packed as one int32 per head, and weights without a q-scale."""
    torch.manual_seed(5)
    dev = "cuda"
    pos = torch.randint(0, 4096, (num_tokens,), device=dev, dtype=torch.int64)
    q_pe = torch.randn(
        num_tokens, cfg.num_heads, cfg.rope_dim, device=dev, dtype=torch.bfloat16
    )
    ql_nope = torch.randn(
        num_tokens, cfg.num_heads, cfg.kv_lora, device=dev, dtype=torch.bfloat16
    )
    index_q = torch.randn(
        num_tokens, cfg.index_heads, cfg.index_head_dim, device=dev
    ).to(torch.bfloat16)
    index_w = torch.randn(num_tokens, cfg.index_heads, device=dev)
    softmax_scale = cfg.index_head_dim**-0.5
    head_scale = cfg.index_heads**-0.5
    cos_sin = make_cos_sin(4096, cfg.rope_dim, dev)

    (q_fp4, q_scale), iw_out, _ = K.fused_q(
        pos,
        q_pe,
        cos_sin,
        index_q,
        cos_sin,
        ql_nope,
        torch.tensor([1.0], device=dev),
        index_w,
        softmax_scale,
        head_scale,
        has_indexer=True,
        index_rope_interleave=True,
        index_q_mxfp4=True,
    )

    assert q_fp4.shape == (num_tokens, cfg.index_heads, cfg.index_head_dim // 2)
    assert q_scale.shape == (num_tokens, cfg.index_heads)
    assert q_scale.dtype == torch.int32
    scales = q_scale.view(torch.uint8).view(num_tokens, cfg.index_heads, -1)
    iq_ref = rope(
        index_q.float(),
        pos.unsqueeze(-1).expand(num_tokens, cfg.index_heads),
        cos_sin,
        interleave=True,
    )
    _, e8m0_ref = mxfp4_quant(iq_ref)
    # The kernel's fp32 RoPE can round to the other side of a power of two or
    # an e2m1 tie from torch's; compare what the scorer will see.
    got = mxfp4_dequant(q_fp4, scales)
    want = mxfp4_dequant(*_pack_ref(iq_ref))
    assert (scales != e8m0_ref).float().mean() < 1e-3
    step = torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    assert ((got - want).abs() > step + 1e-6).sum() == 0
    assert ((got - want).abs() > 0).float().mean() < 1e-3
    torch.testing.assert_close(iw_out, index_w * softmax_scale * head_scale)


def _pack_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    codes, e8m0 = mxfp4_quant(x)
    return e2m1_pairs(codes), e8m0


# ── fused_q ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 512, 4096])
@pytest.mark.parametrize("index_interleave", [True, False])
def test_fused_q(num_tokens: int, index_interleave: bool, cfg: ModelConfig):
    torch.manual_seed(2)
    dev = "cuda"
    max_pos = 8192
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64) % max_pos

    q_pe = torch.randn(
        num_tokens, cfg.num_heads, cfg.rope_dim, device=dev, dtype=torch.bfloat16
    )
    ql_nope = torch.randn(
        num_tokens, cfg.num_heads, cfg.kv_lora, device=dev, dtype=torch.bfloat16
    )
    index_q = torch.randn(
        num_tokens,
        cfg.index_heads,
        cfg.index_head_dim,
        device=dev,
        dtype=torch.bfloat16,
    )
    index_w = torch.randn(num_tokens, cfg.index_heads, device=dev, dtype=torch.float32)
    q_scale = torch.tensor([0.37], device=dev, dtype=torch.float32)
    softmax_scale = cfg.index_head_dim**-0.5
    head_scale = cfg.index_heads**-0.5
    q_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)  # q_pe: interleaved
    idx_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)

    iq_fp8, iw_out, mqa = K.fused_q(
        pos,
        q_pe,
        q_cos_sin,
        index_q,
        idx_cos_sin,
        ql_nope,
        q_scale,
        index_w,
        softmax_scale,
        head_scale,
        has_indexer=True,
        index_rope_interleave=index_interleave,
    )

    s = q_scale.item()
    # MQA query: [ql_nope | q_pe RoPE'd (interleaved)], per-tensor fp8.
    mqa_nope_ref = (ql_nope.float() / s).to(FP8)
    qpe_ref = rope(
        q_pe.float(),
        pos.unsqueeze(-1).expand(num_tokens, cfg.num_heads),
        q_cos_sin,
        interleave=True,
    )
    mqa_pe_ref = (qpe_ref / s).to(FP8)
    assert_fp8(mqa[:, :, : cfg.kv_lora], mqa_nope_ref, "mqa ql_nope")
    assert_fp8(mqa[:, :, cfg.kv_lora :], mqa_pe_ref, "mqa q_pe")

    # Indexer-Q: RoPE + UE8M0 fp8 quant; index weights fold in q-scale.
    iq_ref = rope(
        index_q.float(),
        pos.unsqueeze(-1).expand(num_tokens, cfg.index_heads),
        idx_cos_sin,
        interleave=index_interleave,
    )
    q_ref, scale_ref = ue8m0_quant(iq_ref)
    assert_fp8(iq_fp8, q_ref, "indexer-Q fp8")
    iw_ref = index_w * scale_ref * softmax_scale * head_scale
    torch.testing.assert_close(iw_out, iw_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 17, 512])
def test_fused_q_no_indexer(num_tokens: int, cfg: ModelConfig):
    _check_fused_q_no_indexer(num_tokens, cfg)


def test_fused_q_without_cutedsl(monkeypatch):
    """A CUDA-compatible platform without CuTeDSL should still pack FP8 queries."""
    monkeypatch.setitem(sys.modules, "cutlass", None)
    monkeypatch.delitem(
        sys.modules,
        "vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl",
        raising=False,
    )
    import_utils._has_module.cache_clear()
    try:
        _check_fused_q_no_indexer(17, MODEL_CONFIGS[0])
    finally:
        import_utils._has_module.cache_clear()


def _check_fused_q_no_indexer(num_tokens: int, cfg: ModelConfig):
    torch.manual_seed(3)
    dev = "cuda"
    max_pos = 8192
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    q_pe = torch.randn(
        num_tokens, cfg.num_heads, cfg.rope_dim, device=dev, dtype=torch.bfloat16
    )
    ql_nope = torch.randn(
        num_tokens, cfg.num_heads, cfg.kv_lora, device=dev, dtype=torch.bfloat16
    )
    q_scale = torch.tensor([0.5], device=dev, dtype=torch.float32)
    q_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev)
    _, _, mqa = K.fused_q(
        pos,
        q_pe,
        q_cos_sin,
        None,
        None,
        ql_nope,
        q_scale,
        None,
        0.0,
        0.0,
        has_indexer=False,
        index_rope_interleave=False,
    )
    s = q_scale.item()
    assert_fp8(mqa[:, :, : cfg.kv_lora], (ql_nope.float() / s).to(FP8), "mqa ql_nope")
    qpe_ref = rope(
        q_pe.float(),
        pos.unsqueeze(-1).expand(num_tokens, cfg.num_heads),
        q_cos_sin,
        interleave=True,
    )
    assert_fp8(mqa[:, :, cfg.kv_lora :], (qpe_ref / s).to(FP8), "mqa q_pe")


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 17, 512])
@pytest.mark.parametrize("has_indexer", [True, False])
@pytest.mark.parametrize("use_mha", [True, False])
@pytest.mark.parametrize(
    "index_interleave,cache_dtype", [(False, torch.float32), (True, torch.bfloat16)]
)
@pytest.mark.parametrize("capture", [False, True])
def test_fused_q_bf16_query(
    num_tokens: int,
    has_indexer: bool,
    use_mha: bool,
    index_interleave: bool,
    cache_dtype: torch.dtype,
    capture: bool,
    cfg: ModelConfig,
):
    """bf16-query path (FlashMLA sparse, SM90/SM100): only the RoPE'd q_pe is
    produced; MHA does not need an absorbed ql_nope projection."""
    torch.manual_seed(6)
    dev = "cuda"
    max_pos = 8192
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64) % max_pos

    # Attention takes q_pe as a strided slice of the full Q projection.
    q_pe = torch.randn(
        num_tokens, cfg.num_heads, 4 * cfg.rope_dim, device=dev, dtype=torch.bfloat16
    )[..., -cfg.rope_dim :]
    ql_nope = torch.randn(
        num_tokens, cfg.num_heads, cfg.kv_lora, device=dev, dtype=torch.bfloat16
    )
    q_scale = torch.tensor([0.37], device=dev, dtype=torch.float32)
    q_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev).to(cache_dtype)

    index_q = index_w = idx_cos_sin = None
    if has_indexer:
        index_q = torch.randn(
            num_tokens,
            cfg.index_heads,
            cfg.index_head_dim,
            device=dev,
            dtype=torch.bfloat16,
        )
        index_w = torch.randn(
            num_tokens, cfg.index_heads, device=dev, dtype=torch.float32
        )
        idx_cos_sin = make_cos_sin(max_pos, cfg.rope_dim, dev).to(cache_dtype)

    run = partial(
        K.fused_q,
        pos,
        q_pe,
        q_cos_sin,
        index_q,
        idx_cos_sin,
        q_pe if use_mha else ql_nope,
        q_scale,
        index_w,
        cfg.index_head_dim**-0.5,
        cfg.index_heads**-0.5,
        has_indexer=has_indexer,
        index_rope_interleave=index_interleave,
        quantize_mqa=False,
    )

    iq_fp8, iw_out, q_pe_out = run()
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            iq_fp8, iw_out, q_pe_out = run()
        q_pe.mul_(0.5)
        if index_q is not None:
            index_q.mul_(1.5)
        graph.replay()

    # MQA query: only the RoPE'd q_pe, bf16, unquantized.
    assert q_pe_out.dtype == torch.bfloat16
    assert q_pe_out.shape == (num_tokens, cfg.num_heads, cfg.rope_dim)
    qpe_ref = rope(
        q_pe.float(),
        pos.unsqueeze(-1).expand(num_tokens, cfg.num_heads),
        q_cos_sin,
        interleave=True,
    )
    assert_bf16(q_pe_out, qpe_ref, "bf16 q_pe RoPE")

    # Indexer-Q is unchanged on this path (still UE8M0 fp8 + folded weights).
    if has_indexer:
        assert index_q is not None
        iq_ref = rope(
            index_q.float(),
            pos.unsqueeze(-1).expand(num_tokens, cfg.index_heads),
            idx_cos_sin,
            interleave=index_interleave,
        )
        q_ref, scale_ref = ue8m0_quant(iq_ref)
        assert_fp8(iq_fp8, q_ref, "indexer-Q fp8 (bf16-query path)")
        iw_ref = (
            index_w * scale_ref * (cfg.index_head_dim**-0.5) * (cfg.index_heads**-0.5)
        )
        torch.testing.assert_close(iw_out, iw_ref, rtol=1e-3, atol=1e-3)


def test_fused_q_triton_supports_large_token_count():
    """Keep the token count off CUDA grid-y in the Triton fallback.

    The minimal dimensions also bypass CuTeDSL on SM100.
    """
    num_tokens = 65536
    dev = "cuda"
    dtype = torch.bfloat16
    positions = torch.zeros(num_tokens, device=dev, dtype=torch.int64)
    q_pe = torch.ones((num_tokens, 1, 2), device=dev, dtype=dtype)
    ql_nope = torch.ones((num_tokens, 1, 1), device=dev, dtype=dtype)
    cos_sin = torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float32)
    q_scale = torch.ones(1, device=dev, dtype=torch.float32)

    _, _, mqa_q = K.fused_q(
        positions,
        q_pe,
        cos_sin,
        None,
        None,
        ql_nope,
        q_scale,
        None,
        0.0,
        0.0,
        has_indexer=False,
    )

    rows = torch.tensor([0, num_tokens - 1], device=dev)
    ref = torch.cat([ql_nope, q_pe], dim=-1).to(FP8)
    assert_fp8(mqa_q[rows], ref[rows], "large-token fused Q")


# ── fused_eh_norm (MTP) ──────────────────────────────────────────────────────


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 512])
def test_fused_eh_norm(num_tokens: int, cfg: ModelConfig):
    torch.manual_seed(4)
    dev = "cuda"
    # Mix in a position-0 token to exercise the embeds-zeroing branch.
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    pos[0] = 0
    embeds = torch.randn(num_tokens, cfg.hidden, device=dev, dtype=torch.bfloat16)
    prev = torch.randn(num_tokens, cfg.hidden, device=dev, dtype=torch.bfloat16)
    ew = torch.randn(cfg.hidden, device=dev, dtype=torch.bfloat16)
    hw = torch.randn(cfg.hidden, device=dev, dtype=torch.bfloat16)

    out = fused_eh_norm(pos, embeds, prev, ew, hw, EPS)

    masked = torch.where(pos.unsqueeze(-1) == 0, torch.zeros_like(embeds), embeds)
    ref = torch.cat([rms_norm(masked, ew), rms_norm(prev, hw)], dim=-1)
    assert out.shape == (num_tokens, 2 * cfg.hidden)
    assert_bf16(out, ref, "eh_norm")
