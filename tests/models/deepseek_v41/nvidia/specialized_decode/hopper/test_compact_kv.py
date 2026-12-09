# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and SM90 hardware tests for opt-in 528/288 compact KV on Hopper.

CPU tests cover:
* SM90 `auto` retention of legacy `584/584` records and `576 B` page alignment;
* SM90 explicit `nvfp4_ds_mla` selection of `528/288` records and `512 B`
  alignment, keeping natural weights (`accepts_unnormed_unroped_query=False`);
* startup fail-closed rejections for prefix caching, non-64 `block_size`,
  cross-instance KV transfer, and `PCP > 1` / explicit FlashMLA backend;
* `HopperCompressor.insert_cache` dispatch between `288 B` (`strict_rope=True`)
  and `584 B` fallback.

SM90 hardware tests cover:
* `HopperCompressor.insert_cache` bitwise parity with `reference.nvfp4_kv_record`
  across `compress_ratio in {1, 2}`, 3 seeds, and 22 boundary/sentinel cases;
* `528/288` CuTe decode reader parity against `reference.sparse_mla` for both
  `H=8` (TP8) and `H=64` (DP8);
* full and suffix (bounded-replay) `dequantize_and_gather_k_cache` round-trips
  across `584`, `528`, and `288` record widths.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from vllm.models.deepseek_v41 import attention as dsv41_attention
from vllm.models.deepseek_v41.attention import (
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v41.nvidia import model as dsv41_model
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import (
    attention as hopper_attention,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.attention import (
    DeepseekV41HopperAttention,
    HopperCompressor,
    HopperPackedBackend,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from ..ampere import reference

DEVICE = "cuda"
SM90_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90),
    reason="needs an SM90 CUDA GPU",
)


def _mock_sm90_platform(monkeypatch) -> None:
    fake_platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_rocm=lambda: False,
        is_device_capability_family=lambda family: family == 90,
        is_device_capability=lambda cap: cap == 90,
    )
    monkeypatch.setattr(dsv41_attention, "current_platform", fake_platform)
    monkeypatch.setattr(dsv41_attention, "_use_v41_mxfp8_kv_record", lambda: False)
    monkeypatch.setattr(hopper_attention, "current_platform", fake_platform)
    monkeypatch.setattr(dsv41_model, "is_ampere", lambda: False)
    monkeypatch.setattr(dsv41_model, "is_hopper", lambda: True)


def _vllm_config(
    *,
    cache_dtype: str = "auto",
    enable_prefix_caching: bool = False,
    block_size: int | None = 64,
    kv_transfer_config: object | None = None,
    backend: object | None = None,
    pcp: int = 1,
) -> Any:
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            enable_prefix_caching=enable_prefix_caching,
            block_size=block_size,
        ),
        kv_transfer_config=kv_transfer_config,
        attention_config=SimpleNamespace(backend=backend),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
    )


def _bare_layer(
    cls: type[DeepseekV4FlashMLAAttention], *, compress_ratio: int = 2
) -> Any:
    layer = object.__new__(cls)
    layer.head_dim = 512
    layer.compress_ratio = compress_ratio
    return layer


def _bare_indexer_cache(
    cache_config: Any, *, compress_ratio: int = 2
) -> DeepseekV4IndexerCache:
    cache = object.__new__(DeepseekV4IndexerCache)
    cache.head_dim = 132
    cache.dtype = torch.uint8
    cache.compress_ratio = compress_ratio
    cache.cache_config = cache_config
    cache.sparse_logits = True
    cache.rocm_mxfp4 = False
    return cache


def test_hopper_compact_class_contract():
    assert "nvfp4_ds_mla" in HopperPackedBackend.supported_kv_cache_dtypes
    assert DeepseekV41HopperAttention.backend_cls is HopperPackedBackend
    assert DeepseekV41HopperAttention.compressor_cls is HopperCompressor
    assert DeepseekV41HopperAttention.supports_sm90_compact_cache is True
    assert DeepseekV4FlashMLAAttention.supports_sm90_compact_cache is False
    layer = _bare_layer(DeepseekV41HopperAttention)
    assert layer.accepts_unnormed_unroped_query is False


def test_sm90_auto_keeps_legacy_584_format(monkeypatch):
    _mock_sm90_platform(monkeypatch)
    cfg = _vllm_config(cache_dtype="auto", enable_prefix_caching=True, block_size=64)
    # Also accept block_size=None (auto-resolved to 64 later).
    DeepseekV41HopperAttention._validate_sm90_compact_cache(
        _vllm_config(
            cache_dtype="nvfp4_ds_mla", enable_prefix_caching=False, block_size=None
        )
    )
    DeepseekV41HopperAttention._validate_sm90_compact_cache(cfg)

    layer = _bare_layer(DeepseekV41HopperAttention)
    layer._configure_kv_cache_format(cfg.cache_config)
    assert layer.kv_cache_dtype == "fp8_ds_mla"
    assert cfg.cache_config.cache_dtype == "fp8_ds_mla"
    assert layer.kv_mxfp8 is False
    assert layer.swa_bytes_per_token == 584
    assert layer.compressed_bytes_per_token == 584
    assert layer.kv_page_alignment == 576

    comp_spec = layer.get_compressed_kv_cache_spec(cfg)
    assert comp_spec.alignment == 576
    assert comp_spec.state_content_bytes == 584

    idx_cfg = _bare_indexer_cache(cfg.cache_config).get_kv_cache_config(cfg)
    assert isinstance(idx_cfg.spec, MLAAttentionSpec)
    assert idx_cfg.spec.alignment == 576


def test_sm90_opt_in_nvfp4_selects_compact_528_288_format(monkeypatch):
    _mock_sm90_platform(monkeypatch)
    cfg = _vllm_config(
        cache_dtype="nvfp4_ds_mla", enable_prefix_caching=False, block_size=64
    )
    # Also accept block_size=None (auto-resolved to 64 later).
    DeepseekV41HopperAttention._validate_sm90_compact_cache(
        _vllm_config(
            cache_dtype="nvfp4_ds_mla", enable_prefix_caching=False, block_size=None
        )
    )
    DeepseekV41HopperAttention._validate_sm90_compact_cache(cfg)

    layer = _bare_layer(DeepseekV41HopperAttention)
    layer._configure_kv_cache_format(cfg.cache_config)
    assert layer.kv_cache_dtype == "nvfp4_ds_mla"
    assert layer.kv_mxfp8 is True
    assert layer.swa_bytes_per_token == 528
    assert layer.compressed_bytes_per_token == 288
    assert layer.kv_page_alignment == 512

    comp_spec = layer.get_compressed_kv_cache_spec(cfg)
    assert comp_spec.alignment == 512
    assert comp_spec.state_content_bytes == 288

    idx_cfg = _bare_indexer_cache(cfg.cache_config).get_kv_cache_config(cfg)
    assert isinstance(idx_cfg.spec, MLAAttentionSpec)
    assert idx_cfg.spec.alignment == 512


def test_sm90_compact_rejects_prefix_caching(monkeypatch):
    _mock_sm90_platform(monkeypatch)
    cfg = _vllm_config(
        cache_dtype="nvfp4_ds_mla", enable_prefix_caching=True, block_size=64
    )
    with pytest.raises(ValueError, match="--no-enable-prefix-caching"):
        DeepseekV41HopperAttention(cfg, "model.layers.0.self_attn")


@pytest.mark.parametrize("block_size", [16, 32, 128])
def test_sm90_compact_rejects_unsupported_block_size(monkeypatch, block_size):
    _mock_sm90_platform(monkeypatch)
    cfg = _vllm_config(
        cache_dtype="nvfp4_ds_mla", enable_prefix_caching=False, block_size=block_size
    )
    with pytest.raises(ValueError, match="block_size=64"):
        DeepseekV41HopperAttention(cfg, "model.layers.0.self_attn")


def test_sm90_compact_rejects_kv_transfer(monkeypatch):
    _mock_sm90_platform(monkeypatch)
    cfg = _vllm_config(
        cache_dtype="nvfp4_ds_mla",
        enable_prefix_caching=False,
        block_size=64,
        kv_transfer_config=SimpleNamespace(kv_connector="dummy"),
    )
    with pytest.raises(ValueError, match="KV transfer"):
        DeepseekV41HopperAttention(cfg, "model.layers.0.self_attn")


@pytest.mark.parametrize(
    "cfg",
    [
        _vllm_config(cache_dtype="nvfp4_ds_mla", pcp=2),
        _vllm_config(
            cache_dtype="nvfp4_ds_mla",
            backend=AttentionBackendEnum.FLASHMLA_SPARSE_DSV41,
        ),
    ],
)
def test_sm90_compact_rejects_pcp_and_flashmla_backend(monkeypatch, cfg):
    _mock_sm90_platform(monkeypatch)
    selected = dsv41_model._select_dsv4_attn_cls(cfg)
    assert selected is DeepseekV4FlashMLAAttention

    layer = _bare_layer(selected)
    with pytest.raises(ValueError, match="nvfp4_ds_mla"):
        layer._configure_kv_cache_format(cfg.cache_config)


def test_sm90_auto_ignores_compact_validation_guards(monkeypatch):
    _mock_sm90_platform(monkeypatch)
    cfg = _vllm_config(
        cache_dtype="auto",
        enable_prefix_caching=True,
        block_size=32,
        kv_transfer_config=SimpleNamespace(kv_connector="dummy"),
    )
    # Also accept block_size=None (auto-resolved to 64 later).
    DeepseekV41HopperAttention._validate_sm90_compact_cache(
        _vllm_config(
            cache_dtype="nvfp4_ds_mla", enable_prefix_caching=False, block_size=None
        )
    )
    DeepseekV41HopperAttention._validate_sm90_compact_cache(cfg)


def test_hopper_compressor_routing(monkeypatch):
    comp = cast(Any, object.__new__(HopperCompressor))
    comp.k_cache_prefix = "model.layers.2.self_attn"
    comp.compress_ratio = 2

    # latent=None is a no-op.
    comp.insert_cache(None, torch.empty(0, dtype=torch.int64), SimpleNamespace())

    calls: list[tuple[str, dict]] = []

    def fake_store(*args, **kwargs):
        calls.append(("compact", {"args": args, "kwargs": kwargs}))

    def fake_base_insert(self, latent, positions, rotary_emb):
        calls.append(("legacy", {"shape": tuple(latent.shape)}))

    monkeypatch.setattr(hopper_attention, "store_compressed_records", fake_store)
    monkeypatch.setattr(
        hopper_attention.DeepseekCompressor, "insert_cache", fake_base_insert
    )

    slots = torch.tensor([0, 1], dtype=torch.int64)
    positions = torch.tensor([0, 1], dtype=torch.int64)
    latent = torch.zeros((2, 512), dtype=torch.bfloat16)
    rotary = SimpleNamespace(cos_sin_cache=torch.zeros((8, 64), dtype=torch.bfloat16))
    monkeypatch.setattr(
        hopper_attention,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={comp.k_cache_prefix: SimpleNamespace(slot_mapping=slots)}
        ),
    )

    # 288 B cache routes to store_compressed_records(..., strict_rope=True) with FP32.
    kv_288 = torch.zeros((2, 32, 288), dtype=torch.uint8)
    comp._static_forward_context = {
        comp.k_cache_prefix: SimpleNamespace(kv_cache=kv_288)
    }
    comp.insert_cache(latent, positions, rotary)
    assert len(calls) == 1
    assert calls[0][0] == "compact"
    assert calls[0][1]["kwargs"] == {"strict_rope": True}
    assert calls[0][1]["args"][3].dtype == torch.float32
    assert calls[0][1]["args"][4] == 2
    assert calls[0][1]["args"][5] is kv_288

    # 584 B cache delegates to DeepseekCompressor.insert_cache.
    kv_584 = torch.zeros((2, 32, 584), dtype=torch.uint8)
    comp._static_forward_context = {
        comp.k_cache_prefix: SimpleNamespace(kv_cache=kv_584)
    }
    comp.insert_cache(latent, positions, rotary)
    assert len(calls) == 2
    assert calls[1][0] == "legacy"


@pytest.mark.parametrize(
    ("kv_mxfp8", "expected_v4_records"), [(False, True), (True, False)]
)
def test_hopper_forward_decode_passes_v4_records_flag(
    monkeypatch, kv_mxfp8, expected_v4_records
):
    captured: list[dict] = []

    def fake_sparse_mla(*args, **kwargs):
        captured.append({"args": args, "kwargs": kwargs})

    monkeypatch.setattr(hopper_attention, "sparse_mla", fake_sparse_mla)

    layer = _bare_layer(DeepseekV41HopperAttention)
    layer.n_local_heads = 8
    layer.scale = 512**-0.5
    layer.kv_mxfp8 = kv_mxfp8
    layer.attn_sink = torch.zeros(8)
    layer.swa_cache_layer = SimpleNamespace(
        kv_cache=torch.zeros((1, 32, 528 if kv_mxfp8 else 584), dtype=torch.uint8)
    )
    swa_meta = SimpleNamespace(
        num_decode_tokens=2,
        decode_swa_indices=torch.zeros((2, 4), dtype=torch.int32),
        decode_swa_lens=torch.ones(2, dtype=torch.int32),
    )
    q = torch.zeros((2, 8, 512), dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    layer._forward_decode(q, None, swa_meta, None, True, out)
    assert len(captured) == 1
    assert captured[0]["kwargs"] == {"v4_records": expected_v4_records}


def _paged_with_sentinel(
    blocks: int, block_size: int, record: int, align: int, sentinel: int = 0xA5
) -> tuple[torch.Tensor, torch.Tensor]:
    page = block_size * record
    stride = page + (-page % align)
    raw = torch.full((blocks, stride), sentinel, dtype=torch.uint8, device=DEVICE)
    view = raw[:, :page].view(blocks, block_size, record)
    return raw, view


def _run_hopper_compressor_insert(
    monkeypatch,
    latent: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    cos_sin: torch.Tensor,
    ratio: int,
    kv_cache: torch.Tensor,
) -> None:
    comp = cast(Any, object.__new__(HopperCompressor))
    comp.k_cache_prefix = "model.layers.2.self_attn"
    comp.compress_ratio = ratio
    comp._static_forward_context = {
        comp.k_cache_prefix: SimpleNamespace(kv_cache=kv_cache)
    }
    monkeypatch.setattr(
        hopper_attention,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={comp.k_cache_prefix: SimpleNamespace(slot_mapping=slots)}
        ),
    )
    comp.insert_cache(latent, positions, SimpleNamespace(cos_sin_cache=cos_sin))


@SM90_ONLY
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hopper_compressor_strict_rope_byte_parity(monkeypatch, ratio, seed):
    """Verify HopperCompressor (`strict_rope=True`) matches reference.nvfp4_kv_record
    byte-for-byte across 22 boundary/stress cases and preserves untouched sentinels."""
    torch.manual_seed(seed)
    block_size = 64 // ratio
    blocks = 8
    total_slots = blocks * block_size
    cos_sin = torch.randn(4096, 64, device=DEVICE, dtype=torch.float32)

    # 22 input shapes & boundary scenarios (empty, single-token, odd/even, tails,
    # zero rows, sentinel -1 slots, last physical slot, wide scales, mixed batches).
    cases = [
        (0, "empty"),
        (1, "single_pos0"),
        (1, "single_pos1"),
        (2, "pair"),
        (3, "odd_tail"),
        (7, "small_odd"),
        (16, "half_warp"),
        (31, "warp_minus_1"),
        (32, "one_warp"),
        (33, "warp_plus_1"),
        (64, "block_exact"),
        (65, "block_plus_1"),
        (127, "cta_minus_1"),
        (128, "one_cta"),
        (129, "cta_plus_1"),
        (192, "multi_cta"),
        (64, "all_zeros"),
        (64, "all_neg_slots"),
        (64, "last_slot"),
        (64, "wide_magnitude"),
        (96, "high_positions"),
        (160, "mixed_sentinels"),
    ]
    assert len(cases) == 22

    for case_idx, (tokens, kind) in enumerate(cases):
        torch.manual_seed(seed * 100 + case_idx)
        raw_got, got = _paged_with_sentinel(blocks, block_size, 288, 512)
        raw_want, want = _paged_with_sentinel(blocks, block_size, 288, 512)

        if kind == "all_zeros":
            latent = torch.zeros(tokens, 512, device=DEVICE, dtype=torch.bfloat16)
        elif kind == "wide_magnitude":
            mag = torch.logspace(-4, 3, 512, device=DEVICE)
            latent = (torch.randn(tokens, 512, device=DEVICE) * mag).bfloat16()
            latent[0] = 0
        else:
            latent = torch.randn(tokens, 512, device=DEVICE).bfloat16()

        if kind == "single_pos0":
            positions = torch.tensor([0], device=DEVICE, dtype=torch.int64)
        elif kind == "single_pos1":
            positions = torch.tensor([1], device=DEVICE, dtype=torch.int64)
        elif kind == "high_positions":
            positions = torch.arange(tokens, device=DEVICE, dtype=torch.int64) + 3900
        else:
            positions = torch.arange(tokens, device=DEVICE, dtype=torch.int64)

        if tokens == 0:
            slots = torch.empty(0, device=DEVICE, dtype=torch.int64)
        elif kind == "all_neg_slots":
            slots = torch.full((tokens,), -1, device=DEVICE, dtype=torch.int64)
        elif kind == "last_slot":
            slots = torch.arange(
                total_slots - tokens, total_slots, device=DEVICE, dtype=torch.int64
            )
        else:
            perm = torch.randperm(total_slots, device=DEVICE, dtype=torch.int64)
            slots = perm[:tokens]
            if kind == "mixed_sentinels" and tokens >= 10:
                slots[0::5] = -1

        keep = (slots >= 0) & ((positions + 1) % ratio == 0)
        if keep.any():
            recs = reference.nvfp4_kv_record(
                latent[keep], positions[keep], cos_sin, ratio
            )
            kept = slots[keep]
            want[kept // block_size, kept % block_size] = recs

        _run_hopper_compressor_insert(
            monkeypatch, latent, positions, slots, cos_sin, ratio, got
        )
        torch.testing.assert_close(raw_got, raw_want, rtol=0, atol=0)


@SM90_ONLY
@pytest.mark.parametrize("heads", [8, 64])
def test_sm90_compact_decode_reader_matches_reference(monkeypatch, heads):
    """Write 528 B SWA + 288 B compressed records via SM90 writers and verify
    CuTe `sparse_mla(..., v4_records=False)` matches `reference.sparse_mla`."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import sparse_mla

    torch.manual_seed(0)
    tokens, window, top_k = 16, 128, 512
    swa_bs, comp_bs = 32, 32
    swa_blocks, comp_blocks = 12, 24
    cos_sin = torch.randn(4096, 64, device=DEVICE, dtype=torch.float32)

    _, swa = _paged_with_sentinel(swa_blocks, swa_bs, 528, 512, sentinel=0)
    swa_tokens = swa_blocks * swa_bs
    swa_kv = torch.randn(swa_tokens, 512, device=DEVICE).bfloat16()
    swa_pos = torch.arange(swa_tokens, device=DEVICE, dtype=torch.int64)
    swa_slots = torch.arange(swa_tokens, device=DEVICE, dtype=torch.int64)
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        swa_kv, swa, swa_slots, swa_pos, cos_sin, swa_bs, None, True
    )

    _, comp = _paged_with_sentinel(comp_blocks, comp_bs, 288, 512, sentinel=0)
    comp_tokens = comp_blocks * comp_bs
    comp_latent = torch.randn(comp_tokens, 512, device=DEVICE).bfloat16()
    comp_pos = torch.arange(comp_tokens, device=DEVICE, dtype=torch.int64)
    comp_slots = torch.arange(comp_tokens, device=DEVICE, dtype=torch.int64)
    _run_hopper_compressor_insert(
        monkeypatch, comp_latent, comp_pos, comp_slots, cos_sin, 1, comp
    )

    swa_indices = torch.randint(
        0, swa_tokens, (tokens, window), device=DEVICE, dtype=torch.int32
    )
    swa_lens = torch.randint(
        window // 2, window + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    comp_indices = torch.randint(
        0, comp_tokens, (tokens, top_k), device=DEVICE, dtype=torch.int32
    )
    comp_indices[:, 7::37] = -1
    comp_lens = torch.randint(
        top_k // 2, top_k + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    q = torch.randn(tokens, heads, 512, device=DEVICE).bfloat16()
    sink = torch.randn(heads, device=DEVICE)

    args = (
        q,
        swa,
        swa_indices,
        swa_lens,
        comp,
        comp_indices,
        comp_lens,
        sink,
        512**-0.5,
        None,
        None,
    )
    want = reference.sparse_mla(*args, v4_records=False)
    got = torch.full_like(q, float("nan"))
    sparse_mla.sparse_mla(*args, got, v4_records=False)
    assert (got.float() - want.float()).abs().max() < 2e-2 * want.float().abs().max()


@SM90_ONLY
@pytest.mark.parametrize("record_bytes", [584, 528, 288])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sm90_compact_prefill_gather_and_bounded_replay(
    monkeypatch, record_bytes, seed
):
    """Verify full and suffix (bounded-replay) `dequantize_and_gather_k_cache`
    round-trips across 584, 528, and 288 SM90 caches."""
    from vllm.models.deepseek_v41.common.ops import (
        dequantize_and_gather_k_cache,
        quantize_and_insert_k_cache,
    )

    torch.manual_seed(seed)
    block_size = 32
    blocks = 12
    total_tokens = blocks * block_size
    align = 576 if record_bytes == 584 else 512
    raw, cache = _paged_with_sentinel(blocks, block_size, record_bytes, align, 0)
    cos_sin = torch.randn(1024, 64, device=DEVICE, dtype=torch.float32)
    kv = torch.randn(total_tokens, 512, device=DEVICE).bfloat16()
    pos = torch.arange(total_tokens, device=DEVICE, dtype=torch.int64)
    slots = torch.arange(total_tokens, device=DEVICE, dtype=torch.int64)

    if record_bytes == 584:
        quantize_and_insert_k_cache(kv, raw, slots, block_size=block_size)
        decoded_all = reference.decode_v4_records(cache, slots)
    elif record_bytes == 528:
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv, cache, slots, pos, cos_sin, block_size, None, True
        )
        decoded_all = reference.decode_mxfp8_record(cache.reshape(-1, 528))
    else:
        _run_hopper_compressor_insert(monkeypatch, kv, pos, slots, cos_sin, 1, cache)
        decoded_all = reference.decode_nvfp4_record(cache.reshape(-1, 288))

    # 3 requests with varied lengths and non-contiguous physical blocks.
    seq_lens = torch.tensor([19, 77, 130], device=DEVICE, dtype=torch.int32)
    block_table = torch.tensor(
        [
            [3, 0, 0, 0, 0],
            [5, 1, 7, 0, 0],
            [2, 9, 4, 11, 6],
        ],
        device=DEVICE,
        dtype=torch.int32,
    )

    # 1) Full prefill gather (gather_lens=None, offset=0).
    out_full = torch.zeros((3, 140, 512), device=DEVICE, dtype=torch.bfloat16)
    dequantize_and_gather_k_cache(
        out_full,
        cache,
        seq_lens=seq_lens,
        gather_lens=None,
        block_table=block_table,
        block_size=block_size,
        offset=0,
    )
    for req in range(3):
        n = int(seq_lens[req])
        phys = [
            int(block_table[req, i // block_size]) * block_size + (i % block_size)
            for i in range(n)
        ]
        want = decoded_all[phys].bfloat16()
        torch.testing.assert_close(out_full[req, :n], want, rtol=0, atol=0)

    # 2) Suffix gather (bounded decoder replay: trailing tokens at non-zero offset).
    gather_lens = torch.tensor([19, 45, 64], device=DEVICE, dtype=torch.int32)
    offset = 16
    out_suffix = torch.zeros((3, 100, 512), device=DEVICE, dtype=torch.bfloat16)
    dequantize_and_gather_k_cache(
        out_suffix,
        cache,
        seq_lens=seq_lens,
        gather_lens=gather_lens,
        block_table=block_table,
        block_size=block_size,
        offset=offset,
    )
    for req in range(3):
        n = int(seq_lens[req])
        g = int(gather_lens[req])
        start = n - g
        phys = [
            int(block_table[req, i // block_size]) * block_size + (i % block_size)
            for i in range(start, n)
        ]
        want = decoded_all[phys].bfloat16()
        torch.testing.assert_close(
            out_suffix[req, offset : offset + g], want, rtol=0, atol=0
        )


@SM90_ONLY
def test_sm90_compact_mixed_prefill_decode_step(monkeypatch):
    """Exercise one mixed prefill+decode batch on shared 528/288 SM90 caches:
    write both decode and prefill tokens through fused SWA insert and
    HopperCompressor (`compress_ratio=2`), then verify prefill
    `dequantize_and_gather_k_cache` and decode `_forward_decode` against
    reference implementations."""
    from vllm.models.deepseek_v41.common.ops import dequantize_and_gather_k_cache

    torch.manual_seed(7)
    ratio = 2
    swa_bs, comp_bs = 32, 32
    swa_blocks, comp_blocks = 8, 8
    cos_sin = torch.randn(4096, 64, device=DEVICE, dtype=torch.float32)
    _, swa = _paged_with_sentinel(swa_blocks, swa_bs, 528, 512, sentinel=0)
    _, comp = _paged_with_sentinel(comp_blocks, comp_bs, 288, 512, sentinel=0)

    # Pre-populate 128 history tokens for 2 decode requests (64 tokens each,
    # 32 compressed tokens each) across non-contiguous blocks.
    hist_tokens = 128
    hist_kv = torch.randn(hist_tokens, 512, device=DEVICE).bfloat16()
    hist_pos = torch.cat(
        [
            torch.arange(64, device=DEVICE, dtype=torch.int64),
            torch.arange(64, device=DEVICE, dtype=torch.int64),
        ]
    )
    # Req 0 SWA blocks [2, 5], Req 1 SWA blocks [1, 4].
    hist_swa_slots = torch.cat(
        [
            torch.arange(2 * swa_bs, 3 * swa_bs, device=DEVICE, dtype=torch.int64),
            torch.arange(5 * swa_bs, 6 * swa_bs, device=DEVICE, dtype=torch.int64),
            torch.arange(1 * swa_bs, 2 * swa_bs, device=DEVICE, dtype=torch.int64),
            torch.arange(4 * swa_bs, 5 * swa_bs, device=DEVICE, dtype=torch.int64),
        ]
    )
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        hist_kv, swa, hist_swa_slots, hist_pos, cos_sin, swa_bs, None, True
    )
    # Req 0 compressed block [3], Req 1 compressed block [6] (odd positions write).
    hist_comp_slots = torch.full((hist_tokens,), -1, device=DEVICE, dtype=torch.int64)
    hist_comp_slots[1:64:2] = torch.arange(
        3 * comp_bs, 4 * comp_bs, device=DEVICE, dtype=torch.int64
    )
    hist_comp_slots[65:128:2] = torch.arange(
        6 * comp_bs, 7 * comp_bs, device=DEVICE, dtype=torch.int64
    )
    _run_hopper_compressor_insert(
        monkeypatch, hist_kv, hist_pos, hist_comp_slots, cos_sin, ratio, comp
    )

    # Mixed batch: 2 decode tokens + 40 prefill tokens in one step.
    num_decode = 2
    num_prefill = 40
    batch_kv = torch.randn(num_decode + num_prefill, 512, device=DEVICE).bfloat16()
    batch_pos = torch.cat(
        [
            torch.tensor([64, 64], device=DEVICE, dtype=torch.int64),
            torch.arange(num_prefill, device=DEVICE, dtype=torch.int64),
        ]
    )
    # Decode tokens append to SWA blocks [0, 3]; prefill writes blocks [6, 7].
    batch_swa_slots = torch.cat(
        [
            torch.tensor([0, 3 * swa_bs], device=DEVICE, dtype=torch.int64),
            torch.arange(
                6 * swa_bs, 6 * swa_bs + num_prefill, device=DEVICE, dtype=torch.int64
            ),
        ]
    )
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        batch_kv, swa, batch_swa_slots, batch_pos, cos_sin, swa_bs, None, True
    )
    # Prefill odd positions write 20 compressed records into block 2.
    batch_comp_slots = torch.full(
        (num_decode + num_prefill,), -1, device=DEVICE, dtype=torch.int64
    )
    batch_comp_slots[num_decode + 1 :: 2] = torch.arange(
        2 * comp_bs, 2 * comp_bs + num_prefill // 2, device=DEVICE, dtype=torch.int64
    )
    _run_hopper_compressor_insert(
        monkeypatch, batch_kv, batch_pos, batch_comp_slots, cos_sin, ratio, comp
    )

    # 1) Prefill gather on both 528 B SWA and 288 B compressed caches.
    prefill_swa_out = torch.zeros(
        (1, num_prefill, 512), device=DEVICE, dtype=torch.bfloat16
    )
    dequantize_and_gather_k_cache(
        prefill_swa_out,
        swa,
        seq_lens=torch.tensor([num_prefill], device=DEVICE, dtype=torch.int32),
        gather_lens=None,
        block_table=torch.tensor([[6, 7]], device=DEVICE, dtype=torch.int32),
        block_size=swa_bs,
        offset=0,
    )
    want_swa = reference.decode_mxfp8_record(
        swa.reshape(-1, 528)[6 * swa_bs : 6 * swa_bs + num_prefill]
    ).bfloat16()
    torch.testing.assert_close(prefill_swa_out[0], want_swa, rtol=0, atol=0)

    prefill_comp_out = torch.zeros(
        (1, num_prefill // 2, 512), device=DEVICE, dtype=torch.bfloat16
    )
    dequantize_and_gather_k_cache(
        prefill_comp_out,
        comp,
        seq_lens=torch.tensor([num_prefill // 2], device=DEVICE, dtype=torch.int32),
        gather_lens=None,
        block_table=torch.tensor([[2]], device=DEVICE, dtype=torch.int32),
        block_size=comp_bs,
        offset=0,
    )
    want_comp = reference.decode_nvfp4_record(
        comp.reshape(-1, 288)[2 * comp_bs : 2 * comp_bs + num_prefill // 2]
    ).bfloat16()
    torch.testing.assert_close(prefill_comp_out[0], want_comp, rtol=0, atol=0)

    # 2) Decode attention through DeepseekV41HopperAttention._forward_decode.
    heads = 64
    layer = _bare_layer(DeepseekV41HopperAttention, compress_ratio=ratio)
    layer.n_local_heads = heads
    layer.scale = 512**-0.5
    layer.kv_mxfp8 = True
    layer.attn_sink = torch.randn(heads, device=DEVICE)
    layer.swa_cache_layer = SimpleNamespace(kv_cache=swa)
    layer.topk_indices_buffer = torch.stack(
        [
            torch.arange(32, device=DEVICE, dtype=torch.int32),
            torch.arange(32, device=DEVICE, dtype=torch.int32),
        ]
    )

    swa_idx_req0 = torch.cat(
        [
            hist_swa_slots[:64].to(torch.int32),
            torch.tensor([0], device=DEVICE, dtype=torch.int32),
        ]
    )
    swa_idx_req1 = torch.cat(
        [
            hist_swa_slots[64:].to(torch.int32),
            torch.tensor([3 * swa_bs], device=DEVICE, dtype=torch.int32),
        ]
    )
    decode_swa_indices = torch.stack([swa_idx_req0, swa_idx_req1])
    decode_swa_lens = torch.tensor([65, 65], device=DEVICE, dtype=torch.int32)
    swa_meta = SimpleNamespace(
        num_decode_tokens=num_decode,
        num_decodes=num_decode,
        decode_swa_indices=decode_swa_indices,
        decode_swa_lens=decode_swa_lens,
        is_valid_token=torch.ones(num_decode, device=DEVICE, dtype=torch.bool),
        token_to_req_indices=torch.tensor([0, 1], device=DEVICE, dtype=torch.int32),
    )
    attn_meta = SimpleNamespace(
        block_table=torch.tensor([[3], [6]], device=DEVICE, dtype=torch.int32),
        block_size=64,
    )
    q = torch.randn(num_decode, heads, 512, device=DEVICE).bfloat16()
    got = torch.full_like(q, float("nan"))
    layer._forward_decode(q, comp, swa_meta, attn_meta, False, got)

    comp_indices = torch.stack(
        [
            torch.arange(3 * comp_bs, 4 * comp_bs, device=DEVICE, dtype=torch.int32),
            torch.arange(6 * comp_bs, 7 * comp_bs, device=DEVICE, dtype=torch.int32),
        ]
    )
    comp_lens = torch.tensor([32, 32], device=DEVICE, dtype=torch.int32)
    want = reference.sparse_mla(
        q,
        swa,
        decode_swa_indices,
        decode_swa_lens,
        comp,
        comp_indices,
        comp_lens,
        layer.attn_sink,
        layer.scale,
        None,
        None,
        v4_records=False,
    )
    assert (got.float() - want.float()).abs().max() < 2e-2 * want.float().abs().max()
