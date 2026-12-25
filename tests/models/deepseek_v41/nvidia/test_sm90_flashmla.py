# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 attention on SM90 runs FlashMLA:

* the model selects the FlashMLA layer and pads its query heads to the
  head counts FlashMLA's sparse decode takes;
* a PyTorch decoder reads back the V4 records written by vLLM's own V4
  writer (`quantize_and_insert_k_cache`) within E4M3 rounding, the BF16
  dims exactly;
* unpadded 8/16/32-head FlashMLA decode over those records matches a
  PyTorch sparse attention.

The writer converts to FP8 in Triton, so the record test needs SM89 or newer.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.nvidia import model
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.registry import AttentionBackendEnum

DEVICE = "cuda"
BLOCK_SIZE = 64
WINDOW, TOP_K = 128, 512
# A V4 record: 448 E4M3 dims with one UE8M0 scale per 64, then 64 BF16 dims.
# A page holds its tokens' 576 value bytes, then their 8 scale bytes (7 used).
RECORD, VALUES, SCALES, FP8_DIMS = 584, 576, 8, 448

requires_sm89 = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="needs an SM89-or-newer CUDA GPU",
)
requires_sm90 = pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="FlashMLA's SM90 decode"
)


def _config(backend=None, pcp=1):
    return SimpleNamespace(
        attention_config=SimpleNamespace(backend=backend),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        lora_config=None,
    )


@pytest.fixture
def sm90(monkeypatch):
    monkeypatch.setattr(model, "is_ampere", lambda: False)
    monkeypatch.setattr(
        model.current_platform,
        "get_device_capability",
        lambda *args, **kwargs: DeviceCapability(9, 0),
    )
    monkeypatch.setattr(
        model.DeepseekV4MegaAttnAttention,
        "is_available_for",
        classmethod(lambda cls, vllm_config: False),
    )


@pytest.mark.parametrize(
    "config",
    [
        _config(),
        _config(backend=AttentionBackendEnum.FLASHMLA_SPARSE_DSV41),
        # Prefill context parallelism keeps the stock layer.
        _config(pcp=2),
    ],
)
def test_sm90_keeps_the_flashmla_layer(sm90, config):
    assert model._select_dsv4_attn_cls(config) is DeepseekV4FlashMLAAttention


@pytest.mark.parametrize(
    ("arch", "heads", "expected"),
    [
        (90, 1, 8),
        (90, 4, 8),
        (90, 8, 8),
        (90, 12, 16),
        (90, 16, 16),
        (90, 20, 32),
        (90, 24, 32),
        (90, 32, 32),
        (90, 33, 64),
        (90, 64, 64),
        (90, 65, 128),
        (90, 128, 128),
        (100, 8, 64),
        (100, 16, 64),
        (100, 32, 64),
        (100, 64, 64),
        (100, 128, 128),
    ],
)
def test_query_padding(monkeypatch, arch, heads, expected):
    monkeypatch.setattr(
        model.current_platform,
        "is_device_capability",
        lambda capability: capability == arch,
    )
    assert DeepseekV4FlashMLAAttention.get_padded_num_q_heads(heads) == expected


def _decode_records(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """The V4 records at `slots` (any shape) of `cache` `[blocks,
    block_size, 584]` as FP32 `[..., 512]`."""
    block_size = cache.shape[1]
    pages = torch.as_strided(
        cache, (cache.shape[0], cache.stride(0)), (cache.stride(0), 1)
    )
    page, row = slots.long() // block_size, slots.long() % block_size
    cols = torch.arange(VALUES, device=cache.device)
    values = pages[page[..., None], (row * VALUES)[..., None] + cols]
    cols = torch.arange(FP8_DIMS // 64, device=cache.device)
    scales = pages[
        page[..., None], (block_size * VALUES + row * SCALES)[..., None] + cols
    ]
    fp8 = values[..., :FP8_DIMS].contiguous().view(torch.float8_e4m3fn).float()
    scale = (scales.to(torch.int32) << 23).view(torch.float32)
    fp8 = (fp8.unflatten(-1, (FP8_DIMS // 64, 64)) * scale[..., None]).flatten(-2)
    rope = values[..., FP8_DIMS:].contiguous().view(torch.bfloat16).float()
    return torch.cat((fp8, rope), dim=-1)


def _sparse_attention(
    q, swa, swa_indices, swa_lens, compressed, compressed_indices, compressed_lens, sink
) -> torch.Tensor:
    """Per head, the softmax over each token's window and compressed keys
    (keys double as values) with `sink[h]` in the denominator, FP32
    throughout, rounded to BF16; the RoPE dims stay rotated. Tokens without
    keys output 0."""
    keys, valid = [], []
    for cache, indices, lens in (
        (swa, swa_indices, swa_lens),
        (compressed, compressed_indices, compressed_lens),
    ):
        lanes = torch.arange(indices.shape[-1], device=q.device)
        valid.append((lanes < lens[:, None]) & (indices >= 0))
        keys.append(_decode_records(cache, torch.where(valid[-1], indices, 0)))
    k = torch.cat(keys, dim=1)
    mask = torch.cat(valid, dim=1)
    scores = torch.einsum("thd,tld->thl", q.float(), k) * 512**-0.5
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    top = torch.maximum(scores.amax(-1), sink.float())
    p = torch.exp(scores - top[..., None])
    denominator = p.sum(-1) + torch.exp(sink.float() - top)
    o = torch.einsum("thl,tld->thd", p, k) / denominator[..., None]
    o = torch.where(mask.any(-1)[:, None, None], o, 0.0)
    return o.bfloat16()


def _stock_cache(blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A V4-record cache `[blocks, 64, 584]` (pages padded to a multiple of
    576 bytes) filled by vLLM's writer, and the BF16 keys it holds."""
    from vllm.models.deepseek_v41.common.ops import quantize_and_insert_k_cache

    page = BLOCK_SIZE * RECORD
    raw = torch.zeros(blocks, page + -page % 576, dtype=torch.uint8, device=DEVICE)
    cache = raw[:, :page].view(blocks, BLOCK_SIZE, RECORD)
    k = torch.randn(blocks * BLOCK_SIZE, 8, 64, device=DEVICE)
    k *= torch.exp2(torch.randint(-3, 4, (len(k), 8, 1), device=DEVICE))
    k = k.flatten(1).bfloat16()
    slots = torch.arange(len(k), device=DEVICE)
    quantize_and_insert_k_cache(k, raw, slots, block_size=BLOCK_SIZE)
    return cache, k


def _inputs(tokens: int, heads: int):
    """BF16 queries of `tokens` decode tokens, and the caches with their
    slot lists (some entries -1) and lengths."""
    swa, _ = _stock_cache(16)
    compressed, _ = _stock_cache(32)
    swa_indices = torch.randint(
        0, 16 * BLOCK_SIZE, (tokens, WINDOW), device=DEVICE, dtype=torch.int32
    )
    swa_lens = torch.randint(
        WINDOW // 2, WINDOW + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    compressed_indices = torch.randint(
        0, 32 * BLOCK_SIZE, (tokens, TOP_K), device=DEVICE, dtype=torch.int32
    )
    compressed_indices[:, 5::40] = -1
    compressed_lens = torch.randint(
        TOP_K // 2, TOP_K + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    q = torch.randn(tokens, heads, 512, device=DEVICE).bfloat16()
    caches = (swa, swa_indices, swa_lens, compressed, compressed_indices)
    return q, *caches, compressed_lens


@requires_sm89
def test_stock_records():
    torch.manual_seed(0)
    cache, k = _stock_cache(4)
    got = _decode_records(cache, torch.arange(len(k), device=DEVICE))
    want = k.float()
    assert torch.equal(got[:, FP8_DIMS:], want[:, FP8_DIMS:])
    # E4M3 keeps 3 mantissa bits: within 1/16 of each 64-dim block's amax.
    error = (got[:, :FP8_DIMS] - want[:, :FP8_DIMS]).abs().unflatten(-1, (7, 64))
    amax = want[:, :FP8_DIMS].abs().unflatten(-1, (7, 64)).amax(-1, keepdim=True)
    assert (error <= amax / 16).all()


@requires_sm90
@pytest.mark.parametrize("heads", [8, 16, 32])
@pytest.mark.parametrize("tokens", [1, 48, 192])
def test_flashmla_unpadded_decode(tokens, heads):
    from vllm.v1.attention.ops.flashmla import (
        flash_mla_with_kvcache,
        get_mla_metadata,
        is_flashmla_sparse_supported,
    )

    if not is_flashmla_sparse_supported()[0]:
        pytest.skip("FlashMLA sparse decode is not built")
    torch.manual_seed(0)
    q, *caches = _inputs(tokens, heads)
    swa, swa_indices, swa_lens, compressed, compressed_indices, compressed_lens = caches
    sink = torch.randn(heads, device=DEVICE)
    got = torch.full_like(q, float("nan"))
    flash_mla_with_kvcache(
        q=q.unsqueeze(1),
        k_cache=swa.unsqueeze(-2),
        block_table=None,
        head_dim_v=512,
        tile_scheduler_metadata=get_mla_metadata()[0],
        cache_seqlens=None,
        is_fp8_kvcache=True,
        indices=swa_indices.unsqueeze(1),
        topk_length=swa_lens,
        softmax_scale=512**-0.5,
        attn_sink=sink,
        extra_k_cache=compressed.unsqueeze(-2),
        extra_indices_in_kvcache=compressed_indices.unsqueeze(1),
        extra_topk_length=compressed_lens,
        out=got.unsqueeze(1),
    )
    want = _sparse_attention(q, *caches, sink)
    error = torch.linalg.vector_norm(got.float() - want.float())
    assert error < 1e-3 * torch.linalg.vector_norm(want.float())
