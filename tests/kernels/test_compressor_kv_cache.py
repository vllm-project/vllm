# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Round-trip tests for compressor → FP8 quant + KV cache insert → gather + dequant.

These tests cover:
  A) DeepseekV4 Attention: head_dim=512 (448 FP8 nope + 64 bf16 rope), quant_block=64
  B) Fused dequant+gather K cache
  C) Indexer:       head_dim=128 (all FP8), quant_block=128
  D) DeepseekV4 Attention magnitude range: correctness across small/large values
  E) Indexer fused Triton kernel: compress+norm+rope+quant+insert
  F) Indexer fused two-stage Triton kernel: head=512 cr>=128 (no-overlap)
"""

import importlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.utils import create_new_process_for_each_test
from vllm import _custom_ops as ops
from vllm.models.deepseek_v4.common.ops import (
    dequantize_and_gather_k_cache,
    quantize_and_insert_k_cache,
)
from vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache import (
    _fused_kv_compress_norm_rope_insert_indexer_attn,
    _fused_kv_compress_norm_rope_insert_indexer_mxfp4_attn,
    _launch_two_stage_sparse_attn_compressor,
    compress_norm_rope_store_triton,
)
from vllm.models.deepseek_v4.compressor import _get_c128_boundary
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_dspark_swa_index_width,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    cp_gather_indexer_k_quant_cache_triton,
    indexer_k_quant_and_cache_triton,
)

from .test_fused_indexer_q_rope_quant import quantize_to_mxfp4


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize("row_bytes", [584, 528, 288, 132, 68])
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize(
    "num_tokens,use_graph", [(1, False), (17, False), (1025, True)]
)
def test_pipeline_cache_relay_matches_direct_insert(
    row_bytes, compress_ratio, num_tokens, use_graph
):
    """Relayed rows equal the cache writer's own insert at the receiver's slots.

    The relay copies packed rows without decoding them, so the writers define the
    expected bytes, including the skipped slots, open groups and page padding.
    """
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        copy_pipeline_cache_rows,
        rope_quant_insert,
    )
    from vllm.models.deepseek_v41.common.ops.indexer_k_store import (
        indexer_k_norm_rope_store,
    )

    indexer = row_bytes in (132, 68)
    if row_bytes in (288, 68) and not current_platform.is_device_capability_family(100):
        pytest.skip("FP4 cache writer test requires an SM100-family GPU")
    torch.manual_seed(0)
    block_size = 32
    num_blocks = math.ceil(num_tokens / block_size) + 1
    stride = block_size * row_bytes + 256
    backings = [
        torch.full((num_blocks, stride), 165, dtype=torch.uint8, device="cuda")
        for _ in range(3)
    ]
    source, target, expected = (
        b.as_strided((num_blocks, block_size, row_bytes), (stride, row_bytes, 1))
        for b in backings
    )
    # Offset views exercise the alignment variants used by sliced PP batches.
    positions = torch.arange(num_tokens + 1, device="cuda")[1:]
    source_slots = torch.arange(num_tokens + 1, device="cuda")[1:]
    source_slots[2::5] = -1
    # Valid rows land at another physical location on the receiver.
    target_slots = torch.where(source_slots >= 0, source_slots + block_size, -1)
    angles = torch.randn(num_tokens + 2, 32, device="cuda")
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    norm_weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
    inputs = torch.empty(
        num_tokens, 128 if indexer else 512, dtype=torch.bfloat16, device="cuda"
    )
    rows = torch.empty((num_tokens + 1, row_bytes), device="cuda", dtype=torch.uint8)[
        1:
    ]

    def insert(cache, slots):
        if indexer:
            indexer_k_norm_rope_store(
                inputs,
                positions,
                cos_sin,
                norm_weight,
                1e-6,
                cache,
                slots,
                compress_ratio,
                row_bytes == 68,
            )
        else:
            rope_quant_insert(inputs, positions, cos_sin, cache, slots, compress_ratio)

    def relay():
        copy_pipeline_cache_rows(
            source, rows, positions, source_slots, compress_ratio, scatter=False
        )
        copy_pipeline_cache_rows(
            target, rows, positions, target_slots, compress_ratio, scatter=True
        )

    def write_inputs():
        inputs.normal_()
        for backing in backings:
            backing.fill_(165)
        insert(source, source_slots)
        insert(expected, target_slots)

    write_inputs()
    relay()
    torch.testing.assert_close(backings[1], backings[2])
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            relay()
        write_inputs()
        graph.replay()
        torch.testing.assert_close(backings[1], backings[2])


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@pytest.mark.parametrize(
    "platform",
    [
        "nvidia",
        pytest.param(
            "amd",
            marks=pytest.mark.skipif(
                not current_platform.is_rocm(), reason="ROCm only"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "cache_dtype,kv_mxfp8",
    [
        (torch.uint8, False),
        (torch.uint8, True),
        (torch.bfloat16, False),
        (torch.float8_e4m3fn, False),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 17, 1023, 1024])
@pytest.mark.parametrize("use_graph", [False, True])
def test_dspark_context_kv_matches_query_insert(
    platform, cache_dtype, kv_mxfp8, num_tokens, use_graph
):
    """KV-only insertion must preserve every cache byte, including graph replay."""
    _insert_context_kv = importlib.import_module(
        f"vllm.models.deepseek_v41.{platform}.dspark"
    )._insert_context_kv

    torch.manual_seed(42)
    block_size = 256
    num_blocks = math.ceil((num_tokens + 7) / block_size)
    row_size = (528 if kv_mxfp8 else 584) if cache_dtype == torch.uint8 else 512
    page_stride = math.ceil(block_size * row_size / 576) * 576 + 576
    backing = torch.full((num_blocks, page_stride), 3, device="cuda").to(cache_dtype)
    cache = backing.as_strided(
        (num_blocks, block_size, row_size), (page_stride, row_size, 1)
    )
    reference_backing = backing.clone()
    reference = reference_backing.as_strided(cache.shape, cache.stride())
    kv = torch.randn(num_tokens + 3, 512, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(num_tokens + 3, device="cuda") + 7
    angles = torch.randn(num_tokens + 16, 32, device="cuda")
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    slots = torch.randperm(num_blocks * block_size, device="cuda")[:num_tokens]
    slots[::5] = -1
    scale = torch.tensor([0.7], device="cuda")
    # Only what _insert_context_kv actually reads: the record width comes off
    # the cache tensor, so no per-record width attribute is stubbed here.
    attn = SimpleNamespace(
        swa_cache_layer=SimpleNamespace(kv_cache=cache, block_size=block_size),
        kv_mxfp8=kv_mxfp8,
        rotary_emb=SimpleNamespace(cos_sin_cache=cos_sin),
        _flashinfer_fp8_kv_scale=scale,
    )

    def legacy_insert():
        q = torch.zeros(kv.shape[0], 8, 512, dtype=kv.dtype, device="cuda")
        if cache_dtype == torch.uint8:
            torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                q,
                kv,
                reference.view(num_blocks, -1),
                slots,
                positions,
                cos_sin,
                8,
                1e-20,
                block_size,
                True,
                kv_mxfp8,
            )
        elif cache_dtype == torch.bfloat16:
            torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
                q,
                kv,
                reference,
                slots,
                positions,
                cos_sin,
                1e-20,
                block_size,
            )
        else:
            q_fp8 = torch.empty_like(q, dtype=cache_dtype)
            torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
                q,
                kv,
                q_fp8,
                reference,
                slots,
                positions,
                cos_sin,
                scale,
                scale,
                1e-20,
                block_size,
            )

    def insert():
        _insert_context_kv(attn, kv, positions, slots)

    insert()
    graph = None
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            insert()
    for iteration in range(3):
        kv.normal_()
        positions.add_(1)
        if iteration == 2:
            slots.fill_(-1)
        backing.view(torch.uint8).fill_(165)
        reference_backing.copy_(backing)
        before = kv.clone()
        legacy_insert()
        insert() if graph is None else graph.replay()
        torch.testing.assert_close(
            backing.view(torch.uint8),
            reference_backing.view(torch.uint8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(kv, before, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@pytest.mark.parametrize("kv_mxfp8", [False, True])
def test_v41_pcp_swa_cache_matches_non_pcp_writer(kv_mxfp8, monkeypatch):
    """PCP SWA writes must preserve the established CUDA cache bytes."""
    from vllm.models.deepseek_v41 import attention as attention_module
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    torch.manual_seed(43)
    block_size = 64
    num_local_tokens = 5
    num_tokens = 2 * num_local_tokens
    row_size = 528 if kv_mxfp8 else 584
    num_blocks = 2
    page_stride = math.ceil(block_size * row_size / 576) * 576 + 576
    backing = torch.full(
        (num_blocks, page_stride), 165, dtype=torch.uint8, device="cuda"
    )
    cache = backing.as_strided(
        (num_blocks, block_size, row_size), (page_stride, row_size, 1)
    )
    reference_backing = backing.clone()
    reference = reference_backing.as_strided(cache.shape, cache.stride())

    local_kv = torch.randn(num_local_tokens, 512, dtype=torch.bfloat16, device="cuda")
    remote_kv = torch.randn_like(local_kv)
    gathered_kv = torch.cat((local_kv, remote_kv))
    local_positions = torch.arange(num_local_tokens, device="cuda") + 3
    cache_positions = torch.cat((local_positions, local_positions + 11))
    cache_slots = torch.randperm(
        num_blocks * block_size, dtype=torch.int64, device="cuda"
    )[:num_tokens]
    cache_slots[2] = -1
    angles = torch.randn(32, 32, device="cuda")
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    num_heads = 8
    q = torch.randn(
        num_local_tokens,
        num_heads,
        512,
        dtype=torch.bfloat16,
        device="cuda",
    )

    torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        torch.zeros(num_tokens, num_heads, 512, dtype=torch.bfloat16, device="cuda"),
        gathered_kv,
        reference.view(num_blocks, -1),
        cache_slots,
        cache_positions,
        cos_sin,
        num_heads,
        1e-20,
        block_size,
        False,
        kv_mxfp8,
    )

    monkeypatch.setattr(
        attention_module,
        "get_pcp_group",
        lambda: SimpleNamespace(
            all_gather=lambda tensor, dim: torch.cat((tensor, remote_kv), dim=dim)
        ),
    )
    metadata = SimpleNamespace(
        slot_mapping=torch.full(
            (num_local_tokens,), -1, dtype=torch.int64, device="cuda"
        ),
        cache_slot_mapping=cache_slots,
        cache_positions=cache_positions,
        block_size=block_size,
        pcp_partitioned=True,
    )
    attention = SimpleNamespace(
        akr=None,
        use_pcp=True,
        swa_cache_layer=SimpleNamespace(
            prefix="swa", kv_cache=cache, block_size=block_size
        ),
        rotary_emb=SimpleNamespace(cos_sin_cache=cos_sin),
        _flashinfer_fp8_kv_scale=None,
        kv_mxfp8=kv_mxfp8,
        accepts_unnormed_unroped_query=False,
        _pads_q_by_copy=False,
        n_local_heads=num_heads,
        padded_heads=num_heads,
        eps=1e-20,
        head_dim=512,
    )
    # metadata is a SimpleNamespace stub of the attention metadata.
    DeepseekV4Attention._fused_qnorm_rope_kv_insert(
        attention,
        q,
        local_kv,
        local_positions,
        {"swa": metadata},  # type: ignore[dict-item]
    )

    torch.testing.assert_close(
        backing.view(torch.uint8),
        reference_backing.view(torch.uint8),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="graph capture coverage"
)
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize(
    "lengths",
    [(1, 5, 13), (1, 1, 1), (1, 2, 0), (7, 8, 8), (2, 3, 3)],
    ids=["prefill", "decode", "empty", "wrap_threshold", "packed_boundary"],
)
def test_v41_fused_save_compress_and_insert(
    compress_ratio: int, use_graph: bool, lengths: tuple[int, ...]
):
    """Ring states: a group boundary whose previous token is outside the chunk
    pools the ring row that chunk left behind, even when this chunk overwrites
    that row; only the last `capacity` tokens of a chunk are stored.

    Exercise historical group starts, adjacent requests, a chunk longer than
    the ring, single-token decode pairs, empty requests, wrap thresholds at
    odd and even starts, padded graph rows, and padded physical pages against
    a Torch reference with BF16 rounding before RoPE. Replays change both
    inputs and history so stale scratch/cache values cannot satisfy the test.
    """
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        fused_save_compress_norm,
        rope_quant_insert,
    )

    torch.manual_seed(42)
    device = "cuda"
    capacity = 8
    starts = [7, 8, 13]
    actual = sum(lengths)
    num_tokens = actual + 5
    positions = torch.zeros(num_tokens, dtype=torch.int64, device=device)
    req_ids = torch.zeros(actual + 2, dtype=torch.int32, device=device)
    state_slots = torch.full((actual + 2,), -1, dtype=torch.int64, device=device)
    cache_slots = torch.full_like(state_slots, -1)
    query_start_loc = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32
    ).to(device)
    ring_blocks = torch.randperm(6, device=device)[:3]
    raw = torch.randn(num_tokens, 512 * compress_ratio, device=device)
    norm = torch.randn(512, dtype=torch.bfloat16, device=device)
    latent = torch.empty(num_tokens, 512, dtype=torch.bfloat16, device=device)
    angles = torch.randn(32, 32, device=device)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    # capacity x 1024 floats rounded up to 576-byte alignment.
    state_backing = torch.empty(6, 8208, device=device)
    state = state_backing.as_strided((6, capacity, 1024), (8208, 1024, 1))
    cache_block = 256 // compress_ratio
    cache_stride = math.ceil(cache_block * 584 / 576) * 576
    cache_backing = torch.empty(3, cache_stride, dtype=torch.uint8, device=device)
    cache = cache_backing.as_strided((3, cache_block, 584), (cache_stride, 584, 1))
    cursor = 0
    for req, (start, length) in enumerate(zip(starts, lengths)):
        pos = torch.arange(start, start + length, device=device)
        rows = slice(cursor, cursor + length)
        positions[rows] = pos
        req_ids[rows] = req
        state_slots[rows] = ring_blocks[req] * capacity + pos % capacity
        cache_slots[rows] = (2 - req) * cache_block + pos // compress_ratio
        cursor += length

    has_ring = compress_ratio == 2

    def run():
        fused_save_compress_norm(
            raw,
            positions,
            state if has_ring else None,
            state_slots,
            query_start_loc if has_ring else None,
            req_ids if has_ring else None,
            norm,
            1e-20,
            compress_ratio,
            latent,
        )
        rope_quant_insert(
            latent, positions, cos_sin, cache, cache_slots, compress_ratio
        )

    state_backing.normal_()
    run()
    graph = None
    if use_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()

    for _ in range(3):
        raw.normal_()
        state_backing.normal_()
        history = state.clone()
        expected_state = state_backing.clone()
        expected_rows = expected_state.as_strided((6, capacity, 1024), (8208, 1024, 1))
        cache_backing.fill_(165)
        expected_cache = cache_backing.clone()
        latent.fill_(float("nan"))
        # Ratio 1 has no ring; ratio 2 stores each chunk's last `capacity` rows.
        for t in range(actual if has_ring else 0):
            req = req_ids[t].item()
            if query_start_loc[req + 1].item() - t > capacity:
                continue
            slot = state_slots[t].item()
            expected_rows[slot // capacity, slot % capacity, :512] = raw[t, :512]
            expected_rows[slot // capacity, slot % capacity, 512:] = raw[t, 512:]

        if graph is None:
            run()
        else:
            graph.replay()

        torch.testing.assert_close(state_backing, expected_state, rtol=0, atol=0)
        for t in range(num_tokens):
            pos = positions[t].item()
            if t >= actual or (pos + 1) % compress_ratio:
                assert torch.isnan(latent[t]).all()
                continue
            req = req_ids[t].item()
            group_rows = []
            for k in range(compress_ratio - 1, -1, -1):
                if t - k >= query_start_loc[req].item():
                    kv_score = raw[t - k]
                    if compress_ratio == 1:
                        kv_score = torch.cat((kv_score, torch.zeros_like(kv_score)))
                    group_rows.append(kv_score)
                else:
                    ring = ring_blocks[req].item()
                    group_rows.append(history[ring, (pos - k) % capacity])
            group = torch.stack(group_rows)
            pooled = (group[:, :512] * group[:, 512:].softmax(0)).sum(0)
            normed = pooled * torch.rsqrt(pooled.square().mean() + 1e-20) * norm
            torch.testing.assert_close(latent[t].float(), normed, rtol=0.004, atol=1e-6)

            slot = cache_slots[t].item()
            page, row = divmod(slot, cache_block)
            values = expected_cache[page, row * 576 : (row + 1) * 576]
            quantized, scales = _ue8m0_reference(latent[t, :448], 64, 448.0)
            values[:448] = quantized.view(torch.uint8)
            c, s = cos_sin[pos // compress_ratio * compress_ratio].chunk(2)
            rope_input = latent[t, 448:].float()
            rotated = (
                torch.stack(
                    (
                        rope_input[0::2] * c - rope_input[1::2] * s,
                        rope_input[1::2] * c + rope_input[0::2] * s,
                    ),
                    dim=-1,
                )
                .flatten()
                .to(torch.bfloat16)
            )
            actual_rope = cache_backing[page, row * 576 + 448 : (row + 1) * 576].view(
                torch.bfloat16
            )
            torch.testing.assert_close(actual_rope, rotated, rtol=0.008, atol=1e-6)
            values[448:] = actual_rope.view(torch.uint8)
            scale_offset = cache_block * 576 + row * 8
            expected_cache[page, scale_offset : scale_offset + 7] = (
                scales.log2() + 127
            ).to(torch.uint8)
            expected_cache[page, scale_offset + 7] = 0
        # Includes unwritten rows, page padding, quantized values and scales.
        torch.testing.assert_close(cache_backing, expected_cache, rtol=0, atol=0)


def _rotate_rope_tail(
    latent_row: torch.Tensor, cos_sin_row: torch.Tensor
) -> torch.Tensor:
    """GPT-J RoPE of one latent row's last 64 dims, in fp32."""
    row = latent_row.float()
    c, s = cos_sin_row.chunk(2)
    rotated = row.clone()
    even, odd = row[448::2], row[449::2]
    rotated[448::2] = even * c - odd * s
    rotated[449::2] = odd * c + even * s
    return rotated


def _mxfp8_record_reference(
    latent_row: torch.Tensor, cos_sin_row: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference V4.1 record for one token: 512 fp8 bytes + 16 UE8M0 scales.

    Mirrors FlashMLA's `KVCacheLayout.V41_FP8Sparse` quantizer: rotate the
    RoPE tail first, then scale every 32-dim tile, RoPE tiles included.
    """
    rotated = _rotate_rope_tail(latent_row, cos_sin_row)
    quantized, scales = _ue8m0_reference(rotated, 32, 448.0)
    return quantized.view(torch.uint8), (scales.log2() + 127).to(torch.uint8)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_v41_rope_insert_mxfp8_record(compress_ratio: int):
    """The 528-byte V4.1 record quantizes the RoPE dims instead of keeping them
    in bf16, so a token is `[512 fp8][16 UE8M0]`.

    Byte-exact against the reference quantizer, including the rows and page
    padding the kernel must leave alone.
    """
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )

    torch.manual_seed(7)
    device = "cuda"
    cache_block = 64
    cache_stride = math.ceil(cache_block * 528 / 512) * 512
    num_tokens = 12

    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    latent = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    angles = torch.randn(64, 32, device=device)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)

    cache_backing = torch.full((2, cache_stride), 165, dtype=torch.uint8, device=device)
    cache = cache_backing.as_strided((2, cache_block, 528), (cache_stride, 528, 1))
    # Leave one token unmapped so the kernel's negative-slot skip is covered.
    slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    slots[3] = -1

    rope_quant_insert(latent, positions, cos_sin, cache, slots, compress_ratio)

    expected = torch.full_like(cache_backing, 165)
    for t in range(num_tokens):
        slot = slots[t].item()
        pos = positions[t].item()
        if slot < 0 or (pos + 1) % compress_ratio:
            continue
        page, row = divmod(slot, cache_block)
        values, scales = _mxfp8_record_reference(
            latent[t], cos_sin[pos // compress_ratio * compress_ratio]
        )
        expected[page, row * 528 : row * 528 + 512] = values
        expected[page, row * 528 + 512 : (row + 1) * 528] = scales

    torch.testing.assert_close(cache_backing, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a CUDA or ROCm device"
)
@pytest.mark.parametrize("gather_len", [None, 70, 200])
@pytest.mark.parametrize("one_pass", [False, True])
def test_v41_fp8_gather_is_grid_width_invariant(gather_len, one_pass, monkeypatch):
    """The gather grid only partitions tokens, so its width cannot move the
    result, and the rows it writes must match a host-side dequantization.

    Covers the fp8_ds_mla record (584 B); the MXFP8 one is covered below.
    Both dequantization forms are checked against the same host reference on
    whatever device is present: the wrapper picks the one-pass form on ROCm
    alone, so otherwise each platform would only ever see one of them.
    """
    monkeypatch.setattr(current_platform, "is_rocm", lambda: one_pass)
    from vllm.models.deepseek_v41.common.ops import quantize_and_insert_k_cache
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        dequantize_and_gather_k_cache_triton,
    )

    torch.manual_seed(7)
    device = "cuda"
    block_size, num_blocks = 64, 6
    num_tokens = block_size * num_blocks

    k = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    # insert takes [num_blocks, block_bytes]; gather takes the record view.
    cache = torch.zeros(num_blocks, block_size * 584, dtype=torch.uint8, device=device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    quantize_and_insert_k_cache(k, cache, slot_mapping, block_size=block_size)
    cache_view = cache.view(num_blocks, block_size, 584)

    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    gls = (
        None
        if gather_len is None
        else torch.tensor([gather_len], dtype=torch.int32, device=device)
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(1, -1)

    def gather(bound):
        out = torch.zeros(1, num_tokens, 512, dtype=torch.bfloat16, device=device)
        dequantize_and_gather_k_cache_triton(
            out,
            cache_view,
            seq_lens,
            gls,
            block_table,
            block_size,
            0,
            max_gather_len=bound,
        )
        return out

    # None keeps the historical 128; the rest make the wrapper pick other widths
    # for the same work, and the output must not notice.
    baseline = gather(None)
    for bound in (8, num_tokens, 1 << 20):
        torch.testing.assert_close(gather(bound), baseline, rtol=0, atol=0)

    n = num_tokens if gather_len is None else gather_len
    start = num_tokens - n
    for i in (0, 1, n // 2, n - 1):
        values, scales = _ue8m0_reference(k[start + i, :448], 64, 448.0)
        nope = (values.to(torch.float32).view(7, 64) * scales.view(7, 1)).reshape(448)
        torch.testing.assert_close(
            baseline[0, i, :448], nope.to(torch.bfloat16), rtol=4e-3, atol=1e-6
        )
        # The RoPE dims are stored verbatim, so they come back exactly.
        torch.testing.assert_close(
            baseline[0, i, 448:], k[start + i, 448:], rtol=0, atol=0
        )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a CUDA or ROCm device"
)
@pytest.mark.parametrize("record", ["fp8", "fp8_one_pass", "mxfp8"])
# A regression faults the GPU and aborts the process; keep that to this test.
@create_new_process_for_each_test("spawn")
def test_v41_gather_rows_past_int32_elements(record, monkeypatch):
    """A request whose rows start past 2^31 elements of `out` gets them.

    The prefill gather workspace reaches this size for compress-ratio-1
    layers at a 1M max_model_len. The request stride itself still fits in
    int32, so only the row offset product can overflow.
    """
    monkeypatch.setattr(current_platform, "is_rocm", lambda: record == "fp8_one_pass")
    from vllm.models.deepseek_v41.common.ops import quantize_and_insert_k_cache
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        dequantize_and_gather_k_cache_triton,
    )

    torch.manual_seed(0)
    device = "cuda"
    block_size = 64
    record_bytes = 528 if record == "mxfp8" else 584
    insert_kwargs = {"bytes_per_token": 528} if record == "mxfp8" else {}
    num_reqs = 64
    rows = 2**31 // ((num_reqs - 1) * 512) + 1
    assert (num_reqs - 1) * rows * 512 >= 2**31 > rows * 512

    k = torch.randn(block_size, 512, dtype=torch.bfloat16, device=device)
    cache = torch.zeros(1, block_size * record_bytes, dtype=torch.uint8, device=device)
    quantize_and_insert_k_cache(
        k,
        cache,
        torch.arange(block_size, dtype=torch.int64, device=device),
        block_size=block_size,
        **insert_kwargs,
    )

    # Every request gathers the same cached block, so all rows must match.
    out = torch.zeros(num_reqs, rows, 512, dtype=torch.bfloat16, device=device)
    dequantize_and_gather_k_cache_triton(
        out,
        cache.view(1, block_size, record_bytes),
        torch.full((num_reqs,), block_size, dtype=torch.int32, device=device),
        None,
        torch.zeros(num_reqs, 1, dtype=torch.int32, device=device),
        block_size,
        0,
    )
    first = out[0, :block_size]
    assert first.abs().amax() > 0
    torch.testing.assert_close(out[-1, :block_size], first, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
def test_v41_mxfp8_cache_round_trip():
    """quantize_and_insert -> dequantize_and_gather recovers the V4.1 record.

    The RoPE dims now go through fp8, so they carry quantization error too --
    the check is that every dim survives within one MXFP8 tile step, and that
    the bytes on the way match the reference quantizer.
    """
    from vllm.models.deepseek_v41.common.ops import (
        dequantize_and_gather_k_cache,
        quantize_and_insert_k_cache,
    )

    torch.manual_seed(11)
    device = "cuda"
    block_size = 64
    num_tokens = 70
    num_blocks = 4
    page_bytes = math.ceil(block_size * 528 / 512) * 512

    k = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    cache = torch.zeros(num_blocks, page_bytes, dtype=torch.uint8, device=device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    quantize_and_insert_k_cache(
        k, cache, slot_mapping, block_size=block_size, bytes_per_token=528
    )

    for t in (0, 1, block_size, num_tokens - 1):
        values, scales = _ue8m0_reference(k[t].float(), 32, 448.0)
        page, row = divmod(t, block_size)
        torch.testing.assert_close(
            cache[page, row * 528 : row * 528 + 512],
            values.view(torch.uint8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            cache[page, row * 528 + 512 : (row + 1) * 528],
            (scales.log2() + 127).to(torch.uint8),
            rtol=0,
            atol=0,
        )

    out = torch.zeros(1, num_tokens, 512, dtype=torch.bfloat16, device=device)
    dequantize_and_gather_k_cache(
        out,
        cache.view(num_blocks, block_size, 528),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32, device=device),
        gather_lens=None,
        block_table=torch.arange(num_blocks, dtype=torch.int32, device=device).view(
            1, -1
        ),
        block_size=block_size,
        offset=0,
    )
    # Half an e4m3 ULP at the top of the range (16 units) bounds the error.
    tile_amax = k.float().abs().view(num_tokens, 16, 32).amax(-1).clamp(min=1e-4)
    tolerance = 16.0 * (tile_amax / 448.0).log2().ceil().exp2()
    error = (out[0].float() - k.float()).abs()
    assert (error <= tolerance.repeat_interleave(32, dim=-1)).all()


# e2m1 magnitudes indexed by the low 3 bits of a code; bit 3 is the sign.
_E2M1_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _decode_nvfp4_row(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Unpack e2m1 rows and apply their e4m3 tile scales."""
    mags = torch.tensor(_E2M1_MAGNITUDES, device=packed.device)
    codes = torch.empty(
        (*packed.shape[:-1], 512), dtype=torch.uint8, device=packed.device
    )
    codes[..., 0::2] = packed & 0xF  # even element in the low nibble
    codes[..., 1::2] = packed >> 4
    vals = mags[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)
    return (
        vals.reshape(*packed.shape[:-1], 32, 16)
        * scales.view(torch.float8_e4m3fn).float().reshape(*packed.shape[:-1], 32, 1)
    ).flatten(-2)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_v41_rope_insert_nvfp4_record(compress_ratio: int):
    """The 288-byte V4.1 NVFP4 record: 256 B of e2m1 pairs then 32 e4m3 scales
    per token.

    Scales are byte-exact against the reference (`amax / 6` clamped to the
    e4m3 range); values are checked as round-to-nearest on the e2m1 grid, whose
    coarsest step is 2 between 4 and 6, so half a step is `1.0 * scale`.
    """
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )

    torch.manual_seed(13)
    device = "cuda"
    cache_block = 64
    cache_stride = math.ceil(cache_block * 288 / 512) * 512
    num_tokens = 12

    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    latent = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    angles = torch.randn(64, 32, device=device)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)

    cache_backing = torch.full((2, cache_stride), 165, dtype=torch.uint8, device=device)
    cache = cache_backing.as_strided((2, cache_block, 288), (cache_stride, 288, 1))
    slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    slots[3] = -1  # covers the negative-slot skip

    rope_quant_insert(latent, positions, cos_sin, cache, slots, compress_ratio)

    untouched = torch.full_like(cache_backing, 165)
    for t in range(num_tokens):
        slot = slots[t].item()
        pos = positions[t].item()
        if slot < 0 or (pos + 1) % compress_ratio:
            continue
        page, row = divmod(slot, cache_block)
        cs = cos_sin[pos // compress_ratio * compress_ratio]
        rotated = _rotate_rope_tail(latent[t], cs)
        amax = rotated.view(32, 16).abs().amax(-1)
        scale = (amax / 6.0).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)

        record = cache_backing[page, row * 288 : (row + 1) * 288]
        got_scales = record[256:]
        torch.testing.assert_close(got_scales, scale.view(torch.uint8), rtol=0, atol=0)
        decoded = _decode_nvfp4_row(record[:256], got_scales)
        step = scale.float().repeat_interleave(16)
        assert ((decoded - rotated).abs() <= step).all()
        untouched[page, row * 288 : (row + 1) * 288] = record
    # Rows the kernel must not have touched, page padding included.
    torch.testing.assert_close(cache_backing, untouched, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize("num_reqs", [1, 8, 32])
@pytest.mark.parametrize("num_tokens", [70, 128, 129, 2051])
@pytest.mark.parametrize("partial", [False, True])
def test_v41_nvfp4_gather_matches_insert(num_reqs, num_tokens, partial):
    """The NVFP4 gather dequantizes exactly what the insert kernel wrote."""
    from vllm.models.deepseek_v41.common.ops import dequantize_and_gather_k_cache
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )

    torch.manual_seed(17)
    device = "cuda"
    block_size = 64
    num_blocks = math.ceil(num_tokens / block_size)
    page_bytes = math.ceil(block_size * 288 / 512) * 512

    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    latent = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    angles = torch.randn(num_tokens, 32, device=device)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    backing = torch.zeros(num_blocks, page_bytes, dtype=torch.uint8, device=device)
    cache = backing.as_strided((num_blocks, block_size, 288), (page_bytes, 288, 1))
    slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    rope_quant_insert(latent, positions, cos_sin, cache, slots, 1)

    offset = 7 if partial else 0
    seq_lens = num_tokens - torch.arange(num_reqs, dtype=torch.int32, device=device)
    gather_lens = seq_lens - 3 if partial else None
    storage = torch.full(
        (num_reqs, num_tokens + offset + 16, 512),
        -123.0,
        dtype=torch.bfloat16,
        device=device,
    )
    out = storage[:, : num_tokens + offset]
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).repeat(
        num_reqs, 1
    )

    def gather():
        dequantize_and_gather_k_cache(
            out,
            cache,
            seq_lens=seq_lens,
            gather_lens=gather_lens,
            block_table=block_table,
            block_size=block_size,
            offset=offset,
        )

    records = backing[:, : block_size * 288].reshape(-1, 288)
    expected = _decode_nvfp4_row(records[:, :256], records[:, 256:])

    def check(shorter_by):
        assert (storage[:, num_tokens + offset :] == -123).all()
        for req in range(num_reqs):
            start = 3 if partial else 0
            length = num_tokens - req - start - shorter_by
            assert (out[req, :offset] == -123).all()
            assert (out[req, offset + length :] == -123).all()
            torch.testing.assert_close(
                out[req, offset : offset + length].float(),
                expected[start : start + length],
                rtol=0,
                atol=0,
            )

    gather()
    check(0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather()
    storage.fill_(-123)
    seq_lens.sub_(1)
    if gather_lens is not None:
        gather_lens.sub_(1)
    graph.replay()
    check(1)


@triton.jit
def _per_token_nvfp4_gather_kernel(
    out_ptr,
    out_stride0,
    out_stride1,
    k_cache_ptr,
    seq_lens_ptr,
    block_table_ptr,
    offset,
    gather_lens_ptr,
    max_blocks_per_seq: tl.constexpr,
    cache_block_size: tl.constexpr,
    block_stride: tl.constexpr,
):
    """Reference for the tiled NVFP4 gather: one token per iteration, with
    the e2m1 grid decoded arithmetically."""
    batch_idx = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    if gather_lens_ptr is not None:  # noqa: SIM108
        gather_len = tl.load(gather_lens_ptr + batch_idx)
    else:
        gather_len = seq_len
    start_pos = seq_len - gather_len
    d = tl.arange(0, 512)
    for i in range(tl.program_id(1), gather_len, tl.num_programs(1)):
        pos = start_pos + i
        physical_block_idx = tl.load(
            block_table_ptr + batch_idx * max_blocks_per_seq + pos // cache_block_size
        )
        page = k_cache_ptr + physical_block_idx.to(tl.int64) * block_stride
        token_ptr = page + (pos % cache_block_size) * 288
        packed = tl.load(token_ptr + tl.arange(0, 256))
        codes = tl.interleave((packed & 0xF).to(tl.int32), (packed >> 4).to(tl.int32))
        mag_code = codes & 7
        e = (mag_code >> 1).to(tl.float32)
        m = (mag_code & 1).to(tl.float32)
        mag = tl.where(mag_code < 2, m * 0.5, (1.0 + m * 0.5) * tl.exp2(e - 1.0))
        vals = tl.where(codes >= 8, -mag, mag)
        sf = tl.load(token_ptr + 256 + tl.arange(0, 32))
        scale = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        dequant = tl.reshape(tl.reshape(vals, (32, 16)) * scale[:, None], (512,))
        out_row_ptr = out_ptr + batch_idx * out_stride0 + (offset + i) * out_stride1
        tl.store(out_row_ptr + d, dequant.to(tl.bfloat16))


def _per_token_nvfp4_gather(
    out, k_cache, seq_lens, gather_lens, block_table, block_size, offset
):
    _per_token_nvfp4_gather_kernel[(seq_lens.shape[0], 128)](
        out,
        out.stride(0),
        out.stride(1),
        k_cache,
        seq_lens,
        block_table,
        offset,
        gather_lens,
        max_blocks_per_seq=block_table.shape[-1],
        cache_block_size=block_size,
        block_stride=k_cache.stride(0),
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize(
    "block_size,num_reqs", [(64, 1), (128, 3), (64, 17), (128, 64)]
)
@pytest.mark.parametrize("partial", [False, True])
def test_v41_nvfp4_gather_ragged_batch(block_size, num_reqs, partial):
    """The NVFP4 gather writes the same bits as the per-token reference on
    arbitrary cache bytes (NaN, subnormal and negative scales included) for
    ragged batches: empty requests, partial last blocks and a long context, a
    shuffled block table holding -1 in every slot the gather must not read,
    and an offset into a wider strided workspace."""
    from vllm.models.deepseek_v41.common.ops import dequantize_and_gather_k_cache

    torch.manual_seed(19)
    device = "cuda"
    if num_reqs == 1:
        seq_lens_list = [65_541]
    else:
        edges = [0, 1, block_size - 1, block_size, block_size + 1, 3 * block_size + 5]
        seq_lens_list = (edges + torch.randint(0, 5000, (num_reqs,)).tolist())[
            :num_reqs
        ]
    gather_lens_list = (
        [int(torch.randint(0, n + 1, ())) for n in seq_lens_list] if partial else None
    )
    offset = 7 if partial else 0

    blocks_per_req = [math.ceil(n / block_size) for n in seq_lens_list]
    num_blocks = sum(blocks_per_req) + 1
    # Padded pages, so the block stride is not block_size * 288.
    page_bytes = block_size * 288 + 512
    backing = torch.randint(
        0, 256, (num_blocks, page_bytes), dtype=torch.uint8, device=device
    )
    cache = backing.as_strided((num_blocks, block_size, 288), (page_bytes, 288, 1))
    pages = iter(torch.randperm(num_blocks).tolist())
    block_table = torch.full((num_reqs, max(blocks_per_req) + 2), -1, dtype=torch.int32)
    for req, seq_len in enumerate(seq_lens_list):
        start = 0 if gather_lens_list is None else seq_len - gather_lens_list[req]
        for block in range(start // block_size, blocks_per_req[req]):
            block_table[req, block] = next(pages)
    block_table = block_table.to(device)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
    gather_lens = (
        None
        if gather_lens_list is None
        else torch.tensor(gather_lens_list, dtype=torch.int32, device=device)
    )

    width = max(seq_lens_list) + offset
    storage = torch.full(
        (num_reqs, width + 9, 512), -123.0, dtype=torch.bfloat16, device=device
    )
    args = (cache, seq_lens, gather_lens, block_table)
    dequantize_and_gather_k_cache(
        storage[:, :width], *args, block_size=block_size, offset=offset
    )
    expected = torch.full_like(storage, -123.0)
    _per_token_nvfp4_gather(expected[:, :width], *args, block_size, offset)
    assert torch.equal(storage.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
def test_v41_nvfp4_gather_decodes_every_code_and_scale():
    """Every (packed byte, e4m3 scale byte) pair: token t holds the bytes
    0..255, and scale byte t for all of its 32 groups."""
    from vllm.models.deepseek_v41.common.ops import dequantize_and_gather_k_cache

    device, block_size = "cuda", 64
    codes = torch.arange(256, device=device).to(torch.uint8)
    records = torch.empty(256, 288, dtype=torch.uint8, device=device)
    records[:, :256] = codes
    records[:, 256:] = codes[:, None]
    args = (
        records.view(256 // block_size, block_size, 288),
        torch.tensor([256], dtype=torch.int32, device=device),
        None,
        torch.arange(4, dtype=torch.int32, device=device)[None],
        block_size,
        0,
    )
    out = torch.empty(1, 256, 512, dtype=torch.bfloat16, device=device)
    expected = torch.empty_like(out)
    dequantize_and_gather_k_cache(out, *args)
    _per_token_nvfp4_gather(expected, *args)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="The V4.1 records are SM100-only",
)
@pytest.mark.parametrize("record", ["swa_fp8", "compressed_fp8", "compressed_fp4"])
def test_v41_cache_writers_match_flashmla_decode(record: str):
    """FlashMLA and vLLM's gathers read back the token a V4.1 writer put mid
    page in a padded block, so all agree on the interleaved record layout."""
    import vllm.v1.attention.ops.flashmla as fm
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        dequantize_and_gather_k_cache,
        dequantize_and_gather_k_cache_triton,
    )
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )

    device, block_size, topk = "cuda", 64, 64
    slot = block_size + 37
    bytes_per_token = 288 if record == "compressed_fp4" else 528
    torch.manual_seed(0)
    kv = torch.randn(1, 512, dtype=torch.bfloat16, device=device)
    positions = torch.tensor([slot], device=device)
    # cos = 1, sin = 0: RoPE is the identity, so the cache should hold `kv`.
    cos_sin = torch.zeros(slot + 1, 64, device=device)
    cos_sin[:, :32] = 1
    # Padded like a packed block: a multiple of the record and of 512 B.
    cache = torch.zeros(2, block_size + 32, bytes_per_token, dtype=torch.uint8)
    cache = cache.to(device)[:, :block_size]
    if record == "swa_fp8":
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv, cache, positions, positions, cos_sin, block_size, None, True
        )
    else:
        rope_quant_insert(kv, positions, cos_sin, cache, positions, 1)

    indices = torch.full((1, 1, topk), -1, dtype=torch.int32, device=device)
    indices[..., 0] = slot
    extra = None
    if record == "compressed_fp4":
        cache, extra = torch.zeros(2, block_size, 528).to(cache), cache
    out, _ = fm.flash_mla_with_kvcache(
        q=torch.randn(1, 1, 64, 512, dtype=torch.bfloat16, device=device),
        k_cache=cache.unsqueeze(2),
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        tile_scheduler_metadata=fm.get_mla_metadata()[0],
        is_fp8_kvcache=True,
        indices=indices if extra is None else torch.full_like(indices, -1),
        extra_k_cache=None if extra is None else extra.unsqueeze(2),
        extra_indices_in_kvcache=None if extra is None else indices,
    )
    for gather in (dequantize_and_gather_k_cache, dequantize_and_gather_k_cache_triton):
        rows = torch.zeros(1, slot + 1, 512, dtype=torch.bfloat16, device=device)
        block_table = torch.arange(2, dtype=torch.int32, device=device)[None]
        seq_lens = torch.tensor([slot + 1], dtype=torch.int32, device=device)
        k_cache = cache if extra is None else extra
        gather(rows, k_cache, seq_lens, None, block_table, block_size, offset=0)
        torch.testing.assert_close(
            out[0, 0], rows[0, slot].expand(64, -1), rtol=0, atol=0
        )
    cos = torch.nn.functional.cosine_similarity(rows[0, slot].float(), kv[0].float(), 0)
    assert cos > (0.98 if extra is not None else 0.999)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("store_fp8", [False, True])
def test_v41_rope_insert_plain_row(compress_ratio: int, store_fp8: bool):
    """The FlashInfer plain-row compressed cache gets [448 NoPE | 64 RoPE] rows.

    bf16 caches store the latent verbatim with the RoPE tail rotated; per-tensor
    fp8 caches scale the bf16-rounded row by 1/fp8_scale and clamp to e4m3.
    Non-boundary positions, negative slots and untouched rows must keep their
    prior contents.
    """
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )

    torch.manual_seed(3)
    device = "cuda"
    num_tokens = 9
    cache_block = 4
    positions = torch.arange(5, 5 + num_tokens, dtype=torch.int64, device=device)
    cache_slots = torch.randperm(3 * cache_block, device=device)[:num_tokens]
    cache_slots[2] = -1
    latent = torch.randn(num_tokens, 512, device=device).to(torch.bfloat16)
    angles = torch.randn(32, 32, device=device)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    dtype = torch.float8_e4m3fn if store_fp8 else torch.bfloat16
    # Pad the page stride so the kernel must honour strides, not shape.
    cache_backing = torch.full((3, (cache_block + 1) * 512), 3.0, device=device)
    cache_backing = cache_backing.to(dtype)
    cache = cache_backing.as_strided(
        (3, cache_block, 512), ((cache_block + 1) * 512, 512, 1)
    )
    fp8_scale = torch.tensor([0.5], dtype=torch.float32, device=device)
    expected = cache_backing.clone().float()

    rope_quant_insert(
        latent,
        positions,
        cos_sin,
        cache,
        cache_slots,
        compress_ratio,
        fp8_scale=fp8_scale if store_fp8 else None,
    )

    for t in range(num_tokens):
        pos = positions[t].item()
        slot = cache_slots[t].item()
        if slot < 0 or (pos + 1) % compress_ratio:
            continue
        c, s = cos_sin[pos // compress_ratio * compress_ratio].chunk(2)
        rope_input = latent[t, 448:].float()
        rotated = torch.stack(
            (
                rope_input[0::2] * c - rope_input[1::2] * s,
                rope_input[1::2] * c + rope_input[0::2] * s,
            ),
            dim=-1,
        ).flatten()
        row = torch.cat((latent[t, :448], rotated.to(torch.bfloat16))).float()
        if store_fp8:
            row = (row * (1.0 / fp8_scale)).clamp(-448.0, 448.0)
            row = row.to(torch.float8_e4m3fn).float()
        page, idx = divmod(slot, cache_block)
        expected[page, idx * 512 : (idx + 1) * 512] = row

    actual = cache_backing.float()
    if store_fp8:
        # One e4m3 ulp of slack for FMA-vs-separate rounding in the RoPE tail.
        torch.testing.assert_close(actual, expected, rtol=0.13, atol=1e-2)
    else:
        nope = torch.arange(512, device=device) < 448
        nope = nope.repeat(cache_block + 1)
        torch.testing.assert_close(actual[:, nope], expected[:, nope], rtol=0, atol=0)
        torch.testing.assert_close(
            actual[:, ~nope], expected[:, ~nope], rtol=0.008, atol=1e-6
        )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
def test_v41_compressor_metadata_maps_tokens_to_their_ring():
    """The ring group's generic slot mapping is disabled (all PAD), so the
    builder must map every real token to `ring_block * capacity + pos %
    capacity`. Padding tokens and requests on the null block (block 0, as in
    dummy batches) must stay at PAD."""
    from unittest.mock import MagicMock

    from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import AttentionSpec

    capacity = 8
    vllm_config = MagicMock()
    vllm_config.scheduler_config.max_num_batched_tokens = 16
    vllm_config.parallel_config.prefill_context_parallel_size = 1
    spec = AttentionSpec(
        block_size=capacity,
        num_kv_heads=1,
        head_size=1024,
        head_size_v=0,
        dtype=torch.float32,
    )
    device = torch.device("cuda")
    builder = CompressorMetadataBuilder(spec, ["state"], vllm_config, device)

    # Three requests: 3 tokens at positions 13..15 on ring block 5, 2 tokens
    # at positions 7..8 on ring block 2, then 2 tokens on the null block;
    # three padding tokens.
    query_start_loc = torch.tensor([0, 3, 5, 7], dtype=torch.int32, device=device)
    positions = torch.tensor([13, 14, 15, 7, 8, 0, 1, 0, 0, 0], device=device)
    block_table = torch.tensor([[5], [2], [0]], dtype=torch.int32, device=device)
    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([16, 9, 2], dtype=torch.int32, device=device),
        num_reqs=3,
        num_actual_tokens=7,
        max_query_len=3,
        max_seq_len=16,
        block_table_tensor=block_table,
        slot_mapping=torch.full((10,), -1, dtype=torch.int64, device=device),
        positions=positions,
    )
    metadata = builder.build(0, common)

    ring = [5 * 8 + 5, 5 * 8 + 6, 5 * 8 + 7, 2 * 8 + 7, 2 * 8 + 0]
    assert metadata.slot_mapping.tolist() == ring + [-1] * 5
    assert metadata.query_start_loc is query_start_loc
    assert metadata.token_to_req_indices.tolist() == [0, 0, 0, 1, 1, 2, 2]


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_v41_compressor_inserts_main_cache_in_compression_launch(compress_ratio):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.compressor import (
        CompressorMetadata,
        DeepseekCompressor,
    )

    torch.manual_seed(0)
    device = "cuda"
    capacity = 8
    lengths, starts = (7, 7, 33, 0, 1, 7), (4095, 4096, 0, 9, 71, 1001)
    num_reqs, actual = len(lengths), sum(lengths)
    cache_block = 256 // compress_ratio
    positions = torch.zeros(actual + 3, dtype=torch.int64)
    req_ids = torch.zeros(actual + 3, dtype=torch.int32)
    ring_slots = torch.full_like(positions, -1)
    cache_slots = torch.full_like(positions, -1)
    cursor = 0
    for req, (start, length) in enumerate(zip(starts, lengths)):
        pos = torch.arange(start, start + length)
        rows = slice(cursor, cursor + length)
        positions[rows] = pos
        req_ids[rows] = req
        ring_slots[rows] = (req + 1) * capacity + pos % capacity
        slots = 2 * req * cache_block + pos // compress_ratio - start // compress_ratio
        closing = (pos + 1) % compress_ratio == 0
        cache_slots[rows] = torch.where(closing & (req != 1), slots, -1)
        cursor += length
    positions, req_ids, ring_slots, cache_slots = (
        x.to(device) for x in (positions, req_ids, ring_slots, cache_slots)
    )
    main_slots = cache_slots[: actual - 4]
    query_start_loc = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32
    ).to(device)
    raw = torch.randn(actual + 3, 512 * compress_ratio, device=device)
    raw[16:44:9, 100] = torch.tensor([float("nan"), float("inf"), -float("inf"), 3e38])
    norm = torch.randn(512, dtype=torch.bfloat16, device=device)
    angles = torch.randn(max(starts) + max(lengths), 32, device=device) * 3
    rotary = SimpleNamespace(cos_sin_cache=torch.cat((angles.cos(), angles.sin()), -1))
    cache_stride = math.ceil(cache_block * 584 / 576) * 576
    state = torch.randn(num_reqs + 1, capacity, 1024, device=device)
    cache = torch.randint(
        256, (2 * num_reqs, cache_stride), dtype=torch.uint8, device=device
    )
    metadata = {
        "k_cache": SimpleNamespace(slot_mapping=main_slots, pcp_partitioned=False),
        "state": CompressorMetadata(
            slot_mapping=ring_slots,
            query_start_loc=query_start_loc,
            token_to_req_indices=req_ids,
        ),
    }

    def make_compressor(state_cache, kv_cache):
        return SimpleNamespace(
            akr=None,
            compress_ratio=compress_ratio,
            head_dim=512,
            rms_norm_eps=1e-6,
            norm=SimpleNamespace(weight=norm),
            pcp_size=1,
            k_cache_prefix="k_cache",
            state_cache=SimpleNamespace(prefix="state", kv_cache=state_cache)
            if compress_ratio == 2
            else None,
            _static_forward_context={
                "k_cache": SimpleNamespace(
                    kv_cache=kv_cache.as_strided(
                        (2 * num_reqs, cache_block, 584), (cache_stride, 584, 1)
                    )
                )
            },
        )

    separate = (state.clone(), cache.clone())
    fused = (state.clone(), cache.clone())
    with override_forward_context(ForwardContext({}, metadata, {})):
        reference = make_compressor(*separate)
        expected = DeepseekCompressor.forward(reference, raw, positions)
        DeepseekCompressor.insert_cache(reference, expected, positions, rotary)
        latent = DeepseekCompressor.forward(
            make_compressor(*fused), raw, positions, rotary
        )
    assert latent is not None and expected is not None

    slot_mapping = ring_slots if compress_ratio == 2 else main_slots
    written = (slot_mapping >= 0) & (
        (positions[: slot_mapping.numel()] + 1) % compress_ratio == 0
    )
    assert not torch.equal(separate[1], cache)
    assert torch.equal(fused[1], separate[1])
    assert torch.equal(fused[0].view(torch.uint8), separate[0].view(torch.uint8))
    assert torch.equal(
        latent[: written.numel()][written].view(torch.uint8),
        expected[: written.numel()][written].view(torch.uint8),
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_v41_compressor_plain_row_cache_keeps_insert_cache(compress_ratio, cache_dtype):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.compressor import (
        CompressorMetadata,
        DeepseekCompressor,
    )

    torch.manual_seed(0)
    device = "cuda"
    num_tokens = 9
    positions = torch.arange(3, 3 + num_tokens, device=device)
    main_slots = torch.where(
        (positions + 1) % compress_ratio == 0, positions // compress_ratio, -1
    )
    main_cache = torch.zeros(1, 128, 512, dtype=cache_dtype, device=device)
    calls = []
    compressor = SimpleNamespace(
        akr=None,
        compress_ratio=compress_ratio,
        head_dim=512,
        rms_norm_eps=1e-6,
        norm=SimpleNamespace(
            weight=torch.ones(512, dtype=torch.bfloat16, device=device)
        ),
        pcp_size=1,
        k_cache_prefix="k_cache",
        state_cache=SimpleNamespace(
            prefix="state", kv_cache=torch.randn(2, 8, 1024, device=device)
        )
        if compress_ratio == 2
        else None,
        _static_forward_context={"k_cache": SimpleNamespace(kv_cache=main_cache)},
        insert_cache=lambda *args: calls.append(args),
    )
    metadata = {
        "k_cache": SimpleNamespace(slot_mapping=main_slots, pcp_partitioned=False),
        "state": CompressorMetadata(
            slot_mapping=8 + positions % 8,
            query_start_loc=torch.tensor(
                [0, num_tokens], dtype=torch.int32, device=device
            ),
            token_to_req_indices=torch.zeros(
                num_tokens, dtype=torch.int32, device=device
            ),
        ),
    }
    rotary = SimpleNamespace(cos_sin_cache=torch.randn(64, 64, device=device))
    raw = torch.randn(num_tokens, 512 * compress_ratio, device=device)
    with override_forward_context(ForwardContext({}, metadata, {})):
        latent = DeepseekCompressor.forward(compressor, raw, positions, rotary)

    assert len(calls) == 1
    assert calls[0][0] is latent
    assert calls[0][1] is positions
    assert calls[0][2] is rotary
    assert not main_cache.view(torch.uint8).any()


def _make_v41_test_compressor(compress_ratio: int, device: str, with_caches: bool):
    from transformers import DeepseekV3Config

    from tests.config_utils import create_test_vllm_config
    from tests.single_rank_group import SingleRankGroup, override_parallel_groups
    from vllm.config import DeviceConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.models.deepseek_v41.attention import DeepseekV4IndexerCache
    from vllm.models.deepseek_v41.compressor import DeepseekCompressor

    hf_config = DeepseekV3Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        qk_rope_head_dim=64,
        rms_norm_eps=1e-6,
    )
    vllm_config = create_test_vllm_config(
        hf_config,
        model_config_kwargs={"dtype": torch.bfloat16},
        device_config=DeviceConfig(device=device),
    )
    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(vllm_config),
    ):
        main_cache_layer = (
            DeepseekV4IndexerCache(
                head_dim=584,
                dtype=torch.uint8,
                prefix="attn",
                cache_config=vllm_config.cache_config,
                compress_ratio=compress_ratio,
            )
            if with_caches
            else None
        )
        rotary = (
            RotaryEmbedding(
                head_size=512,
                rotary_dim=64,
                max_position_embeddings=64,
                base=10000,
                is_neox_style=False,
                dtype=torch.float32,
            ).to(device)
            if with_caches
            else None
        )
        compressor = DeepseekCompressor(
            vllm_config,
            compress_ratio=compress_ratio,
            hidden_size=256,
            head_dim=512,
            prefix="attn.compressor",
            k_cache_prefix="attn",
        ).to(device)
    return vllm_config, compressor, main_cache_layer, rotary


@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_v41_compressor_zero_initializes_unmapped_latent_rows(compress_ratio: int):
    """Unwritten rows of `DeepseekCompressor.forward` must be deterministic zeros,
    not recycled `int32(-1)` (`-NaN` in BF16) allocator bytes."""
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.compressor import CompressorMetadata
    from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata

    torch.manual_seed(0)
    device = "cuda" if current_platform.is_cuda_alike() else "cpu"
    _, compressor, _, _ = _make_v41_test_compressor(compress_ratio, device, False)

    empty_i64 = torch.empty(0, dtype=torch.int64, device=device)
    empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
    query_start_loc = torch.zeros(1, dtype=torch.int32, device=device)
    if compressor.state_cache is not None:
        compressor.state_cache.bind_kv_cache(
            torch.zeros(
                (2, 1, compressor.state_cache.block_size, 1024),
                dtype=torch.float32,
                device=device,
            )
        )
    metadata: dict[str, object] = {
        "attn": DeepseekV4FlashMLAMetadata(
            num_reqs=0,
            max_query_len=0,
            max_seq_len=0,
            num_actual_tokens=0,
            query_start_loc=query_start_loc,
            slot_mapping=empty_i64,
            block_table=torch.zeros((0, 1), dtype=torch.int32, device=device),
            req_id_per_token=empty_i32,
            block_size=64,
            topk_tokens=64,
        ),
    }
    if compressor.state_cache is not None:
        metadata[compressor.state_cache.prefix] = CompressorMetadata(
            slot_mapping=empty_i64,
            query_start_loc=query_start_loc,
            token_to_req_indices=empty_i32,
        )

    num_tokens = 4
    kv_score = torch.randn(
        num_tokens, 512 * compress_ratio, dtype=torch.float32, device=device
    )
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    wk = torch.randn(128, 512, dtype=torch.bfloat16, device=device)

    # Seed the allocator free list with int32(-1) (0xFFFFFFFF -> BF16 -NaN).
    poison = [
        torch.empty(num_tokens, 512, dtype=torch.bfloat16, device=device)
        for _ in range(64)
    ]
    for buf in poison:
        buf.view(torch.int32).fill_(-1)
    del poison

    with override_forward_context(ForwardContext({}, metadata, {})):
        latent = compressor(kv_score, positions)

    assert latent is not None
    assert torch.isfinite(latent).all()
    assert torch.equal(latent, torch.zeros_like(latent))
    k_pre = torch.nn.functional.linear(latent, wk)
    assert torch.isfinite(k_pre).all()
    assert torch.equal(k_pre, torch.zeros_like(k_pre))


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("use_graph", [False, True])
def test_v41_compressor_null_block_latent_and_cache_writes_are_finite(
    compress_ratio: int, use_graph: bool
):
    """Requests on null block 0 (`state_slot == -1`), open-group tokens, and
    padded rows must produce zero latents and never inject NaNs into `wk` or
    downstream compressed/indexer KV cache inserts."""
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.common.ops.indexer_k_store import (
        indexer_k_norm_rope_store,
    )
    from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder
    from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata
    from vllm.v1.attention.backend import CommonAttentionMetadata

    torch.manual_seed(0)
    device = "cuda"
    vllm_config, compressor, main_cache_layer, rotary = _make_v41_test_compressor(
        compress_ratio, device, True
    )
    assert main_cache_layer is not None and rotary is not None

    cache_block = 64
    main_cache = torch.zeros((2, 1, cache_block, 584), dtype=torch.uint8, device=device)
    main_cache_layer.bind_kv_cache(main_cache)
    index_cache = torch.zeros(
        (2, 1, cache_block, 132), dtype=torch.uint8, device=device
    )

    # Request 0: 4 tokens on null block 0 (warmup redirect_writes_to_null_block).
    # Request 1: 2 tokens on physical block 1 (pos 0 open for CR2, pos 1 closed).
    # Trailing 2 tokens: unmapped batch padding (num_actual_tokens=6 < 8).
    num_actual, num_tokens = 6, 8
    query_start_loc = torch.tensor([0, 4, 6], dtype=torch.int32, device=device)
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 0, 0], dtype=torch.int64, device=device)
    req_ids = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int32, device=device)
    block_table = torch.tensor([[0], [1]], dtype=torch.int32, device=device)

    if compress_ratio == 2:
        # Null-block warmup maps compressed/indexer slots into block 0 while
        # _ring_slot_mapping_kernel sets state_slot = -1 for block 0.
        main_slots = torch.tensor([-1, 0, -1, 1, -1, cache_block], device=device)
    else:
        main_slots = torch.tensor(
            [-1, -1, -1, -1, cache_block, cache_block + 1], device=device
        )
    index_slots = torch.tensor(
        [-1, 0, -1, 1, -1, cache_block]
        if compress_ratio == 2
        else [0, 1, 2, 3, cache_block, cache_block + 1],
        dtype=torch.int64,
        device=device,
    )

    metadata: dict[str, object] = {
        "attn": DeepseekV4FlashMLAMetadata(
            num_reqs=2,
            max_query_len=4,
            max_seq_len=4,
            num_actual_tokens=num_actual,
            query_start_loc=query_start_loc,
            slot_mapping=main_slots,
            block_table=block_table,
            req_id_per_token=req_ids,
            block_size=cache_block,
            topk_tokens=64,
        ),
    }
    if compressor.state_cache is not None:
        capacity = compressor.state_cache.block_size
        compressor.state_cache.bind_kv_cache(
            torch.zeros((3, 1, capacity, 1024), dtype=torch.float32, device=device)
        )
        spec = compressor.state_cache.get_kv_cache_config(vllm_config).spec
        builder = CompressorMetadataBuilder(
            spec, [compressor.state_cache.prefix], vllm_config, torch.device(device)
        )
        common = CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc.cpu(),
            seq_lens=torch.tensor([4, 2], dtype=torch.int32, device=device),
            num_reqs=2,
            num_actual_tokens=num_actual,
            max_query_len=4,
            max_seq_len=4,
            block_table_tensor=block_table,
            slot_mapping=torch.full(
                (num_tokens,), -1, dtype=torch.int64, device=device
            ),
            positions=positions,
        )
        state_meta = builder.build(0, common)
        assert state_meta.slot_mapping[:4].tolist() == [-1, -1, -1, -1]
        assert state_meta.slot_mapping[6:].tolist() == [-1, -1]
        metadata[compressor.state_cache.prefix] = state_meta

    kv_score = torch.randn(
        num_tokens, 512 * compress_ratio, dtype=torch.float32, device=device
    )
    wk = torch.randn(128, 512, dtype=torch.bfloat16, device=device)
    k_norm_weight = torch.ones(128, dtype=torch.bfloat16, device=device)
    latent_out = torch.empty(num_tokens, 512, dtype=torch.bfloat16, device=device)
    k_pre_out = torch.empty(num_tokens, 128, dtype=torch.bfloat16, device=device)
    context = ForwardContext({}, metadata, {})

    def step():
        poison = torch.empty(num_tokens, 512, dtype=torch.bfloat16, device=device)
        poison.view(torch.int32).fill_(-1)
        del poison
        with override_forward_context(context):
            latent = compressor(kv_score, positions)
            assert latent is not None
            compressor.insert_cache(latent, positions, rotary)
        latent_out.copy_(latent)
        k_pre = torch.nn.functional.linear(latent, wk)
        k_pre_out.copy_(k_pre)
        indexer_k_norm_rope_store(
            k_pre,
            positions,
            rotary.cos_sin_cache,
            k_norm_weight,
            1e-6,
            index_cache.squeeze(1),
            index_slots,
            compress_ratio,
            use_fp4_cache=False,
        )

    step()
    graph = None
    if use_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()

    for _ in range(2):
        kv_score.normal_()
        main_cache.zero_()
        index_cache.zero_()
        if graph is None:
            step()
        else:
            graph.replay()

        assert torch.isfinite(latent_out).all()
        assert torch.isfinite(k_pre_out).all()
        valid_rows = [5] if compress_ratio == 2 else [4, 5]
        unwritten = [t for t in range(num_tokens) if t not in valid_rows]
        assert torch.equal(
            latent_out[unwritten], torch.zeros_like(latent_out[unwritten])
        )
        assert torch.equal(k_pre_out[unwritten], torch.zeros_like(k_pre_out[unwritten]))

        if compress_ratio == 2:
            group = kv_score[4:6]
            pooled = (group[:, :512] * group[:, 512:].softmax(0)).sum(0)
        else:
            pooled = kv_score[5]
        expected = (
            pooled
            * torch.rsqrt(pooled.square().mean() + 1e-6)
            * compressor.norm.weight.float()
        ).to(torch.bfloat16)
        torch.testing.assert_close(latent_out[5], expected, rtol=4e-3, atol=1e-6)

        # Null block 0 receives finite zero records (never NaN) in both caches.
        main_page = main_cache[0, 0].view(-1)
        for row in range(2):
            null_rope = main_page[row * 576 + 448 : (row + 1) * 576].view(
                torch.bfloat16
            )
            assert torch.isfinite(null_rope).all()
            assert torch.equal(null_rope, torch.zeros_like(null_rope))
        if compress_ratio == 2:
            assert (
                main_page[cache_block * 576 : cache_block * 576 + 7].tolist()
                == [105] * 7
            )
        index_page = index_cache[0, 0].view(-1)
        assert not index_page[: cache_block * 128].any()
        assert index_page[cache_block * 128 : cache_block * 128 + 8].any()
        assert index_cache[1, 0].any()


def test_v41_pcp_compressor_latent_is_gathered_for_cache_writes(monkeypatch):
    """PCP compresses locally and publishes the gathered latent to both caches."""
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41 import attention as attention_module
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    local_latent = torch.arange(8, dtype=torch.float32).view(2, 4)
    cache_positions = torch.tensor([0, 1, 10, 11])
    observed = {}

    class Compressor:
        def __call__(self, kv_score, positions):
            return local_latent

        def insert_cache(self, latent, positions, rotary_emb):
            observed["insert"] = (latent, positions)

    def prepare_indexer(qr, latent, weights, positions, rotary, qr_scale, **kwargs):
        observed["indexer"] = (latent, kwargs)
        return None, None, None

    monkeypatch.setattr(
        attention_module,
        "get_pcp_group",
        lambda: SimpleNamespace(
            all_gather=lambda tensor, dim: torch.cat((tensor, tensor + 10), dim=dim)
        ),
    )
    metadata = {
        "swa": SimpleNamespace(cache_positions=cache_positions, pcp_partitioned=True)
    }
    attention = SimpleNamespace(
        use_pcp=True,
        compressor=Compressor(),
        indexer=prepare_indexer,
        aux_stream_list=None,
        ln_events=[None, None],
        swa_cache_layer=SimpleNamespace(prefix="swa"),
        rotary_emb=SimpleNamespace(),
        indexer_rotary_emb=SimpleNamespace(),
        n_local_heads=1,
        head_dim=4,
        _wq_b_proj=lambda qr, scale: qr,
        _fused_qnorm_rope_kv_insert=lambda q, kv, pos, meta: q,
        _sparse_indexer_and_attn=lambda *args: None,
    )
    rows = torch.zeros(2, 4)
    positions = torch.arange(2)
    with override_forward_context(ForwardContext({}, metadata, {})):
        DeepseekV4Attention._prepare_and_attn(
            attention, rows, rows, rows, None, rows, rows, positions, rows
        )

    expected_global = torch.cat((local_latent, local_latent + 10))
    insert_latent, insert_positions = observed["insert"]
    torch.testing.assert_close(insert_latent, expected_global)
    torch.testing.assert_close(insert_positions, cache_positions)
    indexer_latent, indexer_kwargs = observed["indexer"]
    torch.testing.assert_close(indexer_latent, local_latent)
    torch.testing.assert_close(indexer_kwargs["cache_latent"], expected_global)
    torch.testing.assert_close(indexer_kwargs["cache_positions"], cache_positions)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA stream coverage")
@pytest.mark.parametrize(
    "use_aux,use_graph", [(False, False), (True, False), (True, True)]
)
@torch.inference_mode()
def test_v41_attention_joins_cache_writes_before_consumption(use_aux, use_graph):
    """Both reused-event joins must publish this forward's states and cache rows."""
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.attention import (
        DeepseekV4Attention,
        DeepseekV4Indexer,
    )
    from vllm.models.deepseek_v41.compressor import (
        CompressorMetadata,
        DeepseekCompressor,
    )

    torch.manual_seed(43)
    raw = torch.randn(19, 1024, device="cuda")
    q = torch.zeros(19, 512, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(7, 26, device="cuda")
    state_slots = positions.clone()
    state_slots[-2:] = -1
    cache_slots = torch.where(state_slots >= 0, positions // 2, -1)
    state = torch.empty(4, 8, 1024, device="cuda")
    main = torch.empty(1, 128, 584, dtype=torch.uint8, device="cuda")
    index = torch.empty(1, 128, 132, dtype=torch.uint8, device="cuda")
    caches = (state, main, index)
    observed = tuple(torch.empty_like(cache) for cache in caches)
    rotary = SimpleNamespace(cos_sin_cache=torch.randn(32, 64, device="cuda"))
    metadata = {
        "state": CompressorMetadata(
            slot_mapping=state_slots,
            query_start_loc=torch.tensor([0, 19], dtype=torch.int32, device="cuda"),
            token_to_req_indices=torch.zeros(19, dtype=torch.int32, device="cuda"),
        ),
        "main": SimpleNamespace(slot_mapping=cache_slots, pcp_partitioned=False),
        "index": SimpleNamespace(slot_mapping=cache_slots),
    }
    context = ForwardContext({}, metadata, {})
    compressor = DeepseekCompressor.__new__(DeepseekCompressor)
    torch.nn.Module.__init__(compressor)
    compressor.pcp_size = 1
    compressor.head_dim, compressor.rope_head_dim, compressor.compress_ratio = (
        512,
        64,
        2,
    )
    compressor.rms_norm_eps = 1e-20
    compressor.norm = SimpleNamespace(
        weight=torch.ones(512, dtype=torch.bfloat16, device="cuda")
    )
    compressor.state_cache = SimpleNamespace(prefix="state", kv_cache=state)
    compressor.k_cache_prefix = "main"
    compressor._static_forward_context = {"main": SimpleNamespace(kv_cache=main)}
    indexer_weight = torch.randn(128, 512, dtype=torch.bfloat16, device="cuda")
    indexer = SimpleNamespace(
        owns_k=True,
        wk=lambda latent: (torch.nn.functional.linear(latent, indexer_weight), None),
        k_norm=SimpleNamespace(
            weight=torch.ones(128, dtype=torch.bfloat16, device="cuda"),
            variance_epsilon=1e-20,
        ),
        k_cache=SimpleNamespace(prefix="index", kv_cache=index),
        compress_ratio=2,
        use_fp4_kv=False,
    )

    def prepare_indexer(qr, latent, weights, positions, rotary, qr_scale, **kwargs):
        DeepseekV4Indexer._produce_k(indexer, latent, positions, rotary)
        return None, None, None

    def observe(*args):
        for output, cache in zip(observed, caches):
            output.copy_(cache)

    auxiliary = [torch.cuda.Stream()] if use_aux else None
    attention = SimpleNamespace(
        use_pcp=False,
        swa_cache_layer=SimpleNamespace(prefix="swa"),
        compressor=compressor,
        indexer=prepare_indexer,
        aux_stream_list=auxiliary,
        ln_events=[torch.cuda.Event(), torch.cuda.Event()],
        rotary_emb=rotary,
        indexer_rotary_emb=rotary,
        n_local_heads=1,
        head_dim=512,
        _wq_b_proj=lambda qr, scale: qr.clone(),
        _fused_qnorm_rope_kv_insert=lambda q, kv, pos, meta: q,
        _sparse_indexer_and_attn=observe,
    )

    def run():
        with override_forward_context(context):
            DeepseekV4Attention._prepare_and_attn(
                attention, q, q, q, None, raw, q, positions, q
            )

    def reset():
        state.zero_()
        main.fill_(165)
        index.fill_(165)

    reset()
    run()
    graph = None
    if use_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()

    previous = None
    for _ in range(3):
        raw.normal_()
        reset()
        attention.aux_stream_list = None
        run()
        expected = tuple(output.clone() for output in observed)
        reset()
        attention.aux_stream_list = auxiliary
        if graph is None:
            run()
        else:
            graph.replay()
        for actual, reference in zip(observed, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        if previous is not None:
            assert all(not torch.equal(a, b) for a, b in zip(expected, previous))
        previous = expected


@pytest.mark.parametrize("pcp_size", [2, 4])
@pytest.mark.parametrize("use_active_segments", [False, True])
@pytest.mark.parametrize(
    "lengths,prefilling,starts",
    [
        ([9, 1], [True, False], [1, 4]),
        ([1, 1], [False, False], [16, 3]),
        ([3, 1], [True, False], [1, 0]),
    ],
)
def test_v41_pcp_ring_links_match_request_positions(
    pcp_size, use_active_segments, lengths, prefilling, starts, monkeypatch
):
    """Cross-chunk predecessors and open ring writes must belong to the request."""
    from vllm.models.deepseek_v41 import compressor as compressor_module
    from vllm.models.deepseek_v41.compressor import (
        CompressorMetadata,
        CompressorMetadataBuilder,
    )
    from vllm.v1.worker.gpu import pcp_manager as pcp_manager_module
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    monkeypatch.setattr(
        pcp_manager_module,
        "async_tensor_h2d",
        lambda array, **kwargs: torch.from_numpy(array),
    )
    manager = PCPManager(pcp_size, 0, torch.device("cpu"), shard_decode_requests=True)
    query_start = np.array([0, *np.cumsum(lengths)], dtype=np.int32)
    segments, counts = manager._build_batch_layout(
        np.array(lengths), np.array(starts), np.array(prefilling), query_start
    )
    width = max(counts)
    capacity = 8
    blocks = [1, (1 << 20) + 2]
    max_num_segments = max(map(len, segments)) if use_active_segments else None
    num_rows = (
        max_num_segments
        if max_num_segments is not None
        else min(width, 2 * len(lengths))
    )
    metadata_by_rank = []
    positions_by_rank = []
    gathered_keys = []
    for local_segments in segments:
        positions = torch.zeros(width, dtype=torch.int64)
        slots = torch.full((width,), -1, dtype=torch.int64)
        local_query_start = [0]
        keys = [-1] * num_rows
        for row, segment in enumerate(local_segments):
            req = segment.global_batch_req_idx
            begin = starts[req] + segment.global_batch_slice.start - query_start[req]
            local = segment.rank_local_batch_slice
            positions[local] = torch.arange(begin, begin + segment.num_tokens)
            slots[local] = blocks[req] * capacity + positions[local] % capacity
            local_query_start.append(local.stop)
            keys[row] = (blocks[req] << 32) | int(positions[local.stop - 1])
        if not local_segments:
            local_query_start.append(0)
        metadata_by_rank.append(
            CompressorMetadata(
                slot_mapping=slots,
                query_start_loc=torch.tensor(local_query_start, dtype=torch.int32),
                token_to_req_indices=torch.empty(0, dtype=torch.int32),
            )
        )
        positions_by_rank.append(positions)
        gathered_keys.extend(keys)

    keys = torch.tensor(gathered_keys, dtype=torch.int64)
    contributed_keys = []

    def all_gather(tensor, dim):
        contributed_keys.append(tensor.clone())
        return keys

    monkeypatch.setattr(
        compressor_module,
        "get_pcp_group",
        lambda: SimpleNamespace(all_gather=all_gather),
    )
    builder = SimpleNamespace(
        capacity=capacity,
        tail_size=1,
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=len(lengths))
        ),
    )
    expected_rows = {
        block: max(key for key in gathered_keys if key >> 32 == block)
        for block in blocks
    }
    expected_slots = [
        block * capacity + (key & 0xFFFFFFFF) % capacity
        for block, key in expected_rows.items()
        if key % 2 == 0
    ]
    for metadata, positions in zip(metadata_by_rank, positions_by_rank):
        num_reqs = metadata.query_start_loc.numel() - 1
        CompressorMetadataBuilder._link_pcp_chunks(
            builder,
            metadata,
            num_reqs,
            positions,
            pcp_max_num_segments=max_num_segments,
        )
        assert metadata.prev_row_indices is not None
        assert metadata.gather_tokens is not None
        assert metadata.ring_write_slots is not None
        assert metadata.gather_tokens.numel() == num_rows
        for row, token in enumerate(metadata.gather_tokens.tolist()):
            key = int(contributed_keys[-1][row])
            if key >= 0:
                assert int(metadata.slot_mapping[token]) // capacity == key >> 32
                assert int(positions[token]) == key & 0xFFFFFFFF
        for start, prev in zip(
            metadata.query_start_loc[:-1].tolist(), metadata.prev_row_indices.tolist()
        ):
            position = int(positions[start])
            block = int(metadata.slot_mapping[start]) // capacity
            wanted = (block << 32) | (position - 1)
            if position % 2 == 1 and wanted in gathered_keys:
                assert prev >= 0 and gathered_keys[prev] == wanted
            else:
                assert prev == -1
        writes = metadata.ring_write_slots.tolist()
        assert sorted(slot for slot in writes if slot >= 0) == sorted(expected_slots)
        for row, slot in enumerate(writes):
            if slot >= 0:
                assert gathered_keys[row] == expected_rows[slot // capacity]
                assert (gathered_keys[row] & 0xFFFFFFFF) % capacity == slot % capacity
    torch.testing.assert_close(torch.cat(contributed_keys), keys)


def _build_pcp_ring_metadata(
    ranks, all_gather, spec, config, device, monkeypatch, max_num_segments
):
    from vllm.models.deepseek_v41 import compressor as compressor_module
    from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder

    monkeypatch.setattr(
        compressor_module,
        "get_pcp_group",
        lambda: SimpleNamespace(all_gather=all_gather),
    )
    for local in ranks:
        builder = CompressorMetadataBuilder(spec, ["ring"], config, device)
        local.metadata = builder.build(
            0, local.common, pcp_max_num_segments=max_num_segments
        )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
@pytest.mark.parametrize("pcp_size", [2, 4])
@pytest.mark.parametrize("num_speculative_tokens", [0, 5, 9])
def test_v41_pcp_compressor_preserves_pairs_and_decode_state(
    pcp_size, num_speculative_tokens, monkeypatch
):
    """Cross-rank pairs and rejection rollback preserve the reference latents."""
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41 import compressor as compressor_module
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        fused_save_compress_norm,
    )
    from vllm.models.deepseek_v41.compressor import DeepseekCompressor
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    torch.manual_seed(42)
    device = torch.device("cuda")
    norm = torch.randn(512, dtype=torch.bfloat16, device=device)
    capacity = max(8, 1 << (num_speculative_tokens + 1).bit_length())
    # Block 0 is reserved as the null block; requests use physical blocks 1/2.
    reference_state = torch.zeros(3, capacity, 1024, device=device)
    rank_states = [reference_state.clone() for _ in range(pcp_size)]
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=4),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens
        )
        if num_speculative_tokens
        else None,
    )
    spec = AttentionSpec(
        block_size=capacity,
        num_kv_heads=1,
        head_size=1024,
        head_size_v=0,
        dtype=torch.float32,
    )
    starts = np.zeros(2, dtype=np.int32)
    steps = [
        ([7, 3], [True, True]),
        ([9, 1], [True, False]),
        ([1, 1], [False, False]),
        ([1, 1], [False, False]),
    ]
    if num_speculative_tokens:
        steps[2:] = [([num_speculative_tokens + 1] * 2, [False, False])] * 4
    for step, (lengths, prefilling) in enumerate(steps):
        request_order = np.array([1, 0] if step % 2 else [0, 1])
        lengths = np.array(lengths, dtype=np.int32)
        query_start = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
        qsl = torch.from_numpy(query_start).to(device)
        positions = torch.cat(
            [
                torch.arange(starts[r], starts[r] + n, device=device)
                for r, n in zip(request_order, lengths)
            ]
        )
        req_ids = torch.repeat_interleave(
            torch.arange(2, device=device, dtype=torch.int32),
            torch.from_numpy(lengths).to(device),
        )
        physical_reqs = torch.tensor(request_order, device=device)[req_ids.long()]
        slots = (physical_reqs + 1) * capacity + positions % capacity
        raw = torch.randn(sum(lengths), 1024, device=device)
        expected = torch.empty(sum(lengths), 512, dtype=torch.bfloat16, device=device)
        fused_save_compress_norm(
            raw,
            positions,
            reference_state,
            slots,
            qsl,
            req_ids,
            norm,
            1e-20,
            2,
            expected,
        )

        ranks = []
        for rank in range(pcp_size):
            manager = PCPManager(pcp_size, rank, device, shard_decode_requests=True)
            segments, counts = manager._build_batch_layout(
                lengths, starts[request_order], np.array(prefilling), query_start
            )
            width = max(counts)
            assert manager._padded_gather_idx is not None
            local_indices = manager._padded_gather_idx[
                rank * width : (rank + 1) * width
            ]
            local_lengths = [s.num_tokens for s in segments[rank]] or [0]
            local_qsl = torch.tensor([0, *np.cumsum(local_lengths)], dtype=torch.int32)
            local_reqs = [s.global_batch_req_idx for s in segments[rank]] or [0]
            common = CommonAttentionMetadata(
                query_start_loc=local_qsl.to(device),
                query_start_loc_cpu=local_qsl,
                seq_lens=torch.zeros(len(local_reqs), dtype=torch.int32, device=device),
                num_reqs=len(local_reqs),
                num_actual_tokens=counts[rank],
                max_query_len=max(local_lengths),
                max_seq_len=int(max(starts[request_order] + lengths)),
                block_table_tensor=torch.tensor(
                    request_order[local_reqs] + 1, dtype=torch.int32, device=device
                ).unsqueeze(1),
                slot_mapping=torch.full((width * pcp_size,), -1, device=device),
                positions=positions[local_indices],
                pcp_partitioned=True,
            )
            ranks.append(
                SimpleNamespace(
                    indices=local_indices[: counts[rank]],
                    raw=raw[local_indices],
                    positions=common.positions,
                    common=common,
                )
            )

        max_num_segments = max(map(len, segments))
        # Each rank's builder contributes its last-row candidates to a gather.
        candidates: list[torch.Tensor] = []
        _build_pcp_ring_metadata(
            ranks,
            lambda t, dim, out=candidates: out.append(t.clone()) or t.repeat(pcp_size),
            spec,
            config,
            device,
            monkeypatch,
            max_num_segments,
        )
        _build_pcp_ring_metadata(
            ranks,
            lambda t, dim, out=candidates: torch.cat(out),
            spec,
            config,
            device,
            monkeypatch,
            max_num_segments,
        )
        gathered_rows = torch.cat([r.raw[r.metadata.gather_tokens] for r in ranks])
        monkeypatch.setattr(
            compressor_module,
            "get_pcp_group",
            lambda rows=gathered_rows: SimpleNamespace(all_gather=lambda t, dim: rows),
        )
        for rank, local in enumerate(ranks):
            compressor = SimpleNamespace(
                akr=None,
                pcp_size=pcp_size,
                head_dim=512,
                compress_ratio=2,
                rms_norm_eps=1e-20,
                norm=SimpleNamespace(weight=norm),
                state_cache=SimpleNamespace(prefix="ring", kv_cache=rank_states[rank]),
            )
            context = ForwardContext({}, {"ring": local.metadata}, {})
            with override_forward_context(context):
                actual = DeepseekCompressor.forward(
                    compressor, local.raw, local.positions
                )
            assert isinstance(actual, torch.Tensor)
            valid = (positions[local.indices] + 1) % 2 == 0
            torch.testing.assert_close(
                actual[: local.indices.numel()][valid],
                expected[local.indices][valid],
                rtol=0,
                atol=0,
            )
        for state in rank_states[1:]:
            torch.testing.assert_close(state, rank_states[0], rtol=0, atol=0)
        starts[request_order] += lengths
        if num_speculative_tokens and step >= 2:
            # Alternate odd/even accepted prefixes, including first-draft rejection.
            starts[request_order] -= lengths - np.array(
                [1, 2] if step % 2 == 0 else [3, 1]
            )


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    try:
        from vllm.platforms.rocm import _ON_GFX950

        return _ON_GFX950
    except Exception:
        return False


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-only dispatch")
def test_cp_gather_despecialized_kernel_is_gfx950_only(monkeypatch):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod

    class FakeKernel:
        def __init__(self):
            self.calls = []

        def __getitem__(self, grid):
            def launch(*args):
                self.calls.append((grid, args))

            return launch

    legacy_kernel = FakeKernel()
    gfx950_kernel = FakeKernel()
    monkeypatch.setattr(mod, "_cp_gather_indexer_quant_cache_kernel", legacy_kernel)
    monkeypatch.setattr(
        mod,
        "_cp_gather_indexer_quant_cache_gfx950_kernel",
        gfx950_kernel,
    )

    k_cache = torch.zeros((4, 1, 132), dtype=torch.uint8)
    k_fp8 = torch.empty((5, 128), dtype=current_platform.fp8_dtype())
    k_scale = torch.empty((5, 4), dtype=torch.uint8)
    block_table = torch.zeros((2, 7), dtype=torch.int32)
    cu_seqlen = torch.tensor([0, 2, 5], dtype=torch.int32)
    token_to_seq = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int32)
    args = (k_cache, k_fp8, k_scale, block_table, cu_seqlen, token_to_seq)

    monkeypatch.setattr(mod, "_ON_GFX950", True)
    mod.cp_gather_indexer_k_quant_cache_triton(*args)
    assert len(gfx950_kernel.calls) == 1
    assert not legacy_kernel.calls
    gfx950_grid, gfx950_args = gfx950_kernel.calls[0]
    assert gfx950_grid == (5,)
    assert len(gfx950_args) == 18
    assert gfx950_args[-3:] == (2, 7, 4)

    monkeypatch.setattr(mod, "_ON_GFX950", False)
    mod.cp_gather_indexer_k_quant_cache_triton(*args)
    assert len(legacy_kernel.calls) == 1
    legacy_grid, legacy_args = legacy_kernel.calls[0]
    assert legacy_grid == (5,)
    assert len(legacy_args) == 19
    assert legacy_args[-4:] == (5, 2, 7, 4)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-only dispatch")
@pytest.mark.parametrize("layout", ["NORMAL", "SHUFFLE"])
@torch.inference_mode()
def test_cp_gather_compiles_once_across_chunk_shapes(monkeypatch, layout):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod

    # The gfx942 kernel is plain Triton, so it also runs on gfx950.
    monkeypatch.setattr(mod, "_ON_GFX950", False)
    kernel = mod._cp_gather_indexer_quant_cache_kernel
    kernel_cache = kernel.device_caches[torch.accelerator.current_device_index()][0]
    kernel_cache.clear()

    torch.manual_seed(0)
    head_dim, block_size, num_blocks, width = 128, 64, 64, 32
    k_cache = torch.randint(
        0, 256, (num_blocks, block_size, head_dim + 4), dtype=torch.uint8
    ).cuda()
    flat = k_cache.view(num_blocks, -1)
    values = flat[:, : block_size * head_dim]
    if layout == "SHUFFLE":
        values = mod._unshuffle_indexer_k_values(values, block_size, head_dim)
    values = values.reshape(num_blocks, block_size, head_dim)
    scales = flat[:, block_size * head_dim :].reshape(num_blocks, block_size, 4)

    # (num_tokens, num_batches) covering Triton's ==1 / %16 / other int classes.
    for num_tokens, num_batches in [
        (1, 1),
        (16, 1),
        (16, 16),
        (17, 2),
        (100, 17),
        (257, 3),
    ]:
        lens = [num_tokens // num_batches] * num_batches
        lens[-1] += num_tokens - sum(lens)
        lens_t = torch.tensor(lens, device="cuda")
        cu_seqlen = torch.zeros(num_batches + 1, dtype=torch.int32, device="cuda")
        cu_seqlen[1:] = lens_t.cumsum(0)
        token_to_seq = torch.repeat_interleave(
            torch.arange(num_batches, dtype=torch.int32, device="cuda"), lens_t
        )
        block_table = torch.randint(
            0, num_blocks, (num_batches, width), dtype=torch.int32, device="cuda"
        )
        k_fp8 = torch.empty(
            num_tokens, head_dim, dtype=current_platform.fp8_dtype(), device="cuda"
        )
        k_scale = torch.empty(num_tokens, 4, dtype=torch.uint8, device="cuda")
        mod.cp_gather_indexer_k_quant_cache_triton(
            k_cache,
            k_fp8,
            k_scale,
            block_table,
            cu_seqlen,
            token_to_seq,
            cache_layout=layout,
        )

        pos = torch.cat([torch.arange(n, device="cuda") for n in lens])
        blocks = block_table[token_to_seq.long(), pos // block_size].long()
        torch.testing.assert_close(
            k_fp8.view(torch.uint8), values[blocks, pos % block_size], rtol=0, atol=0
        )
        torch.testing.assert_close(
            k_scale, scales[blocks, pos % block_size], rtol=0, atol=0
        )
        assert len(kernel_cache) == 1, f"recompiled at {num_tokens=} {num_batches=}"


@pytest.mark.parametrize(
    ("window_size", "num_speculative_tokens", "expected"),
    [(128, 5, 192), (512, 5, 576), (1024, 0, 1024)],
)
def test_get_dspark_swa_index_width(
    window_size: int, num_speculative_tokens: int, expected: int
):
    assert get_dspark_swa_index_width(window_size, num_speculative_tokens) == expected


def _ue8m0_reference(x: torch.Tensor, block_size: int, fp8_max: float):
    """PyTorch reference for UE8M0 FP8 quantization (per-block, power-of-2 scale).

    Returns (x_fp8, scales) where x_fp8 is float8_e4m3fn and scales are float32.
    """
    assert x.dim() == 1
    n = x.numel()
    n_blocks = math.ceil(n / block_size)
    x_fp8 = torch.zeros(n, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.zeros(n_blocks, dtype=torch.float32, device=x.device)

    for i in range(n_blocks):
        start = i * block_size
        end = min(start + block_size, n)
        block = x[start:end].float()
        amax = block.abs().max().clamp(min=1e-4)
        raw_scale = amax / fp8_max
        exponent = math.ceil(math.log2(raw_scale.item()))
        scale = 2.0**exponent
        scales[i] = scale
        quantized = (block / scale).clamp(-fp8_max, fp8_max)
        x_fp8[start:end] = quantized.to(torch.float8_e4m3fn)

    return x_fp8, scales


def _decode_dsv4_cache_row(
    cache: torch.Tensor, block_size: int, scrub_nan: bool
) -> torch.Tensor:
    flat = cache.flatten()
    nope = flat[:448].view(torch.float8_e4m3fn).to(torch.bfloat16)
    encoded = flat[block_size * 576 : block_size * 576 + 7]
    scales = torch.exp2(encoded.to(torch.float32) - 127.0).to(torch.bfloat16)
    nope = nope * scales.repeat_interleave(64)
    rope = flat[448:576].view(torch.bfloat16)
    decoded = torch.cat((nope, rope))
    if scrub_nan:
        decoded = torch.where(decoded == decoded, decoded, 0.0)
    return decoded


def _assert_nan_free_cache_matches_legacy_scrub(
    cache: torch.Tensor, block_size: int
) -> None:
    flat = cache.flatten()
    scale_base = block_size * 576
    scale_codes = flat[scale_base : scale_base + 8]
    assert scale_codes[0].item() == 254
    assert scale_codes[1].item() == 247
    assert scale_codes[:7].max().item() <= 254
    nope_bytes = flat[:448]
    assert not ((nope_bytes == 0x7F) | (nope_bytes == 0xFF)).any()

    rope = flat[448:576].view(torch.bfloat16)
    assert not torch.isnan(rope).any()
    assert torch.isposinf(rope[0])
    assert torch.equal(rope[1:4], torch.zeros_like(rope[1:4]))

    legacy_cache = cache.clone()
    legacy_flat = legacy_cache.flatten()
    legacy_flat[scale_base] = 255
    legacy_rope = legacy_flat[448:576].view(torch.bfloat16)
    legacy_rope[1:4] = float("nan")
    canonical = _decode_dsv4_cache_row(cache, block_size, scrub_nan=False)
    legacy = _decode_dsv4_cache_row(legacy_cache, block_size, scrub_nan=True)
    torch.testing.assert_close(canonical, legacy, rtol=0, atol=0)
    assert torch.isinf(canonical[0])
    assert torch.isposinf(canonical[64])


@pytest.mark.skipif(
    not _on_gfx950(),
    reason="NaN-free fp8_ds_mla compressed-cache contract is gfx950-only",
)
@pytest.mark.parametrize("writer", ["single_pass", "two_stage_finalizer"])
def test_gfx950_compressed_cache_canonicalizes_nonfinite(writer: str) -> None:
    head_dim = 512
    rope_dim = 64
    block_size = 4
    device = "cuda"

    positions = torch.zeros(1, dtype=torch.int64, device=device)
    slot_mapping = torch.zeros(1, dtype=torch.int64, device=device)
    rms_weight = torch.ones(head_dim, dtype=torch.bfloat16, device=device)
    rms_weight[0] = float("inf")
    rms_weight[64] = torch.finfo(torch.bfloat16).max
    rms_weight[448] = float("inf")
    rms_weight[450] = float("nan")
    cos_sin_cache = torch.zeros(1, rope_dim, dtype=torch.float32, device=device)
    cos_sin_cache[:, : rope_dim // 2] = 1.0
    cache = torch.zeros(1, block_size, 584, dtype=torch.uint8, device=device)

    state_cache = torch.zeros(1, 1, 2 * head_dim, dtype=torch.float32, device=device)
    state_cache[..., :head_dim] = 1.0
    token_to_req = torch.zeros(1, dtype=torch.int32, device=device)
    block_table = torch.zeros(1, 1, dtype=torch.int32, device=device)

    if writer == "single_pass":
        compress_norm_rope_store_triton(
            state_cache=state_cache,
            num_actual=1,
            token_to_req_indices=token_to_req,
            positions=positions,
            slot_mapping=slot_mapping,
            block_table=block_table,
            block_size=1,
            state_width=head_dim,
            cos_sin_cache=cos_sin_cache,
            kv_cache=cache,
            k_cache_metadata=SimpleNamespace(slot_mapping=slot_mapping),
            pdl_kwargs={},
            head_dim=head_dim,
            rope_head_dim=rope_dim,
            compress_ratio=1,
            overlap=False,
            use_fp4_cache=False,
            rms_norm_weight=rms_weight,
            rms_norm_eps=1e-6,
            quant_block=64,
            token_stride=576,
            scale_dim=8,
        )
    else:
        _launch_two_stage_sparse_attn_compressor(
            state_cache,
            token_to_req,
            positions,
            slot_mapping,
            block_table,
            1,
            head_dim,
            1,
            cos_sin_cache,
            cache,
            slot_mapping,
            rms_weight,
            1e-6,
            64,
            576,
            8,
            head_dim,
            rope_dim,
            1,
            torch.empty(1, head_dim, dtype=torch.float32, device=device),
        )

    _assert_nan_free_cache_matches_legacy_scrub(cache, block_size)


@pytest.mark.parametrize(
    ("starts", "query_start_loc", "expected"),
    [
        ([0], [0, 127], False),
        ([0], [0, 128], True),
        ([127], [0, 1], True),
        ([128], [0, 127], False),
        ([1, 255], [0, 1, 2], True),
        (None, [0, 1], None),
    ],
)
def test_get_c128_boundary(starts, query_start_loc, expected):
    query_start_loc_tensor = torch.tensor(query_start_loc)
    query_lens = query_start_loc_tensor[1:] - query_start_loc_tensor[:-1]
    metadata = SimpleNamespace(
        seq_lens_cpu_upper_bound=(
            None if starts is None else torch.tensor(starts) + query_lens
        ),
        query_start_loc_cpu=query_start_loc_tensor,
    )
    assert _get_c128_boundary(metadata) is expected


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@torch.inference_mode()
def test_c128_skip_is_not_baked_into_cuda_graph(monkeypatch):
    """A graph captured on a batch with no C128 boundary must still launch the
    compressor on replay; only eager steps may skip it."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v4 import compressor as compressor_mod
    from vllm.models.deepseek_v4.compressor import DeepseekCompressor
    from vllm.models.deepseek_v4.nvidia.ops import sparse_attn_compress_cutedsl

    launches = torch.zeros(1, dtype=torch.int32, device="cuda")
    monkeypatch.setattr(
        compressor_mod, "_SAVE_PARTIAL_STATES_KERNEL", lambda **kw: None
    )
    monkeypatch.setattr(
        sparse_attn_compress_cutedsl,
        "_SPARSE_ATTN_COMPRESSOR_CUTEDSL_KERNEL",
        lambda **kw: launches.add_(1),
    )

    compressor = DeepseekCompressor.__new__(DeepseekCompressor)
    torch.nn.Module.__init__(compressor)
    compressor.head_dim, compressor.rope_head_dim = 512, 64
    compressor.compress_ratio, compressor.coff, compressor.overlap = 128, 1, False
    compressor.use_fp4_cache = False
    compressor._use_two_stage_fused_compressor = False
    compressor._quant_block = 64
    compressor._token_stride = 576
    compressor._scale_dim = 8
    compressor.rms_norm_eps = 1e-6
    compressor.ape = torch.zeros(128, 512, device="cuda")
    compressor.norm = SimpleNamespace(weight=torch.ones(512, device="cuda"))
    compressor.state_cache = SimpleNamespace(
        prefix="state", kv_cache=torch.zeros(2, 8, 1024, device="cuda")
    )
    compressor.k_cache_prefix = "main"
    kv_cache = torch.zeros(1, 64, 584, dtype=torch.uint8, device="cuda")
    compressor._static_forward_context = {"main": SimpleNamespace(kv_cache=kv_cache)}

    num_tokens = 4
    slots = torch.arange(num_tokens, device="cuda")
    metadata = {
        "state": SimpleNamespace(
            slot_mapping=slots,
            block_table=torch.zeros(num_tokens, 1, dtype=torch.int32, device="cuda"),
            block_size=8,
            token_to_req_indices=torch.arange(
                num_tokens, dtype=torch.int32, device="cuda"
            ),
            c128_boundary=False,
        ),
        "main": SimpleNamespace(slot_mapping=slots),
    }
    kv_score = torch.zeros(num_tokens, 1024, device="cuda")
    positions = torch.arange(num_tokens, device="cuda")
    rotary = SimpleNamespace(cos_sin_cache=torch.zeros(1, 64, device="cuda"))
    context = ForwardContext(
        {}, metadata, {}, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE
    )

    def run():
        with override_forward_context(context):
            compressor(kv_score, positions, rotary)

    run()
    torch.accelerator.synchronize()
    assert launches.item() == 0, "eager step with no boundary should skip"

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    launches.zero_()
    graph.replay()
    torch.accelerator.synchronize()
    assert launches.item() == 1, "captured graph must not bake in the skip"


# ── Test A: DeepseekV4 Attention path ──────────────────────────────────────────────


@pytest.mark.parametrize("num_tokens", [1, 4, 8, 17])
@pytest.mark.parametrize("block_size", [16, 64])
def test_deepseek_v4_attention_quant_cache_roundtrip(num_tokens: int, block_size: int):
    """compressed_kv → quantize_and_insert_k_cache → dequantize_and_gather_k_cache
    → compare against original."""
    HEAD_DIM = 512
    NOPE_DIM = 448
    HEAD_BYTES = 584  # 448 fp8 + 128 bf16 + 8 uint8 scale
    FP8_MAX = 448.0
    QUANT_BLOCK = 64

    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    device = "cuda"

    # Random compressed_kv (simulates compressor output)
    compressed_kv = torch.randn(
        num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device
    )

    # ── Quant + insert ──────────────────────────────────────────────────
    k_cache = torch.zeros(
        num_blocks, block_size, HEAD_BYTES, dtype=torch.uint8, device=device
    )
    k_cache_2d = k_cache.view(num_blocks, -1)

    # Sequential slot mapping: token i → slot i
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)

    quantize_and_insert_k_cache(
        compressed_kv, k_cache_2d, slot_mapping, block_size=block_size
    )

    # ── Gather + dequant ────────────────────────────────────────────────
    num_reqs = 1
    max_blocks_per_seq = num_blocks
    out = torch.zeros(
        num_reqs, num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    # block_table: request 0 uses physical blocks 0, 1, ...
    block_table = torch.arange(
        max_blocks_per_seq, dtype=torch.int32, device=device
    ).unsqueeze(0)

    dequantize_and_gather_k_cache(
        out, k_cache, seq_lens, None, block_table, block_size, offset=0
    )

    recovered = out[0, :num_tokens]

    # ── NoPE portion (first 448): FP8 quantized, expect UE8M0 error ──
    nope_orig = compressed_kv[:, :NOPE_DIM].float()
    nope_recv = recovered[:, :NOPE_DIM].float()
    nope_diff = (nope_recv - nope_orig).abs()

    # Per-token check: FP8 e4m3 (3-bit mantissa) worst-case error is
    # half-ULP at the largest representable value.  At y ≈ 448 (max),
    # ULP = 2^(8-3) = 32, so error ≤ 16 * scale.
    for t in range(num_tokens):
        _, scales = _ue8m0_reference(
            compressed_kv[t, :NOPE_DIM].float(), QUANT_BLOCK, FP8_MAX
        )
        max_allowed = 16.0 * scales.max().item()
        token_diff = nope_diff[t].max().item()
        assert token_diff <= max_allowed, (
            f"Token {t} nope diff {token_diff} exceeds max_allowed "
            f"{max_allowed} (scale={scales.max().item()})"
        )

    # ── RoPE portion (last 64): stored as bf16, should be exact ─────
    rope_diff = (recovered[:, NOPE_DIM:] - compressed_kv[:, NOPE_DIM:]).abs()
    assert rope_diff.max().item() == 0.0, (
        f"RoPE portion should be exact but got max diff {rope_diff.max().item()}"
    )


# ── Test B: Fused dequant+gather K cache ────────────────────────────────────


def _dequantize_and_gather_k_cache_reference(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
) -> None:
    fp8_dim = 448
    bf16_dim = 64
    scale_dim = 8
    quant_block = 64
    token_data_size = fp8_dim + bf16_dim * 2

    for req_id in range(seq_lens.shape[0]):
        seq_len = seq_lens[req_id].item()
        gather_len = gather_lens[req_id].item() if gather_lens is not None else seq_len
        start_pos = seq_len - gather_len

        for i in range(gather_len):
            pos = start_pos + i
            pos_in_block = pos % block_size
            block_idx = block_table[req_id, pos // block_size].item()
            cache_block = k_cache[block_idx].view(-1)

            token_data_start = pos_in_block * token_data_size
            fp8_bytes = cache_block[token_data_start : token_data_start + fp8_dim]
            fp8_vals = fp8_bytes.view(torch.float8_e4m3fn).float()

            scale_start = block_size * token_data_size + pos_in_block * scale_dim
            encoded_scales = cache_block[scale_start : scale_start + scale_dim]
            scales = torch.exp2(encoded_scales[:7].float() - 127.0)
            dequant = fp8_vals * scales.repeat_interleave(quant_block)

            bf16_start = token_data_start + fp8_dim
            bf16_bytes = cache_block[bf16_start : bf16_start + bf16_dim * 2]
            bf16_tail = bf16_bytes.view(torch.bfloat16)

            out[req_id, offset + i, :fp8_dim] = dequant
            out[req_id, offset + i, fp8_dim:] = bf16_tail


@pytest.mark.parametrize(
    ("seq_lens_host", "gather_lens_host", "offset"),
    [
        ([9, 23, 7], None, 0),
        ([19, 8, 257], [6, 8, 129], 5),
    ],
)
def test_dequantize_and_gather_k_cache(
    seq_lens_host: list[int],
    gather_lens_host: list[int] | None,
    offset: int,
):
    block_size = 64
    head_dim = 512
    nope_dim = 448
    scale_dim = 8
    head_bytes = nope_dim + (head_dim - nope_dim) * 2 + scale_dim
    device = "cuda"
    num_reqs = len(seq_lens_host)
    num_tokens = sum(seq_lens_host)
    max_gather_len = max(gather_lens_host or seq_lens_host)
    max_blocks_per_seq = math.ceil(max(seq_lens_host) / block_size)
    num_blocks = sum(math.ceil(seq_len / block_size) for seq_len in seq_lens_host)

    compressed_kv = torch.randn(
        num_tokens, head_dim, dtype=torch.bfloat16, device=device
    )

    # Randomize physical pages so the test covers block-table translation.
    # Keep padded block-table entries invalid to catch accidental reads.
    physical_blocks = torch.randperm(num_blocks, device=device)
    block_table = torch.full(
        (num_reqs, max_blocks_per_seq), int(-1e6), dtype=torch.int32, device=device
    )
    start = 0
    for req_id, seq_len in enumerate(seq_lens_host):
        num_req_blocks = math.ceil(seq_len / block_size)
        req_blocks = physical_blocks[start : start + num_req_blocks]
        block_table[req_id, :num_req_blocks] = req_blocks
        start += num_req_blocks

    # Build slot_mapping for quantize_and_insert_k_cache.
    slot_mapping = torch.empty(num_tokens, dtype=torch.int64, device=device)
    start = 0
    for req_id, seq_len in enumerate(seq_lens_host):
        logical_pos = torch.arange(seq_len, dtype=torch.int64, device=device)
        block_idx = block_table[req_id, logical_pos // block_size].to(torch.int64)
        token_slots = block_idx * block_size + logical_pos % block_size
        slot_mapping[start : start + seq_len] = token_slots
        start += seq_len

    # Insert compressed K into the paged cache layout used by the gather op.
    k_cache = torch.empty(
        num_blocks, block_size, head_bytes, dtype=torch.uint8, device=device
    )
    k_cache_2d = k_cache.view(num_blocks, -1)
    quantize_and_insert_k_cache(compressed_kv, k_cache_2d, slot_mapping, block_size)

    out_shape = (num_reqs, offset + max_gather_len + 3, head_dim)
    ref_out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
    actual_out = torch.empty_like(ref_out)
    seq_lens = torch.tensor(seq_lens_host, dtype=torch.int32, device=device)
    gather_lens = (
        torch.tensor(gather_lens_host, dtype=torch.int32, device=device)
        if gather_lens_host is not None
        else None
    )

    # Compare production gather against a PyTorch reference for valid output rows.
    _dequantize_and_gather_k_cache_reference(
        ref_out, k_cache, seq_lens, gather_lens, block_table, block_size, offset
    )
    dequantize_and_gather_k_cache(
        actual_out, k_cache, seq_lens, gather_lens, block_table, block_size, offset
    )
    torch.accelerator.synchronize()

    # only check non-padded content
    for req_id, seq_len in enumerate(seq_lens_host):
        gather_len = (
            gather_lens_host[req_id] if gather_lens_host is not None else seq_len
        )
        actual = actual_out[req_id, offset : offset + gather_len]
        expected = ref_out[req_id, offset : offset + gather_len]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# ── Test C: Indexer path ────────────────────────────────────────────────────


@pytest.mark.parametrize("num_tokens", [1, 4, 8, 17])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("scale_fmt", ["ue8m0", "mxfp8"])
def test_indexer_quant_cache_roundtrip(
    num_tokens: int, block_size: int, scale_fmt: str
):
    """K → indexer_k_quant_and_cache → cp_gather_indexer_k_quant_cache
    → manual dequant → compare against original."""
    HEAD_DIM = 128
    QUANT_BLOCK_SIZE = 128
    # cache_stride = head_dim + (head_dim * 4 / quant_block_size) = 128 + 4 = 132
    CACHE_STRIDE = HEAD_DIM + HEAD_DIM * 4 // QUANT_BLOCK_SIZE

    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    device = "cuda"

    # Random K (simulates compressor output for indexer)
    k = torch.randn(num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device)

    # ── Quant + insert ──────────────────────────────────────────────────
    kv_cache = torch.zeros(
        num_blocks, block_size, CACHE_STRIDE, dtype=torch.uint8, device=device
    )
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)

    ops.indexer_k_quant_and_cache(
        k, kv_cache, slot_mapping, QUANT_BLOCK_SIZE, scale_fmt
    )

    # ── Gather ──────────────────────────────────────────────────────────
    max_blocks_per_seq = num_blocks
    block_table = torch.arange(
        max_blocks_per_seq, dtype=torch.int32, device=device
    ).unsqueeze(0)
    cu_seq_lens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)

    # dst_k: [total_seq_len, head_dim] as uint8 (raw FP8 bytes)
    dst_k = torch.zeros(num_tokens, HEAD_DIM, dtype=torch.uint8, device=device)
    # dst_scale: [total_seq_len, head_dim/quant_block*4] as uint8 (raw float32 bytes)
    num_scale_bytes = HEAD_DIM * 4 // QUANT_BLOCK_SIZE  # 4
    dst_scale = torch.zeros(
        num_tokens, num_scale_bytes, dtype=torch.uint8, device=device
    )

    ops.cp_gather_indexer_k_quant_cache(
        kv_cache, dst_k, dst_scale, block_table, cu_seq_lens
    )

    # ── Manual dequant ──────────────────────────────────────────────────
    k_fp8 = dst_k.view(torch.float8_e4m3fn).float()  # [num_tokens, 128]
    if scale_fmt == "mxfp8":
        # One UE8M0 byte per 32 elements, all equal to the token's scale.
        assert (dst_scale == dst_scale[:, :1]).all()
        scale = (dst_scale[:, :1].to(torch.int32) << 23).view(torch.float32)
    else:
        scale = dst_scale.view(torch.float32)  # [num_tokens, 1]
    k_recovered = k_fp8 * scale  # [num_tokens, 128]

    # ── Compare ─────────────────────────────────────────────────────────
    diff = (k_recovered - k.float()).abs()
    k_abs = k.float().abs()

    for t in range(num_tokens):
        amax = k_abs[t].max().clamp(min=1e-4).item()
        # UE8M0: scale = 2^ceil(log2(amax / 448))
        exponent = math.ceil(math.log2(amax / 448.0))
        ue8m0_scale = 2.0**exponent
        # FP8 e4m3 (3-bit mantissa): worst-case error = 16 * scale
        max_allowed = 16.0 * ue8m0_scale
        token_diff = diff[t].max().item()
        assert token_diff <= max_allowed, (
            f"Token {t} diff {token_diff} exceeds max_allowed "
            f"{max_allowed} (scale={ue8m0_scale})"
        )


def test_indexer_gather_accepts_upper_bound_output():
    """Gather only exact cu_seq_lens even when dst is over-allocated."""
    head_dim = 128
    quant_block_size = 128
    cache_stride = head_dim + head_dim * 4 // quant_block_size
    valid_tokens = 9
    upper_bound_tokens = 13
    block_size = 16
    num_seqs = 3
    num_blocks = num_seqs
    sentinel = 123
    device = "cuda"

    k = torch.randn(valid_tokens, head_dim, dtype=torch.bfloat16, device=device)
    kv_cache = torch.zeros(
        num_blocks, block_size, cache_stride, dtype=torch.uint8, device=device
    )
    slot_mapping = torch.tensor(
        [0, 1, 2, 16, 17, 18, 32, 33, 34], dtype=torch.int64, device=device
    )
    ops.indexer_k_quant_and_cache(k, kv_cache, slot_mapping, quant_block_size, "ue8m0")

    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(
        1
    )
    cu_seq_lens = torch.tensor([0, 3, 6, 9], dtype=torch.int32, device=device)
    dst_k = torch.full(
        (upper_bound_tokens, head_dim), sentinel, dtype=torch.uint8, device=device
    )
    num_scale_bytes = head_dim * 4 // quant_block_size
    dst_scale = torch.full(
        (upper_bound_tokens, num_scale_bytes),
        sentinel,
        dtype=torch.uint8,
        device=device,
    )

    ops.cp_gather_indexer_k_quant_cache(
        kv_cache, dst_k, dst_scale, block_table, cu_seq_lens
    )

    if current_platform.is_rocm():
        triton_kv_cache = torch.zeros_like(kv_cache)
        indexer_k_quant_and_cache_triton(
            k,
            triton_kv_cache,
            slot_mapping,
            quant_block_size,
            "ue8m0",
        )
        triton_dst_k = torch.full_like(dst_k, sentinel)
        triton_dst_scale = torch.full_like(dst_scale, sentinel)
        token_to_seq = torch.cat(
            (
                torch.repeat_interleave(
                    torch.arange(num_seqs, dtype=torch.int32, device=device), 3
                ),
                torch.full(
                    (upper_bound_tokens - valid_tokens,),
                    -1,
                    dtype=torch.int32,
                    device=device,
                ),
            )
        )
        cp_gather_indexer_k_quant_cache_triton(
            triton_kv_cache,
            triton_dst_k.view(current_platform.fp8_dtype()),
            triton_dst_scale,
            block_table,
            cu_seq_lens,
            token_to_seq,
        )
    torch.accelerator.synchronize()

    if current_platform.is_rocm():
        triton_recovered = triton_dst_k[:valid_tokens].view(
            current_platform.fp8_dtype()
        ).float() * triton_dst_scale[:valid_tokens].view(torch.float32)
        triton_error = (triton_recovered - k.float()).abs().amax(dim=1)
        max_triton_error = (
            16.0 * triton_dst_scale[:valid_tokens].view(torch.float32).flatten()
        )
        assert torch.all(triton_error <= max_triton_error)
        assert torch.all(triton_dst_k[valid_tokens:] == sentinel)
        assert torch.all(triton_dst_scale[valid_tokens:] == sentinel)
    k_recovered = dst_k[:valid_tokens].view(torch.float8_e4m3fn).float() * dst_scale[
        :valid_tokens
    ].view(torch.float32)
    diff = (k_recovered - k.float()).abs()
    max_allowed = (16.0 * dst_scale[:valid_tokens].view(torch.float32).max()).item()
    assert diff.max().item() <= max_allowed
    assert torch.all(dst_k[valid_tokens:] == sentinel)
    assert torch.all(dst_scale[valid_tokens:] == sentinel)


# ── Test D: DeepseekV4 attention with values at different magnitudes ───────────


def test_deepseek_v4_quant_magnitude_range():
    """Test that quantization handles a range of magnitudes correctly."""
    HEAD_DIM = 512
    NOPE_DIM = 448
    HEAD_BYTES = 584
    block_size = 16
    num_tokens = 4
    num_blocks = 2
    device = "cuda"

    # Create inputs with varying magnitudes: small, medium, large
    compressed_kv = torch.zeros(
        num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    compressed_kv[0] = 0.001  # very small
    compressed_kv[1] = 1.0  # unit scale
    compressed_kv[2] = 100.0  # large
    compressed_kv[3] = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)

    k_cache = torch.zeros(
        num_blocks, block_size, HEAD_BYTES, dtype=torch.uint8, device=device
    )
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)

    quantize_and_insert_k_cache(
        compressed_kv, k_cache.view(num_blocks, -1), slot_mapping, block_size
    )

    out = torch.zeros(1, num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device)
    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(
        0
    )

    dequantize_and_gather_k_cache(
        out, k_cache, seq_lens, None, block_table, block_size, offset=0
    )

    recovered = out[0, :num_tokens]

    # RoPE portion must be exact
    rope_diff = (recovered[:, NOPE_DIM:] - compressed_kv[:, NOPE_DIM:]).abs().max()
    assert rope_diff.item() == 0.0, f"RoPE diff {rope_diff.item()}"

    # NoPE: relative error should be reasonable
    for t in range(num_tokens):
        orig = compressed_kv[t, :NOPE_DIM].float()
        recv = recovered[t, :NOPE_DIM].float()
        abs_diff = (recv - orig).abs().max().item()
        magnitude = orig.abs().max().item()
        if magnitude > 0.01:
            rel_err = abs_diff / magnitude
            assert rel_err < 0.15, (
                f"Token {t}: rel_err={rel_err:.4f}, abs_diff={abs_diff:.6f}, "
                f"magnitude={magnitude:.4f}"
            )


# ── Test E: Indexer fused K-cache insert (Triton kernels) ────────────────────
#
# Both kernels share the same Triton signature; use_fp4 selects between them.
# Full pipeline: state-cache gather → softmax-weighted compress → RMSNorm →
#   GPT-J RoPE → quant (MXFP4 or FP8) → paged cache insert.


def _reference_kv_compress_norm_rope(
    state_cache: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    rms_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    compress_ratio: int = 1,
    overlap: int = 0,
    use_fp4: bool = False,
    rms_eps: float = 1e-6,
    fp8_max: float = 448.0,
    return_full_cache: bool = False,
):
    """Compress → RMSNorm → GPT-J RoPE → quantize.

    Gathers (1+overlap)*compress_ratio state entries per output token, applies
    per-element softmax over the scores, and computes the weighted kv sum.
    Returns (quantized_values, scale) matching the kernel's output layout.
    """
    device = state_cache.device
    head_dim = rms_weight.shape[0]
    rope_dim = cos_sin_cache.shape[-1]
    state_block_size = state_cache.shape[1]
    state_width = state_cache.shape[-1] // 2
    nope_dim = head_dim - rope_dim
    total = (1 + overlap) * compress_ratio
    results = []
    for pos in positions.tolist():
        src = torch.arange(pos - total + 1, pos + 1, dtype=torch.int64, device=device)
        valid = src >= 0
        idx = src.clamp(min=0)
        pages = block_table[0, idx // state_block_size]
        offsets = idx % state_block_size
        raw = state_cache[pages, offsets].float()  # [total, state_dim]

        # Group 0 (tokens 0..cr-1):   kv[:H],   score[SW:SW+H]
        # Group 1 (tokens cr..2cr-1): kv[H:2H], score[SW+H:SW+2H]
        if overlap:
            sw = state_width
            g0_kv = raw[:compress_ratio, :head_dim]
            g1_kv = raw[compress_ratio:, head_dim : 2 * head_dim]
            g0_scores = raw[:compress_ratio, sw : sw + head_dim]
            g1_scores = raw[compress_ratio:, sw + head_dim : sw + 2 * head_dim]
            kv = torch.cat([g0_kv, g1_kv])
            scores = torch.cat([g0_scores, g1_scores])
        else:
            kv = raw[:, :head_dim]
            scores = raw[:, state_width : state_width + head_dim]

        scores[~valid] = float("-inf")
        kv[~valid] = 0.0
        weights = torch.softmax(scores, dim=0)
        compressed = (kv * weights).sum(dim=0)  # [H]
        var = (compressed * compressed).mean()
        normed = compressed * torch.rsqrt(var + rms_eps) * rms_weight.float()
        compressed_pos = (pos // compress_ratio) * compress_ratio
        cos, sin = cos_sin_cache[compressed_pos].float().chunk(2)
        nope, rope = normed.split([nope_dim, rope_dim])
        rope = torch.stack(
            [rope[0::2] * cos - rope[1::2] * sin, rope[1::2] * cos + rope[0::2] * sin],
            dim=-1,
        ).reshape(rope_dim)
        results.append(torch.cat([nope, rope]).to(state_cache.dtype))
    result = torch.stack(results)

    if return_full_cache:
        # Contiguous 512-wide bf16 row (nope unrotated + rope rotated), matching
        # the FlashInfer full-cache layout before any per-tensor fp8 quant. The
        # kernel rounds the fp32 result to bf16 once at the store.
        return result.to(torch.bfloat16)

    if use_fp4:
        return quantize_to_mxfp4(result)
    else:
        pairs = [
            _ue8m0_reference(result[t], head_dim, fp8_max) for t in range(len(result))
        ]
        quants, scales = zip(*pairs)
        return torch.stack(quants), torch.cat(scales)


@pytest.mark.parametrize("num_tokens", [1, 7, 32])
@pytest.mark.parametrize("kv_block_size", [16, 32])
@pytest.mark.parametrize(
    "use_fp4",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not (
                    current_platform.is_cuda()
                    and current_platform.is_device_capability_family(100)
                ),
                reason="MXFP4 indexer cache requires an SM100-family GPU",
            ),
        ),
    ],
)
@pytest.mark.parametrize("mx_scale", [False, True])
def test_fused_kv_insert_indexer(
    num_tokens: int, kv_block_size: int, use_fp4: bool, mx_scale: bool
):
    """Fused K compress+norm+rope+quant+insert for the indexer KV cache."""
    if use_fp4 and mx_scale:
        pytest.skip("MX scales only change the FP8 cache")
    HEAD_DIM = 128
    ROPE_DIM = 64
    BLOCK_SIZE = 16
    RMS_EPS = 1e-6
    FP8_MAX = 448.0

    device = "cuda"
    torch.manual_seed(42)
    compress_ratio = 4

    if use_fp4:
        TOKEN_STRIDE = HEAD_DIM // 2  # packed nibbles: 64 bytes
        SCALE_DIM = HEAD_DIM // 32  # ue8m0 bytes: 4
        QUANT_BLOCK = 32
        kernel = _fused_kv_compress_norm_rope_insert_indexer_mxfp4_attn
    else:
        TOKEN_STRIDE = HEAD_DIM  # FP8 bytes: 128
        SCALE_DIM = 4  # 1 float32: 4 bytes
        QUANT_BLOCK = HEAD_DIM
        kernel = _fused_kv_compress_norm_rope_insert_indexer_attn

    # overlap=1 whenever compress_ratio==4, matching DeepseekCompressor logic.
    overlap = 1 if compress_ratio == 4 else 0
    coff = 1 + overlap  # multiplier for state_dim per entry

    num_pages = (compress_ratio * num_tokens - 1) // BLOCK_SIZE + 2
    state_cache = torch.randn(
        num_pages,
        BLOCK_SIZE,
        2 * coff * HEAD_DIM,  # kv_state + score_state, each coff*HEAD_DIM wide
        dtype=torch.bfloat16,
        device=device,
    )
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    token_to_req = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    positions = torch.arange(
        compress_ratio - 1,
        compress_ratio * num_tokens,
        compress_ratio,
        dtype=torch.int64,
        device=device,
    )
    rms_weight = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
    cos_sin_cache = torch.randn(compress_ratio * num_tokens, ROPE_DIM, device=device)

    kv_n_blocks = (num_tokens + kv_block_size - 1) // kv_block_size + 1
    kv_cache = torch.zeros(
        kv_n_blocks,
        kv_block_size * (TOKEN_STRIDE + SCALE_DIM),
        dtype=torch.uint8,
        device=device,
    )

    kernel[(num_tokens,)](
        state_cache,
        state_cache.stride(0),
        state_cache.stride(1),
        token_to_req,
        positions,
        slot_mapping,
        block_table,
        block_table.stride(0),
        BLOCK_SIZE,
        rms_weight,
        RMS_EPS,
        cos_sin_cache,
        cos_sin_cache.stride(0),
        kv_cache,
        slot_mapping,
        kv_block_size,
        HEAD_SIZE=HEAD_DIM,
        TRITON_BLOCK_SIZE=HEAD_DIM,
        STATE_WIDTH=coff * HEAD_DIM,
        COMPRESS_RATIO=compress_ratio,
        OVERLAP=overlap,
        ROPE_HEAD_DIM=ROPE_DIM,
        FP8_MAX=FP8_MAX,
        QUANT_BLOCK=QUANT_BLOCK,
        TOKEN_STRIDE=TOKEN_STRIDE,
        SCALE_DIM=SCALE_DIM,
        KV_BLOCK_STRIDE=kv_cache.stride(0),
        MX_SCALE=mx_scale,
        num_warps=1,
    )

    k_quant, scale = _reference_kv_compress_norm_rope(
        state_cache,
        block_table,
        positions,
        rms_weight,
        cos_sin_cache,
        compress_ratio,
        overlap,
        use_fp4,
        rms_eps=RMS_EPS,
        fp8_max=FP8_MAX,
    )

    if use_fp4:
        for i in range(num_tokens):
            blk, pos = i // kv_block_size, i % kv_block_size
            val_off = pos * TOKEN_STRIDE
            fp4_actual = kv_cache[blk, val_off : val_off + TOKEN_STRIDE]
            assert torch.equal(k_quant[i], fp4_actual), (
                f"token {i}: packed nibbles differ, "
                f"{(k_quant[i] != fp4_actual).sum()} "
                f"/ {TOKEN_STRIDE}"
            )

            scale_off = kv_block_size * TOKEN_STRIDE + pos * SCALE_DIM
            scale_actual = kv_cache[blk, scale_off : scale_off + SCALE_DIM]
            assert torch.equal(scale_actual, scale[i]), (
                f"token {i}: ue8m0 {scale_actual.tolist()} != {scale[i].tolist()}"
            )

    else:
        k_quant = k_quant.view(torch.uint8)
        for i in range(num_tokens):
            blk, pos = i // kv_block_size, i % kv_block_size
            val_off = pos * TOKEN_STRIDE
            assert torch.equal(
                k_quant[i], kv_cache[blk, val_off : val_off + TOKEN_STRIDE]
            ), f"token {i}: FP8 bytes differ"

            scale_off = kv_block_size * TOKEN_STRIDE + pos * SCALE_DIM
            actual_scale = kv_cache[blk, scale_off : scale_off + SCALE_DIM]
            if mx_scale:
                # The power-of-two scale's exponent as 4 equal UE8M0 bytes.
                ue8m0 = (scale[i : i + 1].view(torch.int32) >> 23).to(torch.uint8)
                assert torch.equal(actual_scale, ue8m0.repeat(SCALE_DIM)), (
                    f"token {i}: mx scale {actual_scale.tolist()} != {ue8m0.item()}"
                )
            else:
                actual_scale = actual_scale.view(torch.float32)
                assert torch.equal(actual_scale, scale[i : i + 1]), (
                    f"token {i}: scale {actual_scale.item()} != {scale[i].item()}"
                )


@pytest.mark.parametrize("compress_ratio", [4, 128])
@pytest.mark.parametrize("store_fp8", [False, True])
def test_cutedsl_full_cache_store(compress_ratio: int, store_fp8: bool):
    """CuTeDSL compressor full-cache (FlashInfer) store parity for head=512.

    Exercises the contiguous bf16 / per-tensor fp8 store branch of both the C4
    fused kernel and the C128 split kernel against the PyTorch reference.
    """
    cutedsl = pytest.importorskip("cutlass")  # noqa: F841
    from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import (
        fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
        split_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
    )

    HEAD_DIM = 512
    ROPE_DIM = 64
    RMS_EPS = 1e-6
    FP8_MAX = 448.0
    # C128 compress (Block8 kernel) requires state-cache block_size=8; C4 uses 16.
    BLOCK_SIZE = 8 if compress_ratio == 128 else 16
    KV_BLOCK_SIZE = 64
    device = "cuda"
    torch.manual_seed(7)

    overlap = 1 if compress_ratio == 4 else 0
    coff = 1 + overlap
    num_tokens = 8

    num_pages = (compress_ratio * num_tokens - 1) // BLOCK_SIZE + 2
    # The production CompressorStateCache is fp32.
    state_cache = torch.randn(
        num_pages, BLOCK_SIZE, 2 * coff * HEAD_DIM, dtype=torch.float32, device=device
    )
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    token_to_req = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    positions = torch.arange(
        compress_ratio - 1,
        compress_ratio * num_tokens,
        compress_ratio,
        dtype=torch.int64,
        device=device,
    )
    rms_weight = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
    cos_sin_cache = torch.randn(
        compress_ratio * num_tokens, ROPE_DIM, dtype=torch.float32, device=device
    )

    dtype = torch.float8_e4m3fn if store_fp8 else torch.bfloat16
    kv_n_blocks = (num_tokens + KV_BLOCK_SIZE - 1) // KV_BLOCK_SIZE + 1
    k_cache = torch.zeros(
        kv_n_blocks, KV_BLOCK_SIZE, HEAD_DIM, dtype=dtype, device=device
    )
    fp8_scale = torch.tensor(
        [0.5 if store_fp8 else 1.0], dtype=torch.float32, device=device
    )

    if compress_ratio == 4:
        fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl(
            state_cache,
            token_to_req,
            positions,
            slot_mapping,
            block_table,
            BLOCK_SIZE,
            rms_weight,
            RMS_EPS,
            cos_sin_cache,
            k_cache,
            slot_mapping,
            KV_BLOCK_SIZE,
            k_cache.stride(0),
            head_size=HEAD_DIM,
            state_width=coff * HEAD_DIM,
            rope_head_dim=ROPE_DIM,
            fp8_max=FP8_MAX,
            quant_block=64,
            token_stride=576,
            scale_dim=8,
            compress_ratio=compress_ratio,
            overlap=True,
            store_full_kv=True,
            store_full_fp8=store_fp8,
            fp8_scale=fp8_scale,
        )
    else:
        compressed_kv = torch.empty(
            (num_tokens, HEAD_DIM), dtype=torch.float32, device=device
        )
        split_kv_compress_norm_rope_insert_sparse_attn_cutedsl(
            state_cache,
            token_to_req,
            positions,
            slot_mapping,
            block_table,
            BLOCK_SIZE,
            compressed_kv,
            rms_weight,
            RMS_EPS,
            cos_sin_cache,
            k_cache,
            slot_mapping,
            KV_BLOCK_SIZE,
            k_cache.stride(0),
            head_size=HEAD_DIM,
            state_width=coff * HEAD_DIM,
            rope_head_dim=ROPE_DIM,
            fp8_max=FP8_MAX,
            quant_block=64,
            token_stride=576,
            scale_dim=8,
            compress_ratio=compress_ratio,
            overlap=bool(overlap),
            store_full_kv=True,
            store_full_fp8=store_fp8,
            fp8_scale=fp8_scale,
        )

    ref = _reference_kv_compress_norm_rope(
        state_cache,
        block_table,
        positions,
        rms_weight,
        cos_sin_cache,
        compress_ratio,
        overlap,
        rms_eps=RMS_EPS,
        return_full_cache=True,
    )  # [num_tokens, HEAD_DIM] bf16

    actual = torch.stack(
        [k_cache[i // KV_BLOCK_SIZE, i % KV_BLOCK_SIZE] for i in range(num_tokens)]
    )
    if store_fp8:
        ref_fp8 = torch.clamp(ref.float() / fp8_scale, -FP8_MAX, FP8_MAX).to(
            torch.float8_e4m3fn
        )
        torch.testing.assert_close(actual.float(), ref_fp8.float(), rtol=0.0, atol=0.3)
    else:
        torch.testing.assert_close(actual.float(), ref.float(), rtol=3e-2, atol=3e-2)


# ── Test F: DeepseekV4 Attention two-stage split compressor (Triton) ─────────
#
# Same full pipeline as Test E (state-cache gather -> softmax-weighted compress
# -> RMSNorm -> GPT-J RoPE -> quant -> paged insert), but for the head=512
# fp8_ds_mla layout via the two-stage split


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="two-stage split compressor is only enabled for ROCm at the moment",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 17])
@pytest.mark.parametrize("kv_block_size", [16, 64])
def test_fused_kv_insert_split(num_tokens: int, kv_block_size: int):
    """Two-stage split compress+norm+rope+quant+insert for the head=512 KV cache."""
    HEAD_DIM = 512
    NOPE_DIM = 448
    ROPE_DIM = 64
    HEAD_BYTES = 584  # 448 fp8 + 128 bf16 + 8 uint8 scale
    RMS_EPS = 1e-6
    FP8_MAX = 448.0
    QUANT_BLOCK = 64
    TOKEN_STRIDE = 576
    SCALE_DIM = 8
    STATE_BLOCK_SIZE = 8  # CompressorStateCache block_size for cr=128

    device = "cuda"
    torch.manual_seed(42)
    compress_ratio = 128
    overlap = 0  # no overlap for cr=128
    coff = 1 + overlap

    num_pages = (compress_ratio * num_tokens - 1) // STATE_BLOCK_SIZE + 2
    state_cache = torch.randn(
        num_pages,
        STATE_BLOCK_SIZE,
        2 * coff * HEAD_DIM,  # kv_state + score_state
        dtype=torch.float32,
        device=device,
    )
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    token_to_req = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    positions = torch.arange(
        compress_ratio - 1,
        compress_ratio * num_tokens,
        compress_ratio,
        dtype=torch.int64,
        device=device,
    )
    rms_weight = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
    cos_sin_cache = torch.randn(
        compress_ratio * num_tokens, ROPE_DIM, dtype=torch.float32, device=device
    )

    kv_n_blocks = (num_tokens + kv_block_size - 1) // kv_block_size + 1
    kv_cache = torch.zeros(
        kv_n_blocks, kv_block_size, HEAD_BYTES, dtype=torch.uint8, device=device
    )
    compress_scratch = torch.empty(
        num_tokens, HEAD_DIM, dtype=torch.float32, device=device
    )

    _launch_two_stage_sparse_attn_compressor(
        state_cache,
        token_to_req,
        positions,
        slot_mapping,
        block_table,
        STATE_BLOCK_SIZE,
        coff * HEAD_DIM,
        compress_ratio,
        cos_sin_cache,
        kv_cache,
        slot_mapping,
        rms_weight,
        RMS_EPS,
        QUANT_BLOCK,
        TOKEN_STRIDE,
        SCALE_DIM,
        HEAD_DIM,
        ROPE_DIM,
        num_tokens,
        compress_scratch,
    )

    # PyTorch reference: compress -> RMSNorm -> GPT-J RoPE (pre-quant bf16 row).
    ref = _reference_kv_compress_norm_rope(
        state_cache,
        block_table,
        positions,
        rms_weight,
        cos_sin_cache,
        compress_ratio,
        overlap,
        rms_eps=RMS_EPS,
        fp8_max=FP8_MAX,
        return_full_cache=True,
    )  # [num_tokens, HEAD_DIM] bf16

    # Dequant + gather the fp8_ds_mla cache back to bf16 (Test B op).
    out = torch.zeros(1, num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device)
    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    gather_block_table = torch.arange(
        kv_n_blocks, dtype=torch.int32, device=device
    ).unsqueeze(0)
    dequantize_and_gather_k_cache(
        out, kv_cache, seq_lens, None, gather_block_table, kv_block_size, offset=0
    )
    recovered = out[0, :num_tokens]

    # NoPE (first 448): FP8 quantized, expect UE8M0 error (same bound as Test A).
    nope_diff = (recovered[:, :NOPE_DIM].float() - ref[:, :NOPE_DIM].float()).abs()
    for t in range(num_tokens):
        _, scales = _ue8m0_reference(ref[t, :NOPE_DIM].float(), QUANT_BLOCK, FP8_MAX)
        max_allowed = 16.0 * scales.max().item()
        token_diff = nope_diff[t].max().item()
        assert token_diff <= max_allowed, (
            f"Token {t} nope diff {token_diff} exceeds max_allowed "
            f"{max_allowed} (scale={scales.max().item()})"
        )

    # RoPE (last 64): stored as bf16. The kernel recomputes the rotation, so it
    # is bf16-close to the reference rather than bit-exact (cf. test_cutedsl).
    torch.testing.assert_close(recovered[:, NOPE_DIM:], ref[:, NOPE_DIM:])


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm stream coverage")
@pytest.mark.parametrize("projects", [False, True])
def test_v41_rocm_csa2_full_pipeline(monkeypatch, projects):
    """_forward_csa2_full: one fork, then K write and q-side after the join.

    The default chain must run first on the current stream, the compressor
    chain on aux 0 and the indexer weights projection on aux 1; the join must
    publish both cache writes before _produce_k / forward_q run.
    """
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
    from vllm.models.deepseek_v41.compressor import DeepseekCompressor

    torch.manual_seed(43)
    num_tokens = 19
    hidden_states = torch.randn(num_tokens, 1024, device="cuda")
    positions = torch.arange(7, 26, device="cuda")
    qr_kv = torch.zeros(num_tokens, 1536, device="cuda")
    qr = torch.zeros(num_tokens, 4, device="cuda")
    kv = torch.zeros(num_tokens, 512, device="cuda")
    q = torch.zeros(num_tokens, 512, device="cuda")
    latent = torch.ones(num_tokens, 512, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(num_tokens, 32, device="cuda")
    index_q = torch.full((num_tokens, 32, 128), 2.0, device="cuda")
    index_q_scale = torch.full((num_tokens, 32), 3.0, device="cuda")
    index_weights_out = torch.full((num_tokens, 32), 4.0, device="cuda")
    main_cache = torch.full((1, 128, 584), 165, dtype=torch.uint8, device="cuda")
    index_cache = torch.full((1, 128, 132), 165, dtype=torch.uint8, device="cuda")

    order: list[str] = []
    streams: dict[str, torch.cuda.Stream] = {}

    compressor = DeepseekCompressor.__new__(DeepseekCompressor)
    torch.nn.Module.__init__(compressor)
    compressor.fused_wkv_wgate = SimpleNamespace(
        weight=torch.randn(1024, 1024, device="cuda")
    )

    def compressor_forward(kv_score, positions_, rotary_emb):
        order.append("compressor")
        streams["compressor"] = torch.cuda.current_stream()
        assert rotary_emb is rotary
        main_cache.fill_(5)
        return latent

    monkeypatch.setattr(compressor, "forward", compressor_forward)

    def weights_proj(hidden_states_):
        order.append("weights_proj")
        streams["weights_proj"] = torch.cuda.current_stream()
        return weights, None

    def produce_k(latent_, positions_, rotary_emb):
        order.append("produce_k")
        streams["produce_k"] = torch.cuda.current_stream()
        index_cache.fill_(7)

    def forward_q(
        qr_, qr_scale, indexer_weights, positions_, rotary_emb, hidden_states_
    ):
        order.append("forward_q")
        streams["forward_q"] = torch.cuda.current_stream()
        assert hidden_states_ is hidden_states
        assert indexer_weights is (None if projects else weights)
        return index_q, index_q_scale, index_weights_out

    indexer = SimpleNamespace(
        weights_proj=weights_proj,
        _produce_k=produce_k,
        forward_q=forward_q,
        projects_weights=lambda hidden_states_: projects,
    )
    rotary = SimpleNamespace(cos_sin_cache=torch.randn(32, 64, device="cuda"))
    aux_streams = [torch.cuda.Stream(), torch.cuda.Stream()]

    def wq_b(qr_, qr_scale):
        order.append("wq_b")
        streams["wq_b"] = torch.cuda.current_stream()
        return q

    def qnorm_insert(q_, kv_, positions_, attn_metadata):
        order.append("qnorm_insert")
        streams["qnorm_insert"] = torch.cuda.current_stream()
        return q_

    attention = SimpleNamespace(
        akr=None,
        compressor=compressor,
        indexer=indexer,
        aux_stream_list=aux_streams,
        ln_events=[torch.cuda.Event() for _ in range(4)],
        rotary_emb=rotary,
        indexer_rotary_emb=rotary,
        n_local_heads=1,
        head_dim=512,
        _fused_wqa_wkv_gemm=lambda hidden_states_: qr_kv,
        _split_qkv_and_norm=lambda qr_kv_: (qr, None, kv),
        _wq_b_proj=wq_b,
        _fused_qnorm_rope_kv_insert=qnorm_insert,
    )

    context = ForwardContext({}, {}, {})
    with override_forward_context(context):
        result = DeepseekV41ROCMAiterMLAAttention._forward_csa2_full(
            attention, hidden_states, positions
        )

    q_out, kv_out, index_q_out, index_q_scale_out, index_weights_out_out = result
    assert torch.equal(
        q_out, q.view(num_tokens, attention.n_local_heads, attention.head_dim)
    )
    assert torch.equal(kv_out, kv)
    assert torch.equal(index_q_out, index_q)
    assert torch.equal(index_q_scale_out, index_q_scale)
    assert torch.equal(index_weights_out_out, index_weights_out)
    # Join publishes the aux-0 cache insert and orders the post-join K write.
    assert torch.equal(main_cache, torch.full_like(main_cache, 5))
    assert torch.equal(index_cache, torch.full_like(index_cache, 7))

    assert order == [
        "wq_b",
        "qnorm_insert",
        "compressor",
        *([] if projects else ["weights_proj"]),
        "produce_k",
        "forward_q",
    ]
    current = torch.cuda.current_stream()
    for name in ("wq_b", "qnorm_insert", "produce_k", "forward_q"):
        assert streams[name] == current, name
    assert streams["compressor"] == aux_streams[0]
    if not projects:
        assert streams["weights_proj"] == aux_streams[1]


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm stream coverage")
@pytest.mark.parametrize("projects", [False, True])
def test_v41_rocm_csa2_reindex_pipeline(projects):
    """_forward_csa2_reindex: serial projections, then SWA q path vs q-side."""
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    torch.manual_seed(45)
    num_tokens = 19
    hidden_states = torch.randn(num_tokens, 1024, device="cuda")
    positions = torch.arange(7, 26, device="cuda")
    qr_kv = torch.zeros(num_tokens, 1536, device="cuda")
    qr = torch.zeros(num_tokens, 4, device="cuda")
    kv = torch.zeros(num_tokens, 512, device="cuda")
    q = torch.zeros(num_tokens, 512, device="cuda")
    indexer_weights = torch.randn(num_tokens, 32, device="cuda")
    index_q = torch.full((num_tokens, 32, 128), 2.0, device="cuda")
    index_q_scale = torch.full((num_tokens, 32), 3.0, device="cuda")
    index_weights_out = torch.full((num_tokens, 32), 4.0, device="cuda")

    order: list[str] = []
    streams: dict[str, torch.cuda.Stream] = {}

    def forward_q(
        qr_, qr_scale, indexer_weights_, positions_, rotary_emb, hidden_states_
    ):
        order.append("forward_q")
        streams["forward_q"] = torch.cuda.current_stream()
        assert hidden_states_ is hidden_states
        assert indexer_weights_ is (None if projects else indexer_weights)
        return index_q, index_q_scale, index_weights_out

    def input_projections(hidden_states_):
        order.append("input_projections")
        return qr_kv, None, indexer_weights

    def fused_wqa_wkv_gemm(hidden_states_):
        order.append("wqa_wkv")
        return qr_kv

    indexer = SimpleNamespace(
        forward_q=forward_q,
        projects_weights=lambda hidden_states_: projects,
    )
    rotary = SimpleNamespace(cos_sin_cache=torch.randn(32, 64, device="cuda"))
    aux0 = torch.cuda.Stream()

    def wq_b(qr_, qr_scale):
        order.append("wq_b")
        streams["wq_b"] = torch.cuda.current_stream()
        return q

    def qnorm_insert(q_, kv_, positions_, attn_metadata):
        order.append("qnorm_insert")
        streams["qnorm_insert"] = torch.cuda.current_stream()
        return q_

    attention = SimpleNamespace(
        indexer=indexer,
        aux_stream_list=[aux0],
        ln_events=[torch.cuda.Event() for _ in range(2)],
        indexer_rotary_emb=rotary,
        n_local_heads=1,
        head_dim=512,
        _run_parallel_input_projections=input_projections,
        _fused_wqa_wkv_gemm=fused_wqa_wkv_gemm,
        _split_qkv_and_norm=lambda qr_kv_: (qr, None, kv),
        _wq_b_proj=wq_b,
        _fused_qnorm_rope_kv_insert=qnorm_insert,
    )

    context = ForwardContext({}, {}, {})
    with override_forward_context(context):
        result = DeepseekV41ROCMAiterMLAAttention._forward_csa2_reindex(
            attention, hidden_states, positions
        )

    q_out, kv_out, index_q_out, index_q_scale_out, index_weights_out_out = result
    assert torch.equal(
        q_out, q.view(num_tokens, attention.n_local_heads, attention.head_dim)
    )
    assert torch.equal(kv_out, kv)
    assert torch.equal(index_q_out, index_q)
    assert torch.equal(index_q_scale_out, index_q_scale)
    assert torch.equal(index_weights_out_out, index_weights_out)

    assert order == [
        "wqa_wkv" if projects else "input_projections",
        "wq_b",
        "qnorm_insert",
        "forward_q",
    ]
    current = torch.cuda.current_stream()
    for name in ("wq_b", "qnorm_insert"):
        assert streams[name] == current, name
    assert streams["forward_q"] == aux0


@pytest.mark.parametrize("from_hidden", [False, True])
@pytest.mark.parametrize("quant_tuple", [False, True])
def test_v41_indexer_forward_q(quant_tuple, from_hidden):
    """forward_q runs wq_b then the fused RoPE/quant and unpacks both shapes."""
    from unittest.mock import patch

    from vllm.models.deepseek_v41.attention import DeepseekV4Indexer

    num_tokens, n_head, head_dim = 5, 32, 128
    qr = torch.randn(num_tokens, 1280)
    q = torch.randn(num_tokens, n_head * head_dim)
    positions = torch.arange(num_tokens)
    indexer_weights = torch.randn(num_tokens, n_head)
    hidden = torch.randn(num_tokens, 64)
    projected: list[torch.Tensor] = []

    def weights_proj(hidden_states):
        projected.append(hidden_states)
        return indexer_weights, None

    rotary = SimpleNamespace(cos_sin_cache=torch.randn(32, 64))
    fake = SimpleNamespace(
        n_head=n_head,
        head_dim=head_dim,
        softmax_scale=head_dim**-0.5,
        use_fp4_kv=False,
        indexer_weights_dtype=torch.float32,
        _wq_b_proj=lambda qr_, qr_scale: q,
        weights_proj=weights_proj,
    )
    q_quant = torch.randn(num_tokens, n_head, head_dim)
    q_scale = torch.randn(num_tokens, n_head)
    weights_out = torch.randn(num_tokens, n_head)
    if quant_tuple:
        fused_return = ((q_quant, q_scale), weights_out)
        expected = (q_quant, q_scale, weights_out)
    else:
        fused_return = (q_quant, weights_out)
        expected = (q_quant, None, weights_out)

    with patch(
        "vllm.models.deepseek_v41.attention.fused_indexer_q_rope_quant",
        return_value=fused_return,
    ) as mock_fused:
        result = DeepseekV4Indexer.forward_q(
            fake,
            qr,
            None,
            None if from_hidden else indexer_weights,
            positions,
            rotary,
            hidden if from_hidden else None,
        )

    assert torch.equal(result[0], expected[0])
    assert (result[1] is None) == (expected[1] is None)
    if expected[1] is not None:
        assert torch.equal(result[1], expected[1])
    assert torch.equal(result[2], expected[2])
    assert [h is hidden for h in projected] == ([True] if from_hidden else [])
    args = mock_fused.call_args.args
    assert args[0] is positions
    torch.testing.assert_close(args[1], q.view(-1, n_head, head_dim))
    assert args[2] is rotary.cos_sin_cache
    assert args[3] is indexer_weights
    assert args[4] == head_dim**-0.5
    assert args[5] == n_head**-0.5
    assert mock_fused.call_args.kwargs == {
        "use_fp4": False,
        "weights_out_dtype": torch.float32,
    }


@pytest.mark.skipif(not _on_gfx950(), reason="gfx950-only kernel")
def test_q_quant_matches_aiter_and_projects_weights():
    from aiter.ops.triton.rope.q_rope_mxfp4_quant import q_rope_mxfp4_quant

    from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import (
        rocm_mxfp4_indexer_q_projects_weights,
        rocm_mxfp4_indexer_q_quant,
    )

    rows, heads, head_dim = 128, 32, 128
    g = torch.Generator(device="cuda").manual_seed(rows)
    q = torch.randn(rows, heads, head_dim, generator=g, device="cuda") * 3
    q = q.to(torch.bfloat16)
    pos = torch.randint(0, 4096, (rows,), generator=g, device="cuda")
    cos_sin = torch.randn(4096, 64, generator=g, device="cuda")
    hidden = torch.randn(rows, 5120, generator=g, device="cuda").to(torch.bfloat16)
    weight = torch.randn(heads, 5120, generator=g, device="cuda") * 0.02
    weight = weight.to(torch.bfloat16)
    weights = (hidden.float() @ weight.float().T).to(torch.bfloat16)
    scales = (head_dim**-0.5, heads**-0.5)
    scale = scales[0] * scales[1]
    e_q, e_scale, _ = q_rope_mxfp4_quant(q, pos, cos_sin, weights, scale)
    e_scale = e_scale.view(torch.int32).squeeze(-1)
    assert rocm_mxfp4_indexer_q_projects_weights(hidden, weight)
    assert not rocm_mxfp4_indexer_q_projects_weights(
        hidden.new_empty(129, 5120), weight
    )

    def project(r, dtype=torch.bfloat16):
        return rocm_mxfp4_indexer_q_quant(
            pos[r],
            q[r],
            cos_sin,
            None,
            *scales,
            hidden_states=hidden[r].to(dtype),
            weights_proj=weight.to(dtype),
        )

    (q_fp4, q_scale), w = project(slice(None))
    assert torch.equal(q_fp4, e_q) and torch.equal(q_scale, e_scale)
    full = project(slice(None), torch.float16)[1]
    alone = [project(slice(r, r + 1), torch.float16)[1] for r in range(rows)]
    assert torch.equal(torch.cat(alone), full)
    exact = hidden.double() @ weight.double().T
    ulp = torch.exp2(torch.floor(torch.log2(exact.abs().clamp(min=2.0**-120))) - 7)
    bound = ulp / 2 + (hidden.double().abs() @ weight.double().abs().T) * 2.0**-18
    assert bool(((w / scale).double() - exact).abs().le(bound).all())
    rounded = exact.float().to(torch.bfloat16).float()
    assert int((w / scale != rounded).sum()) <= 1 + w.numel() // 1000
