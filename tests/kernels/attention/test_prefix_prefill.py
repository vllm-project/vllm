# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import random
import time
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, set_random_seed
from vllm.v1.attention.ops.chunked_prefill_paged_decode import (
    chunked_prefill_paged_decode,
)
from vllm.v1.attention.ops.prefix_prefill import context_attention_fwd

pytestmark = pytest.mark.skip_global_cleanup

NUM_HEADS = [64]
NUM_QUERIES_PER_KV = [1, 64]
HEAD_SIZES = [24, 128]
DTYPES = [torch.float16]
CUDA_DEVICES = [
    f"cuda:{i}" for i in range(1 if torch.accelerator.device_count() == 1 else 2)
]
SLIDING_WINDOW = [0, 16, 2048]
KV_CACHE_DTYPES = ["auto", "fp8", "fp8_e5m2"]

OPS = [chunked_prefill_paged_decode, context_attention_fwd]


def create_causal_attention_mask_for_sdpa(
    query_lens: list[int],
    seq_lens: list[int],
    sliding_window: int = 0,
    device: torch.device = None,
    dtype: torch.dtype = None,
) -> torch.Tensor:
    total_queries = sum(query_lens)
    total_keys = sum(seq_lens)

    # Create a mask filled with -inf
    mask = torch.full(
        (total_queries, total_keys), float("-inf"), device=device, dtype=dtype
    )

    query_start = 0
    key_start = 0

    for query_len, seq_len in zip(query_lens, seq_lens):
        query_end = query_start + query_len
        key_end = key_start + seq_len
        q_indices = torch.arange(query_len, device=device)
        k_indices = torch.arange(seq_len, device=device)
        q_pos_in_seq = seq_len - query_len + q_indices

        valid_mask = k_indices[None, :] <= q_pos_in_seq[:, None]

        if sliding_window > 0:
            valid_mask &= k_indices[None, :] >= (
                q_pos_in_seq[:, None] - sliding_window + 1
            )

        mask[query_start:query_end, key_start:key_end][valid_mask] = 0.0

        query_start = query_end
        key_start = key_end

    return mask


def create_alibi_causal_mask(
    query_len: int,
    seq_len: int,
    alibi_slopes: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    query_pos = torch.arange(
        seq_len - query_len, seq_len, device=device, dtype=torch.float32
    )
    key_pos = torch.arange(seq_len, device=device, dtype=torch.float32)

    rel_pos = key_pos[None, :] - query_pos[:, None]

    # Apply ALiBi slopes: [num_heads, query_len, seq_len]
    alibi_bias = alibi_slopes[:, None, None] * rel_pos[None, :, :]
    alibi_bias = alibi_bias.to(dtype)

    # Apply causal mask: prevent attending to future positions
    # causal_mask[i, j] = True if key_pos[j] <= query_pos[i]
    causal_mask = key_pos[None, :] <= query_pos[:, None]
    alibi_bias = alibi_bias.masked_fill(~causal_mask[None, :, :], float("-inf"))

    # Add batch dimension: [1, num_heads, query_len, seq_len]
    # SDPA expects batch dimension even for single sequences
    return alibi_bias.unsqueeze(0)


@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_queries_per_kv", NUM_QUERIES_PER_KV)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("sliding_window", SLIDING_WINDOW)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("interleave_v", [False, True])
@torch.inference_mode()
def test_contexted_kv_attention(
    num_heads: int,
    num_queries_per_kv: int,
    head_size: int,
    sliding_window: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    device: str,
    op: Callable,
    interleave_v: bool,
    block_size: int = 32,
    max_query_len: int = 1024,
    min_ctx_len: int = 16,
    max_ctx_len: int = 1024,
    num_seqs: int = 10,
    cache_fill: float = 0.0,
    kv_range: float = 1e-3,
    min_cache_blocks: int = 0,
) -> None:
    if "fp8" in kv_cache_dtype and not current_platform.has_device_capability(89):
        pytest.skip(
            "Triton limitation: fp8e4nv data type is not supported on CUDA arch < 89"
        )

    if (
        current_platform.is_rocm()
        and op is chunked_prefill_paged_decode
        and kv_cache_dtype == "fp8_e5m2"
    ):
        pytest.skip("ROCm custom paged attention does not support fp8_e5m2 KV cache")

    set_random_seed(0)
    torch.set_default_device(device)

    # Need this, otherwise when we capture the graph the process
    # for GPU 1 would run on both GPU0 and GPU1 and things would hang
    #
    # see also similar issue: https://github.com/Dao-AILab/flash-attention/issues/523
    torch.accelerator.set_device_index(device)

    MAX_SEQ_LEN = max_query_len
    MAX_CTX_LEN = max_ctx_len
    BS = num_seqs
    max_block_per_request = (MAX_SEQ_LEN + MAX_CTX_LEN) // block_size
    # 640 keeps block size 544's KV cache over 2 GB (64-bit addressing).
    cache_size = max(640, BS * max_block_per_request, min_cache_blocks)
    query_lens = [random.randint(16, MAX_SEQ_LEN) for _ in range(BS)]
    # Exercise both a decode row and a trailing zero-length FULL-graph row.
    query_lens[-2] = 1
    query_lens[-1] = 0

    ctx_lens = [random.randint(min_ctx_len, MAX_CTX_LEN) for _ in range(BS)]
    seq_lens = [a + b for a, b in zip(query_lens, ctx_lens)]
    num_kv_heads = num_heads // num_queries_per_kv

    num_tokens = sum(query_lens)
    query = torch.empty(num_tokens, num_heads, head_size, dtype=dtype)
    query.uniform_(-1e-3, 1e-3)
    # NaN, so a row the kernel leaves unwritten fails instead of passing on
    # leftover memory.
    output = torch.full((num_tokens, num_heads, head_size), float("nan"), dtype=dtype)

    kv = torch.empty(sum(seq_lens), 2, num_kv_heads, head_size, dtype=dtype)
    kv.uniform_(-kv_range, kv_range)
    key, value = kv.unbind(dim=1)

    if kv_cache_dtype == "auto":
        cache_dtype = dtype
    else:
        cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[kv_cache_dtype]
    k_cache = torch.full(
        (cache_size, block_size, num_kv_heads, head_size), cache_fill, dtype=cache_dtype
    )
    v_cache = torch.full(
        (cache_size, block_size, num_kv_heads, head_size), cache_fill, dtype=cache_dtype
    )
    k = torch.zeros(sum(query_lens), num_kv_heads, head_size, dtype=dtype)
    v = torch.zeros(sum(query_lens), num_kv_heads, head_size, dtype=dtype)
    values = torch.arange(0, cache_size, dtype=torch.int32)
    values = values[torch.randperm(cache_size)]
    block_table = values[: BS * max_block_per_request].view(BS, max_block_per_request)
    b_seq_len = torch.tensor(seq_lens, dtype=torch.int32)
    b_ctx_len = torch.tensor(ctx_lens, dtype=torch.int32)
    b_start_loc = torch.cumsum(torch.tensor([0] + query_lens), dim=0).to(torch.int32)
    max_input_len = MAX_SEQ_LEN
    # copy kv to cache
    b_seq_start_loc = torch.cumsum(torch.tensor([0] + seq_lens[:-1]), dim=0).to(
        torch.int32
    )
    for i in range(BS):
        for j in range(query_lens[i]):
            k[b_start_loc[i] + j].copy_(key[b_seq_start_loc[i] + b_ctx_len[i] + j])
            v[b_start_loc[i] + j].copy_(value[b_seq_start_loc[i] + b_ctx_len[i] + j])
        cur_ctx = 0
        block_id = 0
        while cur_ctx < b_ctx_len[i]:
            start_loc = b_seq_start_loc[i] + cur_ctx
            if cur_ctx + block_size > b_ctx_len[i]:
                end_loc = b_seq_start_loc[i] + b_ctx_len[i]
            else:
                end_loc = start_loc + block_size
            start_slot = block_table[i, block_id] * block_size
            end_slot = start_slot + end_loc - start_loc
            k_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
                key[start_loc:end_loc]
            )
            v_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
                value[start_loc:end_loc]
            )
            cur_ctx += block_size
            block_id += 1
    # transpose K_cache[num_blocks, block_size, num_kv_heads, head_size]
    # to K_cache[num_blocks, num_kv_heads, head_size/8, block_size, 8]
    k_cache = (
        k_cache.view(-1, block_size, num_kv_heads, head_size // 8, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )
    # transpose V_cache[num_blocks, block_size, num_kv_heads, head_size]
    # to V_cache[num_blocks, num_kv_heads, head_size, block_size]
    v_cache = (
        v_cache.view(-1, block_size, num_kv_heads, head_size)
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    k_scale = v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    extra_op_kwargs = {}
    if interleave_v:
        # Rewrite the V cache into the interleaved layout (same 4D shape). Both
        # context_attention_fwd (prefill) and kernel_paged_attention_2d (decode)
        # read it back interleaved.
        x_v = 16 // v_cache.element_size()
        v_cache = (
            v_cache.view(cache_size, num_kv_heads, head_size, block_size // x_v, x_v)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(cache_size, num_kv_heads, head_size, block_size)
        )
        if op is context_attention_fwd:
            extra_op_kwargs["interleaved_v_pack_factor"] = x_v
        else:
            extra_op_kwargs["use_interleaved_v_cache"] = True

    # Warm up the Triton kernel by calling it once before actually measuring
    # generation time
    op(
        query,
        k,
        v,
        output,
        kv_cache_dtype,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        MAX_CTX_LEN,
        max_input_len,
        k_scale,
        v_scale,
        sliding_window=sliding_window,
        **extra_op_kwargs,
    )
    torch.accelerator.synchronize()
    start_time = time.time()
    op(
        query,
        k,
        v,
        output,
        kv_cache_dtype,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        MAX_CTX_LEN,
        max_input_len,
        k_scale,
        v_scale,
        sliding_window=sliding_window,
        **extra_op_kwargs,
    )
    torch.accelerator.synchronize()
    end_time = time.time()
    print(f"triton Time: {(end_time - start_time) * 1000:.2f} ms")

    scale = float(1.0 / (head_size**0.5))

    # Reshape for SDPA: (seq_len, num_heads, head_size) ->
    # (1, num_heads, seq_len, head_size)
    query_sdpa = query.view(num_tokens, num_kv_heads, num_queries_per_kv, head_size)
    query_sdpa = query_sdpa.permute(1, 2, 0, 3).reshape(
        1, num_heads, num_tokens, head_size
    )

    # Expand key and value for GQA/MQA to match query heads
    key_sdpa = key[:, :, None, :].expand(
        key.shape[0], num_kv_heads, num_queries_per_kv, key.shape[-1]
    )
    key_sdpa = key_sdpa.permute(1, 2, 0, 3).reshape(
        1, num_heads, sum(seq_lens), head_size
    )

    value_sdpa = value[:, :, None, :].expand(
        value.shape[0], num_kv_heads, num_queries_per_kv, value.shape[-1]
    )
    value_sdpa = value_sdpa.permute(1, 2, 0, 3).reshape(
        1, num_heads, sum(seq_lens), head_size
    )

    attn_mask = create_causal_attention_mask_for_sdpa(
        query_lens, seq_lens, sliding_window, device=device, dtype=dtype
    )

    output_ref = F.scaled_dot_product_attention(
        query_sdpa,
        key_sdpa,
        value_sdpa,
        attn_mask=attn_mask,
        dropout_p=0.0,
        scale=scale,
    )
    torch.accelerator.synchronize()
    start_time = time.time()
    output_ref = F.scaled_dot_product_attention(
        query_sdpa,
        key_sdpa,
        value_sdpa,
        attn_mask=attn_mask,
        dropout_p=0.0,
        scale=scale,
    )
    torch.accelerator.synchronize()
    end_time = time.time()
    print(f"PyTorch SDPA Time: {(end_time - start_time) * 1000:.2f} ms")

    # Reshape output back to (num_tokens, num_heads, head_size)
    output_ref = output_ref.view(num_heads, num_tokens, head_size)
    output_ref = output_ref.permute(1, 0, 2).contiguous()
    atol = 1e-3 if "fp8" in kv_cache_dtype else 1e-4
    torch.testing.assert_close(output, output_ref, atol=atol, rtol=0)


@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("interleave_v", [False, True])
@pytest.mark.parametrize("block_size", [16, 32, 48])
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize(
    "sliding_window,max_query_len,min_ctx_len,max_ctx_len,num_seqs",
    [
        (256, 256, 16, 4096, 4),
        (40, 1024, 16, 64, 10),
        pytest.param(256, 256, 1214, 1214, 4, id="window-starts-at-last-key-of-tile"),
    ],
)
@torch.inference_mode()
def test_contexted_kv_attention_window_shorter_than_context(
    device: str,
    interleave_v: bool,
    block_size: int,
    head_size: int,
    sliding_window: int,
    max_query_len: int,
    min_ctx_len: int,
    max_ctx_len: int,
    num_seqs: int,
) -> None:
    if head_size > 128 and not current_platform.is_rocm():
        pytest.skip("Head sizes above 128 are only exercised on ROCm CI.")
    test_contexted_kv_attention(
        num_heads=8,
        num_queries_per_kv=1,
        head_size=head_size,
        sliding_window=sliding_window,
        dtype=torch.float16,
        kv_cache_dtype="auto",
        device=device,
        op=context_attention_fwd,
        interleave_v=interleave_v,
        block_size=block_size,
        max_query_len=max_query_len,
        min_ctx_len=min_ctx_len,
        max_ctx_len=max_ctx_len,
        num_seqs=num_seqs,
        cache_fill=float("nan"),
        kv_range=0.1,
    )


@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_contexted_kv_attention_window_v_cache_over_2gb(device: str) -> None:
    if not current_platform.is_rocm():
        pytest.skip("Head sizes above 128 are only exercised on ROCm CI.")
    block_size, num_heads, head_size = 16, 8, 256
    block_bytes = block_size * num_heads * head_size * 2
    test_contexted_kv_attention(
        num_heads=num_heads,
        num_queries_per_kv=1,
        head_size=head_size,
        sliding_window=256,
        dtype=torch.float16,
        kv_cache_dtype="auto",
        device=device,
        op=context_attention_fwd,
        interleave_v=False,
        block_size=block_size,
        max_query_len=256,
        min_ctx_len=16,
        max_ctx_len=4096,
        num_seqs=4,
        cache_fill=float("nan"),
        kv_range=0.1,
        min_cache_blocks=2**31 // block_bytes + 1,
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm backend")
@pytest.mark.parametrize("sliding_window", [None, 1, 4])
@pytest.mark.parametrize("query_len", [1, 3])
@torch.inference_mode()
def test_rocm_backend_sliding_window_includes_boundary_token(
    sliding_window: int | None, query_len: int
) -> None:
    """A window of W must include the current token and W - 1 preceding tokens."""
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionImpl
    from vllm.v1.attention.ops.paged_attn import PagedAttention

    device, dtype = "cuda:0", torch.float16
    num_heads, head_size, seq_len = 4, 128, 8
    query = torch.zeros(query_len, num_heads, head_size, dtype=dtype, device=device)
    key = torch.zeros(seq_len, 1, head_size, dtype=dtype, device=device)
    values = torch.arange(1, seq_len + 1, dtype=dtype, device=device)
    value = values[:, None, None].expand_as(key)
    kv_cache = torch.zeros(2, 1, 16, head_size, dtype=dtype, device=device)
    _, value_cache = PagedAttention.split_kv_cache(kv_cache, 1, head_size)
    value_cache[..., :seq_len] = value.permute(1, 2, 0)
    scale = torch.tensor(1.0, device=device)
    metadata = SimpleNamespace(
        num_actual_tokens=query_len,
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        max_query_len=query_len,
        max_seq_len=seq_len,
        block_table=torch.zeros(1, 1, dtype=torch.int32, device=device),
        causal=True,
    )
    impl = RocmAttentionImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=sliding_window,
        kv_cache_dtype="auto",
    )
    output = torch.empty_like(query)
    impl.forward(
        SimpleNamespace(_k_scale=scale, _v_scale=scale),
        query,
        key[-query_len:],
        value[-query_len:],
        kv_cache.transpose(0, 1),
        metadata,
        output,
    )
    mask = create_causal_attention_mask_for_sdpa(
        [query_len], [seq_len], sliding_window or 0, device=device, dtype=dtype
    )
    expected = (mask.float().softmax(dim=-1) @ values.float())[:, None, None]
    torch.testing.assert_close(output, expected.to(dtype).expand_as(output))


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm Triton decode")
# 544 is not a power of two, so the kernel reads it in 32-token tiles.
@pytest.mark.parametrize("block_size", [16, 32, 544])
@torch.inference_mode()
def test_paged_decode_sliding_window_skips_out_of_window_blocks(
    block_size: int,
) -> None:
    """Sliding-window decode matches a torch reference; out-of-window KV is skipped.

    The reference attends to the last `window` keys. Sequence lengths sit on and
    next to the tile boundary `window + m * block_size`, so a wrongly skipped
    in-window tile changes the output. Blocks wholly before the window hold NaN;
    the output must still have the same bits.
    """
    set_random_seed(0)
    torch.set_default_device("cuda:0")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_size, window = 8, 2, 128, 128
    boundary = [window + m * block_size + d for m in (0, 1, 2) for d in (-1, 0, 1)]
    seq_lens = [5, window, window + 1, *boundary, 8192 + 17]
    num_seqs = len(seq_lens)
    max_blocks = max(math.ceil(s / block_size) for s in seq_lens)
    num_blocks = num_seqs * max_blocks
    x = 16 // dtype.itemsize
    query = torch.randn(num_seqs, num_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, num_kv_heads, head_size // x, block_size, x, dtype=dtype
    )
    value_cache = torch.randn(
        num_blocks, num_kv_heads, head_size, block_size, dtype=dtype
    )
    block_table = torch.randperm(num_blocks, dtype=torch.int32).view(num_seqs, -1)
    before_window = torch.zeros(num_blocks, dtype=torch.bool)
    for i, seq_len in enumerate(seq_lens):
        first_block = max(seq_len - window, 0) // block_size
        before_window[block_table[i, :first_block].long()] = True
    scale = 1.0 / head_size**0.5

    def run() -> torch.Tensor:
        output = torch.empty_like(query)
        one = torch.tensor(1.0, dtype=torch.float32)
        chunked_prefill_paged_decode(
            query=query,
            key=None,
            value=None,
            output=output,
            kv_cache_dtype="auto",
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            query_start_loc=torch.arange(num_seqs + 1, dtype=torch.int32),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            max_seq_len=max(seq_lens),
            max_query_len=1,
            k_scale=one,
            v_scale=one,
            sliding_window=window,
        )
        return output

    # Torch reference: attention over the last `window` keys, in float32.
    group = num_heads // num_kv_heads
    ref = torch.empty(query.shape, dtype=torch.float32)
    for i, seq_len in enumerate(seq_lens):
        pos = torch.arange(max(seq_len - window, 0), seq_len, device=query.device)
        blk = block_table[i, pos // block_size].long()
        off = pos % block_size
        k = (
            key_cache[blk, :, :, off, :]
            .float()
            .reshape(len(pos), num_kv_heads, head_size)
        )
        v = value_cache[blk, :, :, off].float()
        q = query[i].float().view(num_kv_heads, group, head_size)
        p = torch.einsum("kgd,nkd->kgn", q, k).mul(scale).softmax(dim=-1)
        ref[i] = torch.einsum("kgn,nkd->kgd", p, v).reshape(num_heads, head_size).cpu()

    clean = run()
    torch.testing.assert_close(
        clean.float(), ref.to(clean.device), atol=2e-2, rtol=2e-2
    )

    key_cache[before_window] = float("nan")
    value_cache[before_window] = float("nan")
    torch.testing.assert_close(run(), clean, atol=0, rtol=0)


@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_queries_per_kv", NUM_QUERIES_PER_KV)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("interleave_v", [False, True])
@torch.inference_mode()
def test_contexted_kv_attention_cached_kv(
    num_heads: int,
    num_queries_per_kv: int,
    head_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    device: str,
    interleave_v: bool,
    block_size: int = 32,
) -> None:
    # Exercises the KV_FROM_CACHE path of context_attention_fwd: the current
    # chunk K/V are not passed as dense tensors (k=v=None); they are read back
    # from the paged KV cache, as done by layers that re-attend an already
    # cached sequence with the query only (e.g. IQuest LoopCoder's
    # attn(q, None, None)). The whole sequence therefore lives in the cache and
    # the result must still match a dense causal SDPA reference.
    if "fp8" in kv_cache_dtype and not current_platform.has_device_capability(89):
        pytest.skip(
            "Triton limitation: fp8e4nv data type is not supported on CUDA arch < 89"
        )

    set_random_seed(0)
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)

    MAX_SEQ_LEN = 1024
    MAX_CTX_LEN = 1024
    BS = 10
    cache_size = 640
    max_block_per_request = 64
    query_lens = [random.randint(16, MAX_SEQ_LEN) for _ in range(BS)]
    # ensure one sequence in batch is a decode
    query_lens[-1] = 1
    ctx_lens = [random.randint(16, MAX_CTX_LEN) for _ in range(BS)]
    seq_lens = [a + b for a, b in zip(query_lens, ctx_lens)]
    num_kv_heads = num_heads // num_queries_per_kv

    num_tokens = sum(query_lens)
    query = torch.empty(num_tokens, num_heads, head_size, dtype=dtype)
    query.uniform_(-1e-3, 1e-3)
    output = torch.empty(num_tokens, num_heads, head_size, dtype=dtype)

    kv = torch.empty(sum(seq_lens), 2, num_kv_heads, head_size, dtype=dtype)
    kv.uniform_(-1e-3, 1e-3)
    key, value = kv.unbind(dim=1)

    if kv_cache_dtype == "auto":
        cache_dtype = dtype
    else:
        cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[kv_cache_dtype]
    k_cache = torch.zeros(
        cache_size, block_size, num_kv_heads, head_size, dtype=cache_dtype
    )
    v_cache = torch.zeros(
        cache_size, block_size, num_kv_heads, head_size, dtype=cache_dtype
    )
    values = torch.arange(0, cache_size, dtype=torch.int32)
    values = values[torch.randperm(cache_size)]
    block_table = values[: BS * max_block_per_request].view(BS, max_block_per_request)
    b_seq_len = torch.tensor(seq_lens, dtype=torch.int32)
    b_start_loc = torch.cumsum(torch.tensor([0] + query_lens), dim=0).to(torch.int32)
    max_input_len = MAX_SEQ_LEN
    b_seq_start_loc = torch.cumsum(torch.tensor([0] + seq_lens[:-1]), dim=0).to(
        torch.int32
    )
    # Unlike the dense test, write the WHOLE sequence (context + current chunk)
    # into the paged cache, since the current chunk is read back from the cache.
    for i in range(BS):
        cur = 0
        block_id = 0
        while cur < seq_lens[i]:
            start_loc = b_seq_start_loc[i] + cur
            if cur + block_size > seq_lens[i]:
                end_loc = b_seq_start_loc[i] + seq_lens[i]
            else:
                end_loc = start_loc + block_size
            start_slot = block_table[i, block_id] * block_size
            end_slot = start_slot + end_loc - start_loc
            k_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
                key[start_loc:end_loc]
            )
            v_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
                value[start_loc:end_loc]
            )
            cur += block_size
            block_id += 1
    # transpose to the paged cache layouts the kernel expects:
    #   K_cache[num_blocks, num_kv_heads, head_size/8, block_size, 8]
    #   V_cache[num_blocks, num_kv_heads, head_size, block_size]
    k_cache = (
        k_cache.view(-1, block_size, num_kv_heads, head_size // 8, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )
    v_cache = (
        v_cache.view(-1, block_size, num_kv_heads, head_size)
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    k_scale = v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    interleaved_v_pack_factor = 0
    if interleave_v:
        # Rewrite the V cache into the interleaved layout (same 4D shape).
        interleaved_v_pack_factor = 16 // v_cache.element_size()
        x_v = interleaved_v_pack_factor
        v_cache = (
            v_cache.view(cache_size, num_kv_heads, head_size, block_size // x_v, x_v)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(cache_size, num_kv_heads, head_size, block_size)
        )

    # Cached-K/V path: current-chunk k and v are None.
    context_attention_fwd(
        query,
        None,
        None,
        output,
        kv_cache_dtype,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        MAX_CTX_LEN,
        max_input_len,
        k_scale,
        v_scale,
        sliding_window=0,
        interleaved_v_pack_factor=interleaved_v_pack_factor,
    )
    torch.accelerator.synchronize()

    scale = float(1.0 / (head_size**0.5))

    query_sdpa = query.view(num_tokens, num_kv_heads, num_queries_per_kv, head_size)
    query_sdpa = query_sdpa.permute(1, 2, 0, 3).reshape(
        1, num_heads, num_tokens, head_size
    )
    key_sdpa = key[:, :, None, :].expand(
        key.shape[0], num_kv_heads, num_queries_per_kv, key.shape[-1]
    )
    key_sdpa = key_sdpa.permute(1, 2, 0, 3).reshape(
        1, num_heads, sum(seq_lens), head_size
    )
    value_sdpa = value[:, :, None, :].expand(
        value.shape[0], num_kv_heads, num_queries_per_kv, value.shape[-1]
    )
    value_sdpa = value_sdpa.permute(1, 2, 0, 3).reshape(
        1, num_heads, sum(seq_lens), head_size
    )

    attn_mask = create_causal_attention_mask_for_sdpa(
        query_lens, seq_lens, 0, device=device, dtype=dtype
    )
    output_ref = F.scaled_dot_product_attention(
        query_sdpa,
        key_sdpa,
        value_sdpa,
        attn_mask=attn_mask,
        dropout_p=0.0,
        scale=scale,
    )
    output_ref = output_ref.view(num_heads, num_tokens, head_size)
    output_ref = output_ref.permute(1, 0, 2).contiguous()
    atol = 1e-3 if "fp8" in kv_cache_dtype else 1e-4
    torch.testing.assert_close(output, output_ref, atol=atol, rtol=0)


@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("interleave_v", [False, True])
@torch.inference_mode()
def test_contexted_kv_attention_cached_kv_block_table_boundary(
    device: str, interleave_v: bool
) -> None:
    # Boundary guard for the KV_FROM_CACHE block-table load. With an
    # exact-sized block table (row length == number of blocks for the
    # sequence) and a query that ends the sequence, the last K/V tile has
    # padded lanes whose absolute positions step past the sequence end. Those
    # lanes must not read a block-table entry past this batch's row.
    #
    # seq_len is a whole number of blocks, so bn_logical for a padded lane
    # lands exactly on num_blocks (one past the last valid row entry), and
    # query_len is not tile-aligned so the overshoot is actually exercised.
    # The result must still match a dense causal SDPA reference.
    set_random_seed(0)
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)

    dtype = torch.float16
    kv_cache_dtype = "auto"
    num_heads = 4
    num_queries_per_kv = 1
    num_kv_heads = num_heads // num_queries_per_kv
    head_size = 32
    block_size = 32
    num_blocks = 4
    seq_len = num_blocks * block_size  # 128 == exact multiple of block_size
    query_len = 99  # < seq_len and not a multiple of the kernel tile

    query = torch.empty(query_len, num_heads, head_size, dtype=dtype)
    query.uniform_(-1e-3, 1e-3)
    output = torch.empty(query_len, num_heads, head_size, dtype=dtype)

    kv = torch.empty(seq_len, 2, num_kv_heads, head_size, dtype=dtype)
    kv.uniform_(-1e-3, 1e-3)
    key, value = kv.unbind(dim=1)

    k_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_size, dtype=dtype)
    v_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_size, dtype=dtype)
    # Exact-sized block table: row length == num_blocks (identity mapping).
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, num_blocks)
    b_seq_len = torch.tensor([seq_len], dtype=torch.int32)
    b_start_loc = torch.tensor([0, query_len], dtype=torch.int32)

    # Write the whole sequence (context + current chunk) into the paged cache.
    for cur in range(0, seq_len, block_size):
        block_id = cur // block_size
        end = min(cur + block_size, seq_len)
        start_slot = block_table[0, block_id] * block_size
        end_slot = start_slot + (end - cur)
        k_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
            key[cur:end]
        )
        v_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
            value[cur:end]
        )

    k_cache = (
        k_cache.view(-1, block_size, num_kv_heads, head_size // 8, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )
    v_cache = (
        v_cache.view(-1, block_size, num_kv_heads, head_size)
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    k_scale = v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    interleaved_v_pack_factor = 0
    if interleave_v:
        # Rewrite the V cache into the interleaved layout (same 4D shape).
        interleaved_v_pack_factor = 16 // v_cache.element_size()
        x_v = interleaved_v_pack_factor
        v_cache = (
            v_cache.view(num_blocks, num_kv_heads, head_size, block_size // x_v, x_v)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(num_blocks, num_kv_heads, head_size, block_size)
        )

    # Cached-K/V path: current-chunk k and v are None.
    context_attention_fwd(
        query,
        None,
        None,
        output,
        kv_cache_dtype,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        seq_len,
        query_len,
        k_scale,
        v_scale,
        sliding_window=0,
        interleaved_v_pack_factor=interleaved_v_pack_factor,
    )
    torch.accelerator.synchronize()

    scale = float(1.0 / (head_size**0.5))
    query_sdpa = query.view(query_len, num_kv_heads, num_queries_per_kv, head_size)
    query_sdpa = query_sdpa.permute(1, 2, 0, 3).reshape(
        1, num_heads, query_len, head_size
    )
    key_sdpa = key[:, :, None, :].expand(
        seq_len, num_kv_heads, num_queries_per_kv, head_size
    )
    key_sdpa = key_sdpa.permute(1, 2, 0, 3).reshape(1, num_heads, seq_len, head_size)
    value_sdpa = value[:, :, None, :].expand(
        seq_len, num_kv_heads, num_queries_per_kv, head_size
    )
    value_sdpa = value_sdpa.permute(1, 2, 0, 3).reshape(
        1, num_heads, seq_len, head_size
    )

    attn_mask = create_causal_attention_mask_for_sdpa(
        [query_len], [seq_len], 0, device=device, dtype=dtype
    )
    output_ref = F.scaled_dot_product_attention(
        query_sdpa,
        key_sdpa,
        value_sdpa,
        attn_mask=attn_mask,
        dropout_p=0.0,
        scale=scale,
    )
    output_ref = output_ref.view(num_heads, query_len, head_size)
    output_ref = output_ref.permute(1, 0, 2).contiguous()
    torch.testing.assert_close(output, output_ref, atol=1e-4, rtol=0)


@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_contexted_kv_attention_cached_kv_alibi_unsupported(device: str) -> None:
    # The cached-K/V (k=None) path is not supported together with ALiBi; the
    # entry point must reject it up-front with a clear NotImplementedError
    # rather than launching the kernel with an unsupported combination.
    set_random_seed(0)
    torch.set_default_device(device)
    torch.accelerator.set_device_index(device)

    num_heads = 4
    num_kv_heads = 4
    head_size = 16
    x = 8
    block_size = 16
    num_blocks = 4
    query_len = 8

    query = torch.empty(query_len, num_heads, head_size, dtype=torch.float16)
    query.uniform_(-1e-3, 1e-3)
    output = torch.empty_like(query)
    k_cache = torch.zeros(
        num_blocks, num_kv_heads, head_size // x, block_size, x, dtype=torch.float16
    )
    v_cache = torch.zeros(
        num_blocks, num_kv_heads, head_size, block_size, dtype=torch.float16
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(1, num_blocks)
    b_seq_len = torch.tensor([query_len], dtype=torch.int32)
    b_start_loc = torch.tensor([0, query_len], dtype=torch.int32)
    k_scale = v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    alibi_slopes = torch.ones(num_heads, dtype=torch.float32, device=device)

    with pytest.raises(NotImplementedError):
        context_attention_fwd(
            query,
            None,
            None,
            output,
            "auto",
            k_cache,
            v_cache,
            block_table,
            b_start_loc,
            b_seq_len,
            query_len,
            query_len,
            k_scale,
            v_scale,
            alibi_slopes=alibi_slopes,
        )


@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_queries_per_kv", NUM_QUERIES_PER_KV)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("interleave_v", [False, True])
@torch.inference_mode()
def test_contexted_kv_attention_alibi(
    num_heads: int,
    num_queries_per_kv: int,
    head_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    device: str,
    op: Callable,
    interleave_v: bool,
    block_size: int = 32,
) -> None:
    if "fp8" in kv_cache_dtype and not current_platform.has_device_capability(89):
        pytest.skip(
            "Triton limitation: fp8e4nv data type is not supported on CUDA arch < 89"
        )

    if (
        current_platform.is_rocm()
        and op is chunked_prefill_paged_decode
        and kv_cache_dtype == "fp8_e5m2"
    ):
        pytest.skip("ROCm custom paged attention does not support fp8_e5m2 KV cache")

    set_random_seed(0)
    torch.set_default_device(device)

    # Need this, otherwise when we capture the graph the process
    # for GPU 1 would run on both GPU0 and GPU1 and things would hang
    #
    # see also similar issue: https://github.com/Dao-AILab/flash-attention/issues/523
    torch.accelerator.set_device_index(device)

    def _get_alibi_slopes(total_num_heads: int) -> torch.Tensor:
        # Fork from: vllm/vllm/model_executor/models/bloom.py#L44
        closest_power_of_2 = 2 ** math.floor(math.log2(total_num_heads))
        base = torch.tensor(
            2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3))),
            dtype=torch.float32,
        )
        powers = torch.arange(1, 1 + closest_power_of_2, dtype=torch.int32)
        slopes = torch.pow(base, powers)

        if closest_power_of_2 != total_num_heads:
            extra_base = torch.tensor(
                2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3))),
                dtype=torch.float32,
            )
            num_remaining_heads = min(
                closest_power_of_2, total_num_heads - closest_power_of_2
            )
            extra_powers = torch.arange(
                start=1, end=1 + 2 * num_remaining_heads, step=2, dtype=torch.int32
            )
            slopes = torch.cat([slopes, torch.pow(extra_base, extra_powers)], dim=0)
        return slopes

    alibi_slopes = _get_alibi_slopes(num_heads).to(device)

    MAX_SEQ_LEN = 1024
    MAX_CTX_LEN = 1024
    BS = 10
    cache_size = 640
    max_block_per_request = 64
    query_lens = [random.randint(16, MAX_SEQ_LEN) for _ in range(BS)]
    ctx_lens = [random.randint(16, MAX_CTX_LEN) for _ in range(BS)]
    seq_lens = [a + b for a, b in zip(query_lens, ctx_lens)]
    num_kv_heads = num_heads // num_queries_per_kv

    num_tokens = sum(query_lens)
    query = torch.empty(num_tokens, num_heads, head_size, dtype=dtype)
    query.uniform_(-1e-3, 1e-3)
    output = torch.empty(num_tokens, num_heads, head_size, dtype=dtype)

    kv = torch.empty(sum(seq_lens), 2, num_kv_heads, head_size, dtype=dtype)
    kv.uniform_(-1e-3, 1e-3)
    key, value = kv.unbind(dim=1)
    if kv_cache_dtype == "auto":
        cache_dtype = dtype
    else:
        cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[kv_cache_dtype]
    k_cache = torch.zeros(
        cache_size, block_size, num_kv_heads, head_size, dtype=cache_dtype
    )
    v_cache = torch.zeros(
        cache_size, block_size, num_kv_heads, head_size, dtype=cache_dtype
    )
    k = torch.zeros(sum(query_lens), num_kv_heads, head_size, dtype=dtype)
    v = torch.zeros(sum(query_lens), num_kv_heads, head_size, dtype=dtype)
    values = torch.arange(0, cache_size, dtype=torch.int32)
    values = values[torch.randperm(cache_size)]
    block_table = values[: BS * max_block_per_request].view(BS, max_block_per_request)
    b_seq_len = torch.tensor(seq_lens, dtype=torch.int32)
    b_ctx_len = torch.tensor(ctx_lens, dtype=torch.int32)
    b_start_loc = torch.cumsum(torch.tensor([0] + query_lens), dim=0).to(torch.int32)
    max_input_len = MAX_SEQ_LEN
    # copy kv to cache
    b_seq_start_loc = torch.cumsum(torch.tensor([0] + seq_lens[:-1]), dim=0).to(
        torch.int32
    )
    for i in range(BS):
        for j in range(query_lens[i]):
            k[b_start_loc[i] + j].copy_(key[b_seq_start_loc[i] + b_ctx_len[i] + j])
            v[b_start_loc[i] + j].copy_(value[b_seq_start_loc[i] + b_ctx_len[i] + j])
        cur_ctx = 0
        block_id = 0
        while cur_ctx < b_ctx_len[i]:
            start_loc = b_seq_start_loc[i] + cur_ctx
            if cur_ctx + block_size > b_ctx_len[i]:
                end_loc = b_seq_start_loc[i] + b_ctx_len[i]
            else:
                end_loc = start_loc + block_size
            start_slot = block_table[i, block_id] * block_size
            end_slot = start_slot + end_loc - start_loc
            k_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
                key[start_loc:end_loc]
            )
            v_cache.view(-1, num_kv_heads, head_size)[start_slot:end_slot].copy_(
                value[start_loc:end_loc]
            )
            cur_ctx += block_size
            block_id += 1
    # transpose K_cache[num_blocks, block_size, num_kv_heads, head_size]
    # to K_cache[num_blocks, num_kv_heads, head_size/8, block_size, 8]
    k_cache = (
        k_cache.view(-1, block_size, num_kv_heads, head_size // 8, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )
    # transpose V_cache[num_blocks, block_size, num_kv_heads, head_size]
    # to V_cache[num_blocks, num_kv_heads, head_size, block_size]
    v_cache = (
        v_cache.view(-1, block_size, num_kv_heads, head_size)
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    k_scale = v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    extra_op_kwargs = {}
    if interleave_v:
        # Rewrite the V cache into the interleaved layout (same 4D shape). Both
        # context_attention_fwd (prefill) and kernel_paged_attention_2d (decode)
        # read it back interleaved.
        x_v = 16 // v_cache.element_size()
        v_cache = (
            v_cache.view(cache_size, num_kv_heads, head_size, block_size // x_v, x_v)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(cache_size, num_kv_heads, head_size, block_size)
        )
        if op is context_attention_fwd:
            extra_op_kwargs["interleaved_v_pack_factor"] = x_v
        else:
            extra_op_kwargs["use_interleaved_v_cache"] = True

    # Warm up the Triton kernel by calling it once before actually measuring
    # generation time
    op(
        query,
        k,
        v,
        output,
        kv_cache_dtype,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        MAX_CTX_LEN,
        max_input_len,
        k_scale,
        v_scale,
        alibi_slopes=alibi_slopes,
        **extra_op_kwargs,
    )
    torch.accelerator.synchronize()
    start_time = time.time()
    op(
        query,
        k,
        v,
        output,
        kv_cache_dtype,
        k_cache,
        v_cache,
        block_table,
        b_start_loc,
        b_seq_len,
        MAX_CTX_LEN,
        max_input_len,
        k_scale,
        v_scale,
        alibi_slopes=alibi_slopes,
        **extra_op_kwargs,
    )
    torch.accelerator.synchronize()
    end_time = time.time()
    print(f"triton Time: {(end_time - start_time) * 1000:.2f} ms")
    scale = float(1.0 / (head_size**0.5))

    # Prepare query, key, value for SDPA
    # Expand key and value for GQA/MQA to match query heads
    key_expanded = key[:, :, None, :].expand(
        key.shape[0], num_kv_heads, num_queries_per_kv, key.shape[-1]
    )
    value_expanded = value[:, :, None, :].expand(
        value.shape[0], num_kv_heads, num_queries_per_kv, value.shape[-1]
    )

    output_ref = torch.empty_like(output)

    torch.accelerator.synchronize()
    start_time = time.time()

    query_start = 0
    key_start = 0
    for query_len, seq_len in zip(query_lens, seq_lens):
        query_end = query_start + query_len
        key_end = key_start + seq_len

        # Get query, key, value for this sequence
        q = query[query_start:query_end]  # [query_len, num_heads, head_size]
        k = key_expanded[
            key_start:key_end
        ]  # [seq_len, num_kv_heads, num_queries_per_kv, head_size]
        v = value_expanded[
            key_start:key_end
        ]  # [seq_len, num_kv_heads, num_queries_per_kv, head_size]

        # Reshape for SDPA: (batch=1, num_heads, seq_len, head_size)
        q_sdpa = q.view(query_len, num_kv_heads, num_queries_per_kv, head_size)
        q_sdpa = (
            q_sdpa.permute(1, 2, 0, 3)
            .reshape(1, num_heads, query_len, head_size)
            .contiguous()
        )

        k_sdpa = (
            k.permute(1, 2, 0, 3).reshape(1, num_heads, seq_len, head_size).contiguous()
        )
        v_sdpa = (
            v.permute(1, 2, 0, 3).reshape(1, num_heads, seq_len, head_size).contiguous()
        )

        # Create ALiBi causal mask for this sequence using utility function
        alibi_mask = create_alibi_causal_mask(
            query_len, seq_len, alibi_slopes, device, dtype
        )

        # Compute attention
        out = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=alibi_mask,
            dropout_p=0.0,
            scale=scale,
        )

        # Reshape output back to [query_len, num_heads, head_size]
        out = out.view(num_heads, query_len, head_size).permute(1, 0, 2)
        output_ref[query_start:query_end].copy_(out)

        query_start = query_end
        key_start = key_end

    torch.accelerator.synchronize()
    end_time = time.time()
    print(f"PyTorch SDPA Time: {(end_time - start_time) * 1000:.2f} ms")
    atol = 1e-3 if "fp8" in kv_cache_dtype else 1e-6
    torch.testing.assert_close(output, output_ref, atol=atol, rtol=0)


# These tests are optional to only run when explicitly invoked
#
# pytest -v -s --optional \
# tests/kernels/test_prefix_prefill.py::test_contexted_kv_attention_f32
#
# These tests are useful to test model dtype float32 on Turing devices.
# We skip them to not increase the time when running tests on CI
@pytest.mark.optional
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_queries_per_kv", NUM_QUERIES_PER_KV)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("sliding_window", SLIDING_WINDOW)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("interleave_v", [False, True])
@torch.inference_mode()
def test_contexted_kv_attention_f32(
    num_heads: int,
    num_queries_per_kv: int,
    head_size: int,
    sliding_window: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    device: str,
    op: Callable,
    interleave_v: bool,
) -> None:
    test_contexted_kv_attention(
        num_heads,
        num_queries_per_kv,
        head_size,
        sliding_window,
        dtype,
        kv_cache_dtype,
        device,
        op,
        interleave_v=interleave_v,
    )


@pytest.mark.optional
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_queries_per_kv", NUM_QUERIES_PER_KV)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("interleave_v", [False, True])
@torch.inference_mode()
def test_contexted_kv_attention_alibi_f32(
    num_heads: int,
    num_queries_per_kv: int,
    head_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    device: str,
    op: Callable,
    interleave_v: bool,
) -> None:
    test_contexted_kv_attention_alibi(
        num_heads,
        num_queries_per_kv,
        head_size,
        dtype,
        kv_cache_dtype,
        device,
        op,
        interleave_v=interleave_v,
    )


# Hybrid mamba + full-attention models get a non-power-of-2 attention page.
NONSTANDARD_BLOCK_SIZE_SHAPES = [
    (64, 1, 128, 544),
    (8, 4, 256, 1040),
    (8, 4, 256, 1056),
    # gfx12, KV cache < 2 GiB: GPU memory fault with the default
    # 4-warp / 2-stage decode launch (#62697).
    (32, 4, 128, 528),
]


@pytest.mark.parametrize(
    "num_heads,num_queries_per_kv,head_size,block_size", NONSTANDARD_BLOCK_SIZE_SHAPES
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("interleave_v", [False, True])
@torch.inference_mode()
def test_qwen3_nonstandard_block_size(
    num_heads: int,
    num_queries_per_kv: int,
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
    device: str,
    op: Callable,
    interleave_v: bool,
) -> None:
    """Non-power-of-2 pages must match, even when a tile straddles a page."""
    if not current_platform.is_rocm():
        pytest.skip("Non-power-of-2 block sizes are only exercised on ROCm CI.")

    test_contexted_kv_attention(
        num_heads=num_heads,
        num_queries_per_kv=num_queries_per_kv,
        head_size=head_size,
        block_size=block_size,
        sliding_window=0,
        dtype=dtype,
        kv_cache_dtype="auto",
        device=device,
        op=op,
        interleave_v=interleave_v,
    )


def _sinks_test_device() -> str:
    if torch.accelerator.is_available():
        return f"{current_platform.device_type}:0"
    return "cpu"


def _make_paged_sinks_batch(
    *,
    device: str,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_size: int = 16,
    block_size: int = 16,
    query_len: int = 4,
    ctx_len: int = 8,
    dtype: torch.dtype = torch.float16,
) -> dict:
    """Build a single-sequence paged batch for sinks validation tests."""
    seq_len = ctx_len + query_len
    x = 8
    num_blocks = (seq_len + block_size - 1) // block_size

    query = torch.empty(query_len, num_heads, head_size, dtype=dtype, device=device)
    query.uniform_(-1e-1, 1e-1)
    key = torch.empty(seq_len, num_kv_heads, head_size, dtype=dtype, device=device)
    key.uniform_(-1e-1, 1e-1)
    value = torch.empty(seq_len, num_kv_heads, head_size, dtype=dtype, device=device)
    value.uniform_(-1e-1, 1e-1)
    output = torch.full_like(query, float("nan"))

    k_cache = torch.zeros(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype, device=device
    )
    v_cache = torch.zeros(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype, device=device
    )
    for tok in range(seq_len):
        k_cache[tok // block_size, tok % block_size].copy_(key[tok])
        v_cache[tok // block_size, tok % block_size].copy_(value[tok])
    k_cache = (
        k_cache.view(num_blocks, block_size, num_kv_heads, head_size // x, x)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )
    v_cache = (
        v_cache.view(num_blocks, block_size, num_kv_heads, head_size)
        .permute(0, 2, 3, 1)
        .contiguous()
    )

    return {
        "query": query,
        "key": key,
        "value": value,
        "output": output,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "block_table": torch.arange(num_blocks, dtype=torch.int32, device=device).view(
            1, num_blocks
        ),
        "b_start_loc": torch.tensor([0, query_len], dtype=torch.int32, device=device),
        "b_seq_len": torch.tensor([seq_len], dtype=torch.int32, device=device),
        "k_scale": torch.tensor(1.0, dtype=torch.float32, device=device),
        "v_scale": torch.tensor(1.0, dtype=torch.float32, device=device),
        "max_seq_len": seq_len,
        "max_query_len": query_len,
        "query_lens": [query_len],
        "seq_lens": [seq_len],
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_size": head_size,
    }


def _call_attn_op(op: Callable, batch: dict, sinks: torch.Tensor | None) -> None:
    op(
        batch["query"],
        batch["key"][-batch["max_query_len"] :],
        batch["value"][-batch["max_query_len"] :],
        batch["output"],
        "auto",
        batch["k_cache"],
        batch["v_cache"],
        batch["block_table"],
        batch["b_start_loc"],
        batch["b_seq_len"],
        batch["max_seq_len"],
        batch["max_query_len"],
        batch["k_scale"],
        batch["v_scale"],
        sinks=sinks,
    )


def _ref_attention_with_sinks(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_lens: list[int],
    seq_lens: list[int],
    sinks: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Causal attention with a per-head sink logit in the softmax denominator."""
    num_heads = query.shape[1]
    num_kv_heads = key.shape[1]
    num_queries_per_kv = num_heads // num_kv_heads
    outputs = []
    q_start = 0
    k_start = 0
    for query_len, seq_len in zip(query_lens, seq_lens):
        q = query[q_start : q_start + query_len].float()
        k = key[k_start : k_start + seq_len]
        v = value[k_start : k_start + seq_len]
        k = (
            k[:, :, None, :]
            .expand(-1, num_kv_heads, num_queries_per_kv, -1)
            .reshape(seq_len, num_heads, -1)
            .float()
        )
        v = (
            v[:, :, None, :]
            .expand(-1, num_kv_heads, num_queries_per_kv, -1)
            .reshape(seq_len, num_heads, -1)
            .float()
        )
        scores = torch.einsum("qhd,khd->hqk", q, k) * scale
        q_pos = torch.arange(seq_len - query_len, seq_len, device=query.device)
        k_pos = torch.arange(seq_len, device=query.device)
        causal = k_pos[None, :] <= q_pos[:, None]
        scores = scores.masked_fill(~causal[None, :, :], float("-inf"))
        sink = sinks.float()[:, None, None].expand(-1, query_len, 1)
        probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
        out = torch.einsum("hqk,khd->qhd", probs, v)
        outputs.append(out.to(query.dtype))
        q_start += query_len
        k_start += seq_len
    return torch.cat(outputs, dim=0)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("query_len", [1, 4])
@pytest.mark.parametrize("sinks_len", [4, 9])
@torch.inference_mode()
def test_sinks_length_must_match_query_heads(
    op: Callable, query_len: int, sinks_len: int
) -> None:
    """Short or otherwise mismatched sinks must fail before the kernel reads OOB."""
    set_random_seed(0)
    device = _sinks_test_device()
    batch = _make_paged_sinks_batch(device=device, query_len=query_len)
    sinks = torch.randn(sinks_len, dtype=torch.float32, device=device)

    with pytest.raises(AssertionError, match="Sinks must be num_query_heads size"):
        _call_attn_op(op, batch, sinks)


@pytest.mark.skipif(
    not torch.accelerator.is_available(),
    reason="Valid sinks kernels require a GPU",
)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("query_len", [1, 4])
@torch.inference_mode()
def test_valid_sinks_match_reference(op: Callable, query_len: int) -> None:
    """Sinks of length num_query_heads must keep producing correct attention."""
    set_random_seed(0)
    device = _sinks_test_device()
    torch.accelerator.set_device_index(device)
    batch = _make_paged_sinks_batch(device=device, query_len=query_len)
    sinks = torch.linspace(-1.0, 1.0, batch["num_heads"], device=device)

    _call_attn_op(op, batch, sinks)
    torch.accelerator.synchronize()

    scale = float(1.0 / (batch["head_size"] ** 0.5))
    output_ref = _ref_attention_with_sinks(
        batch["query"],
        batch["key"],
        batch["value"],
        batch["query_lens"],
        batch["seq_lens"],
        sinks,
        scale,
    )
    torch.testing.assert_close(batch["output"], output_ref, atol=1e-3, rtol=1e-3)
