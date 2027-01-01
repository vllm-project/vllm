# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 x FP8 causal prefill/extend attention over the paged FP8 e4m3 KV cache on
gfx950, for layers with head size 64 or 128 and a power-of-two number of query heads
per KV head up to 32, including sliding-window layers (the window is applied
in-kernel). The kernel is `flydsl_kernels.fp8_extend`.

The softmax probabilities P are formed in FP8 either with exp2 or, in exp-free
mode, as FP8 codes computed directly from the log2-domain score (a piecewise-linear
approximation of 2^x). P is encoded relative to the running row maximum, scaled
so that P there is 2^`P_MAX_LOG2`; keys far enough below the maximum round to zero.
"""

import functools

import torch

from vllm.logger import init_logger
from vllm.utils.platform_utils import num_compute_units

logger = init_logger(__name__)

HEAD_SIZES = (64, 128)
# Query heads per KV head the kernel handles: a wave holds 32 query columns, so the
# ratio must divide 32.
GQA_RATIOS = (1, 2, 4, 8, 16, 32)
# Full-attention layer shapes whose kernels are compiled.
_compiled: set[tuple] = set()
# log2 of P at the running maximum, on every layer and in both softmax modes (P is
# scaled to 256 there, as in FlashAttention-3's FP8 path). exp2 P underflows
# P_MAX_LOG2 + 10 = 18 octaves below the maximum, the exp-free codes
# P_MAX_LOG2 + 55.5 / 8 = 14.9375 octaves below it (code 8 P_MAX_LOG2 + 56 = 120 at the
# maximum, under the largest finite code 126 = 448).
P_MAX_LOG2 = 8.0


def supports_layer(
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    sliding_window: int,
    exp_free: bool,
    dtype: torch.dtype,
) -> bool:
    """Whether a layer has the shape and the query dtype (BF16 or FP16) the kernel
    handles on gfx950 (the caller checks the KV cache dtype and the absence of
    ALiBi / sinks / soft cap) and the kernel variant compiles and runs. Evaluated
    once per layer; warns once and returns False when FlyDSL is unavailable or the
    variant fails, and the layer then keeps the other FP8-query (full attention) or
    16-bit-query (sliding window) prefill path."""
    from vllm.platforms.rocm import on_gfx950

    if not (
        on_gfx950()
        and dtype in (torch.bfloat16, torch.float16)
        and head_size in HEAD_SIZES
        and num_heads % num_kv_heads == 0
        and num_heads // num_kv_heads in GQA_RATIOS
    ):
        return False
    try:
        _validate(
            sliding_window > 0, exp_free, num_heads // num_kv_heads, head_size, dtype
        )
    except Exception as e:
        logger.warning_once(
            "FlyDSL FP8 extend attention (%s, %s) is unavailable, so its "
            "layers keep the other prefill path: %s",
            "exp-free softmax" if exp_free else "exp2 softmax",
            "sliding window" if sliding_window > 0 else "full attention",
            e,
        )
        return False
    return True


def _fly():
    from vllm.v1.attention.ops.flydsl_kernels import fp8_extend

    return fp8_extend


@functools.cache
def _validate(
    windowed: bool, exp_free: bool, gqa: int, head_size: int, dtype: torch.dtype
) -> None:
    """Compile and run the kernel variant once on a tiny batch (one request, one KV
    head), whole and split, and check its output against float32 attention, so a FlyDSL
    or compiler problem shows up when the model is built instead of on the first
    prefill."""
    device = torch.device("cuda", torch.accelerator.current_device_index())
    gen = torch.Generator(device=device).manual_seed(0)
    num_new, num_cached, page = 16, 32, 16
    seq_len = num_cached + num_new
    pool = torch.randn(
        (seq_len // page, 1, page, 2 * head_size), generator=gen, device=device
    ).to(torch.float8_e4m3fn)
    key_cache = pool[..., :head_size].transpose(1, 2)
    value_cache = pool[..., head_size:].transpose(1, 2)
    query = torch.randn((num_new, gqa, head_size), generator=gen, device=device).to(
        dtype
    )
    one = torch.ones(1, device=device)
    window = 24 if windowed else 0
    k = key_cache.reshape(seq_len, head_size).float()
    v = value_cache.reshape(seq_len, head_size).float()
    scores = torch.einsum("thd,kd->thk", query.float(), k) * head_size**-0.5
    pos = torch.arange(seq_len, device=device)
    qpos = num_cached + torch.arange(num_new, device=device)[:, None]
    visible = pos <= qpos
    if window:
        visible &= pos > qpos - window
    scores = scores.masked_fill(~visible[:, None, :], float("-inf"))
    expected = torch.einsum("thk,kd->thd", scores.softmax(-1), v)
    for splits in (1,) if windowed else (1, 2):
        output = torch.empty_like(query)
        extend(
            query,
            key_cache,
            value_cache,
            output,
            torch.tensor([0, num_new], dtype=torch.int32, device=device),
            torch.tensor([seq_len], dtype=torch.int32, device=device),
            torch.arange(seq_len // page, dtype=torch.int32, device=device)[None],
            one,
            one,
            one,
            head_size**-0.5,
            window,
            seq_len,
            exp_free,
            splits,
        )
        error = (output.float() - expected).norm() / expected.norm()
        if not error < 0.1:
            raise RuntimeError(f"relative L2 error {error.item():.3g} on a test batch")


def extend(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    softmax_scale: float,
    sliding_window: int,
    max_seq_len: int,
    exp_free: bool = False,
    splits: int | None = None,
) -> None:
    """Causal attention of each request's new tokens (`query`, BF16 or FP16
    `[tokens, heads, head_size]`, rows `cu_seqlens_q`) over its `seq_lens` cached
    tokens, the new ones included; writes `output` (the query's dtype and shape).
    `key_cache` / `value_cache` are `[pages, page, kv_heads, head_size]` FP8 e4m3
    views, pages of a multiple of 16 tokens; the scales are one-element tensors
    (`q_scale` is the static scale the query is quantized with). `sliding_window`
    > 0 limits each query to its last `sliding_window` keys. `max_seq_len`: the longest
    of `seq_lens`. `exp_free`: FP8 codes from the log2 domain instead of exp2. `splits`:
    parts of the key range on full-attention layers (default: `pick_splits`); every
    query row must then belong to a request."""
    num_tokens = query.shape[0]
    head_size = key_cache.shape[3]
    q = query.view(num_tokens, -1, head_size)
    out = output.view(num_tokens, -1, head_size)
    assert (
        head_size in HEAD_SIZES
        and q.dtype in (torch.bfloat16, torch.float16)
        and out.dtype == q.dtype
        and q.stride(2) == 1
        and q.stride(1) == head_size
        and out.stride(2) == 1
        and out.stride(1) == head_size
        and key_cache.dtype == torch.float8_e4m3fn
        and value_cache.dtype == torch.float8_e4m3fn
        and key_cache.stride() == value_cache.stride()
        and key_cache.stride(3) == 1
        and key_cache.shape[1] % 16 == 0
        and q.shape[1] // key_cache.shape[2] in GQA_RATIOS
        and q.shape[1] % key_cache.shape[2] == 0
        and block_table.stride(1) == 1
        and seq_lens.is_contiguous()
        and cu_seqlens_q.is_contiguous()
        and seq_lens.numel() == block_table.shape[0] == cu_seqlens_q.numel() - 1
    )
    window = max(sliding_window, 0)
    kv_heads = key_cache.shape[2]
    cu_seqlens_q = cu_seqlens_q.to(torch.int32)
    fly = _fly()

    def run(q, out, cu_seqlens_q, splits):
        fly.fp8_extend_attention(
            q,
            key_cache,
            value_cache,
            out,
            cu_seqlens_q,
            seq_lens.to(torch.int32),
            block_table.to(torch.int32),
            q_scale.reshape(1).to(torch.float32),
            k_scale.reshape(1).to(torch.float32),
            v_scale.reshape(1).to(torch.float32),
            softmax_scale,
            window=window,
            bias=P_MAX_LOG2,
            exp_free=exp_free,
            splits=splits,
        )

    if window:
        run(q, out, cu_seqlens_q, 1)
        return
    # The first call of a layer shape runs every form on a few rows (their output is
    # overwritten below), so that none is compiled later, when the first long prompt
    # with few new tokens arrives.
    shape = (q.shape[1:], q.dtype, key_cache.shape[1:], key_cache.stride(), exp_free)
    if shape not in _compiled:
        _compiled.add(shape)
        rows = min(num_tokens, 16)
        for forms in (1, 2, 4, 8, 16):
            run(q[:rows], out[:rows], cu_seqlens_q.clamp(max=rows), forms)
    if splits is None:
        splits = fly.pick_splits(
            num_tokens,
            seq_lens.numel(),
            kv_heads,
            q.shape[1] // kv_heads,
            head_size,
            max_seq_len,
            exp_free,
            num_compute_units(q.device.index),
        )
    run(q, out, cu_seqlens_q, splits)
