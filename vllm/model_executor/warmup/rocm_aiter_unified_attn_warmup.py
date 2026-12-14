# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile AITER unified attention's launch variants before serving.

AITER's `unified_attention` launcher picks the kernel, the KV split and the tile
config from the batch (requests, query tokens, longest query and context), and
each pick is a separate Triton compile. Graph capture records few of them, so
eager steps (mixed batches, batches above the capture sizes, long contexts)
reached the rest while serving and compiled them there, 0.5-1.4 s each.

A backend that calls the launcher exposes the cache views and the call it serves
with, `attention_kv_views(kv_cache)` and `causal_attention(layer, query,
key_cache, value_cache, output, cu_seqlens_q, max_seqlen_q, seqused_k,
max_seqlen_k, block_table)`, and registers each layer whose batches can reach
it. The warmup makes that call over the batches the scheduler can build, with
Triton launches turned into compiles: the cost is the compiles plus the
launcher's host time per batch, and no batch reads the cache.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from vllm.config import VllmConfig
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import max_decode_query_len


@contextmanager
def _compile_only() -> Iterator[None]:
    """Make Triton launches compile without running.

    `JITFunction.run(..., warmup=True)` builds the variant the arguments select
    (constexprs, integer and pointer specialization) and returns before the
    launch. Gluon kernels share `JITFunction.run`.
    """
    from triton.runtime.jit import JITFunction

    run = JITFunction.run

    def compile_only(self, *args, **kwargs):
        kwargs["warmup"] = True
        return run(self, *args, **kwargs)

    JITFunction.run = compile_only
    try:
        yield
    finally:
        JITFunction.run = run


def _lengths(lo: int, hi: int) -> list[int]:
    """Each power of two in [lo, hi], one past it, and hi: where the launcher's
    size thresholds flip."""
    lengths = {hi}
    p = 1
    while p <= hi:
        lengths.update((p, p + 1))
        p *= 2
    return sorted(n for n in lengths if lo <= n <= hi)


def _powers_of_two(lo: int, hi: int) -> list[int]:
    """Each power of two in [lo, hi], and hi."""
    return sorted({hi} | {1 << j for j in range(hi.bit_length()) if lo <= 1 << j})


def warmup_batches(
    decode_query_lens: tuple[int, ...],
    max_num_seqs: int,
    max_model_len: int,
    max_num_batched_tokens: int,
) -> Iterator[tuple[int, int, int, int]]:
    """The batches to compile, as (requests, first request's query length, the
    others' query length, longest context).

    Decode batches: 1 to `max_num_seqs` requests of one decode query length.
    With a token budget, also batches of one prefill chunk and the rest
    decoding, at chunk lengths and contexts of powers of two. The request count
    takes every value: it sets the launcher's query blocks, and so the split.
    """
    contexts = _lengths(1, max_model_len)
    for query_len in decode_query_lens:
        for num_seqs in range(1, max_num_seqs + 1):
            for context in contexts:
                if context >= query_len:
                    yield num_seqs, query_len, query_len, context
    if max_num_batched_tokens == 0:
        return
    decode_len = max(decode_query_lens)
    chunk_contexts = _powers_of_two(1, max_model_len)
    for chunk in _powers_of_two(decode_len + 1, max_num_batched_tokens):
        for num_seqs in range(1, max_num_seqs + 1):
            if chunk + (num_seqs - 1) * decode_len > max_num_batched_tokens:
                break
            for context in chunk_contexts:
                if context >= chunk:
                    yield num_seqs, chunk, decode_len, context


class AiterUnifiedAttentionKernel(VllmJitKernel["AiterUnifiedAttentionKernel.Key"]):
    """Warm AITER `unified_attention` for the batches serving can launch."""

    @dataclass(frozen=True)
    class Key:
        impl: str
        q_dtype: torch.dtype
        out_dtype: torch.dtype
        kv_cache_dtype: str
        cache_dtype: torch.dtype
        num_heads: int
        num_kv_heads: int
        head_size: int
        sliding_window: tuple[int, int]
        has_sinks: bool
        has_alibi: bool
        softcap: float
        k_shape: tuple[int, ...]
        k_strides: tuple[int, ...]
        v_strides: tuple[int, ...]
        cache_ptr_range: int
        decode_query_lens: tuple[int, ...]
        max_num_seqs: int
        max_model_len: int
        max_num_batched_tokens: int
        block_table_width: int

    def __init__(self) -> None:
        super().__init__()
        # The layer and cache views a key was read from; the key stays hashable.
        self._inputs: dict = {}

    def get_warmup_keys(  # type: ignore[override]
        self,
        *,
        layer: torch.nn.Module,
        vllm_config: VllmConfig,
        prefills: bool,
    ) -> list[Key]:
        """Keys for `layer`'s decode batches, and prefill-chunk batches too if
        `prefills`."""
        from vllm.model_executor.warmup.jit_warmup_triton_helper import (
            triton_ptr_range,
        )

        if layer.kv_cache.numel() == 0:
            return []
        impl = layer.impl
        key_cache, value_cache = impl.attention_kv_views(layer.kv_cache)
        model_dtype = vllm_config.model_config.dtype
        max_query_len = max_decode_query_len(vllm_config)
        scheduler_config = vllm_config.scheduler_config
        max_model_len = vllm_config.model_config.max_model_len
        key = self.Key(
            impl=type(impl).__qualname__,
            q_dtype=(
                current_platform.fp8_dtype()
                if getattr(layer, "query_quant", None) is not None
                else model_dtype
            ),
            out_dtype=model_dtype,
            kv_cache_dtype=impl.kv_cache_dtype,
            cache_dtype=key_cache.dtype,
            num_heads=impl.num_heads,
            num_kv_heads=impl.num_kv_heads,
            head_size=impl.head_size,
            sliding_window=tuple(impl.sliding_window),
            has_sinks=impl.sinks is not None,
            has_alibi=impl.alibi_slopes is not None,
            softcap=float(impl.logits_soft_cap or 0),
            k_shape=tuple(key_cache.shape[1:]),
            k_strides=tuple(key_cache.stride()),
            v_strides=tuple(value_cache.stride()),
            cache_ptr_range=triton_ptr_range(key_cache),
            # Plain decode, a draft step over the drafted slots, and the
            # target's verification of them.
            decode_query_lens=tuple(
                sorted({1, max(1, max_query_len - 1), max_query_len})
            ),
            max_num_seqs=scheduler_config.max_num_seqs,
            max_model_len=max_model_len,
            max_num_batched_tokens=(
                scheduler_config.max_num_batched_tokens if prefills else 0
            ),
            block_table_width=cdiv(max_model_len, key_cache.shape[1]),
        )
        self._inputs.setdefault(key, (layer, key_cache, value_cache))
        return [key]

    def compile(self, compile_key: Key) -> None:
        key = compile_key
        layer, key_cache, value_cache = self._inputs[key]
        batches = list(
            warmup_batches(
                key.decode_query_lens,
                key.max_num_seqs,
                key.max_model_len,
                key.max_num_batched_tokens,
            )
        )
        max_tokens = max(
            first + (num_seqs - 1) * rest for num_seqs, first, rest, _ in batches
        )
        device = key_cache.device
        shape = (max_tokens, key.num_heads, key.head_size)
        query = torch.empty(shape, dtype=key.q_dtype, device=device)
        output = torch.empty(shape, dtype=key.out_dtype, device=device)
        seq_lens = torch.ones(key.max_num_seqs, dtype=torch.int32, device=device)
        block_table = torch.zeros(
            key.max_num_seqs, key.block_table_width, dtype=torch.int32, device=device
        )
        steps = torch.arange(key.max_num_seqs + 1, dtype=torch.int32, device=device)
        with _compile_only():
            for num_seqs, first, rest, max_seqlen_k in batches:
                num_tokens = first + (num_seqs - 1) * rest
                # [0, first, first + rest, first + 2 * rest, ...]
                cu_seqlens_q = (steps[: num_seqs + 1] * rest + (first - rest)).clamp_(
                    min=0
                )
                layer.impl.causal_attention(
                    layer,
                    query[:num_tokens],
                    key_cache,
                    value_cache,
                    output[:num_tokens],
                    cu_seqlens_q,
                    first,
                    seq_lens[:num_seqs],
                    max_seqlen_k,
                    block_table[:num_seqs],
                )
        self._compiled_cache[compile_key] = True


AITER_UNIFIED_ATTENTION_WARMUP = AiterUnifiedAttentionKernel()
