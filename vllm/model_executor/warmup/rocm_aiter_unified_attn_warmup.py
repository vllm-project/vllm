# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile AITER unified attention's launch variants before serving.

AITER's launcher picks a Triton variant from each batch's shape. Eager steps
otherwise compile new variants while serving.

Backends expose `attention_kv_views` and `causal_attention`, the views and call
they serve with. The warmup makes that call over the batches the scheduler can
build. Launches only compile, so no batch reads the cache.
"""

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from vllm.config import VllmConfig
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import max_decode_query_len


@contextmanager
def _compile_only() -> Generator[None]:
    """Make Triton and Gluon launches compile without running."""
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
    """Powers of two in [lo, hi], each plus one, and hi."""
    lengths = {hi}
    p = 1
    while p <= hi:
        lengths.update((p, p + 1))
        p *= 2
    return sorted(n for n in lengths if lo <= n <= hi)


def _powers_of_two(lo: int, hi: int) -> list[int]:
    """Powers of two in [lo, hi], and hi."""
    return sorted({hi} | {1 << j for j in range(hi.bit_length()) if lo <= 1 << j})


def warmup_batches(
    decode_query_lens: tuple[int, ...],
    max_num_seqs: int,
    max_model_len: int,
    max_num_batched_tokens: int,
) -> Iterator[tuple[int, int, int, int]]:
    """Yield (requests, first query length, other query length, context).

    Decode batches, plus one prefill chunk with decodes if there is a token
    budget. Every request count is used: it sets the KV split.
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
    """Warm AITER `unified_attention` for the batches serving launches."""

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
        # Tensors stay out of the hashable key.
        self._inputs: dict = {}

    def get_warmup_keys(  # type: ignore[override]
        self,
        *,
        layer: torch.nn.Module,
        vllm_config: VllmConfig,
        prefills: bool,
    ) -> list[Key]:
        """Key for `layer`; `prefills` adds the prefill-chunk batches."""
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
            # Decode, draft step, verification.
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
                # [0, first, first + rest, ...]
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
