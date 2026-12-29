# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Other AITER kernels for three prefill attention calls of `rocm_aiter_fa`.

`AiterFlashAttentionImpl` makes these calls with AITER's `flash_attn_varlen_func`.
They have two gates, each off by default:

* `VLLM_ROCM_AITER_FA_V4_PREFIX=1`: the unmasked call over one gathered chunk of
  the cached prefix (`extend_forward`) runs on `aiter.ops.mha_v4`, BF16 in and
  out, with the LSE that the merge reads.
* `VLLM_ROCM_AITER_FA_OPUS_WINDOW=1`: the two calls of a sliding-window layer,
  over the gathered window (`extend_for_sliding_window`) and over a new prompt's
  own keys (`forward`), run on AITER's OPUS window kernel. It is called directly:
  AITER's own switch, `AITER_ENABLE_FMHA_OPUS`, also moves the calls that return
  an LSE to OPUS kernels that round the scaled queries to BF16.

With its gate off, the impl holds the stock function itself. With it on, a call
the kernel does not serve goes to the stock function with the arguments it came
with.
"""

import functools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform

logger = init_logger(__name__)

V4_PREFIX_ENV = "VLLM_ROCM_AITER_FA_V4_PREFIX"
OPUS_WINDOW_ENV = "VLLM_ROCM_AITER_FA_OPUS_WINDOW"

_HEAD_SIZE = 128
# What mha_v4's launcher lets one operand span (`check_offsets_fit`).
_V4_MAX_SPAN_BYTES = 1 << 32

_logged: set[str] = set()


def _gate_on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true")


def _log_v4_prefix_active() -> None:
    if "v4_prefix" not in _logged:
        _logged.add("v4_prefix")
        logger.warning("ARETE_ACTIVE prefill_attn_v4_split-muse-glimmer-1-5-30b-r1-C4")


def _log_opus_window_active() -> None:
    if "opus_window" not in _logged:
        _logged.add("opus_window")
        logger.warning(
            "ARETE_ACTIVE prefill_attn_v4_split-muse-glimmer-1-5-30b-r1-C4-window"
        )


def _plain_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    min_seqlen_q: int | None,
    dropout_p: float,
    softmax_scale: float | None,
    alibi_slopes: torch.Tensor | None,
    sink_ptr: torch.Tensor | None,
) -> bool:
    return (
        q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[-1] == k.shape[-1] == v.shape[-1] == _HEAD_SIZE
        and not min_seqlen_q
        and dropout_p == 0.0
        and softmax_scale is not None
        and alibi_slopes is None
        and sink_ptr is None
    )


class V4PrefixAttn:
    """`flash_attn_varlen_func` for a chunk of cached prefix, on `mha_v4`."""

    def __init__(self, stock: Callable[..., Any], kv_tile: int) -> None:
        self.stock = stock
        # The launcher counts K and V in whole tiles of this many rows.
        self.kv_rows_multiple = math.lcm(kv_tile, 128)
        self.num_calls = 0

    def __call__(self, **kwargs: Any) -> Any:
        if not self.serves(**kwargs):
            return self.stock(**kwargs)
        result = self.launch(**kwargs)
        self.num_calls += 1
        _log_v4_prefix_active()
        return result

    def serves(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        min_seqlen_q: int | None = None,
        dropout_p: float = 0.0,
        softmax_scale: float | None = None,
        causal: bool = False,
        window_size: tuple[int, int] | None = None,
        alibi_slopes: torch.Tensor | None = None,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
        sink_ptr: torch.Tensor | None = None,
    ) -> bool:
        return (
            not causal
            and return_lse
            and out is None
            and window_size in (None, (-1, -1))
            and _plain_bf16(
                q,
                k,
                v,
                min_seqlen_q,
                dropout_p,
                softmax_scale,
                alibi_slopes,
                sink_ptr,
            )
            # mha_v4 takes a batch of equal lengths, so one sequence: then the
            # maximum lengths are the sequence's own.
            and cu_seqlens_q.shape[0] == 2
            and q.shape[0] == max_seqlen_q
            and 0 < max_seqlen_k <= k.shape[0]
            and q.is_contiguous()
            and k.is_contiguous()
            and v.is_contiguous()
            and q.shape[0] * q.stride(0) * 2 <= _V4_MAX_SPAN_BYTES
            and self._kv_span_bytes(max_seqlen_k, k) <= _V4_MAX_SPAN_BYTES
        )

    def _kv_span_bytes(self, rows: int, k: torch.Tensor) -> int:
        multiple = self.kv_rows_multiple
        return (rows + multiple - 1) // multiple * multiple * k.stride(0) * 2

    @staticmethod
    def launch(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        max_seqlen_k: int,
        softmax_scale: float,
        **_: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from aiter.ops.mha_v4 import AttentionFormat, mha_v4

        bf16 = AttentionFormat.BF16
        # The gather workspace holds rows of other chunks past max_seqlen_k.
        out, lse = mha_v4(
            q.unsqueeze(0),
            k[:max_seqlen_k].unsqueeze(0),
            v[:max_seqlen_k].unsqueeze(0),
            bf16,
            bf16,
            bf16,
            softmax_scale=softmax_scale,
            return_lse=True,
        )
        return out.squeeze(0), lse.squeeze(0)


class OpusWindowAttn:
    """`flash_attn_varlen_func` for a sliding window, on AITER's OPUS kernel."""

    def __init__(self, stock: Callable[..., Any]) -> None:
        self.stock = stock
        self.num_calls = 0

    def __call__(self, **kwargs: Any) -> Any:
        if not self.serves(**kwargs):
            return self.stock(**kwargs)
        result = self.launch(**kwargs)
        self.num_calls += 1
        _log_opus_window_active()
        return result

    def serves(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        min_seqlen_q: int | None = None,
        dropout_p: float = 0.0,
        softmax_scale: float | None = None,
        causal: bool = False,
        window_size: tuple[int, int] | None = None,
        alibi_slopes: torch.Tensor | None = None,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
        sink_ptr: torch.Tensor | None = None,
    ) -> bool:
        from aiter.ops.mha import _fmha_kv_byte_extent_ge_u32

        return (
            causal
            and not return_lse
            and out is not None
            and out.dtype == torch.bfloat16
            and window_size is not None
            and window_size[1] == 0
            # A window as long as the keys runs AITER's unwindowed OPUS kernel,
            # which rounds the scaled queries to BF16. The window kernel scales
            # the scores in FP32.
            and 0 < window_size[0] < max_seqlen_k
            and max_seqlen_q > 0
            and _plain_bf16(
                q,
                k,
                v,
                min_seqlen_q,
                dropout_p,
                softmax_scale,
                alibi_slopes,
                sink_ptr,
            )
            and q.stride(-1) == k.stride(-1) == v.stride(-1) == out.stride(-1) == 1
            and not _fmha_kv_byte_extent_ge_u32(max_seqlen_k, k, v)
        )

    @staticmethod
    def launch(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float,
        window_size: tuple[int, int],
        out: torch.Tensor,
        **_: Any,
    ) -> torch.Tensor:
        from aiter.ops.mha import fmha_fwd_bf16_opus_varlen_fwd

        return fmha_fwd_bf16_opus_varlen_fwd(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=True,
            seqstart_q=cu_seqlens_q,
            seqstart_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            out=out,
            window_size_left=window_size[0],
        )


@functools.cache
def _v4_kv_tile(num_heads: int, num_kv_heads: int, head_size: int) -> int:
    """KV tile of the `mha_v4` row that serves these heads in BF16 with an LSE, or
    0. AITER reads it from the manifest its launcher dispatches on."""
    from aiter.ops.mha_v4 import (
        AttentionFormat,
        _lse_unsupported,
        _mha_v4_dense_kv_tile,
        _validate_gqa_heads,
        mha_v4_operands,
        scale_modes_for_formats,
    )

    formats = (AttentionFormat.BF16,) * 3
    if _lse_unsupported(formats[0], formats[2]) is not None:
        return 0
    try:
        _validate_gqa_heads(num_heads, num_kv_heads, "mha_v4")
        operands = mha_v4_operands(*formats, *scale_modes_for_formats(*formats))
        return _mha_v4_dense_kv_tile(operands, head_size)
    except ValueError:
        return 0


def select_prefix_attn(stock: Callable[..., Any], impl: Any) -> Callable[..., Any]:
    """What `impl.extend_forward` calls over each chunk of cached prefix."""
    if not _gate_on(V4_PREFIX_ENV) or impl.sliding_window[0] != -1:
        return stock
    kv_tile = 0
    if impl.head_size == _HEAD_SIZE:
        kv_tile = _v4_kv_tile(impl.num_heads, impl.num_kv_heads, impl.head_size)
    if kv_tile == 0:
        logger.warning_once(
            "%s is set, but AITER has no mha_v4 kernel for these heads on this GPU.",
            V4_PREFIX_ENV,
        )
        return stock
    return V4PrefixAttn(stock, kv_tile)


def select_window_attn(stock: Callable[..., Any], impl: Any) -> Callable[..., Any]:
    """What `impl` calls over a window: the gathered one, or a new prompt."""
    if not _gate_on(OPUS_WINDOW_ENV) or impl.sliding_window[0] == -1:
        return stock
    from vllm.platforms.rocm import on_gfx950

    if impl.head_size != _HEAD_SIZE or not on_gfx950():
        logger.warning_once(
            "%s is set, but AITER's OPUS window kernel needs gfx950 and head size %d.",
            OPUS_WINDOW_ENV,
            _HEAD_SIZE,
        )
        return stock
    return OpusWindowAttn(stock)


class AiterPrefillAttnKernel(VllmJitKernel["AiterPrefillAttnKernel.CompileKey"]):
    """Build and load the kernels above in the server's warm-up.

    AITER builds each one's module on its first call, which would otherwise be in
    the first request that needs it. One small call loads the code
    that every served length runs.
    """

    QUERY_LEN = 16
    KV_LEN = 64

    @dataclass(frozen=True)
    class CompileKey:
        attn_cls: type[V4PrefixAttn] | type[OpusWindowAttn]
        num_heads: int
        num_kv_heads: int

    def get_warmup_keys(  # type: ignore[override]
        self,
        *,
        attn_cls: type[V4PrefixAttn] | type[OpusWindowAttn],
        num_heads: int,
        num_kv_heads: int,
    ) -> list[CompileKey]:
        return [self.CompileKey(attn_cls, num_heads, num_kv_heads)]

    def compile(self, compile_key: CompileKey) -> None:
        device = torch.device(current_platform.device_type)

        def tokens(length: int, heads: int) -> torch.Tensor:
            shape = (length, heads, _HEAD_SIZE)
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        def lens(length: int) -> torch.Tensor:
            return torch.tensor([0, length], dtype=torch.int32, device=device)

        compile_key.attn_cls.launch(
            q=tokens(self.QUERY_LEN, compile_key.num_heads),
            k=tokens(self.KV_LEN, compile_key.num_kv_heads),
            v=tokens(self.KV_LEN, compile_key.num_kv_heads),
            cu_seqlens_q=lens(self.QUERY_LEN),
            cu_seqlens_k=lens(self.KV_LEN),
            max_seqlen_q=self.QUERY_LEN,
            max_seqlen_k=self.KV_LEN,
            softmax_scale=_HEAD_SIZE**-0.5,
            # Shorter than the keys, as the window kernel needs; mha_v4 has none.
            window_size=(self.KV_LEN // 4, 0),
            out=tokens(self.QUERY_LEN, compile_key.num_heads),
        )
        torch.accelerator.synchronize()
        self._compiled_cache[compile_key] = True


_PREFILL_ATTN_KERNEL = AiterPrefillAttnKernel()


def register_prefill_attn_warmup(impl: Any) -> None:
    """Warm the kernels that `impl` calls in place of the stock function, if any."""
    for attn in (impl.prefix_attn, impl.window_attn):
        if isinstance(attn, (V4PrefixAttn, OpusWindowAttn)):
            _PREFILL_ATTN_KERNEL.register_warmup(
                attn_cls=type(attn),
                num_heads=impl.num_heads,
                num_kv_heads=impl.num_kv_heads,
            )
