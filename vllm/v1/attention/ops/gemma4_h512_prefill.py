# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4 full-attention prefill on SM100 with a 2-CTA FP8 head_dim=512 kernel.

`prefill` replaces FlashInfer's trtllm-gen context call on Gemma 4's
full-attention layers: causal paged attention with an FP8 E4M3 query and KV
cache in HND pages of 32 tokens, per-tensor scales and a BF16 output. The
CuTe DSL kernel (`vllm/third_party/flash_attn_cute_h512`) is FlashAttention
4's 2-CTA MLA forward turned into GQA attention with a 512-dim head. K and V
are independent strided views, so overlapping K/V views of one cache buffer
work unchanged.

`VLLM_GEMMA4_H512_2CTA_PREFILL` sets the switch at startup; dev mode switches
it at runtime through the worker's `set_h512_2cta_prefill`. Attention runs
outside CUDA graphs on prefill steps, so the switch applies from the next
step without a recapture.
"""

import functools
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

HEAD_SIZE = 512
PAGE_SIZE = 32
_FP8 = torch.float8_e4m3fn

_enabled: bool | None = None
# (device index, num_heads, num_kv_heads) -> compiled kernel
_compiled: dict[tuple[int, int, int], object] = {}


def is_enabled() -> bool:
    global _enabled
    if _enabled is None:
        _enabled = envs.VLLM_GEMMA4_H512_2CTA_PREFILL
    return _enabled


def set_enabled(enabled: bool) -> None:
    global _enabled
    _enabled = enabled


def is_device_supported() -> bool:
    """Cheap SM100 check without importing CuTe DSL or quack."""
    return current_platform.is_cuda() and current_platform.is_device_capability(100)


@functools.cache
def is_platform_supported() -> bool:
    """SM100 (the kernel is built for sm_100a) with CuTe DSL and quack."""
    if not is_device_supported():
        return False
    try:
        import quack  # noqa: F401

        from vllm.third_party.flash_attn_cute_h512.kernel import (  # noqa: F401
            FlashAttentionH512Fp8Sm100,
        )
    except ImportError as e:
        logger.debug("Gemma 4 2-CTA FP8 h512 prefill is unavailable: %s", e)
        return False
    return True


def supports_layer(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    kv_cache_dtype: str,
    window_left: int,
    has_sinks: bool,
    has_alibi: bool,
    logits_soft_cap: float | None,
) -> bool:
    """Whether a FlashInfer layer's static configuration fits the kernel.

    When the switch is off, only checks the GPU capability so default-off
    startups do not import `quack` or the vendored CuTe DSL kernel; full
    platform checks run lazily when enabled or queried in dev mode.
    """
    return (
        head_size == HEAD_SIZE
        and kv_cache_dtype in ("fp8", "fp8_e4m3")
        and window_left == -1
        and not has_sinks
        and not has_alibi
        and not logits_soft_cap
        and num_kv_heads > 0
        and num_heads % num_kv_heads == 0
        and num_heads // num_kv_heads <= 128
        and is_device_supported()
        and (not is_enabled() or is_platform_supported())
    )


def can_run(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: object,
) -> bool:
    """Whether one prefill call's tensors fit the kernel: FP8 query and HND
    32-token FP8 pages in, BF16 out (not a fused FP8/NVFP4 output)."""
    return (
        query.dtype == _FP8
        and k_cache.dtype == _FP8
        and v_cache.dtype == _FP8
        and k_cache.stride(-1) == 1
        and v_cache.stride(-1) == 1
        and isinstance(out, torch.Tensor)
        and out.dtype == torch.bfloat16
        and k_cache.shape[2] == PAGE_SIZE
        and v_cache.shape[2] == PAGE_SIZE
    )


def _kernel_sources() -> list[str]:
    """Files whose content keys FlashInfer's on-disk cache of the kernel."""
    root = Path(__file__).resolve().parents[3] / "third_party" / "flash_attn_cute_h512"
    return [__file__, *map(str, sorted(root.glob("*.py")))]


def _paged(cache: torch.Tensor) -> torch.Tensor:
    # (pages, kv_heads, page_size, d) HND -> (pages, page_size, kv_heads, d)
    return cache.permute(0, 2, 1, 3)


def _u8(t: torch.Tensor) -> torch.Tensor:
    # torch exports no FP8 through DLPack: pass the bytes, typed at compile.
    return t.view(torch.uint8)


def _compile_fn(
    device: torch.device, num_heads: int, num_kv_heads: int, tvm_ffi: bool = True
):
    """The compile call for the one variant a (num_heads, num_kv_heads) pair
    needs. Shapes and strides are dynamic."""
    import cutlass.cute as cute

    from vllm.third_party.flash_attn_cute_h512.kernel import (
        FlashAttentionH512Fp8Sm100,
    )

    qhead_per_kvhead = num_heads // num_kv_heads
    kernel = FlashAttentionH512Fp8Sm100(
        is_causal=True,
        use_cpasync_load_KV=False,
        topk_length=0,
        is_topk_gather=False,
        pack_gqa=False,
        qhead_per_kvhead=qhead_per_kvhead,
        nheads_kv=num_kv_heads,
        hdim=64,
        hdimv=HEAD_SIZE,
        has_cu_seqlens_q=True,
        has_qk=False,
        use_clc_scheduler=False,
        separate_k=True,
        is_fp8=True,
        num_stages_V=8,
        tma_page_size=PAGE_SIZE,
    )

    def compile_kernel():
        import cutlass
        from cutlass.cute.runtime import from_dlpack

        def fake(t: torch.Tensor, leading_dim: int, align: int = 16, fp8=False):
            tensor = from_dlpack(t, assumed_align=align, enable_tvm_ffi=tvm_ffi)
            if fp8:
                tensor.element_type = cutlass.Float8E4M3FN
            return tensor.mark_layout_dynamic(leading_dim=leading_dim)

        # Small stand-ins: every shape and stride but the unit one is dynamic.
        q = torch.empty(1, num_heads, HEAD_SIZE, dtype=torch.uint8, device=device)
        kv = torch.empty(
            1, num_kv_heads, PAGE_SIZE, 2 * HEAD_SIZE, dtype=torch.uint8, device=device
        )
        out = torch.empty(1, num_heads, HEAD_SIZE, dtype=torch.bfloat16, device=device)
        cu = torch.zeros(2, dtype=torch.int32, device=device)
        seq = torch.zeros(1, dtype=torch.int32, device=device)
        bt = torch.zeros(1, 1, dtype=torch.int32, device=device)
        return cute.compile(
            kernel,
            None,
            fake(q, 2, fp8=True),
            fake(_paged(kv[..., :HEAD_SIZE]), 3, fp8=True),
            fake(_paged(kv[..., HEAD_SIZE:]), 3, fp8=True),
            fake(out, 2),
            None,
            1.0,
            None,
            None,
            fake(cu, 0, align=4),
            None,
            None,
            fake(seq, 0, align=4),
            None,
            fake(bt, 1, align=4),
            None,
            None,
            None,
            None,
            None,
            1.0,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=(
                ("--enable-tvm-ffi " if tvm_ffi else "")
                + f"--ptxas-options '{kernel.ptxas_options}'"
            ),
        )

    return compile_kernel


def _compile(device: torch.device, num_heads: int, num_kv_heads: int):
    """Compile the kernel, or load it from FlashInfer's CuTe DSL cache."""
    from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    return build_and_load_cute_dsl_kernel(
        "mallow_gemma4_h512_2cta_prefill",
        f"h512_fp8_2cta_h{num_heads}_kv{num_kv_heads}",
        _compile_fn(device, num_heads, num_kv_heads),
        extra_key_files=_kernel_sources(),
    )


def _get_compiled(device: torch.device, num_heads: int, num_kv_heads: int):
    key = (device.index or 0, num_heads, num_kv_heads)
    compiled = _compiled.get(key)
    if compiled is None:
        compiled = _compiled[key] = _compile(device, num_heads, num_kv_heads)
    return compiled


def warmup(device: torch.device, num_heads: int, num_kv_heads: int) -> None:
    """Compile or load the kernel and launch it once, outside CUDA graph
    capture and before the first request."""
    if (device.index or 0, num_heads, num_kv_heads) in _compiled:
        return
    q = torch.zeros(1, num_heads, HEAD_SIZE, dtype=_FP8, device=device)
    kv = torch.zeros(
        1, num_kv_heads, PAGE_SIZE, 2 * HEAD_SIZE, dtype=_FP8, device=device
    )
    prefill(
        q,
        kv[..., :HEAD_SIZE],
        kv[..., HEAD_SIZE:],
        # Width > 1 avoids Triton equal_to_1 specialization on stride(0).
        block_tables=torch.zeros(1, 16, dtype=torch.int32, device=device),
        seq_lens=torch.ones(1, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        softmax_scale=1.0,
        o_scale=1.0,
        out=torch.empty(1, num_heads, HEAD_SIZE, dtype=torch.bfloat16, device=device),
    )
    torch.cuda.synchronize(device)


@triton.jit
def _zero_last_page_tail_kernel(
    k_ptr,
    v_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    block_tables_stride,
    k_page_stride,
    k_head_stride,
    k_token_stride,
    v_page_stride,
    v_head_stride,
    v_token_stride,
    PAGE: tl.constexpr,
    DIM_I32: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + req)
    first = seq_len % PAGE
    if first != 0:
        page = tl.load(
            block_tables_ptr + req * block_tables_stride + (seq_len - 1) // PAGE
        ).to(tl.int64)
        k_base = k_ptr + page * k_page_stride + head * k_head_stride
        v_base = v_ptr + page * v_page_stride + head * v_head_stride
        cols = tl.arange(0, DIM_I32)
        zeros = tl.zeros((DIM_I32,), dtype=tl.int32)
        for tok in range(first, PAGE):
            tok64 = tok.to(tl.int64)
            tl.store(k_base + tok64 * k_token_stride + cols, zeros)
            tl.store(v_base + tok64 * v_token_stride + cols, zeros)


def zero_last_page_tail(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    """Zero the K and V slots past each request's length in its last page.

    The kernel loads whole pages and masks the slots past a request's length
    with P = 0, but 0 x NaN is NaN in the P @ V MMA. Those slots hold stale
    bytes: cache groups of a hybrid model share pages, so a full-attention
    page can hold a sliding-window layer's NVFP4 bytes, which read as FP8
    E4M3 include NaN (0x7F, 0xFF); trtllm-gen reads them the same way.

    This relies on `seq_lens` being each request's whole KV length, as on
    FlashInfer's prefill path: the slots past it belong to the request alone
    (the prefix cache shares full pages only) and a later step writes each
    one before reading it.
    """
    k = _u8(k_cache).view(torch.int32)
    v = _u8(v_cache).view(torch.int32)
    _zero_last_page_tail_kernel[(seq_lens.shape[0], k.shape[1])](
        k,
        v,
        block_tables,
        seq_lens,
        block_tables.stride(0),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        PAGE=PAGE_SIZE,
        DIM_I32=HEAD_SIZE // 4,
    )


def prefill(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float,
    o_scale: float,
    out: torch.Tensor,
    zero_tail: bool = True,
) -> None:
    """Causal paged prefill attention into `out`.

    query: (total_q, num_heads, 512) FP8 E4M3, varlen through `cu_seqlens_q`
        (int32, num_reqs + 1); query i of a request with q_len tokens sees
        the keys up to seq_len - q_len + i.
    k_cache, v_cache: (pages, num_kv_heads, 32, 512) FP8 E4M3 HND views, any
        page, head and token strides.
    block_tables: (num_reqs, max_pages) int32; seq_lens: (num_reqs,) int32 KV
        lengths.
    softmax_scale: sm_scale * q_scale * k_scale; o_scale: v_scale.
    out: (total_q, num_heads, 512) BF16.
    zero_tail: zero unused slots in each request's last page before attention;
        skip for KV-sharing layers whose target already zeroed the same cache.
    """
    compiled = _get_compiled(query.device, query.shape[1], k_cache.shape[1])
    if zero_tail:
        zero_last_page_tail(k_cache, v_cache, block_tables, seq_lens)
    compiled(
        None,
        _u8(query),
        _u8(_paged(k_cache)),
        _u8(_paged(v_cache)),
        out,
        None,
        softmax_scale,
        None,
        None,
        cu_seqlens_q,
        None,
        None,
        seq_lens,
        None,
        block_tables,
        None,
        None,
        None,
        None,
        None,
        o_scale,
    )
