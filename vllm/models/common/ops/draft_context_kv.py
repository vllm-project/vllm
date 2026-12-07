# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash/DSpark draft's context K/V store for every draft layer in one
Triton launch: the layer's K RMSNorm, full NeoX RoPE and the paged cache insert
(FLASH_ATTN / FLASHINFER `[blocks, heads, block_size, 2 * head_dim]`)."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d


@triton.jit(do_not_specialize=["ROWS", "NUM_SLOTS"])
def _context_kv_kernel(
    KV,
    WEIGHT,
    POSITIONS,
    ROPE,
    CACHE_PTRS,
    CACHE,
    SCALE_PTRS,
    SLOTS,
    ROWS,
    NUM_SLOTS,
    LAYERS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    layer_head = tl.program_id(1)
    layer = layer_head // HEADS
    head = layer_head % HEADS
    col = tl.arange(0, BLOCK)
    slot = tl.load(SLOTS + row, (row < ROWS) & (row < NUM_SLOTS), -1).to(tl.int64)
    mask = (row[:, None] < ROWS) & (slot[:, None] >= 0) & (col[None, :] < DIM)
    offsets = (
        row[:, None] * (LAYERS * 2 * HEADS * DIM)
        + (layer * 2 * HEADS + head) * DIM
        + col[None, :]
    )
    key = tl.load(KV + offsets, mask, 0).to(tl.float32)
    if BLOCK == 128:
        squares = (key * key).reshape((4, 4, 32))
        total = tl.sum(tl.sum(squares, 2), 1)
    else:
        total = tl.sum(key * key, 1)
    weight = tl.load(WEIGHT + layer * DIM + col, col < DIM, 0).to(tl.float32)
    key = key * tl.rsqrt(total / DIM + EPS)[:, None] * weight[None, :]
    key = key.to(KV.dtype.element_ty).to(tl.float32)
    half: tl.constexpr = DIM // 2
    partner = (col + half) % DIM
    second = col >= half
    rope_col = col % half
    other = tl.gather(key, tl.broadcast_to(partner[None, :], (4, BLOCK)), 1)
    position = tl.load(POSITIONS + row, (row < ROWS) & (slot >= 0), 0).to(tl.int64)
    cosine = tl.load(ROPE + position[:, None] * DIM + rope_col[None, :], mask, 0)
    sine = tl.load(ROPE + position[:, None] * DIM + half + rope_col[None, :], mask, 0)
    key = tl.where(
        second[None, :],
        tl.fma(other, sine, key * cosine),
        tl.fma(key, cosine, -other * sine),
    )
    cache = tl.load(CACHE_PTRS + layer).to(tl.pointer_type(CACHE.dtype.element_ty))
    address = (
        slot[:, None] // PAGE * BLOCK_STRIDE
        + slot[:, None] % PAGE * TOKEN_STRIDE
        + head * HEAD_STRIDE
        + col[None, :]
    )
    value = tl.load(KV + offsets + HEADS * DIM, mask, 0).to(tl.float32)
    if FP8:
        # Preserve BF16 rounding after RoPE.
        key = key.to(KV.dtype.element_ty).to(tl.float32)
        k_scale = tl.load(SCALE_PTRS + layer * 2).to(tl.pointer_type(tl.float32))
        v_scale = tl.load(SCALE_PTRS + layer * 2 + 1).to(tl.pointer_type(tl.float32))
        key = tl.minimum(tl.maximum(key / tl.load(k_scale), -FP8_MAX), FP8_MAX)
        value = tl.minimum(tl.maximum(value / tl.load(v_scale), -FP8_MAX), FP8_MAX)
    tl.store(cache + address, key, mask)
    tl.store(cache + address + DIM, value, mask)


def store_context_kv(
    kv: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    rope: torch.Tensor,
    cache_ptrs: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    eps: float,
    scale_ptrs: torch.Tensor | None = None,
) -> None:
    """Normalize, apply NeoX RoPE, and scatter all draft layers' context K/V."""
    rows, layers, _, heads, dim = kv.shape
    fp8 = cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    assert cache.dtype == kv.dtype or fp8
    assert not fp8 or scale_ptrs is not None
    if rows:
        _context_kv_kernel[(triton.cdiv(rows, 4), layers * heads)](
            kv,
            weight,
            positions,
            rope,
            cache_ptrs,
            cache,
            scale_ptrs,
            slots,
            rows,
            slots.numel(),
            layers,
            heads,
            dim,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            cache.shape[2],
            eps,
            fp8,
            torch.finfo(cache.dtype).max if fp8 else 0.0,
            triton.next_power_of_2(dim),
            num_warps=4,
            enable_fp_fusion=False,
        )


def shared_slot_mapping(
    slot_mapping: torch.Tensor | list[torch.Tensor | None] | None,
) -> torch.Tensor | None:
    """The context slot mapping when every draft layer shares it, else None
    (dummy runs, and drafts whose layers span several KV cache groups)."""
    if slot_mapping is None or isinstance(slot_mapping, torch.Tensor):
        return slot_mapping
    first = slot_mapping[0]
    if first is None or any(
        s is None
        or s.data_ptr() != first.data_ptr()
        or s.shape != first.shape
        or s.stride() != first.stride()
        for s in slot_mapping
    ):
        return None
    return first


class ContextKVWriter:
    """`store_context_kv` into the draft layers' caches, with the cache and fp8
    scale pointer tables rebuilt only when the caches move."""

    def __init__(self) -> None:
        self._addresses: tuple[int, ...] | None = None
        self._cache_ptrs: torch.Tensor | None = None
        self._scale_ptrs: torch.Tensor | None = None

    def __call__(
        self,
        attns: list,
        kv: torch.Tensor,
        weight: torch.Tensor,
        positions: torch.Tensor,
        rope: torch.Tensor,
        slot_mapping: torch.Tensor | list[torch.Tensor | None] | None,
        eps: float,
    ) -> None:
        """`kv` `[N, L, 2, nkv, hd]` of the `attns` (`Attention` layers),
        `weight` `[L, hd]`, `rope` the full-rotary cos/sin cache in `kv`'s dtype;
        one slot mapping, or the same one per layer. No slot mapping stores
        nothing."""
        slots = shared_slot_mapping(slot_mapping)
        if slots is None:
            assert not isinstance(slot_mapping, (list, tuple)) or all(
                s is None for s in slot_mapping
            ), "the draft layers span several KV cache groups"
            return
        assert kv.is_contiguous() and kv.dtype == torch.bfloat16
        assert rope.dtype == kv.dtype and rope.shape[-1] == kv.shape[-1]
        assert slots.stride(0) == 1
        caches = [attn.kv_cache for attn in attns]
        cache = caches[0]
        cache_dtype = attns[0].kv_cache_dtype
        fp8_dtype = {
            "fp8": torch.float8_e4m3fn,
            "fp8_e4m3": torch.float8_e4m3fn,
            "fp8_e5m2": torch.float8_e5m2,
        }.get(cache_dtype)
        for attn, c in zip(attns, caches):
            assert attn.attn_backend.get_name() in ("FLASH_ATTN", "FLASHINFER")
            assert attn.impl.dcp_world_size == 1
            assert attn.kv_sharing_target_layer_name is None
            assert attn.kv_cache_dtype == cache_dtype
            assert c.dtype == cache.dtype and c.device == kv.device
            assert c.dtype == kv.dtype or fp8_dtype is not None
            assert c.ndim == 4 and c.stride(-1) == 1
            assert c.shape[1] == kv.shape[3]
            assert c.shape[-1] == 2 * kv.shape[-1]
            assert c.shape == cache.shape and c.stride() == cache.stride()
        cache_pointers = tuple(c.data_ptr() for c in caches)
        scale_pointers = (
            tuple(
                s.data_ptr() for attn in attns for s in (attn._k_scale, attn._v_scale)
            )
            if fp8_dtype is not None
            else ()
        )
        if self._addresses != cache_pointers + scale_pointers:
            # A captured graph would replay the H2D copy from a transient buffer.
            assert not torch.cuda.is_current_stream_capturing()
            self._cache_ptrs = async_tensor_h2d(cache_pointers, kv.device, torch.int64)
            self._scale_ptrs = (
                async_tensor_h2d(scale_pointers, kv.device, torch.int64)
                if scale_pointers
                else None
            )
            self._addresses = cache_pointers + scale_pointers
        assert self._cache_ptrs is not None
        store_context_kv(
            kv,
            weight,
            positions,
            rope,
            self._cache_ptrs,
            slots,
            cache.view(fp8_dtype) if fp8_dtype is not None else cache,
            eps,
            self._scale_ptrs,
        )
