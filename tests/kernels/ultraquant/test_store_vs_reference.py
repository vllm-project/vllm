# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Triton UltraQuant store kernel.

The Triton kernel must produce bit-identical codes and scale bytes vs
the PyTorch reference (`reference.ultraquant_encode`).
"""

from __future__ import annotations

import pytest
import torch

from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.ultraquant.format import (
    FP4_LEVELS_SORTED,
    MIDPOINTS_SORTED,
    get_constant_c,
    k_codes_offset,
    k_scales_offset,
    n_groups,
    slot_size,
    v_codes_offset,
    v_scales_offset,
)
from vllm.v1.attention.ops.ultraquant.reference import (
    ultraquant_dequant,
    ultraquant_encode,
)
from vllm.v1.attention.ops.ultraquant.triton_store import ultraquant_store

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/HIP device"
)


def _make_cache(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
) -> torch.Tensor:
    slot_b = slot_size(head_dim)
    return torch.zeros(
        num_blocks, block_size, num_kv_heads, slot_b, dtype=torch.uint8, device=device
    )


def _read_codes_and_scales(
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
):
    """Pull (k_codes, k_scale_bytes, v_codes, v_scale_bytes) for each
    (token, head) from the AoS slot layout. Scales come back as uint8
    (one E8M0 byte per group)."""
    block_size = kv_cache.shape[1]
    N = slot_mapping.shape[0]
    Gk = n_groups(head_dim)

    k_codes_off = k_codes_offset(head_dim)
    k_scales_off = k_scales_offset(head_dim)
    v_codes_off = v_codes_offset(head_dim)
    v_scales_off = v_scales_offset(head_dim)
    codes_bytes = head_dim // 2

    k_codes = torch.zeros(
        N, num_kv_heads, codes_bytes, dtype=torch.uint8, device=kv_cache.device
    )
    k_scale_bytes = torch.zeros(
        N, num_kv_heads, Gk, dtype=torch.uint8, device=kv_cache.device
    )
    v_codes = torch.zeros_like(k_codes)
    v_scale_bytes = torch.zeros_like(k_scale_bytes)

    for ti in range(N):
        slot = int(slot_mapping[ti].item())
        if slot < 0:
            continue
        blk = slot // block_size
        off = slot % block_size
        for h in range(num_kv_heads):
            slot_bytes = kv_cache[blk, off, h]  # [slot_size_aligned] uint8

            k_codes[ti, h] = slot_bytes[k_codes_off : k_codes_off + codes_bytes]
            k_scale_bytes[ti, h] = slot_bytes[k_scales_off : k_scales_off + Gk]
            v_codes[ti, h] = slot_bytes[v_codes_off : v_codes_off + codes_bytes]
            v_scale_bytes[ti, h] = slot_bytes[v_scales_off : v_scales_off + Gk]

    return k_codes, k_scale_bytes, v_codes, v_scale_bytes


@pytest.mark.parametrize("heavy_tail", [False, True])
def test_dual_exponent_minimizes_group_error(heavy_tail):
    """Use an independent nearest-level search on both candidate grids."""
    rng = torch.Generator().manual_seed(67176)
    x = torch.randn(4096, 32, generator=rng)
    if heavy_tail:
        x /= torch.randn(4, *x.shape, generator=rng).square().mean(0).sqrt()
    # OCP and its next exponent miss the optimum for the first group.
    x[0] = 0.25
    x[0, 0] = 4
    x[1] = 3.5  # equal errors, prefer the larger scale
    x[2] = 0
    x[3] = 7
    x[4] = 0.25
    x[4, 0] = 143 / 32  # the maximum exactly offsets the 31 smaller values

    def encode(c=None):
        enc = ultraquant_encode(x, rotate=False, constant_c=c)
        err = (ultraquant_dequant(enc, 32).double() - x).square().sum(-1)
        return enc.scales_fp32.squeeze(-1), err

    scale, error = encode()
    fixed_scale, fixed_error = encode(get_constant_c())
    assert torch.equal(fixed_scale, (x.abs().amax(-1) * 0.156).log2().round().exp2())
    assert (error <= fixed_error).all()
    assert error.sum() < 0.75 * fixed_error.sum()

    levels = torch.tensor(FP4_LEVELS_SORTED, dtype=torch.float64)
    coarse = (x.double().abs().amax(-1) / 7).log2().floor().exp2() * 2

    def sse(s):
        distances = x.double().unsqueeze(-1) - s[:, None, None] * levels
        return distances.square().amin(-1).sum(-1)

    fine_error, coarse_error = sse(coarse / 2), sse(coarse)
    expected = torch.where(fine_error < coarse_error, coarse / 2, coarse)
    assert torch.equal(scale, expected)
    assert torch.equal(error, torch.minimum(fine_error, coarse_error))


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("constant_c", [None, 0.156, 1.0])
def test_store_scale_boundaries(dtype, head_dim, constant_c):
    info = torch.finfo(dtype)
    set_random_seed(67176)
    x = torch.randn(8, 1, head_dim, dtype=dtype, device="cuda")
    x[:6].zero_()
    x[1, 0, ::32] = info.max
    x[2] = info.tiny
    x[3] = 0.25
    x[3, :, ::32] = 4
    x[4] = -3.5
    x[5, 0, ::32] = 7
    # At scale 1, both signs must break exact midpoint ties downward.
    x[6] = 0
    x[6, 0, :14] = torch.tensor(MIDPOINTS_SORTED, dtype=dtype, device=x.device)
    slots = torch.arange(len(x), device=x.device)
    cache = _make_cache(1, 32, 1, head_dim, x.device)
    key = x.clone()
    key[1, 0, 32:] = 0
    ultraquant_store(key, x, cache, slots, constant_c=constant_c)
    k = ultraquant_encode(key, constant_c=constant_c)
    v = ultraquant_encode(x, rotate=False, constant_c=constant_c)
    expected = torch.cat(
        [k.codes_packed, k.scale_bytes, v.codes_packed, v.scale_bytes], dim=-1
    )
    assert torch.equal(cache[0, : len(x)], expected)
    assert not expected[0].any()
    zero_groups = (x.unflatten(-1, (-1, 32)) == 0).all(-1)
    assert torch.equal(v.scale_bytes == 0, zero_groups)
    assert (v.scale_bytes < 255).all()
    if dtype == torch.bfloat16:
        assert (v.scale_bytes[2] == 1).all()
        if constant_c == 1.0:
            assert (v.scale_bytes[1] == 254).all()


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("num_kv_heads", [1, 4])
@pytest.mark.parametrize("num_tokens", [1, 16, 17])
def test_store_matches_reference(dtype, head_dim, num_kv_heads, num_tokens):
    """Triton store output (codes + E8M0 scale bytes) matches the reference
    bit-exactly."""
    device = torch.device("cuda")
    set_random_seed(0xF8)

    block_size = 32
    num_blocks = max(2, (num_tokens + block_size - 1) // block_size + 1)

    key = torch.randn(num_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)
    value = torch.randn(num_tokens, num_kv_heads, head_dim, dtype=dtype, device=device)

    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    if num_tokens >= 4:
        slot_mapping[1] = -1  # skip-path test

    kv_cache = _make_cache(num_blocks, block_size, num_kv_heads, head_dim, device)

    ultraquant_store(key, value, kv_cache, slot_mapping)
    torch.accelerator.synchronize()

    ref_k = ultraquant_encode(key, rotate=True)
    ref_v = ultraquant_encode(value, rotate=False)

    k_codes, k_scale_bytes, v_codes, v_scale_bytes = _read_codes_and_scales(
        kv_cache, slot_mapping, num_kv_heads, head_dim
    )

    if num_tokens >= 4:
        assert (kv_cache[0, 1, :, :] == 0).all(), (
            "skipped slot's physical cache region was unexpectedly written"
        )

    for ti in range(num_tokens):
        slot = int(slot_mapping[ti].item())
        if slot < 0:
            continue

        assert torch.equal(k_codes[ti], ref_k.codes_packed[ti]), (
            f"K codes mismatch at token {ti}\n"
            f"got:      {k_codes[ti].cpu().numpy().tolist()[:16]}\n"
            f"expected: {ref_k.codes_packed[ti].cpu().numpy().tolist()[:16]}"
        )
        assert torch.equal(k_scale_bytes[ti], ref_k.scale_bytes[ti]), (
            f"K scale bytes mismatch at token {ti}\n"
            f"got:      {k_scale_bytes[ti].cpu().numpy().tolist()}\n"
            f"expected: {ref_k.scale_bytes[ti].cpu().numpy().tolist()}"
        )

        assert torch.equal(v_codes[ti], ref_v.codes_packed[ti]), (
            f"V codes mismatch at token {ti}"
        )
        assert torch.equal(v_scale_bytes[ti], ref_v.scale_bytes[ti]), (
            f"V scale bytes mismatch at token {ti}\n"
            f"got:      {v_scale_bytes[ti].cpu().numpy().tolist()}\n"
            f"expected: {ref_v.scale_bytes[ti].cpu().numpy().tolist()}"
        )
