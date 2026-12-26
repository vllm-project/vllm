# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""octave3_mla: the packed-row store, the BF16 row expansion, and the ROCm
sparse MLA Triton kernels reading packed rows in place."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform


def _on_cdna() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() >= 3


pytestmark = pytest.mark.skipif(
    not _on_cdna(), reason="octave3_mla kernels need a CDNA3 or CDNA4 GPU"
)

LATENT, GROUP = 512, 64
NUM_SLOTS, BLOCK = 1 << 14, 16


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _store(rope: int, seed: int = 0):
    from vllm.v1.attention.ops.octave_mla import row_bytes
    from vllm.v1.attention.ops.octave_mla.store import store_octave3_mla

    torch.manual_seed(seed)
    dev = "cuda"
    # Uneven per-dim magnitudes, as in real latents.
    kv_c = torch.randn(NUM_SLOTS, LATENT, device=dev) * torch.linspace(
        0.2, 2.0, LATENT, device=dev
    )
    kv_c = kv_c.bfloat16()
    k_pe = None
    if rope:
        k_pe = torch.randn(NUM_SLOTS, rope, device=dev) * torch.linspace(
            0.5, 8.0, rope, device=dev
        )
        k_pe = k_pe.bfloat16()
    pitch = row_bytes(LATENT + rope)
    cache = torch.zeros(NUM_SLOTS // BLOCK, BLOCK, pitch, dtype=torch.uint8, device=dev)
    store_octave3_mla(kv_c, torch.arange(NUM_SLOTS, device=dev), cache, k_pe)
    return kv_c, k_pe, cache.view(NUM_SLOTS, pitch)


def test_octave3_row_bytes():
    from vllm.v1.attention.ops.octave_mla import row_bytes

    # 3-bit codes + one fp16 scale per 64 dims; rope dims in fp8 + fp32 scale.
    assert row_bytes(LATENT) == 208
    assert row_bytes(LATENT + 64) == 276


def test_octave3_rotation_fold():
    """W_UK / W_UV folded with the rotation act on the rotated latent as the
    original weights act on the latent: (c R) W' == c W."""
    from vllm.v1.attention.ops.octave_mla import fold_rotation, rotation

    torch.manual_seed(0)
    w = torch.randn(LATENT, 8, 192, device="cuda")
    c = torch.randn(4, LATENT, device="cuda")
    y = c @ rotation(LATENT, "cuda")
    torch.testing.assert_close(
        y @ fold_rotation(w).flatten(1), c @ w.flatten(1), atol=1e-3, rtol=1e-3
    )


def test_octave3_rotation_is_orthonormal():
    from vllm.v1.attention.ops.octave_mla import rotation

    r = rotation(LATENT, "cuda")
    eye = torch.eye(LATENT, device="cuda")
    torch.testing.assert_close(r @ r.T, eye, atol=1e-5, rtol=0)


@pytest.mark.parametrize("rope", [0, 64])
def test_octave3_store_expand_roundtrip(rope):
    from vllm.v1.attention.ops.octave_mla import rotation
    from vllm.v1.attention.ops.octave_mla.read import expand_octave3_rows

    kv_c, k_pe, rows = _store(rope)
    slots = torch.arange(NUM_SLOTS, device="cuda")
    out = expand_octave3_rows(rows, slots, LATENT + rope).float()

    # The latent is stored rotated; each 64-dim group's scale keeps dot
    # products unbiased: y . y_hat == |y|^2.
    y = (kv_c.float() @ rotation(LATENT, "cuda")).view(NUM_SLOTS, -1, GROUP)
    y_hat = out[:, :LATENT].view(NUM_SLOTS, -1, GROUP)
    ratio = (y * y_hat).sum(-1) / (y * y).sum(-1)
    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=2e-2, rtol=0)
    # 3-bit Lloyd-Max on Gaussian-like data: about 0.19 relative error.
    assert _rel(y_hat, y) < 0.25

    if rope:
        assert k_pe is not None
        # Rope dims: fp8 e4m3 with one fp32 scale (amax / 448) per row.
        scale = k_pe.float().abs().amax(-1, keepdim=True) / 448
        ref = (k_pe.float() / scale).to(torch.float8_e4m3fn).float() * scale
        # Triton and torch may round a value to neighbouring fp8 steps (at most
        # 12.5% apart), and only rarely; below fp8's normal range (2^-6 times
        # the scale) they may also differ in how subnormals are handled.
        step = scale * 2.0**-6
        diff = (out[:, LATENT:] - ref).abs()
        assert (diff <= 0.13 * ref.abs() + step).all()
        assert (diff > 1e-2 * ref.abs() + step).float().mean() < 1e-3
        # The latent bytes of a rope row are the rope-free row.
        _, _, rows_nope = _store(0)
        torch.testing.assert_close(rows[:, : rows_nope.shape[1]], rows_nope)


def _attend(q, kv, dtype, rope, indices, indptr, decode_splits=0):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_sparse_attn_decode_bf16,
        rocm_sparse_attn_prefill,
    )

    out = torch.empty(
        q.shape[0], q.shape[1], LATENT, dtype=torch.bfloat16, device="cuda"
    )
    kw = dict(
        q=q,
        kv=kv,
        scale=(LATENT + rope) ** -0.5,
        head_dim=LATENT + rope,
        nope_head_dim=LATENT,
        rope_head_dim=rope,
        attn_sink=None,
        output=out,
        ragged_indices=indices,
        ragged_indptr=indptr,
        kv_cache_dtype=dtype,
    )
    if decode_splits:
        rocm_sparse_attn_decode_bf16(num_splits=decode_splits, **kw)
    else:
        rocm_sparse_attn_prefill(indices=None, topk_length=None, **kw)
    return out.float()


def _ragged(lens):
    dev = "cuda"
    idx = [torch.randperm(NUM_SLOTS, device=dev)[:n] for n in lens]
    indptr = torch.zeros(len(lens) + 1, device=dev, dtype=torch.int32)
    indptr[1:] = torch.cumsum(torch.tensor(lens, device=dev, dtype=torch.int32), 0)
    return idx, torch.cat(idx).to(torch.int32), indptr


@pytest.mark.parametrize("rope", [0, 64])
@pytest.mark.parametrize("decode_splits", [0, 1, 4])
def test_octave3_packed_read_matches_expanded_rows(rope, decode_splits):
    """Kernel consistency: the in-place packed read must match attention over
    the same rows expanded to BF16 (the prefill path)."""
    from vllm.v1.attention.ops.octave_mla.read import expand_octave3_rows

    _, _, rows = _store(rope)
    head = LATENT + rope
    expanded = expand_octave3_rows(rows, torch.arange(NUM_SLOTS, device="cuda"), head)
    lens = [2048, 37, 2048, 700]
    _, indices, indptr = _ragged(lens)
    q = (torch.randn(len(lens), 16, head, device="cuda") * 0.3).bfloat16()

    packed = _attend(
        q,
        rows.view(-1, 1, rows.shape[1]),
        "octave3_mla",
        rope,
        indices,
        indptr,
        decode_splits,
    )
    ref = _attend(q, expanded.view(-1, 1, head), "auto", rope, indices, indptr)
    assert torch.isfinite(packed).all()
    assert _rel(packed, ref) < 2e-2


@pytest.mark.parametrize("rope", [0, 64])
@pytest.mark.parametrize("decode_splits", [0, 8])
def test_octave3_batch_invariance(rope, decode_splits):
    """A row's output does not depend on the other rows in the batch."""
    _, _, rows = _store(rope)
    head = LATENT + rope
    kv = rows.view(-1, 1, rows.shape[1])
    lens = [2048 if i % 3 else 5 + 97 * i for i in range(8)]
    idx, indices, indptr = _ragged(lens)
    q = (torch.randn(len(lens), 32, head, device="cuda") * 0.3).bfloat16()

    batched = _attend(q, kv, "octave3_mla", rope, indices, indptr, decode_splits)
    for i, sel in enumerate(idx):
        one_ptr = torch.tensor([0, sel.numel()], device="cuda", dtype=torch.int32)
        alone = _attend(
            q[i : i + 1],
            kv,
            "octave3_mla",
            rope,
            sel.to(torch.int32),
            one_ptr,
            decode_splits,
        )[0]
        torch.testing.assert_close(batched[i], alone, atol=0, rtol=0)


@pytest.mark.parametrize("rope", [0, 64])
def test_octave3_prefill_rows_strided_cache(rope):
    """The prefill expansion maps ragged slot indices to its BF16 rows on a
    cache whose block stride exceeds the block size (layers interleaved)."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        _octave3_prefill_rows,
    )
    from vllm.v1.attention.ops.octave_mla import row_bytes
    from vllm.v1.attention.ops.octave_mla.read import expand_octave3_rows

    torch.manual_seed(0)
    dev = "cuda"
    head = LATENT + rope
    pitch = row_bytes(head)
    block_size, stride, num_blocks = 4, 12, 4096
    cache = torch.randint(
        0, 255, (num_blocks * stride, pitch), dtype=torch.uint8, device=dev
    )
    # Finite fp16 scales (and fp8 rope bytes / fp32 rope scale).
    cache[:, 3 * LATENT // 8 :] = 0x3C
    table = torch.randperm(num_blocks, device=dev)[: 3 * 64].view(3, 64).int()
    idx = (
        table[1:].long()[:, :, None] * stride + torch.arange(block_size, device=dev)
    ).reshape(-1)
    idx = idx[torch.randperm(idx.numel(), device=dev)[:3000]].int()
    md = SimpleNamespace(
        block_size=block_size,
        max_seq_len=64 * block_size,
        prefill_max_seq_len=64 * block_size,
        block_table=table,
        num_decodes=1,
        num_prefills=2,
        paged_kv_indices=idx,
    )
    rows, remapped = _octave3_prefill_rows(cache.view(-1, 1, pitch), md, head, stride)
    want = expand_octave3_rows(cache, idx, head)
    torch.testing.assert_close(rows.view(-1, head)[remapped.long()], want)
