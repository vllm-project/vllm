# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.multimodal.video_prune import evs as evs_module
from vllm.multimodal.video_prune.evs import (
    _compute_temporal_dissimilarity,
    compute_retained_tokens_count,
    compute_retention_mask,
)


def _legacy_compute_retention_mask(
    video_embeds: torch.Tensor,
    video_size_thw: tuple[int, int, int],
    spatial_merge_size: int,
    q: float,
) -> torch.Tensor:
    """Legacy EVS implementation computing F.cosine_similarity in input dtype."""
    T, H, W = video_size_thw
    tpf = (H // spatial_merge_size) * (W // spatial_merge_size)
    x = video_embeds.reshape(
        T, H // spatial_merge_size, W // spatial_merge_size, video_embeds.size(-1)
    )
    sim = F.cosine_similarity(x[1:], x[:-1], dim=-1)
    dissim = 1 - sim
    dissim = torch.cat([255 * torch.ones_like(x[:1, :, :, 0]), dissim], dim=0)
    flat = dissim.view(-1)
    order = torch.argsort(flat, dim=-1, descending=True, stable=True)
    retain = compute_retained_tokens_count(tpf, T, q)
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask.index_fill_(0, order[:retain], True)
    return mask


def _reference_compute_retention_mask_fp64(
    video_embeds: torch.Tensor,
    video_size_thw: tuple[int, int, int],
    spatial_merge_size: int,
    q: float,
) -> torch.Tensor:
    T, H, W = video_size_thw
    tpf = (H // spatial_merge_size) * (W // spatial_merge_size)
    total = T * tpf
    if total == 0:
        return torch.empty(0, dtype=torch.bool, device=video_embeds.device)
    x = video_embeds.to(torch.float64).reshape(
        T, H // spatial_merge_size, W // spatial_merge_size, -1
    )
    sim = F.cosine_similarity(x[1:], x[:-1], dim=-1)
    dissim = 1.0 - sim
    dissim = torch.cat([255.0 * torch.ones_like(x[:1, :, :, 0]), dissim], dim=0)
    flat = dissim.view(-1)
    order = torch.argsort(flat, dim=-1, descending=True, stable=True)
    retain = compute_retained_tokens_count(tpf, T, q)
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask.index_fill_(0, order[:retain], True)
    return mask


@pytest.mark.parametrize("num_frames", [1, 2, 4, 8])
@pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.75, 0.99, 1.0])
def test_mask_shape_dtype_and_first_frame_retention(num_frames, q):
    h, w, merge, hidden = 8, 8, 2, 64
    tpf = (h // merge) * (w // merge)
    total = num_frames * tpf
    gen = torch.Generator().manual_seed(num_frames * 17 + int(q * 100))
    embeds = torch.randn(total, hidden, generator=gen)

    mask = compute_retention_mask(embeds, (num_frames, h, w), merge, q)
    expected_retained = compute_retained_tokens_count(tpf, num_frames, q)

    assert mask.shape == (total,)
    assert mask.dtype == torch.bool
    assert mask.sum().item() == expected_retained
    assert mask[:tpf].all()


@pytest.mark.parametrize("bad_q", [-0.1, 1.01, float("nan"), float("inf")])
def test_invalid_pruning_rate_raises(bad_q):
    embeds = torch.randn(16, 8)
    with pytest.raises(ValueError, match="pruning rate q"):
        compute_retention_mask(embeds, (2, 4, 8), spatial_merge_size=2, q=bad_q)


def test_mask_empty_and_zero_hidden_input():
    embeds = torch.empty((0, 64), dtype=torch.float32)
    mask = compute_retention_mask(embeds, (0, 0, 0), spatial_merge_size=2, q=0.5)
    assert mask.shape == (0,)
    assert mask.dtype == torch.bool

    zero_d = torch.empty((16, 0), dtype=torch.float32)
    mask_zd = compute_retention_mask(zero_d, (4, 4, 4), spatial_merge_size=2, q=0.5)
    assert mask_zd.shape == (16,)
    assert mask_zd.sum().item() == 8
    assert mask_zd[:4].all()


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64]
)
@pytest.mark.parametrize("hidden_size", [1, 17, 128, 1536])
def test_mask_matches_fp64_reference_cpu(dtype, hidden_size):
    T, H, W, merge, q = 6, 8, 12, 2, 0.5
    tpf = (H // merge) * (W // merge)
    gen = torch.Generator().manual_seed(hidden_size * 7)
    frames = [torch.randn(tpf, hidden_size, generator=gen)]
    for _ in range(1, T):
        frames.append(
            0.75 * frames[-1] + 0.25 * torch.randn(tpf, hidden_size, generator=gen)
        )
    embeds = torch.cat(frames, dim=0).to(dtype)

    actual = compute_retention_mask(embeds, (T, H, W), merge, q)
    expected = _reference_compute_retention_mask_fp64(embeds, (T, H, W), merge, q)
    assert torch.equal(actual, expected)


def test_small_norm_eps_matches_cosine_similarity():
    """Verify per-vector eps=1e-8 clamp matches F.cosine_similarity on tiny norms."""
    # Includes symmetric sub-1e-4 norms (1e-6, 1e-9) and asymmetric (1e-9 vs 1.0).
    x = torch.tensor(
        [
            [[1e-9], [1e-6], [1e-5], [1e-9], [0.0]],
            [[1e-9], [1e-6], [1e-5], [1.0], [0.0]],
        ],
        dtype=torch.float32,
    )
    ref = (1.0 - F.cosine_similarity(x[1:], x[:-1], dim=-1, eps=1e-8)).reshape(-1)
    cpu_out = _compute_temporal_dissimilarity(x)
    assert torch.allclose(cpu_out, ref, atol=1e-6, rtol=1e-5)

    if torch.cuda.is_available():
        gpu_out = _compute_temporal_dissimilarity(x.cuda())
        assert torch.allclose(gpu_out.cpu(), ref, atol=1e-6, rtol=1e-5)


def test_mask_zero_and_identical_frames_stable_tie_breaking():
    T, H, W, merge, hidden = 4, 4, 4, 2, 16
    tpf = (H // merge) * (W // merge)

    # Identical power-of-two-norm frames produce exact zero dissimilarity;
    # stable=True must retain the earliest frames deterministically.
    identical = torch.ones(T * tpf, hidden)
    mask = compute_retention_mask(identical, (T, H, W), merge, q=0.5)
    expected = _reference_compute_retention_mask_fp64(
        identical, (T, H, W), merge, q=0.5
    )
    assert torch.equal(mask, expected)

    # All-zero embeddings must not produce NaN via 0/0 division.
    zeros = torch.zeros(T * tpf, hidden)
    mask_z = compute_retention_mask(zeros, (T, H, W), merge, q=0.5)
    expected_z = _reference_compute_retention_mask_fp64(zeros, (T, H, W), merge, q=0.5)
    assert torch.equal(mask_z, expected_z)

    if torch.cuda.is_available():
        mask_cu = compute_retention_mask(identical.cuda(), (T, H, W), merge, q=0.5)
        assert torch.equal(mask_cu.cpu(), expected)
        mask_z_cu = compute_retention_mask(zeros.cuda(), (T, H, W), merge, q=0.5)
        assert torch.equal(mask_z_cu.cpu(), expected_z)


def test_mask_cpu_tensor_thw_and_no_triton_fallback(monkeypatch):
    """Verify CPU LongTensor video_size_thw and PyTorch fallback without Triton."""
    T, H, W, merge, hidden, q = 6, 8, 8, 2, 128, 0.5
    tpf = (H // merge) * (W // merge)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device).manual_seed(55)
    embeds = torch.randn(
        T * tpf, hidden, generator=gen, device=device, dtype=torch.bfloat16
    )
    thw_cpu = torch.tensor([T, H, W], dtype=torch.long)

    expected = _reference_compute_retention_mask_fp64(embeds, (T, H, W), merge, q)
    monkeypatch.setattr(evs_module, "_HAS_TRITON_EVS_OPS", False)
    actual = compute_retention_mask(embeds, thw_cpu, merge, q)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64]
)
@pytest.mark.parametrize(
    "hidden_size", [1, 15, 16, 17, 1023, 1024, 1025, 1536, 3584, 4097, 8192]
)
def test_mask_matches_fp64_reference_cuda(dtype, hidden_size):
    T, H, W, merge, q = 6, 8, 12, 2, 0.5
    tpf = (H // merge) * (W // merge)
    gen = torch.Generator(device="cuda").manual_seed(hidden_size * 13)
    frames = [torch.randn(tpf, hidden_size, generator=gen, device="cuda")]
    for _ in range(1, T):
        frames.append(
            0.8 * frames[-1]
            + 0.2 * torch.randn(tpf, hidden_size, generator=gen, device="cuda")
        )
    embeds = torch.cat(frames, dim=0).to(dtype)

    actual = compute_retention_mask(embeds, (T, H, W), merge, q)
    expected = _reference_compute_retention_mask_fp64(embeds, (T, H, W), merge, q)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mask_noncontiguous_cuda_input():
    T, H, W, merge, hidden = 6, 8, 8, 2, 128
    tpf = (H // merge) * (W // merge)
    gen = torch.Generator(device="cuda").manual_seed(99)
    # Stride(-1) != 1 path (triggers contiguous copy).
    full = torch.randn(
        T * tpf, hidden * 2, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    non_contig = full[:, ::2]
    assert non_contig.stride(-1) == 2

    actual = compute_retention_mask(non_contig, (T, H, W), merge, q=0.5)
    expected = _reference_compute_retention_mask_fp64(
        non_contig, (T, H, W), merge, q=0.5
    )
    assert torch.equal(actual, expected)

    # Padded row-stride path (stride(-1) == 1, not is_contiguous()):
    # directly exercises Triton kernel's stride_t / stride_n addressing.
    padded = torch.randn(
        T * tpf, hidden + 32, generator=gen, device="cuda", dtype=torch.bfloat16
    )
    row_strided = padded[:, :hidden]
    assert row_strided.stride(-1) == 1 and not row_strided.is_contiguous()
    actual_rs = compute_retention_mask(row_strided, (T, H, W), merge, q=0.5)
    expected_rs = _reference_compute_retention_mask_fp64(
        row_strided, (T, H, W), merge, q=0.5
    )
    assert torch.equal(actual_rs, expected_rs)


def test_mask_fp32_scoring_upgrade_vs_legacy_bf16():
    """Document intended FP32 scoring upgrade over legacy BF16 tie quantization.

    In BF16, 1 - cos([1, 0], [-1/1024, 1]) rounds to 1.0, tying with
    1 - cos([1, 0], [0, 1]) == 1.0. FP32 scoring matches FP64 ground truth by
    resolving the true larger dissimilarity at token 1 instead of tie-breaking.
    """
    embeds = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0 / 1024.0, 1.0],
        ],
        dtype=torch.bfloat16,
    )
    thw = (2, 1, 2)
    legacy = _legacy_compute_retention_mask(embeds, thw, spatial_merge_size=1, q=0.25)
    fp64_ref = _reference_compute_retention_mask_fp64(
        embeds, thw, spatial_merge_size=1, q=0.25
    )
    actual_cpu = compute_retention_mask(embeds, thw, spatial_merge_size=1, q=0.25)

    assert legacy.tolist() == [True, True, True, False]
    assert fp64_ref.tolist() == [True, True, False, True]
    assert torch.equal(actual_cpu, fp64_ref)
    if torch.cuda.is_available():
        actual_cu = compute_retention_mask(
            embeds.cuda(), thw, spatial_merge_size=1, q=0.25
        )
        assert torch.equal(actual_cu.cpu(), fp64_ref)


def test_mask_rejects_non_2d_input():
    with pytest.raises(ValueError, match="2D video_embeds"):
        compute_retention_mask(torch.randn(16, 2, 8), (4, 4, 4), 2, 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("autocast_dtype", [torch.float16, torch.bfloat16])
def test_fallback_safe_under_cuda_autocast(monkeypatch, autocast_dtype):
    """Forced PyTorch fallback must not downcast bmm under CUDA autocast."""
    # Case 1: 256 * 32^2 = 262,144 overflows FP16 (max 65,504) if downcast.
    x_large = torch.full((2, 4, 256), 32.0, dtype=torch.float32, device="cuda")
    # Case 2: Non-integer fractional perturbation detects BF16 downcasting.
    x_frac = torch.tensor(
        [
            [[1.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [-1.0 / 1024.0, 1.0]],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    monkeypatch.setattr(evs_module, "_HAS_TRITON_EVS_OPS", False)

    for x in (x_large, x_frac):
        ref = _compute_temporal_dissimilarity(x)
        with torch.autocast("cuda", dtype=autocast_dtype):
            out = _compute_temporal_dissimilarity(x)
        assert torch.isfinite(out).all()
        assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.accelerator.device_count() < 2,
    reason="Requires two CUDA devices",
)
def test_evs_non_current_cuda_device():
    """Triton kernel must execute cleanly on a non-current CUDA device."""
    T, H, W, merge, hidden, q = 6, 8, 12, 2, 256, 0.5
    tpf = (H // merge) * (W // merge)
    with torch.accelerator.device_index(0):
        embeds = torch.randn(T * tpf, hidden, device="cuda:1", dtype=torch.bfloat16)
        actual = compute_retention_mask(embeds, (T, H, W), merge, q)
    expected = _reference_compute_retention_mask_fp64(embeds, (T, H, W), merge, q)
    assert actual.device == embeds.device
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mask_zero_cuda_syncs():
    T, H, W, merge, hidden = 16, 16, 16, 2, 1536
    tpf = (H // merge) * (W // merge)
    embeds = torch.randn(T * tpf, hidden, device="cuda", dtype=torch.bfloat16)

    # Warm up Triton compilation before enabling sync error mode.
    _ = compute_retention_mask(embeds, (T, H, W), merge, q=0.5)
    torch.accelerator.synchronize()

    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        mask = compute_retention_mask(embeds, (T, H, W), merge, q=0.5)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    # Assertion runs after restoring sync_debug_mode since .item() synchronizes.
    assert mask.sum().item() == compute_retained_tokens_count(tpf, T, 0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mask_torch_compile_fullgraph(monkeypatch):
    T, H, W, merge, hidden = 8, 8, 12, 2, 256
    tpf = (H // merge) * (W // merge)
    embeds = torch.randn(T * tpf, hidden, device="cuda", dtype=torch.bfloat16)

    # Verify fullgraph on CUDA Triton path (confirm Triton path is active).
    assert evs_module._HAS_TRITON_EVS_OPS
    eager = compute_retention_mask(embeds, (T, H, W), merge, q=0.5)
    compiled = torch.compile(compute_retention_mask, fullgraph=True)(
        embeds, (T, H, W), merge, q=0.5
    )
    assert torch.equal(eager, compiled)

    # Verify fullgraph on PyTorch fallback path (no Triton).
    monkeypatch.setattr(evs_module, "_HAS_TRITON_EVS_OPS", False)
    eager_fb = compute_retention_mask(embeds, (T, H, W), merge, q=0.5)
    compiled_fb = torch.compile(compute_retention_mask, fullgraph=True)(
        embeds, (T, H, W), merge, q=0.5
    )
    assert torch.equal(eager_fb, compiled_fb)
