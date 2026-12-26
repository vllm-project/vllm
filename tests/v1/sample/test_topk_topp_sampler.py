# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from types import SimpleNamespace

import pytest
import torch
from torch import Generator

from tests.utils import large_gpu_mark
from vllm.platforms import CpuArchEnum, current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.cpu.topk_topp_sampler import apply_top_k_top_p_cpu
from vllm.v1.worker.gpu.sample.topk_topp_sampler import (
    apply_top_k_top_p,
    apply_top_k_top_p_pytorch,
)

DEVICE_TYPE = current_platform.device_type
# FP64 mass by which a top-p cut may miss the reference's (FP32 exp); the ROCm gfx950
# top-p route also rounds to fixed point.
MASS_TOL, ROUTE_MASS_TOL = 1e-7, 1e-6

BATCH_SIZE = 1024
VOCAB_SIZE = 128 * 1024


def _flashinfer_topk_topp_supported() -> bool:
    """True iff the FlashInfer top-k/top-p sampler is usable on this host.

    Mirrors the gate in `Sampler`: CUDA + flashinfer
    importable + GPU compute capability supported by the FlashInfer
    backend + more than 16 SMs.
    """
    if not current_platform.is_cuda():
        return False
    try:
        import flashinfer  # noqa: F401

        from vllm.v1.attention.backends.flashinfer import FlashInferBackend
    except ImportError:
        return False
    capability = current_platform.get_device_capability()
    if capability is None:
        return False
    return FlashInferBackend.supports_compute_capability(capability) and (
        current_platform.num_compute_units(torch.accelerator.current_device_index())
        > 16
    )


FLASHINFER_TOPK_TOPP_SUPPORTED = _flashinfer_topk_topp_supported()


@pytest.fixture(autouse=True)
def reset_default_device():
    """Explicitly set the default device, which can affect subsequent tests.
    Adding this fixture helps avoid this problem.
    """
    original_device = torch.get_default_device()
    yield
    torch.set_default_device(original_device)


def test_topk_impl_equivalence():
    torch.set_default_device(DEVICE_TYPE)
    generator = Generator(device=DEVICE_TYPE).manual_seed(33)

    logits = torch.rand((BATCH_SIZE, VOCAB_SIZE), generator=generator)

    # Random top-k values between 1 and 9.
    k = torch.randint(1, 10, (BATCH_SIZE,), generator=generator)

    # Set k=vocab_size for ~50% of requests in the batch (top-k disabled).
    k.masked_fill_(
        torch.randint(0, 2, (BATCH_SIZE,), generator=generator, dtype=bool), VOCAB_SIZE
    )

    # Top-k only implementation
    result1 = apply_top_k_top_p_pytorch(logits=logits.clone(), k=k, p=None)

    # Top-p + top-k
    no_op_top_p = torch.tensor([1.0])
    result2 = apply_top_k_top_p_pytorch(logits=logits.clone(), k=k, p=no_op_top_p)

    assert torch.allclose(result1, result2)


@pytest.mark.skipif(
    not FLASHINFER_TOPK_TOPP_SUPPORTED,
    reason="Requires CUDA and flashinfer",
)
def test_flashinfer_sampler_fallback_when_jit_cannot_target_gpu(monkeypatch):
    """FlashInfer swallows arch-detection errors (e.g. SM 12.x with a CUDA
    toolkit older than 12.9), leaving an empty target-arch set that makes
    every JIT spec fail with a misleading "requires sm75 or higher" error at
    first use, killing the engine during startup profiling (issue #42393).
    The sampler gate must detect this and fall back to native sampling, and
    surface the real reason when the user explicitly opted in.
    """
    import flashinfer.jit.core
    from flashinfer.compilation_context import CompilationContext

    from vllm.v1.worker.gpu.sample.topk_topp_sampler import flashinfer_sampler_supported

    def fake_check_cuda_arch():
        raise RuntimeError("FlashInfer requires GPUs with sm75 or higher")

    def fake_normalize_cuda_arch(major, minor):
        raise RuntimeError("SM 12.x requires CUDA >= 12.9")

    monkeypatch.setattr(flashinfer.jit.core, "check_cuda_arch", fake_check_cuda_arch)
    monkeypatch.setattr(
        CompilationContext,
        "_normalize_cuda_arch",
        staticmethod(fake_normalize_cuda_arch),
    )

    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    assert flashinfer_sampler_supported() is False

    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    with pytest.raises(RuntimeError, match="SM 12.x requires CUDA >= 12.9"):
        flashinfer_sampler_supported()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_flashinfer_sampler_fallback_when_flashinfer_disabled(monkeypatch):
    """Without flashinfer-cubin, nvcc or ninja, FlashInfer cannot build its
    sampling kernels, so the sampler must fall back to native sampling."""
    from vllm.v1.worker.gpu.sample import topk_topp_sampler

    monkeypatch.setattr(topk_topp_sampler, "has_flashinfer", lambda: False)

    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    assert topk_topp_sampler.flashinfer_sampler_supported() is False

    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    with pytest.raises(RuntimeError, match="FlashInfer kernels are disabled"):
        topk_topp_sampler.flashinfer_sampler_supported()


# =============================================================================
# Triton kernel tests
# =============================================================================


def _triton_kernel_available() -> bool:
    if not HAS_TRITON:
        return False
    from vllm.v1.worker.gpu.sample.topk_topp_triton import _supported_device

    return _supported_device()


TRITON_KERNEL_AVAILABLE = _triton_kernel_available()


@pytest.mark.skipif(
    not TRITON_KERNEL_AVAILABLE, reason="requires CUDA SM80+ or ROCm gfx942/gfx950"
)
class TestTritonTopkTopp:
    """Tests for the Triton top-k/top-p kernel."""

    @pytest.fixture(autouse=True, scope="class")
    def platform_kernel_values(self):
        """Launch with the platform's kernel values, as worker init does."""
        current_platform.register_triton_kernel_overrides()

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test fixtures."""
        torch.set_default_device(DEVICE_TYPE)
        self.generator = Generator(device=DEVICE_TYPE).manual_seed(42)

    def _compare_results(
        self,
        logits: torch.Tensor,
        k: torch.Tensor | None,
        p: torch.Tensor | None,
    ):
        """Compare Triton kernel results with PyTorch sorting implementation.

        For top-k only, we expect exact match.
        For top-p (with or without top-k), we allow small differences due to
        floating-point precision in probability sum calculations.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        # Clone logits for both implementations
        logits_pytorch = logits.clone()
        logits_triton = logits.clone().to(torch.float32)

        # Apply PyTorch sorting implementation
        result_pytorch = apply_top_k_top_p_pytorch(logits_pytorch, k, p)

        # Apply Triton kernel
        k_i32 = k.to(torch.int32) if k is not None else None
        p_f32 = p.to(torch.float32) if p is not None else None
        result_triton = apply_top_k_top_p_triton(logits_triton, k_i32, p_f32)

        # Compare kept counts per row
        pytorch_kept = (result_pytorch != float("-inf")).sum(dim=-1)
        triton_kept = (result_triton != float("-inf")).sum(dim=-1)

        if p is None:
            # Top-k only: Triton keeps exactly k (index-ordered tie-break at
            # the k-th value) while the sort-based reference keeps all ties,
            # so PyTorch may only keep extra tokens tied with the k-th value.
            pytorch_mask = result_pytorch != float("-inf")
            triton_mask = result_triton != float("-inf")
            kth = torch.where(triton_mask, logits.float(), float("inf"))
            kth = kth.amin(dim=-1, keepdim=True).expand_as(logits)
            extra = pytorch_mask & ~triton_mask
            assert not (triton_mask & ~pytorch_mask).any() and torch.equal(
                logits.float()[extra], kth[extra]
            ), (
                f"Top-k mask mismatch: PyTorch kept {pytorch_kept.tolist()}, "
                f"Triton kept {triton_kept.tolist()}"
            )
        else:
            # Top-p involved: allow small differences
            # Either < 1% of kept values OR < 5 values absolute
            max_diff = (pytorch_kept - triton_kept).abs().max().item()
            max_kept = pytorch_kept.max().item()
            if max_kept > 0 and max_diff > 3:
                diff_pct = max_diff / max_kept * 100
                assert diff_pct < 0.5, (
                    f"Top-p mask difference too large: {diff_pct:.2f}% "
                    f"(max diff {max_diff} values out of {max_kept})"
                )

    @pytest.mark.parametrize("batch_size", [1, 8, 32, 128, 512, 1024])
    @pytest.mark.parametrize("vocab_size", [1024, 32000, 128256])
    def test_topk_only(self, batch_size: int, vocab_size: int):
        """Test top-k only (p=None)."""
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        k = torch.randint(
            1, min(100, vocab_size), (batch_size,), generator=self.generator
        )
        # Randomly disable top-k for some rows (~25%)
        disable_mask = torch.randint(0, 4, (batch_size,), generator=self.generator) == 0
        k.masked_fill_(disable_mask, vocab_size)

        self._compare_results(logits, k, p=None)

    @pytest.mark.parametrize("batch_size", [1, 8, 32, 48, 128, 512, 1024])
    @pytest.mark.parametrize("vocab_size", [1024, 32000, 128256])
    def test_topp_only(self, batch_size: int, vocab_size: int):
        """Test top-p only (k=None)."""
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        p = torch.rand(batch_size, generator=self.generator) * 0.9 + 0.1  # [0.1, 1.0]
        # Randomly disable top-p for some rows (~25%)
        disable_mask = torch.randint(0, 4, (batch_size,), generator=self.generator) == 0
        p.masked_fill_(disable_mask, 1.0)

        self._compare_results(logits, k=None, p=p)

    @pytest.mark.parametrize("batch_size", [1, 8, 32, 48, 128, 512, 1024])
    @pytest.mark.parametrize("vocab_size", [1024, 32000, 128256])
    def test_topk_and_topp(self, batch_size: int, vocab_size: int):
        """Test combined top-k and top-p."""
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        k = torch.randint(
            1, min(100, vocab_size), (batch_size,), generator=self.generator
        )
        p = torch.rand(batch_size, generator=self.generator) * 0.9 + 0.1  # [0.1, 1.0]

        # Randomly disable top-k for some rows (~25%)
        disable_k = torch.randint(0, 4, (batch_size,), generator=self.generator) == 0
        k.masked_fill_(disable_k, vocab_size)
        # Randomly disable top-p for some rows (~25%)
        disable_p = torch.randint(0, 4, (batch_size,), generator=self.generator) == 0
        p.masked_fill_(disable_p, 1.0)

        self._compare_results(logits, k, p)

    @pytest.mark.parametrize("batch_size", [8, 48, 64])
    @pytest.mark.parametrize("vocab_size", [151936, 200064, 262144])
    def test_topk_and_topp_large_vocab(self, batch_size: int, vocab_size: int):
        """Mixed batches at vocab sizes where the split top-p pipeline uses
        its largest split counts (up to _SPLIT_MAX_SPLITS)."""
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        k = torch.randint(1, 100, (batch_size,), generator=self.generator)
        p = torch.rand(batch_size, generator=self.generator) * 0.9 + 0.1
        # Rows cycle through top-k + top-p, top-p only, top-k only, neither.
        k[1::4] = vocab_size
        p[2::4] = 1.0
        k[3::4] = vocab_size
        p[3::4] = 1.0

        self._compare_results(logits, k, p)

    def test_both_disabled(self):
        """Test when both k and p are None (should be no-op)."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        logits = torch.randn(32, 1024, generator=self.generator, dtype=torch.float32)
        logits_clone = logits.clone()

        result = apply_top_k_top_p_triton(logits_clone, k=None, p=None)

        assert torch.equal(result, logits), "Should be no-op when both k and p are None"

    def test_extreme_k_values(self):
        """Test edge cases for k values."""
        batch_size, vocab_size = 16, 1024
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )

        # k=1 (keep only top 1)
        k = torch.ones(batch_size, dtype=torch.int32)
        self._compare_results(logits.clone(), k, p=None)

        # k=vocab_size (keep all)
        k = torch.full((batch_size,), vocab_size, dtype=torch.int32)
        self._compare_results(logits.clone(), k, p=None)

        # Mixed extreme values
        k = torch.tensor([1, vocab_size, 2, vocab_size - 1] * 4, dtype=torch.int32)
        self._compare_results(logits.clone(), k, p=None)

    def test_extreme_p_values(self):
        """Test edge cases for p values."""
        batch_size, vocab_size = 16, 1024
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )

        # p close to 0 (very restrictive)
        p = torch.full((batch_size,), 0.01, dtype=torch.float32)
        self._compare_results(logits.clone(), k=None, p=p)

        # p=1.0 (keep all)
        p = torch.ones(batch_size, dtype=torch.float32)
        self._compare_results(logits.clone(), k=None, p=p)

        # Mixed values
        p = torch.tensor([0.1, 0.5, 0.9, 1.0] * 4, dtype=torch.float32)
        self._compare_results(logits.clone(), k=None, p=p)

    def test_large_batch(self):
        """Test with a large batch size."""
        batch_size, vocab_size = 512, 32000
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        k = torch.randint(1, 50, (batch_size,), generator=self.generator)
        p = torch.rand(batch_size, generator=self.generator) * 0.5 + 0.5

        self._compare_results(logits, k, p)

    @large_gpu_mark(min_gb=24)
    def test_large_batch_int64_row_offset(self):
        """Regression: per-row offset (row * vocab_size) must not overflow int32.

        Speculative decoding expands the logits batch (e.g. DFlash drafts K
        tokens per request), so batch_size * vocab_size can exceed 2**31. With
        int32 offset arithmetic the per-row pointer wraps to a negative address
        and the kernel hits a CUDA illegal memory access. Use a batch where
        batch_size * vocab_size > 2**31 and give the highest-offset row the same
        logits as row 0: an overflow there would read a different row and change
        the kept set.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        if not current_platform.is_cuda_alike():
            pytest.skip("int32 row-offset overflow is a CUDA kernel issue")
        vocab_size = 131072
        batch_size = 2**31 // vocab_size + 64  # batch_size * vocab_size > 2**31
        # logits is modified in place; the only extra device memory is the
        # per-SM scratch buffer (~num_sm * vocab), so allow ~1 GB of headroom.
        required_bytes = batch_size * vocab_size * 4 + (1 << 30)
        if torch.accelerator.get_memory_info()[0] < required_bytes:
            pytest.skip(f"needs ~{required_bytes / 1e9:.0f} GB of free GPU memory")

        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        logits[batch_size - 1] = logits[0]
        k = torch.full((batch_size,), 5, dtype=torch.int32)
        result = apply_top_k_top_p_triton(logits, k, None)
        torch.accelerator.synchronize()  # surface any async illegal memory access
        kept_first = (result[0] > float("-inf")).nonzero(as_tuple=True)[0]
        kept_last = (result[batch_size - 1] > float("-inf")).nonzero(as_tuple=True)[0]
        assert kept_first.numel() == 5, f"row 0 kept {kept_first.numel()}, expected 5"
        assert torch.equal(kept_first, kept_last), (
            "highest-offset row produced a different top-k mask than the "
            "identical row 0 (int32 row-offset overflow)"
        )

    @pytest.mark.parametrize(
        "mode",
        ["topk_only", "topp_only", "topk_and_topp"],
    )
    def test_noncontiguous_logits_match_contiguous(self, mode: str):
        """Non-contiguous logits views should behave like contiguous inputs."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        device = torch.device(DEVICE_TYPE)
        batch_size, vocab_size, pad = 16, 4096, 8
        backing = torch.full(
            (batch_size, vocab_size + pad),
            -1000.0,
            device=device,
            dtype=torch.float32,
        )
        base = torch.linspace(
            10.0, -10.0, vocab_size, device=device, dtype=torch.float32
        )
        source = base[None, :] + (
            torch.arange(batch_size, device=device, dtype=torch.float32)[:, None]
            / 1000.0
        )

        logits = backing[:, :vocab_size]
        logits.copy_(source)
        contig_logits = source.clone()
        pytorch_logits = source.clone()

        assert logits.shape == (batch_size, vocab_size)
        assert logits.stride() == (vocab_size + pad, 1)
        assert not logits.is_contiguous()

        k: torch.Tensor | None = None
        p: torch.Tensor | None = None
        if mode in ("topk_only", "topk_and_topp"):
            k = torch.full((batch_size,), 154, device=device, dtype=torch.int32)
        if mode in ("topp_only", "topk_and_topp"):
            p = torch.full((batch_size,), 0.95, device=device, dtype=torch.float32)

        noncontig_out = apply_top_k_top_p_triton(logits, k, p)
        contig_out = apply_top_k_top_p_triton(contig_logits, k, p)
        pytorch_out = apply_top_k_top_p_pytorch(pytorch_logits, k, p)

        assert noncontig_out.data_ptr() == logits.data_ptr()
        assert not noncontig_out.is_contiguous()
        assert torch.equal(logits, noncontig_out)
        assert torch.equal(torch.isfinite(noncontig_out), torch.isfinite(contig_out))
        assert torch.equal(torch.isfinite(noncontig_out), torch.isfinite(pytorch_out))

    # -----------------------------------------------------------------
    # Tests for -inf logits (e.g. from grammar / structured output masks)
    # -----------------------------------------------------------------

    @pytest.mark.parametrize("inf_fraction", [0.5, 0.9, 0.99])
    def test_topk_with_neginf_logits(self, inf_fraction: float):
        """Top-k with many -inf logits (simulating grammar bitmask).

        The kernel must not produce NaN when most logits are -inf, which
        can happen when structured-output grammar masks are applied before
        sampling.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 32, 128256
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        # Mask a fraction of logits to -inf.
        mask = (
            torch.rand(batch_size, vocab_size, generator=self.generator) < inf_fraction
        )
        logits[mask] = float("-inf")

        k = torch.randint(
            1, 50, (batch_size,), generator=self.generator, dtype=torch.int32
        )
        result = apply_top_k_top_p_triton(logits.clone(), k, None)

        assert not result.isnan().any(), "NaN found in top-k result with -inf logits"
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept <= k[i].item(), f"Row {i}: kept {kept} > k={k[i].item()}"
            # At least one value should survive unless the row was all -inf.
            finite_in = (logits[i] > float("-inf")).sum().item()
            if finite_in > 0:
                assert kept > 0, f"Row {i}: no tokens kept despite finite input"

    @pytest.mark.parametrize("inf_fraction", [0.5, 0.9, 0.99])
    def test_topp_with_neginf_logits(self, inf_fraction: float):
        """Top-p with many -inf logits."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 32, 128256
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        mask = (
            torch.rand(batch_size, vocab_size, generator=self.generator) < inf_fraction
        )
        logits[mask] = float("-inf")

        p = (
            torch.rand(batch_size, generator=self.generator, dtype=torch.float32) * 0.9
            + 0.1
        )
        result = apply_top_k_top_p_triton(logits.clone(), None, p)

        assert not result.isnan().any(), "NaN found in top-p result with -inf logits"
        for i in range(batch_size):
            finite_in = (logits[i] > float("-inf")).sum().item()
            kept = (result[i] > float("-inf")).sum().item()
            if finite_in > 0:
                assert kept > 0, f"Row {i}: no tokens kept despite finite input"

    @pytest.mark.parametrize("inf_fraction", [0.5, 0.9, 0.99])
    def test_topk_topp_with_neginf_logits(self, inf_fraction: float):
        """Combined top-k + top-p with many -inf logits."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 32, 128256
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        mask = (
            torch.rand(batch_size, vocab_size, generator=self.generator) < inf_fraction
        )
        logits[mask] = float("-inf")

        k = torch.randint(
            1, 50, (batch_size,), generator=self.generator, dtype=torch.int32
        )
        p = (
            torch.rand(batch_size, generator=self.generator, dtype=torch.float32) * 0.9
            + 0.1
        )
        result = apply_top_k_top_p_triton(logits.clone(), k, p)

        assert not result.isnan().any(), (
            "NaN found in top-k+top-p result with -inf logits"
        )
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept <= k[i].item(), f"Row {i}: kept {kept} > k={k[i].item()}"

    def test_all_neginf_logits(self):
        """All logits are -inf (fully masked). Kernel should be a no-op."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 16, 128256
        logits = torch.full(
            (batch_size, vocab_size), float("-inf"), dtype=torch.float32
        )

        k = torch.randint(
            1, 50, (batch_size,), generator=self.generator, dtype=torch.int32
        )
        p = torch.full((batch_size,), 0.9, dtype=torch.float32)

        # top-k only
        result = apply_top_k_top_p_triton(logits.clone(), k, None)
        assert not result.isnan().any(), "NaN from all-inf top-k"
        assert (result == float("-inf")).all(), "Expected all -inf unchanged"

        # top-p only
        result = apply_top_k_top_p_triton(logits.clone(), None, p)
        assert not result.isnan().any(), "NaN from all-inf top-p"
        assert (result == float("-inf")).all(), "Expected all -inf unchanged"

        # top-k + top-p
        result = apply_top_k_top_p_triton(logits.clone(), k, p)
        assert not result.isnan().any(), "NaN from all-inf top-k+top-p"
        assert (result == float("-inf")).all(), "Expected all -inf unchanged"

    def test_few_valid_tokens_with_neginf(self):
        """Only a handful of tokens are finite per row (strict grammar)."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 32, 128256
        logits = torch.full(
            (batch_size, vocab_size), float("-inf"), dtype=torch.float32
        )
        # Allow only 5 random tokens per row to be finite.
        for i in range(batch_size):
            indices = torch.randperm(vocab_size, generator=self.generator)[:5]
            logits[i, indices] = torch.randn(
                5, generator=self.generator, dtype=torch.float32
            )

        k = torch.full((batch_size,), 50, dtype=torch.int32)
        p = torch.full((batch_size,), 0.9, dtype=torch.float32)

        # top-k only (k=50 but only 5 finite → keep all 5)
        result = apply_top_k_top_p_triton(logits.clone(), k, None)
        assert not result.isnan().any()
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept == 5, f"Row {i}: expected 5 kept, got {kept}"

        # top-k with k < num_finite
        k_small = torch.full((batch_size,), 3, dtype=torch.int32)
        result = apply_top_k_top_p_triton(logits.clone(), k_small, None)
        assert not result.isnan().any()
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept <= 3, f"Row {i}: expected <=3 kept, got {kept}"

        # top-p only
        result = apply_top_k_top_p_triton(logits.clone(), None, p)
        assert not result.isnan().any()
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept > 0, f"Row {i}: no tokens kept"

    @pytest.mark.parametrize("num_valid", [1, 2, 5, 10, 50])
    @pytest.mark.parametrize(
        "mode",
        ["topk_only", "topp_only", "topk_and_topp"],
    )
    def test_equal_logits_few_valid(self, num_valid: int, mode: str):
        """Few valid tokens all sharing the same logit value.

        This is the pattern produced by grammar bitmask filtering when
        the model assigns similar scores to the few allowed tokens.
        The ternary search can converge to a pivot equal to max_logit,
        causing the strict `>` keep_mask to exclude everything.
        Regression test for the `final_pivot >= max_logit` guard.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 32, 128256
        logits = torch.full(
            (batch_size, vocab_size), float("-inf"), dtype=torch.float32
        )
        # Set exactly `num_valid` tokens per row to the SAME finite value.
        for i in range(batch_size):
            indices = torch.randperm(vocab_size, generator=self.generator)[:num_valid]
            logits[i, indices] = 1.0  # all equal

        k: torch.Tensor | None = None
        p: torch.Tensor | None = None
        if mode in ("topk_only", "topk_and_topp"):
            k = torch.full((batch_size,), max(1, num_valid - 1), dtype=torch.int32)
        if mode in ("topp_only", "topk_and_topp"):
            p = torch.full((batch_size,), 0.95, dtype=torch.float32)

        result = apply_top_k_top_p_triton(logits.clone(), k, p)

        assert not result.isnan().any(), "NaN in equal-logit result"
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            # The key invariant: at least one token must survive.
            # With all-equal logits the pivot search can't differentiate
            # tokens, so the guard may keep more than k — that is the
            # intended safe fallback.
            assert kept > 0, (
                f"Row {i}: all tokens masked with {num_valid} equal-valued "
                f"finite logits ({mode})"
            )

    @pytest.mark.parametrize("num_valid", [2, 5, 10])
    def test_nearly_equal_logits_topp(self, num_valid: int):
        """Few valid tokens with very similar (but not identical) logits.

        Ensures the kernel handles near-degenerate probability
        distributions where the ternary search range collapses.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 32, 128256
        logits = torch.full(
            (batch_size, vocab_size), float("-inf"), dtype=torch.float32
        )
        for i in range(batch_size):
            indices = torch.randperm(vocab_size, generator=self.generator)[:num_valid]
            # Tiny spread: values in [1.0, 1.0 + 1e-6]
            logits[i, indices] = (
                1.0
                + torch.rand(num_valid, generator=self.generator, dtype=torch.float32)
                * 1e-6
            )

        p = torch.full((batch_size,), 0.95, dtype=torch.float32)
        result = apply_top_k_top_p_triton(logits.clone(), None, p)

        assert not result.isnan().any(), "NaN in nearly-equal-logit result"
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept > 0, (
                f"Row {i}: all tokens masked with {num_valid} "
                f"nearly-equal finite logits"
            )

    def test_mixed_neginf_and_normal_rows(self):
        """Batch with a mix of normal rows and heavily-masked rows."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 32, 32000
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        # Mask even rows heavily (99% -inf), leave odd rows normal.
        for i in range(0, batch_size, 2):
            mask = torch.rand(vocab_size, generator=self.generator) < 0.99
            logits[i][mask] = float("-inf")

        k = torch.randint(
            1, 50, (batch_size,), generator=self.generator, dtype=torch.int32
        )
        p = (
            torch.rand(batch_size, generator=self.generator, dtype=torch.float32) * 0.9
            + 0.1
        )

        result = apply_top_k_top_p_triton(logits.clone(), k, p)
        assert not result.isnan().any(), "NaN in mixed normal/-inf batch"
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept <= k[i].item()
            finite_in = (logits[i] > float("-inf")).sum().item()
            if finite_in > 0:
                assert kept > 0, f"Row {i}: no tokens kept"

    def test_mixed_batch_grammar_rows_get_topp(self):
        """Grammar-masked rows in a mixed top-k batch must still get top-p.

        Regression: with the split top-p pipeline active (batch <= 64), a
        row with k < vocab but <= k finite logits was covered by neither the
        monolithic kernel (standalone top-p disabled) nor the split pipeline
        (skips rows with k < vocab), so its top-p was silently dropped.
        """
        batch_size, vocab_size = 8, 32000
        logits = torch.full((batch_size, vocab_size), float("-inf"))
        # Rows 0-2: grammar rows (30 finite tokens); k=50 is a no-op for them.
        for i in range(3):
            idx = torch.randperm(vocab_size, generator=self.generator)[:30]
            logits[i, idx] = torch.randn(30, generator=self.generator)
        # Rows 3-4: p-only rows (k = vocab); rows 5-7: normal top-k+top-p.
        logits[3:5] = torch.randn(2, vocab_size, generator=self.generator)
        logits[5:] = torch.randn(3, vocab_size, generator=self.generator)
        k = torch.tensor(
            [50, 50, 50, vocab_size, vocab_size, 50, 50, 50], dtype=torch.int32
        )
        p = torch.tensor([0.5, 0.5, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9])

        self._compare_results(logits, k, p)

        # Top-p must actually trim the grammar rows beyond the (no-op) top-k.
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        kept_topk_only = (
            apply_top_k_top_p_triton(logits.clone(), k, None)[:3] != float("-inf")
        ).sum(-1)
        kept_topk_topp = (
            apply_top_k_top_p_triton(logits.clone(), k, p)[:3] != float("-inf")
        ).sum(-1)
        assert (kept_topk_topp < kept_topk_only).all(), (
            f"top-p did not trim grammar rows: {kept_topk_only.tolist()} -> "
            f"{kept_topk_topp.tolist()}"
        )

    def test_topp_tie_break_deterministic(self):
        """Boundary-duplicate trimming must be deterministic across calls.

        Regression: the split top-p mask kernel handed out the tie budget in
        cross-program atomic order, so which copies of a tied boundary value
        survived could vary between identical calls.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size = 4, 128256
        # 1000 tied top tokens; the p=0.5 boundary lands inside the tie
        # group (each tied token has mass e/(1000e+1000) ~ 0.073%).
        logits = torch.full((batch_size, vocab_size), float("-inf"))
        logits[:, :1000] = 1.0
        logits[:, 1000:2000] = 0.0
        p = torch.full((batch_size,), 0.5, dtype=torch.float32)

        results = [apply_top_k_top_p_triton(logits.clone(), None, p) for _ in range(5)]
        for r in results[1:]:
            assert torch.equal(results[0], r), "non-deterministic tie break"

        # The split pipeline now keeps the first `numkeep` copies in index
        # order, exactly like the monolithic kernel and the PyTorch impl.
        kept_idx = (results[0][0] != float("-inf")).nonzero().flatten()
        assert kept_idx.min().item() == 0
        assert kept_idx.max().item() == len(kept_idx) - 1
        pytorch_kept = (
            (apply_top_k_top_p_pytorch(logits.clone(), None, p)[0] != float("-inf"))
            .sum()
            .item()
        )
        assert len(kept_idx) == pytorch_kept

    # Both sizes take the split top-p pipeline (64 is its max batch). 1e9 / 0.6
    # models the forced logit after temperature=0.6.
    @pytest.mark.parametrize("batch_size", [4, 64], ids=["split", "split-boundary"])
    @pytest.mark.parametrize(
        "forced_logit", [1e9, 1e9 / 0.6], ids=["1e9", "1e9_over_temp0.6"]
    )
    def test_topp_keeps_forced_huge_logit(self, batch_size: int, forced_logit: float):
        """A forced logit of huge magnitude must survive top-p.

        Regression: thinking-budget forcing writes 1e9 to the end-of-thinking
        logit. The split top-p mask kernel mapped its pivot back to logit
        space as log(pivot) + log(Z) + M, which fp32 rounds to M at that
        magnitude, so every token was masked and sampling produced token 0.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        vocab_size, forced_token = 131072, 13
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        logits[:, forced_token] = forced_logit
        p = torch.full((batch_size,), 0.95, dtype=torch.float32)

        result = apply_top_k_top_p_triton(logits.clone(), None, p)
        assert (result[:, forced_token] == forced_logit).all()
        probs = result.softmax(dim=-1)
        assert not probs.isnan().any()
        assert (probs.argmax(dim=-1) == forced_token).all()
        if current_platform.is_cuda_alike():
            # Split path only; the monolithic kernel leaves this row unmasked.
            assert ((result != float("-inf")).sum(-1) == 1).all()

    def test_topp_ties_across_blocks(self):
        """The split top-p tie budget must carry across a slice's blocks.

        Regression: the split top-p mask kernel restarted its count of
        boundary-value copies at every 8192-entry block, so each block of a
        slice could keep up to `numkeep` copies of its own.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch_size, vocab_size, num_ties = 64, 151936, 4096
        # 4096 tied tokens spread over many blocks, between 64 tokens above
        # and a low tail; the p=0.75 boundary lands mid-copy in the tie group.
        tie_idx = torch.arange(num_ties) * 37
        logits = torch.full((batch_size, vocab_size), -8.0)
        logits[:, tie_idx] = 0.0
        logits[:, -64:] = 4.0
        p = torch.full((batch_size,), 0.75, dtype=torch.float32)

        kept = apply_top_k_top_p_triton(logits.clone(), None, p) != float("-inf")
        expected = apply_top_k_top_p_pytorch(logits.clone(), None, p) != float("-inf")
        num_kept, num_expected = kept.sum(dim=-1), expected.sum(dim=-1)
        assert torch.equal(num_kept, num_expected), (
            f"kept {num_kept.unique().tolist()}, "
            f"expected {num_expected.unique().tolist()}"
        )
        # Kept copies of the boundary value are the first ones in index order.
        kept_ties = kept[:, tie_idx]
        num_kept_ties = kept_ties.sum(dim=-1, keepdim=True)
        assert torch.equal(kept_ties, torch.arange(num_ties) < num_kept_ties)

    # Exact selection on every kernel path: the 32 to 256 logit tiers, the
    # histogram path with a shared gather or refinement (large k, huge nuclei,
    # ties at the cut), and the radix last resort (heavy ties).

    @pytest.mark.parametrize(
        "kind,batch,vocab,k,p",
        [
            ("normal", 8, 131072, None, 0.95),
            ("normal", 16, 248320, 20, 0.95),
            ("normal", 64, 248320, 200, None),
            ("normal", 8, 131072, 256, 0.9),
            ("normal", 8, 131072, 1000, 0.9),
            ("normal", 8, 131072, 5000, None),
            ("zipf", 8, 131072, None, 0.9),
            ("zipf", 8, 131072, 100, 0.9),
            ("zipf", 1, 248320, None, 0.95),
            ("normal", 8, 248320, None, 0.99),
            ("huge", 4, 131072, 1000, None),
            ("huge", 4, 131072, None, 0.5),
            ("huge", 4, 131072, 1000, 0.95),
            ("bias", 8, 131072, 1000, None),
            ("bias", 8, 131072, 1000, 0.95),
            ("grammar", 8, 151936, 300, None),
            ("grammar", 8, 151936, 500, 0.95),
            ("normal", 4, 131072, "max", None),
            ("bf16", 4, 131072, 300, None),
            ("bf16", 4, 131072, None, 0.99),
            ("bf16", 64, 65536, "mixed", "mixed"),
            ("zeros", 8, 65536, 20, 0.5),
            ("neginf", 8, 32000, 200, 0.9),
            ("neginf", 8, 131072, 200, 0.9),
            ("neginf", 8, 131072, 200, None),
            ("neginf", 8, 131072, None, 0.9),
            ("normal", 3, 65537, "mixed", "mixed"),
            ("normal", 5, 1000, 50, 0.9),
        ],
    )
    def test_exact_selection(self, kind, batch, vocab, k, p):
        from vllm.v1.worker.gpu.sample.topk_topp_triton import (
            apply_top_k_top_p_triton,
        )

        source = _make_logits(kind, batch, vocab, self.generator)
        k = _make_param(k, batch, vocab, self.generator, torch.int32)
        p = _make_param(p, batch, vocab, self.generator, torch.float32)
        actual = apply_top_k_top_p_triton(source.clone(), k, p)
        _assert_exact_filter(source, actual, k, p)

    @pytest.mark.parametrize("max_k", [1, 4, 32, 64])
    @pytest.mark.parametrize("use_p", [True, False])
    def test_exact_hazards_at_the_cut(self, max_k, use_p):
        """Exact cut with ties, signed zeros, underflow, -inf or NaN at the cut."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        vocab = 151936
        source = torch.randn(12, vocab, generator=self.generator) * 4
        source = source.bfloat16().float()
        k = torch.tensor(
            [1, 64, 17, 20, 20, 20, 20, 20, 20, 20, 0, 0], dtype=torch.int32
        )
        k = k.clamp(max=max_k)
        k[10:] = vocab
        source[3, ::997] = source[3].topk(int(k[3])).values[-1]
        source[4] = -30.0
        source[4, 5:65:3] = 0.5
        source[4, [9000, 70000, 140000]] = torch.tensor([2.0, 1.5, 1.0])
        source[5, 7] = 150.0
        source[6] = float("-inf")
        source[6, [0, 7, 300]] = torch.tensor([1.0, 3.0, 2.0])
        source[7] = float("nan")
        source[8] = -30.0
        source[8, 0:200:5] = torch.tensor([0.0, -0.0] * 20)
        source[8, [7, 11]] = torch.tensor([1.0, 0.5])
        source[9, [3, 50, 500]] = float("nan")
        p = torch.tensor(
            [0.9, 1 - 1e-6, 1e-6, 0.95, 0.5, 1, 0.95, 0.95, 0.9, 0.9, 0.9, 1]
        )
        p = p if use_p else None
        actual = apply_top_k_top_p_triton(source.clone(), k, p)
        # NaN is never kept, so the reference orders it as -inf.
        source, actual = (
            t.masked_fill(t.isnan(), float("-inf")) for t in (source, actual)
        )
        _assert_exact_filter(source, actual, k, p)

    @pytest.mark.parametrize("k_below_finite", [-40, 0, 1, 10])
    def test_exact_nan_with_large_k(self, k_below_finite):
        """NaN orders as -inf, also when the k cut is among the lowest finite logits."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        vocab = 32000
        source = torch.randn(8, vocab, generator=self.generator) * 10
        source[:, ::640] = float("nan")
        k = torch.full((8,), vocab - 50 - k_below_finite, dtype=torch.int32)
        actual = apply_top_k_top_p_triton(source.clone(), k, None)
        source, actual = (
            t.masked_fill(t.isnan(), float("-inf")) for t in (source, actual)
        )
        _assert_exact_filter(source, actual, k, None)

    def test_exact_nucleus_past_a_refined_pick(self):
        """A top-p-only nucleus of ~120 tokens over 300 near-tied maxima (one per
        supergroup of 256), each with a runner-up in another group. The tier refines
        the crowded bin of maxima, so only its best 64 logits are complete, and it
        used to keep 56 runners-up in place of better maxima."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        vocab, n = 131072, 300
        source = torch.full((1, vocab), -10.0)
        maxima = torch.arange(n) * 256
        source[0, maxima] = 5.0 - 0.01 * torch.randperm(n) / n
        source[0, maxima + 16] = 5.0 - 0.03
        p = torch.tensor([0.2])
        actual = apply_top_k_top_p_triton(source.clone(), None, p)
        _assert_exact_filter(source, actual, None, p)

    def test_cuda_graph_replay(self):
        """Device k/p are read at replay time, and the grid barrier resets."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import (
            apply_top_k_top_p_triton,
        )

        batch, vocab = 4, 65536
        source = torch.randn(batch, vocab, generator=self.generator)
        k = torch.tensor([1, 20, 2000, vocab], dtype=torch.int32)
        p = torch.tensor([0.1, 0.5, 0.8, 1.0])
        logits = source.clone()
        apply_top_k_top_p_triton(logits, k, p)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            apply_top_k_top_p_triton(logits, k, p)
        for _ in range(4):
            k.copy_(k.roll(1))
            p.copy_(p.roll(-1))
            logits.copy_(source)
            graph.replay()
            _assert_exact_filter(source, logits, k, p)

    def test_warmup_covers_runtime_launch(self):
        """The startup warmup compiles the variant that every call launches, so
        no request pays a compile."""
        import vllm.v1.worker.gpu.sample.topk_topp_triton as tt

        kernels = [tt._levels_kernel, tt._filter_kernel]
        owners = [tt._levels_warmup, tt._filter_warmup]
        if route := tt.topp_route():
            kernels += [route._topp_tier, route._topp_hist, route._topp_cut]
            owners += [route._tier_warmup, route._hist_warmup, route._cut_warmup]
        for kernel in kernels:
            kernel.device_caches.clear()
        tt.reset_buffer_cache()
        vocab = 262144
        config = SimpleNamespace(
            model_config=SimpleNamespace(get_vocab_size=lambda: vocab)
        )
        for owner in owners:
            owner.compile_many(owner.get_warmup_keys(vllm_config=config))
        warmed = [_num_compiled(kernel) for kernel in kernels]
        assert warmed == [1] * len(kernels)
        for (k, p), batch in itertools.product(
            ((20, 0.9), (None, 0.95), (3000, None)), (8, 32, 72)
        ):
            logits = torch.randn(batch, vocab, generator=self.generator)
            k_rows = None if k is None else torch.full((batch,), k, dtype=torch.int64)
            p_rows = None if p is None else torch.full((batch,), p)
            tt.apply_top_k_top_p_triton(logits, k_rows, p_rows)
        assert [_num_compiled(kernel) for kernel in kernels] == warmed

    def test_high_p_tail_is_refined_by_all_programs(self):
        """A top-p nucleus that ends below the first histogram span (16 nats under the
        row max) is refined in further rounds by all programs. It used to fall back to
        one program's radix select per row, 50x to 100x slower than a nucleus inside
        the span (p = 0.999 on real rows took 7 ms to 39 ms)."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch = 64
        source = _make_logits("tail", batch, 131072, self.generator)

        def median_ms(p: float) -> float:
            p_rows = torch.full((batch,), p)
            return _median_ms(apply_top_k_top_p_triton, source, None, p_rows)

        assert median_ms(0.9995) < 10 * median_ms(0.9)

    def test_empty_batch(self):
        """Steps with no rows to filter (e.g. no drafts to verify) return as is."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        logits = torch.empty(0, 32000)
        k = torch.empty(0, dtype=torch.int32)
        assert apply_top_k_top_p_triton(logits, k, torch.empty(0)) is logits

    def test_reserved_workspace_covers_the_call(self):
        """Memory profiling reserves the workspace, so a call within the reserved
        rows allocates nothing after the KV cache is sized."""
        import vllm.v1.worker.gpu.sample.topk_topp_triton as tt

        tt.reset_buffer_cache()
        batch, vocab = 40, 65536
        logits = torch.randn(batch, vocab, generator=self.generator)
        k = torch.full((batch,), 20, dtype=torch.int32)
        tt.reserve_workspace(logits.device, batch, vocab)
        reserved = torch.accelerator.memory_allocated()
        tt.apply_top_k_top_p_triton(logits, k, None)
        assert torch.accelerator.memory_allocated() == reserved

    def test_rows_above_the_cap_share_the_workspace(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """More rows than MAX_ROWS are filtered MAX_ROWS at a time, in the workspace
        reserved for MAX_ROWS rows (it took 117 KB per row at vocab 248k)."""
        import vllm.v1.worker.gpu.sample.topk_topp_triton as tt

        monkeypatch.setattr(tt, "MAX_ROWS", 4)
        tt.reset_buffer_cache()
        batch, vocab = 10, 65536
        source = torch.randn(batch, vocab, generator=self.generator)
        k = torch.randint(1, 3000, (batch,), generator=self.generator)
        p = torch.rand(batch, generator=self.generator)
        actual = source.clone()
        tt.reserve_workspace(source.device, batch, vocab)
        reserved = torch.accelerator.memory_allocated()
        tt.apply_top_k_top_p_triton(actual, k, p)
        assert torch.accelerator.memory_allocated() == reserved
        _assert_exact_filter(source, actual, k, p)

    def test_strided_k_and_p(self):
        """Strided k and p views (`.to()` keeps the strides of an int32 k)."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch, vocab = 8, 32000
        source = torch.randn(batch, vocab, generator=self.generator)
        rows = (2 * batch,)
        k = torch.randint(1, 300, rows, generator=self.generator, dtype=torch.int32)
        k = k[::2]
        p = torch.rand(rows, generator=self.generator)[::2]
        actual = apply_top_k_top_p_triton(source.clone(), k, p)
        _assert_exact_filter(source, actual, k, p)

    @pytest.mark.parametrize("kind", ["grammar", "bias", "huge"])
    def test_large_k_is_cut_by_all_programs(self, kind: str):
        """Top-k above 256 with fewer finite logits than k (grammar masks) or the k-th
        logit far below the max (a biased or forced token) is cut by the histogram
        rounds of all programs. It used to fall back to one program's radix select
        per row, 10x to 50x slower."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch, vocab = 64, 151936
        k = torch.full((batch,), 1000, dtype=torch.int32)
        plain = torch.randn(batch, vocab, generator=self.generator)
        hard = _make_logits(kind, batch, vocab, self.generator)
        times = {}
        for name, source in (("plain", plain), ("hard", hard)):
            times[name] = _median_ms(apply_top_k_top_p_triton, source, k, None)
        assert times["hard"] < 3 * times["plain"]

    def test_misaligned_logits_after_an_aligned_call(self):
        """Triton specializes pointers on 16-byte alignment, so logits 4 bytes off
        it must not run the variant of an aligned call of the same shape (it failed
        with `CUDA error: misaligned address`)."""
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        batch, vocab = 8, 65536
        k = torch.full((batch,), 20, dtype=torch.int32)
        aligned = torch.randn(batch, vocab, generator=self.generator)
        apply_top_k_top_p_triton(aligned, k, None)
        flat = torch.randn(batch * vocab + 1, generator=self.generator)
        logits = flat[1:].view(batch, vocab)
        assert logits.data_ptr() % 16 != 0
        source = logits.clone()
        apply_top_k_top_p_triton(logits, k, None)
        _assert_exact_filter(source, logits, k, None)

    def test_single_token_vocab(self):
        """The kernel does not compile for a vocab of 1: PyTorch takes it."""
        source = torch.randn(4, 1, generator=self.generator)
        k = torch.ones(4, dtype=torch.int32)
        actual = apply_top_k_top_p(source.clone(), k, torch.full((4,), 0.9))
        assert torch.equal(actual, source)

    @pytest.mark.parametrize("max_vocab,kernel_calls", [(1 << 20, 1), (1000, 0)])
    def test_sampler_dispatch(
        self, max_vocab: int, kernel_calls: int, monkeypatch: pytest.MonkeyPatch
    ):
        """Logits that the kernel cannot take (here: too large a vocab) go to the
        PyTorch implementation."""
        import vllm.v1.worker.gpu.sample.topk_topp_triton as tt

        calls = []
        real = tt.apply_top_k_top_p_triton

        def spy(logits, k, p):
            calls.append(logits.shape)
            return real(logits, k, p)

        monkeypatch.setattr(tt, "_MAX_VOCAB_SIZE", max_vocab)
        monkeypatch.setattr(tt, "apply_top_k_top_p_triton", spy)
        source = torch.randn(8, 32000, generator=self.generator)
        k = torch.full((8,), 50, dtype=torch.int32)
        actual = apply_top_k_top_p(source.clone(), k, None)
        assert len(calls) == kernel_calls
        _assert_exact_filter(source, actual, k, None)


def _make_logits(kind: str, batch: int, vocab: int, gen: Generator) -> torch.Tensor:
    if kind == "zipf":
        base = -1.1 * torch.arange(1, vocab + 1, dtype=torch.float32).log()
        return base[torch.rand(batch, vocab, generator=gen).argsort(dim=-1)]
    if kind == "zeros":
        return torch.zeros(batch, vocab)
    logits = torch.randn(batch, vocab, generator=gen)
    if kind == "tail":  # top-p 0.9995 cuts 16.7 nats below the max, past the 16
        logits[:, :4] = 18.0
    if kind == "huge":  # thinking-budget forcing, at a sampled position
        logits[:, 0] = 1e9
    if kind == "bias":  # logit_bias of +100: the k-th logit far below the max
        logits[:, 0] += 100
    if kind == "grammar":  # structured output: 50 to 257 allowed tokens per row
        allowed = torch.randint(50, 258, (batch, 1), generator=gen)
        rank = torch.rand(batch, vocab, generator=gen).argsort(-1).argsort(-1)
        logits = logits.masked_fill(rank >= allowed, -float("inf"))
    if kind == "neginf":
        logits[:, 100:] = -float("inf")
    return logits.bfloat16().float() if kind == "bf16" else logits


def _median_ms(func, source: torch.Tensor, k, p) -> float:
    """Median of 5 timed calls, each on a fresh copy of source."""
    times = []
    for _ in range(5):
        logits = source.clone()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        func(logits, k, p)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[2]


def _make_param(kind, batch: int, vocab: int, gen: Generator, dtype: torch.dtype):
    if kind is None:
        return None
    if kind == "max":  # one row's k is vocab - 1, the others' 20
        value = torch.full((batch,), 20, dtype=dtype)
        value[0] = vocab - 1
        return value
    if kind != "mixed":
        return torch.full((batch,), kind, dtype=dtype)
    if dtype == torch.int32:
        value = torch.randint(1, 300, (batch,), generator=gen, dtype=dtype)
        value[::3] = vocab
    else:
        value = torch.rand(batch, generator=gen) * 0.9 + 0.1
        value[1::3] = 1.0
    return value


def _assert_exact_filter(
    source: torch.Tensor,
    actual: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
):
    """Kept tokens are the prefix of the (logit desc, index asc) order that top-k,
    then top-p on the renormalized top-k mass (within the tolerance), selects."""
    vocab = source.shape[1]
    order = source.argsort(dim=-1, descending=True, stable=True)
    kept = actual.isfinite().gather(-1, order)
    count = kept.sum(-1)
    ranks = torch.arange(vocab, device=source.device)
    assert torch.equal(kept, ranks < count[:, None]), "kept set is not a prefix"
    assert torch.equal(actual[actual.isfinite()], source[actual.isfinite()])
    finite = source.isfinite().sum(-1)
    budget = finite if k is None else torch.minimum(k.long(), finite)
    assert ((count <= budget) & ((count >= 1) | (finite == 0))).all()
    if p is None:
        assert torch.equal(count, budget)
        return
    values = source.gather(-1, order).double()
    prefix = values.masked_fill(ranks >= budget[:, None], -float("inf"))
    prefix = prefix.softmax(-1).cumsum(-1)
    mass = prefix.gather(-1, (count - 1).clamp_min(0)[:, None]).squeeze(-1)
    previous = prefix.gather(-1, (count - 2).clamp_min(0)[:, None]).squeeze(-1)
    previous = torch.where(count <= 1, 0, previous)
    tol = ROUTE_MASS_TOL if _topp_routed(source, k) else MASS_TOL
    lo, hi = p.double() - tol, p.double() + tol
    ok = torch.where(p >= 1, count == budget, (mass >= lo) & (previous <= hi))
    assert (ok | (finite == 0)).all(), "top-p cutoff outside the FP64 mass bounds"


def _topp_routed(logits: torch.Tensor, k: torch.Tensor | None) -> bool:
    if not TOPP_ROUTE or k is not None:
        return False
    from vllm.v1.worker.gpu.sample.topp_gfx950 import TOPP_ROWS

    return logits.shape[0] <= TOPP_ROWS


def _num_compiled(kernel) -> int:
    return sum(len(cache[0]) for cache in kernel.device_caches.values())


# =============================================================================
# FlashInfer top-k/top-p robustness tests
# =============================================================================


@pytest.mark.skipif(
    not FLASHINFER_TOPK_TOPP_SUPPORTED,
    reason="FlashInfer top-k/top-p sampler requires CUDA "
    "and a GPU with FlashInfer support.",
)
class TestFlashInferTopkToppRobustness:
    """Robustness of FlashInfer top-k / top-p sampling to NaN / Inf logits.

    The FlashInfer sampler is enabled by default on supported GPUs. A
    single poisoned request (NaN / +Inf / -Inf in row 0) must not:

    1. crash or hang the process;
    2. produce out-of-range token ids (anything outside `[0, vocab)`);
    3. corrupt other batch rows — neighbours of a poisoned row must
       still receive valid token ids (regression for cross-row
       corruption in a DP batch where one bad request would otherwise
       poison its peers).

    The reference is "no crash + valid token ids", not bit-exact equality
    against the PyTorch-native path.
    """

    BATCH = 8
    VOCAB = 32768
    TOPK = 50
    TOPP = 0.9

    @pytest.fixture(autouse=True)
    def setup(self):
        torch.set_default_device(DEVICE_TYPE)
        self.generator = Generator(device=DEVICE_TYPE).manual_seed(1234)

    def _make_logits(self, pattern: str) -> torch.Tensor:
        """Build (BATCH, VOCAB) logits with `pattern` applied to row 0
        (rows 1..B-1 stay clean so we can detect cross-row corruption)."""
        logits = (
            torch.randn(
                self.BATCH,
                self.VOCAB,
                generator=self.generator,
                dtype=torch.float32,
            )
            * 5.0
        )
        if pattern == "clean":
            return logits
        if pattern == "nan_one_row":
            logits[0, :] = float("nan")
        elif pattern == "nan_few":
            # Scatter 16 NaNs across row 0, keep the rest finite.
            idx = torch.randperm(self.VOCAB, generator=self.generator)[:16]
            logits[0, idx] = float("nan")
        elif pattern == "nan_at_top":
            # Poison the top-32 highest-scoring positions of row 0 — worst
            # case for top-k since these are exactly the tokens that would
            # otherwise be selected. Use argsort instead of topk to avoid
            # a known compute-sanitizer false positive in mbtopk.
            top_idx = logits[0].argsort(descending=True)[:32]
            logits[0, top_idx] = float("nan")
        elif pattern == "nan_all_rows":
            logits[:, :] = float("nan")
        elif pattern == "pos_inf_one_row":
            logits[0, :] = float("inf")
        elif pattern == "neg_inf_one_row":
            logits[0, :] = float("-inf")
        elif pattern == "mixed_inf_nan":
            assert self.BATCH >= 3
            logits[0, :] = float("nan")
            logits[1, :] = float("inf")
            logits[2, :] = float("-inf")
        elif pattern == "degenerate_flat":
            logits[:, :] = 1.0
        else:
            raise ValueError(f"unknown pattern: {pattern}")
        return logits

    def _check_tokens(self, tokens: torch.Tensor, ctx: str):
        assert tokens.dim() == 1, f"{ctx}: expected 1-D output, got {tokens.shape}"
        assert tokens.shape[0] == self.BATCH, (
            f"{ctx}: expected batch size {self.BATCH}, got {tokens.shape[0]}"
        )
        ids = tokens.tolist()
        min_id, max_id = min(ids), max(ids)
        assert 0 <= min_id < self.VOCAB and 0 <= max_id < self.VOCAB, (
            f"{ctx}: token id(s) outside [0, {self.VOCAB}): min={min_id}, max={max_id}"
        )

    @pytest.mark.parametrize(
        "pattern",
        [
            "clean",
            "nan_one_row",
            "nan_few",
            "nan_at_top",
            "nan_all_rows",
            "pos_inf_one_row",
            "neg_inf_one_row",
            "mixed_inf_nan",
            "degenerate_flat",
        ],
    )
    @pytest.mark.parametrize("path", ["topk_only", "topp_only", "topk_topp"])
    def test_flashinfer_handles_pathological_logits(self, pattern: str, path: str):
        """flashinfer_sample must return valid ids even on poisoned logits.

        Direct call into `flashinfer_sample` — exactly the code path the
        sampler takes when FI is enabled.
        """
        from vllm.v1.worker.gpu.sample.topk_topp_sampler import flashinfer_sample

        logits = self._make_logits(pattern)
        k = (
            torch.full(
                (self.BATCH,),
                self.TOPK,
                device=DEVICE_TYPE,
                dtype=torch.int32,
            )
            if path in ("topk_only", "topk_topp")
            else None
        )
        p = (
            torch.full(
                (self.BATCH,),
                self.TOPP,
                device=DEVICE_TYPE,
                dtype=torch.float32,
            )
            if path in ("topp_only", "topk_topp")
            else None
        )

        # flashinfer_sample may mutate its input in-place; pass a clone so
        # the parametrize iterations stay independent.
        tokens = flashinfer_sample(logits.clone().contiguous(), k, p, {})
        # Surface any async CUDA error synchronously (e.g. illegal memory
        # access from a malformed FlashInfer call) so it's attributed to
        # this test rather than a later, unrelated GPU op.
        torch.accelerator.synchronize()
        self._check_tokens(tokens, ctx=f"pattern={pattern}, path={path}")


# =============================================================================
# FlashInfer top-k/top-p distribution-match tests
# =============================================================================


@pytest.mark.skipif(
    not FLASHINFER_TOPK_TOPP_SUPPORTED,
    reason="FlashInfer top-k/top-p sampler requires CUDA "
    "and a GPU with FlashInfer support.",
)
class TestFlashInferDistributionMatch:
    """Chi-square goodness-of-fit: FlashInfer and PyTorch-native samplers
    both reproduce the expected token distribution after top-k / top-p.

    Regression guard against historical FlashInfer distribution-shift.
    Each impl is compared to the theoretical distribution (softmax of
    filtered logits); if both pass they are statistically equivalent
    to each other by transitivity.
    """

    VOCAB = 32
    N_SAMPLES = 50_000
    ALPHA = 1e-6
    SEED = 0

    @pytest.mark.parametrize(
        "topk,topp",
        [
            (8, None),
            (16, None),
            (None, 0.5),
            (None, 0.7),
            (None, 0.99),
            (8, 0.9),
            (4, 0.5),
        ],
    )
    def test_distribution_matches_theoretical(self, topk, topp):
        from scipy.stats import chisquare

        from vllm.v1.worker.gpu.sample.topk_topp_sampler import (
            apply_top_k_top_p,
            flashinfer_sample,
        )

        torch.set_default_device(DEVICE_TYPE)
        torch.manual_seed(self.SEED)

        # Same logits row used for both impls so the comparison is fair.
        logits_one = (
            torch.randn(
                (1, self.VOCAB),
                dtype=torch.float32,
            )
            * 2.0
        )

        # Theoretical expected distribution from PyTorch-native filter.
        k_one = torch.tensor([topk], dtype=torch.int32) if topk is not None else None
        p_one = torch.tensor([topp], dtype=torch.float32) if topp is not None else None
        masked = apply_top_k_top_p_pytorch(logits_one.clone(), k_one, p_one)
        expected_probs = masked.softmax(dim=-1).flatten().cpu().numpy()
        expected_counts = expected_probs * self.N_SAMPLES

        # Build a batch of N identical rows for both impls.
        batch = logits_one.expand(self.N_SAMPLES, self.VOCAB).contiguous()
        k_batch = (
            torch.full((self.N_SAMPLES,), topk, dtype=torch.int32)
            if topk is not None
            else None
        )
        p_batch = (
            torch.full((self.N_SAMPLES,), topp, dtype=torch.float32)
            if topp is not None
            else None
        )

        # FlashInfer dispatch path.
        fi_tokens = flashinfer_sample(batch.contiguous(), k_batch, p_batch, {})
        fi_counts = torch.bincount(fi_tokens, minlength=self.VOCAB).cpu().numpy()
        self._chi2_check(
            fi_counts,
            expected_counts,
            chisquare,
            label=f"flashinfer top-k={topk} top-p={topp}",
        )

        # PyTorch-native dispatch path (Triton-routed filter + Gumbel sample).
        processed = apply_top_k_top_p(batch.clone(), k_batch, p_batch)
        probs = processed.softmax(dim=-1, dtype=torch.float32)
        pt_tokens = torch.multinomial(probs, num_samples=1).view(-1)
        pt_counts = torch.bincount(pt_tokens, minlength=self.VOCAB).cpu().numpy()
        self._chi2_check(
            pt_counts,
            expected_counts,
            chisquare,
            label=f"native top-k={topk} top-p={topp}",
        )

    def _chi2_check(self, empirical, expected, chisquare_fn, *, label):
        import numpy as np

        # Hard check: the sampler must never produce a token outside the
        # expected support (zero theoretical probability).
        outside = (expected == 0) & (empirical > 0)
        assert not outside.any(), (
            f"{label}: sampled out-of-support tokens "
            f"(zero expected prob): indices={outside.nonzero()[0].tolist()}"
        )
        # Skip chi-square in the degenerate case where the support
        # collapses to a single token (e.g. very restrictive joint
        # top-k + top-p): all samples must land there and the hard
        # check above already verified they do.
        in_support = expected > 0
        if int(in_support.sum()) <= 1:
            return
        # Soft check: chi-square goodness-of-fit on in-support tokens.
        # Cast to float64 so the rescaling step below stays within
        # scipy.chisquare's strict 1.5e-8 sum-equality tolerance.
        emp = empirical[in_support].astype(np.float64)
        exp = expected[in_support].astype(np.float64)
        exp = exp * (emp.sum() / exp.sum())
        chi2, p_value = chisquare_fn(emp, exp)
        assert p_value > self.ALPHA, (
            f"{label}: distribution differs from theoretical: "
            f"chi2={chi2:.2f} p_value={p_value:.2e} alpha={self.ALPHA}"
        )


# =============================================================================
# CPU kernel tests
# =============================================================================


@pytest.mark.skipif(
    not current_platform.is_cpu()
    or current_platform.get_cpu_architecture() == CpuArchEnum.X86,
    reason="CPU top-k/top-p C++ kernels require a non-x86 CPU build",
)
class TestCpuTopkTopp:
    """Tests for the CPU top-k/top-p kernel.

    Structurally mirrors `TestTritonTopkTopp`: same `_compare_results`
    contract (parity vs. PyTorch reference, with the same survivor-count
    tolerance for top-p), same per-mode and edge-case test names. The
    CPU kernel runs on `cpu` device regardless of `DEVICE_TYPE`.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test fixtures."""
        torch.set_default_device("cpu")
        self.generator = Generator(device="cpu").manual_seed(42)

    def _compare_results(
        self,
        logits: torch.Tensor,
        k: torch.Tensor | None,
        p: torch.Tensor | None,
    ):
        """Compare CPU kernel results with PyTorch sorting implementation.

        For top-k only, we expect exact match.
        For top-p (with or without top-k), we allow small differences due to
        floating-point precision in probability sum calculations.
        """
        logits_pytorch = logits.clone()
        logits_cpu = logits.clone().to(torch.float32)

        result_pytorch = apply_top_k_top_p_pytorch(logits_pytorch, k, p)
        k_i32 = k.to(torch.int32) if k is not None else None
        p_f32 = p.to(torch.float32) if p is not None else None
        result_cpu = apply_top_k_top_p_cpu(logits_cpu, k_i32, p_f32)

        assert not result_cpu.isnan().any(), "NaN found in CPU kernel result"

        pytorch_kept = (result_pytorch != float("-inf")).sum(dim=-1)
        cpu_kept = (result_cpu != float("-inf")).sum(dim=-1)

        if p is None:
            # Top-k only: expect exact match
            assert torch.equal(pytorch_kept, cpu_kept), (
                f"Top-k mask mismatch: PyTorch kept {pytorch_kept.tolist()}, "
                f"CPU kept {cpu_kept.tolist()}"
            )
        else:
            # Top-p involved: allow small differences
            # Either < 1% of kept values OR < 5 values absolute
            max_diff = (pytorch_kept - cpu_kept).abs().max().item()
            max_kept = pytorch_kept.max().item()
            if max_kept > 0 and max_diff > 3:
                diff_pct = max_diff / max_kept * 100
                assert diff_pct < 0.5, (
                    f"Top-p mask difference too large: {diff_pct:.2f}% "
                    f"(max diff {max_diff} values out of {max_kept})"
                )

    @pytest.mark.parametrize("batch_size", [1, 8, 32, 128, 512, 1024])
    @pytest.mark.parametrize("vocab_size", [1024, 32000, 128256])
    def test_topk_only(self, batch_size: int, vocab_size: int):
        """Test top-k only (p=None)."""
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        k = torch.randint(
            1, min(100, vocab_size), (batch_size,), generator=self.generator
        )
        # Randomly disable top-k for some rows (~25%)
        disable_mask = torch.randint(0, 4, (batch_size,), generator=self.generator) == 0
        k.masked_fill_(disable_mask, vocab_size)

        self._compare_results(logits, k, p=None)

    @pytest.mark.parametrize("batch_size", [1, 8, 32, 128, 512, 1024])
    @pytest.mark.parametrize("vocab_size", [1024, 32000, 128256])
    def test_topp_only(self, batch_size: int, vocab_size: int):
        """Test top-p only (k=None)."""
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        p = torch.rand(batch_size, generator=self.generator) * 0.9 + 0.1  # [0.1, 1.0]
        # Randomly disable top-p for some rows (~25%)
        disable_mask = torch.randint(0, 4, (batch_size,), generator=self.generator) == 0
        p.masked_fill_(disable_mask, 1.0)

        self._compare_results(logits, k=None, p=p)

    @pytest.mark.parametrize("batch_size", [1, 8, 32, 128, 512, 1024])
    @pytest.mark.parametrize("vocab_size", [1024, 32000, 128256])
    def test_topk_and_topp(self, batch_size: int, vocab_size: int):
        """Test combined top-k and top-p."""
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        k = torch.randint(
            1, min(100, vocab_size), (batch_size,), generator=self.generator
        )
        p = torch.rand(batch_size, generator=self.generator) * 0.9 + 0.1  # [0.1, 1.0]

        # Randomly disable top-k for some rows (~25%)
        disable_k = torch.randint(0, 4, (batch_size,), generator=self.generator) == 0
        k.masked_fill_(disable_k, vocab_size)
        # Randomly disable top-p for some rows (~25%)
        disable_p = torch.randint(0, 4, (batch_size,), generator=self.generator) == 0
        p.masked_fill_(disable_p, 1.0)

        self._compare_results(logits, k, p)

    def test_both_disabled(self):
        """Test when both k and p are None (should be no-op)."""
        logits = torch.randn(32, 1024, generator=self.generator, dtype=torch.float32)
        logits_clone = logits.clone()

        result = apply_top_k_top_p_cpu(logits_clone, k=None, p=None)

        assert torch.equal(result, logits), "Should be no-op when both k and p are None"

    def test_extreme_k_values(self):
        """Test edge cases for k values."""
        batch_size, vocab_size = 16, 1024
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )

        # k=1 (keep only top 1)
        k = torch.ones(batch_size, dtype=torch.int32)
        self._compare_results(logits.clone(), k, p=None)

        # k=vocab_size (keep all)
        k = torch.full((batch_size,), vocab_size, dtype=torch.int32)
        self._compare_results(logits.clone(), k, p=None)

        # Mixed extreme values
        k = torch.tensor([1, vocab_size, 2, vocab_size - 1] * 4, dtype=torch.int32)
        self._compare_results(logits.clone(), k, p=None)

    def test_extreme_p_values(self):
        """Test edge cases for p values."""
        batch_size, vocab_size = 16, 1024
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )

        # p=1.0 (keep all)
        p = torch.ones(batch_size, dtype=torch.float32)
        self._compare_results(logits.clone(), k=None, p=p)

        # Mixed values
        p = torch.tensor([0.1, 0.5, 0.9, 1.0] * 4, dtype=torch.float32)
        self._compare_results(logits.clone(), k=None, p=p)

        # p close to 0: kernel diff vs. sort-based ref is ≤2 tokens at
        # vocab=1024 with no PAD inputs (standard binary-search precision).
        p = torch.full((batch_size,), 0.01, dtype=torch.float32)
        self._compare_results(logits.clone(), k=None, p=p)

    def test_large_batch(self):
        """Test with a large batch size."""
        batch_size, vocab_size = 512, 32000
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        k = torch.randint(1, 50, (batch_size,), generator=self.generator)
        p = torch.rand(batch_size, generator=self.generator) * 0.5 + 0.5

        self._compare_results(logits, k, p)

    # -----------------------------------------------------------------
    # Tests for -inf logits (e.g. from grammar / structured output masks)
    # -----------------------------------------------------------------

    @pytest.mark.parametrize("inf_fraction", [0.5, 0.9, 0.99])
    def test_topk_with_neginf_logits(self, inf_fraction: float):
        """Top-k with many -inf logits (simulating grammar bitmask)."""
        batch_size, vocab_size = 32, 128256
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        mask = (
            torch.rand(batch_size, vocab_size, generator=self.generator) < inf_fraction
        )
        logits[mask] = float("-inf")

        k = torch.randint(
            1, 50, (batch_size,), generator=self.generator, dtype=torch.int32
        )
        result = apply_top_k_top_p_cpu(logits.clone(), k, None)

        assert not result.isnan().any(), "NaN found in top-k result with -inf logits"
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept <= k[i].item(), f"Row {i}: kept {kept} > k={k[i].item()}"
            finite_in = (logits[i] > float("-inf")).sum().item()
            if finite_in > 0:
                assert kept > 0, f"Row {i}: no tokens kept despite finite input"

    @pytest.mark.parametrize("inf_fraction", [0.5, 0.9, 0.99])
    def test_topp_with_neginf_logits(self, inf_fraction: float):
        """Top-p with many -inf logits.

        Exercises the PAD-sentinel blend in Pass 1 of the kernel.
        """
        batch_size, vocab_size = 32, 128256
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        mask = (
            torch.rand(batch_size, vocab_size, generator=self.generator) < inf_fraction
        )
        logits[mask] = float("-inf")

        p = (
            torch.rand(batch_size, generator=self.generator, dtype=torch.float32) * 0.9
            + 0.1
        )
        result = apply_top_k_top_p_cpu(logits.clone(), None, p)

        assert not result.isnan().any(), "NaN found in top-p result with -inf logits"
        for i in range(batch_size):
            finite_in = (logits[i] > float("-inf")).sum().item()
            kept = (result[i] > float("-inf")).sum().item()
            if finite_in > 0:
                assert kept > 0, f"Row {i}: no tokens kept despite finite input"

    @pytest.mark.parametrize("inf_fraction", [0.5, 0.9, 0.99])
    def test_topk_topp_with_neginf_logits(self, inf_fraction: float):
        """Combined top-k + top-p with many -inf logits."""
        batch_size, vocab_size = 32, 128256
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        mask = (
            torch.rand(batch_size, vocab_size, generator=self.generator) < inf_fraction
        )
        logits[mask] = float("-inf")

        k = torch.randint(
            1, 50, (batch_size,), generator=self.generator, dtype=torch.int32
        )
        p = (
            torch.rand(batch_size, generator=self.generator, dtype=torch.float32) * 0.9
            + 0.1
        )
        result = apply_top_k_top_p_cpu(logits.clone(), k, p)

        assert not result.isnan().any(), (
            "NaN found in top-k+top-p result with -inf logits"
        )
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept <= k[i].item(), f"Row {i}: kept {kept} > k={k[i].item()}"

    def test_all_neginf_logits(self):
        """All logits are -inf (fully masked). Kernel should be a no-op."""
        batch_size, vocab_size = 16, 128256
        logits = torch.full(
            (batch_size, vocab_size), float("-inf"), dtype=torch.float32
        )

        k = torch.randint(
            1, 50, (batch_size,), generator=self.generator, dtype=torch.int32
        )
        p = torch.full((batch_size,), 0.9, dtype=torch.float32)

        # top-k only
        result = apply_top_k_top_p_cpu(logits.clone(), k, None)
        assert not result.isnan().any(), "NaN from all-inf top-k"
        assert (result == float("-inf")).all(), "Expected all -inf unchanged"

        # top-p only
        result = apply_top_k_top_p_cpu(logits.clone(), None, p)
        assert not result.isnan().any(), "NaN from all-inf top-p"
        assert (result == float("-inf")).all(), "Expected all -inf unchanged"

        # top-k + top-p
        result = apply_top_k_top_p_cpu(logits.clone(), k, p)
        assert not result.isnan().any(), "NaN from all-inf top-k+top-p"
        assert (result == float("-inf")).all(), "Expected all -inf unchanged"

    def test_few_valid_tokens_with_neginf(self):
        """Only a handful of tokens are finite per row (strict grammar)."""
        batch_size, vocab_size = 32, 128256
        logits = torch.full(
            (batch_size, vocab_size), float("-inf"), dtype=torch.float32
        )
        for i in range(batch_size):
            indices = torch.randperm(vocab_size, generator=self.generator)[:5]
            logits[i, indices] = torch.randn(
                5, generator=self.generator, dtype=torch.float32
            )

        k = torch.full((batch_size,), 50, dtype=torch.int32)
        p = torch.full((batch_size,), 0.9, dtype=torch.float32)

        # top-k only (k=50 but only 5 finite → keep all 5)
        result = apply_top_k_top_p_cpu(logits.clone(), k, None)
        assert not result.isnan().any()
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept == 5, f"Row {i}: expected 5 kept, got {kept}"

        # top-k with k < num_finite
        k_small = torch.full((batch_size,), 3, dtype=torch.int32)
        result = apply_top_k_top_p_cpu(logits.clone(), k_small, None)
        assert not result.isnan().any()
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept <= 3, f"Row {i}: expected <=3 kept, got {kept}"

        # top-p only
        result = apply_top_k_top_p_cpu(logits.clone(), None, p)
        assert not result.isnan().any()
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept > 0, f"Row {i}: no tokens kept"

    @pytest.mark.parametrize("num_valid", [1, 2, 5, 10, 50])
    @pytest.mark.parametrize(
        "mode",
        ["topk_only", "topp_only", "topk_and_topp"],
    )
    def test_equal_logits_few_valid(self, num_valid: int, mode: str):
        """Few valid tokens all sharing the same logit value.

        Stresses the boundary-tie duplicate-keep logic. With all-equal
        finite logits the binary-search pivot can't differentiate — the
        kernel's safe-fallback path must keep at least one token rather
        than masking everything.
        """
        batch_size, vocab_size = 32, 128256
        logits = torch.full(
            (batch_size, vocab_size), float("-inf"), dtype=torch.float32
        )
        for i in range(batch_size):
            indices = torch.randperm(vocab_size, generator=self.generator)[:num_valid]
            logits[i, indices] = 1.0  # all equal

        k: torch.Tensor | None = None
        p: torch.Tensor | None = None
        if mode in ("topk_only", "topk_and_topp"):
            k = torch.full((batch_size,), max(1, num_valid - 1), dtype=torch.int32)
        if mode in ("topp_only", "topk_and_topp"):
            p = torch.full((batch_size,), 0.95, dtype=torch.float32)

        result = apply_top_k_top_p_cpu(logits.clone(), k, p)

        assert not result.isnan().any(), "NaN in equal-logit result"
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept > 0, (
                f"Row {i}: all tokens masked with {num_valid} equal-valued "
                f"finite logits ({mode})"
            )

    @pytest.mark.parametrize("num_valid", [2, 5, 10])
    def test_nearly_equal_logits_topp(self, num_valid: int):
        """Few valid tokens with very similar (but not identical) logits."""
        batch_size, vocab_size = 32, 128256
        logits = torch.full(
            (batch_size, vocab_size), float("-inf"), dtype=torch.float32
        )
        for i in range(batch_size):
            indices = torch.randperm(vocab_size, generator=self.generator)[:num_valid]
            # Tiny spread: values in [1.0, 1.0 + 1e-6]
            logits[i, indices] = (
                1.0
                + torch.rand(num_valid, generator=self.generator, dtype=torch.float32)
                * 1e-6
            )

        p = torch.full((batch_size,), 0.95, dtype=torch.float32)
        result = apply_top_k_top_p_cpu(logits.clone(), None, p)

        assert not result.isnan().any(), "NaN in nearly-equal-logit result"
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept > 0, (
                f"Row {i}: all tokens masked with {num_valid} "
                f"nearly-equal finite logits"
            )

    def test_mixed_neginf_and_normal_rows(self):
        """Batch with a mix of normal rows and heavily-masked rows."""
        batch_size, vocab_size = 32, 32000
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        # Mask even rows heavily (99% -inf), leave odd rows normal.
        for i in range(0, batch_size, 2):
            mask = torch.rand(vocab_size, generator=self.generator) < 0.99
            logits[i][mask] = float("-inf")

        k = torch.randint(
            1, 50, (batch_size,), generator=self.generator, dtype=torch.int32
        )
        p = (
            torch.rand(batch_size, generator=self.generator, dtype=torch.float32) * 0.9
            + 0.1
        )

        result = apply_top_k_top_p_cpu(logits.clone(), k, p)
        assert not result.isnan().any(), "NaN in mixed normal/-inf batch"
        for i in range(batch_size):
            kept = (result[i] > float("-inf")).sum().item()
            assert kept <= k[i].item()
            finite_in = (logits[i] > float("-inf")).sum().item()
            if finite_in > 0:
                assert kept > 0, f"Row {i}: no tokens kept"

    @pytest.mark.parametrize("vocab_size", [17, 128, 1024, 32000])
    @pytest.mark.parametrize("batch_size", [1, 8, 32])
    def test_fused_equals_sequential(self, batch_size: int, vocab_size: int):
        """Fused top_k_p_row must produce the same output as sequential
        top_k_row + top_p_row on non-tied rows (no boundary duplicates).

        Uses torch.allclose with rtol=1e-5, atol=1e-7 because FP64
        reduction order may differ between the two code paths.
        """
        from vllm._cpu_ops import (
            cpu_topk_sampling as _cpu_topk_sampling_op,
        )
        from vllm._cpu_ops import (
            cpu_topk_topp_sampling as _cpu_topk_topp_sampling_op,
        )
        from vllm._cpu_ops import (
            cpu_topp_sampling as _cpu_topp_sampling_op,
        )

        # Random non-tied logits; avoid uniform rows so boundary-tie is unlikely.
        logits = torch.randn(
            batch_size, vocab_size, generator=self.generator, dtype=torch.float32
        )
        k = torch.randint(
            1,
            min(50, vocab_size - 1),
            (batch_size,),
            generator=self.generator,
            dtype=torch.int32,
        )
        p = (
            torch.rand(batch_size, generator=self.generator, dtype=torch.float32) * 0.7
            + 0.2
        )  # [0.2, 0.9]

        # Sequential path: apply top-k then top-p independently.
        seq = logits.clone()
        _cpu_topk_sampling_op(seq, k)
        _cpu_topp_sampling_op(seq, p)

        # Fused path.
        fused = logits.clone()
        _cpu_topk_topp_sampling_op(fused, k, p)

        assert torch.allclose(fused, seq, rtol=1e-5, atol=1e-7), (
            f"Fused and sequential outputs differ at "
            f"batch_size={batch_size}, vocab_size={vocab_size}.\n"
            f"Max abs diff: {(fused - seq).abs().max().item():.2e}"
        )


def _topp_route_enabled() -> bool:
    if not TRITON_KERNEL_AVAILABLE:
        return False
    from vllm.v1.worker.gpu.sample.topk_topp_triton import topp_route

    return topp_route() is not None


TOPP_ROUTE = _topp_route_enabled()


@pytest.mark.skipif(not TOPP_ROUTE, reason="the Triton filter's top-p route (gfx950)")
class TestTritonToppRoute:
    """Top-p-only calls of up to TOPP_ROWS rows take the Triton filter's top-p route
    on ROCm gfx950; through apply_top_k_top_p, against the FP64 reference. Each test
    checks that some row took the route."""

    @pytest.fixture(autouse=True)
    def setup(self):
        torch.set_default_device(DEVICE_TYPE)
        self.generator = Generator(device=DEVICE_TYPE).manual_seed(42)

    @staticmethod
    def _apply(logits: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """apply_top_k_top_p, and whether a row took the route (non-vacuity: its
        arrival counter, zeroed here, counts the row's programs)."""
        from vllm.v1.worker.gpu.sample import topp_gfx950

        arrive = topp_gfx950.buffers(logits.device)["tarrive"]
        arrive.zero_()
        actual = apply_top_k_top_p(logits, None, p)
        return actual, bool(arrive.any())

    @pytest.mark.parametrize("copies", [1, 7])
    def test_exact_hazards(self, copies):
        """NaN, signed zeros, -inf rows, a tiny p, a strided view, and calls of
        different row counts back to back; 42 rows go through the tier first."""
        vocab = 32000
        wide = torch.randn(6, vocab + 64, generator=self.generator)
        source = wide[:, 32 : 32 + vocab]
        source[0, ::977] = float("nan")
        source[1] = -30.0
        source[1, 0:200:5] = torch.tensor([0.0, -0.0] * 20)
        source[2] = float("-inf")
        source[3] = float("-inf")
        source[3, [5, 9]] = torch.tensor([1.0, 1.0])
        p = torch.tensor([0.9, 0.5, 0.9, 0.5, 1e-6, 1.0]).repeat(copies)
        wide = wide.repeat(copies, 1)
        source = wide[:, 32 : 32 + vocab]
        for rows in (6 * copies, 2, 6 * copies):
            buf = wide.clone()
            actual, routed = self._apply(buf[:rows, 32 : 32 + vocab], p[:rows])
            assert routed
            assert torch.equal(buf[:, :32], wide[:, :32])
            torch.testing.assert_close(
                buf[rows:], wide[rows:], atol=0, rtol=0, equal_nan=True
            )
            # NaN logits are masked on cut rows.
            cut = (p[:rows] < 1)[:, None]
            assert not (actual.isnan() & cut).any()
            want, kept = (
                t.masked_fill(t.isnan(), -float("inf")) for t in (source[:rows], actual)
            )
            _assert_exact_filter(want, kept, None, p[:rows])

    @pytest.mark.parametrize("vocab", [500, 32000, 262144])
    def test_low_and_flat_cuts(self, vocab):
        """Cuts among logits <= -2.0: a low row, a flat near-uniform row and a row
        of equal logits (ties by index), plus a standard normal row. The rows sit
        between guard rows, which must stay untouched."""
        gen = self.generator
        source = torch.empty(6, vocab)
        flat = -2.0 - 8.0 * torch.rand(4, vocab, generator=gen)
        source[0] = (3.0 * torch.randn(vocab, generator=gen) - 9.0).clamp(max=-2.0)
        source[1] = flat[0]
        source[2] = torch.randn(vocab, generator=gen)
        source[3] = -3.0 if vocab <= 500 else flat[1] - 1.0
        source[4] = flat[2]
        source[4, :8] = -2.0
        source[5] = flat[3] - 18.0
        p = torch.tensor([0.9, 0.9, 0.9, 0.5, 0.3, 0.99])
        buf = torch.full((8, vocab), 1.0)
        buf[1:-1] = source
        actual, routed = self._apply(buf[1:-1], p)
        assert routed
        assert (buf[0] == 1.0).all() and (buf[-1] == 1.0).all()
        _assert_exact_filter(source, actual, None, p)

    @pytest.mark.parametrize(
        "kind,vocab,p",
        [
            ("dense", 262144, 0.9),
            ("flat", 262144, 0.5),
            ("flat", 262144, 0.9),
            ("flood_top", 131072, 0.5),
            ("flood_cut", 131072, 0.5),
            ("equal", 65536, 0.3),
            ("bf16", 262144, 0.95),
            ("bf16_ties", 262144, 0.9),
            ("tail", 131072, 0.9995),
        ],
    )
    def test_dense_and_tied_cuts(self, kind, vocab, p):
        """Cut bins holding more logits than are ranked at once, or one value: a
        dense normal row, near-equal logits, floods of equal logits at or across the
        cut, an all-equal row, bf16-rounded logits (also of a height where the format
        leaves one value a bin) and a cut 16.7 nats down."""
        gen = self.generator
        source = torch.randn(2, vocab, generator=gen)
        if kind == "flat":
            source *= 1e-3
        elif kind == "flood_top":
            source -= 5.0
            source[:, ::64] = 5.0  # 2048 equal maxima
        elif kind == "flood_cut":
            source.fill_(-20.0)
            source[:, 1::1024] = 3.0
            source[:, ::37] = 1.0  # the cut falls among these
        elif kind == "equal":
            source.zero_()
        elif kind == "bf16":
            source = source.bfloat16().float()
        elif kind == "bf16_ties":
            source = (source + 20.0).bfloat16().float()
        elif kind == "tail":
            source[:, :4] = 18.0
        p = torch.full((2,), p)
        actual, routed = self._apply(source.clone(), p)
        assert routed
        _assert_exact_filter(source, actual, None, p)

    @pytest.mark.parametrize("rows", [1, 7, 9, 32, 72])
    def test_batch_sizes(self, rows):
        """Batch sizes with one-block and looped slices. Rows differ in spread
        (near-uniform, normal, peaked) and p, so a row cut with another row's stats or p
        shows."""
        vocab = 262144
        spread = torch.tensor([1e-2, 1.0, 4.0]).repeat(rows)[:rows, None]
        source = spread * torch.randn(rows, vocab, generator=self.generator)
        source += torch.arange(rows)[:, None]
        p = torch.linspace(0.5, 0.99, rows)
        actual, routed = self._apply(source.clone(), p)
        assert routed
        _assert_exact_filter(source, actual, None, p)

    @pytest.mark.parametrize("rows,wide", [(36, 0), (36, 1), (72, 9), (128, 128)])
    def test_rows_past_the_tier(self, rows, wide):
        """Large calls: exactly the rows whose nucleus misses the filter's tier (here
        the wide ones, spread over the call) go through the histogram and cut."""
        from vllm.v1.worker.gpu.sample import topp_gfx950

        source = torch.randn(rows, 262144, generator=self.generator)
        is_wide = torch.zeros(rows, dtype=torch.bool)
        is_wide[torch.randperm(rows, generator=self.generator)[:wide]] = True
        source[~is_wide] *= 16
        p = torch.linspace(0.8, 0.99, rows)
        actual, _ = self._apply(source.clone(), p)
        _assert_exact_filter(source, actual, None, p)
        arrive = topp_gfx950.buffers(source.device)["tarrive"]
        stride = topp_gfx950.TOPP_ARRIVE_STRIDE.value
        assert (arrive[::stride] > 0).sum() == wide

    def test_one_slice_per_row(self, monkeypatch):
        """The grid of a small partition (8 compute units, as a CPX partition of 32 for
        32 rows): one program per row. Near-uniform rows, so that the select runs."""
        from vllm.v1.worker.gpu.sample import topk_topp_triton as triton_filter
        from vllm.v1.worker.gpu.sample import topp_gfx950

        source = 1e-2 * torch.randn(8, 32000, generator=self.generator)
        p = torch.full((8,), 0.9)
        triton_filter.reset_buffer_cache()
        monkeypatch.setattr(topp_gfx950, "num_sms", lambda device: 8)
        try:  # the workspace sized for 8 programs is dropped either way
            actual, routed = self._apply(source.clone(), p)
        finally:
            monkeypatch.undo()
            triton_filter.reset_buffer_cache()
        assert routed
        _assert_exact_filter(source, actual, None, p)

    @pytest.mark.parametrize("rows", [14, 72])
    def test_repeats_are_bitwise_equal(self, rows):
        """The same call gives the same output (integer sums, ordered resolves), in
        whatever order the rows past the tier are queued."""
        source = torch.randn(rows, 131072, generator=self.generator)
        source[1::2] *= 0.05
        p = torch.full((rows,), 0.99)
        first, routed = self._apply(source.clone(), p)
        assert routed
        for _ in range(3):
            again, _ = self._apply(source.clone(), p)
            assert torch.equal(again.view(torch.int32), first.view(torch.int32))

    @pytest.mark.parametrize("rows", [7, 40])
    def test_cuda_graph_replay(self, rows):
        """Logits and top-p values are read at replay time; the arrival counters, and
        the count and queue of the rows past the tier, are set anew by each call."""
        from vllm.v1.worker.gpu.sample import topp_gfx950
        from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

        normal = torch.randn(rows, 65536, generator=self.generator)
        p = torch.tensor([0.5, 0.9, 0.99, 1.0, 0.3, 0.95, 0.8]).repeat(6)[:rows]
        logits = normal.clone()
        apply_top_k_top_p_triton(logits, None, p)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            apply_top_k_top_p_triton(logits, None, p)
        arrive = topp_gfx950.buffers(logits.device)["tarrive"]
        for wide in (rows, 3, 0, rows - 2):  # rows with a large nucleus, others peaked
            p.copy_(p.roll(1))
            source = normal.roll(1, 0) * 16
            source[:wide] *= 0.05 / 16
            logits.copy_(source)
            arrive.zero_()
            graph.replay()
            assert arrive.any() or (rows > 32 and wide == 0)
            _assert_exact_filter(source, logits, None, p)

    @pytest.mark.parametrize("copies", [1, 8])
    def test_non_finite_rows_match_the_filter_kernel(self, copies):
        """Rows with +inf logits, all NaN, or NaN among -inf keep what the persistent
        filter keeps (reached with top-k disabled)."""
        vocab = 32000
        source = torch.randn(5, vocab, generator=self.generator)
        source[0, [5, 9, 40]] = float("inf")
        source[1] = float("nan")
        source[2] = float("-inf")
        source[2, ::7] = float("nan")
        source[3, 123] = float("inf")
        source = source.repeat(copies, 1)
        p = torch.tensor([0.5, 0.9, 0.9, 0.99, 0.9]).repeat(copies)
        actual, routed = self._apply(source.clone(), p)
        assert routed
        k = torch.full((5 * copies,), vocab, dtype=torch.int32)
        expected = apply_top_k_top_p(source.clone(), k, p)
        plain = torch.arange(5 * copies) % 5 == 4  # the last row of each copy
        torch.testing.assert_close(
            actual[~plain], expected[~plain], atol=0, rtol=0, equal_nan=True
        )
        _assert_exact_filter(source[plain], actual[plain], None, p[plain])
