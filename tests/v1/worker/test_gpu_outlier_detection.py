# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import re

import pytest
import torch

from vllm.v1.worker.gpu.metrics.outlier import OutlierDetector


@pytest.mark.parametrize(
    "bad_val,expected_substr",
    [
        (float("nan"), "nan"),
        (float("inf"), "inf"),
        (float("-inf"), "-inf"),
        (2e11, "2e+11"),
        (-2e11, "-2e+11"),
    ],
)
def test_outlier_detector_cpu_fallback(bad_val: float, expected_substr: str):
    detector = OutlierDetector(device=torch.device("cpu"), max_abs=1e11)
    assert not detector.uses_uva

    clean = torch.randn(4, 16, dtype=torch.float32)
    detector.check(clean, tensor_id=7)
    detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=16)

    # Strided 2-D slice exercises row/col indexing.
    padded = torch.zeros(4, 24, dtype=torch.float32)
    sliced = padded[:, :16]
    sliced[2, 5] = bad_val
    detector.check(sliced, tensor_id=42)
    with pytest.raises(
        RuntimeError, match=f"id=42, row=2, col=5.*{re.escape(expected_substr)}"
    ):
        detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=16)

    # Reset clears sticky state cleanly.
    detector.reset()
    detector.check(clean, tensor_id=7)
    detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), 5e4])
def test_outlier_detector_cuda_and_uva(dtype: torch.dtype, bad_val: float):
    device = torch.device("cuda")
    # 5e4 fits in fp16 (max 65504) and bf16/fp32, triggering max_abs=1e4.
    detector = OutlierDetector(device=device, max_abs=1e4)

    clean = torch.randn(8, 2048, dtype=dtype, device=device)
    detector.check(clean, tensor_id=1)
    snap = detector.snapshot_for_host()
    if detector.uses_uva:
        assert snap is None
    torch.accelerator.synchronize()
    detector.raise_if_detected(snap, vocab_size=2048)

    # Non-contiguous 2-D slice with outlier at (row=3, col=1500).
    padded = torch.zeros(8, 2112, dtype=dtype, device=device)
    logits = padded[:, :2048]
    logits[3, 1500] = bad_val
    detector.check(logits, tensor_id=9)
    snap = detector.snapshot_for_host()
    torch.accelerator.synchronize()
    with pytest.raises(RuntimeError, match=r"id=9, row=3, col=1500"):
        detector.raise_if_detected(snap, vocab_size=2048)

    # Subsequent checks are sticky until reset().
    detector.check(clean, tensor_id=10)
    torch.accelerator.synchronize()
    with pytest.raises(RuntimeError, match=r"id=9, row=3, col=1500"):
        detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=2048)

    detector.reset()
    detector.check(clean, tensor_id=11)
    torch.accelerator.synchronize()
    detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=2048)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_outlier_detector_cudagraph_cuda():
    device = torch.device("cuda")
    detector = OutlierDetector(device=device, max_abs=1e4)
    logits = torch.zeros(4, 1024, dtype=torch.bfloat16, device=device)

    # Warmup JIT before graph capture.
    detector.check(logits, tensor_id=3)
    torch.accelerator.synchronize()
    detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=1024)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        detector.check(logits, tensor_id=3)

    # Clean replay passes.
    graph.replay()
    torch.accelerator.synchronize()
    detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=1024)

    # Inject NaN into the captured input buffer and replay.
    logits[2, 777] = float("nan")
    graph.replay()
    snap = detector.snapshot_for_host()
    torch.accelerator.synchronize()
    with pytest.raises(RuntimeError, match=r"id=3, row=2, col=777"):
        detector.raise_if_detected(snap, vocab_size=1024)
