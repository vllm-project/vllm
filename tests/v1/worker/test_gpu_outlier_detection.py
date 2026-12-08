# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import regex as re
import torch

from vllm.v1.worker.gpu.metrics.outlier import (
    OutlierDetector,
    maybe_create_outlier_detector,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


@pytest.mark.parametrize(
    "bad_val",
    [float("nan"), float("inf"), float("-inf"), 2e11, -2e11],
)
def test_outlier_detector_cpu_fallback(bad_val: float):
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
    expected_val = f"{float(np.float32(bad_val)):.9g}"
    with pytest.raises(
        RuntimeError,
        match=f"id=42, logit_row=2, token_id=5.*value={re.escape(expected_val)}",
    ):
        detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=16)

    # Reset clears sticky state cleanly.
    detector.reset()
    detector.check(clean, tensor_id=7)
    detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=16)


def test_outlier_detector_inf_threshold_and_env_validation(monkeypatch):
    detector = OutlierDetector(device=torch.device("cpu"), max_abs=float("inf"))
    finite_huge = torch.tensor([[1e30, -1e30]], dtype=torch.float32)
    detector.check(finite_huge, tensor_id=1)
    detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=2)

    with_inf = torch.tensor([[1.0, float("-inf")]], dtype=torch.float32)
    detector.check(with_inf, tensor_id=2)
    with pytest.raises(RuntimeError, match=r"id=2, logit_row=0, token_id=1"):
        detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=2)

    monkeypatch.setattr(
        "vllm.envs.VLLM_DETECT_LOGIT_OUTLIER_MAX_ABS", 0.0, raising=False
    )
    assert maybe_create_outlier_detector("cpu") is None

    monkeypatch.setattr(
        "vllm.envs.VLLM_DETECT_LOGIT_OUTLIER_MAX_ABS", float("inf"), raising=False
    )
    inf_detector = maybe_create_outlier_detector("cpu")
    assert inf_detector is not None
    assert inf_detector.max_abs == float("inf")

    for invalid in (-1.0, float("nan")):
        monkeypatch.setattr(
            "vllm.envs.VLLM_DETECT_LOGIT_OUTLIER_MAX_ABS", invalid, raising=False
        )
        with pytest.raises(ValueError, match="VLLM_DETECT_LOGIT_OUTLIER_MAX_ABS"):
            maybe_create_outlier_detector("cpu")


def test_sample_checks_raw_logits_before_grammar_and_token_masks():
    """Legitimate -inf masks from masked_token_ids / grammar must not trip detection."""
    vocab_size = 8
    raw_logits = torch.randn(2, vocab_size, dtype=torch.float32)
    grammar_applied = False

    def fake_apply_grammar(logits, _batch, _req_ids, _bitmask):
        nonlocal grammar_applied
        grammar_applied = True
        logits[:, :4] = float("-inf")

    fake_sampler_out = SimpleNamespace(
        num_sampled=torch.ones(2, dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
    )

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.batch_sharder = None
    runner.vocab_size = vocab_size
    runner.model_state = SimpleNamespace(
        compute_sample_logits=lambda _h: raw_logits.clone()
    )
    runner.outlier_detector = OutlierDetector(device=torch.device("cpu"), max_abs=1e4)
    runner.masked_token_ids = torch.tensor([6, 7], dtype=torch.long)
    runner.structured_outputs_worker = SimpleNamespace(
        apply_grammar_bitmask=fake_apply_grammar
    )
    runner.rejection_sampler = None
    runner.sampler = lambda logits, _batch: fake_sampler_out

    hidden_states = torch.zeros(2, 4, dtype=torch.float32)
    input_batch = SimpleNamespace(
        logits_indices=torch.tensor([0, 1], dtype=torch.long),
        num_reqs=2,
        num_draft_tokens=0,
    )
    grammar_output = SimpleNamespace(
        structured_output_request_ids=["r0", "r1"],
        grammar_bitmask=torch.zeros(2, 1, dtype=torch.int32),
    )

    # Healthy raw logits pass even though masked_token_ids & grammar fill -inf.
    runner.sample(hidden_states, input_batch, grammar_output)
    assert grammar_applied is True
    runner.outlier_detector.raise_if_detected(
        runner.outlier_detector.snapshot_for_host(), vocab_size=vocab_size
    )

    # A corrupted raw logit before masking still triggers detection.
    raw_logits[1, 3] = float("nan")
    runner.sample(hidden_states, input_batch, grammar_output)
    with pytest.raises(RuntimeError, match=r"logit_row=1, token_id=3"):
        runner.outlier_detector.raise_if_detected(
            runner.outlier_detector.snapshot_for_host(), vocab_size=vocab_size
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), 5e4])
def test_outlier_detector_cuda_and_uva(dtype: torch.dtype, bad_val: float):
    # Shorthand torch.device("cuda") must resolve its index and take Triton path.
    detector = OutlierDetector(device=torch.device("cuda"), max_abs=1e4)
    assert detector.device.index is not None

    clean = torch.randn(8, 2048, dtype=dtype, device=detector.device)
    assert detector.can_use_triton(clean)
    detector.check(clean, tensor_id=1)
    snap = detector.snapshot_for_host()
    if detector.uses_uva:
        assert snap is None
    torch.accelerator.synchronize()
    detector.raise_if_detected(snap, vocab_size=2048)

    # Non-contiguous 2-D slice with outlier at (logit_row=3, token_id=1500).
    padded = torch.zeros(8, 2112, dtype=dtype, device=detector.device)
    logits = padded[:, :2048]
    logits[3, 1500] = bad_val
    detector.check(logits, tensor_id=9)
    snap = detector.snapshot_for_host()
    torch.accelerator.synchronize()
    with pytest.raises(RuntimeError, match=r"id=9, logit_row=3, token_id=1500"):
        detector.raise_if_detected(snap, vocab_size=2048)

    # Subsequent checks are sticky until reset().
    detector.check(clean, tensor_id=10)
    torch.accelerator.synchronize()
    with pytest.raises(RuntimeError, match=r"id=9, logit_row=3, token_id=1500"):
        detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=2048)

    detector.reset()
    detector.check(clean, tensor_id=11)
    torch.accelerator.synchronize()
    detector.raise_if_detected(detector.snapshot_for_host(), vocab_size=2048)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_outlier_detector_cudagraph_cuda():
    # Shorthand device must not fall back to .item() during CUDA graph capture.
    detector = OutlierDetector(device=torch.device("cuda"), max_abs=1e4)
    logits = torch.zeros(4, 1024, dtype=torch.bfloat16, device=detector.device)
    assert detector.can_use_triton(logits)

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
    with pytest.raises(RuntimeError, match=r"id=3, logit_row=2, token_id=777"):
        detector.raise_if_detected(snap, vocab_size=1024)
