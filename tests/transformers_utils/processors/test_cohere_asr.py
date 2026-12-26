# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Cohere ASR feature extraction dithering determinism."""

import contextlib

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode

from vllm.transformers_utils.processors.cohere_asr import (
    CohereASRFeatureExtractor,
    FilterbankFeatures,
)


def _eager_forward(
    fb: FilterbankFeatures, x: torch.Tensor, seq_len: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke `FilterbankFeatures.forward` eagerly, matching `_compute_log_mel`."""
    forward = FilterbankFeatures.forward._torchdynamo_orig_callable
    with torch.no_grad():
        return forward(fb, x, seq_len)


def _run_eager_batch(
    fb: FilterbankFeatures, items: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    device = items[0].device
    lengths = torch.tensor([w.numel() for w in items], dtype=torch.long, device=device)
    padded = torch.zeros(
        (len(items), max(w.numel() for w in items)),
        dtype=items[0].dtype,
        device=device,
    )
    for idx, w in enumerate(items):
        padded[idx, : w.numel()] = w
    return _eager_forward(fb, padded, lengths)


class _NoHostSyncMode(TorchFunctionMode):
    """Rejects Python-level tensor host reads and boolean-tensor indexing."""

    _FORBIDDEN = {
        torch.Tensor.tolist,
        torch.Tensor.item,
        torch.Tensor.cpu,
        torch.Tensor.numpy,
        torch.Tensor.__bool__,
        torch.Tensor.__int__,
    }

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in self._FORBIDDEN:
            raise RuntimeError(f"Unexpected host synchronization call: {func}")
        if func is torch.Tensor.__getitem__ and len(args) >= 2:
            indices = args[1] if isinstance(args[1], tuple) else (args[1],)
            if any(
                isinstance(idx, torch.Tensor) and idx.dtype == torch.bool
                for idx in indices
            ):
                raise RuntimeError("Unexpected boolean-tensor indexing")
        return func(*args, **(kwargs or {}))


def test_feature_extractor_repeatability_and_cross_chunk_batch_invariance() -> None:
    """Compiled `CohereASRFeatureExtractor` must be stateless across calls and
    invariant to batch composition and order across `_DITHER_CHUNK_SIZE` (16384)
    boundaries."""
    extractor = CohereASRFeatureExtractor()
    rng = np.random.default_rng(123)
    # 10_000 (< 1 chunk) batched with 40_000 (3 chunks) crosses chunk boundaries;
    # low amplitude makes 1e-5 dither visibly affect output features.
    audio_a = rng.standard_normal(10_000, dtype=np.float32) * 1e-3
    audio_b = rng.standard_normal(40_000, dtype=np.float32) * 1e-3

    out_a1 = extractor(audio_a)
    out_a2 = extractor(audio_a)
    assert torch.equal(out_a1["length"], out_a2["length"])
    assert torch.equal(out_a1["input_features"], out_a2["input_features"])

    out_b = extractor(audio_b)
    out_ab = extractor([audio_a, audio_b])
    out_ba = extractor([audio_b, audio_a])

    len_a = int(out_a1["length"][0])
    len_b = int(out_b["length"][0])
    assert out_ab["length"].tolist() == [len_a, len_b]
    assert out_ba["length"].tolist() == [len_b, len_a]

    feat_a = out_a1["input_features"][0, :, :len_a]
    feat_b = out_b["input_features"][0, :, :len_b]

    assert torch.equal(out_ab["input_features"][0, :, :len_a], feat_a)
    assert torch.equal(out_ba["input_features"][1, :, :len_a], feat_a)
    assert torch.equal(out_ab["input_features"][1, :, :len_b], feat_b)
    assert torch.equal(out_ba["input_features"][0, :, :len_b], feat_b)

    assert torch.all(out_ab["input_features"][0, :, len_a:] == 0.0)
    assert torch.all(out_ba["input_features"][1, :, len_a:] == 0.0)


@pytest.mark.parametrize("pad_to", [16, 0])
@pytest.mark.parametrize("preemph", [0.97, None])
def test_filterbank_unnormalized_silence_cross_chunk_bit_for_bit(
    pad_to: int, preemph: float | None
) -> None:
    """With `normalize=None` on pure silence (where dither is 100% of the signal),
    log-mel features must be bit-for-bit identical across repeated calls, chunk
    boundaries (10_000 vs 23_451 vs 40_000 samples), and batch orders without
    mutating `x`."""
    fb = FilterbankFeatures(normalize=None, pad_to=pad_to, preemph=preemph).eval()

    wav_a = torch.zeros(10_000, dtype=torch.float32)
    wav_b = torch.zeros(40_000, dtype=torch.float32)
    wav_c = torch.zeros(23_451, dtype=torch.float32)

    x_a = wav_a.unsqueeze(0)
    x_a_before = x_a.clone()
    len_tensor_a = torch.tensor([wav_a.numel()], dtype=torch.long)

    out_a1, out_len_a1 = _eager_forward(fb, x_a, len_tensor_a)
    out_a2, out_len_a2 = _eager_forward(fb, x_a, len_tensor_a)
    assert torch.equal(x_a, x_a_before)
    assert torch.equal(out_len_a1, out_len_a2)
    assert torch.equal(out_a1, out_a2)

    out_b, out_len_b = _eager_forward(
        fb, wav_b.unsqueeze(0), torch.tensor([wav_b.numel()], dtype=torch.long)
    )
    out_c, out_len_c = _eager_forward(
        fb, wav_c.unsqueeze(0), torch.tensor([wav_c.numel()], dtype=torch.long)
    )

    batch_abc, lens_abc = _run_eager_batch(fb, [wav_a, wav_b, wav_c])
    batch_cab, lens_cab = _run_eager_batch(fb, [wav_c, wav_a, wav_b])

    fa = int(out_len_a1[0])
    fb_len = int(out_len_b[0])
    fc = int(out_len_c[0])

    assert lens_abc.tolist() == [fa, fb_len, fc]
    assert lens_cab.tolist() == [fc, fa, fb_len]

    assert torch.equal(batch_abc[0, :, :fa], out_a1[0, :, :fa])
    assert torch.equal(batch_cab[1, :, :fa], out_a1[0, :, :fa])
    assert torch.equal(batch_abc[1, :, :fb_len], out_b[0, :, :fb_len])
    assert torch.equal(batch_cab[2, :, :fb_len], out_b[0, :, :fb_len])
    assert torch.equal(batch_abc[2, :, :fc], out_c[0, :, :fc])
    assert torch.equal(batch_cab[0, :, :fc], out_c[0, :, :fc])


def test_filterbank_normalized_batch_and_order_invariance() -> None:
    """With `normalize='per_feature'`, repeated calls and reordered batches must
    be bit-for-bit equal, and single vs variable-length batched extraction across
    chunk boundaries must match within float32 reduction ULP."""
    fb = FilterbankFeatures(normalize="per_feature", pad_to=16).eval()
    gen = torch.Generator().manual_seed(42)

    def _utterance_with_pause(num_samples: int) -> torch.Tensor:
        wav = torch.randn(num_samples, generator=gen) * 0.02
        wav[num_samples // 3 : 2 * num_samples // 3] = 0.0
        return wav

    wav_a = _utterance_with_pause(10_000)
    wav_b = _utterance_with_pause(40_000)
    wav_c = _utterance_with_pause(23_451)

    out_a, len_a = _eager_forward(fb, wav_a.unsqueeze(0), torch.tensor([10_000]))
    out_b, len_b = _eager_forward(fb, wav_b.unsqueeze(0), torch.tensor([40_000]))
    out_c, len_c = _eager_forward(fb, wav_c.unsqueeze(0), torch.tensor([23_451]))

    batch_abc_1, _ = _run_eager_batch(fb, [wav_a, wav_b, wav_c])
    batch_abc_2, _ = _run_eager_batch(fb, [wav_a, wav_b, wav_c])
    batch_cab, _ = _run_eager_batch(fb, [wav_c, wav_a, wav_b])

    assert torch.equal(batch_abc_1, batch_abc_2)

    fa, fb_len, fc = int(len_a[0]), int(len_b[0]), int(len_c[0])
    assert torch.equal(batch_abc_1[0, :, :fa], batch_cab[1, :, :fa])
    assert torch.equal(batch_abc_1[1, :, :fb_len], batch_cab[2, :, :fb_len])
    assert torch.equal(batch_abc_1[2, :, :fc], batch_cab[0, :, :fc])

    torch.testing.assert_close(
        batch_abc_1[0, :, :fa], out_a[0, :, :fa], rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        batch_abc_1[1, :, :fb_len], out_b[0, :, :fb_len], rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        batch_abc_1[2, :, :fc], out_c[0, :, :fc], rtol=1e-5, atol=1e-5
    )


def test_filterbank_dither_zero_unchanged() -> None:
    """With `dither=0.0`, silence stays noise-free and outputs remain repeatable
    and batch-invariant."""
    extractor_no_dither = CohereASRFeatureExtractor(dither=0.0)
    extractor_dither = CohereASRFeatureExtractor(dither=1e-5)

    silence_short = np.zeros(4800, dtype=np.float32)
    rng = np.random.default_rng(7)
    speech_long = rng.standard_normal(9600, dtype=np.float32) * 0.05

    no_dither_1 = extractor_no_dither(silence_short)
    no_dither_2 = extractor_no_dither(silence_short)
    with_dither = extractor_dither(silence_short)

    assert torch.equal(no_dither_1["input_features"], no_dither_2["input_features"])
    assert not torch.equal(no_dither_1["input_features"], with_dither["input_features"])

    speech_single = extractor_no_dither(speech_long)
    batched = extractor_no_dither([silence_short, speech_long])

    len_short = int(no_dither_1["length"][0])
    len_long = int(speech_single["length"][0])
    assert torch.equal(
        batched["input_features"][0, :, :len_short],
        no_dither_1["input_features"][0, :, :len_short],
    )
    assert torch.equal(
        batched["input_features"][1, :, :len_long],
        speech_single["input_features"][0, :, :len_long],
    )


def test_filterbank_forward_performs_no_host_sync() -> None:
    """Eager `FilterbankFeatures.forward` (called on GPU tensors in
    `CohereAsrForConditionalGeneration._compute_log_mel`) must not perform host
    reads (`.tolist()`, `.item()`, `.cpu()`) or boolean-tensor indexing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fb = FilterbankFeatures(device="cpu").eval().to(device)
    audio = torch.zeros((2, 40_000), dtype=torch.float32, device=device)
    lengths = torch.tensor([10_000, 40_000], dtype=torch.long, device=device)

    @contextlib.contextmanager
    def _cuda_sync_guard():
        if not torch.cuda.is_available():
            yield
            return
        prev_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)

    with _NoHostSyncMode(), _cuda_sync_guard():
        features, out_lengths = _eager_forward(fb, audio, lengths)

    assert features.shape[0] == 2
    assert out_lengths.shape == (2,)


def test_filterbank_device_transfer_does_not_mismatch_generator() -> None:
    """Moving `FilterbankFeatures` built on CPU to another device via `.to()`
    must draw dither on `x.device` without device-mismatch errors."""
    if torch.cuda.is_available():
        target_device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        target_device = torch.device("mps")
    else:
        pytest.skip("No accelerator device available to test `.to(device)` transfer")

    fb = FilterbankFeatures(normalize=None, device="cpu").eval().to(target_device)
    wav_a = torch.zeros(10_000, dtype=torch.float32, device=target_device)
    wav_b = torch.ones(40_000, dtype=torch.float32, device=target_device) * 1e-4

    out_a1, len_a = _eager_forward(
        fb, wav_a.unsqueeze(0), torch.tensor([wav_a.numel()], device=target_device)
    )
    out_a2, _ = _eager_forward(
        fb, wav_a.unsqueeze(0), torch.tensor([wav_a.numel()], device=target_device)
    )
    assert out_a1.device.type == target_device.type
    assert torch.equal(out_a1, out_a2)

    out_ab, _ = _run_eager_batch(fb, [wav_a, wav_b])
    fa = int(len_a[0].item())
    assert torch.equal(out_ab[0, :, :fa], out_a1[0, :, :fa])
