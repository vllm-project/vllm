# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MuseSpark varlen packed audio encoding and causal conv kernel."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.muse_spark.common.audio import AutoEncoder, DepthwiseCausalConv
from vllm.models.muse_spark.common.omni import MuseSparkOmniMixin
from vllm.models.muse_spark.common.ops.varlen_causal_conv import (
    _varlen_causal_conv_fwd,
    varlen_depthwise_causal_conv,
)


def _ref_varlen_causal_conv_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cu_seqlens: list[int],
) -> torch.Tensor:
    """Exact per-sequence fp32 depthwise causal conv1d reference."""
    width = weight.shape[1]
    w = weight.float().unsqueeze(1)
    b = None if bias is None else bias.float()
    out = torch.empty_like(x, dtype=torch.float32)
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        if end == start:
            continue
        seg = x[start:end].float().transpose(0, 1).unsqueeze(0)
        seg = F.pad(seg, (width - 1, 0))
        y = F.conv1d(seg, w, b, groups=weight.shape[0])
        out[start:end] = y.squeeze(0).transpose(0, 1)
    return out


def _make_cu(lengths: list[int], device: torch.device, dtype: torch.dtype):
    vals = [0]
    total = 0
    for length in lengths:
        total += length
        vals.append(total)
    return vals, torch.tensor(vals, device=device, dtype=dtype)


def _device_params():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def _jit_cache_entries() -> int:
    return sum(
        len(entry[0]) for entry in _varlen_causal_conv_fwd.device_caches.values()
    )


@pytest.mark.parametrize("device", _device_params(), ids=lambda d: d.type)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("dim", "width", "has_bias"),
    [
        (1, 1, True),
        (1, 7, False),
        (64, 2, True),
        (256, 7, True),
        (300, 7, False),
        (1024, 7, True),
        (256, 9, True),
    ],
)
def test_varlen_causal_conv_parity_and_boundaries(
    device: torch.device,
    dtype: torch.dtype,
    dim: int,
    width: int,
    has_bias: bool,
) -> None:
    """Guard boundary isolation across short, empty, skewed, and offset inputs."""
    torch.manual_seed(42)
    # Mix empty sequences, sequences shorter than kernel_size - 1 (multiple
    # boundaries inside one BLOCK_M tile), and a longer skewed sequence.
    lengths = [0, 1, 2, 1, 0, 5, 137, 3, 0, 19, 0]
    cu_list, cu = _make_cu(lengths, device, torch.int32)
    total = cu_list[-1]

    # Exercise non-zero-offset views for both x and cu_seqlens.
    x_buf = torch.randn((total + 7, dim), device=device, dtype=dtype)
    x = x_buf[3 : 3 + total]
    cu_buf = torch.zeros(len(cu_list) + 5, device=device, dtype=torch.int32)
    cu_buf[3 : 3 + len(cu_list)] = cu
    cu_view = cu_buf[3 : 3 + len(cu_list)]

    weight = torch.randn((dim, width), device=device, dtype=dtype) * 0.2
    bias = torch.randn((dim,), device=device, dtype=dtype) * 0.1 if has_bias else None

    out = varlen_depthwise_causal_conv(x, weight, bias, cu_view)
    ref = _ref_varlen_causal_conv_fp32(x, weight, bias, cu_list).to(dtype)

    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_varlen_causal_conv_int64_cu_and_empty_input() -> None:
    """Accept int64 cu_seqlens and zero-token inputs cleanly."""
    device = torch.device("cuda")
    weight = torch.randn((128, 7), device=device, dtype=torch.bfloat16)
    bias = torch.randn((128,), device=device, dtype=torch.bfloat16)

    empty_x = torch.empty((0, 128), device=device, dtype=torch.bfloat16)
    empty_cu = torch.zeros((3,), device=device, dtype=torch.int64)
    assert varlen_depthwise_causal_conv(empty_x, weight, bias, empty_cu).shape == (
        0,
        128,
    )

    lengths = [1, 33, 6]
    cu_list, cu64 = _make_cu(lengths, device, torch.int64)
    x = torch.randn((cu_list[-1], 128), device=device, dtype=torch.bfloat16)
    out = varlen_depthwise_causal_conv(x, weight, bias, cu64)
    ref = _ref_varlen_causal_conv_fp32(x, weight, bias, cu_list).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_varlen_causal_conv_no_rejit_on_varying_shapes_and_cu_offsets() -> None:
    """Ensure dynamic total_tokens, num_seqs, and sliced cu_seqlens reuse JIT cache."""
    device = torch.device("cuda")
    dim, width = 256, 7
    weight = torch.randn((dim, width), device=device, dtype=torch.bfloat16)
    bias = torch.randn((dim,), device=device, dtype=torch.bfloat16)

    def _run(lengths: list[int], cu_offset: int) -> None:
        cu_list, cu = _make_cu(lengths, device, torch.int32)
        cu_buf = torch.zeros(
            len(cu_list) + cu_offset + 2, device=device, dtype=torch.int32
        )
        cu_buf[cu_offset : cu_offset + len(cu_list)] = cu
        x = torch.randn((cu_list[-1], dim), device=device, dtype=torch.bfloat16)
        varlen_depthwise_causal_conv(
            x, weight, bias, cu_buf[cu_offset : cu_offset + len(cu_list)]
        )

    # Warm with an aligned cu_seqlens and non-1 counts.
    _run([40, 24], cu_offset=0)
    cache_size_after_warm = _jit_cache_entries()

    # Vary total_tokens (including 1), num_seqs (including 1), and unaligned cu_ptr.
    _run([1], cu_offset=1)
    _run([7, 13, 29, 3], cu_offset=3)
    _run([120, 5], cu_offset=2)
    assert _jit_cache_entries() == cache_size_after_warm


def _build_small_autoencoder(
    device: torch.device,
    dtype: torch.dtype,
) -> AutoEncoder:
    torch.manual_seed(7)
    with override_parallel_groups(SingleRankGroup()):
        enc = AutoEncoder(
            latent_channels=64,
            patch_size=1920,
            kernel_size=7,
            data_channels=1,
            patchify_sizes=(16, 6, 5, 4),
            d_models=(32, 64, 128, 256),
            n_layers=(2, 2, 2, 2),
            disable_tp=True,
            mlp_ratio=2.0,
        )
    enc = enc.to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        for name, param in enc.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            elif name.endswith("bias"):
                param.normal_(0.0, 0.01)
            else:
                param.normal_(0.0, 0.02)
    return enc


@torch.inference_mode()
@pytest.mark.parametrize("device", _device_params(), ids=lambda d: d.type)
def test_autoencoder_varlen_matches_per_waveform(
    device: torch.device,
    default_vllm_config,
) -> None:
    """Packed AutoEncoder must match single-waveform encoding."""
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    enc = _build_small_autoencoder(device, dtype)

    torch.manual_seed(123)
    # Include unaligned 1-token clips (1, 1919 -> stage-2 len 4 < K-1), exact
    # patch boundary (1920), just over boundary (1921), and longer clips.
    raw_lengths = [1, 1919, 1920, 1921, 5000, 11520]
    wavs = [
        torch.randn((length,), device=device, dtype=torch.float32) * 0.5
        for length in raw_lengths
    ]

    with override_parallel_groups(SingleRankGroup()):
        single_outs = [enc([w])[0] for w in wavs]
        packed_outs = enc(wavs)
        packed_cat, token_counts = enc.encode_packed(wavs)

    assert token_counts == [enc.get_num_tokens(w) for w in wavs]
    assert len(packed_outs) == len(wavs)

    tol = (
        dict(atol=2e-2, rtol=2e-2)
        if dtype == torch.bfloat16
        else dict(atol=1e-5, rtol=1e-5)
    )
    for ref, packed, from_cat in zip(
        single_outs, packed_outs, packed_cat.split(token_counts)
    ):
        assert packed.shape == ref.shape
        torch.testing.assert_close(packed, from_cat, atol=0.0, rtol=0.0)
        torch.testing.assert_close(packed, ref, **tol)

    # Empty input returns empty list / empty packed tensor.
    assert enc([]) == []
    empty_packed, empty_counts = enc.encode_packed([])
    assert empty_packed.shape == (0, enc.latent_channels)
    assert empty_counts == []


@torch.inference_mode()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_autoencoder_accepts_cpu_fp32_waveforms(default_vllm_config) -> None:
    """CPU fp32 waveforms cast cleanly during packed buffer copy without mutating."""
    device = torch.device("cuda")
    enc = _build_small_autoencoder(device, torch.bfloat16)

    torch.manual_seed(99)
    cpu_wavs = [
        torch.randn((2500,), dtype=torch.float32),
        torch.randn((4000,), dtype=torch.float32),
    ]
    gpu_wavs = [w.to(device=device, dtype=torch.bfloat16) for w in cpu_wavs]

    with override_parallel_groups(SingleRankGroup()):
        out_from_cpu = enc(cpu_wavs)
        out_from_gpu = enc(gpu_wavs)
    for a, b in zip(out_from_cpu, out_from_gpu):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)


@torch.inference_mode()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_omni_encode_audio_input_layouts(default_vllm_config) -> None:
    """_encode_audio packs list, stacked [N, T], and Rust flat 1D + sample_counts."""
    device = torch.device("cuda")
    enc = _build_small_autoencoder(device, torch.bfloat16)

    class _AudioHarness(MuseSparkOmniMixin, nn.Module):
        def __init__(self, audio_encoder: AutoEncoder) -> None:
            nn.Module.__init__(self)
            self.audio_encoder = audio_encoder
            self._use_vision_dp = False
            self.model = nn.Module()
            self.model.tok_embeddings_norm = RMSNorm(
                audio_encoder.latent_channels, eps=1e-5
            ).to(device=device, dtype=torch.bfloat16)

    harness = _AudioHarness(enc).eval()
    torch.manual_seed(21)
    wavs = [
        torch.randn((2000,), device=device, dtype=torch.float32),
        torch.randn((4000,), device=device, dtype=torch.float32),
        torch.randn((1920,), device=device, dtype=torch.float32),
    ]
    flat_wavs = torch.cat(wavs, dim=0)
    sample_counts_1d = torch.tensor([w.shape[0] for w in wavs])
    sample_counts_2d = sample_counts_1d.unsqueeze(1)

    with override_parallel_groups(SingleRankGroup()):
        from_list = harness._encode_audio(wavs)
        from_flat_1d = harness._encode_audio(flat_wavs, sample_counts_1d)
        from_flat_2d = harness._encode_audio(flat_wavs, sample_counts_2d)

        same_len = torch.stack([wavs[2], wavs[2] * 0.5], dim=0)
        from_stacked = harness._encode_audio(same_len)
        from_same_list = harness._encode_audio([wavs[2], wavs[2] * 0.5])

    for a, b, c in zip(from_list, from_flat_1d, from_flat_2d):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
        torch.testing.assert_close(a, c, atol=0.0, rtol=0.0)
    for a, b in zip(from_stacked, from_same_list):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)


@torch.inference_mode()
def test_depthwise_causal_conv_streaming_cache_preserved() -> None:
    """3D streaming cache path remains numerically identical to full-sequence conv."""
    torch.manual_seed(11)
    conv = DepthwiseCausalConv(d_model=16, kernel_size=7).eval()
    x = torch.randn((2, 20, 16))
    full_out, _ = conv(x, cache=None)

    cache = torch.zeros((2, 16, 6))
    part1, cache = conv(x[:, :7], cache=cache)
    part2, cache = conv(x[:, 7:], cache=cache)
    torch.testing.assert_close(torch.cat([part1, part2], dim=1), full_out)
