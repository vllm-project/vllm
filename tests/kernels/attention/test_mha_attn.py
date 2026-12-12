# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test:

* Tests for MMEncoderAttention layer
"""

import itertools
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.config import get_current_vllm_config
from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.platforms import current_platform
from vllm.platforms.cpu import CpuPlatform
from vllm.platforms.cuda import CudaPlatform
from vllm.platforms.interface import DeviceCapability
from vllm.platforms.rocm import RocmPlatform, on_cdna, on_mi3xx
from vllm.utils.torch_utils import set_default_torch_dtype, set_random_seed
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import _cached_get_attn_backend


@pytest.fixture(autouse=True)
def reset_test_state():
    """Clear cached selectors and restore process-wide torch defaults."""
    default_device = torch.get_default_device()
    default_dtype = torch.get_default_dtype()
    _cached_get_attn_backend.cache_clear()
    try:
        yield
    finally:
        torch.set_default_device(default_device)
        torch.set_default_dtype(default_dtype)
        _cached_get_attn_backend.cache_clear()


devices = ["cpu"]
if current_platform.is_cuda():
    devices.append("cuda")
if current_platform.is_rocm():
    devices.append("hip")


@pytest.mark.parametrize("device", devices)
def test_mha_attn_platform(default_vllm_config, device: str):
    """Test the attention selector between different platform and device."""
    torch.set_default_dtype(torch.float16)

    if device == "cpu":
        with (
            patch("vllm.model_executor.models.vision.current_platform", CpuPlatform()),
        ):
            attn = MMEncoderAttention(16, 64, scale=1)
            assert attn.attn_backend == AttentionBackendEnum.TORCH_SDPA
    elif device == "hip":
        cases = [(False, AttentionBackendEnum.FLASH_ATTN)]
        if on_cdna():
            cases.append((True, AttentionBackendEnum.ROCM_AITER_FA))
        for aiter_mha_enabled, expected_backend in cases:
            with (
                patch(
                    "vllm.model_executor.models.vision.current_platform",
                    RocmPlatform(),
                ),
                patch(
                    "vllm._aiter_ops.rocm_aiter_ops.is_mha_enabled",
                    return_value=aiter_mha_enabled,
                ),
                patch(
                    "vllm.platforms.rocm._flash_attn_runs_on_device",
                    return_value=True,
                ),
            ):
                attn = MMEncoderAttention(16, 64, scale=1)
                assert attn.attn_backend == expected_backend
    else:
        # Test CUDA with head_size=64 (divisible by 32)
        # - should use vLLM's FlashAttention
        with (
            patch("vllm.model_executor.models.vision.current_platform", CudaPlatform()),
        ):
            attn = MMEncoderAttention(16, 64, scale=1)
            assert attn.attn_backend == AttentionBackendEnum.FLASH_ATTN

        # Test CUDA with head_size=72 (not divisible by 32)
        # - should use vLLM's FlashAttention
        with (
            patch("vllm.model_executor.models.vision.current_platform", CudaPlatform()),
        ):
            attn = MMEncoderAttention(16, 72, scale=1)
            assert attn.attn_backend == AttentionBackendEnum.FLASH_ATTN

        # Test CUDA with head_size=72 (not divisible by 32)
        # - should use vLLM's FlashAttention
        with (
            patch("vllm.model_executor.models.vision.current_platform", CudaPlatform()),
            set_default_torch_dtype(torch.float32),
        ):
            attn = MMEncoderAttention(16, 72, scale=1)
            assert attn.attn_backend == AttentionBackendEnum.TRITON_ATTN

        # Test Turing (pre-Ampere, sm_75): FlashAttention requires sm>=80,
        # and Triton no longer supports MMA on Turing, so we expect that
        # TORCH_SDPA is used for MMEncoderAttention.
        with (
            patch("vllm.model_executor.models.vision.current_platform", CudaPlatform()),
            patch.object(
                CudaPlatform,
                "get_device_capability",
                return_value=DeviceCapability(major=7, minor=5),
            ),
        ):
            attn = MMEncoderAttention(16, 64, scale=1)
            assert attn.attn_backend == AttentionBackendEnum.TORCH_SDPA


def ref_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Native implementation of scaled dot product attention without mask:
    - query, key, value: [batch_size, seq_len, num_heads, head_size]
    - attn_mask: [batch_size, seq_len, seq_len]
    """
    query, key, value = (x.transpose(1, 2) for x in (query, key, value))
    attn_weights = scale * torch.matmul(query, key.transpose(2, 3))
    attn_weights = torch.softmax(attn_weights, dim=-1).to(value.dtype)
    out = torch.matmul(attn_weights, value).transpose(1, 2)
    return out


BATCH_SIZES = [1, 16]
SEQ_LENS = [1]
VAR_SEQ_LENS = [
    [2, 2],
    [2, 3, 4],
]
NUM_HEADS = [1, 16]
NUM_KV_HEADS = [1]
HEAD_SIZES = [64, 80]
DTYPES = [torch.half, torch.bfloat16, torch.float]
CUDA_DEVICES = ["cuda"]


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_kv_heads", NUM_KV_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_mha_attn_forward(
    default_vllm_config,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    device: str,
):
    set_random_seed(0)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    q = torch.randn(batch_size, seq_len, num_heads * head_size)
    k = torch.randn(batch_size, seq_len, num_kv_heads * head_size)
    v = torch.randn(batch_size, seq_len, num_kv_heads * head_size)
    scale = 1.0 / head_size**0.5
    attn = MMEncoderAttention(
        num_heads, head_size, scale=scale, num_kv_heads=num_kv_heads
    )
    output = attn(q, k, v)

    assert num_heads % num_kv_heads == 0
    num_queries_per_kv = num_heads // num_kv_heads
    q = q.reshape(batch_size, seq_len, num_heads, head_size)
    k = k.reshape(batch_size, seq_len, num_kv_heads, head_size)
    v = v.reshape(batch_size, seq_len, num_kv_heads, head_size)
    if num_queries_per_kv > 1:
        k = torch.repeat_interleave(k, num_queries_per_kv, dim=2)
        v = torch.repeat_interleave(v, num_queries_per_kv, dim=2)

    ref_output = ref_attention(
        q,
        k,
        v,
        scale=scale,
    ).reshape(batch_size, seq_len, num_heads * head_size)
    tol_kwargs = (
        dict(rtol=1e-3, atol=1e-3)
        if attn.attn_backend == AttentionBackendEnum.TRITON_ATTN
        else {}
    )
    torch.testing.assert_close(output, ref_output, **tol_kwargs)


@pytest.mark.parametrize("var_seq_len", VAR_SEQ_LENS)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_kv_heads", NUM_KV_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_mha_attn_varlen_forward(
    default_vllm_config,
    var_seq_len: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    device: str,
):
    set_random_seed(0)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    q = torch.randn(1, sum(var_seq_len), num_heads, head_size)
    k = torch.randn(1, sum(var_seq_len), num_kv_heads, head_size)
    v = torch.randn(1, sum(var_seq_len), num_kv_heads, head_size)
    cu_seqlens = torch.tensor(
        [0] + list(itertools.accumulate(var_seq_len)), dtype=torch.int32
    )
    scale = 1.0 / head_size**0.5
    attn = MMEncoderAttention(
        num_heads, head_size, scale=scale, num_kv_heads=num_kv_heads
    )
    output = attn(
        q, k, v, cu_seqlens=cu_seqlens, max_seqlen=torch.tensor(max(var_seq_len))
    )

    assert num_heads % num_kv_heads == 0
    num_queries_per_kv = num_heads // num_kv_heads
    if num_queries_per_kv > 1:
        k = torch.repeat_interleave(k, num_queries_per_kv, dim=2)
        v = torch.repeat_interleave(v, num_queries_per_kv, dim=2)

    ref_output = []
    for q_i, k_i, v_i in zip(
        torch.split(q, var_seq_len, dim=1),
        torch.split(k, var_seq_len, dim=1),
        torch.split(v, var_seq_len, dim=1),
    ):
        output_i = ref_attention(
            q_i,
            k_i,
            v_i,
            scale=scale,
        )
        ref_output.append(output_i)
    ref_output = torch.cat(ref_output, dim=1)
    torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("var_seq_len", VAR_SEQ_LENS)
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.half],
)
@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_mha_attn_varlen_forward_flashinfer(
    default_vllm_config,
    var_seq_len: list[int],
    dtype: torch.dtype,
    device: str,
):
    """Test MMEncoderAttention varlen forward with FLASHINFER backend (head_size=72).

    Exercises the path that uses --mm-encoder-attn-backend=FLASHINFER with
    recomputed cu_seqlens, max_seqlen, and sequence_lengths as in qwen3_vl
    vision encoder.
    """
    pytest.importorskip("flashinfer")

    num_heads = 16
    head_size = 72
    set_random_seed(0)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    # Override vllm config so get_vit_attn_backend returns FLASHINFER (simulates
    # --mm-encoder-attn-backend=FLASHINFER).
    vllm_config = get_current_vllm_config()
    old_model_config = vllm_config.model_config
    minimal_model_config = type(
        "MinimalModelConfig",
        (),
        {
            "multimodal_config": MultiModalConfig(
                mm_encoder_attn_backend=AttentionBackendEnum.FLASHINFER
            ),
        },
    )()
    vllm_config.model_config = minimal_model_config
    try:
        total_len = sum(var_seq_len)
        # Stride of second dim = 3 * num_heads * head_size (same as qwen2_5_vl
        # after qkv rearrange and unbind: qkv shape (b, s, 3, head, head_dim)).
        qkv = torch.randn(1, total_len, 3, num_heads, head_size)
        q, k, v = qkv.unbind(dim=2)

        cu_seqlens_np = np.array(
            [0] + list(itertools.accumulate(var_seq_len)), dtype=np.int32
        )
        hidden_size = num_heads * head_size
        tp_size = 1

        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            AttentionBackendEnum.FLASHINFER,
            cu_seqlens_np,
            device,
        )

        max_seqlen_val = MMEncoderAttention.compute_max_seqlen(
            AttentionBackendEnum.FLASHINFER, cu_seqlens_np
        )
        max_seqlen = torch.tensor(max_seqlen_val, device=device, dtype=torch.int32)

        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            AttentionBackendEnum.FLASHINFER,
            cu_seqlens_np,
            hidden_size,
            tp_size,
            device,
        )

        scale = 1.0 / head_size**0.5
        attn = MMEncoderAttention(
            num_heads,
            head_size,
            scale=scale,
            num_kv_heads=num_heads,
        )
        assert attn.attn_backend == AttentionBackendEnum.FLASHINFER

        output = attn(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )

        ref_output = []
        for q_i, k_i, v_i in zip(
            torch.split(q, var_seq_len, dim=1),
            torch.split(k, var_seq_len, dim=1),
            torch.split(v, var_seq_len, dim=1),
        ):
            output_i = ref_attention(q_i, k_i, v_i, scale=scale)
            ref_output.append(output_i)
        ref_output = torch.cat(ref_output, dim=1)
        torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=1e-2)
    finally:
        vllm_config.model_config = old_model_config


@pytest.mark.skipif(
    not current_platform.is_rocm() or not on_mi3xx(),
    reason="AITER FP8 attention requires MI300/MI350",
)
@pytest.mark.parametrize("var_seq_len", [[128, 193], [256, 384, 511]])
@pytest.mark.parametrize("head_size", [64, 72, 80])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half])
def test_mha_attn_varlen_forward_aiter_fp8(
    default_vllm_config,
    var_seq_len: list[int],
    head_size: int,
    dtype: torch.dtype,
):
    """Compare packed AITER FP8 ViT attention with a BF16/FP16 reference."""
    aiter = pytest.importorskip("aiter")
    if not hasattr(aiter, "flash_attn_varlen_fp8_pertensor_func"):
        pytest.skip("Installed AITER does not provide varlen FP8 attention")

    num_heads = 4
    set_random_seed(0)
    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)

    vllm_config = get_current_vllm_config()
    old_model_config = vllm_config.model_config
    minimal_model_config = type(
        "MinimalModelConfig",
        (),
        {
            "multimodal_config": MultiModalConfig(
                mm_encoder_attn_backend=AttentionBackendEnum.ROCM_AITER_FA,
                mm_encoder_attn_dtype="fp8",
            ),
        },
    )()
    vllm_config.model_config = minimal_model_config
    try:
        total_len = sum(var_seq_len)
        # Keep Q/K/V as non-contiguous views, matching interleaved ViT QKV.
        qkv = torch.randn(1, total_len, 3, num_heads, head_size)
        q, k, v = qkv.unbind(dim=2)
        cu_seqlens = torch.tensor(
            [0] + list(itertools.accumulate(var_seq_len)), dtype=torch.int32
        )
        max_seqlen = torch.tensor(max(var_seq_len), dtype=torch.int32)
        scale = 1.0 / head_size**0.5

        attn = MMEncoderAttention(num_heads, head_size, scale=scale)
        assert attn.attn_backend == AttentionBackendEnum.ROCM_AITER_FA
        assert attn.fp8_enabled
        output = attn(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

        ref_output = torch.cat(
            [
                ref_attention(q_i, k_i, v_i, scale=scale)
                for q_i, k_i, v_i in zip(
                    torch.split(q, var_seq_len, dim=1),
                    torch.split(k, var_seq_len, dim=1),
                    torch.split(v, var_seq_len, dim=1),
                )
            ],
            dim=1,
        )
        diff = (output.float() - ref_output.float()).abs()
        cosine = torch.nn.functional.cosine_similarity(
            output.float().flatten(),
            ref_output.float().flatten(),
            dim=0,
        )

        assert output.shape == ref_output.shape
        assert output.dtype == dtype
        assert cosine.item() >= 0.99
        assert diff.mean().item() <= 0.03
        assert diff.max().item() <= 0.30
    finally:
        vllm_config.model_config = old_model_config


@pytest.mark.skipif(
    not current_platform.is_rocm() or not on_mi3xx(),
    reason="AITER FP8 attention requires MI300/MI350",
)
@pytest.mark.parametrize("pad_head_dim", [16, 128])
@pytest.mark.parametrize(
    "layout",
    [
        # (sequence lengths, rows, cu_seqlens slots, max_seqlen)
        ([2304, 2048], 4352, 2, 2304),
        # As an encoder CUDA graph replays: zero-length trailing slots up to
        # max_batch_size, rows past the last sequence, max_seqlen baked to the
        # buffer rows.
        ([2304, 2048], 4608, 64, 4608),
    ],
    ids=["eager", "graph"],
)
def test_mha_attn_aiter_fp8_pad_head_dim(
    default_vllm_config,
    monkeypatch: pytest.MonkeyPatch,
    pad_head_dim: int,
    layout: tuple[list[int], int, int, int],
):
    """VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM=128 pads head_dim 80 to 128 and passes
    (1,) descales (AITER's asm kernel) in the eager and in the encoder CUDA
    graph layout; the default keeps head_dim 80 and (1, 1, 1, 1) descales
    (CK-tile). The real rows match the reference either way, and pad 128
    matches pad 16."""
    aiter = pytest.importorskip("aiter")
    if not hasattr(aiter, "flash_attn_varlen_fp8_pertensor_func"):
        pytest.skip("Installed AITER does not provide varlen FP8 attention")
    import vllm.model_executor.layers.attention.mm_encoder_attention as mm_attn

    var_seq_len, num_rows, num_slots, max_seqlen = layout
    num_heads, head_size = 16, 80
    set_random_seed(0)
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)

    vllm_config = get_current_vllm_config()
    old_model_config = vllm_config.model_config
    vllm_config.model_config = type(
        "MinimalModelConfig",
        (),
        {
            "multimodal_config": MultiModalConfig(
                mm_encoder_attn_backend=AttentionBackendEnum.ROCM_AITER_FA,
                mm_encoder_attn_dtype="fp8",
            ),
        },
    )()
    try:
        real_len = sum(var_seq_len)
        offsets = [0, *itertools.accumulate(var_seq_len)]
        offsets += [real_len] * (num_slots + 1 - len(offsets))
        qkv = torch.randn(1, num_rows, 3, num_heads, head_size)
        q, k, v = qkv.unbind(dim=2)
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32)
        scale = 1.0 / head_size**0.5

        launched = []
        wrapper = mm_attn.vit_aiter_fp8_attn_wrapper

        def spy(**kwargs):
            launched.append((kwargs["q"].shape[-1], tuple(kwargs["q_descale"].shape)))
            return wrapper(**kwargs)

        monkeypatch.setattr(mm_attn, "vit_aiter_fp8_attn_wrapper", spy)

        def run(pad: int) -> torch.Tensor:
            monkeypatch.setenv("VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM", str(pad))
            attn = MMEncoderAttention(num_heads, head_size, scale=scale)
            return attn(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                max_seqlen=torch.tensor(max_seqlen, dtype=torch.int32, device="cpu"),
            )

        output = run(pad_head_dim)
        if pad_head_dim == 128:
            assert launched == [(128, (1,))]
        else:
            assert launched == [(head_size, (1, 1, 1, 1))]
        assert output.shape == (1, num_rows, num_heads, head_size)
        output = output[:, :real_len].float()
        ref_output = torch.cat(
            [
                ref_attention(q_i, k_i, v_i, scale=scale)
                for q_i, k_i, v_i in zip(
                    torch.split(q[:, :real_len], var_seq_len, dim=1),
                    torch.split(k[:, :real_len], var_seq_len, dim=1),
                    torch.split(v[:, :real_len], var_seq_len, dim=1),
                )
            ],
            dim=1,
        ).float()
        cosine = torch.nn.functional.cosine_similarity(
            output.flatten(), ref_output.flatten(), dim=0
        )
        assert cosine.item() >= 0.99
        assert (output - ref_output).abs().mean().item() <= 0.03
        assert (output - ref_output).abs().max().item() <= 0.30

        if pad_head_dim == 128:
            # Same FP8 inputs (zero columns quantize to exact zeros), but the
            # asm and CK-tile kernels compute and round differently: on MI355X
            # they differ by about 2/3 of each one's error vs FP32 (cosine
            # 0.9993 to each other), so leave headroom for other archs/seeds.
            output_16 = run(16)[:, :real_len].float()
            cosine = torch.nn.functional.cosine_similarity(
                output.flatten(), output_16.flatten(), dim=0
            )
            assert cosine.item() >= 0.998
            assert (output - output_16).abs().max().item() <= 0.05
    finally:
        vllm_config.model_config = old_model_config


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="AITER FP8 attention requires ROCm"
)
def test_mha_attn_aiter_fp8_rejects_unsupported_arch(default_vllm_config):
    vllm_config = get_current_vllm_config()
    old_model_config = vllm_config.model_config
    vllm_config.model_config = type(
        "MinimalModelConfig",
        (),
        {
            "multimodal_config": MultiModalConfig(
                mm_encoder_attn_backend=AttentionBackendEnum.ROCM_AITER_FA,
                mm_encoder_attn_dtype="fp8",
            ),
        },
    )()
    try:
        with (
            patch("vllm.platforms.rocm.on_mi3xx", return_value=False),
            pytest.raises(ValueError, match="gfx942 or gfx950"),
        ):
            MMEncoderAttention(4, 64)
    finally:
        vllm_config.model_config = old_model_config


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="AITER FP8 attention requires ROCm"
)
def test_mha_attn_fp8_rejects_wrong_backend(default_vllm_config):
    vllm_config = get_current_vllm_config()
    old_model_config = vllm_config.model_config
    vllm_config.model_config = type(
        "MinimalModelConfig",
        (),
        {
            "multimodal_config": MultiModalConfig(
                mm_encoder_attn_backend=AttentionBackendEnum.FLASH_ATTN,
                mm_encoder_attn_dtype="fp8",
            ),
        },
    )()
    try:
        with pytest.raises(ValueError, match="requires either"):
            MMEncoderAttention(4, 64)
    finally:
        vllm_config.model_config = old_model_config


def _rocm_vit_backend(probe_result: bool, **kwargs):
    from vllm._aiter_ops import rocm_aiter_ops

    with (
        patch.object(rocm_aiter_ops, "is_mha_enabled", return_value=False),
        patch("vllm.platforms.rocm.on_cdna", return_value=False),
        patch("vllm.platforms.rocm.on_gfx1x", return_value=True),
        patch("importlib.util.find_spec", return_value=object()),
        patch(
            "vllm.platforms.rocm._flash_attn_runs_on_device",
            return_value=probe_result,
        ) as probe,
    ):
        backend = RocmPlatform.get_vit_attn_backend(64, torch.bfloat16, **kwargs)
    return backend, probe


def test_rocm_vit_backend_flash_attn_when_probe_passes():
    backend, probe = _rocm_vit_backend(True)
    assert backend == AttentionBackendEnum.FLASH_ATTN
    probe.assert_called_once_with(torch.bfloat16)


def test_rocm_vit_backend_falls_back_to_sdpa_when_probe_fails():
    backend, _ = _rocm_vit_backend(False)
    assert backend == AttentionBackendEnum.TORCH_SDPA


def test_rocm_vit_backend_explicit_backend_skips_probe():
    backend, probe = _rocm_vit_backend(False, backend=AttentionBackendEnum.FLASH_ATTN)
    assert backend == AttentionBackendEnum.FLASH_ATTN
    probe.assert_not_called()


def _patch_flash_attn_probe(monkeypatch, flash_attn_varlen_func):
    import sys
    import types

    from vllm.platforms import rocm

    fake = types.ModuleType("flash_attn")
    fake.flash_attn_varlen_func = flash_attn_varlen_func
    monkeypatch.setitem(sys.modules, "flash_attn", fake)
    # Keep the probe off the GPU: tensors are created on CPU.
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, **k: torch.empty(*a, **{**k, "device": "cpu"}),
    )
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda *a, **k: torch.as_tensor(*a, **{**k, "device": "cpu"}),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    rocm._flash_attn_runs_on_device.cache_clear()
    return rocm._flash_attn_runs_on_device


def test_flash_attn_probe_returns_false_on_runtime_error(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("device kernel image is invalid")

    probe = _patch_flash_attn_probe(monkeypatch, broken)
    try:
        assert probe(torch.bfloat16) is False
    finally:
        probe.cache_clear()


def test_flash_attn_probe_returns_true_on_success(monkeypatch):
    calls = []
    probe = _patch_flash_attn_probe(monkeypatch, lambda *a, **k: calls.append(1))
    try:
        assert probe(torch.float16) is True
        assert probe(torch.float16) is True
        assert len(calls) == 1
    finally:
        probe.cache_clear()


def test_flash_attn_probe_returns_false_when_not_importable(monkeypatch):
    import sys

    from vllm.platforms import rocm

    monkeypatch.setitem(sys.modules, "flash_attn", None)
    rocm._flash_attn_runs_on_device.cache_clear()
    try:
        assert rocm._flash_attn_runs_on_device(torch.bfloat16) is False
    finally:
        rocm._flash_attn_runs_on_device.cache_clear()
