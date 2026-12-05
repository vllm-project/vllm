# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100 byte-exact checks of Gemma 4's fused SWA NVFP4 QKV-norm + RoPE +
FP8-Q + paged NVFP4 KV-scatter kernel against unfused norms/RoPE +
`reshape_and_cache_flash(..., "nvfp4")`."""

import pytest
import torch

from vllm.platforms import current_platform

if not (current_platform.is_cuda() and current_platform.has_device_capability(100)):
    pytest.skip("needs an SM100 GPU", allow_module_level=True)

from vllm.model_executor.layers.fusion import gemma4_qkv_fusion as fusion  # noqa: E402

HQ, HKV, D, BLOCK_SIZE = 32, 16, 256, 32
FULL_DIM = D // 2 + D // 16  # 144
EPS = 1e-6


def _rms_norm_ref(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    if w is not None:
        y = y * w.float()
    return y.to(torch.bfloat16)


def _neox_rope_ref(
    x: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor
) -> torch.Tensor:
    half = x.shape[-1] // 2
    cs = cos_sin[positions.clamp(min=0)].float()
    cos, sin = cs[:, :half].unsqueeze(1), cs[:, half:].unsqueeze(1)
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat(
        [
            (x1 * cos - x2 * sin).to(torch.bfloat16),
            (x2 * cos + x1 * sin).to(torch.bfloat16),
        ],
        dim=-1,
    )


@pytest.mark.parametrize("layout", ["lbhnc_hnd", "blhnc_hnd", "nhd"])
@pytest.mark.parametrize("q_out_fp8", [True, False])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [16, 37])
def test_nvfp4_qkv_scatter_matches_reshape_and_cache_byte_for_byte(
    layout: str,
    q_out_fp8: bool,
    cs_dtype: torch.dtype,
    num_tokens: int,
):
    fn = fusion._load_qkv_nvfp4_launcher()
    if fn is None:
        pytest.skip("fused Gemma 4 NVFP4 QKV kernel unavailable (nvcc?)")

    torch.manual_seed(17)
    device = torch.device("cuda")
    num_blocks = 16
    qkv = (
        torch.randn(
            (num_tokens, (HQ + 2 * HKV) * D), dtype=torch.bfloat16, device=device
        )
        * 1.3
    )
    positions = torch.randint(0, 2048, (num_tokens,), dtype=torch.int64, device=device)
    positions[-1] = -1
    cos_sin = torch.randn((4096, D), dtype=cs_dtype, device=device)
    q_norm_w = torch.randn(D, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    k_norm_w = torch.randn(D, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    q_scale = torch.tensor([0.37], dtype=torch.float32, device=device)
    k_scale = torch.tensor([0.83], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.15], dtype=torch.float32, device=device)

    slots = torch.randperm(num_blocks * BLOCK_SIZE, device=device)[:num_tokens].to(
        torch.int64
    )
    slots[0] = -1
    slots[-1] = -1

    raw_fus = None
    if layout == "lbhnc_hnd":
        kv_ref = torch.zeros(
            (num_blocks, 2 * HKV, BLOCK_SIZE, FULL_DIM),
            dtype=torch.uint8,
            device=device,
        )
        kv_fus = kv_ref.clone()
        k_v, v_v = kv_ref.split(HKV, dim=1)
        k_log, v_log = k_v.permute(0, 2, 1, 3), v_v.permute(0, 2, 1, 3)
    elif layout == "blhnc_hnd":
        raw_ref = torch.zeros(
            (num_blocks, 5, 2 * HKV, BLOCK_SIZE, FULL_DIM),
            dtype=torch.uint8,
            device=device,
        )
        raw_fus = raw_ref.clone()
        kv_ref, kv_fus = raw_ref[:, 2], raw_fus[:, 2]
        k_v, v_v = kv_ref.split(HKV, dim=1)
        k_log, v_log = k_v.permute(0, 2, 1, 3), v_v.permute(0, 2, 1, 3)
    else:
        raw_ref = torch.zeros(
            (num_blocks, BLOCK_SIZE, 2 * HKV, FULL_DIM),
            dtype=torch.uint8,
            device=device,
        )
        raw_fus = raw_ref.clone()
        kv_ref, kv_fus = raw_ref.permute(0, 2, 1, 3), raw_fus.permute(0, 2, 1, 3)
        side = HKV * BLOCK_SIZE * FULL_DIM
        k_log = kv_ref.as_strided(
            (num_blocks, BLOCK_SIZE, HKV, FULL_DIM),
            (kv_ref.stride(0), HKV * FULL_DIM, FULL_DIM, 1),
            0,
        )
        v_log = kv_ref.as_strided(
            (num_blocks, BLOCK_SIZE, HKV, FULL_DIM),
            (kv_ref.stride(0), HKV * FULL_DIM, FULL_DIM, 1),
            side,
        )

    q_r, k_r, v_r = qkv.split([HQ * D, HKV * D, HKV * D], dim=-1)
    q_r = _neox_rope_ref(
        _rms_norm_ref(q_r.view(num_tokens, HQ, D), q_norm_w), positions, cos_sin
    )
    k_r = _neox_rope_ref(
        _rms_norm_ref(k_r.view(num_tokens, HKV, D), k_norm_w), positions, cos_sin
    )
    v_r = _rms_norm_ref(v_r.view(num_tokens, HKV, D), None)
    q_ref = (
        (q_r.float() * (1.0 / q_scale)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        if q_out_fp8
        else q_r
    )
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k_r.contiguous(),
        v_r.contiguous(),
        k_log,
        v_log,
        slots,
        "nvfp4",
        k_scale,
        v_scale,
    )

    q_fus = torch.empty(
        (num_tokens, HQ, D),
        dtype=torch.float8_e4m3fn if q_out_fp8 else torch.bfloat16,
        device=device,
    )
    rc = fn(
        qkv.data_ptr(),
        positions.data_ptr(),
        cos_sin.data_ptr(),
        1 if cs_dtype == torch.float32 else 0,
        q_norm_w.data_ptr(),
        k_norm_w.data_ptr(),
        slots.data_ptr(),
        q_scale.data_ptr(),
        k_scale.data_ptr(),
        v_scale.data_ptr(),
        q_fus.data_ptr(),
        kv_fus.data_ptr(),
        0,
        0,
        num_tokens,
        num_tokens,
        0,
        0,
        HQ,
        HKV,
        D,
        D // 2,
        0,
        1 if q_out_fp8 else 0,
        BLOCK_SIZE,
        kv_fus.stride(0),
        kv_fus.stride(1),
        kv_fus.stride(2),
        EPS,
        torch.cuda.current_stream(device).cuda_stream,
    )
    assert rc == 0
    assert torch.equal(kv_fus, kv_ref)
    if layout == "blhnc_hnd":
        assert raw_fus is not None
        assert torch.count_nonzero(raw_fus[:, 1]) == 0
        assert torch.count_nonzero(raw_fus[:, 3]) == 0
    torch.testing.assert_close(
        q_fus.float(), q_ref.float(), atol=1e-1 if q_out_fp8 else 2e-2, rtol=1e-2
    )
