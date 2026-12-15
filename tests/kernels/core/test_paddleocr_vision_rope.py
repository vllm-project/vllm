# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import PaddleOCRVLConfig, SiglipVisionConfig

from vllm.config import ModelConfig
from vllm.model_executor.models.paddleocr_vl import SiglipEncoder
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.registry import AttentionBackendEnum

_FA = AttentionBackendEnum.FLASH_ATTN
_DEFAULT = _FA if current_platform.is_cuda() else AttentionBackendEnum.TORCH_SDPA
_SDPA = AttentionBackendEnum.TORCH_SDPA
_CASES = [
    (_DEFAULT, torch.bfloat16, torch.float32, False),
    (_DEFAULT, torch.bfloat16, torch.bfloat16, False),
    (_DEFAULT, torch.float16, torch.float32, False),
    (_SDPA, torch.float32, torch.float32, False),
    (_SDPA, torch.float32, torch.float32, True),
]
if current_platform.is_cuda():
    _CASES.extend(
        (backend, torch.bfloat16, torch.float32, False)
        for backend in (
            AttentionBackendEnum.FLASHINFER,
            AttentionBackendEnum.TRITON_ATTN,
            _SDPA,
        )
    )


@pytest.mark.parametrize("backend,dtype,angle_dtype,grad", _CASES)
@torch.no_grad()
def test_paddleocr_vision_rope(
    default_vllm_config, dist_init, tmp_path, backend, dtype, angle_dtype, grad
):
    """Check Q/K at the attention boundary and preserve V across packed images."""
    device = current_platform.device_type
    PaddleOCRVLConfig(
        architectures=["PaddleOCRVLForConditionalGeneration"]
    ).save_pretrained(tmp_path)
    default_vllm_config.model_config = ModelConfig(
        model=str(tmp_path),
        mm_encoder_attn_backend=backend,
        skip_tokenizer_init=True,
    )
    torch.manual_seed(831)
    config = SiglipVisionConfig(
        hidden_size=1152,
        num_attention_heads=16,
        num_hidden_layers=2,
        intermediate_size=64,
    )
    with torch.device(device), set_default_torch_dtype(dtype):
        encoder = SiglipEncoder(config)
    assert encoder.attn_backend == backend
    encoder.rotary_pos_emb.to(dtype=angle_dtype)
    for param in encoder.parameters():
        param.uniform_(-0.03, 0.03)
    for module in encoder.modules():
        if getattr(module, "quant_method", None) is not None:
            module.quant_method.process_weights_after_loading(module)

    tables, projected, rotated = [], [], []

    def save_table(module, args, kwargs):
        tables.append((kwargs["rope_positions"], kwargs["rope_cos_sin"]))

    def save_projection(module, args, output):
        projected.append(output[0].clone().view(1, -1, 3, 16, 72))

    stop_at_attention = backend == AttentionBackendEnum.FLASHINFER

    class AtAttention(Exception):
        pass

    def save_inputs(module, args, kwargs):
        assert module.attn_backend == encoder.attn_backend
        rotated.append((kwargs["query"], kwargs["key"], kwargs["value"]))
        if stop_at_attention:
            raise AtAttention

    for layer in encoder.layers:
        layer.self_attn.register_forward_pre_hook(save_table, with_kwargs=True)
        layer.self_attn.qkv_proj.register_forward_hook(save_projection)
        layer.self_attn.attn.register_forward_pre_hook(save_inputs, with_kwargs=True)

    grids = [(1, 2, 4), (1, 4, 2)]
    hidden = torch.randn(1, 16, 1152, device=device, dtype=dtype)
    offsets = torch.tensor([0, 8, 16], device="cpu", dtype=torch.int32)
    # Check RoPE before invoking kernels with backend-specific metadata contracts.
    if stop_at_attention:
        with pytest.raises(AtAttention):
            encoder(hidden, offsets, grids)
        assert len(rotated) == 1
    else:
        with torch.set_grad_enabled(grad):
            encoder(hidden, offsets, grids)
        assert len(rotated) == len(encoder.layers)
        assert all(a is b for a, b in zip(*tables, strict=True))
    coords = [(i, j) for _, h, w in grids for i in range(h) for j in range(w)]
    angles = encoder.rotary_pos_emb(4)[torch.tensor(coords, device=device)].flatten(1)
    assert len(tables) == len(projected) == len(rotated)
    packed = current_platform.is_cuda() and not stop_at_attention and not grad
    positions, table = tables[0]
    if packed:
        assert torch.equal(positions, torch.arange(16, device=device))
        assert table.dtype == torch.float32
        assert torch.equal(table, torch.cat((angles.cos(), angles.sin()), -1).float())
    else:
        assert positions is table is None
    for layer, before, (q, k, v) in zip(
        encoder.layers[: len(rotated)], projected, rotated, strict=True
    ):
        q0, k0, v0 = before.unbind(2)
        assert torch.equal(v.view(torch.int16), v0.view(torch.int16))
        x = torch.cat((q0, k0))
        ref = layer.self_attn.apply_rotary_emb(x, angles.cos(), angles.sin())
        actual = torch.cat((q, k))
        if not packed:
            assert torch.equal(actual, ref)
            continue
        assert q.stride(1) == k.stride(1) == v.stride(1) == 3 * 1152
        # Account for FP32 FMA before casting back to the input dtype.
        if dtype == torch.float32:
            torch.testing.assert_close(actual, ref, atol=2e-7, rtol=2e-7)
            continue
        a, b = x.float().abs().chunk(2, dim=-1)
        scale = torch.maximum(torch.maximum(a, b).repeat(1, 1, 1, 2), ref.float().abs())
        info = torch.finfo(dtype)
        limit = (
            torch.exp2(torch.floor(torch.log2(scale.clamp_min(info.tiny)))) * info.eps
        )
        diff = actual.float() - ref.float()
        assert (diff.abs() <= limit).all()
        assert diff.norm() <= 5e-4 * ref.float().norm()
