# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for GatedDeltaNet 8-bit int8 SSM state compaction (`--mamba-ssm-cache-dtype int8`)."""

import pytest
import torch

from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.mamba_utils import _mamba2_ssm_scale_pages


def test_gdn_int8_state_dtype_shape_and_scale_copy_page():
    dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        torch.bfloat16, "auto", "int8", use_replayssm=False
    )
    assert dtypes == (torch.bfloat16, torch.int8, torch.float32)

    shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
        tp_world_size=1,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        mamba_ssm_cache_dtype="int8",
    )
    assert len(shapes) == len(dtypes) == 3
    assert shapes[1] == (32, 128, 128)
    assert shapes[2] == (32, 128)

    spec = MambaSpec(
        shapes=shapes,
        dtypes=dtypes,
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    assert _mamba2_ssm_scale_pages(spec) == 1

    # Exact standalone GDN state compaction vs FP32: 512 / 132 = 128/33 = 3.8788x
    fp32_bytes = 32 * 128 * 128 * 4
    q8_bytes = 32 * 128 * 128 * 1 + 32 * 128 * 4
    assert fp32_bytes == 2_097_152
    assert q8_bytes == 540_672
    assert abs((fp32_bytes / q8_bytes) - (128.0 / 33.0)) < 1e-9


def test_gdn_int8_rejects_replayssm_and_fp8():
    with pytest.raises(ValueError, match="ReplaySSM"):
        MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            torch.bfloat16, "auto", "int8", use_replayssm=True
        )
    with pytest.raises(ValueError, match="int8"):
        MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            torch.bfloat16, "auto", "fp8", use_replayssm=False
        )


def _config(arch="Qwen3_5MoeForConditionalGeneration", dtype="int8",
            replay=False, algorithm=None, backend="TRITON", prefill="TRITON"):
    from types import SimpleNamespace as NS
    from vllm.config.mamba import MambaBackendEnum

    return NS(
        model_config=NS(architecture=arch, dtype=torch.bfloat16),
        cache_config=NS(mamba_ssm_cache_dtype=dtype, use_replayssm=replay),
        mamba_config=NS(backend=MambaBackendEnum[backend],
                        prefill_backend=MambaBackendEnum[prefill],
                        ssu_algorithm=algorithm, enable_stochastic_rounding=False),
        speculative_config=None, additional_config={},
    )


@pytest.mark.parametrize("arch", [
    "Qwen3_5MoeForConditionalGeneration", "Qwen3_5ForConditionalGeneration",
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM", "Qwen3NextForCausalLM",
])
def test_vllm_gdn_int8(arch):
    from vllm.config.vllm import VllmConfig
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        _resolve_gdn_prefill_backend,
    )

    for algo in (None, "auto"):
        cfg = _config(arch=arch, algorithm=algo)
        assert VllmConfig.validate_mamba_ssm_cache_dtype(cfg) is cfg
        assert _resolve_gdn_prefill_backend(cfg) == ("auto", "triton")


@pytest.mark.parametrize("options,reason", [
    ({"dtype": "fp8"}, "int8 only"),
    ({"replay": True}, "ReplaySSM"),
    ({"algorithm": "vertical"}, "automatic SSU"),
    ({"backend": "FLASHINFER"}, "Triton"),
    ({"prefill": "FLASHINFER"}, "Triton"),
    ({"arch": "Mamba2ForCausalLM"}, "triton Mamba decode"),
    ({"arch": "KimiLinearForCausalLM"}, "triton Mamba decode"),
    ({"arch": "Qwen3_5MoeMTP"}, "triton Mamba decode"),
])
def test_vllm_rejects_unsupported_state(options, reason):
    from vllm.config.vllm import VllmConfig

    with pytest.raises(ValueError, match=reason):
        VllmConfig.validate_mamba_ssm_cache_dtype(_config(**options))


def test_gdn_requires_bf16_and_preserves_mamba2_replay():
    from vllm.config.vllm import VllmConfig

    cfg = _config()
    cfg.model_config.dtype = torch.float16
    with pytest.raises(ValueError, match="BF16"):
        VllmConfig.validate_mamba_ssm_cache_dtype(cfg)
    cfg = _config("Mamba2ForCausalLM", backend="FLASHINFER", replay=True)
    assert VllmConfig.validate_mamba_ssm_cache_dtype(cfg) is cfg


def test_gdn_named_page_and_prefix_copy():
    from vllm.model_executor.layers.mamba.mamba_utils import (
        create_conv_temporal_state_spec, get_conv_copy_spec, get_temporal_copy_spec,
    )
    from vllm.v1.worker.mamba_utils import _get_mamba_gpu_state_copy_funcs

    kind = MambaAttentionBackendEnum.GDN_ATTN
    spec = MambaSpec(block_size=320, mamba_type=kind,
                     shapes=((3, 8192), (32, 128, 128), (32, 128)),
                     dtypes=(torch.bfloat16, torch.int8, torch.float32))
    spec = create_conv_temporal_state_spec(
        spec, {"q": 2048, "k": 2048, "v": 4096}, dim_first=False
    )
    assert spec.page_size_bytes == 589824
    assert tuple(spec.components) == ("conv", "temporal", "scale")
    pages = torch.zeros(3, 1, 1, spec.page_size_bytes + 64, dtype=torch.int8)
    states = spec.split_states(pages[..., :spec.page_size_bytes])
    assert tuple(s.dtype for s in states) == spec.dtypes
    assert tuple(tuple(s.shape[1:]) for s in states) == spec.shapes
    assert [s.data_ptr() - pages.data_ptr() for s in states] == [0, 49152, 573440]
    states[2][1].fill_(1)
    assert not states[2][0].any() and not states[1].any()
    funcs = _get_mamba_gpu_state_copy_funcs(
        spec, object(), {kind: (get_conv_copy_spec, get_temporal_copy_spec)}
    )
    assert funcs == (get_conv_copy_spec, get_temporal_copy_spec, get_temporal_copy_spec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires guest GPU")
def test_gdn_first_decode_row_and_padding():
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        _gdn_decode_workspace, fused_sigmoid_gating_delta_rule_update,
        quantize_ssm_state, dequantize_ssm_state,
    )

    # Two real page IDs in reverse order plus a CUDA graph padding row.
    state = torch.zeros((3, 1, 128, 128), device="cuda", dtype=torch.int8)
    scale = torch.zeros((3, 1, 128), device="cuda", dtype=torch.float32)
    ids = torch.tensor([2, 1, 0], dtype=torch.int32, device="cuda")
    work, local = _gdn_decode_workspace(state, scale, ids)
    assert local.tolist() == [1, 2, 0]
    q = torch.ones((1, 3, 1, 128), device="cuda", dtype=torch.bfloat16)
    value = q.clone()
    value[:, 1] *= 2
    bias = torch.zeros(1, device="cuda")
    gate = torch.zeros((3, 1), dtype=q.dtype, device="cuda")
    out, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=bias, a=gate, b=gate, dt_bias=bias, q=q, k=q, v=value,
        initial_state=work, inplace_final_state=True, ssm_state_indices=local,
        cu_seqlens=torch.tensor([0, 1, 2, 2], device="cuda", dtype=torch.int32),
        use_qk_l2norm_in_kernel=True,
    )
    quantize_ssm_state(work[1:], state, scale, ids)
    actual = dequantize_ssm_state(state, scale, ids, ids > 0)
    assert (out[0, :2] > 0).all() and (actual[1] > actual[0]).all()
    torch.testing.assert_close(actual[:2], work[1:3], rtol=1e-5, atol=1e-6)
    assert not scale[0].any() and not state[0].any()
