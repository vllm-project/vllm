# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer GQA builder: NVFP4 decode routes to XQA on SM120 and FA2 on SM121."""

import pytest

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("FlashInfer backend requires a CUDA platform.", allow_module_level=True)

import torch

from tests.v1.attention.utils import create_vllm_config
from vllm.config import set_current_vllm_config
from vllm.v1.attention.backends import flashinfer as flashinfer_backend
from vllm.v1.attention.backends.flashinfer import (
    FlashInferMetadataBuilder,
    NVFP4AttentionSpec,
)
from vllm.v1.attention.backends.utils import PerLayerParameters
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode


@pytest.mark.parametrize(
    ("capability", "cache_dtype", "expect_xqa"),
    [
        (120, "nvfp4", True),
        (121, "nvfp4", False),
        (121, "fp8", True),
    ],
)
def test_nvfp4_decode_prefers_fa2_on_sm121(
    monkeypatch, capability: int, cache_dtype: str, expect_xqa: bool
):
    """SM120 routes NVFP4 KV decode to XQA, whereas SM121 (GB10) routes NVFP4
    KV decode to FA2 while keeping XQA for non-NVFP4 dtypes such as FP8."""
    vllm_config = create_vllm_config(max_model_len=1024, max_num_seqs=8)
    vllm_config.cache_config.cache_dtype = cache_dtype

    monkeypatch.setattr(
        flashinfer_backend.current_platform,
        "is_device_capability",
        lambda cap: cap == capability,
    )
    monkeypatch.setattr(
        flashinfer_backend.current_platform,
        "is_device_capability_family",
        lambda fam: fam == (capability // 10) * 10,
    )
    monkeypatch.setattr(
        flashinfer_backend, "can_use_trtllm_attention", lambda *args, **kwargs: True
    )
    monkeypatch.setattr(
        flashinfer_backend, "use_trtllm_attention", lambda *args, **kwargs: True
    )
    monkeypatch.setattr(
        flashinfer_backend,
        "get_per_layer_parameters",
        lambda *args, **kwargs: {
            "layer.0": PerLayerParameters(
                window_left=-1, logits_soft_cap=None, sm_scale=0.1, has_sinks=False
            )
        },
    )

    num_kv_heads = vllm_config.model_config.get_num_kv_heads(
        vllm_config.parallel_config
    )
    head_size = vllm_config.model_config.get_head_size()
    if cache_dtype == "nvfp4":
        kv_cache_spec = NVFP4AttentionSpec(
            block_size=64,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.NVFP4,
        )
    else:
        kv_cache_spec = AttentionSpec(
            block_size=64,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.float8_e4m3fn,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        )

    device = torch.device("cuda")
    with set_current_vllm_config(vllm_config):
        builder = FlashInferMetadataBuilder(
            kv_cache_spec, ["layer.0"], vllm_config, device
        )

    assert builder.use_trtllm_decode_attention is expect_xqa
    assert builder.use_xqa is expect_xqa
