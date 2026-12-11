# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import Qwen3NextConfig

from tests.utils import init_test_distributed_environment
from tests.v1.attention.utils import create_vllm_config
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers import utils as layer_utils
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import is_flashinfer_auto_bf16_gemm_supported
from vllm.utils.network_utils import get_open_port


def _gdn_layer(
    linear_backend: str, monkeypatch: pytest.MonkeyPatch, overlap_ba_proj: bool
) -> QwenGatedDeltaNetAttention:
    if linear_backend == "flashinfer":
        if not is_flashinfer_auto_bf16_gemm_supported():
            pytest.skip("FlashInfer BF16 auto backend is not supported here")
        monkeypatch.setattr(
            layer_utils, "load_flashinfer_bf16_tuning_for_current_model", lambda: True
        )
    vllm_config = create_vllm_config(dtype="bfloat16")
    vllm_config.kernel_config.linear_backend = linear_backend
    with set_current_vllm_config(vllm_config):
        init_test_distributed_environment(1, 1, 0, str(get_open_port()))
        return QwenGatedDeltaNetAttention(
            Qwen3NextConfig(
                hidden_size=64,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
            ),
            vllm_config,
            prefix="model.layers.0.linear_attn",
            overlap_ba_proj=overlap_ba_proj,
        )


def _on_default_gemm(method: object) -> bool:
    """cuda_unquantized_gemm, prepared (skinny GEMM plan) as with the default
    linear backend."""
    assert isinstance(method, UnquantizedLinearMethod)
    return (
        method._gemm_impl is layer_utils.cuda_unquantized_gemm
        and not method.uses_flashinfer_bf16_dispatch
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA-only overlap")
@pytest.mark.parametrize("linear_backend", ["auto", "flashinfer"])
def test_ba_proj_overlaps_on_aux_stream(
    linear_backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GEMM dispatch change must not silently disable the ba overlap. Under
    --linear-backend=flashinfer ba takes the default GEMM path, while the other
    BF16 GEMMs (out_proj here) keep the FlashInfer BF16 dispatch."""
    layer = _gdn_layer(linear_backend, monkeypatch, overlap_ba_proj=True)
    assert layer._ba_stream is not None
    assert _on_default_gemm(layer.in_proj_ba.quant_method)
    out_proj = layer.out_proj.quant_method
    assert isinstance(out_proj, UnquantizedLinearMethod)
    assert out_proj.uses_flashinfer_bf16_dispatch is (linear_backend == "flashinfer")


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA-only dispatch")
@pytest.mark.parametrize("linear_backend", ["auto", "flashinfer"])
@pytest.mark.parametrize("overlap_ba_proj", [True, False])
def test_qkvz_proj_takes_the_default_gemm_path(
    linear_backend: str, overlap_ba_proj: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """in_proj_qkvz keeps the default GEMM path and its skinny GEMM preparation
    under every linear backend, with or without the ba overlap."""
    layer = _gdn_layer(linear_backend, monkeypatch, overlap_ba_proj)
    assert _on_default_gemm(layer.in_proj_qkvz.quant_method)
