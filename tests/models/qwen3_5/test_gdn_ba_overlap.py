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


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA-only overlap")
@pytest.mark.parametrize("linear_backend", ["auto", "flashinfer"])
def test_ba_proj_overlaps_on_aux_stream(
    linear_backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GEMM dispatch change must not silently disable the ba overlap. Under
    --linear-backend=flashinfer ba takes the default GEMM path and qkvz keeps
    the FlashInfer BF16 dispatch."""
    unified = linear_backend == "flashinfer"
    if unified:
        if not is_flashinfer_auto_bf16_gemm_supported():
            pytest.skip("FlashInfer BF16 auto backend is not supported here")
        monkeypatch.setattr(
            layer_utils, "load_flashinfer_bf16_tuning_for_current_model", lambda: True
        )
    vllm_config = create_vllm_config(dtype="bfloat16")
    vllm_config.kernel_config.linear_backend = linear_backend
    with set_current_vllm_config(vllm_config):
        init_test_distributed_environment(1, 1, 0, str(get_open_port()))
        layer = QwenGatedDeltaNetAttention(
            Qwen3NextConfig(
                hidden_size=64,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
            ),
            vllm_config,
            prefix="model.layers.0.linear_attn",
            overlap_ba_proj=True,
        )
    assert layer._ba_stream is not None
    ba, qkvz = layer.in_proj_ba.quant_method, layer.in_proj_qkvz.quant_method
    assert isinstance(ba, UnquantizedLinearMethod)
    assert isinstance(qkvz, UnquantizedLinearMethod)
    assert ba._gemm_impl is layer_utils.cuda_unquantized_gemm
    assert not ba.uses_flashinfer_bf16_dispatch
    assert qkvz.uses_flashinfer_bf16_dispatch is unified
    assert (qkvz._gemm_impl is not layer_utils.cuda_unquantized_gemm) is unified
