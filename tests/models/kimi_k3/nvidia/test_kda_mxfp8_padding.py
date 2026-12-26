# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.models.kimi_k3.nvidia.kda import _KimiGDNMergedColumnParallelLinear
from vllm.utils.torch_utils import set_default_torch_dtype


def test_kda_mxfp8_expansion_keeps_alignment_rows_zero(dist_init):
    kernel = KernelConfig(linear_backend_per_quant={"mxfp8": "emulation"})
    config = VllmConfig(kernel_config=kernel)
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = _KimiGDNMergedColumnParallelLinear(
            64,
            [8, 4],
            replicated_shard_id=1,
            tp_size=1,
            padding_size=4,
            bias=False,
            quant_config=ModelOptMxFp8Config(True, None, []),
            prefix="model.layers.1.self_attn.in_proj_qkvgfab",
        )
        # E8M0 code 255 is NaN. Only live rows have checkpoint scales.
        scales = layer.weight_scale
        scales.data.fill_(255)
        for shard, n in enumerate((8, 4)):
            weight = torch.ones(n, 64).to(torch.float8_e4m3fn)
            scale = torch.full((n, 2), 127 + shard, dtype=torch.uint8)
            layer.weight.weight_loader(layer.weight, weight, shard)
            scales.weight_loader(scales, scale, shard)

        layer.quant_method.process_weights_after_loading(layer)
        expected = torch.zeros(16, 64)
        expected[:8] = 1
        expected[8:12] = 2
        torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)
