# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch


def _worker(rank, init_method):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.distributed.parallel_state import set_custom_all_reduce
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization import get_quantization_config

    torch.accelerator.set_device_index(rank)
    set_custom_all_reduce(False)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(2, rank, init_method, rank)
        initialize_model_parallel(2)
        try:
            config = get_quantization_config("fractional_q4").from_config({})
            for k in (2048, 9984):
                with torch.device("cuda"):
                    layer = RowParallelLinear(
                        2 * k,
                        128,
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=config,
                        return_bias=False,
                    )
                    x = torch.zeros((3, k), dtype=torch.bfloat16)
                    # Cross-rank peak of 127 rounds the other rank's 0.375 to zero.
                    x[rank, 0] = 127
                    x[1 - rank, -1] = 0.375
                    x[rank, -1] = -3
                    layer.weight_packed.fill_(0xA2)
                    layer.weight_scale.fill_(0.5)
                    layer.weight_offset.fill_(-1.5)
                layer.quant_method.process_weights_after_loading(layer)
                actual = layer(x)
                expected = torch.zeros_like(actual)
                expected[:2] = (127 * 0.5 - 3 * 8.5) * 0.5
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not torch.version.hip or torch.accelerator.device_count() < 2,
    reason="requires two ROCm devices",
)
def test_shared_peak_and_final_group(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=2)


@pytest.mark.skipif(
    not torch.version.hip or torch.accelerator.device_count() < 2,
    reason="requires two ROCm devices",
)
def test_rdna4_launchers_are_per_device():
    pytest.importorskip("flydsl")
    if not all(
        torch.cuda.get_device_properties(i).gcnArchName.startswith("gfx1201")
        for i in range(2)
    ):
        pytest.skip("requires two gfx1201 GPUs")
    from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna4.act_quant import (
        _build_act_quant,
        act_quant,
    )

    runners = []
    for i in (0, 1):
        with torch.accelerator.device_index(i):
            device = torch.device("cuda", i)
            x = torch.full((2, 4096), 127.0, device=device, dtype=torch.bfloat16)
            q, _, _ = act_quant(x)
            torch.testing.assert_close(q, torch.full_like(q, 127))
            runners.append(_build_act_quant(device, 4096))
    assert runners[0] is not runners[1]
