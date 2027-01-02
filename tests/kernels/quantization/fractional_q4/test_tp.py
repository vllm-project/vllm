# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.kernels.quantization.fractional_q4.utils import ARCH, requires_rdna
from vllm.model_executor.kernels.linear.fractional_q4.amd import dispatch

pytestmark = requires_rdna


@pytest.fixture(scope="module", autouse=True)
def same_arch_devices():
    if torch.accelerator.device_count() < 2:
        pytest.skip("requires two RDNA devices")
    other = torch.cuda.get_device_properties(1)
    if dispatch.resolve_arch(other.gcnArchName) != ARCH:
        pytest.skip("requires two GPUs of the same supported architecture")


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


def test_shared_peak_and_final_group(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=2)


def test_w4a8_device_switch():
    """Exercise packing, quantization and GEMM on two same-arch devices."""
    from vllm.model_executor.kernels.linear.fractional_q4.amd.types import (
        Layout,
        Operation,
    )

    devices = [torch.cuda.get_device_properties(i) for i in range(2)]
    # Use the same specialization on both devices, then hit the first cache
    # again. FlyDSL module handles are valid only on the GPU that loaded them.
    m, n, k = 5, 6656, 4096
    for i in (0, 1, 0):
        with torch.accelerator.device_index(i), torch.device("cuda"):
            x = torch.zeros((m, k), dtype=torch.bfloat16)
            x[:, 0] = 127
            x[:, -1] = -3
            packed = torch.full((n, k // 2), 0xA2, dtype=torch.uint8)
            scale = (i + 1) * 0.5
            scales = torch.full((n, k // 256), scale, dtype=torch.float16)
            offsets = torch.full_like(scales, -1.5)
            weights = dispatch.prepare(Layout.RDNA, packed, scales, offsets)
            actual = dispatch.linear(
                x,
                *weights,
                arch=ARCH,
                bits=8,
                peak=None,
                num_cu=devices[i].multi_processor_count,
                tp_size=1,
                operation=Operation.LINEAR.value,
                layout_name=Layout.RDNA.value,
            )
            expected = torch.full_like(actual, (127 * 0.5 - 3 * 8.5) * scale)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
