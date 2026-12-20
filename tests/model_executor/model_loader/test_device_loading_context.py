# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from torch import nn

from vllm.model_executor.model_loader.utils import device_loading_context
from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_pin_memory_available

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not is_pin_memory_available(),
    reason="needs pinned memory on CUDA/ROCm",
)


def _active_pinned_bytes() -> int:
    return torch.cuda.host_memory_stats().get("active_bytes.current", 0)


def test_cpu_params_come_back_pinned_at_their_exact_size():
    # A CPU-offloaded weight of 33 MiB. torch's caching host allocator would
    # pin 64 MiB for it, for as long as the model lives.
    module = nn.Module()
    module.weight = nn.Parameter(
        torch.arange(33 << 19, dtype=torch.float32).to(torch.bfloat16),
        requires_grad=False,
    )
    expected = module.weight.detach().clone()
    before = _active_pinned_bytes()

    with device_loading_context(module, torch.device(current_platform.device_type)):
        assert module.weight.device.type != "cpu"

    assert _active_pinned_bytes() == before
    assert module.weight.device.type == "cpu"
    assert module.weight.is_pinned()
    torch.testing.assert_close(module.weight, expected)


def test_replaced_uva_params_are_reoffloaded_at_their_exact_size():
    # process_weights_after_loading can replace a UVA-offloaded weight with a
    # new device tensor; its 33 MiB re-offload must not pin 64 MiB either.
    device = torch.device(current_platform.device_type)
    module = nn.Module()
    module.weight = nn.Parameter(torch.empty(0, device=device), requires_grad=False)
    module.weight._vllm_is_uva_offloaded = True
    replacement = torch.arange(33 << 19, device=device).to(torch.bfloat16)
    before = _active_pinned_bytes()

    with device_loading_context(module, device):
        module.weight = nn.Parameter(replacement.clone(), requires_grad=False)

    assert _active_pinned_bytes() == before
    assert module.weight._vllm_is_uva_offloaded
    pinned_bytes = module.weight.untyped_storage().nbytes()
    assert pinned_bytes == replacement.nbytes
    torch.testing.assert_close(module.weight, replacement, rtol=0, atol=0)
