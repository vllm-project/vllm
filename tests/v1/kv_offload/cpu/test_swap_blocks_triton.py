# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit test for the Triton `swap_blocks_batch` fast-path kernel."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.kv_offload.cpu.platforms import cuda as cuda_module
from vllm.v1.kv_offload.cpu.platforms.cuda import swap_blocks_batch


def _addrs(buffers: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor([b.data_ptr() for b in buffers], dtype=torch.int64)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton swap fast path requires CUDA"
)
def test_triton_swap_copies_source_bytes():
    # 8-byte-aligned, sub-threshold sizes covering 8 KiB chunk boundaries and
    # odd tail-mask lengths, with enough descriptors to take the Triton path.
    sizes = [8, 4096, 8192, 8200, 16384, 4088] * 8
    src = [torch.randint(256, (s,), dtype=torch.uint8, device="cuda") for s in sizes]
    dst = [torch.zeros_like(s) for s in src]
    sizes_t = torch.tensor(sizes, dtype=torch.int64)

    swap_blocks_batch(_addrs(src), _addrs(dst), sizes_t.clone(), bytes_per_chunk=8192)
    torch.accelerator.synchronize()

    for s, t in zip(src, dst):
        assert torch.equal(t, s)  # kernel copied the source bytes verbatim


@pytest.mark.parametrize(
    ("multi_processor_count", "max_threads_per_sm"),
    [(7, 768), (11, 1280), (110, 1536), (152, 2048)],
)
def test_resolve_num_sms_uses_device_budget(
    monkeypatch, multi_processor_count, max_threads_per_sm
):
    class _Props:
        pass

    props = _Props()
    props.multi_processor_count = multi_processor_count
    props.max_threads_per_multi_processor = max_threads_per_sm

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: props)
    cuda_module._resolve_num_sms.cache_clear()
    blocks_per_sm = max(1, max_threads_per_sm // (32 * cuda_module.NUM_WARPS))
    expected = max(
        1,
        int(cuda_module.OCCUPANCY_FRACTION * multi_processor_count * blocks_per_sm),
    )
    assert cuda_module._resolve_num_sms(0) == expected
    cuda_module._resolve_num_sms.cache_clear()


def test_occupancy_fraction_override(monkeypatch):
    """Transfer-bound deployments can raise the grid's SM occupancy budget."""

    class _Props:
        multi_processor_count = 48
        max_threads_per_multi_processor = 1536

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: _Props())
    blocks_per_sm = 1536 // (32 * cuda_module.NUM_WARPS)

    monkeypatch.setattr(cuda_module, "OCCUPANCY_FRACTION", 0.3)
    cuda_module._resolve_num_sms.cache_clear()
    assert cuda_module._resolve_num_sms(0) == int(0.3 * 48 * blocks_per_sm)

    # More than the device's resident block slots is capped at one full pass.
    monkeypatch.setattr(cuda_module, "OCCUPANCY_FRACTION", 2.0)
    cuda_module._resolve_num_sms.cache_clear()
    assert cuda_module._resolve_num_sms(0) == 48 * blocks_per_sm

    cuda_module._resolve_num_sms.cache_clear()
