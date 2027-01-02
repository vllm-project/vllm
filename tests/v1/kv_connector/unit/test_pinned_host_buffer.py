# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PinnedHostBuffer and copy_kv_blocks_on_device (NixlConnector pin_host_buffer)."""

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector import utils
from vllm.distributed.kv_transfer.kv_connector.utils import (
    PinnedHostBuffer,
    copy_kv_blocks_on_device,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_pinned_host_buffer_is_pinned_and_aliases_its_device_view():
    buf = PinnedHostBuffer((3, 5, 7), torch.bfloat16)
    try:
        assert buf.host is not None and buf.device_view is not None
        assert buf.host.shape == (3, 5, 7) and buf.host.dtype == torch.bfloat16
        assert buf.host.is_pinned()
        assert buf.device_view.is_cuda
        assert torch.count_nonzero(buf.host) == 0
        buf.device_view.fill_(2.0)
        torch.accelerator.synchronize()
        assert torch.all(buf.host == 2.0)
        buf.host[1].fill_(5.0)
        assert torch.all(buf.device_view[1] == 5.0)
    finally:
        buf.release()
    assert buf.host is None and buf.device_view is None
    buf.release()  # idempotent


def test_pinned_host_buffer_unpins_when_view_creation_fails(monkeypatch):
    """A failure after pinning, such as creating the UVA view, unpins the buffer."""
    unpinned: list[int] = []
    real_unpin = utils.unpin_tensor

    def spy_unpin(tensor: torch.Tensor) -> None:
        unpinned.append(tensor.data_ptr())
        real_unpin(tensor)  # raises if the range was not registered

    def fail_view(tensor: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("cudaHostGetDevicePointer failed")

    monkeypatch.setattr(utils, "unpin_tensor", spy_unpin)
    monkeypatch.setattr(utils, "get_accelerator_view_from_cpu_tensor", fail_view)
    with pytest.raises(RuntimeError, match="cudaHostGetDevicePointer failed"):
        PinnedHostBuffer((4, 1024), torch.float32)
    assert len(unpinned) == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.uint8])
@pytest.mark.parametrize("permuted", [False, True])
def test_copy_kv_blocks_on_device_round_trip(dtype: torch.dtype, permuted: bool):
    num_blocks, block_shape = 40, (2, 16, 4, 32)
    layers = ["layer0", "layer1"]
    generator = torch.Generator(device="cuda").manual_seed(0)

    def random_cache() -> torch.Tensor:
        shape = (num_blocks, *block_shape)
        if dtype == torch.uint8:
            return torch.randint(
                0, 256, shape, dtype=dtype, device="cuda", generator=generator
            )
        return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

    device_kv = {name: random_cache() for name in layers}
    pinned = {
        name: PinnedHostBuffer((num_blocks, *block_shape), dtype) for name in layers
    }
    try:
        host_kv: dict[str, torch.Tensor] = {}
        for name, buf in pinned.items():
            assert buf.device_view is not None
            host_kv[name] = buf.device_view
        if permuted:  # non-contiguous views; the block dim stays first
            order = (0, 2, 1, 3, 4)
            device_kv = {name: t.permute(order) for name, t in device_kv.items()}
            host_kv = {name: t.permute(order) for name, t in host_kv.items()}
        src, dst = [7, 3, 31, 0, 12], [1, 39, 5, 20, 8]

        copy_kv_blocks_on_device(device_kv, host_kv, src, dst)
        torch.accelerator.synchronize()
        untouched = sorted(set(range(num_blocks)) - set(dst))
        for name in layers:
            assert torch.equal(host_kv[name][dst], device_kv[name][src])
            assert torch.count_nonzero(host_kv[name][untouched]) == 0

        restored = {name: torch.zeros_like(t) for name, t in device_kv.items()}
        copy_kv_blocks_on_device(host_kv, restored, dst, src)
        torch.accelerator.synchronize()
        for name in layers:
            assert torch.equal(restored[name][src], device_kv[name][src])
    finally:
        host_kv = {}
        for buf in pinned.values():
            buf.release()


def test_copy_kv_blocks_on_device_is_stream_ordered():
    """No host sync is needed between a kernel that writes the source and the copy."""
    src = torch.zeros(8, 4096, device="cuda")
    buf = PinnedHostBuffer((8, 4096), torch.float32)
    try:
        assert buf.host is not None and buf.device_view is not None
        torch.cuda._sleep(50_000_000)  # keep the stream busy before the write
        src.fill_(3.0)
        copy_kv_blocks_on_device(
            {"layer0": src}, {"layer0": buf.device_view}, list(range(8)), list(range(8))
        )
        torch.accelerator.synchronize()
        assert torch.all(buf.host == 3.0)
    finally:
        buf.release()
