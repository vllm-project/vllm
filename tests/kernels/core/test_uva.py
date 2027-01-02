# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import array
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.token_buffer import TokenBuffer
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

DEVICE_TYPE = current_platform.device_type
DEVICES = [
    f"{DEVICE_TYPE}:{i}"
    for i in range(1 if torch.accelerator.device_count() == 1 else 2)
]


@pytest.fixture(autouse=True)
def _reset_uva_pool_registry():
    """Keep completion-registry tests independent of their execution order."""
    token = buffer_utils._ACTIVE_POOL_REGISTRY.set(None)
    try:
        yield
    finally:
        buffer_utils._ACTIVE_POOL_REGISTRY.reset(token)


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("device", DEVICES)
def test_cpu_write(device):
    torch.set_default_device(device)
    # Initializes the device; otherwise torch.accelerator.synchronize() is a no-op,
    # as the UVA view's ops never trigger lazy init.
    torch.accelerator.set_device_index(device)
    cpu_tensor = torch.zeros(10, 10, device="cpu", pin_memory=True, dtype=torch.int32)
    gpu_view = current_platform.get_accelerator_view_from_cpu_tensor(cpu_tensor)
    assert gpu_view.device.type == DEVICE_TYPE

    assert gpu_view[0, 0] == 0
    assert gpu_view[2, 3] == 0
    assert gpu_view[4, 5] == 0

    cpu_tensor[0, 0] = 1
    cpu_tensor[2, 3] = 2
    cpu_tensor[4, 5] = -1

    gpu_view.mul_(2)
    torch.accelerator.synchronize(gpu_view.device)
    assert gpu_view[0, 0] == 2
    assert gpu_view[2, 3] == 4
    assert gpu_view[4, 5] == -2


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("device", DEVICES)
def test_gpu_write(device):
    torch.set_default_device(device)
    # Initializes the device; otherwise torch.accelerator.synchronize() is a no-op,
    # as the UVA view's ops never trigger lazy init.
    torch.accelerator.set_device_index(device)
    cpu_tensor = torch.zeros(10, 10, device="cpu", pin_memory=True, dtype=torch.int32)
    gpu_view = current_platform.get_accelerator_view_from_cpu_tensor(cpu_tensor)
    assert gpu_view.device.type == DEVICE_TYPE

    assert gpu_view[0, 0] == 0
    assert gpu_view[2, 3] == 0
    assert gpu_view[4, 5] == 0

    gpu_view[0, 0] = 1
    gpu_view[2, 3] = 2
    gpu_view[4, 5] = -1
    gpu_view.mul_(2)
    torch.accelerator.synchronize(gpu_view.device)

    assert cpu_tensor[0, 0] == 2
    assert cpu_tensor[2, 3] == 4
    assert cpu_tensor[4, 5] == -2


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("uva_target", [False, True])
def test_staged_write_uses_uva_contents(device, uva_target):
    """Both GPU and UVA targets read their contents from the UVA pool."""
    device = torch.device(device)
    # Earlier tests leave another device current; a GPU target needs its own.
    with torch.accelerator.device_index(device.index):
        staged = StagedWriteTensor(
            (3, 4096),
            dtype=torch.int32,
            device=device,
            max_concurrency=2,
            uva_instead_of_gpu=uva_target,
        )
        assert staged.write_contents is not None

        staged.stage_write(2, 3, [11, 12, 13])
        staged.apply_write()
        buffer_utils.record_uva_pool_step_completion()
        torch.accelerator.synchronize()
        staged.stage_write(1, 7, [21, 22])
        staged.apply_write()
        buffer_utils.record_uva_pool_step_completion()
        torch.accelerator.synchronize()
        staged.stage_write(0, 1020, range(1500))
        staged.apply_write()
        buffer_utils.record_uva_pool_step_completion()
        torch.accelerator.synchronize()

        assert staged.gpu[2, 3:6].tolist() == [11, 12, 13]
        assert staged.gpu[1, 7:9].tolist() == [21, 22]
        assert staged.gpu[0, 1020:2520].tolist() == list(range(1500))


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("uva_target", [False, True])
def test_staged_write_token_buffers(uva_target):
    """Token buffers are staged by reference, interleaved with list writes."""
    staged = StagedWriteTensor(
        (3, 4096),
        dtype=torch.int32,
        device=torch.device(f"{DEVICE_TYPE}:0"),
        uva_instead_of_gpu=uva_target,
    )
    staged.stage_write(0, 0, [7, 8])
    staged.stage_write(1, 5, TokenBuffer(range(3000)))
    staged.stage_write_elem(2, 9)
    staged.apply_write()
    torch.accelerator.synchronize()

    assert staged.gpu[0, :2].tolist() == [7, 8]
    assert staged.gpu[1, 5:3006].tolist() == list(range(3000)) + [0]
    assert staged.gpu[2, 0].item() == 9


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("input_type", ["list", "numpy", "tensor"])
@pytest.mark.parametrize("size", [(4,), (4, 3)])
def test_uva_pool_overwrites_exposed_prefix(input_type, size):
    """Both slots expose only current contents across growth and shorter reuse."""
    pool = buffer_utils.UvaBufferPool(size, torch.int32, max_concurrency=2)
    for buf in pool._uva_bufs:
        assert tuple(buf.cpu.shape) == size
        assert buf.cpu.is_pinned()
        assert torch.count_nonzero(buf.cpu).item() == 0
    lengths = [0, 0, 3, 3, 4, 4, 5, 3, 3, 5, 1024, 1024, 1025, 1025, 2, 2]
    for step, length in enumerate(lengths):
        if input_type == "list" and len(size) > 1 and length == 0:
            # An empty list has no trailing shape; preserve NumPy's rejection.
            with pytest.raises(ValueError, match="could not broadcast"):
                pool.copy_to_uva([])
            # The failed host write still advanced the ring selection before
            # NumPy rejected the shape. Finish that synthetic step so the next
            # iteration does not model a second write in the same step.
            buffer_utils.record_uva_pool_step_completion()
            continue
        shape = (length, *size[1:])
        expected = (
            torch.arange(int(np.prod(shape)), dtype=torch.int32, device="cpu").reshape(
                shape
            )
            - step
        )
        values = expected.tolist()
        if input_type == "numpy":
            values = expected.numpy()
        elif input_type == "tensor":
            values = expected
        before = list(pool._uva_bufs)
        slot = (pool._curr + 1) % pool.max_concurrency
        result = pool.copy_to_uva(values)
        assert tuple(result.shape) == shape
        assert pool._curr == slot
        assert pool._uva_bufs[1 - slot] is before[1 - slot]
        if length <= before[slot].cpu.shape[0]:
            assert pool._uva_bufs[slot] is before[slot]
        else:
            assert tuple(pool._uva_bufs[slot].cpu.shape) == (
                1 << (length - 1).bit_length(),
                *size[1:],
            )
        assert pool.size == size
        # Blocking read also retires GPU readers before the next slot reuse.
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        buffer_utils.record_uva_pool_step_completion()


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize("input_type", ["numpy", "tensor"])
def test_uva_pool_copy_to_gpu_preserves_shape_and_out(use_out, input_type):
    pool = buffer_utils.UvaBufferPool((2, 3), torch.int32, max_concurrency=2)
    for length in (2, 5, 3, 6):
        expected = torch.arange(length * 3, dtype=torch.int32, device="cpu").reshape(
            length, 3
        )
        values = expected.numpy() if input_type == "numpy" else expected
        out = (
            torch.empty(expected.shape, dtype=torch.int32, device=DEVICE_TYPE)
            if use_out
            else None
        )
        result = pool.copy_to_gpu(values, out=out)
        if use_out:
            assert result is out
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        buffer_utils.record_uva_pool_step_completion()


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="stalling the stream requires a CUDA-like platform",
)
@pytest.mark.parametrize("device", DEVICES)
def test_uva_pool_completion_waits_before_slot_reuse(device):
    """A slot's GPU readers must finish before the CPU recycles the slot."""
    device = torch.device(device)
    with torch.accelerator.device_index(device.index):
        pool = buffer_utils.UvaBufferPool(8, torch.int32, max_concurrency=2)
        first = np.full(8, 1, dtype=np.int32)
        second = np.full(8, 2, dtype=np.int32)
        third = np.full(8, 3, dtype=np.int32)

        uva = pool.copy_to_uva(first)
        torch.cuda._sleep(200_000_000)
        # Enqueue a GPU reader after the delay; recycling the ring slot must not
        # overwrite the host source before this read completes.
        snapshot = uva.clone()
        buffer_utils.record_uva_pool_step_completion()
        pool.copy_to_uva(second)
        pool.copy_to_uva(third)
        torch.accelerator.synchronize()

        torch.testing.assert_close(
            snapshot.cpu(), torch.full((8,), 1, dtype=torch.int32)
        )


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="stalling the stream requires a CUDA-like platform",
)
@pytest.mark.parametrize("device", DEVICES)
def test_uva_pool_protects_same_step_slot_reuse(device):
    """A pool remains safe when one step advances a ring more than once."""
    device = torch.device(device)
    with torch.accelerator.device_index(device.index):
        pool = buffer_utils.UvaBufferPool(8, torch.int32, max_concurrency=2)
        first = np.full(8, 1, dtype=np.int32)
        second = np.full(8, 2, dtype=np.int32)
        third = np.full(8, 3, dtype=np.int32)

        # Establish the previous engine step. Same-step tracking starts after
        # a completion generation has been published.
        pool.copy_to_uva(np.zeros(8, dtype=np.int32))
        buffer_utils.record_uva_pool_step_completion()
        torch.accelerator.synchronize()
        uva = pool.copy_to_uva(first)
        torch.cuda._sleep(200_000_000)
        snapshot = uva.clone()
        # These are all host writes from one engine step. The third write wraps
        # to the first slot before this step's completion is recorded.
        pool.copy_to_uva(second)
        pool.copy_to_uva(third)
        buffer_utils.record_uva_pool_step_completion()
        torch.accelerator.synchronize()

        torch.testing.assert_close(
            snapshot.cpu(), torch.full((8,), 1, dtype=torch.int32)
        )


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="host thread pool probe requires a CUDA-like platform",
)
@pytest.mark.parametrize("device", DEVICES)
def test_uva_pool_registry_survives_host_write_thread(device):
    """A pool keeps its completion registry across host worker threads."""
    device = torch.device(device)
    with torch.accelerator.device_index(device.index):
        pool = buffer_utils.UvaBufferPool(8, torch.int32, max_concurrency=2)
        first = np.full(8, 1, dtype=np.int32)
        second = np.full(8, 2, dtype=np.int32)
        third = np.full(8, 3, dtype=np.int32)
        stream = torch.accelerator.current_stream()

        uva = pool.copy_to_uva(first)
        torch.cuda._sleep(200_000_000)
        snapshot = uva.clone()
        buffer_utils.record_uva_pool_step_completion()

        def write_two_generations() -> None:
            pool.copy_to_uva(second)
            pool.copy_to_uva(third)
            # This intentionally runs without the runner decorator. The
            # single-worker fallback must recover the pool registry after the
            # ContextVar was not inherited by the host thread.
            buffer_utils.record_uva_pool_step_completion(stream)

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(write_two_generations).result()
        torch.accelerator.synchronize()

        torch.testing.assert_close(
            snapshot.cpu(), torch.full((8,), 1, dtype=torch.int32)
        )


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="stalling the stream requires a CUDA-like platform",
)
@pytest.mark.parametrize("device", DEVICES)
def test_uva_pool_protects_same_step_wrap_before_first_completion(device):
    """A pool protects a ring wrap even before the first step event exists."""
    device = torch.device(device)
    with torch.accelerator.device_index(device.index):
        pool = buffer_utils.UvaBufferPool(8, torch.int32, max_concurrency=2)
        first = np.full(8, 1, dtype=np.int32)
        second = np.full(8, 2, dtype=np.int32)
        third = np.full(8, 3, dtype=np.int32)

        uva = pool.copy_to_uva(first)
        torch.cuda._sleep(200_000_000)
        snapshot = uva.clone()
        # No completion has been published yet. The third write wraps to the
        # first slot and must use a new generation instead of overwriting it.
        pool.copy_to_uva(second)
        pool.copy_to_uva(third)
        buffer_utils.record_uva_pool_step_completion()
        torch.accelerator.synchronize()

        torch.testing.assert_close(
            snapshot.cpu(), torch.full((8,), 1, dtype=torch.int32)
        )


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="stalling the stream requires a CUDA-like platform",
)
@pytest.mark.parametrize("device", DEVICES)
def test_uva_backed_tensor_completion_tracks_read_only_steps(device):
    """A persistent UVA tensor refreshes its slot completion on read-only steps."""
    device = torch.device(device)
    with torch.accelerator.device_index(device.index):
        backed = buffer_utils.UvaBackedTensor(8, torch.int32)
        backed.np[:] = 1
        backed.copy_to_uva()
        buffer_utils.record_uva_pool_step_completion()

        torch.cuda._sleep(200_000_000)
        snapshot = backed.gpu.clone()
        # No new host write in this step; the completion must still advance so
        # the reader is retired before the slot is reused later.
        buffer_utils.record_uva_pool_step_completion()

        backed.np[:] = 2
        backed.copy_to_uva()
        backed.np[:] = 3
        backed.copy_to_uva()
        torch.accelerator.synchronize()

        torch.testing.assert_close(
            snapshot.cpu(), torch.full((8,), 1, dtype=torch.int32)
        )


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="stalling the stream requires a CUDA-like platform",
)
@pytest.mark.parametrize("device", DEVICES)
def test_staged_write_completion_waits_before_slot_reuse(device):
    """Staged-write UVA pools are retired before a later step reuses them."""
    device = torch.device(device)
    with torch.accelerator.device_index(device.index):
        warmup = StagedWriteTensor((1, 2), torch.int32, device, max_concurrency=2)
        warmup.stage_write_elem(0, 0)
        warmup.apply_write()
        torch.accelerator.synchronize()

        staged = StagedWriteTensor((3, 4), torch.int32, device, max_concurrency=2)
        torch.cuda._sleep(200_000_000)
        for row, value in ((0, 1), (1, 2), (2, 3)):
            staged.stage_write_elem(row, value)
            staged.apply_write()
            buffer_utils.record_uva_pool_step_completion()
        torch.accelerator.synchronize()

        out = staged.gpu.cpu()
        assert out[0, 0].item() == 1
        assert out[2, 0].item() == 3


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("uva_target", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32])
def test_staged_write_inflight(uva_target, dtype):
    """Preserve every generation until its consumer finishes before slot reuse."""
    device = torch.device(f"{DEVICE_TYPE}:0")
    with torch.accelerator.device_index(device.index):
        state = StagedWriteTensor(
            (4, 4096),
            dtype,
            device,
            max_concurrency=2,
            uva_instead_of_gpu=uva_target,
        )
        # Contents are staged in the UVA pool for both target kinds.
        assert state.write_contents is not None
        stream = torch.Stream(device=device)
        stream.wait_stream(torch.accelerator.current_stream())
        pending: list[tuple[torch.Event, torch.Tensor, torch.Tensor]] = []
        expected = torch.zeros((4, 4096), dtype=dtype, device="cpu")
        for step in range(24):
            if len(pending) == 2:
                event, snapshot, reference = pending.pop(0)
                event.synchronize()
                torch.testing.assert_close(snapshot.cpu(), reference, rtol=0, atol=0)
            # Growing and shrinking lengths exercise reallocation and reuse.
            length = [3, 17, 1500, 4090][step % 4]
            row = step % 3
            values = torch.arange(length, dtype=dtype, device="cpu") + step * 8192
            if dtype == torch.float32:
                values += 0.25
            expected[row, 2 : 2 + length] = values
            expected[3, 1:4] = step
            with stream:
                state.stage_write(row, 2, values.tolist())
                state.stage_write(3, 1, [step] * 3)
                state.apply_write()
                # A GPU consumer observes this generation before the next update.
                snapshot = state.gpu.clone()
                event = torch.Event()
                event.record(stream)
                buffer_utils.record_uva_pool_step_completion(stream)
            pending.append((event, snapshot, expected.clone()))
        for event, snapshot, reference in pending:
            event.synchronize()
            torch.testing.assert_close(snapshot.cpu(), reference, rtol=0, atol=0)


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("uva_target", [False, True])
def test_staged_write_input_types(uva_target):
    """Lists, other iterables, arrays and NumPy arrays of any dtype stage the same
    values, in any interleaving."""
    device = torch.device(f"{DEVICE_TYPE}:0")
    with torch.accelerator.device_index(device.index):
        state = StagedWriteTensor(
            (5, 8), torch.int32, device, uva_instead_of_gpu=uva_target
        )
        # Twice, to reuse the staging state and both pool slots.
        for b in (0, 100):
            state.stage_write(0, 1, [b + 1, b + 2, b + 3])
            state.stage_write(2, 0, np.arange(b + 6, b + 9, dtype=np.int64))
            state.stage_write(1, 2, range(b + 4, b + 6))
            # Non-contiguous int32 view.
            state.stage_write(3, 3, np.arange(b + 9, b + 13, dtype=np.int32)[::2])
            state.stage_write(3, 0, np.array([], dtype=np.int64))
            state.stage_write_elem(4, b + 14)
            state.stage_write(4, 1, array.array("i", [b + 15, b + 16]))
            state.stage_write(4, 3, [b + 17])
            state.apply_write()
            torch.accelerator.synchronize()
            buffer_utils.record_uva_pool_step_completion()

            assert state.gpu.tolist() == [
                [0, b + 1, b + 2, b + 3, 0, 0, 0, 0],
                [0, 0, b + 4, b + 5, 0, 0, 0, 0],
                [b + 6, b + 7, b + 8, 0, 0, 0, 0, 0],
                [0, 0, 0, b + 9, b + 11, 0, 0, 0],
                [b + 14, b + 15, b + 16, b + 17, 0, 0, 0, 0],
            ]


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="No accelerator.")
@pytest.mark.parametrize("fused", [False, True])
def test_staged_write_without_uva(monkeypatch, fused):
    """Without pinned memory, staged writes go through NonUvaBuffer copies."""
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    device = torch.device(f"{DEVICE_TYPE}:0")
    with torch.accelerator.device_index(device.index):
        # uva_instead_of_gpu falls back to a device-resident target.
        tables = [
            StagedWriteTensor((3, 2048), torch.int32, device, uva_instead_of_gpu=uva)
            for uva in (False, True)
        ]
        for t in tables:
            assert t.gpu.device.type == DEVICE_TYPE
            assert isinstance(t.write_contents._uva_bufs[0], buffer_utils.NonUvaBuffer)
        writer = buffer_utils.FusedStagedWriter(device, max_writes=8)
        ptrs = torch.tensor(
            [t.gpu.data_ptr() for t in tables], dtype=torch.uint64, device=device
        )
        strides = torch.tensor(
            [t.gpu.stride(0) for t in tables], dtype=torch.int64, device=device
        )
        expected = [torch.zeros((3, 2048), dtype=torch.int32) for _ in tables]
        # Rounds of varying size reuse and grow both pool slots.
        for step, length in enumerate([5, 2000, 3, 1500]):
            for i, t in enumerate(tables):
                base = step * 10000 + i * 5000
                values = np.arange(base, base + length, dtype=np.int64)
                t.stage_write(0, 1, values.tolist())
                t.stage_write(1, 0, values)
                t.stage_write(2, 3, array.array("i", [base, base + 1]))
                t.stage_write_elem(2, base + 2)
                expected[i][0, 1 : 1 + length] = torch.from_numpy(values)
                expected[i][1, :length] = torch.from_numpy(values)
                expected[i][2, 3:5] = torch.tensor([base, base + 1])
                expected[i][2, 0] = base + 2
            if fused:
                writer.apply(tables, ptrs, strides)
            else:
                for t in tables:
                    t.apply_write()
            torch.accelerator.synchronize()
            for t, ref in zip(tables, expected):
                torch.testing.assert_close(t.gpu.cpu(), ref, rtol=0, atol=0)


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.parametrize("device", DEVICES)
def test_non_pinned_cpu_tensor(device):
    # Non-pinned CPU tensors are internally copied into a pinned buffer,
    # so the resulting gpu view reflects the values at creation time but
    # is decoupled from further writes to the original `cpu_tensor`.
    torch.set_default_device(device)
    cpu_tensor = torch.arange(100, dtype=torch.int32, device="cpu").view(10, 10)
    assert not cpu_tensor.is_pinned()
    gpu_view = current_platform.get_accelerator_view_from_cpu_tensor(cpu_tensor)
    assert gpu_view.device.type == DEVICE_TYPE

    assert gpu_view[0, 0] == 0
    assert gpu_view[2, 3] == 23
    assert gpu_view[9, 9] == 99

    # Writes to the original (unpinned) CPU tensor must not affect the view,
    # since a private pinned copy was made.
    cpu_tensor[0, 0] = -1
    assert gpu_view[0, 0] == 0

    # The view itself remains writable and independently usable.
    gpu_view.mul_(2)
    assert gpu_view[2, 3] == 46
    assert gpu_view[9, 9] == 198


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA/ROCm-only sync check."
)
def test_non_uva_buffer_copies_without_stream_sync():
    buffer = buffer_utils.NonUvaBuffer(8, torch.int32)
    buffer.np[:] = np.arange(8)

    torch.cuda.set_sync_debug_mode("error")
    try:
        prefix = buffer.uva(4)
        full = buffer.uva()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    # Keep the host source stable until both asynchronous copies finish. The
    # test checks that issuing the copies itself does not trigger host sync.
    torch.accelerator.synchronize()
    buffer.np[:] = -1

    assert prefix.tolist() == list(range(4))
    assert full.tolist() == list(range(8))


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.skipif(
    not current_platform.is_xpu(), reason="XPU non-contiguous UVA test."
)
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_non_contiguous_strided_view(device, pinned):
    torch.set_default_device(device)
    # Simulate scale_kn: a [32, 16] contiguous tensor
    scale_kn = torch.arange(
        512, dtype=torch.float32, device="cpu", pin_memory=pinned
    ).view(32, 16)
    # Transposed view: shape [16, 32], non-contiguous stride (1, 16)
    cpu_view = scale_kn.t()
    assert cpu_view.shape == (16, 32)
    assert cpu_view.stride() == (1, 16)
    assert not cpu_view.is_contiguous()

    gpu_view = current_platform.get_accelerator_view_from_cpu_tensor(cpu_view)
    assert gpu_view.device.type == DEVICE_TYPE
    assert gpu_view.shape == (16, 32)
    assert gpu_view.stride() == (1, 16)
    assert not gpu_view.is_contiguous()

    # Transposing tensor_view back should yield a contiguous [32, 16] tensor
    gpu_view_t = gpu_view.t()
    assert gpu_view_t.shape == (32, 16)
    assert gpu_view_t.is_contiguous()

    # Correctness check: values match original transposed CPU tensor
    assert torch.equal(gpu_view.cpu(), cpu_view)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only.")
@pytest.mark.parametrize("device", DEVICES)
def test_alloc_registered_host_tensor(device):
    # KV cache backing for CacheConfig.kv_cache_host_pinned: zeroed, on the
    # current device, and outside PyTorch's caching allocator.
    from vllm.v1.worker.gpu.host_pinned_kv import alloc_registered_host_tensor

    torch.accelerator.set_device_index(torch.device(device).index)
    nbytes = (1 << 20) + 3
    before = torch.accelerator.memory_allocated(device)
    buf = alloc_registered_host_tensor(nbytes)
    assert buf.device == torch.device(device)
    assert buf.dtype == torch.int8 and buf.shape == (nbytes,)
    assert torch.accelerator.memory_allocated(device) == before
    assert int(buf.abs().sum()) == 0

    buf.fill_(3)
    torch.accelerator.synchronize(buf.device)
    assert int(buf.sum(dtype=torch.int64)) == 3 * nbytes
    del buf


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only.")
def test_registered_host_tensor_is_unregistered_on_free(monkeypatch):
    # A freed KV cache (e.g. the one used to profile CUDA graph memory) must not
    # stay registered: a later mapping at the same address could not register.
    import gc

    from vllm.v1.worker.gpu.host_pinned_kv import alloc_registered_host_tensor

    cudart = torch.cuda.cudart()
    real_unregister = cudart.cudaHostUnregister
    unregistered: list[tuple[int, int]] = []

    def record_unregister(address):
        err = real_unregister(address)
        unregistered.append((address, err.value))
        return err

    monkeypatch.setattr(cudart, "cudaHostUnregister", record_unregister)
    buf = alloc_registered_host_tensor(4 << 20)
    view = buf[:16]
    address = buf.data_ptr()
    del buf
    gc.collect()
    assert int(view.sum()) == 0  # views keep the registered mapping alive
    assert unregistered == []
    del view
    gc.collect()
    assert unregistered == [(address, 0)]


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="stalls the stream on CUDA-like platforms",
)
def test_uva_pool_completion_prevents_late_read_overwrite():
    """A late reader keeps its UVA generation until the step completion."""
    pool = buffer_utils.UvaBufferPool(8, torch.int32, max_concurrency=2)
    first = np.full(8, 1, dtype=np.int32)
    second = np.full(8, 2, dtype=np.int32)
    third = np.full(8, 3, dtype=np.int32)

    uva = pool.copy_to_uva(first)
    torch.cuda._sleep(200_000_000)
    snapshot = uva.clone()
    record_completion = getattr(
        buffer_utils, "record_uva_pool_step_completion", lambda: None
    )
    record_completion()
    pool.copy_to_uva(second)
    pool.copy_to_uva(third)
    torch.accelerator.synchronize()

    torch.testing.assert_close(snapshot.cpu(), torch.full((8,), 1, dtype=torch.int32))


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available.")
def test_uva_pool_retired_buffers_are_released_explicitly():
    """Retained graph storage is released after the graph lifetime ends."""
    pool = buffer_utils.UvaBufferPool(1, torch.int32, max_concurrency=2)
    pool.copy_to_uva(np.zeros(1, dtype=np.int32))
    pool.copy_to_uva(np.zeros(2, dtype=np.int32))
    assert len(pool._retired_buffers) == 1

    buffer_utils.clear_uva_pool_retired_buffers()

    assert pool._retired_buffers == []
