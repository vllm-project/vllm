# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for HF3FS KV Connector high-level components:
- TestHf3fsMockClient      : file-backed mock client I/O correctness
- TestHF3FSKVConnectorStats: metric collection, aggregation, serialisation
- test_ptrs_to_int64        : pointers >= 2**63 survive the int64 storage
- test_gather_scatter_block_past_int32_elements: a block at element 2**31
"""

import os
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_connector import (
    HF3FSKVConnectorStats,
    _ptrs_to_int64,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.utils import (
    gather_scatter_helper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.utils.hf3fs_mock_client import (
    Hf3fsClient as MockHf3fsClient,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def hf3fs_stats():
    """Fresh HF3FSKVConnectorStats instance."""
    return HF3FSKVConnectorStats()


def _make_event():
    """Return a real accelerator event when available, otherwise a MagicMock."""
    if torch.accelerator.is_available():
        return torch.Event()
    return MagicMock()


# ===========================================================================
# TestHf3fsMockClient
# ===========================================================================


class TestHf3fsMockClient:
    """Tests for hf3fs_mock_client.Hf3fsClient (file-backend mock)."""

    def test_init_creates_file(self, tmp_path):
        """Initializing the client should create the backing file."""
        path = str(tmp_path / "test_file")
        client = MockHf3fsClient(path=path, size=4096, bytes_per_page=512, entries=4)
        assert os.path.exists(path), "Backing file should be created on init"
        assert os.path.getsize(path) == 4096
        client.close()

    @pytest.mark.parametrize(
        "dtype, bytes_per_page",
        [
            (torch.float32, 512),
            (torch.float16, 256),
            (torch.bfloat16, 256),
        ],
        ids=["float32", "float16", "bfloat16"],
    )
    def test_batch_write_and_read_dtype(self, tmp_path, dtype, bytes_per_page):
        """Write a tensor of the given dtype and verify round-trip correctness."""
        path = str(tmp_path / f"rw_{dtype}")
        client = MockHf3fsClient(
            path=path, size=bytes_per_page * 8, bytes_per_page=bytes_per_page, entries=4
        )
        elem_size = torch.tensor([], dtype=dtype).element_size()
        numel = bytes_per_page // elem_size
        tensor_write = torch.arange(numel, dtype=dtype)
        event = _make_event()

        results = client.batch_write([0], [tensor_write], event)
        assert results == [bytes_per_page], f"Write should succeed, got {results}"

        tensor_read = torch.zeros(numel, dtype=dtype)
        results = client.batch_read([0], [tensor_read])
        assert results == [bytes_per_page], f"Read should succeed, got {results}"
        assert torch.equal(tensor_write, tensor_read), (
            "Read tensor should match written tensor"
        )
        client.close()

    def test_batch_read_empty_file_returns_error(self, tmp_path):
        """Reading out-of-bounds offset should return -1."""
        bytes_per_page = 128
        size = bytes_per_page * 4
        path = str(tmp_path / "empty_read")
        client = MockHf3fsClient(
            path=path, size=size, bytes_per_page=bytes_per_page, entries=4
        )
        numel = bytes_per_page // 4
        tensor_read = torch.zeros(numel, dtype=torch.float32)
        results = client.batch_read([size], [tensor_read])  # offset == size => OOB
        assert results[0] == -1, "Out-of-bounds read should return -1"
        client.close()

    def test_batch_write_out_of_bounds_returns_error(self, tmp_path):
        """Writing at an offset beyond file size should return -1."""
        bytes_per_page = 128
        size = bytes_per_page * 4
        path = str(tmp_path / "oob_write")
        client = MockHf3fsClient(
            path=path, size=size, bytes_per_page=bytes_per_page, entries=4
        )
        numel = bytes_per_page // 4
        tensor = torch.ones(numel, dtype=torch.float32)
        event = _make_event()
        results = client.batch_write([size], [tensor], event)  # OOB offset
        assert results[0] == -1, "Out-of-bounds write should return -1"
        client.close()

    def test_multiple_tensors_rw(self, tmp_path):
        """Write multiple tensors at different offsets, then read all back."""
        bytes_per_page = 128
        n = 4
        path = str(tmp_path / "multi_rw")
        client = MockHf3fsClient(
            path=path,
            size=bytes_per_page * n * 2,
            bytes_per_page=bytes_per_page,
            entries=8,
        )
        tensors_write = [
            torch.full((bytes_per_page // 4,), float(i), dtype=torch.float32)
            for i in range(n)
        ]
        offsets = [i * bytes_per_page for i in range(n)]
        event = _make_event()

        results = client.batch_write(offsets, tensors_write, event)
        assert all(r == bytes_per_page for r in results)

        tensors_read = [
            torch.zeros(bytes_per_page // 4, dtype=torch.float32) for _ in range(n)
        ]
        results = client.batch_read(offsets, tensors_read)
        assert all(r == bytes_per_page for r in results)

        for i, (tw, tr) in enumerate(zip(tensors_write, tensors_read)):
            assert torch.allclose(tw, tr), f"Tensor {i} mismatch after round-trip"
        client.close()

    def test_flush_and_close_no_error(self, tmp_path):
        """flush() and close() should not raise exceptions."""
        path = str(tmp_path / "flush_close")
        client = MockHf3fsClient(path=path, size=1024, bytes_per_page=128, entries=4)
        client.flush()
        client.close()


# ===========================================================================
# TestHF3FSKVConnectorStats
# ===========================================================================


class TestHF3FSKVConnectorStats:
    """Tests for HF3FSKVConnectorStats metric collection and aggregation."""

    def test_initial_is_empty(self, hf3fs_stats):
        """Fresh stats object should report is_empty() == True."""
        assert hf3fs_stats.is_empty() is True

    @pytest.mark.parametrize(
        "task_type, duration_key",
        [
            ("Saved", "save_duration"),
            ("Loaded", "load_duration"),
        ],
        ids=["save", "load"],
    )
    def test_record_success_duration(self, hf3fs_stats, task_type, duration_key):
        """Recording a successful task should update duration list and total count."""
        hf3fs_stats.record_success_task_duration(task_type, 0.5)
        assert not hf3fs_stats.is_empty()
        assert len(hf3fs_stats.data[duration_key]) == 1
        assert hf3fs_stats.data[duration_key][0] == pytest.approx(0.5)
        assert hf3fs_stats.data["num_transfer_task"] == 1

    @pytest.mark.parametrize(
        "task_type, failed_key",
        [
            ("Saved", "num_failed_save"),
            ("Loaded", "num_failed_load"),
        ],
        ids=["save", "load"],
    )
    def test_record_failed_task(self, hf3fs_stats, task_type, failed_key):
        """Recording a failed task should increment the corresponding counter."""
        hf3fs_stats.record_failed_task_count(task_type)
        assert hf3fs_stats.data[failed_key] == 1
        assert hf3fs_stats.data["num_transfer_task"] == 1

    def test_aggregate_two_stats(self):
        """aggregate() should merge save/load duration lists and sum counters."""
        stats1 = HF3FSKVConnectorStats()
        stats1.record_success_task_duration("Saved", 0.1)
        stats1.record_success_task_duration("Loaded", 0.2)

        stats2 = HF3FSKVConnectorStats()
        stats2.record_success_task_duration("Saved", 0.3)
        stats2.record_failed_task_count("Loaded")

        stats1.aggregate(stats2)
        assert stats1.data["save_duration"] == pytest.approx([0.1, 0.3])
        assert stats1.data["load_duration"] == pytest.approx([0.2])
        assert stats1.data["num_failed_load"] == 1
        assert stats1.data["num_transfer_task"] == 4

    def test_reduce_with_data(self):
        """reduce() computes correct averages when data is present."""
        stats = HF3FSKVConnectorStats()
        stats.record_success_task_duration("Saved", 1.0)
        stats.record_success_task_duration("Saved", 3.0)
        result = stats.reduce()
        assert result["Num save task success"] == pytest.approx(2.0, rel=0.01)
        assert result["Num save task failed"] == pytest.approx(0.0, rel=0.01)
        assert result["Avg save duration (ms)"] == pytest.approx(2000.0, rel=0.01)
        # Reduced values must be plain Python scalars so CLI logging renders
        # them without numpy reprs (eg np.float64(...)).
        assert all(not isinstance(v, np.generic) for v in result.values())

    def test_clone_and_reset(self, hf3fs_stats):
        """clone_and_reset() returns a copy with data and resets the original."""
        hf3fs_stats.record_success_task_duration("Saved", 0.7)
        hf3fs_stats.record_success_task_duration("Loaded", 0.4)

        clone = hf3fs_stats.clone_and_reset()
        assert clone.data["num_transfer_task"] == 2
        assert hf3fs_stats.is_empty()


# ---------------------------------------------------------------------------
# Pointer conversion (addresses >= 2**63, e.g. on XPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ptr, expected",
    [
        (0, 0),
        (0x7F00_0000_1000, 0x7F00_0000_1000),
        (2**63 - 1, 2**63 - 1),
        (2**63, -(2**63)),
        (0xFF00_0000_0000_1000, 0xFF00_0000_0000_1000 - 2**64),
        (2**64 - 1, -1),
    ],
)
def test_ptrs_to_int64(ptr, expected):
    (converted,) = _ptrs_to_int64([ptr])
    assert converted == expected
    # Must fit in an int64 tensor and round-trip to the original bit pattern.
    t = torch.tensor([converted], dtype=torch.int64)
    assert t.item() & (2**64 - 1) == ptr


@pytest.mark.parametrize(
    ("dtype", "transposed", "block_ids"),
    [
        (torch.float16, False, []),
        (torch.bfloat16, True, [1]),
        (torch.uint8, False, [1, 1]),
        (torch.float16, True, [8, 1]),
        (torch.bfloat16, False, [9, 1, 8, 4]),
        (torch.uint8, True, list(range(96))),
    ],
)
def test_batched_scatter_matches_original(dtype, transposed, block_ids):
    """Batched restore preserves strides, block order, and token bounds."""
    from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.utils import (
        gather_scatter_helper as helper,
    )

    torch.manual_seed(42)
    layers, blocks, heads, block_size, content = 2, 10, 3, 16, 32
    total_tokens = 8 * block_size + 5
    if len(block_ids) > blocks:
        blocks = 128
        total_tokens = blocks * block_size

    def make_layer():
        shape = (
            (blocks, block_size, heads, content)
            if transposed
            else (blocks, heads, block_size, content)
        )
        x = torch.full(shape, 17, device="cuda", dtype=dtype)
        return x.transpose(1, 2) if transposed else x

    reference = [make_layer() for _ in range(layers)]
    actual = [make_layer() for _ in range(layers)]
    buffers = [
        torch.randint(0, 128, (layers, heads, block_size, content), device="cuda").to(
            dtype
        )
        for _ in block_ids
    ]
    reference_ptrs = torch.tensor(
        [x.data_ptr() for x in reference], device="cuda", dtype=torch.int64
    )
    actual_ptrs = torch.tensor(
        [x.data_ptr() for x in actual], device="cuda", dtype=torch.int64
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for block_id, buffer in zip(block_ids, buffers, strict=True):
            helper.scatter_kv_caches(
                reference_ptrs,
                total_tokens,
                buffer,
                list(range(block_id * block_size, (block_id + 1) * block_size)),
                block_size,
                heads,
                content,
                reference[0].stride(),
            )
        helper.scatter_kv_caches_batch(
            actual_ptrs,
            buffers,
            block_ids,
            total_tokens,
            block_size,
            heads,
            content,
            actual[0].stride(),
        )
    stream.synchronize()
    for expected, result in zip(reference, actual, strict=True):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "transposed", "block_ids"),
    [
        (torch.float16, False, [1, 4, 7]),
        (torch.bfloat16, True, [6, 2, 0]),
        (torch.uint8, False, [3, 3, 1]),
    ],
)
def test_batched_gather_matches_original(dtype, transposed, block_ids):
    """Batched gather preserves layouts and duplicate block ordering."""
    from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.utils import (
        gather_scatter_helper as helper,
    )

    layers, blocks, heads, block_size, content = 2, 8, 3, 16, 32
    total_tokens = blocks * block_size
    shape = (
        (blocks, block_size, heads, content)
        if transposed
        else (blocks, heads, block_size, content)
    )
    cache = torch.randint(0, 128, shape, device="cuda").to(dtype)
    cache = cache.transpose(1, 2) if transposed else cache
    cache_layers = [cache.clone() for _ in range(layers)]
    reference = [
        torch.zeros((layers, heads, block_size, content), device="cuda", dtype=dtype)
        for _ in block_ids
    ]
    actual = [torch.zeros_like(x) for x in reference]
    ptrs = torch.tensor(
        [layer.data_ptr() for layer in cache_layers], device="cuda", dtype=torch.int64
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for block_id, dst in zip(block_ids, reference, strict=True):
            helper.gather_kv_caches(
                ptrs,
                total_tokens,
                dst,
                list(range(block_id * block_size, (block_id + 1) * block_size)),
                block_size,
                heads,
                content,
                cache_layers[0].stride(),
            )
        helper.gather_kv_caches_batch(
            ptrs,
            actual,
            block_ids,
            total_tokens,
            block_size,
            heads,
            content,
            cache_layers[0].stride(),
        )
    stream.synchronize()
    for expected, result in zip(reference, actual, strict=True):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_batched_scatter_keeps_descriptors_alive_on_stream():
    """Queued batches remain correct when descriptor allocations are reused."""
    from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.utils import (
        gather_scatter_helper as helper,
    )

    layers, blocks, heads, block_size, content = 2, 8, 2, 16, 32
    expected = [
        torch.zeros(blocks, heads, block_size, content, device="cuda")
        for _ in range(layers)
    ]
    actual = [torch.zeros_like(x) for x in expected]
    expected_ptrs = torch.tensor(
        [x.data_ptr() for x in expected], device="cuda", dtype=torch.int64
    )
    actual_ptrs = torch.tensor(
        [x.data_ptr() for x in actual], device="cuda", dtype=torch.int64
    )
    buffers = [
        torch.full((layers, heads, block_size, content), float(i), device="cuda")
        for i in range(8)
    ]
    expected_gather = [torch.zeros_like(x) for x in buffers]
    actual_gather = [torch.zeros_like(x) for x in buffers]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(32):
            helper.scatter_kv_caches_batch(
                actual_ptrs,
                buffers,
                list(range(blocks)),
                blocks * block_size,
                block_size,
                heads,
                content,
                actual[0].stride(),
            )
            for block_id, buffer in enumerate(buffers):
                helper.scatter_kv_caches(
                    expected_ptrs,
                    blocks * block_size,
                    buffer,
                    list(range(block_id * block_size, (block_id + 1) * block_size)),
                    block_size,
                    heads,
                    content,
                    expected[0].stride(),
                )
            helper.gather_kv_caches_batch(
                actual_ptrs,
                actual_gather,
                list(range(blocks)),
                blocks * block_size,
                block_size,
                heads,
                buffers[0].shape[-1],
                actual[0].stride(),
            )
            for block_id, buffer in enumerate(expected_gather):
                helper.gather_kv_caches(
                    expected_ptrs,
                    blocks * block_size,
                    buffer,
                    list(range(block_id * block_size, (block_id + 1) * block_size)),
                    block_size,
                    heads,
                    buffers[0].shape[-1],
                    expected[0].stride(),
                )
            torch.empty(8, dtype=torch.int64, device="cuda").fill_(0)
    stream.synchronize()
    for target, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(target, reference, rtol=0, atol=0)
    for target, reference in zip(actual_gather, expected_gather, strict=True):
        torch.testing.assert_close(target, reference, rtol=0, atol=0)


def test_batched_scatter_large_cache_offset():
    """A destination beyond 2**31 elements uses a 64-bit offset."""
    from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.utils import (
        gather_scatter_helper as helper,
    )

    blocks, heads, block_size, content = 131073, 8, 16, 128
    layer = torch.empty(
        (blocks, heads, block_size, content), device="cuda", dtype=torch.uint8
    )
    layer[-1].zero_()
    source = torch.arange(
        heads * block_size * content, device="cuda", dtype=torch.int32
    )
    source = (source % 251 + 1).to(torch.uint8).reshape(1, heads, block_size, content)
    ptrs = torch.tensor([layer.data_ptr()], device="cuda", dtype=torch.int64)
    helper.scatter_kv_caches_batch(
        ptrs,
        [source],
        [blocks - 1],
        blocks * block_size,
        block_size,
        heads,
        content,
        layer.stride(),
    )
    assert torch.equal(layer[-1], source[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_gather_scatter_block_past_int32_elements():
    # One [B, H, N, C] layer of 131,073 blocks of 16,384 elements: the last block
    # starts at element 2**31. The uint8 layer takes about 2 GiB.
    num_blocks, num_heads, tokens_per_block, content_size = 131073, 8, 16, 128
    free, _ = torch.accelerator.get_memory_info()
    if free < 4 * 1024**3:
        pytest.skip("needs about 4 GiB of free GPU memory")
    layer = torch.zeros(
        (num_blocks, num_heads, tokens_per_block, content_size),
        device="cuda",
        dtype=torch.uint8,
    )
    ptrs = torch.tensor([layer.data_ptr()], device="cuda", dtype=torch.int64)
    first_token = (num_blocks - 1) * tokens_per_block
    token_indices = list(range(first_token, first_token + tokens_per_block))
    total_tokens = num_blocks * tokens_per_block
    shape_args = (tokens_per_block, num_heads, content_size, layer.stride())
    torch.manual_seed(0)
    src = torch.randint(1, 256, (1, num_heads, tokens_per_block, content_size))
    src = src.to(device="cuda", dtype=torch.uint8)

    gather_scatter_helper.scatter_kv_caches(
        ptrs, total_tokens, src, token_indices, *shape_args
    )
    assert torch.equal(layer[-1], src[0])

    dst = torch.zeros_like(src)
    gather_scatter_helper.gather_kv_caches(
        ptrs, total_tokens, dst, token_indices, *shape_args
    )
    assert torch.equal(dst, src)
