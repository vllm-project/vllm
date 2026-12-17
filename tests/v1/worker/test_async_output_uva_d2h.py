# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for UVA SM-write small D2H copies in `vllm.v1.worker.gpu.async_utils`."""

import contextlib
import dataclasses
import gc
import time

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.inflight_d2h import (
    _INFLIGHT_D2H_DONE_CHECKS,
    has_inflight_d2h,
    register_inflight_d2h,
)
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.async_utils import (
    AsyncOutput,
    async_copy_to_np,
    stream,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and is_uva_available()),
    reason="Requires CUDA device with UVA support",
)


@contextlib.contextmanager
def _active_d2h():
    """Simulate an in-flight bulk D2H offload for the duration of a test."""
    done = False
    register_inflight_d2h(lambda: done)
    try:
        yield
    finally:
        done = True
        has_inflight_d2h()


def _make_sampler_output(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
) -> SamplerOutput:
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kw: dict = {name: None for name in fields}
    kw["sampled_token_ids"] = sampled
    if "num_sampled" in fields:
        kw["num_sampled"] = num_sampled
    if "num_rejected" in fields:
        kw["num_rejected"] = torch.zeros_like(num_sampled)
    return SamplerOutput(**kw)


def test_async_copy_to_np_idle_stays_on_standard_path():
    """Without an in-flight D2H offload, async_copy_to_np skips the UVA pool."""
    _INFLIGHT_D2H_DONE_CHECKS.clear()
    dev_idx = torch.accelerator.current_device_index()
    pool = async_utils._UVA_D2H_POOLS.get((dev_idx, async_utils._UVA_D2H_SMALL_BUCKET))
    before_alloc = pool._allocated if pool is not None else 0

    t = torch.arange(32, dtype=torch.int64, device="cuda").reshape(32, 1)
    out = async_copy_to_np(t)
    torch.accelerator.synchronize()
    assert out.tolist() == [[i] for i in range(32)]
    assert getattr(out.base, "_slot", None) is None

    pool_after = async_utils._UVA_D2H_POOLS.get(
        (dev_idx, async_utils._UVA_D2H_SMALL_BUCKET)
    )
    after_alloc = pool_after._allocated if pool_after is not None else 0
    assert after_alloc == before_alloc


def test_async_copy_to_np_uva_dtypes_shapes_and_fallbacks():
    dev = torch.device("cuda")
    cases = [
        torch.tensor(True, dtype=torch.bool, device=dev),
        torch.tensor(False, dtype=torch.bool, device=dev),
        torch.tensor([-128, 0, 127], dtype=torch.int8, device=dev),
        torch.tensor([0, 42, 255], dtype=torch.uint8, device=dev),
        torch.arange(11, dtype=torch.int16, device=dev)[1:],  # 2-byte offset
        torch.arange(7, dtype=torch.int32, device=dev),  # odd element count
        torch.arange(10, dtype=torch.int32, device=dev)[1:],  # 4-byte offset
        torch.arange(64, dtype=torch.int64, device=dev).reshape(8, 8),
        torch.arange(64, dtype=torch.int64, device=dev).reshape(8, 8).T,  # non-contig
        torch.tensor([1.5, -0.0, float("inf")], dtype=torch.float16, device=dev),
        torch.tensor([0.0, -0.0, float("nan"), 3.25], dtype=torch.float32, device=dev),
        torch.tensor([1e-100, -1e100, 42.125], dtype=torch.float64, device=dev),
        torch.empty((0, 4), dtype=torch.int32, device=dev),  # empty
        torch.arange(20_000, dtype=torch.int64, device=dev),  # > 64 KiB DMA fallback
    ]
    with _active_d2h():
        for tensor in cases:
            got = async_copy_to_np(tensor)
            torch.accelerator.synchronize()
            exp = tensor.cpu().contiguous().numpy()
            assert type(got) is np.ndarray
            assert got.shape == exp.shape
            assert got.dtype == exp.dtype
            assert np.array_equal(
                got.reshape(-1).view(np.uint8), exp.reshape(-1).view(np.uint8)
            )


def test_async_copy_to_np_uva_lease_tracks_views_and_non_aliasing():
    buf = torch.arange(16, dtype=torch.int64, device="cuda").reshape(4, 4)
    with _active_d2h():
        arr1 = async_copy_to_np(buf)
        # Keep only a row slice alive (mirrors spec_decode/utils.py per-req rows).
        row2 = arr1[2]
        del arr1

        # Overwrite source GPU buffer and issue another copy while `row2` is still live.
        buf.fill_(999)
        arr2 = async_copy_to_np(buf)
        torch.accelerator.synchronize()

        assert row2.tolist() == [8, 9, 10, 11]
        assert arr2[2].tolist() == [999, 999, 999, 999]

        # Once all views drop, slots return to the pool without unbounded growth.
        dev_idx = torch.accelerator.current_device_index()
        pool = async_utils._UVA_D2H_POOLS[(dev_idx, async_utils._UVA_D2H_SMALL_BUCKET)]
        before = pool._allocated
        del row2, arr2
        gc.collect()
        for i in range(64):
            buf.fill_(i)
            snap = async_copy_to_np(buf)
            torch.accelerator.synchronize()
            assert snap[0, 0] == i
            del snap
        assert pool._allocated == before


def test_async_copy_to_np_uva_falls_back_when_uva_unavailable(monkeypatch):
    monkeypatch.setattr(async_utils, "is_uva_available", lambda: False)
    tensor = torch.tensor([[10, 20], [30, 40]], dtype=torch.int64, device="cuda")
    with _active_d2h():
        got = async_copy_to_np(tensor)
    torch.accelerator.synchronize()
    assert got.tolist() == [[10, 20], [30, 40]]


def test_async_copy_to_np_bypasses_d2h_copy_engine_hol():
    """Verify small control-plane D2H overtakes an in-flight bulk D2H DMA."""
    dev = torch.device("cuda")
    main_stream = torch.accelerator.current_stream()
    offload_stream = torch.Stream(dev)
    copy_stream = torch.Stream(dev)

    # 256 MiB bulk buffer copied twice (512 MiB D2H DMA on offload_stream).
    bulk_bytes = 256 * 1024 * 1024
    gpu_bulk = torch.empty(bulk_bytes, dtype=torch.int8, device=dev)
    cpu_bulk = torch.empty(bulk_bytes, dtype=torch.int8, device="cpu", pin_memory=True)

    sampled = torch.arange(32, dtype=torch.int64, device=dev).reshape(32, 1)
    num_sampled = torch.ones(32, dtype=torch.int32, device=dev)

    # Warm up both paths so driver/pool initialization does not skew ordering.
    with stream(offload_stream, main_stream):
        cpu_bulk.copy_(gpu_bulk, non_blocking=True)
    with _active_d2h():
        warm = AsyncOutput(
            ModelRunnerOutput(req_ids=[f"r{i}" for i in range(32)]),
            _make_sampler_output(sampled, num_sampled),
            num_sampled,
            main_stream=main_stream,
            copy_stream=copy_stream,
            check_ep_fault=False,
            pending_aux_output=None,
        )
        warm.get_output()
    torch.accelerator.synchronize()

    bulk_start = torch.Event(blocking=False)
    bulk_end = torch.Event(blocking=False)

    with stream(offload_stream, main_stream):
        bulk_start.record(offload_stream)
        cpu_bulk.copy_(gpu_bulk, non_blocking=True)
        cpu_bulk.copy_(gpu_bulk, non_blocking=True)
        bulk_end.record(offload_stream)
    register_inflight_d2h(bulk_end.query)

    # Wait until the bulk D2H work has actually reached the GPU queue.
    deadline = time.monotonic() + 5.0
    while not bulk_start.query():
        assert time.monotonic() < deadline, "Timed out waiting for bulk D2H start"

    out = AsyncOutput(
        ModelRunnerOutput(req_ids=[f"r{i}" for i in range(32)]),
        _make_sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
    )
    result = out.get_output()
    overtook_bulk_d2h = not bulk_end.query()
    offload_stream.synchronize()

    # Once the offload completes, the in-flight tracker drains back to idle.
    assert not has_inflight_d2h()
    assert result.sampled_token_ids == [[i] for i in range(32)]
    assert overtook_bulk_d2h, (
        "AsyncOutput D2H stalled behind the in-flight bulk D2H Copy Engine transfer"
    )


def test_async_output_uva_multi_step_stress():
    dev = torch.device("cuda")
    main_stream = torch.accelerator.current_stream()
    copy_stream = torch.Stream(dev)
    sampled = torch.empty((16, 1), dtype=torch.int64, device=dev)
    num_sampled = torch.ones(16, dtype=torch.int32, device=dev)
    req_ids = [f"r{i}" for i in range(16)]

    pending: list[tuple[int, AsyncOutput]] = []
    with _active_d2h():
        for step in range(200):
            sampled.fill_(step)
            out = AsyncOutput(
                ModelRunnerOutput(req_ids=req_ids),
                _make_sampler_output(sampled.clone(), num_sampled),
                num_sampled,
                main_stream=main_stream,
                copy_stream=copy_stream,
                check_ep_fault=False,
                pending_aux_output=None,
            )
            pending.append((step, out))
            if len(pending) >= 3:
                expected, oldest = pending.pop(0)
                res = oldest.get_output()
                assert res.sampled_token_ids == [[expected]] * 16

        for expected, oldest in pending:
            res = oldest.get_output()
            assert res.sampled_token_ids == [[expected]] * 16
    torch.accelerator.synchronize()
