# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.utils import make_kv_cache_group
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    store_service as ss,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
)


class _DummyStream:
    def __init__(self, device: int = 0) -> None:
        self.device = device
        self.cuda_stream = 0x1234
        self.sync_calls = 0

    def synchronize(self) -> None:
        self.sync_calls += 1


class _InMemoryMooncakeStore:
    """In-memory MooncakeDistributedStore stand-in backed by real byte arrays."""

    def __init__(self, fail_get_keys: set[str] | None = None) -> None:
        self.registered: dict[int, int] = {}
        self.unregistered: list[int] = []
        self.objects: dict[str, bytes] = {}
        self.put_calls: list[tuple[list[str], object]] = []
        self.get_calls: list[list[str]] = []
        self.fail_get_keys = fail_get_keys or set()

    def register_buffer(self, addr: int, length: int) -> int:
        self.registered[addr] = length
        return 0

    def unregister_buffer(self, addr: int) -> int:
        self.unregistered.append(addr)
        self.registered.pop(addr, None)
        return 0

    def batch_put_from_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: object,
    ) -> list[int]:
        self.put_calls.append((list(keys), replicate_config))
        results: list[int] = []
        for key, k_addrs, k_sizes in zip(keys, addrs, sizes, strict=True):
            chunks = [
                ctypes.string_at(addr, size)
                for addr, size in zip(k_addrs, k_sizes, strict=True)
            ]
            self.objects[key] = b"".join(chunks)
            results.append(0)
        return results

    def batch_get_into_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> list[int]:
        self.get_calls.append(list(keys))
        results: list[int] = []
        for key, k_addrs, k_sizes in zip(keys, addrs, sizes, strict=True):
            if key in self.fail_get_keys or key not in self.objects:
                results.append(-1)
                continue
            payload = self.objects[key]
            off = 0
            for addr, size in zip(k_addrs, k_sizes, strict=True):
                ctypes.memmove(addr, payload[off : off + size], size)
                off += size
            results.append(off)
        return results


def _make_fake_hip_batch_memcpy(
    recorded: list[tuple[int, int, int, int]],
    *,
    fail_on_call: int | None = None,
):
    call_idx = 0

    def _fake_fn(
        dsts_ptr: int,
        srcs_ptr: int,
        sizes_ptr: int,
        count: int,
        attrs_ptr: int | None,
        attrs_idx_ptr: object,
        num_attrs: int,
        fail_idx_ref: object,
        stream_handle: int,
    ) -> int:
        nonlocal call_idx
        call_idx += 1
        flags = 0
        if num_attrs > 0 and attrs_ptr:
            attrs = ss._HipMemcpyAttributes.from_address(attrs_ptr)
            flags = attrs.flags
        recorded.append((count, num_attrs, flags, stream_handle))
        if fail_on_call is not None and call_idx == fail_on_call:
            fail_idx_ref._obj.value = 1  # type: ignore[attr-defined]
            return 7
        dsts = (ctypes.c_uint64 * count).from_address(dsts_ptr)
        srcs = (ctypes.c_uint64 * count).from_address(srcs_ptr)
        sizes = (ctypes.c_uint64 * count).from_address(sizes_ptr)
        for i in range(count):
            ctypes.memmove(int(dsts[i]), int(srcs[i]), int(sizes[i]))
        return 0

    return _fake_fn


@pytest.mark.cpu_test
def test_rocm_staged_disabled_by_default_and_on_non_rocm(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = MagicMock()
    store.batch_put_from_multi_buffers.return_value = [0]
    store.batch_get_into_multi_buffers.return_value = [16]

    # Default OFF even on ROCm.
    monkeypatch.setattr(ss.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(ss.envs, "VLLM_ROCM_MOONCAKE_STAGED", False)
    svc = ss.MooncakeStoreService(store)
    assert not svc.rocm_staged
    assert svc.put(["k0"], [[0x100]], [[16]], SimpleNamespace()) == [0]
    assert svc.get(["k0"], [[0x100]], [[16]]) == [16]
    store.register_buffer.assert_not_called()

    # Non-ROCm (e.g. CUDA): strictly disabled even when explicitly opted in.
    monkeypatch.setattr(ss.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(ss.envs, "VLLM_ROCM_MOONCAKE_STAGED", True)
    resolve_called = False

    def _forbid_resolve():
        nonlocal resolve_called
        resolve_called = True
        raise AssertionError("Must never load libamdhip64 on non-ROCm platforms")

    monkeypatch.setattr(ss, "_resolve_hip_batch_memcpy", _forbid_resolve)
    with caplog.at_level("WARNING"):
        svc_cuda = ss.MooncakeStoreService(
            store, extra_config={"rocm_staged_transfer": True}
        )
    assert not svc_cuda.rocm_staged
    assert not resolve_called
    assert "only supported on ROCm" in caplog.text


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("bad_cfg", "match"),
    [
        ({"rocm_staged_transfer": True, "rocm_put_stage_mb": 0}, "rocm_put_stage_mb"),
        ({"rocm_staged_transfer": True, "rocm_get_stage_mb": -4}, "rocm_get_stage_mb"),
        (
            {"rocm_staged_transfer": True, "rocm_max_batch_descriptors": 0},
            "rocm_max_batch_descriptors",
        ),
    ],
)
def test_rocm_staged_config_validation(
    monkeypatch: pytest.MonkeyPatch, bad_cfg: dict[str, object], match: str
) -> None:
    monkeypatch.setattr(ss.current_platform, "is_rocm", lambda: True)
    with pytest.raises(ValueError, match=match):
        ss.MooncakeStoreService(MagicMock(), extra_config=bad_cfg)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("hip_version", "prefer_ce", "expected_num_attrs", "expected_flags"),
    [
        ((7, 12), True, 0, 0),
        ((7, 13), True, 1, 0),
        ((7, 16), True, 1, ss._HIP_MEMCPY_FLAG_EXT_PREFER_CE),
        ((7, 16), False, 1, 0),
    ],
)
def test_rocm_staged_hip_version_flags_and_extra_config_override(
    monkeypatch: pytest.MonkeyPatch,
    hip_version: tuple[int, int],
    prefer_ce: bool,
    expected_num_attrs: int,
    expected_flags: int,
) -> None:
    monkeypatch.setattr(ss.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(ss.envs, "VLLM_ROCM_MOONCAKE_STAGED", True)
    monkeypatch.setattr(
        ss, "_resolve_hip_batch_memcpy", lambda: (MagicMock(), hip_version)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # extra_config can explicitly override env var to False.
    svc_off = ss.MooncakeStoreService(
        MagicMock(), extra_config={"rocm_staged_transfer": False}
    )
    assert not svc_off.rocm_staged

    svc = ss.MooncakeStoreService(
        MagicMock(),
        extra_config={
            "rocm_put_stage_mb": 4,
            "rocm_get_stage_mb": 8,
            "rocm_prefer_ce": prefer_ce,
            "rocm_max_batch_descriptors": 512,
        },
    )
    assert svc.rocm_staged
    assert svc._put_stage_bytes == 4 * 1024 * 1024
    assert svc._get_stage_bytes == 8 * 1024 * 1024
    assert svc._max_batch_descriptors == 512
    assert svc._hip_num_attrs == expected_num_attrs
    assert svc._hip_flags == expected_flags


@pytest.mark.cpu_test
def test_flatten_contiguous_stage_addrs() -> None:
    gpu_np, stage_np, sz_np = ss._flatten_contiguous_stage_addrs(
        [[100, 200], [300]], [[16, 32], [64]], stage_base=1000
    )
    assert gpu_np.tolist() == [100, 200, 300]
    assert sz_np.tolist() == [16, 32, 64]
    assert stage_np.tolist() == [1000, 1016, 1048]

    empty_gpu, empty_stage, empty_sz = ss._flatten_contiguous_stage_addrs([], [], 1000)
    assert len(empty_gpu) == len(empty_stage) == len(empty_sz) == 0


@pytest.mark.cpu_test
def test_staged_put_get_chunking_group_ids_partial_fail_oversized_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[tuple[int, int, int, int]] = []
    fake_hip = _make_fake_hip_batch_memcpy(recorded)

    monkeypatch.setattr(ss.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(ss, "_resolve_hip_batch_memcpy", lambda: (fake_hip, (7, 16)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "Stream", _DummyStream)

    orig_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)

    store = _InMemoryMooncakeStore(fail_get_keys={"k1"})
    svc = ss.MooncakeStoreService(
        store,
        extra_config={
            "rocm_staged_transfer": True,
            "rocm_put_stage_mb": 1,
            "rocm_get_stage_mb": 1,
            "rocm_max_batch_descriptors": 3,
        },
    )
    # Shrink stage capacity to 64 bytes to force multi-chunk splitting and
    # oversized-key handling in a fast unit test.
    svc._put_stage_bytes = 64
    svc._get_stage_bytes = 64

    # 3 valid keys (24 + 24 + 32 bytes -> 2 chunks) plus 1 oversized key (80 B).
    src_a0 = torch.arange(0, 12, dtype=torch.uint8)
    src_a1 = torch.arange(12, 24, dtype=torch.uint8)
    src_b0 = torch.arange(40, 52, dtype=torch.uint8)
    src_b1 = torch.arange(52, 64, dtype=torch.uint8)
    src_c0 = torch.arange(100, 132, dtype=torch.uint8)
    src_big = torch.arange(0, 80, dtype=torch.uint8)

    rep = SimpleNamespace(
        preferred_segment="127.0.0.1:50051",
        replica_num=1,
        group_ids=["g0", "g1", "g2", "g_big"],
    )
    put_res = svc.put(
        ["k0", "k1", "k2", "k_big"],
        [
            [src_a0.data_ptr(), src_a1.data_ptr()],
            [src_b0.data_ptr(), src_b1.data_ptr()],
            [src_c0.data_ptr()],
            [src_big.data_ptr()],
        ],
        [[12, 12], [12, 12], [32], [80]],
        rep,
    )
    assert put_res == [0, 0, 0, -1]
    assert len(store.put_calls) == 2
    assert store.put_calls[0][0] == ["k0", "k1"]
    assert store.put_calls[0][1].group_ids == ["g0", "g1"]
    assert store.put_calls[0][1].preferred_segment == "127.0.0.1:50051"
    assert store.put_calls[1][0] == ["k2"]
    assert store.put_calls[1][1].group_ids == ["g2"]
    # First chunk had 4 slices with max_batch_descriptors=3 -> split into (3, 1).
    assert [c[0] for c in recorded[:2]] == [3, 1]
    assert all(c[2] == ss._HIP_MEMCPY_FLAG_EXT_PREFER_CE for c in recorded)

    # Staged GET: k1 fails in store, k_big exceeds stage -> k0 and k2 copied
    # bit-exact while k1's destination remains untouched.
    dst_a0 = torch.full((12,), 0xFF, dtype=torch.uint8)
    dst_a1 = torch.full((12,), 0xFF, dtype=torch.uint8)
    dst_b0 = torch.full((12,), 0xAA, dtype=torch.uint8)
    dst_b1 = torch.full((12,), 0xAA, dtype=torch.uint8)
    dst_c0 = torch.full((32,), 0xFF, dtype=torch.uint8)
    dst_big = torch.full((80,), 0xBB, dtype=torch.uint8)

    get_res = svc.get(
        ["k0", "k1", "k2", "k_big"],
        [
            [dst_a0.data_ptr(), dst_a1.data_ptr()],
            [dst_b0.data_ptr(), dst_b1.data_ptr()],
            [dst_c0.data_ptr()],
            [dst_big.data_ptr()],
        ],
        [[12, 12], [12, 12], [32], [80]],
    )
    assert get_res == [24, -1, 32, -1]
    assert torch.equal(dst_a0, src_a0)
    assert torch.equal(dst_a1, src_a1)
    assert torch.equal(dst_b0, torch.full((12,), 0xAA, dtype=torch.uint8))
    assert torch.equal(dst_b1, torch.full((12,), 0xAA, dtype=torch.uint8))
    assert torch.equal(dst_c0, src_c0)
    assert torch.equal(dst_big, torch.full((80,), 0xBB, dtype=torch.uint8))

    # close() unregisters both put and get staging buffers and is idempotent.
    assert len(store.registered) == 2
    svc.close()
    assert len(store.registered) == 0
    assert len(store.unregistered) == 2
    svc.close()
    assert len(store.unregistered) == 2


@pytest.mark.cpu_test
def test_run_hip_batch_copy_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[tuple[int, int, int, int]] = []
    fake_hip = _make_fake_hip_batch_memcpy(recorded, fail_on_call=1)
    monkeypatch.setattr(ss, "_resolve_hip_batch_memcpy", lambda: (fake_hip, (7, 16)))

    with pytest.raises(RuntimeError, match="hipMemcpyBatchAsync failed: err=7"):
        ss._run_hip_batch_copy(
            np.asarray([100, 200], dtype=np.uint64),
            np.asarray([300, 400], dtype=np.uint64),
            np.asarray([16, 16], dtype=np.uint64),
            stream_handle=0,
            src_access_order=ss._HIP_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            num_attrs=1,
            flags=0,
            max_batch_descriptors=8,
        )


@pytest.mark.cpu_test
def test_worker_register_kv_caches_skips_device_buffers_when_rocm_staged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ss.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(ss, "_resolve_hip_batch_memcpy", lambda: (MagicMock(), (7, 16)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    worker = object.__new__(mooncake_store_worker.MooncakeStoreWorker)
    worker.store = MagicMock()
    worker.store.register_buffer.return_value = 0
    worker.store_service = ss.MooncakeStoreService(
        worker.store, extra_config={"rocm_staged_transfer": True}
    )
    worker._capacity_only = False
    worker._reuse_pd_transfer_engine = False
    worker.can_put = False
    worker.kv_send_thread = None
    worker.kv_recv_threads = []
    worker.num_recv_threads = 0
    worker._device_regions = {}
    worker._released_regions = set()

    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
    )
    dev_group = make_kv_cache_group(["layer_dev"], spec, host_resident=False)
    host_group = make_kv_cache_group(["layer_host"], spec, host_resident=True)
    worker._kv_cache_groups = [dev_group, host_group]
    worker._kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(size=0, layers=["layer_dev"], layer_stride=0, block_stride=0),
            KVCacheTensor(
                size=0, layers=["layer_host"], layer_stride=0, block_stride=0
            ),
        ],
        kv_cache_groups=[dev_group, host_group],
        hisparse_host_num_blocks=2,
    )
    dev_layout = MagicMock()
    host_layout = MagicMock()
    worker.token_dbs = [
        SimpleNamespace(store_layout=dev_layout),
        SimpleNamespace(store_layout=host_layout),
    ]

    dev_tensor = torch.zeros((4, 8), dtype=torch.float16)
    host_tensor = torch.zeros((2, 8), dtype=torch.float16)
    worker.register_kv_caches({"layer_dev": dev_tensor, "layer_host": host_tensor})

    # Device KV buffer was NOT registered with Mooncake; host KV buffer WAS.
    worker.store.register_buffer.assert_called_once_with(
        host_tensor.data_ptr(), host_tensor.untyped_storage().nbytes()
    )
    assert worker._device_regions == {}
    dev_layout.register_kv_caches.assert_called_once()
    host_layout.register_kv_caches.assert_called_once()


@pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="Requires live ROCm GPU with hipMemcpyBatchAsync",
)
def test_rocm_staged_live_gpu_roundtrip() -> None:
    store = _InMemoryMooncakeStore()
    svc = ss.MooncakeStoreService(
        store,
        extra_config={
            "rocm_staged_transfer": True,
            "rocm_put_stage_mb": 1,
            "rocm_get_stage_mb": 1,
            "rocm_max_batch_descriptors": 4,
        },
    )
    assert svc.rocm_staged
    try:
        src = [
            torch.randint(0, 255, (4096,), dtype=torch.uint8, device="cuda")
            for _ in range(6)
        ]
        dst = [torch.zeros_like(t) for t in src]

        put_res = svc.put(
            ["gpu_k0", "gpu_k1"],
            [
                [src[0].data_ptr(), src[1].data_ptr(), src[2].data_ptr()],
                [src[3].data_ptr(), src[4].data_ptr(), src[5].data_ptr()],
            ],
            [[4096, 4096, 4096], [4096, 4096, 4096]],
            SimpleNamespace(),
        )
        assert put_res == [0, 0]

        get_res = svc.get(
            ["gpu_k0", "gpu_k1"],
            [
                [dst[0].data_ptr(), dst[1].data_ptr(), dst[2].data_ptr()],
                [dst[3].data_ptr(), dst[4].data_ptr(), dst[5].data_ptr()],
            ],
            [[4096, 4096, 4096], [4096, 4096, 4096]],
        )
        assert get_res == [12288, 12288]
        for s_t, d_t in zip(src, dst, strict=True):
            assert torch.equal(s_t, d_t)
    finally:
        svc.close()
        assert len(store.registered) == 0
