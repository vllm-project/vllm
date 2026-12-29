# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import builtins
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    OMP_NUM_THREADS_SET_BY_VLLM,
    LayerName,
    _cgroup_cpu_limit,
    _current_stream_tls,
    async_tensor_h2d,
    aux_stream,
    available_cpu_count,
    cached_unpooled_stream,
    common_broadcastable_dtype,
    current_stream,
    get_kv_cache_torch_dtype,
    is_lossless_cast,
    new_unpooled_stream,
    set_default_torch_dtype,
    set_random_seed,
    set_torch_threads_for_runtime,
    startup_omp_num_threads,
    weak_ref_tensors,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_weak_ref_tensors_does_not_keep_nested_tensors_alive() -> None:
    # CUDA graph wrappers weak-ref model outputs such as
    # (hidden_states, [aux_hidden_states, ...]); no tensor may stay pinned.
    # Inductor graph partition outputs can also carry hoisted LayerNames.
    hidden, aux = (torch.empty(1 << 20, device="cuda") for _ in range(2))
    layer_name = LayerName("model.layers.0.self_attn.attn")
    out = weak_ref_tensors((hidden, [aux], 3, layer_name))
    assert isinstance(out, tuple)
    weak_hidden, weak_list, size, name = out
    assert isinstance(weak_list, list) and size == 3 and name is layer_name
    assert weak_hidden.data_ptr() == hidden.data_ptr()
    assert weak_list[0].data_ptr() == aux.data_ptr()
    nbytes = hidden.nbytes + aux.nbytes
    allocated = torch.accelerator.memory_allocated()
    del hidden, aux
    assert torch.accelerator.memory_allocated() == allocated - nbytes


def test_weak_ref_tensors_rejects_unknown_nested_types() -> None:
    with pytest.raises(ValueError):
        weak_ref_tensors((1, [None]))


def test_nvfp4_4over6_cache_dtype() -> None:
    from vllm.config.cache import CacheConfig
    from vllm.v1.kv_cache_interface import (
        KVQuantMode,
        get_kv_quant_mode,
        is_quantized_kv_cache,
    )

    cache_config = CacheConfig(cache_dtype="nvfp4_4over6")

    assert cache_config.cache_dtype == "nvfp4_4over6"
    assert get_kv_cache_torch_dtype(cache_config.cache_dtype) == torch.uint8
    assert is_quantized_kv_cache(cache_config.cache_dtype)
    assert get_kv_quant_mode(cache_config.cache_dtype) == KVQuantMode.NVFP4


def test_set_default_torch_dtype_restores_dtype_after_exception() -> None:
    original_dtype = torch.get_default_dtype()

    with (
        pytest.raises(RuntimeError, match="expected failure"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        assert torch.get_default_dtype() == torch.bfloat16
        raise RuntimeError("expected failure")

    assert torch.get_default_dtype() == original_dtype


@pytest.mark.parametrize(
    ("src_dtype", "tgt_dtype", "expected_result"),
    [
        # Different precision_levels
        (torch.bool, torch.int8, True),
        (torch.bool, torch.float16, True),
        (torch.bool, torch.complex32, True),
        (torch.int64, torch.bool, False),
        (torch.int64, torch.float16, True),
        (torch.int64, torch.complex32, True),
        (torch.float64, torch.bool, False),
        (torch.float64, torch.int8, False),
        (torch.float64, torch.complex32, True),
        (torch.complex128, torch.bool, False),
        (torch.complex128, torch.int8, False),
        (torch.complex128, torch.float16, False),
        # precision_level=0
        (torch.bool, torch.bool, True),
        # precision_level=1
        (torch.int8, torch.int16, True),
        (torch.int16, torch.int8, False),
        (torch.uint8, torch.int8, False),
        (torch.int8, torch.uint8, False),
        # precision_level=2
        (torch.float16, torch.float32, True),
        (torch.float32, torch.float16, False),
        (torch.bfloat16, torch.float32, True),
        (torch.float32, torch.bfloat16, False),
        # precision_level=3
        (torch.complex32, torch.complex64, True),
        (torch.complex64, torch.complex32, False),
    ],
)
def test_is_lossless_cast(src_dtype, tgt_dtype, expected_result):
    assert is_lossless_cast(src_dtype, tgt_dtype) == expected_result


@pytest.mark.parametrize(
    ("dtypes", "expected_result"),
    [
        ([torch.bool], torch.bool),
        ([torch.bool, torch.int8], torch.int8),
        ([torch.bool, torch.int8, torch.float16], torch.float16),
        ([torch.bool, torch.int8, torch.float16, torch.complex32], torch.complex32),  # noqa: E501
        # Neither is a lossless cast target for the other
        ([torch.float16, torch.bfloat16], torch.bfloat16),
        ([torch.bfloat16, torch.float16], torch.bfloat16),
        ([torch.bfloat16, torch.float8_e4m3fn], torch.bfloat16),
    ],
)
def test_common_broadcastable_dtype(dtypes, expected_result):
    assert common_broadcastable_dtype(dtypes) == expected_result


def _test_stream_thread(main_expected_stream: torch.cuda.Stream):
    import threading

    child_stream = torch.cuda.Stream()
    thread_stream_ready = threading.Event()
    thread_can_exit = threading.Event()

    def child_thread_func():
        with torch.cuda.stream(child_stream):
            thread_stream_ready.set()
            thread_can_exit.wait(timeout=10)

    child_thread = threading.Thread(target=child_thread_func)
    child_thread.start()

    try:
        assert thread_stream_ready.wait(timeout=5), (
            "Child thread failed to enter stream context in time"
        )

        main_current_stream = current_stream()

        assert main_current_stream != child_stream, (
            "Main thread's current_stream was contaminated by child thread"
        )
        assert main_current_stream == main_expected_stream, (
            f"Main thread's stream changed unexpectedly. "
            f"Expected {main_expected_stream}, got {main_current_stream}"
        )

        thread_can_exit.set()

    finally:
        child_thread.join(timeout=5)
        if child_thread.is_alive():
            pytest.fail("Child thread failed to exit properly")


def test_current_stream_multithread():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    main_dedicated_stream = current_stream()

    assert main_dedicated_stream.cuda_stream != 0, (
        "ROCm/CUDA should create a dedicated stream, not use default stream (0x0)"
    )

    main_stream_again = current_stream()
    assert main_stream_again == main_dedicated_stream, (
        "Multiple calls to current_stream should return the same dedicated stream"
    )

    _test_stream_thread(main_dedicated_stream)


@pytest.fixture
def restore_torch_threads(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    original = torch.get_num_threads()
    yield
    torch.set_num_threads(original)


def test_startup_omp_num_threads_divides_between_local_workers():
    """Workers share the node's usable CPUs rather than each taking them all."""
    available = available_cpu_count()
    if available < 4:
        pytest.skip("needs at least 4 usable CPUs")
    assert startup_omp_num_threads(1) == available
    assert startup_omp_num_threads(2) == available // 2
    # Never zero, however many workers share the node.
    assert startup_omp_num_threads(available * 4) == 1


def test_set_torch_threads_for_runtime(restore_torch_threads):
    torch.set_num_threads(max(2, available_cpu_count()))
    set_torch_threads_for_runtime()
    assert torch.get_num_threads() == 1


def test_runtime_threads_respect_user_omp_num_threads(
    restore_torch_threads, monkeypatch: pytest.MonkeyPatch
):
    """An externally-set OMP_NUM_THREADS is the user's choice; leave it alone."""
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    torch.set_num_threads(3)
    set_torch_threads_for_runtime()
    assert torch.get_num_threads() == 3


def test_runtime_threads_override_vllm_set_omp_num_threads(
    restore_torch_threads, monkeypatch: pytest.MonkeyPatch
):
    """The value vLLM picked for worker startup is dropped once serving starts."""
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setenv(OMP_NUM_THREADS_SET_BY_VLLM, "1")
    torch.set_num_threads(3)
    set_torch_threads_for_runtime()
    assert torch.get_num_threads() == 1


def _patch_cgroup_fs(
    monkeypatch: pytest.MonkeyPatch, proc_cgroup: Path, cgroup_root: Path
) -> None:
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if isinstance(file, str):
            norm = file.replace("\\", "/")
            if norm == "/proc/self/cgroup":
                return real_open(proc_cgroup, *args, **kwargs)
            if norm.startswith("/sys/fs/cgroup"):
                rel = norm.removeprefix("/sys/fs/cgroup").lstrip("/")
                return real_open(cgroup_root / rel, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)


def test_cgroup_cpu_limit_v1_combined_mount_and_hierarchy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cgroup v1 co-mounted `cpu,cpuacct` quotas are detected at the mount root
    and tightened along the hierarchy."""
    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text("5:cpu,cpuacct:/kubepods/pod1/c1\n")

    mount = tmp_path / "cpu,cpuacct"
    mount.mkdir()
    (mount / "cpu.cfs_quota_us").write_text("1600000\n")
    (mount / "cpu.cfs_period_us").write_text("100000\n")

    _patch_cgroup_fs(monkeypatch, proc_cgroup, tmp_path)
    assert _cgroup_cpu_limit() == 16.0

    pod_dir = mount / "kubepods" / "pod1"
    pod_dir.mkdir(parents=True)
    (pod_dir / "cpu.cfs_quota_us").write_text("800000\n")
    (pod_dir / "cpu.cfs_period_us").write_text("100000\n")

    assert _cgroup_cpu_limit() == 8.0


def test_cgroup_cpu_limit_v2_root_and_hierarchy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cgroup v2 quotas at `/sys/fs/cgroup/cpu.max` are detected even when
    `/proc/self/cgroup` lists a nested host path, and tightened down-tree."""
    proc_cgroup = tmp_path / "proc_cgroup"
    proc_cgroup.write_text("0::/kubepods/pod1/c1\n")

    (tmp_path / "cpu.max").write_text("1200000 100000\n")

    _patch_cgroup_fs(monkeypatch, proc_cgroup, tmp_path)
    assert _cgroup_cpu_limit() == 12.0

    pod_dir = tmp_path / "kubepods" / "pod1"
    pod_dir.mkdir(parents=True)
    (pod_dir / "cpu.max").write_text("600000 100000\n")

    assert _cgroup_cpu_limit() == 6.0


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_async_tensor_h2d_staging(device):
    """Staging must preserve values while normalizing dtype and layout."""
    # Non-contiguous source with a dtype conversion: would previously sync.
    src = torch.arange(12, dtype=torch.int64).reshape(3, 4).T
    result = async_tensor_h2d(src, device=device, dtype=torch.int32)
    assert result.dtype == torch.int32
    assert result.is_contiguous()
    assert torch.equal(result.cpu(), src.to(torch.int32))

    # numpy and list sources still work.
    assert torch.equal(
        async_tensor_h2d(np.arange(4, dtype=np.int64), device=device),
        torch.arange(4, device=device),
    )
    assert torch.equal(
        async_tensor_h2d([1, 2, 3], device=device, dtype=torch.int32),
        torch.tensor([1, 2, 3], dtype=torch.int32, device=device),
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_new_unpooled_stream_is_not_a_pooled_stream() -> None:
    device = torch.device("cuda", torch.accelerator.current_device_index())
    streams = [new_unpooled_stream(device) for _ in range(40)]
    assert all(stream.device == device for stream in streams)
    handles = {stream.native_handle for stream in streams}
    assert len(handles) == len(streams)
    pooled = {torch.cuda.Stream().native_handle for _ in range(64)}
    assert not handles & pooled


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_aux_stream_is_not_a_pooled_stream(monkeypatch) -> None:
    """aux_stream() must live outside torch's stream pool so work forked onto it
    cannot collide with pooled streams."""
    monkeypatch.setattr("vllm.utils.torch_utils._aux_stream", None)
    stream = aux_stream()
    assert stream is not None
    assert aux_stream() is stream
    pooled = {torch.cuda.Stream().native_handle for _ in range(64)}
    assert stream.native_handle not in pooled


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_current_stream_is_not_a_pooled_stream() -> None:
    prev_tls = getattr(_current_stream_tls, "value", None)
    prev_cuda = torch.cuda.current_stream()
    _current_stream_tls.value = None
    try:
        stream = current_stream()
        assert current_stream() is stream
        pooled = {torch.cuda.Stream().native_handle for _ in range(64)}
        assert stream.native_handle not in pooled
        _current_stream_tls.value = None
        assert current_stream() is stream
    finally:
        torch.cuda.set_stream(prev_cuda)
        _current_stream_tls.value = prev_tls


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_graph_capture_stream_is_not_a_pooled_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.distributed.parallel_state as ps

    group = ps.GroupCoordinator.__new__(ps.GroupCoordinator)
    group.device_communicator = None
    for attr in ("_TP", "_PP", "_DP"):
        monkeypatch.setattr(ps, attr, group)

    prev_tls = getattr(_current_stream_tls, "value", None)
    prev_cuda = torch.cuda.current_stream()
    try:
        device = torch.device("cuda", torch.accelerator.current_device_index())
        pooled = {torch.cuda.Stream(device=device).native_handle for _ in range(64)}
        streams = []
        for i in range(40):
            target = torch.device("cuda") if i % 2 == 0 else device
            with ps.graph_capture(device=target) as ctx:
                streams.append(ctx.stream)
        assert all(s is streams[0] for s in streams)
        with group.graph_capture() as fallback_ctx:
            assert fallback_ctx.stream is streams[0]
        assert streams[0].native_handle not in pooled
        assert streams[0].native_handle != current_stream().native_handle
        shared_aux = aux_stream()
        assert shared_aux is not None
        assert streams[0].native_handle != shared_aux.native_handle
    finally:
        torch.cuda.set_stream(prev_cuda)
        _current_stream_tls.value = prev_tls


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_mxfp4_cutedsl_aux_stream_is_cached_and_unpooled() -> None:
    device = torch.device("cuda", torch.accelerator.current_device_index())
    stream = cached_unpooled_stream("flashinfer_cutedsl_mxfp4_moe", device)
    assert stream is cached_unpooled_stream(
        "flashinfer_cutedsl_mxfp4_moe", torch.device("cuda")
    )
    pooled = {torch.cuda.Stream(device=device).native_handle for _ in range(64)}
    others = (
        aux_stream(),
        cached_unpooled_stream("current", device),
        cached_unpooled_stream("graph_capture", device),
    )
    assert stream.native_handle not in pooled
    assert all(
        other is not None and stream.native_handle != other.native_handle
        for other in others
    )


def test_set_random_seed_differs_per_data_parallel_index():
    """Unseeded requests draw from the global RNGs; DP engines sharing the engine
    seed must get distinct, reproducible streams, and index 0 keeps the seed."""

    def draws(*args):
        set_random_seed(*args)
        return np.random.randint(2**31, size=4).tolist(), torch.rand(4).tolist()

    assert draws(42, 0) == draws(42)
    assert draws(42, 1) == draws(42, 1)
    assert len({str(draws(42, i)) for i in range(4)}) == 4
    assert draws(42, 1) != draws(43, 1)
