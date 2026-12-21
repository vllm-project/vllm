# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import subprocess
import sys
import threading

import numpy as np
import pytest
import torch

from vllm.utils import torch_utils
from vllm.utils.torch_utils import (
    DEFAULT_MM_PROCESSOR_NUM_THREADS,
    OMP_NUM_THREADS_SET_BY_VLLM,
    LayerName,
    async_tensor_h2d,
    available_cpu_count,
    common_broadcastable_dtype,
    current_stream,
    get_kv_cache_torch_dtype,
    is_lossless_cast,
    mm_processor_omp_num_threads,
    set_default_torch_dtype,
    set_default_torch_num_threads,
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


def test_mm_processor_omp_num_threads_auto_caps_and_reserves_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic MM thread budget uses at most half of usable CPUs split across
    API processes, capped at `DEFAULT_MM_PROCESSOR_NUM_THREADS`."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv(OMP_NUM_THREADS_SET_BY_VLLM, raising=False)

    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: 64)
    assert mm_processor_omp_num_threads(1) == DEFAULT_MM_PROCESSOR_NUM_THREADS
    assert mm_processor_omp_num_threads(8) == 4
    assert mm_processor_omp_num_threads(16) == 2
    assert mm_processor_omp_num_threads(64) == 1

    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: 16)
    assert mm_processor_omp_num_threads(1) == 4
    assert mm_processor_omp_num_threads(2) == 4
    assert mm_processor_omp_num_threads(4) == 2

    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: 4)
    assert mm_processor_omp_num_threads(1) == 2
    assert mm_processor_omp_num_threads(2) == 1


def test_mm_processor_omp_num_threads_respects_user_omp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User-set `OMP_NUM_THREADS` wins; vLLM's internal worker value does not."""
    monkeypatch.delenv(OMP_NUM_THREADS_SET_BY_VLLM, raising=False)
    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: 16)

    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert mm_processor_omp_num_threads(1) == 3

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert mm_processor_omp_num_threads(1) == 1

    monkeypatch.setenv("OMP_NUM_THREADS", "0")
    assert mm_processor_omp_num_threads(1) == 1

    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    monkeypatch.setenv(OMP_NUM_THREADS_SET_BY_VLLM, "1")
    assert mm_processor_omp_num_threads(1) == DEFAULT_MM_PROCESSOR_NUM_THREADS

    monkeypatch.delenv(OMP_NUM_THREADS_SET_BY_VLLM, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "not-an-int")
    assert mm_processor_omp_num_threads(1) == DEFAULT_MM_PROCESSOR_NUM_THREADS


def test_set_default_torch_num_threads_restores_after_exception(
    restore_torch_threads,
) -> None:
    torch.set_num_threads(1)
    with (
        pytest.raises(RuntimeError, match="expected failure"),
        set_default_torch_num_threads(4),
    ):
        assert torch.get_num_threads() == 4
        raise RuntimeError("expected failure")
    assert torch.get_num_threads() == 1


def test_set_default_torch_num_threads_failed_entry_and_nested_scope(
    restore_torch_threads,
) -> None:
    torch.set_num_threads(2)
    with pytest.raises(RuntimeError), set_default_torch_num_threads(0):
        pytest.fail("invalid thread count entered the scope")

    with set_default_torch_num_threads(4):
        assert torch.get_num_threads() == 4
        with set_default_torch_num_threads(1):
            assert torch.get_num_threads() == 1
        assert torch.get_num_threads() == 4
        with pytest.raises(RuntimeError), set_default_torch_num_threads(0):
            pytest.fail("invalid nested thread count entered the scope")
        assert torch.get_num_threads() == 4
    assert torch.get_num_threads() == 2


@pytest.mark.parametrize("omp", ["0", "-1"])
def test_set_default_torch_num_threads_nonpositive_omp(
    restore_torch_threads, monkeypatch: pytest.MonkeyPatch, omp: str
) -> None:
    torch.set_num_threads(2)
    monkeypatch.setenv("OMP_NUM_THREADS", omp)
    with set_default_torch_num_threads():
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == 2


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux fork")
def test_set_default_torch_num_threads_fork_does_not_inherit_parent_scopes():
    # Use an isolated process so no initialized CUDA or OpenMP work from pytest
    # is inherited by the forked child.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import multiprocessing as mp
import torch
from vllm.utils.torch_utils import set_default_torch_num_threads

def child():
    torch.set_num_threads(2)
    with set_default_torch_num_threads(3):
        assert torch.get_num_threads() == 3
    assert torch.get_num_threads() == 2

torch.set_num_threads(2)
with set_default_torch_num_threads(1):
    p = mp.get_context("fork").Process(target=child)
    p.start()
    p.join(timeout=15)
    if p.is_alive():
        p.kill()
        p.join()
    assert p.exitcode == 0, p.exitcode
    assert torch.get_num_threads() == 1
assert torch.get_num_threads() == 2
""",
        ],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize("exit_order", ["a_first", "b_first"])
def test_set_default_torch_num_threads_interleaved_exit_orders(
    restore_torch_threads, exit_order: str
) -> None:
    """Overlapping 4-thread MM preprocessing and 1-thread scopes (e.g. audio
    resampling) must restore the baseline thread count regardless of exit order."""
    torch.set_num_threads(1)
    a_entered = threading.Event()
    b_entered = threading.Event()
    first_exited = threading.Event()
    observed: dict[str, int] = {}

    def thread_a() -> None:
        with set_default_torch_num_threads(4):
            observed["a_in"] = torch.get_num_threads()
            a_entered.set()
            assert b_entered.wait(timeout=5)
            if exit_order == "b_first":
                assert first_exited.wait(timeout=5)
        if exit_order == "a_first":
            first_exited.set()

    def thread_b() -> None:
        assert a_entered.wait(timeout=5)
        with set_default_torch_num_threads(1):
            observed["b_in"] = torch.get_num_threads()
            b_entered.set()
            if exit_order == "a_first":
                assert first_exited.wait(timeout=5)
        if exit_order == "b_first":
            first_exited.set()

    ta = threading.Thread(target=thread_a)
    tb = threading.Thread(target=thread_b)
    ta.start()
    tb.start()
    ta.join(timeout=10)
    tb.join(timeout=10)
    assert not ta.is_alive() and not tb.is_alive()

    assert observed["a_in"] == 4
    assert observed["b_in"] == 1
    assert torch.get_num_threads() == 1

    # Subsequent scope still applies and restores cleanly.
    with set_default_torch_num_threads(4):
        assert torch.get_num_threads() == 4
    assert torch.get_num_threads() == 1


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
