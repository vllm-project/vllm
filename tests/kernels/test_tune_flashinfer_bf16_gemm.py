# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Throttle-aware profiling of tools/tune_flashinfer_bf16_gemm.py: FlashInfer's
v1 autotuner with only its per-tactic timing replaced."""

import importlib.util
from pathlib import Path

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="FlashInfer mm_bf16(backend='auto') needs an SM100-family GPU",
)

N, K, BUCKETS = 256, 1024, (1, 8, 12)
# As the script tunes and vLLM looks up: every bucket is its own key, so 12 is
# not folded into FlashInfer's default bucket 16.
BUCKET_KEYS = {
    "tuning_buckets": BUCKETS,
    "round_up": True,
    "use_custom_bucket_mapper": True,
}


@pytest.fixture
def tune():
    path = Path(__file__).parents[2] / "tools" / "tune_flashinfer_bf16_gemm.py"
    spec = importlib.util.spec_from_file_location("tune_flashinfer_bf16_gemm", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tuner():
    from flashinfer.autotuner import AutoTuner

    tuner = AutoTuner.get()
    tuner.clear_cache()
    yield tuner
    tuner.clear_cache()


class FakeClock:
    """SmClock stand-in: confirms the clock `confirmed` times, then never."""

    max_mhz = 2000

    def __init__(self, confirmed: int = 1 << 30) -> None:
        self.confirmed = confirmed
        self.waits = 0
        self.samples = 0

    def wait(self) -> bool:
        self.waits += 1
        return self.waits <= self.confirmed

    def state(self) -> tuple[int, int]:
        return 1200, 0x4


def _mm(m: int) -> None:
    from flashinfer import mm_bf16

    a = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    mm_bf16(a, w.T, None, pdl=True, out_dtype=torch.bfloat16, backend="auto")
    torch.accelerator.synchronize()


def test_every_sample_follows_a_confirmed_clock(tune, tuner, tmp_path):
    """Every timed sample comes after a clock wait, all requested samples are
    taken, and the winners are FlashInfer's v1 JSON entries."""
    from flashinfer import autotune

    clock = FakeClock()
    calls = []
    profile = tuner.__class__._profile_single_kernel
    out = tmp_path / "tune.json"
    with (
        torch.inference_mode(),
        tune.throttle_aware_profiling(clock),
        autotune(tune_mode=True, cache=str(out), **BUCKET_KEYS),
    ):
        replaced = tuner.__class__._profile_single_kernel
        assert replaced is not profile

        def counting(self, *args, **kwargs):
            calls.append(clock.samples)
            return replaced(self, *args, **kwargs)

        tuner.__class__._profile_single_kernel = counting
        try:
            _mm(max(BUCKETS))
        finally:
            tuner.__class__._profile_single_kernel = replaced
        tuner.save_configs(str(out))
    assert tuner.__class__._profile_single_kernel is profile  # restored
    assert calls and clock.samples > 0
    assert clock.waits == clock.samples
    assert tune.measured_points(str(out)) >= {(N, K, m) for m in BUCKETS}


def test_unconfirmed_clock_saves_no_winner(tune, tuner, tmp_path):
    """A sample without a confirmed clock stops the comparison: the exception
    gets through FlashInfer's per-tactic handler and that M bucket has no
    winner, while a bucket compared before keeps its winner."""
    from flashinfer import autotune

    out = tmp_path / "tune.json"
    clock = FakeClock()
    with (
        torch.inference_mode(),
        tune.throttle_aware_profiling(clock),
        autotune(tune_mode=True, cache=str(out), tuning_buckets=(1,)),
    ):
        _mm(1)
        tuner.save_configs(str(out))
    assert tune.measured_points(str(out)) == {(N, K, 1)}

    clock = FakeClock(confirmed=3)
    with (
        torch.inference_mode(),
        tune.throttle_aware_profiling(clock),
        autotune(tune_mode=True, cache=str(out), **BUCKET_KEYS),
    ):
        with pytest.raises(tune.ClockNotRecovered):
            _mm(max(BUCKETS))
        tuner.save_configs(str(out))
    assert clock.samples == 3
    assert tune.measured_points(str(out)) == {(N, K, 1)}


def test_tuned_file_is_used_without_retuning(tune, tuner, tmp_path):
    """FlashInfer's v1 autotuner uses the file as written (tuning again with it
    profiles nothing) and, after the multi-GPU merge, for serving lookups (every
    tuned point is a cache hit)."""
    from flashinfer import autotune

    out = tmp_path / "tune.json"
    with (
        torch.inference_mode(),
        tune.throttle_aware_profiling(FakeClock()),
        autotune(tune_mode=True, cache=str(out), **BUCKET_KEYS),
    ):
        _mm(max(BUCKETS))
        tuner.save_configs(str(out))
    merged = tmp_path / "merged.json"
    tune.merge_tuning_files([str(out)], str(merged))
    cls = tuner.__class__
    profile, search = cls._profile_single_kernel, cls.search_cache
    profiled, hits = [], []

    def counting_profile(self, *args, **kwargs):
        profiled.append(args[1])
        return profile(self, *args, **kwargs)

    def counting_search(self, *args, **kwargs):
        result = search(self, *args, **kwargs)
        hits.append(result[0])
        return result

    cls._profile_single_kernel, cls.search_cache = counting_profile, counting_search
    try:
        tuner.clear_cache()
        with (
            torch.inference_mode(),
            autotune(tune_mode=True, cache=str(out), **BUCKET_KEYS),
        ):
            for m in BUCKETS:
                _mm(m)
        assert profiled == []
        tuner.clear_cache()
        hits.clear()
        with (
            torch.inference_mode(),
            autotune(tune_mode=False, cache=str(merged), **BUCKET_KEYS),
        ):
            for m in BUCKETS:
                _mm(m)
        assert hits and all(hits)
    finally:
        cls._profile_single_kernel, cls.search_cache = profile, search


class FailingNvmlClock(FakeClock):
    """Confirms the clock 3 times, then its NVML read fails."""

    def wait(self) -> bool:
        if self.waits >= 3:
            import pynvml

            raise pynvml.NVMLError(pynvml.NVML_ERROR_UNKNOWN)
        return super().wait()


def test_nvml_error_saves_no_winner(tune, tuner, tmp_path):
    """An NVML error while waiting for the clock stops the comparison like an
    unconfirmed clock (FlashInfer would otherwise skip the tactic and cache
    another winner): ClockNotRecovered with the NVML error as its cause, and
    no winner for that M bucket."""
    import pynvml
    from flashinfer import autotune

    out = tmp_path / "tune.json"
    clock = FailingNvmlClock()
    with (
        torch.inference_mode(),
        tune.throttle_aware_profiling(clock),
        autotune(tune_mode=True, cache=str(out), tuning_buckets=(1,)),
    ):
        with pytest.raises(tune.ClockNotRecovered) as raised:
            _mm(1)
        tuner.save_configs(str(out))
    assert isinstance(raised.value.__cause__, pynvml.NVMLError)
    assert clock.samples == 3
    assert (N, K, 1) not in tune.measured_points(str(out))
