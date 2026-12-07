# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Throttle-aware profiling of tools/tune_flashinfer_bf16_gemm.py: FlashInfer's
v1 autotuner with only its per-tactic timing replaced."""

import importlib.util
import json
import os
import subprocess
import sys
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


# ---- winner validation -----------------------------------------------------

_EXPECTED = ("CublasltBf16GemmRunner", (1, 2, 3, 4, 5, 6, 7, 8))
_RAN = [
    ("chosen", "CublasltBf16GemmRunner", (1, 2, 3, 4, 5, 6, 7, 8), 0),
    ("ran", "CublasltBf16GemmRunner", (1, 2, 3, 4, 5, 6, 7, 8)),
    ("cublaslt_descriptor_used", True),
]


def test_check_execution_accepts_the_expected_tactic(tune):
    assert tune.check_execution(_EXPECTED, _RAN, 1e-4) == []
    # JSON lists and tuples compare equal
    assert (
        tune.check_execution(
            ("TGVRunner", [3]),
            [("chosen", "TGVRunner", (3,), 0), ("ran", "TGVRunner", (3,))],
            0.0,
        )
        == []
    )


@pytest.mark.parametrize(
    "events, rel_err, problem",
    [
        # missing cache entry: the lookup missed and the default tactic ran
        (
            [
                ("chosen", "CudnnBf16GemmRunner", -1, 1),
                ("ran", "CudnnBf16GemmRunner", -1),
            ],
            0.0,
            "cache miss",
        ),
        # silent runner substitution after the lookup (mm_bf16 replacing the winner)
        ([_RAN[0], ("ran", "CudnnBf16GemmRunner", -1)], 0.0, "ran instead"),
        # silent tactic substitution
        ([_RAN[0], ("ran", "CublasltBf16GemmRunner", -1)], 0.0, "ran instead"),
        # cuBLASLt fallback to its heuristic default
        (
            [*_RAN[:2], ("cublaslt_descriptor_used", False)],
            0.0,
            "rejected the descriptor",
        ),
        # profiling during the check
        ([*_RAN, ("profiled",)], 0.0, "profiling"),
        # wrong result
        (_RAN, 0.5, "relative error"),
        (_RAN, float("nan"), "relative error"),
    ],
)
def test_check_execution_reports_failures(tune, events, rel_err, problem):
    problems = tune.check_execution(_EXPECTED, events, rel_err)
    assert any(problem in p for p in problems), problems


def test_check_execution_reports_cudnn_fallback(tune):
    tactic = (7, ((9, 8), (12, 36)))
    expected = ("CudnnBf16GemmRunner", tactic)
    ok = [("chosen", *expected, 0), ("ran", *expected), ("cudnn_plan", 0, tactic)]
    assert tune.check_execution(expected, ok, 0.0) == []
    failed = [
        *ok,
        ("cudnn_failed", "RuntimeError: ... INVALID_DYNAMIC_SHAPE"),
        ("cudnn_fallback_graph",),
        ("cudnn_plan", -1, None),
    ]
    problems = tune.check_execution(expected, failed, 0.0)
    assert any("execution failed" in p for p in problems)
    assert any("default graph" in p for p in problems)
    other_plan = [*ok[:2], ("cudnn_plan", 0, (9, ((12, 1),)))]
    assert any(
        "executed plan" in p for p in tune.check_execution(expected, other_plan, 0.0)
    )


def _tune_into(tune, path):
    from flashinfer import autotune

    with (
        torch.inference_mode(),
        tune.throttle_aware_profiling(FakeClock()),
        autotune(tune_mode=True, **BUCKET_KEYS),
    ):
        _mm(max(BUCKETS))
    from flashinfer.autotuner import AutoTuner

    AutoTuner.get().save_configs(str(path))


def _operands():
    a = torch.randn(max(BUCKETS), K, device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.1
    return a, w


def test_validate_shape_accepts_fresh_winners(tune, tuner, tmp_path):
    """Every tuned point runs its winner with tuning off and is correct."""
    out = tmp_path / "tune.json"
    _tune_into(tune, out)
    entries = tune.tuned_entries(str(out))
    assert {(N, K, m) for m in BUCKETS} <= set(entries)
    a, w = _operands()
    assert tune.validate_shape(a, w, BUCKETS, entries) == []


def test_validate_shape_reports_a_missing_cache_entry(tune, tuner, tmp_path):
    """A point the autotuner has no entry for fails, even though mm_bf16 runs."""
    out = tmp_path / "tune.json"
    _tune_into(tune, out)
    entries = tune.tuned_entries(str(out))
    tuner.clear_cache()  # the winners are only in the file, which is not loaded
    a, w = _operands()
    invalid = tune.validate_shape(a, w, (8,), entries)
    assert [x["m"] for x in invalid] == [8]
    assert any("cache miss" in p for p in invalid[0]["problems"]), invalid


def test_validate_point_reports_a_wrong_result(tune, tuner, tmp_path, monkeypatch):
    out = tmp_path / "tune.json"
    _tune_into(tune, out)
    entries = tune.tuned_entries(str(out))
    a, w = _operands()
    real_mm = torch.mm
    monkeypatch.setattr(torch, "mm", lambda x, y: real_mm(x, y) * 2)  # the reference
    _, runner, tactic = entries[(N, K, 8)]
    problems = tune.validate_point(a, w, 8, (runner, tactic))
    assert any("relative error" in p for p in problems), problems


def _shapes_file(tmp_path, shapes=((N, K),)):
    path = tmp_path / "shapes.json"
    path.write_text(json.dumps([list(s) for s in shapes]))
    return path


def _validate_only(path, shapes_file, extra=()):
    script = Path(__file__).parents[2] / "tools" / "tune_flashinfer_bf16_gemm.py"
    return subprocess.run(
        [
            sys.executable,
            str(script),
            "--validate-only",
            "--buckets",
            ",".join(map(str, BUCKETS)),
            "--shapes-json",
            str(shapes_file),
            "--out",
            str(path),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )


def test_fresh_process_validation(tune, tuner, tmp_path):
    """A separate process loads the file with FlashInfer's load_configs and runs
    every point; a missing point fails it with a nonzero status."""
    out = tmp_path / "tune.json"
    shapes = _shapes_file(tmp_path)
    _tune_into(tune, out)
    good = _validate_only(out, shapes)
    assert good.returncode == 0, good.stdout + good.stderr
    assert "0 invalid" in good.stdout
    key = tune.tuned_entries(str(out))[(N, K, 12)][0]
    tune.drop_entries(str(out), {key})
    bad = _validate_only(out, shapes)
    assert bad.returncode != 0, bad.stdout + bad.stderr
    assert "INVALID M=12" in bad.stdout and "no entry" in bad.stdout


def test_fresh_process_validation_needs_every_expected_shape(tune, tuner, tmp_path):
    """The expected schedule comes from the shapes of the run, not from the file:
    a shape the file lacks entirely fails at every bucket."""
    out = tmp_path / "tune.json"
    _tune_into(tune, out)
    shapes = _shapes_file(tmp_path, [(N, K), (2 * N, K)])
    bad = _validate_only(out, shapes)
    assert bad.returncode != 0, bad.stdout + bad.stderr
    for m in BUCKETS:
        assert f"INVALID M={m} N={2 * N} K={K}" in bad.stdout
    assert "shape missing" in bad.stdout
    assert f"{len(BUCKETS)} invalid" in bad.stdout


def test_fresh_process_validation_rejects_an_empty_schedule(tune, tmp_path):
    """A file without entries, a missing file and a check without expected
    shapes all fail."""
    shapes = _shapes_file(tmp_path)
    empty = tmp_path / "empty.json"
    tune.write_tuning_file(str(empty), {"_metadata": {}})
    for path in (empty, tmp_path / "missing.json"):
        bad = _validate_only(path, shapes)
        assert bad.returncode != 0, bad.stdout + bad.stderr
        assert "no bf16 GEMM entries" in bad.stdout
    no_shapes = _shapes_file(tmp_path, [])
    bad = _validate_only(empty, no_shapes)
    assert bad.returncode != 0 and "no expected shapes" in bad.stdout
    script = Path(__file__).parents[2] / "tools" / "tune_flashinfer_bf16_gemm.py"
    unknown = subprocess.run(
        [sys.executable, str(script), "--validate-only", "--out", str(empty)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert unknown.returncode != 0 and "expected shapes" in unknown.stderr


class _TuneClock(FakeClock):
    wait_s = 0.0
    max_wait_s = 0.0
    min_confirmed_mhz = 2000

    def __init__(self, *args) -> None:
        super().__init__()


def _tune_args(out, buckets=BUCKETS):
    import argparse

    return argparse.Namespace(
        mtp=[], buckets=",".join(map(str, buckets)), out=str(out), worker=False, seed=""
    )


def test_invalid_winner_fails_the_run_and_is_tuned_again(
    tune, tuner, tmp_path, monkeypatch
):
    """A winner that fails validation is reported, left out of the file (so it
    counts as not measured) and the run exits nonzero; a rerun tunes it again."""
    monkeypatch.setattr(tune, "SmClock", _TuneClock)
    real_validate = tune.validate_point
    monkeypatch.setattr(
        tune,
        "validate_point",
        lambda a, w, m, expected: (
            ["injected"] if m == 8 else real_validate(a, w, m, expected)
        ),
    )
    out = tmp_path / "tune.json"
    args = _tune_args(out)
    with pytest.raises(SystemExit) as exit_info:
        tune.tune(args, [(N, K)])
    assert exit_info.value.code not in (0, None)
    assert tune.measured_points(str(out)) == {(N, K, 1), (N, K, 12)}
    invalid = json.loads((tmp_path / "tune.json.invalid.json").read_text())
    assert [(x["m"], x["problems"]) for x in invalid] == [(8, ["injected"])]

    # Rerun (a fresh tuner, as a new process): the point is tuned and validated.
    tuner.clear_cache()
    monkeypatch.setattr(tune, "validate_point", real_validate)
    tune.tune(args, [(N, K)])
    assert tune.measured_points(str(out)) == {(N, K, m) for m in BUCKETS}


def test_winners_are_saved_only_after_validation(tune, tuner, tmp_path, monkeypatch):
    """A run stopped between tuning a shape and validating it leaves the output
    as it was: the new winners do not count as measured, and the resumed run
    tunes them again, validates and saves them."""
    monkeypatch.setattr(tune, "SmClock", _TuneClock)
    out = tmp_path / "tune.json"
    tune.tune(_tune_args(out, (1, 12)), [(N, K)])  # validated earlier
    before = out.read_text()
    assert tune.measured_points(str(out)) == {(N, K, 1), (N, K, 12)}

    tuner.clear_cache()
    real_validate = tune.validate_shape
    stopped = []

    def interrupted(*args):
        stopped.append(args[2])
        raise KeyboardInterrupt  # a kill after tuning, before the check

    monkeypatch.setattr(tune, "validate_shape", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tune.tune(_tune_args(out), [(N, K)])
    assert stopped == [BUCKETS]  # M=8 was tuned
    assert out.read_text() == before
    assert (N, K, 8) not in tune.measured_points(str(out))

    tuner.clear_cache()  # the resumed run is a new process
    monkeypatch.setattr(tune, "validate_shape", real_validate)
    tune.tune(_tune_args(out), [(N, K)])
    assert tune.measured_points(str(out)) == {(N, K, m) for m in BUCKETS}


def test_rejected_winner_is_dropped_from_every_copy(tune, tuner, tmp_path):
    """A --gpus worker starts from the merge of everything validated so far, so
    a winner has copies in the output, the seed and several workers' parts. Once
    a worker rejects it, no copy counts as measured or is merged; a replacement
    validated later supersedes the rejection, a later pass of the same winner
    too."""
    out = tmp_path / "tune.json"
    _tune_into(tune, out)
    key = tune.tuned_entries(str(out))[(N, K, 8)][0]
    bad = json.loads(out.read_text())[key][:2]
    parts = tmp_path / "tune.json.parts"
    parts.mkdir()
    for name in ("seed.json", "part-0.json", "part-1.json"):
        (parts / name).write_text(out.read_text())
    tune.record_verdicts(str(parts / "part-1.json"), [(key, bad, False)])

    sources, logs = tune.known_sources(str(out))
    assert len(sources) == 4 and len(logs) == 1
    merged = tune.merged_configs(sources, logs)
    assert key not in merged
    assert tune.points_of(merged) >= {(N, K, 1), (N, K, 12)}
    assert (N, K, 8) not in tune.points_of(merged)
    final = tmp_path / "final.json"
    tune.merge_tuning_files(sources, str(final), logs)
    assert key not in json.loads(final.read_text())

    # Retuned to another tactic and validated, in an earlier-sorted part.
    replacement = [bad[0], -1 if bad[1] != -1 else 0]
    part0 = json.loads((parts / "part-0.json").read_text())
    part0[key] = replacement
    tune.write_tuning_file(str(parts / "part-0.json"), part0)
    tune.record_verdicts(str(parts / "part-0.json"), [(key, replacement, True)])
    assert tune.merged_configs(*tune.known_sources(str(out)))[key] == replacement

    # The rejected winner passing later (retuned to the same tactic) wins again.
    tune.record_verdicts(str(parts / "part-0.json"), [(key, bad, True)])
    assert tune.merged_configs(*tune.known_sources(str(out)))[key] == bad

    # Retuned to another runner (another key of the same point) and validated:
    # FlashInfer would look the old key up first, so it is not merged.
    other = key.replace(f"'{bad[0]}'", "'OtherRunner'")
    assert other != key and tune.point_of(other) == (N, K, 8)
    part0[other] = ["OtherRunner", 0]
    tune.write_tuning_file(str(parts / "part-0.json"), part0)
    tune.record_verdicts(str(parts / "part-0.json"), [(other, part0[other], True)])
    merged = tune.merged_configs(*tune.known_sources(str(out)))
    assert other in merged and key not in merged


_CORRUPT_M8 = """
import os

import flashinfer
from flashinfer.autotuner import AutoTuner

_mm_bf16 = flashinfer.mm_bf16


def mm_bf16(a, b, *args, **kwargs):
    out = _mm_bf16(a, b, *args, **kwargs)
    # A wrong result of M=8 of one shape, outside tuning: its winner fails.
    if a.shape[0] == 8 and b.shape[1] == {n} and not AutoTuner.get().is_tuning_mode:
        out = out * 2
    return out


flashinfer.mm_bf16 = mm_bf16
"""


@pytest.mark.skipif(torch.accelerator.device_count() < 2, reason="needs 2 GPUs")
def test_multi_gpu_resume_tunes_rejected_winners_again(tune, tmp_path):
    """--gpus 2 run in which a worker rejects a winner, then planted copies of
    that winner in the output and another worker's part, as earlier versions
    left them: the resumed run does not count it as measured, tunes it again
    and finishes with a complete, validated file."""
    script = Path(__file__).parents[2] / "tools" / "tune_flashinfer_bf16_gemm.py"
    shapes = _shapes_file(tmp_path, [(N, K), (2 * N, K)])
    out = tmp_path / "tune.json"
    command = [
        sys.executable,
        str(script),
        "--gpus",
        "2",
        "--shapes-json",
        str(shapes),
        "--buckets",
        ",".join(map(str, BUCKETS)),
        "--out",
        str(out),
    ]
    inject = tmp_path / "inject"
    inject.mkdir()
    (inject / "sitecustomize.py").write_text(_CORRUPT_M8.replace("{n}", str(N)))
    env = {**os.environ, "PYTHONPATH": str(inject)}
    first = subprocess.run(command, env=env, capture_output=True, text=True)
    assert first.returncode != 0, first.stdout + first.stderr
    assert "INVALID M=8 N=256 K=1024" in first.stdout + first.stderr
    parts = tmp_path / "tune.json.parts"
    sources, logs = tune.known_sources(str(out))
    rejected = [
        (key, value)
        for log in logs
        for key, value, ok, _ in json.loads(Path(log).read_text())
        if not ok
    ]
    assert len(rejected) == 1
    key, value = rejected[0]
    assert tune.point_of(key) == (N, K, 8)
    merged = tune.merged_configs(sources, logs)
    assert key not in merged and len(tune.points_of(merged)) == 5

    # Stale copies of the rejected winner in the output and in every part.
    stale = {"_metadata": merged["_metadata"], key: value}
    tune.write_tuning_file(str(out), stale)
    for part in parts.glob("part-*.json"):
        if part.name.count(".") == 1:
            data = json.loads(part.read_text())
            data[key] = value
            tune.write_tuning_file(str(part), data)

    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "5 of 6 points already measured" in second.stdout
    assert "0 invalid" in second.stdout
    assert not parts.exists()
    final = json.loads(out.read_text())
    assert sum(tune.point_of(x) is not None for x in final) == 2 * len(BUCKETS)
    assert tune.measured_points(str(out)) == {
        (n, K, m) for n in (N, 2 * N) for m in BUCKETS
    }
