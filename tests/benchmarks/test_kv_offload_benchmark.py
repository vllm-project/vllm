# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-free tests for the KV offload serving benchmark CLI and metrics."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "kv_offload"
sys.path.insert(0, str(BENCH_DIR))

import benchmark  # noqa: E402
import utils  # noqa: E402

pytestmark = pytest.mark.skip_global_cleanup


def _parse(argv: list[str]):
    return benchmark.build_parser().parse_args(argv)


def test_default_bench_seconds_is_the_standard_window():
    args = _parse(["--model", "dummy", "--gpu-gib", "1", "--cpu-gib", "2", "bench"])
    assert args.bench_seconds == benchmark.BENCH_MAX_SECONDS
    assert benchmark.BENCH_MAX_SECONDS == 420


def test_default_bench_selects_reload_decode():
    args = _parse(
        [
            "--model",
            "dummy",
            "--gpu-gib",
            "1",
            "--cpu-gib",
            "2",
            "bench",
        ]
    )
    specs = benchmark.select_scenarios(args)
    assert [spec.name for spec in specs] == ["reload-decode"]
    assert specs[0].profile == "constant"
    assert specs[0].request_rate == benchmark.RELOAD_REQUEST_RATE
    assert specs[0].prefix_tokens == benchmark.RELOAD_PREFIX_TOKENS
    assert specs[0].prefix_count == benchmark.RELOAD_PREFIX_COUNT
    assert specs[0].max_request_tokens() == 2576
    assert set(asdict(specs[0])) == {
        "name",
        "desc",
        "prefix_tokens",
        "isl_tokens",
        "output_tokens",
        "turns",
        "profile",
        "concurrency",
        "request_rate",
        "prefix_count",
    }


def test_run_request_rate_gets_default_prefix_count():
    args = _parse(
        [
            "--model",
            "dummy",
            "--gpu-gib",
            "1",
            "--cpu-gib",
            "2",
            "--request-rate",
            "1",
            "--prefix-tokens",
            "2048",
            "run",
        ]
    )
    spec = benchmark.select_scenarios(args)[0]
    assert spec.profile == "constant"
    assert spec.concurrency is None
    assert spec.prefix_count == utils.DEFAULT_PREFIX_COUNT
    assert utils.scenario_prefix_count(spec.prefix_count, spec.concurrency) == 256


def test_request_rate_keeps_constant_profile_with_concurrency():
    args = _parse(
        [
            "--model",
            "dummy",
            "--gpu-gib",
            "1",
            "--cpu-gib",
            "2",
            "--request-rate",
            "4",
            "--concurrency",
            "8",
            "bench",
            "--scenario",
            "fit-c16",
        ]
    )
    spec = benchmark.select_scenarios(args)[0]
    assert spec.profile == "constant"
    assert spec.request_rate == 4
    assert spec.concurrency == 8


def test_scenario_selection_and_intensity_overrides():
    args = _parse(
        [
            "--model",
            "dummy",
            "--request-rate",
            "4",
            "--prefix-tokens",
            "1024",
            "--prefix-count",
            "8",
            "--output-tokens",
            "128",
            "--gpu-gib",
            "0.5",
            "--cpu-gib",
            "1.5",
            "bench",
            "--scenario",
            "reload-decode",
            "fit-c16",
        ]
    )
    specs = benchmark.select_scenarios(args)
    assert [spec.name for spec in specs] == ["reload-decode", "fit-c16"]
    for spec in specs:
        assert spec.profile == "constant"
        assert spec.request_rate == 4
        assert spec.prefix_tokens == 1024
        assert spec.prefix_count == 8
        assert spec.output_tokens == 128


def test_full_bench_keeps_concurrent_suite():
    args = _parse(["--model", "dummy", "bench", "--full"])
    specs = benchmark.select_scenarios(args)
    assert [spec.name for spec in specs] == [
        spec.name for spec in benchmark.CONCURRENT_SCENARIOS
    ]
    assert "reload-decode" not in {spec.name for spec in specs}


def test_cpu_mode_uses_default_cpu_offloading_spec():
    config = benchmark.build_kv_transfer_config("cpu", benchmark.gib(2), None, "engine")
    assert config is not None
    extra = config["kv_connector_extra_config"]
    assert "spec_name" not in extra
    assert extra["cpu_bytes_to_use"] == benchmark.gib(2)
    assert "block_size" not in extra


def test_explicit_offload_block_size_is_written():
    config = benchmark.build_kv_transfer_config(
        "cpu", benchmark.gib(2), benchmark.BLOCK_SIZE, "engine"
    )
    assert config is not None
    assert config["kv_connector_extra_config"]["block_size"] == benchmark.BLOCK_SIZE


def test_tiering_and_fs_modes_set_tiering_spec(tmp_path: Path):
    tiering = benchmark.build_kv_transfer_config(
        "tiering", benchmark.gib(2), None, "engine"
    )
    assert tiering is not None
    assert tiering["kv_connector_extra_config"]["spec_name"] == "TieringOffloadingSpec"
    assert "secondary_tiers" not in tiering["kv_connector_extra_config"]

    fs_options = benchmark.FsOptions(tmp_path / "bench-scratch", 4, 4)
    fs_config = benchmark.build_kv_transfer_config(
        "fs", benchmark.gib(2), 1024, "engine", fs_options
    )
    assert fs_config is not None
    extra = fs_config["kv_connector_extra_config"]
    assert extra["spec_name"] == "TieringOffloadingSpec"
    assert extra["block_size"] == 1024
    assert extra["secondary_tiers"][0]["type"] == "fs"


def test_gpu_mode_requires_only_gpu_gib():
    parser = benchmark.build_parser()
    args = parser.parse_args(
        ["--model", "dummy", "--mode", "gpu", "--gpu-gib", "1", "bench"]
    )
    benchmark._require_runtime_args(parser, args)
    config = benchmark.build_kv_transfer_config("gpu", 0, None, "engine")
    assert config is None


def test_offload_modes_require_cpu_gib():
    parser = benchmark.build_parser()
    args = parser.parse_args(["--model", "dummy", "--gpu-gib", "1", "bench"])
    with pytest.raises(SystemExit):
        benchmark._require_runtime_args(parser, args)


def test_serving_runs_require_gpu_gib():
    parser = benchmark.build_parser()
    args = parser.parse_args(["--model", "dummy", "--mode", "gpu", "bench"])
    with pytest.raises(SystemExit):
        benchmark._require_runtime_args(parser, args)


def test_parse_guidellm_itl(tmp_path: Path):
    report = {
        "benchmarks": [
            {
                "metrics": {
                    "request_totals": {
                        "successful": 2,
                        "errored": 0,
                        "incomplete": 0,
                        "total": 2,
                    },
                    "requests_per_second": {"successful": {"mean": 1.5}},
                    "output_tokens_per_second": {"successful": {"mean": 20.0}},
                    "tokens_per_second": {"successful": {"mean": 30.0}},
                    "request_latency": {
                        "successful": {"mean": 1.0, "percentiles": {"p99": 1.2}}
                    },
                    "time_to_first_token_ms": {
                        "successful": {
                            "mean": 10.0,
                            "percentiles": {"p50": 9.0, "p95": 12.0, "p99": 13.0},
                        }
                    },
                    "inter_token_latency_ms": {
                        "successful": {
                            "mean": 4.0,
                            "percentiles": {"p50": 3.5, "p95": 6.0, "p99": 7.0},
                        }
                    },
                },
                "requests": [{"id": 1}],
            }
        ]
    }
    path = tmp_path / "guidellm.json"
    path.write_text(json.dumps(report))
    parsed = utils.parse_guidellm_report(path)
    assert parsed["itl_p95"] == 6.0
    assert parsed["request_throughput"] == 1.5
    saved = json.loads(path.read_text())
    assert "requests" not in saved["benchmarks"][0]


def test_reload_metrics_from_prometheus_text():
    before = utils.parse_metric_samples(
        "\n".join(
            [
                "# TYPE vllm:kv_offload_load_time counter",
                "vllm:kv_offload_load_time_total 1.0",
                "# TYPE vllm:kv_offload_load_bytes counter",
                "vllm:kv_offload_load_bytes_total 100",
                "# TYPE vllm:kv_offload_load_size histogram",
                "vllm:kv_offload_load_size_count 2",
                "vllm:kv_offload_load_size_sum 100",
            ]
        )
    )
    after = utils.parse_metric_samples(
        "\n".join(
            [
                "# TYPE vllm:kv_offload_load_time counter",
                "vllm:kv_offload_load_time_total 3.0",
                "# TYPE vllm:kv_offload_load_bytes counter",
                "vllm:kv_offload_load_bytes_total 500",
                "# TYPE vllm:kv_offload_load_size histogram",
                "vllm:kv_offload_load_size_count 6",
                "vllm:kv_offload_load_size_sum 500",
            ]
        )
    )
    derived = utils.derive_offload_metrics(before, after)
    assert derived["load_time_s"] == 2.0
    assert derived["load_bytes"] == 400
    assert derived["load_count"] == 4
    assert derived["avg_load_time_s"] == 0.5


def test_token_itl_from_prometheus_histogram():
    before = utils.parse_metric_samples(
        "\n".join(
            [
                "# TYPE vllm:inter_token_latency_seconds histogram",
                'vllm:inter_token_latency_seconds_bucket{le="0.025"} 0',
                'vllm:inter_token_latency_seconds_bucket{le="0.05"} 0',
                'vllm:inter_token_latency_seconds_bucket{le="0.1"} 0',
                'vllm:inter_token_latency_seconds_bucket{le="+Inf"} 0',
                "vllm:inter_token_latency_seconds_count 0",
                "vllm:inter_token_latency_seconds_sum 0",
            ]
        )
    )
    after = utils.parse_metric_samples(
        "\n".join(
            [
                "# TYPE vllm:inter_token_latency_seconds histogram",
                'vllm:inter_token_latency_seconds_bucket{le="0.025"} 0',
                'vllm:inter_token_latency_seconds_bucket{le="0.05"} 90',
                'vllm:inter_token_latency_seconds_bucket{le="0.1"} 99',
                'vllm:inter_token_latency_seconds_bucket{le="+Inf"} 100',
                "vllm:inter_token_latency_seconds_count 100",
                "vllm:inter_token_latency_seconds_sum 3.2",
            ]
        )
    )
    derived = utils.derive_token_itl_metrics(before, after)
    assert derived["token_itl_count"] == 100
    assert derived["token_itl_mean"] == 32.0
    assert derived["token_itl_p50"] == pytest.approx(1000.0 * (0.025 + 0.025 * 50 / 90))
    assert derived["token_itl_p95"] == pytest.approx(1000.0 * (0.05 + 0.05 * 5 / 9))
    assert derived["token_itl_gt_50ms"] == 10
    assert derived["token_itl_max_ms"] is None


def test_compare_prints_reload_and_itl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    def write_session(path: Path, itl_p95: float, throughput: float, avg_load: float):
        path.mkdir()
        (path / "results.json").write_text(
            json.dumps(
                {
                    "mode": "cpu",
                    "results": [
                        {
                            "name": "reload-decode",
                            "request_throughput": throughput,
                            "output_token_throughput": throughput * 10,
                            "itl_p95": itl_p95,
                            "avg_load_time_s": avg_load,
                            "load_bytes": 1024,
                        }
                    ],
                }
            )
        )

    session_a = tmp_path / "main"
    session_b = tmp_path / "head"
    write_session(session_a, 10.0, 2.0, 0.4)
    write_session(session_b, 8.0, 2.2, 0.2)
    utils.compare(session_a, session_b)
    output = capsys.readouterr().out
    assert "itl_p95" in output
    assert "avg_load_time_s" in output
    assert "load_bytes" in output
    assert "-20.00%" in output


def test_compare_rejects_mismatched_bench_seconds(tmp_path: Path):
    def write_session(path: Path, bench_seconds: int):
        path.mkdir()
        (path / "results.json").write_text(
            json.dumps(
                {
                    "mode": "cpu",
                    "config": {"bench_seconds": bench_seconds},
                    "results": [{"name": "reload-decode", "itl_p95": 1.0}],
                }
            )
        )

    session_a = tmp_path / "main"
    session_b = tmp_path / "head"
    write_session(session_a, 420)
    write_session(session_b, 180)
    with pytest.raises(RuntimeError, match="bench_seconds mismatch"):
        utils.compare(session_a, session_b)


def test_git_common_dir_resolves_when_dot_git_is_a_file(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "init"], cwd=repo)
    subprocess.check_call(
        [
            "git",
            "-c",
            "user.email=bench@example.com",
            "-c",
            "user.name=bench",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "-m",
            "init",
        ],
        cwd=repo,
    )
    worktree = tmp_path / "worktree"
    subprocess.check_call(["git", "worktree", "add", str(worktree)], cwd=repo)
    assert (worktree / ".git").is_file()
    common = benchmark.git_common_dir(worktree)
    assert common == benchmark.git_common_dir(repo)
    assert common.is_dir()
    assert (common / "HEAD").is_file() or (common / "objects").is_dir()


def test_installed_commit_reads_wheel_version_suffix(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.chdir(benchmark.REPO_ROOT)
    python = Path(sys.executable)
    version = subprocess.check_output(
        [str(python), "-c", "import vllm; print(vllm.__version__)"],
        cwd=utils.venv_root(python),
        text=True,
    ).strip()
    commit = utils.installed_commit(python)
    assert commit is not None
    assert version.endswith(commit)
    assert utils.WHEEL_INDEX.format(sha=commit) == (f"https://wheels.vllm.ai/{commit}")


def test_local_model_and_fs_dir_are_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"max_position_embeddings": 40960}')
    fs_dir = tmp_path / "nvme"
    fs_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    parser = benchmark.build_parser()
    args = parser.parse_args(
        [
            "--model",
            "local-model",
            "--mode",
            "fs",
            "--fs-dir",
            "nvme",
            "--gpu-gib",
            "1",
            "--cpu-gib",
            "2",
            "bench",
        ]
    )
    fs_options = benchmark.parse_fs_options(parser, args)
    assert fs_options is not None
    assert fs_options.root_dir.is_absolute()
    assert fs_options.root_dir == (fs_dir / "bench-scratch").resolve()
    assert utils.resolve_local_model("local-model") == str(model_dir.resolve())
    assert utils.resolve_local_model("Qwen/Qwen3-0.6B") == "Qwen/Qwen3-0.6B"
    assert utils.model_max_len(str(model_dir)) == 40960


def test_visible_gpu_count_uses_wsl_nvidia_smi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'GPU 0: NVIDIA'\necho 'GPU 1: NVIDIA'\n")
    smi.chmod(0o755)
    monkeypatch.setattr(benchmark.shutil, "which", lambda _name: None)
    monkeypatch.setattr(benchmark, "_WSL_NVIDIA_SMI", smi)
    assert benchmark.nvidia_smi_bin() == str(smi)
    assert benchmark.visible_gpu_count() == 2


def test_baseline_python_skips_official_wheel(tmp_path: Path):
    python = tmp_path / "python"
    python.write_text("")
    args = _parse(
        [
            "--model",
            "dummy",
            "--gpu-gib",
            "1",
            "--cpu-gib",
            "2",
            "--baseline",
            "HEAD",
            "--baseline-python",
            str(python),
            "bench",
        ]
    )
    assert args.baseline == "HEAD"
    assert args.baseline_python == python


def test_oversized_scenario_is_rejected_before_serve(tmp_path: Path):
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"max_position_embeddings": 40960}')
    spec = next(
        sc for sc in benchmark.CONCURRENT_SCENARIOS if sc.name == "large-ctx-c16"
    )
    with pytest.raises(RuntimeError, match="large-ctx-c16 needs max_model_len"):
        benchmark.require_scenario_model_len(str(model_dir), [spec])
    benchmark.require_scenario_model_len(str(model_dir), [benchmark.RELOAD_DECODE])
