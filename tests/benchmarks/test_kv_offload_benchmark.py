# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-free tests for the KV offload serving benchmark CLI and metrics."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "kv_offload"
sys.path.insert(0, str(BENCH_DIR))

import benchmark  # noqa: E402
import utils  # noqa: E402

pytestmark = pytest.mark.skip_global_cleanup


def _parse(argv: list[str]):
    return benchmark.build_parser().parse_args(argv)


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
    assert specs[0].gpu.get_num_bytes() == benchmark.gib(1)
    assert specs[0].cpu.get_num_bytes() == benchmark.gib(2)
    assert specs[0].gpu_bytes_are_per_rank is True
    assert benchmark.RELOAD_DECODE.gpu.bytes is None
    assert benchmark.RELOAD_DECODE.cpu.bytes is None
    assert specs[0].max_request_tokens() == 2576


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
        assert spec.gpu.get_num_bytes() == benchmark.gib(0.5)
        assert spec.cpu.get_num_bytes() == benchmark.gib(1.5)


def test_full_bench_keeps_tiering_suite():
    args = _parse(["--model", "dummy", "bench", "--full"])
    specs = benchmark.select_scenarios(args)
    assert [spec.name for spec in specs] == [
        spec.name for spec in benchmark.TIERING_SCENARIOS
    ]
    assert "reload-decode" not in {spec.name for spec in specs}


def test_cpu_mode_uses_default_cpu_offloading_spec():
    spec = benchmark.clone_scenario(benchmark.RELOAD_DECODE)
    spec.cpu = benchmark.Capacity(bytes=benchmark.gib(2))
    config = benchmark.build_kv_transfer_config("cpu", spec, "engine")
    assert config is not None
    extra = config["kv_connector_extra_config"]
    assert "spec_name" not in extra
    assert extra["cpu_bytes_to_use"] == benchmark.gib(2)


def test_tiering_and_fs_modes_set_tiering_spec(tmp_path: Path):
    spec = benchmark.clone_scenario(benchmark.RELOAD_DECODE)
    spec.cpu = benchmark.Capacity(bytes=benchmark.gib(2))
    tiering = benchmark.build_kv_transfer_config("tiering", spec, "engine")
    assert tiering is not None
    assert tiering["kv_connector_extra_config"]["spec_name"] == "TieringOffloadingSpec"
    assert "secondary_tiers" not in tiering["kv_connector_extra_config"]

    fs_options = benchmark.FsOptions(tmp_path / "bench-scratch", 4, 4)
    fs_config = benchmark.build_kv_transfer_config("fs", spec, "engine", fs_options)
    assert fs_config is not None
    extra = fs_config["kv_connector_extra_config"]
    assert extra["spec_name"] == "TieringOffloadingSpec"
    assert extra["secondary_tiers"][0]["type"] == "fs"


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


def test_git_common_dir_resolves_when_dot_git_is_a_file():
    git_path = benchmark.REPO_ROOT / ".git"
    common = benchmark.git_common_dir(benchmark.REPO_ROOT)
    assert common.is_dir()
    assert (common / "HEAD").is_file() or (common / "objects").is_dir()
    if git_path.is_file():
        assert common != git_path


def test_revision_launch_imports_baseline_tree_from_head_cwd(tmp_path: Path):
    baseline = tmp_path / "baseline"
    package = baseline / "vllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('MARKER = "baseline"\n')
    env = utils.revision_launch_env(baseline, tmp_path / "launch")
    imported = subprocess.check_output(
        [sys.executable, "-c", "import vllm; print(vllm.MARKER)"],
        cwd=benchmark.REPO_ROOT,
        env=env,
        text=True,
    ).strip()
    assert imported == "baseline"


def test_assert_native_module_rejects_missing_cuda_extension(tmp_path: Path):
    package = tmp_path / "vllm"
    platforms = package / "platforms"
    platforms.mkdir(parents=True)
    (platforms / "cuda.py").write_text("import vllm._C_stable_libtorch  # noqa\n")
    with pytest.raises(RuntimeError, match="vllm._C_stable_libtorch"):
        utils.assert_native_module(tmp_path)


def test_link_native_artifacts_symlinks_missing_extension(tmp_path: Path):
    donor = tmp_path / "donor" / "vllm"
    target = tmp_path / "target"
    donor.mkdir(parents=True)
    (target / "vllm").mkdir(parents=True)
    extension = donor / "_C.abi3.so"
    extension.write_bytes(b"native")
    utils.link_native_artifacts(target, donor)
    linked = target / "vllm" / "_C.abi3.so"
    assert linked.is_symlink()
    assert linked.resolve() == extension.resolve()
