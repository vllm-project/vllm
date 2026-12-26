# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Buildkite perf benchmark configs, runner, and reports."""

import functools
import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from vllm.benchmarks import latency, throughput
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.skip_global_cleanup
PERF = Path(__file__).resolve().parents[2] / ".buildkite" / "performance-benchmarks"
SCRIPTS = PERF / "scripts"
RUNNER = SCRIPTS / "run-performance-benchmarks.sh"
COMPARE = SCRIPTS / "compare-json-results.py"
CONVERT = SCRIPTS / "convert-results-json-to-markdown.py"


def _make_perf_row(name="serving_test", model="org/model", conc=1, **extra: object):
    row = {
        "Test name": name,
        "Model": model,
        "Dataset Name": "random",
        "Input Len": 128,
        "Output Len": 128,
        "# of max concurrency.": conc,
        "qps": 4,
        "Output Tput (tok/s)": 100.0,
        "P99 TTFT (ms)": 50.0,
        "Median": 20.0,
        "P99": 20.0,
    }
    return {**row, **extra}


def _iter_cases() -> list[pytest.param]:
    return [
        pytest.param(kind, e, id=f"{p.name}::{e['test_name']}")
        for kind in ("latency", "throughput")
        for p in sorted((PERF / "tests").glob(f"{kind}-tests*.json"))
        for e in json.loads(p.read_text(encoding="utf-8"))
    ]


def _json_params_to_argv(params: dict[str, object]) -> list[str]:
    argv: list[str] = []
    for k, v in params.items():
        argv.append(f"--{k.replace('_', '-')}")
        if v != "":
            argv.append(str(v))
    return argv


def _run_runner(snippet: str) -> subprocess.CompletedProcess[str]:
    lines = RUNNER.read_text(encoding="utf-8").rstrip().splitlines()
    assert lines and lines[-1].strip() == 'main "$@"'
    body = "\n".join(lines[:-1])
    src = f"set -o pipefail\n{{\n{body}\n}} >/dev/null 2>&1\n"
    src += f"{{ set +x; }} 2>/dev/null\n{snippet}\n"
    return subprocess.run(["bash", "-s"], input=src, capture_output=True, text=True)


@functools.cache
def _load_compare_module():
    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location("compare_json_results", COMPARE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _write_pair(tmp: Path, a: list[dict], b: list[dict] | None = None):
    return (
        _write_json(tmp / "a/results.json", a),
        _write_json(tmp / "b/results.json", b or a),
    )


def _run_compare(tmp: Path, monkeypatch, cli: list[str], rows: list[dict]):
    mod = _load_compare_module()
    monkeypatch.chdir(tmp)
    f1, f2 = _write_pair(tmp, rows)
    args = mod.build_parser().parse_args(["--no-plot", "-f", f1, "-f", f2, *cli])
    plan = mod.choose_metrics(args.latency)
    mod.write_report_group_first([f1, f2], list(mod.DEFAULT_INFO_COLS), plan, args)
    return mod


@pytest.mark.parametrize(("bench_type", "entry"), _iter_cases())
def test_benchmark_configs_parse_with_cli(bench_type: str, entry: dict[str, object]):
    name, params = str(entry["test_name"]), entry["parameters"]
    assert name.startswith(f"{bench_type}_") and isinstance(params, dict)
    parser = FlexibleArgumentParser(exit_on_error=False)
    (latency if bench_type == "latency" else throughput).add_cli_args(parser)
    argv = ["--output-json", f"{name}.json", *_json_params_to_argv(params)]
    args = parser.parse_args(argv)
    assert args.model == params["model"]
    assert args.tensor_parallel_size == params["tensor_parallel_size"]
    if bench_type == "throughput":
        throughput.validate_args(args)
        if "dataset_path" in params:
            assert args.dataset_path == params["dataset_path"]
            assert args.dataset_name == params.get("dataset_name", "sharegpt")


def test_runner_script_bash_syntax():
    res = subprocess.run(["bash", "-n", str(RUNNER)], capture_output=True, text=True)
    assert res.returncode == 0 and res.stderr == "", res.stderr


@pytest.mark.skipif(shutil.which("jq") is None, reason="jq not installed")
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("null", ""),
        (" null ", ""),
        ("{}", ""),
        (
            '{"VLLM_CPU_KVCACHE_SPACE":40,"FOO":"bar"}',
            "VLLM_CPU_KVCACHE_SPACE=40 FOO=bar",
        ),
    ],
)
def test_runner_json2envs(raw: str, expected: str):
    res = _run_runner(f"json2envs {shlex.quote(raw)}")
    assert res.returncode == 0 and res.stderr == "" and res.stdout.strip() == expected


def test_runner_startup_tests_skips_missing_config(tmp_path: Path):
    cmd = f"run_startup_tests {shlex.quote(str(tmp_path / 'startup-tests.json'))}"
    res = _run_runner(cmd)
    assert res.returncode == 0 and res.stderr == ""
    assert "Skip startup tests" in res.stdout


def test_sheet_name_dedup_preserves_html_headers(tmp_path: Path, monkeypatch):
    pd = pytest.importorskip("pandas")
    has_openpyxl = importlib.util.find_spec("openpyxl") is not None
    if importlib.util.find_spec("xlsxwriter") is None and not has_openpyxl:
        pytest.skip("Neither xlsxwriter nor openpyxl is installed")
    monkeypatch.delenv("VLLM_COMPARE_DISABLE_EXCEL", raising=False)
    base = "VeryLongModelNameForTes"
    ma, mb = f"org/{base}A", f"org/{base}B"
    xlsx = tmp_path / "out.xlsx"
    rows = [_make_perf_row("serving_a", ma), _make_perf_row("serving_b", mb)]
    mod = _run_compare(tmp_path, monkeypatch, ["--excel-out", str(xlsx)], rows)
    cols = ["Model", "Dataset Name", "Input Len", "Output Len"]
    kb = (mb, "random", 128, 128)
    sa = mod.build_group_suffix(cols, (ma, "random", 128, 128))
    sb = mod.build_group_suffix(cols, kb)
    main_html = (tmp_path / "perf_comparison.html").read_text(encoding="utf-8")
    sub_html = (tmp_path / mod.group_filename(kb)).read_text(encoding="utf-8")
    assert "— _2" not in main_html and f"Output Tput (tok/s) — {sa}" in main_html
    assert f"Output Tput (tok/s) — {sb}" in main_html
    assert f"Output Tput (tok/s) — {sb}" in sub_html and xlsx.exists()
    if has_openpyxl:
        with pd.ExcelFile(xlsx) as xf:
            assert {f"{base}_128x128", f"{base}_128x1_2"} <= set(xf.sheet_names)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("P99", {1: 0.0, 2: None, 4: 2.0}),
        ("Median", {1: 0.0, 2: None, 4: 2.0}),
        ("Output Tput (tok/s)", {1: None, 2: 0.0, 4: 0.5}),
    ],
)
def test_compare_data_columns_zero_denominator_mask(tmp_path: Path, metric, expected):
    pd = pytest.importorskip("pandas")
    mod = _load_compare_module()
    mkeys = ("Output Tput (tok/s)", "Median", "P99")

    def _rows(pairs):
        return [
            _make_perf_row(f"s_{c}", conc=c, **dict.fromkeys(mkeys, v))
            for c, v in pairs
        ]

    f1, f2 = _write_pair(
        tmp_path, _rows(((1, 0), (2, 10), (4, 10))), _rows(((1, 5), (2, 0), (4, 5)))
    )
    df, _ = mod.compare_data_columns(
        [f1, f2], "Test name", metric, list(mod.DEFAULT_INFO_COLS), "P99"
    )
    ratios = df.set_index("# of max concurrency.")["Ratio 1 vs 2"]
    for conc, exp in expected.items():
        actual = ratios.loc[conc]
        assert pd.isna(actual) if exp is None else actual == pytest.approx(exp)


def test_get_y_axis_col_fallback_without_index_error(tmp_path: Path, monkeypatch):
    mod = _load_compare_module()
    cols = list(mod.DEFAULT_INFO_COLS)
    assert mod.get_y_axis_col(cols, "missing_col") == "# of max concurrency."
    assert mod.get_y_axis_col(cols, "qps") == "qps"
    assert mod.get_y_axis_col(["Model", "qps"], "missing_col") == "qps"
    with pytest.raises(ValueError):
        mod.get_y_axis_col([], "qps")
    monkeypatch.setenv("VLLM_COMPARE_DISABLE_EXCEL", "1")
    _run_compare(tmp_path, monkeypatch, ["--xaxis", "missing_col"], [_make_perf_row()])
    assert (tmp_path / "perf_comparison.html").exists()


def test_compare_script_no_syntax_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SyntaxWarning)
        compile(COMPARE.read_text(encoding="utf-8"), str(COMPARE), "exec")
    assert [w for w in caught if issubclass(w.category, SyntaxWarning)] == []


@pytest.mark.parametrize(
    ("parent", "stem", "is_lat"),
    [("serving_run", "latency_foo", True), ("latency_run", "throughput_bar", False)],
)
def test_convert_results_classifies_by_filename(tmp_path: Path, parent, stem, is_lat):
    pytest.importorskip("pandas")
    pytest.importorskip("tabulate")
    rdir = tmp_path / parent / "results"
    if is_lat:
        pct = {k: 0.1 + i * 0.01 for i, k in enumerate(["10", "25", "50", "75", "90"])}
        data = {"avg_latency": 0.123, "percentiles": {**pct, "99": 0.15}}
        cmd = {"latency_command": "vllm", "gpu_type": "H100\nH100"}
        exp = {
            "GPU": "2xH100",
            "Mean latency (ms)": 123.0,
            "Median latency (ms)": 120.0,
            "P99 latency (ms)": 150.0,
        }
    else:
        data = {
            "num_requests": 100,
            "total_num_tokens": 25600,
            "elapsed_time": 10.0,
            "requests_per_second": 10.0,
            "tokens_per_second": 2560.0,
        }
        cmd = {"throughput_command": "vllm", "gpu_type": "H100"}
        exp = {"GPU": "1xH100", "Tput (req/s)": 10.0, "Tput (tok/s)": 2560.0}
    _write_json(rdir / f"{stem}.json", data)
    _write_json(rdir / f"{stem}.commands", cmd)
    proc = subprocess.run(
        [sys.executable, str(CONVERT), "-r", str(rdir)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    recs = json.loads((rdir / "benchmark_results.json").read_text(encoding="utf-8"))
    assert len(recs) == 1 and recs[0]["Test name"] == stem
    assert all(
        recs[0][k] == (pytest.approx(v) if isinstance(v, float) else v)
        for k, v in exp.items()
    )
