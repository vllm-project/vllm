# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
COMPARE_SCRIPT = SCRIPTS_DIR / "compare-json-results.py"
CONVERT_SCRIPT = SCRIPTS_DIR / "convert-results-json-to-markdown.py"


def _load_compare_module():
    spec = importlib.util.spec_from_file_location(
        "compare_json_results", COMPARE_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, payload) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_sheet_name_dedup_preserves_html_headers(tmp_path, monkeypatch):
    mod = _load_compare_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VLLM_COMPARE_DISABLE_EXCEL", raising=False)

    model_a = "org/VeryLongModelNameForTestingTruncationVariantA"
    model_b = "org/VeryLongModelNameForTestingTruncationVariantB"
    rows = [
        {
            "Test name": "serving_a",
            "Model": model_a,
            "Dataset Name": "random",
            "Input Len": 128,
            "Output Len": 128,
            "# of max concurrency.": 1,
            "qps": 4,
            "Output Tput (tok/s)": 100.0,
            "P99 TTFT (ms)": 50.0,
            "P99": 20.0,
        },
        {
            "Test name": "serving_b",
            "Model": model_b,
            "Dataset Name": "random",
            "Input Len": 128,
            "Output Len": 128,
            "# of max concurrency.": 1,
            "qps": 4,
            "Output Tput (tok/s)": 200.0,
            "P99 TTFT (ms)": 60.0,
            "P99": 25.0,
        },
    ]
    f1 = _write_json(tmp_path / "run_a" / "results.json", rows)
    f2 = _write_json(tmp_path / "run_b" / "results.json", rows)
    excel_out = tmp_path / "out.xlsx"

    args = mod.build_parser().parse_args(
        ["--no-plot", "-f", f1, "-f", f2, "--excel-out", str(excel_out)]
    )
    plan = mod.choose_metrics(args.latency)
    mod.write_report_group_first([f1, f2], list(mod.DEFAULT_INFO_COLS), plan, args)

    group_cols = ["Model", "Dataset Name", "Input Len", "Output Len"]
    key_a = (model_a, "random", 128, 128)
    key_b = (model_b, "random", 128, 128)
    suffix_a = mod.build_group_suffix(group_cols, key_a)
    suffix_b = mod.build_group_suffix(group_cols, key_b)

    main_html = (tmp_path / "perf_comparison.html").read_text(encoding="utf-8")
    sub_b_html = (tmp_path / mod.group_filename(key_b)).read_text(encoding="utf-8")

    assert "— _2" not in main_html
    assert f"Output Tput (tok/s) — {suffix_a}" in main_html
    assert f"Output Tput (tok/s) — {suffix_b}" in main_html
    assert f"Output Tput (tok/s) — {suffix_b}" in sub_b_html

    with pd.ExcelFile(excel_out) as xf:
        assert "VeryLongModelNameForTes_128x128" in xf.sheet_names
        assert "VeryLongModelNameForTes_128x1_2" in xf.sheet_names


@pytest.mark.parametrize(
    ("metric", "expected_c1", "expected_c2", "expected_c4"),
    [
        ("P99", 0.0, None, 2.0),
        ("Median", 0.0, None, 2.0),
        ("Output Tput (tok/s)", None, 0.0, 0.5),
    ],
)
def test_compare_data_columns_zero_denominator_mask(
    tmp_path, metric, expected_c1, expected_c2, expected_c4
):
    mod = _load_compare_module()

    def _make_rows(values):
        return [
            {
                "Test name": f"serving_c{conc}",
                "Model": "org/model",
                "Dataset Name": "random",
                "Input Len": 128,
                "Output Len": 128,
                "# of max concurrency.": conc,
                "qps": 4,
                "Output Tput (tok/s)": val,
                "Median": val,
                "P99": val,
            }
            for conc, val in values
        ]

    f1 = _write_json(
        tmp_path / "run_a" / "results.json",
        _make_rows([(1, 0.0), (2, 10.0), (4, 10.0)]),
    )
    f2 = _write_json(
        tmp_path / "run_b" / "results.json",
        _make_rows([(1, 5.0), (2, 0.0), (4, 5.0)]),
    )

    df, _ = mod.compare_data_columns(
        [f1, f2], "Test name", metric, list(mod.DEFAULT_INFO_COLS), "P99"
    )
    ratios = df.set_index("# of max concurrency.")["Ratio 1 vs 2"]

    for conc, expected in [(1, expected_c1), (2, expected_c2), (4, expected_c4)]:
        actual = ratios.loc[conc]
        if expected is None:
            assert pd.isna(actual), f"{metric} conc={conc}: expected NaN, got {actual}"
        else:
            assert actual == pytest.approx(expected)


def test_get_y_axis_col_fallback_without_index_error(tmp_path, monkeypatch):
    mod = _load_compare_module()
    info_cols = list(mod.DEFAULT_INFO_COLS)

    assert mod.get_y_axis_col(info_cols, "missing_col") == "# of max concurrency."
    assert mod.get_y_axis_col(info_cols, "qps") == "qps"
    assert mod.get_y_axis_col(["Model", "qps"], "missing_col") == "qps"
    with pytest.raises(ValueError):
        mod.get_y_axis_col([], "qps")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VLLM_COMPARE_DISABLE_EXCEL", "1")
    rows = [
        {
            "Test name": "serving_test",
            "Model": "org/model",
            "Dataset Name": "random",
            "Input Len": 128,
            "Output Len": 128,
            "# of max concurrency.": 1,
            "qps": 4,
            "Output Tput (tok/s)": 100.0,
            "P99 TTFT (ms)": 50.0,
            "P99": 20.0,
        }
    ]
    f1 = _write_json(tmp_path / "run_a" / "results.json", rows)
    f2 = _write_json(tmp_path / "run_b" / "results.json", rows)
    args = mod.build_parser().parse_args(
        ["--no-plot", "--xaxis", "missing_col", "-f", f1, "-f", f2]
    )
    plan = mod.choose_metrics(args.latency)
    mod.write_report_group_first([f1, f2], info_cols, plan, args)
    assert (tmp_path / "perf_comparison.html").exists()


def test_convert_results_latency_in_serving_dir(tmp_path):
    results_dir = tmp_path / "serving_run" / "results"
    _write_json(
        results_dir / "latency_foo.json",
        {
            "avg_latency": 0.123,
            "percentiles": {
                "10": 0.10,
                "25": 0.11,
                "50": 0.12,
                "75": 0.13,
                "90": 0.14,
                "99": 0.15,
            },
        },
    )
    _write_json(
        results_dir / "latency_foo.commands",
        {
            "latency_command": "vllm bench latency --model meta-llama/Llama-3-8B",
            "gpu_type": "NVIDIA H100\nNVIDIA H100",
        },
    )

    proc = subprocess.run(
        [sys.executable, str(CONVERT_SCRIPT), "-r", str(results_dir)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    records = json.loads(
        (results_dir / "benchmark_results.json").read_text(encoding="utf-8")
    )
    assert len(records) == 1
    assert records[0]["Test name"] == "latency_foo"
    assert records[0]["GPU"] == "2xNVIDIA H100"
    assert records[0]["Mean latency (ms)"] == pytest.approx(123.0)
    assert records[0]["Median latency (ms)"] == pytest.approx(120.0)
    assert records[0]["P99 latency (ms)"] == pytest.approx(150.0)


def test_convert_results_throughput_in_latency_dir(tmp_path):
    results_dir = tmp_path / "latency_run" / "results"
    _write_json(
        results_dir / "throughput_bar.json",
        {
            "num_requests": 100,
            "total_num_tokens": 25600,
            "elapsed_time": 10.0,
            "requests_per_second": 10.0,
            "tokens_per_second": 2560.0,
        },
    )
    _write_json(
        results_dir / "throughput_bar.commands",
        {
            "throughput_command": "vllm bench throughput --model meta-llama/Llama-3-8B",
            "gpu_type": "NVIDIA H100",
        },
    )

    proc = subprocess.run(
        [sys.executable, str(CONVERT_SCRIPT), "-r", str(results_dir)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    records = json.loads(
        (results_dir / "benchmark_results.json").read_text(encoding="utf-8")
    )
    assert len(records) == 1
    assert records[0]["Test name"] == "throughput_bar"
    assert records[0]["Tput (req/s)"] == pytest.approx(10.0)
    assert records[0]["Tput (tok/s)"] == pytest.approx(2560.0)


def test_compare_script_no_syntax_warning():
    code = (
        "import importlib.util, pathlib, sys; "
        f"p = pathlib.Path({str(COMPARE_SCRIPT)!r}); "
        "compile(p.read_text(encoding='utf-8'), str(p), 'exec'); "
        "spec = importlib.util.spec_from_file_location('cmp_warn_check', p); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules[spec.name] = mod; "
        "spec.loader.exec_module(mod)"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error::SyntaxWarning", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
