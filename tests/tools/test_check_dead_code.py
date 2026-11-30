# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `unref` dead-code pre-commit check."""

from pathlib import Path

import pytest

from tools.pre_commit.check_dead_code import (
    ALLOWLIST_PATH,
    Finding,
    evaluate_findings,
    extract_dynamic_decorators_and_rpcs,
    extract_dynamic_entrypoints,
    is_enforced_path,
    load_allowlist,
    parse_unref_output,
)


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("vllm/utils/foo.py", True),
        ("vllm/model_executor/models/llama.py", True),
        ("vllm/v1/core/sched/scheduler.py", True),
        ("tests/test_foo.py", False),
        ("vllm/models/deepseek_v4/common/model.py", False),
        ("vllm/third_party/pynvml.py", False),
        ("benchmarks/benchmark_serving.py", False),
        ("tools/pre_commit/check_dead_code.py", False),
    ],
)
def test_enforced_path_scope(path: str, expected: bool) -> None:
    assert is_enforced_path(path) is expected


def test_extract_dynamic_entrypoints(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pyproject.toml",
        (
            "[project.scripts]\n"
            'vllm = "vllm.cli_main:main"\n'
            '[project.entry-points."vllm.general_plugins"]\n'
            'demo = "vllm.plugin_mod:register_demo"\n'
        ),
    )
    _write(tmp_path, "vllm/cli_main.py", "def main(): pass\n")
    _write(tmp_path, "vllm/plugin_mod.py", "def register_demo(): pass\n")

    _write(
        tmp_path,
        "vllm/model_executor/models/registry.py",
        (
            "_TEXT_GENERATION_MODELS = {\n"
            '    "Demo": ("demo", "DemoForCausalLM"),\n'
            '    "Spec": ("vllm.models.spec", "SpecForCausalLM"),\n'
            '    "Missing": ("does_not_exist", "MissingModel"),\n'
            "}\n"
        ),
    )
    _write(
        tmp_path, "vllm/model_executor/models/demo.py", "class DemoForCausalLM: pass\n"
    )
    _write(tmp_path, "vllm/models/spec/__init__.py", "class SpecForCausalLM: pass\n")

    _write(
        tmp_path,
        "vllm/tool_parsers/__init__.py",
        '_TOOL_PARSERS_TO_REGISTER = {"tp": ("tp_mod", "DemoToolParser")}\n',
    )
    _write(tmp_path, "vllm/tool_parsers/tp_mod.py", "class DemoToolParser: pass\n")

    _write(
        tmp_path,
        "vllm/transformers_utils/configs/__init__.py",
        '_CLASS_TO_MODULE = {"DemoConfig": "vllm.transformers_utils.configs.demo"}\n',
    )
    _write(
        tmp_path,
        "vllm/transformers_utils/configs/demo.py",
        "class DemoConfig: pass\n",
    )

    _write(
        tmp_path,
        "vllm/distributed/kv_transfer/kv_connector/factory.py",
        (
            "KVConnectorFactory.register_connector(\n"
            '    "DemoConn",\n'
            '    "vllm.distributed.kv_transfer.kv_connector.demo",\n'
            '    "DemoConn",\n'
            ")\n"
        ),
    )
    _write(
        tmp_path,
        "vllm/distributed/kv_transfer/kv_connector/demo.py",
        "class DemoConn: pass\n",
    )

    _write(
        tmp_path,
        "vllm/v1/attention/backends/registry.py",
        (
            "class AttentionBackendEnum:\n"
            "    DEMO = (\n"
            '        "vllm.v1.attention.backends.demo."\n'
            '        "DemoBackend"\n'
            "    )\n"
        ),
    )
    _write(tmp_path, "vllm/v1/attention/backends/demo.py", "class DemoBackend: pass\n")

    _write(
        tmp_path,
        "vllm/entrypoints/cli/benchmark/demo.py",
        "class DemoBenchSubcommand(BenchmarkSubcommandBase): pass\n",
    )

    entries = extract_dynamic_entrypoints(tmp_path)
    assert entries == {
        ("vllm.cli_main", "main"),
        ("vllm.plugin_mod", "register_demo"),
        ("vllm.model_executor.models.demo", "DemoForCausalLM"),
        ("vllm.models.spec", "SpecForCausalLM"),
        ("vllm.tool_parsers.tp_mod", "DemoToolParser"),
        ("vllm.transformers_utils.configs.demo", "DemoConfig"),
        ("vllm.distributed.kv_transfer.kv_connector.demo", "DemoConn"),
        ("vllm.v1.attention.backends.demo", "DemoBackend"),
        ("vllm.entrypoints.cli.benchmark.demo", "DemoBenchSubcommand"),
    }


def test_extract_dynamic_decorators_and_rpcs(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "vllm/ops.py",
        (
            "@my_op.register_fake\n"
            "def _my_op_fake(): pass\n"
            "@ir.ops.rms_norm.register_impl('cuda')\n"
            "def _rms_cuda(): pass\n"
            'executor.collective_rpc("set_reclaimable")\n'
            'FaultToleranceRequest(instruction="query_mask")\n'
        ),
    )
    _write(
        tmp_path,
        "tests/test_rpc.py",
        'client.call_utility("ping_worker")\n',
    )

    decorators, rpc_names = extract_dynamic_decorators_and_rpcs(tmp_path)
    assert decorators == {"my_op.register_fake", "ir.ops.rms_norm.register_impl"}
    assert rpc_names == {"set_reclaimable", "query_mask", "ping_worker"}


def test_parse_unref_output_normalizes_paths(tmp_path: Path) -> None:
    abs_file = (tmp_path / "vllm/c.py").resolve()
    stdout = (
        "./vllm/a.py:10:5: unused-function 'foo'\n"
        "vllm/b.py:20:9: unused-method 'bar'\n"
        f"{abs_file}:3:1: unused-variable 'baz'\n"
    )
    findings = parse_unref_output(stdout, tmp_path)
    assert findings == [
        Finding("vllm/a.py", 10, 5, "unused-function", "foo"),
        Finding("vllm/b.py", 20, 9, "unused-method", "bar"),
        Finding("vllm/c.py", 3, 1, "unused-variable", "baz"),
    ]

    with pytest.raises(ValueError, match="Unexpected unref output line"):
        parse_unref_output("not a valid diagnostic\n", tmp_path)


def test_evaluate_findings_ratchet_and_ignore_diagnostics() -> None:
    allowlist = {
        "vllm/a.py:unused-function:legacy",
        "vllm/b.py:unused-method:already_cleaned",
    }
    findings = [
        Finding("vllm/a.py", 12, 1, "unused-function", "legacy"),
        Finding("vllm/a.py", 25, 1, "unused-function", "newly_added"),
        Finding(
            "vllm/a.py",
            30,
            10,
            "unused-ignore-comment",
            "unref: ignore[unused-function]",
        ),
    ]
    new_errors, stale_keys = evaluate_findings(findings, allowlist)
    assert [f.name for f in new_errors] == [
        "newly_added",
        "unref: ignore[unused-function]",
    ]
    assert stale_keys == ["vllm/b.py:unused-method:already_cleaned"]


def test_load_allowlist_validates_format_and_scope(tmp_path: Path) -> None:
    allowlist_file = tmp_path / "allowlist.txt"
    allowlist_file.write_text(
        (
            "# comment\n"
            "\n"
            "vllm/a.py:unused-function:ok  # inline comment\n"
            "tests/test_a.py:unused-function:out_of_scope\n"
            "vllm/models/foo/bar.py:unused-function:specialized_model\n"
            "vllm/b.py:invalid-code:bad\n"
            "malformed_line\n"
        ),
        encoding="utf-8",
    )
    keys, errors = load_allowlist(allowlist_file)
    assert keys == {"vllm/a.py:unused-function:ok"}
    assert len(errors) == 4


def test_repo_allowlist_is_valid_and_sorted() -> None:
    keys, errors = load_allowlist(ALLOWLIST_PATH)
    assert errors == []
    raw_entries = [
        line.split("#", 1)[0].strip()
        for line in ALLOWLIST_PATH.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    ]
    assert raw_entries == sorted(set(raw_entries))
    assert set(raw_entries) == keys
