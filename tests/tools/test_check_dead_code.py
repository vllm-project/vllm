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
    resolve_finding_qualnames,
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
        ("vllm/models/deepseek_v4/common/model.py", True),
        ("vllm/v1/core/sched/scheduler.py", True),
        ("tests/test_foo.py", False),
        ("vllm/models/glm5next/nvidia/specialized_decode/primitives.py", False),
        ("vllm/models/mistral/mistral_large4/amd/specialized_decode/ops.py", False),
        ("vllm/models/deepseek_v4/amd/mono/attention/device.py", False),
        ("vllm/models/kimi_k3/nvidia/ops/third_party/foo.py", False),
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
            'executor.collective_rpc(method="kwarg_rpc")\n'
            'await executor.collective_rpc_async("async_rpc")\n'
            'await client.call_utility_async("commit_prepared_elastic_ep")\n'
            "await client.call_utility_all_async(\n"
            '    "reinitialize_distributed", req\n'
            ")\n"
            'await client.call_utility_consensus_async("consensus_op")\n'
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
    assert rpc_names == {
        "set_reclaimable",
        "kwarg_rpc",
        "async_rpc",
        "commit_prepared_elastic_ep",
        "reinitialize_distributed",
        "consensus_op",
        "query_mask",
        "ping_worker",
    }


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


def test_resolve_finding_qualnames_distinguishes_classes(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "vllm/multi.py",
        (
            "MOD_VAR = 1\n"
            "class First:\n"
            "    cls_attr = 1\n"
            "    def __init__(self):\n"
            "        self.inst_attr = 2\n"
            "    def render(self):\n"
            "        def inner():\n"
            "            pass\n"
            "class Second:\n"
            "    def render(self):\n"
            "        pass\n"
            "try:\n"
            "    pass\n"
            "except Exception:\n"
            "    class Fallback:\n"
            "        def recover(self):\n"
            "            pass\n"
        ),
    )
    raw = [
        Finding("vllm/multi.py", 1, 1, "unused-variable", "MOD_VAR"),
        Finding("vllm/multi.py", 3, 5, "unused-attribute", "cls_attr"),
        Finding("vllm/multi.py", 5, 14, "unused-attribute", "inst_attr"),
        Finding("vllm/multi.py", 6, 9, "unused-method", "render"),
        Finding("vllm/multi.py", 7, 13, "unused-function", "inner"),
        Finding("vllm/multi.py", 10, 9, "unused-method", "render"),
        Finding("vllm/multi.py", 16, 13, "unused-method", "recover"),
    ]
    resolved = resolve_finding_qualnames(raw, tmp_path)
    assert [f.key for f in resolved] == [
        "vllm/multi.py:unused-variable:MOD_VAR",
        "vllm/multi.py:unused-attribute:First.cls_attr",
        "vllm/multi.py:unused-attribute:First.inst_attr",
        "vllm/multi.py:unused-method:First.render",
        "vllm/multi.py:unused-function:First.render.inner",
        "vllm/multi.py:unused-method:Second.render",
        "vllm/multi.py:unused-method:Fallback.recover",
    ]
    # Allowlisting First.render must NOT mask Second.render in the same file.
    new_errors, stale = evaluate_findings(
        [resolved[3], resolved[5]],
        {"vllm/multi.py:unused-method:First.render"},
    )
    assert [f.key for f in new_errors] == ["vllm/multi.py:unused-method:Second.render"]
    assert stale == []


def test_load_allowlist_validates_format_and_scope(tmp_path: Path) -> None:
    allowlist_file = tmp_path / "allowlist.txt"
    allowlist_file.write_text(
        (
            "# comment\n"
            "\n"
            "vllm/a.py:unused-function:ok  # inline comment\n"
            "vllm/a.py:unused-method:MyClass.member\n"
            "vllm/a.py:unused-method:Bad..Name\n"
            "tests/test_a.py:unused-function:out_of_scope\n"
            "vllm/models/foo/nvidia/specialized_decode/bar.py:unused-function:spec\n"
            "vllm/models/foo/amd/mono/bar.py:unused-function:mono\n"
            "vllm/b.py:invalid-code:bad\n"
            "malformed_line\n"
        ),
        encoding="utf-8",
    )
    keys, errors = load_allowlist(allowlist_file)
    assert keys == {
        "vllm/a.py:unused-function:ok",
        "vllm/a.py:unused-method:MyClass.member",
    }
    assert len(errors) == 6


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
