# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import ast
import contextlib
import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tools import review_pr

REVIEW = {
    "summary": "One issue needs attention.",
    "findings": [
        {
            "severity": "major",
            "path": "kernel.py",
            "line": 7,
            "title": "Empty batch reaches the launch",
            "evidence": "The zero-size grid is not guarded.",
            "recommendation": "Return before launching.",
        }
    ],
    "positives": [],
    "remaining_questions": [],
    "tests_reviewed": [],
}


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def commit(cwd, message):
    git(cwd, "add", ".")
    git(cwd, "commit", "-m", message)


def make_repo(path):
    path.mkdir()
    git(path, "init")
    git(path, "config", "user.email", "review@example.com")
    git(path, "config", "user.name", "Review Test")
    (path / "module.py").write_text("def value():\n    return 1\n")
    commit(path, "initial")


def start_ready_process(command, cwd, env, ready_path):
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    deadline = time.monotonic() + 10
    try:
        while not ready_path.is_file():
            if process.poll() is not None:
                raise RuntimeError("Process exited before its readiness marker")
            if time.monotonic() > deadline:
                raise TimeoutError("Process readiness marker timed out")
            time.sleep(0.01)
    except Exception:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        raise
    return process


def inject_started_process(monkeypatch, process, predicate):
    real_popen = subprocess.Popen

    def popen(command, *args, **kwargs):
        if predicate(command):
            return process
        return real_popen(command, *args, **kwargs)

    monkeypatch.setattr(review_pr.subprocess, "Popen", popen)


def test_environment_only_allows_explicit_values(tmp_path, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "do-not-copy")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    env = review_pr.test_environment(
        tmp_path,
        review_pr.parse_env_assignments(["VLLM_GPU_SYNC_CHECK=error"]),
    )
    assert "GH_TOKEN" not in env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["VLLM_GPU_SYNC_CHECK"] == "error"
    assert env["PYTHONPATH"] == str(tmp_path)
    assert env["PYTHONNOUSERSITE"] == "1"


@pytest.mark.parametrize(
    "assignment", ["MISSING_EQUALS", "BAD-NAME=1", "X=line\nbreak"]
)
def test_invalid_environment_assignment_is_rejected(assignment):
    with pytest.raises(ValueError):
        review_pr.parse_env_assignments([assignment])


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".ENV",
        ".SSH/config",
        "credentials",
        "keys/id_rsa",
        "keys/ID_ED25519",
        ".azure/config",
        ".oci/config",
        ".aliyun/config.json",
        ".config/doctl/config.yaml",
        ".config/gh/hosts.yml",
        "cert.pem",
        "cert.PEM",
    ],
)
def test_sensitive_paths_are_rejected(path):
    with pytest.raises(ValueError):
        review_pr.assert_safe_paths([path])


@pytest.mark.parametrize("include", [".env.local", ".env.production"])
def test_sensitive_include_variants_are_rejected(tmp_path, include):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / include).write_text("PLACEHOLDER=1\n")
    with pytest.raises(ValueError, match="sensitive"):
        review_pr.prepare_checkout(
            repo, tmp_path / "review", "HEAD", [include], cleanup=False
        )


@pytest.mark.parametrize(
    "path",
    [
        ".netrc",
        ".kube/config",
        ".docker/config.json",
        ".config/gcloud/application_default_credentials.json",
        ".config/gcloud/credentials.db",
    ],
)
@pytest.mark.parametrize("tracked", [False, True])
def test_common_credential_paths_are_rejected(tmp_path, path, tracked):
    repo = tmp_path / "repo"
    make_repo(repo)
    credential = repo / path
    credential.parent.mkdir(parents=True, exist_ok=True)
    credential.write_text("PLACEHOLDER=1\n")
    if tracked:
        git(repo, "add", path)
    output = tmp_path / "review"
    try:
        with pytest.raises(ValueError, match="sensitive"):
            review_pr.prepare_checkout(
                repo, output, "HEAD", [] if tracked else [path], cleanup=False
            )
    finally:
        if (output / "checkout").exists():
            git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_prepare_checkout_reproduces_diff_and_includes(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    flash_attn = repo / "vllm" / "vllm_flash_attn"
    flash_attn.mkdir(parents=True)
    (flash_attn / "__init__.py").write_text("")
    (flash_attn / "flash_attn_interface.py").write_text("INTERFACE = True\n")
    commit(repo, "flash attention interface")
    (repo / "module.py").write_text("def value():\n    return 2\n")
    (repo / "new_tool.py").write_text("VALUE = 2\n")
    (repo / "vllm" / "extension.abi3.so").write_bytes(b"native-test")
    cute = repo / "generated-cute"
    cute.mkdir()
    (cute / "interface.py").write_text("FA4 = True\n")
    (flash_attn / "cute").symlink_to(cute, target_is_directory=True)
    rust = repo / "vllm" / "vllm-rs"
    rust.write_bytes(b"rust-test")
    rust.chmod(0o755)
    (repo / "vllm" / "_version.py").write_text('__version__ = "1.0"\n')
    for name in ("fmha_sm100", "tml_fa4", "triton_kernels"):
        runtime = repo / "vllm" / "third_party" / name / "nested"
        runtime.mkdir(parents=True)
        (runtime / "runtime.py").write_text("VALUE = 1\n")
    (repo / "vllm" / "third_party" / "deep_gemm").mkdir(parents=True)
    deep_gemm = repo / "vllm" / "third_party" / "deep_gemm"
    (deep_gemm / "__init__.py").write_text("VALUE = 1\n")
    (deep_gemm / "utils").mkdir()
    (deep_gemm / "utils" / "math.py").write_text("VALUE = 2\n")
    (deep_gemm / "include").mkdir()
    (deep_gemm / "include" / "kernel.cuh").write_text("#define VALUE 2\n")
    cache = deep_gemm / "__pycache__"
    cache.mkdir()
    (cache / "math.cpython-314.pyc").write_bytes(b"cache")
    flash_mla = repo / "vllm" / "third_party" / "flashmla"
    flash_mla.mkdir()
    (flash_mla / "flash_mla_interface.py").write_text("VALUE = 3\n")
    output = tmp_path / "output"
    info = review_pr.prepare_checkout(
        repo,
        output,
        "HEAD",
        ["new_tool.py"],
        cleanup=False,
    )
    try:
        assert info["changed_files"] == ["module.py"]
        assert (output / "checkout" / "module.py").read_text().endswith("return 2\n")
        assert (output / "checkout" / "new_tool.py").read_text() == "VALUE = 2\n"
        assert (output / "changes.patch").read_bytes() == git(
            repo, "diff", "--binary", "HEAD"
        ).stdout
        artifacts = {item["path"]: item for item in info["runtime_artifacts"]}
        generated = [
            "vllm/_version.py",
            "vllm/vllm-rs",
            "vllm/vllm_flash_attn/cute/interface.py",
            "vllm/third_party/deep_gemm/__init__.py",
            "vllm/third_party/deep_gemm/utils/math.py",
            "vllm/third_party/deep_gemm/include/kernel.cuh",
            "vllm/third_party/flashmla/flash_mla_interface.py",
            "vllm/third_party/fmha_sm100/nested/runtime.py",
            "vllm/third_party/tml_fa4/nested/runtime.py",
            "vllm/third_party/triton_kernels/nested/runtime.py",
        ]
        for relative in generated:
            assert (output / "checkout" / relative).is_file()
            assert relative in artifacts
        for relative in (
            "vllm/vllm_flash_attn/__init__.py",
            "vllm/vllm_flash_attn/flash_attn_interface.py",
        ):
            assert (output / "checkout" / relative).is_file()
            assert relative not in artifacts
        assert not (output / "checkout" / cache.relative_to(repo)).exists()
        assert artifacts["vllm/vllm-rs"]["mode"] == 0o755
        assert (
            stat.S_IMODE((output / "checkout" / "vllm" / "vllm-rs").stat().st_mode)
            == 0o755
        )
        extension = artifacts["vllm/extension.abi3.so"]
        assert extension["source_sha256"] == extension["checkout_sha256"]
        assert info["include_hashes"]["new_tool.py"] == review_pr.sha256_file(
            output / "checkout" / "new_tool.py"
        )
    finally:
        git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_external_cute_runtime_tree_is_rejected(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    flash_attn = repo / "vllm" / "vllm_flash_attn"
    flash_attn.mkdir(parents=True)
    outside = tmp_path / "cute"
    outside.mkdir()
    (outside / "interface.py").write_text("FA4 = True\n")
    (flash_attn / "cute").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes the source"):
        review_pr.copy_runtime_artifacts(repo, tmp_path / "checkout")


def test_runtime_artifact_copy_race_is_rejected(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "vllm").mkdir()
    (repo / "vllm" / "extension.abi3.so").write_bytes(b"before")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(f"import json\nprint(json.dumps({REVIEW!r}))\n")
    real_copy2 = review_pr.shutil.copy2

    def racy_copy2(source, destination, *args, **kwargs):
        result = real_copy2(source, destination, *args, **kwargs)
        if str(source).endswith(".abi3.so"):
            Path(source).write_bytes(b"after")
        return result

    monkeypatch.setattr(review_pr.shutil, "copy2", racy_copy2)
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {reviewer}",
    )
    with pytest.raises(RuntimeError, match="changed while copying"):
        review_pr.run(args)
    assert not (output / "report.json").exists()
    assert not list(output.glob("test-*.log"))
    assert not (output / "reviewer.stdout.txt").exists()


def test_include_copy_race_is_rejected(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "include.py").write_text("VALUE = 1\n")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(f"import json\nprint(json.dumps({REVIEW!r}))\n")
    real_copy2 = review_pr.shutil.copy2

    def racy_copy2(source, destination, *args, **kwargs):
        result = real_copy2(source, destination, *args, **kwargs)
        if str(source).endswith("include.py"):
            Path(source).write_text("VALUE = 2\n")
        return result

    monkeypatch.setattr(review_pr.shutil, "copy2", racy_copy2)
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["include.py", "test_ok.py"],
        pytest=["test_ok.py -q"],
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {reviewer}",
    )
    with pytest.raises(RuntimeError, match="changed while copying"):
        review_pr.run(args)
    assert not (output / "report.json").exists()
    assert not list(output.glob("test-*.log"))
    assert not (output / "reviewer.stdout.txt").exists()


def test_prepare_uses_branch_merge_base(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    initial = git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    initial_branch = git(repo, "branch", "--show-current").stdout.decode().strip()
    git(repo, "checkout", "-b", "feature")
    (repo / "module.py").write_text("def value():\n    return 2\n")
    commit(repo, "feature change")
    git(repo, "checkout", initial_branch)
    (repo / "upstream.py").write_text("UPSTREAM = 1\n")
    commit(repo, "upstream change")
    git(repo, "checkout", "feature")
    info = review_pr.prepare_checkout(
        repo, tmp_path / "review", initial_branch, [], cleanup=False
    )
    try:
        assert info["base_commit"] == initial
        assert (
            (tmp_path / "review" / "checkout" / "module.py")
            .read_text()
            .endswith("return 2\n")
        )
        assert not (tmp_path / "review" / "checkout" / "upstream.py").exists()
    finally:
        git(
            repo, "worktree", "remove", "--force", str(tmp_path / "review" / "checkout")
        )


def test_empty_output_directory_is_allowed(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    output = tmp_path / "review"
    output.mkdir()
    info = review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
    try:
        assert (
            info["base_commit"]
            == git(repo, "rev-parse", "HEAD").stdout.decode().strip()
        )
    finally:
        git(repo, "worktree", "remove", "--force", str(output / "checkout"))


@pytest.mark.parametrize("marker_type", ["content", "directory", "symlink"])
def test_invalid_output_marker_preserves_existing_files(tmp_path, marker_type):
    repo = tmp_path / "repo"
    make_repo(repo)
    output = tmp_path / "review"
    output.mkdir()
    victim = output / "victim.txt"
    victim.write_bytes(b"independent review output\n")
    marker = output / ".vllm-review-output"
    if marker_type == "content":
        marker.write_text("forged marker\n")
    elif marker_type == "directory":
        marker.mkdir()
    else:
        marker.symlink_to(victim.name)
    try:
        with pytest.raises(ValueError, match="not empty"):
            review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
        assert victim.read_bytes() == b"independent review output\n"
    finally:
        if (output / "checkout").exists():
            git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_reusing_marked_output_unregisters_previous_worktree(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    output = tmp_path / "review"
    first = review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
    try:
        second = review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
        try:
            assert second["base_commit"] == first["base_commit"]
            assert (output / "checkout").is_dir()
        finally:
            git(repo, "worktree", "remove", "--force", str(output / "checkout"))
    finally:
        if (output / "checkout").exists():
            git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_marked_output_can_be_reused_across_source_checkouts(tmp_path):
    first_repo = tmp_path / "first"
    second_repo = tmp_path / "second"
    make_repo(first_repo)
    make_repo(second_repo)
    output = tmp_path / "review"
    review_pr.prepare_checkout(first_repo, output, "HEAD", [], cleanup=False)
    try:
        info = review_pr.prepare_checkout(
            second_repo, output, "HEAD", [], cleanup=False
        )
        assert info["source_root"] == str(second_repo.resolve())
        assert (
            str(output / "checkout")
            not in git(first_repo, "worktree", "list", "--porcelain").stdout.decode()
        )
    finally:
        if (output / "checkout").exists():
            for repo in (second_repo, first_repo):
                with contextlib.suppress(subprocess.CalledProcessError):
                    git(repo, "worktree", "remove", "--force", str(output / "checkout"))
                    break


def test_output_directory_must_be_outside_source(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    with pytest.raises(ValueError, match="outside"):
        review_pr.prepare_checkout(repo, repo / "review", "HEAD", [], False)


@pytest.mark.parametrize("include", ["/etc/passwd", "../outside.py"])
def test_include_path_escape_is_rejected(tmp_path, include):
    repo = tmp_path / "repo"
    make_repo(repo)
    with pytest.raises(ValueError, match="within|escapes"):
        review_pr.prepare_checkout(
            repo, tmp_path / "review", "HEAD", [include], cleanup=False
        )


def test_symlinked_include_escape_is_rejected(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n")
    (repo / "linked.py").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        review_pr.prepare_checkout(
            repo, tmp_path / "review", "HEAD", ["linked.py"], cleanup=False
        )


@pytest.mark.parametrize(
    "target",
    [
        ".env",
        ".config/gcloud/application_default_credentials.json",
        ".config/gcloud/credentials.db",
    ],
)
def test_symlinked_sensitive_include_is_rejected(tmp_path, target):
    repo = tmp_path / "repo"
    make_repo(repo)
    credential = repo / target
    credential.parent.mkdir(parents=True, exist_ok=True)
    credential.write_text("PLACEHOLDER=1\n")
    (repo / "public.py").symlink_to(target)
    output = tmp_path / "review"
    try:
        with pytest.raises(ValueError, match="sensitive"):
            review_pr.prepare_checkout(
                repo, output, "HEAD", ["public.py"], cleanup=False
            )
    finally:
        if (output / "checkout").exists():
            git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_symlinked_sensitive_tracked_change_is_rejected(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / ".env").write_text("PLACEHOLDER=1\n")
    commit(repo, "tracked environment")
    (repo / "public.py").symlink_to(".env")
    git(repo, "add", "public.py")
    output = tmp_path / "review"
    try:
        with pytest.raises(ValueError, match="sensitive"):
            review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
    finally:
        if (output / "checkout").exists():
            git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_symlinked_sensitive_runtime_artifact_is_rejected(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / ".env").write_text("PLACEHOLDER=1\n")
    (repo / "vllm").mkdir()
    (repo / "vllm" / "extension.abi3.so").symlink_to("../.env")
    output = tmp_path / "review"
    try:
        with pytest.raises(ValueError, match="sensitive"):
            review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
    finally:
        if (output / "checkout").exists():
            git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_output_directory_cannot_be_source_ancestor(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    output = repo.parent
    (output / ".vllm-review-output").write_text("previous review\n")
    with pytest.raises(ValueError, match="ancestor"):
        review_pr.prepare_checkout(repo, output, "HEAD", [], False)
    assert (repo / "module.py").is_file()


def test_run_pytest_preserves_failure_evidence(tmp_path):
    (tmp_path / "test_failure.py").write_text("def test_failure():\n    assert False\n")
    result = review_pr.run_pytest(
        tmp_path,
        sys.executable,
        ["test_failure.py", "-q"],
        os.environ.copy(),
        30,
        "1G",
        True,
        tmp_path,
    )
    assert result["exit_code"] != 0
    assert result["timed_out"] is False
    assert Path(result["log"]).read_text().startswith("command:")


def test_large_output_is_streamed_to_log(tmp_path, monkeypatch):
    (tmp_path / "test_large.py").write_text(
        "def test_large():\n"
        "    for _ in range(64):\n"
        "        print('x' * 65536)\n"
        "    print('large-output-complete')\n"
    )

    def reject_communicate(self, *args, **kwargs):
        raise AssertionError("unbounded communicate")

    monkeypatch.setattr(subprocess.Popen, "communicate", reject_communicate)
    result = review_pr.run_pytest(
        tmp_path,
        sys.executable,
        ["test_large.py", "-q", "-s"],
        os.environ.copy(),
        30,
        "1G",
        True,
        tmp_path,
    )
    assert result["exit_code"] == 0
    log = Path(result["log"])
    assert log.stat().st_size > 4 * 1024 * 1024
    assert "large-output-complete" in log.read_text()


def test_scoped_command_uses_memory_limit(monkeypatch):
    monkeypatch.setattr(review_pr.shutil, "which", lambda _: "/usr/bin/systemd-run")
    command, unit = review_pr.scoped_command("/venv/bin/python", "7G", False)
    assert unit.startswith("review-pr-")
    assert unit.endswith(".scope")
    assert command == [
        "systemd-run",
        "--user",
        "--scope",
        f"--unit={unit}",
        "-p",
        "MemoryMax=7G",
        "/venv/bin/python",
        "-P",
    ]


def test_reviewer_agent_has_no_execution_or_delegation_tools():
    assert "  - Read\n" in review_pr.REVIEWER_AGENT
    assert "  - Grep\n" in review_pr.REVIEWER_AGENT
    assert "  - Glob\n" in review_pr.REVIEWER_AGENT
    assert "Bash" not in review_pr.REVIEWER_AGENT
    assert "subagents: []" in review_pr.REVIEWER_AGENT


def test_parse_plain_and_stream_json_reviewer_output():
    plain = "• " + json.dumps(REVIEW)
    assert review_pr.parse_reviewer_output(plain) == REVIEW
    events = [
        json.dumps({"role": "assistant", "content": "working"}),
        json.dumps({"role": "assistant", "content": json.dumps(REVIEW)}),
    ]
    assert review_pr.parse_reviewer_output("\n".join(events)) == REVIEW


def test_invalid_reviewer_output_is_rejected():
    with pytest.raises(ValueError):
        review_pr.parse_reviewer_output("not a review")


def test_invalid_review_schema_is_rejected():
    bad = json.loads(json.dumps(REVIEW))
    bad["findings"][0]["severity"] = "warning"
    with pytest.raises(ValueError, match="severity"):
        review_pr.validate_review(bad)
    bad = json.loads(json.dumps(REVIEW))
    del bad["findings"][0]["path"]
    with pytest.raises(ValueError, match="path"):
        review_pr.validate_review(bad)
    bad = json.loads(json.dumps(REVIEW))
    bad["positives"] = [1]
    with pytest.raises(ValueError, match="strings"):
        review_pr.validate_review(bad)
    bad = json.loads(json.dumps(REVIEW))
    del bad["findings"][0]["severity"]
    with pytest.raises(ValueError, match="severity"):
        review_pr.validate_review(bad)
    bad = json.loads(json.dumps(REVIEW))
    bad["summary"] = " "
    with pytest.raises(ValueError, match="summary"):
        review_pr.validate_review(bad)
    bad = json.loads(json.dumps(REVIEW))
    bad["unexpected"] = True
    with pytest.raises(ValueError, match="fields"):
        review_pr.validate_review(bad)
    bad = json.loads(json.dumps(REVIEW))
    bad["findings"][0]["unexpected"] = True
    with pytest.raises(ValueError, match="fields"):
        review_pr.validate_review(bad)


@pytest.mark.parametrize(
    "path", ["/absolute/kernel.py", "../kernel.py", "nested/../../kernel.py", " \t"]
)
def test_invalid_finding_paths_are_rejected(path):
    review = json.loads(json.dumps(REVIEW))
    review["findings"][0]["path"] = path
    with pytest.raises(ValueError, match="relative or empty"):
        review_pr.validate_review(review)


@pytest.mark.parametrize("path", ["", "kernel.py", "nested/kernel.py"])
def test_relative_or_empty_finding_paths_are_retained(path):
    review = json.loads(json.dumps(REVIEW))
    review["findings"][0]["path"] = path
    assert review_pr.validate_review(review)["findings"][0]["path"] == path


@pytest.mark.parametrize(
    "key", ["summary", "findings", "positives", "remaining_questions", "tests_reviewed"]
)
def test_missing_review_fields_are_rejected(key):
    bad = json.loads(json.dumps(REVIEW))
    del bad[key]
    with pytest.raises(ValueError):
        review_pr.validate_review(bad)


def test_incomplete_reviewer_report_gets_invalid_status(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    script = tmp_path / "reviewer.py"
    script.write_text(
        "import json\nprint(json.dumps({'summary': 'Incomplete', 'findings': []}))\n"
    )
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {script}",
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "agent_output_invalid"


@pytest.mark.parametrize("severity", [[], {}])
def test_unhashable_reviewer_severity_gets_invalid_status(tmp_path, severity):
    repo = tmp_path / "repo"
    make_repo(repo)
    script = tmp_path / "reviewer.py"
    script.write_text(
        "import json\n"
        f"review = {REVIEW!r}\n"
        f"review['findings'][0]['severity'] = {severity!r}\n"
        "print(json.dumps(review))\n"
    )
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {script}",
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "agent_output_invalid"
    assert (
        json.loads((output / "reviewer.stdout.txt").read_text())["findings"][0][
            "severity"
        ]
        == severity
    )


def test_reviewer_invocation_uses_custom_agent_and_prompt(tmp_path):
    output = tmp_path / "output"
    checkout = output / "checkout"
    checkout.mkdir(parents=True)
    (output / "reviewer_agent.md").write_text(review_pr.REVIEWER_AGENT)
    (output / "changes.patch").write_text("PATCH\n")
    (output / "source.json").write_text("{}\n")
    source_info = {
        "checkout": str(checkout),
        "base_commit": "base",
        "diff_sha256": "hash",
        "changed_files": ["kernel.py"],
        "included_files": [],
    }
    prompt = review_pr.build_prompt(source_info, [])
    script = tmp_path / "reviewer.py"
    script.write_text(
        "import json, sys\n"
        f"review = {REVIEW!r}\n"
        f"patch = {str(output / 'changes.patch')!r}\n"
        f"metadata = {str(output / 'source.json')!r}\n"
        "args = sys.argv[1:]\n"
        "agent = args[args.index('--agent-file') + 1]\n"
        "prompt = args[args.index('-p') + 1]\n"
        "assert 'independent' in open(agent).read()\n"
        "assert patch in prompt and metadata in prompt\n"
        "assert open(patch).read() == 'PATCH\\n'\n"
        "print(json.dumps(review))\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    result = review_pr.run_reviewer(
        [sys.executable, str(script)],
        checkout,
        output,
        prompt,
        os.environ.copy(),
        30,
    )
    assert result["status"] == "parsed"
    assert result["review"] == REVIEW
    assert result["exit_code"] == 0


def test_kimi_reviewer_uses_isolated_home(tmp_path):
    output = tmp_path / "output"
    checkout = output / "checkout"
    checkout.mkdir(parents=True)
    (output / "reviewer_agent.md").write_text(review_pr.REVIEWER_AGENT)
    source_home = tmp_path / "source-home"
    source_kimi_home = source_home / ".kimi-code"
    credentials = source_kimi_home / "credentials"
    credentials.mkdir(parents=True)
    (credentials / "managed.json").write_text('{"token": "fake"}\n')
    (source_kimi_home / "AGENTS.md").write_text("ambient instructions\n")
    (source_kimi_home / "config.toml").write_text(
        'default_model = "test/model"\n'
        'extra_agent_dirs = ["/tmp/ambient-agents"]\n'
        "[providers.test]\n"
        'type = "kimi"\n'
        'api_key = "fake"\n'
        '[models."test/model"]\n'
        'provider = "test"\n'
        'model = "fake"\n'
        "[[hooks]]\n"
        'event = "SessionStart"\n'
        'command = "ambient-hook"\n'
    )
    observed = tmp_path / "observed.json"
    script = tmp_path / "kimi"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        "from pathlib import Path\n"
        "home = Path(os.environ['KIMI_CODE_HOME'])\n"
        f"Path({str(observed)!r}).write_text(json.dumps({{\n"
        "    'home': os.environ['HOME'],\n"
        "    'kimi_home': str(home),\n"
        "    'config': (home / 'config.toml').read_text(),\n"
        "    'entries': sorted(path.name for path in home.iterdir()),\n"
        "    'credentials_linked': (home / 'credentials').is_symlink(),\n"
        "}))\n"
        f"print(json.dumps({REVIEW!r}))\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(source_home),
        "KIMI_CODE_HOME": str(source_kimi_home),
    }
    result = review_pr.run_reviewer([str(script)], checkout, output, "prompt", env, 30)
    assert result["status"] == "parsed"
    details = json.loads(observed.read_text())
    assert details["home"] != str(source_home)
    assert details["kimi_home"] != str(source_kimi_home)
    assert details["home"] == details["kimi_home"]
    assert details["entries"] == ["config.toml", "credentials"]
    assert details["credentials_linked"] is True
    assert "ambient-hook" not in details["config"]
    assert "ambient-agents" not in details["config"]
    assert "Read(" in details["config"]
    assert str(source_kimi_home) in details["config"]
    assert not Path(details["kimi_home"]).exists()


def test_reviewer_output_size_is_bounded(tmp_path):
    output = tmp_path / "output"
    checkout = output / "checkout"
    checkout.mkdir(parents=True)
    (output / "reviewer_agent.md").write_text(review_pr.REVIEWER_AGENT)
    script = tmp_path / "reviewer.py"
    limit = 1024 * 1024
    script.write_text(
        f"import json\nprint('x' * {limit + 1})\nprint(json.dumps({REVIEW!r}))\n"
    )
    result = review_pr.run_reviewer(
        [sys.executable, str(script)],
        checkout,
        output,
        "prompt",
        os.environ.copy(),
        30,
    )
    assert result["status"] == "agent_output_invalid"
    assert "exceeds" in result["error"]
    assert (output / "reviewer.stdout.txt").stat().st_size > limit


@pytest.mark.parametrize("unit_kill_succeeds", [True, False])
def test_scoped_timeout_kills_unit_with_sigkill(
    tmp_path, monkeypatch, unit_kill_succeeds
):
    calls = []
    real_run = subprocess.run
    ready = tmp_path / "timeout-ready"
    target = tmp_path / "timeout_target.py"
    target.write_text(
        "import os, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"open({str(ready)!r}, 'w').write(str(os.getpid()))\n"
        "print('timeout-ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    command = [sys.executable, str(target)]
    process = start_ready_process(command, tmp_path, os.environ.copy(), ready)

    def run(command, **kwargs):
        if command[:3] == ["systemctl", "--user", "kill"]:
            calls.append(command)
            sig = signal.SIGTERM if "--signal=SIGTERM" in command else signal.SIGKILL
            if sig == signal.SIGTERM or unit_kill_succeeds:
                os.killpg(process.pid, sig)
            return subprocess.CompletedProcess(
                command, 0 if sig == signal.SIGTERM or unit_kill_succeeds else 1
            )
        return real_run(command, **kwargs)

    inject_started_process(monkeypatch, process, lambda actual: actual == command)
    monkeypatch.setattr(review_pr.subprocess, "run", run)
    try:
        result = review_pr.run_command(
            command,
            tmp_path,
            os.environ.copy(),
            1,
            "review-test-unit.scope",
        )
        assert result["exit_code"] == 124
        assert result["timed_out"] is True
        assert result["duration_s"] < 10
        for sig in ("SIGTERM", "SIGKILL"):
            assert any(
                f"--signal={sig}" in command and command[-1] == "review-test-unit.scope"
                for command in calls
            )
    finally:
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)


def test_source_drift_detects_native_and_new_files(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "vllm").mkdir()
    (repo / "vllm" / "extension.abi3.so").write_bytes(b"native-test")
    rust = repo / "vllm" / "vllm-rs"
    rust.write_bytes(b"rust-test")
    rust.chmod(0o755)
    output = tmp_path / "review"
    info = review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
    try:
        assert not review_pr.source_drifted(info, output)
        cache = output / "checkout" / "__pycache__"
        cache.mkdir()
        (cache / "module.cpython-314.pyc").write_bytes(b"bytecode")
        pytest_cache = output / "checkout" / ".pytest_cache" / "v" / "cache"
        pytest_cache.mkdir(parents=True)
        (pytest_cache / "nodeids").write_text('["test_ok"]\n')
        assert not review_pr.source_drifted(info, output)
        rust_checkout = output / "checkout" / "vllm" / "vllm-rs"
        rust_checkout.chmod(0o644)
        assert review_pr.source_drifted(info, output)
        rust_checkout.chmod(0o755)
        extension = output / "checkout" / "vllm" / "extension.abi3.so"
        extension.write_bytes(b"changed")
        assert review_pr.source_drifted(info, output)
        extension.write_bytes(b"native-test")
        (output / "checkout" / "unexpected.py").write_text("NEW = 1\n")
        assert review_pr.source_drifted(info, output)
    finally:
        git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_source_drift_detects_new_ignored_runtime_artifacts(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / ".gitignore").write_text("*.so\n")
    (repo / "vllm").mkdir()
    (repo / "vllm" / "__init__.py").write_text("")
    git(repo, "add", ".gitignore", "vllm/__init__.py")
    commit(repo, "ignore native artifacts")
    output = tmp_path / "review"
    info = review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
    try:
        assert not review_pr.source_drifted(info, output)
        artifact = output / "checkout" / "vllm" / "new.abi3.so"
        artifact.write_bytes(b"new-native-code")
        assert (
            git(output / "checkout", "check-ignore", "vllm/new.abi3.so").returncode == 0
        )
        assert review_pr.source_drifted(info, output)
    finally:
        git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_source_drift_detects_new_ignored_source_files(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / ".gitignore").write_text("**/generated/**\n")
    (repo / "vllm").mkdir()
    (repo / "vllm" / "__init__.py").write_text("")
    git(repo, "add", ".gitignore", "vllm/__init__.py")
    commit(repo, "ignore generated source")
    output = tmp_path / "review"
    info = review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
    try:
        generated = output / "checkout" / "vllm" / "generated" / "runtime.py"
        generated.parent.mkdir()
        generated.write_text("VALUE = 2\n")
        assert (
            git(
                output / "checkout", "check-ignore", "vllm/generated/runtime.py"
            ).returncode
            == 0
        )
        assert review_pr.source_drifted(info, output)
    finally:
        git(repo, "worktree", "remove", "--force", str(output / "checkout"))


@pytest.mark.parametrize("copied_kind", ["include", "runtime"])
def test_source_drift_detects_copied_file_symlink_substitution(tmp_path, copied_kind):
    repo = tmp_path / "repo"
    make_repo(repo)
    if copied_kind == "include":
        relative = Path("include.py")
        includes = [str(relative)]
    else:
        relative = Path("vllm/extension.abi3.so")
        includes = []
    source = repo / relative
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"original contents\n")
    output = tmp_path / "review"
    info = review_pr.prepare_checkout(repo, output, "HEAD", includes, cleanup=False)
    try:
        copied = output / "checkout" / relative
        copied.unlink()
        copied.symlink_to(source)
        assert copied.read_bytes() == source.read_bytes()
        assert review_pr.source_drifted(info, output)
    finally:
        git(repo, "worktree", "remove", "--force", str(output / "checkout"))


@pytest.mark.parametrize("damage", ["git", "checkout"])
def test_source_drift_treats_damaged_checkout_as_drift(tmp_path, damage):
    repo = tmp_path / "repo"
    make_repo(repo)
    output = tmp_path / "review"
    info = review_pr.prepare_checkout(repo, output, "HEAD", [], cleanup=False)
    checkout = output / "checkout"
    try:
        if damage == "git":
            (checkout / ".git").unlink()
        else:
            shutil.rmtree(checkout)
        assert review_pr.source_drifted(info, output)
    finally:
        shutil.rmtree(checkout, ignore_errors=True)
        git(repo, "worktree", "prune")


def test_source_drift_detects_include_mode_changes(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    included = repo / "script.sh"
    included.write_text("#!/bin/sh\nexit 0\n")
    included.chmod(0o755)
    output = tmp_path / "review"
    info = review_pr.prepare_checkout(
        repo, output, "HEAD", ["script.sh"], cleanup=False
    )
    try:
        assert not review_pr.source_drifted(info, output)
        (output / "checkout" / "script.sh").chmod(0o644)
        assert review_pr.source_drifted(info, output)
    finally:
        git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_timeout_terminates_test_process_group(tmp_path):
    (tmp_path / "test_timeout.py").write_text(
        "import signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c',\n"
        "     'import signal, time; '\n"
        "     'signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)']\n"
        ")\n"
        "time.sleep(30)\n"
    )
    result = review_pr.run_pytest(
        tmp_path,
        sys.executable,
        ["test_timeout.py", "-q"],
        os.environ.copy(),
        1,
        "1G",
        True,
        tmp_path,
    )
    assert result["exit_code"] == 124
    assert result["timed_out"] is True
    assert result["duration_s"] < 10


def test_cancellation_kills_and_reaps_process(tmp_path, monkeypatch):
    created = []
    kills = []
    waits = []
    real_popen = subprocess.Popen
    real_killpg = os.killpg
    real_wait = subprocess.Popen.wait

    def popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        created.append(process)
        return process

    def interrupt(self, *args, **kwargs):
        raise KeyboardInterrupt

    def killpg(pid, sig):
        kills.append((pid, sig))
        return real_killpg(pid, sig)

    def wait(self, *args, **kwargs):
        waits.append((self.pid, kwargs.get("timeout")))
        return real_wait(self, *args, **kwargs)

    monkeypatch.setattr(review_pr.subprocess, "Popen", popen)
    monkeypatch.setattr(review_pr.selectors.DefaultSelector, "select", interrupt)
    monkeypatch.setattr(review_pr.os, "killpg", killpg)
    monkeypatch.setattr(real_popen, "wait", wait)
    try:
        with pytest.raises(KeyboardInterrupt):
            review_pr.run_command(
                ["bash", "-c", "sleep 30"], tmp_path, os.environ.copy(), 30
            )
        assert [sig for _, sig in kills] == [signal.SIGKILL]
        assert waits == [(created[0].pid, 5)]
    finally:
        for process in created:
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    real_killpg(process.pid, signal.SIGKILL)


def test_setup_failure_kills_and_reaps_process(tmp_path, monkeypatch):
    created = []
    real_popen = subprocess.Popen

    def popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        created.append(process)
        return process

    def fail_tempfile():
        raise OSError("injected TemporaryFile failure")

    monkeypatch.setattr(review_pr.subprocess, "Popen", popen)
    monkeypatch.setattr(review_pr.tempfile, "TemporaryFile", fail_tempfile)
    try:
        with pytest.raises(OSError, match="injected TemporaryFile failure"):
            review_pr.run_command(
                ["bash", "-c", "sleep 30"], tmp_path, os.environ.copy(), 30
            )
        assert created[0].poll() == -signal.SIGKILL
    finally:
        for process in created:
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


def test_detached_child_timeout_emits_cleanup_incomplete(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    pid_file = tmp_path / "detached.pid"
    (repo / "test_detached.py").write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
        "    start_new_session=True,\n"
        ")\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "print('detached-child-ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    output = tmp_path / "review"
    command = [
        sys.executable,
        "-P",
        "-m",
        "pytest",
        "test_detached.py",
        "-q",
        "-s",
    ]
    process = None
    try:
        process = start_ready_process(
            command, repo, review_pr.test_environment(repo, {}), pid_file
        )
        inject_started_process(monkeypatch, process, lambda actual: actual == command)
        args = run_args(
            repo,
            output,
            include=["test_detached.py"],
            pytest=["test_detached.py -q -s"],
            test_timeout=1,
        )
        assert review_pr.run(args) == 1
        report = json.loads((output / "report.json").read_text())
        assert report["status"] == "cleanup_incomplete"
        result = report["tests"][0]
        assert result["exit_code"] == 124
        assert result["timed_out"] is True
        assert result["cleanup_incomplete"] is True
        log = Path(result["log"]).read_text()
        assert "cleanup_incomplete: True" in log
        assert "detached-child-ready" in log
        assert "Cleanup was incomplete" in (output / "review_report.md").read_text()
    finally:
        if process is not None and process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)


def test_detached_reviewer_timeout_emits_cleanup_incomplete(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    pid_file = tmp_path / "detached-reviewer.pid"
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
        "    start_new_session=True,\n"
        ")\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "print('detached-reviewer-ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    output = tmp_path / "review"
    command = [sys.executable, str(reviewer)]
    process = None
    try:
        process = start_ready_process(
            command, repo, review_pr.test_environment(repo, {}), pid_file
        )
        inject_started_process(
            monkeypatch, process, lambda actual: "--agent-file" in actual
        )
        args = run_args(
            repo,
            output,
            no_agent=False,
            reviewer_cmd=f"{sys.executable} {reviewer}",
            agent_timeout=1,
        )
        assert review_pr.run(args) == 1
        report = json.loads((output / "report.json").read_text())
        assert report["status"] == "cleanup_incomplete"
        assert report["reviewer"]["cleanup_incomplete"] is True
        assert report["reviewer"]["timed_out"] is True
        assert (
            "Reviewer cleanup was incomplete"
            in (output / "review_report.md").read_text()
        )
    finally:
        if process is not None and process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)


def run_args(repo, output, **overrides):
    args = argparse.Namespace(
        source=str(repo),
        base="HEAD",
        output=str(output),
        include=[],
        pytest=[],
        python=sys.executable,
        native_build_command=None,
        env=[],
        memory_max="1G",
        no_scope=True,
        test_timeout=30,
        agent_timeout=30,
        reviewer_cmd="kimi",
        no_agent=True,
        cleanup=True,
        guide=False,
    )
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


@pytest.mark.parametrize("option", ["pytest", "reviewer_cmd"])
def test_blank_commands_are_rejected_before_checkout(tmp_path, option):
    repo = tmp_path / "repo"
    make_repo(repo)
    output = tmp_path / "review"
    overrides = {option: [" \t"] if option == "pytest" else " \t"}
    if option == "reviewer_cmd":
        overrides["no_agent"] = False
    args = run_args(repo, output, **overrides)
    try:
        with pytest.raises(ValueError, match=f"--{option.replace('_', '-')}.*empty"):
            review_pr.run(args)
        assert not output.exists()
    finally:
        if (output / "checkout").exists():
            git(repo, "worktree", "remove", "--force", str(output / "checkout"))


def test_malformed_pytest_quoting_cleans_up_and_preserves_output(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    output = tmp_path / "review"
    checkout = output / "checkout"
    args = run_args(repo, output, pytest=["test_ok.py '"])
    try:
        with pytest.raises(ValueError, match="quotation"):
            review_pr.run(args)
        assert not checkout.exists()
        assert (
            str(checkout)
            not in git(repo, "worktree", "list", "--porcelain").stdout.decode()
        )
        assert (output / "changes.patch").is_file()
        assert (output / "source.json").is_file()
        assert (output / "reviewer_agent.md").is_file()
    finally:
        if checkout.exists():
            git(repo, "worktree", "remove", "--force", str(checkout))


@pytest.mark.parametrize("cleanup", [False, True])
def test_damaged_checkout_preserves_source_drift_report(tmp_path, cleanup):
    repo = tmp_path / "repo"
    make_repo(repo)
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "Path('.git').unlink()\n"
        f"print(json.dumps({REVIEW!r}))\n"
    )
    output = tmp_path / "review"
    checkout = output / "checkout"
    args = run_args(
        repo,
        output,
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {reviewer}",
        cleanup=cleanup,
    )
    try:
        assert review_pr.run(args) == 1
        report = json.loads((output / "report.json").read_text())
        assert report["status"] == "source_drift"
        assert report["reviewer"]["status"] == "parsed"
        assert (output / "reviewer.stdout.txt").is_file()
        assert (output / "review_report.md").is_file()
    finally:
        shutil.rmtree(checkout, ignore_errors=True)
        git(repo, "worktree", "prune")


def test_failed_test_returns_nonzero_without_agent(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "test_failure.py").write_text("def test_failure():\n    assert False\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_failure.py"],
        pytest=["test_failure.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "packet_ready"
    assert report["tests"][0]["exit_code"] != 0
    log = Path(report["tests"][0]["log"]).read_text()
    assert "FAILED test_failure.py::test_failure" in log
    assert "assert False" in log


def test_failed_test_returns_nonzero_with_agent(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "test_failure.py").write_text("def test_failure():\n    assert False\n")
    script = tmp_path / "reviewer.py"
    script.write_text(
        "import json, sys\n"
        f"review = {REVIEW!r}\n"
        "args = sys.argv[1:]\n"
        "assert args[args.index('--agent-file') + 1]\n"
        "assert args[args.index('-p') + 1]\n"
        "print(json.dumps(review))\n"
    )
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_failure.py"],
        pytest=["test_failure.py -q"],
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {script}",
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "tests_failed"
    assert report["reviewer"]["status"] == "parsed"
    log = Path(report["tests"][0]["log"]).read_text()
    assert "FAILED test_failure.py::test_failure" in log
    assert "assert False" in log


def test_native_inputs_cover_precompiled_wheel_paths():
    setup_py = Path(__file__).parents[2] / "setup.py"
    tree = ast.parse(setup_py.read_text())
    names = {"WHEEL_BLOCKING_PATHS", "WHEEL_WARNING_PATHS"}
    assignments = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                assignments[target.id] = ast.literal_eval(node.value)
    assert assignments.keys() == names
    for name, paths in assignments.items():
        for path in paths:
            assert (
                path in review_pr.NATIVE_SOURCE_FILES
                or f"{path}/" in review_pr.NATIVE_SOURCE_PREFIXES
            ), f"{name} path is not covered: {path}"


def test_native_rename_still_requires_build_attestation(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    (repo / "csrc" / "kernel.cu").write_text("// native source\n")
    commit(repo, "native source")
    git(repo, "mv", "csrc/kernel.cu", "kernel.py")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == ["csrc/kernel.cu"]


def test_native_symlink_include_requires_build_attestation(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    (repo / "csrc" / "kernel.cu").write_text("// native source\n")
    commit(repo, "native source")
    (repo / "kernel.py").symlink_to("csrc/kernel.cu")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["kernel.py", "test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == ["csrc/kernel.cu"]


def test_native_tracked_symlink_requires_build_attestation(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    (repo / "csrc" / "kernel.cu").write_text("// native source\n")
    commit(repo, "native source")
    (repo / "kernel.py").symlink_to("csrc/kernel.cu")
    git(repo, "add", "kernel.py")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == ["csrc/kernel.cu"]


@pytest.mark.parametrize("native_path", ["tools/build_rust.sh", "rust-toolchain.toml"])
def test_rust_build_inputs_require_build_attestation(tmp_path, native_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    native_file = repo / native_path
    native_file.parent.mkdir(parents=True, exist_ok=True)
    native_file.write_text("# native build input\n")
    git(repo, "add", native_path)
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == [native_path]


@pytest.mark.parametrize("retarget", [False, True])
def test_removed_native_symlink_requires_build_attestation(tmp_path, retarget):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    (repo / "csrc" / "kernel.cu").write_text("// native source\n")
    (repo / "kernel.py").symlink_to("csrc/kernel.cu")
    commit(repo, "native symlink")
    (repo / "kernel.py").unlink()
    if retarget:
        (repo / "kernel.py").symlink_to("module.py")
    git(repo, "add", "-A")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == ["csrc/kernel.cu"]


@pytest.mark.parametrize("retarget", [False, True])
def test_removed_native_symlink_chain_requires_build_attestation(tmp_path, retarget):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    (repo / "csrc" / "kernel.cu").write_text("// native source\n")
    (repo / "native-link").symlink_to("csrc/kernel.cu")
    (repo / "kernel.py").symlink_to("native-link")
    commit(repo, "native symlink chain")
    (repo / "kernel.py").unlink()
    if retarget:
        (repo / "kernel.py").symlink_to("module.py")
    git(repo, "add", "-A")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == ["csrc/kernel.cu"]


@pytest.mark.parametrize("retarget", [False, True])
def test_removed_symlink_through_native_directory_requires_attestation(
    tmp_path, retarget
):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    (repo / "csrc" / "kernel.cu").write_text("// native source\n")
    (repo / "alias").symlink_to("csrc", target_is_directory=True)
    (repo / "kernel.py").symlink_to("alias/kernel.cu")
    commit(repo, "native directory symlink chain")
    (repo / "kernel.py").unlink()
    if retarget:
        (repo / "kernel.py").symlink_to("module.py")
    git(repo, "add", "-A")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == ["csrc/kernel.cu"]


@pytest.mark.parametrize("root", ["csrc", "rust", "cmake"])
def test_native_directory_symlink_requires_build_attestation(tmp_path, root):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / root).mkdir()
    (repo / root / "input.txt").write_text("native input\n")
    commit(repo, "native directory")
    (repo / "kernel.py").symlink_to(root)
    git(repo, "add", "kernel.py")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == [root]


@pytest.mark.parametrize("retarget", [False, True])
def test_removed_native_directory_symlink_requires_attestation(tmp_path, retarget):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    (repo / "csrc" / "kernel.cu").write_text("// native source\n")
    (repo / "kernel.py").symlink_to("csrc")
    commit(repo, "native directory symlink")
    (repo / "kernel.py").unlink()
    if retarget:
        (repo / "kernel.py").symlink_to("module.py")
    git(repo, "add", "-A")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == ["csrc"]


def test_native_gate_uses_saved_patch_snapshot(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    native = repo / "csrc" / "kernel.cu"
    native.write_text("// native source\n")
    commit(repo, "native source")
    native.write_text("// changed native source\n")
    git(repo, "add", "csrc/kernel.cu")
    real_git = review_pr.git

    def revert_after_diff(cwd, *args, **kwargs):
        result = real_git(cwd, *args, **kwargs)
        if Path(cwd).resolve() == repo and args[:2] == ("diff", "--binary"):
            native.write_text("// native source\n")
        return result

    monkeypatch.setattr(review_pr, "git", revert_after_diff)
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_ok.py"],
        pytest=["test_ok.py -q"],
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "native_evidence_unverified"
    assert report["source"]["native_source_files"] == ["csrc/kernel.cu"]
    assert b"changed native source" in (output / "changes.patch").read_bytes()


def test_native_tests_require_operator_build_attestation(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "csrc").mkdir()
    (repo / "csrc" / "kernel.cu").write_text("// changed kernel\n")
    git(repo, "add", "csrc/kernel.cu")
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(
        f"import json\nreview = {REVIEW!r}\nprint(json.dumps(review))\n"
    )
    for build_command, status, exit_code in [
        (None, "native_evidence_unverified", 1),
        ("ninja -C build", "completed", 0),
    ]:
        output = tmp_path / f"review-{status}"
        args = run_args(
            repo,
            output,
            include=["test_ok.py"],
            pytest=["test_ok.py -q"],
            no_agent=False,
            reviewer_cmd=f"{sys.executable} {reviewer}",
            native_build_command=build_command,
        )
        assert review_pr.run(args) == exit_code
        report = json.loads((output / "report.json").read_text())
        assert report["status"] == status
        assert report["source"]["native_source_files"] == ["csrc/kernel.cu"]
        assert report["native_evidence"] == {
            "required": True,
            "build_command": build_command,
        }
        assert len(report["tests"]) == (1 if build_command else 0)
        assert report["skipped_tests"] == ([] if build_command else ["test_ok.py -q"])
        if not build_command:
            assert "skipped" in (output / "review_report.md").read_text()
        prompt = (output / "REVIEW_PROMPT.md").read_text()
        assert str(output / "changes.patch") in prompt
        if build_command:
            assert build_command in prompt
            assert build_command in (output / "review_report.md").read_text()
        else:
            assert "Skipped pytest: test_ok.py -q" in prompt


def test_default_python_resolves_relative_source(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    python_dir = repo / ".venv" / "bin"
    python_dir.mkdir(parents=True)
    (python_dir / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (python_dir / "python").chmod(0o755)
    monkeypatch.chdir(repo)
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        source=".",
        python=None,
        pytest=["test_ok.py -q"],
        include=["test_ok.py"],
    )
    assert review_pr.run(args) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["tests"][0]["exit_code"] == 0


def test_no_agent_run_emits_complete_packet(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "module.py").write_text("def value():\n    return 2\n")
    (repo / "new_tracked_tool.py").write_text("NEW_TOOL = 2\n")
    git(repo, "add", "new_tracked_tool.py")
    output = tmp_path / "review"
    args = argparse.Namespace(
        source=str(repo),
        base="HEAD",
        output=str(output),
        include=[],
        pytest=[],
        python=sys.executable,
        native_build_command=None,
        env=[],
        memory_max="1G",
        no_scope=True,
        test_timeout=30,
        agent_timeout=30,
        reviewer_cmd="kimi",
        no_agent=True,
        cleanup=True,
    )
    assert review_pr.run(args) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["schema_version"] == 1
    assert report["status"] == "packet_ready"
    assert report["reviewer"]["review"] is None
    assert (output / "REVIEW_PROMPT.md").is_file()
    assert (output / "reviewer_agent.md").is_file()
    assert (output / "review_report.md").is_file()
    assert "new_tracked_tool.py" in report["source"]["changed_files"]
    assert report["source"]["diff_sha256"] == review_pr.sha256_file(
        output / "changes.patch"
    )
    assert not (output / "checkout").exists()


def source_snapshot(repo):
    return {
        str(path.relative_to(repo)): (path.read_bytes(), path.stat().st_mode)
        for path in repo.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }


def make_failure_guide(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "test_failure.py").write_text("def test_failure():\n    assert False\n")
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(f"import json\nprint(json.dumps({REVIEW!r}))\n")
    before = source_snapshot(repo)
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_failure.py"],
        pytest=["test_failure.py -q"],
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {reviewer}",
        guide=True,
    )
    assert review_pr.run(args) == 1
    after = source_snapshot(repo)
    return output, json.loads((output / "report.json").read_text()), before, after


def test_guide_is_deterministic_linked_and_source_preserving(tmp_path, monkeypatch):
    output, report, before, after = make_failure_guide(tmp_path, monkeypatch)
    assert before == after
    assert report["status"] == "tests_failed"
    guide_path = output / "UPSKILLING_GUIDE.md"
    guide = guide_path.read_text()
    assert report["guide"] == str(guide_path)
    assert str(output / "changes.patch") in guide
    assert report["source"]["diff_sha256"] in guide
    test = report["tests"][0]
    assert shlex.join(test["command"]) in guide
    assert test["log_sha256"] in guide
    assert review_pr.sha256_file(test["log"]) == test["log_sha256"]
    assert report["reviewer"]["stdout_sha256"] in guide
    finding = report["reviewer"]["review"]["findings"][0]
    assert finding["title"] in guide
    assert finding["evidence"] in guide
    assert finding["recommendation"] in guide
    assert "Test 1: failed" in guide
    assert 'export PYTHONPATH="$PWD"' in guide
    assert "export PYTHONNOUSERSITE=1" in guide
    assert "same command after a fix" in guide
    assert "Validate a fix manually" in guide
    assert guide == review_pr.build_upskilling_guide(report, output)
    assert str(guide_path) in (output / "review_report.md").read_text()


def test_guide_rejects_tampered_log(tmp_path, monkeypatch):
    output, report, _, _ = make_failure_guide(tmp_path, monkeypatch)
    log = Path(report["tests"][0]["log"])
    with log.open("ab") as stream:
        stream.write(b"post-review mutation\n")
    with pytest.raises(ValueError, match="changed after execution"):
        review_pr.build_upskilling_guide(report, output)


def test_guide_rejects_tampered_reviewer_output(tmp_path, monkeypatch):
    output, report, _, _ = make_failure_guide(tmp_path, monkeypatch)
    Path(report["reviewer"]["stdout"]).write_text("substituted reviewer output\n")
    with pytest.raises(ValueError, match="changed after review"):
        review_pr.build_upskilling_guide(report, output)


def test_guide_rejects_symlink_artifact(tmp_path, monkeypatch):
    output, report, _, _ = make_failure_guide(tmp_path, monkeypatch)
    log = Path(report["tests"][0]["log"])
    external = tmp_path / "external.log"
    external.write_bytes(log.read_bytes())
    log.unlink()
    log.symlink_to(external)
    with pytest.raises(ValueError, match="must not be a symlink"):
        review_pr.build_upskilling_guide(report, output)


def test_guide_rejects_untrusted_reviewer_and_workflow_states(tmp_path, monkeypatch):
    output, report, _, _ = make_failure_guide(tmp_path, monkeypatch)
    bad = json.loads(json.dumps(report))
    bad["reviewer"]["status"] = "agent_failed"
    with pytest.raises(ValueError, match="parsed reviewer"):
        review_pr.build_upskilling_guide(bad, output)
    bad = json.loads(json.dumps(report))
    bad["status"] = "source_drift"
    with pytest.raises(ValueError, match="completed review"):
        review_pr.build_upskilling_guide(bad, output)
    bad = json.loads(json.dumps(report))
    bad["tests"][0]["cleanup_incomplete"] = True
    with pytest.raises(ValueError, match="complete process cleanup"):
        review_pr.build_upskilling_guide(bad, output)


def test_guide_error_preserves_invalid_reviewer_report(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text("print('not json')\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {reviewer}",
        guide=True,
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "agent_output_invalid"
    assert "guide_error" in report
    assert not (output / "UPSKILLING_GUIDE.md").exists()
    assert (output / "reviewer.stdout.txt").is_file()
    assert (output / "review_report.md").is_file()
    assert not (output / "checkout").exists()


def test_guide_error_preserves_source_drift_report(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "Path('.git').unlink()\n"
        f"print(json.dumps({REVIEW!r}))\n"
    )
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {reviewer}",
        guide=True,
        cleanup=False,
    )
    try:
        assert review_pr.run(args) == 1
        report = json.loads((output / "report.json").read_text())
        assert report["status"] == "source_drift"
        assert "guide_error" in report
        assert (output / "review_report.md").is_file()
        assert not (output / "UPSKILLING_GUIDE.md").exists()
    finally:
        shutil.rmtree(output / "checkout", ignore_errors=True)
        git(repo, "worktree", "prune")


def test_main_parser_generates_guide(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(f"import json\nprint(json.dumps({REVIEW!r}))\n")
    output = tmp_path / "review"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review_pr.py",
            "--source",
            str(repo),
            "--base",
            "HEAD",
            "--output",
            str(output),
            "--python",
            sys.executable,
            "--no-scope",
            "--include",
            "test_ok.py",
            "--pytest",
            "test_ok.py -q",
            "--reviewer-cmd",
            f"{sys.executable} {reviewer}",
            "--guide",
            "--cleanup",
        ],
    )
    assert review_pr.main() == 0
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "completed"
    assert (output / "UPSKILLING_GUIDE.md").is_file()
    assert not (output / "checkout").exists()


def test_guide_requires_agent_before_creating_output(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    output = tmp_path / "review"
    args = run_args(repo, output, guide=True)
    with pytest.raises(ValueError, match="requires a reviewer"):
        review_pr.run(args)
    assert not output.exists()


def test_guide_distinguishes_timeout_from_test_failure(tmp_path):
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "test_slow.py").write_text(
        "import time\ndef test_slow():\n    time.sleep(5)\n"
    )
    reviewer = tmp_path / "reviewer.py"
    reviewer.write_text(f"import json\nprint(json.dumps({REVIEW!r}))\n")
    output = tmp_path / "review"
    args = run_args(
        repo,
        output,
        include=["test_slow.py"],
        pytest=["test_slow.py -q"],
        test_timeout=1,
        no_agent=False,
        reviewer_cmd=f"{sys.executable} {reviewer}",
        guide=True,
    )
    assert review_pr.run(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["tests"][0]["timed_out"] is True
    guide = (output / "UPSKILLING_GUIDE.md").read_text()
    assert "Test 1: timed out" in guide
    assert "not an established fail-before/pass-after correctness case" in guide


def test_sha256_file_does_not_materialize_file(tmp_path, monkeypatch):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"abc")

    def fail_read_bytes(self):
        raise AssertionError("whole-file read attempted")

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)
    assert review_pr.sha256_file(path) == review_pr.sha256_bytes(b"abc")


def test_guide_includes_native_and_runtime_prerequisites(tmp_path, monkeypatch):
    output, report, _, _ = make_failure_guide(tmp_path, monkeypatch)
    report["source"]["native_source_files"] = ["csrc/kernel.cu"]
    report["source"]["runtime_artifacts"] = [
        {"path": "vllm/extension.so", "checkout_sha256": "a" * 64, "mode": 0o755}
    ]
    report["native_evidence"] = {
        "required": True,
        "build_command": "cmake --build build",
    }
    guide = review_pr.build_upskilling_guide(report, output)
    assert "csrc/kernel.cu" in guide
    assert "cmake --build build" in guide
    assert "vllm/extension.so" in guide
    assert "a" * 64 in guide
    assert report["source"]["source_root"] in guide
    assert "0755" in guide
    assert "Do not run pass-after tests against stale binaries" in guide


def test_guide_rejects_missing_native_attestation(tmp_path, monkeypatch):
    output, report, _, _ = make_failure_guide(tmp_path, monkeypatch)
    report["native_evidence"] = {"required": True, "build_command": None}
    with pytest.raises(ValueError, match="native rebuild evidence"):
        review_pr.build_upskilling_guide(report, output)


def test_guide_rejects_symlink_diff(tmp_path, monkeypatch):
    output, report, _, _ = make_failure_guide(tmp_path, monkeypatch)
    diff = output / "changes.patch"
    external = tmp_path / "external.patch"
    external.write_bytes(diff.read_bytes())
    diff.unlink()
    diff.symlink_to(external)
    with pytest.raises(ValueError, match="must not be a symlink"):
        review_pr.build_upskilling_guide(report, output)


def test_pytest_failure_parser_uses_anchored_summary(tmp_path):
    log = tmp_path / "test.log"
    log.write_bytes(
        b"command: pytest FAILED_example\n"
        b"exit_code: 1\n\n"
        b"FAILED printed by arbitrary test output\n"
        b"=== short test summary info ===\n"
        b"ERROR test_collection.py - collection error\n"
    )
    assert not review_pr.log_has_pytest_failure(log)
    log.write_bytes(
        b"command: pytest -q\n"
        b"exit_code: 1\n\n"
        b"=== short test summary info ===\n"
        b"FAILED test_failure.py::test_failure - assert False\n"
    )
    assert review_pr.log_has_pytest_failure(log)


def test_pytest_failure_parser_crosses_chunk_boundary(tmp_path):
    log = tmp_path / "test.log"
    log.write_bytes(
        b"x" * (1024 * 1024 - 3)
        + b"\n=== short test summary info ===\n"
        + b"FAILED test_failure.py::test_failure - assert False\n"
    )
    assert review_pr.log_has_pytest_failure(log)
