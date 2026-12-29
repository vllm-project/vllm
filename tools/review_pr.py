# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run an independent, evidence-backed review of a local vLLM diff."""

import argparse
import contextlib
import hashlib
import json
import os
import selectors
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import uuid
from pathlib import Path

import regex as re

SCHEMA_VERSION = 1
OUTPUT_MARKER = b"independent review output\n"
MAX_REVIEWER_OUTPUT_BYTES = 1024 * 1024
SENSITIVE_PARTS = {
    ".git",
    ".env",
    ".ssh",
    ".aws",
    ".gcloud",
    ".azure",
    ".oci",
    ".aliyun",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    "id_rsa",
    "id_ed25519",
    "id_dsa",
    "id_ecdsa",
    "secrets",
}
ALLOWED_ENV = {
    "PATH",
    "HOME",
    "CUDA_VISIBLE_DEVICES",
    "HF_HOME",
    "CC",
    "CXX",
    "CUDAHOSTCXX",
    "NVCC_PREPEND_FLAGS",
    "VLLM_LOGGING_LEVEL",
    "VLLM_BATCH_INVARIANT",
    "VLLM_GPU_SYNC_CHECK",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "KIMI_CODE_HOME",
    "LD_LIBRARY_PATH",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
}
NATIVE_SOURCE_ROOTS = ("csrc", "rust", "cmake")
NATIVE_SOURCE_PREFIXES = tuple(f"{root}/" for root in NATIVE_SOURCE_ROOTS)
NATIVE_SOURCE_FILES = {
    "CMakeLists.txt",
    "pyproject.toml",
    "rust-toolchain.toml",
    "setup.py",
    "tools/build_deepgemm_C.py",
    "tools/build_rust.py",
    "tools/build_rust.sh",
    "vllm/_cpu_ops.py",
    "vllm/_custom_ops.py",
}
REVIEWER_AGENT = """---
name: independent-vllm-reviewer
description: Review a local diff and its evidence without executing anything
subagents: []
tools:
  - Read
  - Grep
  - Glob
---

You are an independent vLLM reviewer. You have no shell, editor, delegation, or
publication tools. Read the requested diff, repository instructions, source,
and test evidence. Confine reads to the supplied checkout and evidence files;
do not read credentials, user configuration, or prior sessions. Do not invent
execution results. Report only specific, actionable findings grounded in code
or supplied artifacts. Do not contact anyone, access the network, or change
files. Do not approve the PR.

Return one JSON object with this exact shape:
{
  "summary": "one concise paragraph",
  "findings": [
    {
      "severity": "blocker|major|minor|info",
      "path": "relative/file.py or empty",
      "line": 0,
      "title": "short finding",
      "evidence": "specific code or artifact evidence",
      "recommendation": "specific next action"
    }
  ],
  "positives": ["specific strengths"],
  "remaining_questions": ["questions requiring a human or another device"],
  "tests_reviewed": ["test log filenames and what they establish"]
}
Use line 0 when a finding has no exact line. Use an empty findings list when no
defect is established. Do not wrap the JSON in Markdown or add other text.
"""


def git(cwd, *args, input_bytes=None):
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        input=input_bytes,
        capture_output=True,
        check=True,
    )
    return result.stdout


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_nul_paths(value):
    return [os.fsdecode(path) for path in value.split(b"\0") if path]


def untracked_files(cwd):
    ordinary = git(cwd, "ls-files", "--others", "--exclude-standard", "-z")
    ignored = git(cwd, "ls-files", "--others", "--ignored", "--exclude-standard", "-z")
    return set(parse_nul_paths(ordinary) + parse_nul_paths(ignored))


def assert_safe_paths(paths):
    for path in paths:
        candidate = Path(path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"Include path must stay within the checkout: {path}")
        parts = [part.lower() for part in candidate.parts]
        if (
            SENSITIVE_PARTS.intersection(parts)
            or any(part.startswith(".env.") for part in parts)
            or any(
                (parent == ".kube" and name == "config")
                or (parent == ".docker" and name == "config.json")
                or (parent == ".config" and name in {"gcloud", "doctl", "gh"})
                for parent, name in zip(parts, parts[1:])
            )
        ):
            raise ValueError(f"Refusing to include sensitive path: {path}")
        credential_files = {
            "credentials",
            "credentials.json",
            "credentials.db",
            "access_tokens.db",
            "application_default_credentials.json",
        }
        if any(part in credential_files for part in parts):
            raise ValueError(f"Refusing to include credential path: {path}")
        if candidate.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
            raise ValueError(f"Refusing to include key material: {path}")


def is_native_source(path):
    return (
        path in NATIVE_SOURCE_ROOTS
        or path.startswith(NATIVE_SOURCE_PREFIXES)
        or path in NATIVE_SOURCE_FILES
    )


def base_native_symlink_target(source_root, base_commit, path):
    seen = set()
    current = path
    while current not in seen:
        seen.add(current)
        if is_native_source(current):
            return current
        parts = Path(current).parts
        prefix = ""
        for index, part in enumerate(parts):
            prefix = os.path.join(prefix, part) if prefix else part
            entry = git(source_root, "ls-tree", "-z", base_commit, "--", prefix).split(
                b"\0", 1
            )[0]
            if not entry:
                return None
            metadata = entry.split(b"\t", 1)[0]
            mode = metadata.split(b" ", 1)[0]
            if mode == b"120000":
                target = os.fsdecode(
                    git(source_root, "show", f"{base_commit}:{prefix}")
                )
                if os.path.isabs(target):
                    relative = os.path.relpath(target, source_root)
                else:
                    relative = os.path.normpath(
                        os.path.join(os.path.dirname(prefix), target)
                    )
                if relative == ".." or relative.startswith(f"..{os.sep}"):
                    return None
                current = os.path.normpath(os.path.join(relative, *parts[index + 1 :]))
                break
            if index + 1 < len(parts) and mode != b"040000":
                return None
        else:
            return None
    return None


def parse_env_assignments(assignments):
    values = {}
    for assignment in assignments:
        if "=" not in assignment:
            raise ValueError(f"Expected NAME=VALUE for --env: {assignment}")
        name, value = assignment.split("=", 1)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"Invalid environment variable name: {name}")
        if "\n" in value or "\r" in value:
            raise ValueError(f"Environment variable {name} contains a newline")
        values[name] = value
    return values


def test_environment(checkout, extra_env):
    env = {name: value for name, value in os.environ.items() if name in ALLOWED_ENV}
    env.update(extra_env)
    env["PYTHONPATH"] = str(checkout)
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    return env


def scoped_command(python, memory_max, no_scope):
    command = [str(python), "-P"]
    if no_scope or shutil.which("systemd-run") is None:
        return command, None
    unit = f"review-pr-{uuid.uuid4().hex}.scope"
    return [
        "systemd-run",
        "--user",
        "--scope",
        f"--unit={unit}",
        "-p",
        f"MemoryMax={memory_max}",
        *command,
    ], unit


def run_command(command, cwd, env, timeout, unit_name=None):
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    def signal_process(sig):
        if unit_name is not None:
            try:
                result = subprocess.run(
                    [
                        "systemctl",
                        "--user",
                        "kill",
                        "--kill-whom=all",
                        f"--signal={sig.name}",
                        unit_name,
                    ],
                    capture_output=True,
                    timeout=5,
                )
            except subprocess.TimeoutExpired:
                pass
            else:
                if result.returncode == 0:
                    return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, sig)

    selector = None
    open_pipes = {process.stdout, process.stderr}
    stdout = None
    stderr = None

    def close_pipe(pipe):
        if selector is not None:
            with contextlib.suppress(Exception):
                selector.unregister(pipe)
        open_pipes.discard(pipe)
        with contextlib.suppress(Exception):
            pipe.close()

    def wait_with_pipes(timeout):
        deadline = time.monotonic() + timeout
        while open_pipes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            events = selector.select(remaining)
            if not events:
                return False
            for key, _ in events:
                pipe = key.fileobj
                chunk = os.read(pipe.fileno(), 65536)
                if chunk:
                    key.data.write(chunk)
                else:
                    close_pipe(pipe)
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return False
        return True

    timed_out = False
    cleanup_incomplete = False
    completed = False
    try:
        selector = selectors.DefaultSelector()
        stdout = tempfile.TemporaryFile()  # noqa: SIM115
        stderr = tempfile.TemporaryFile()  # noqa: SIM115
        for pipe, destination in (
            (process.stdout, stdout),
            (process.stderr, stderr),
        ):
            selector.register(pipe, selectors.EVENT_READ, destination)
        if not wait_with_pipes(timeout):
            timed_out = True
            signal_process(signal.SIGTERM)
            if not wait_with_pipes(5):
                signal_process(signal.SIGKILL)
                if not wait_with_pipes(5):
                    cleanup_incomplete = True
                    for pipe in list(open_pipes):
                        close_pipe(pipe)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=5)
        returncode = 124 if timed_out else process.returncode
        stdout.seek(0)
        stderr.seek(0)
        completed = True
        return {
            "exit_code": returncode,
            "duration_s": time.monotonic() - started,
            "timed_out": timed_out,
            "cleanup_incomplete": cleanup_incomplete,
            "stdout": stdout,
            "stderr": stderr,
        }
    finally:
        try:
            if not completed:
                with contextlib.suppress(Exception):
                    signal_process(signal.SIGKILL)
                with contextlib.suppress(Exception):
                    process.wait(timeout=5)
                for pipe in list(open_pipes):
                    close_pipe(pipe)
                if stdout is not None:
                    stdout.close()
                if stderr is not None:
                    stderr.close()
        finally:
            if selector is not None:
                selector.close()


def run_pytest(
    checkout, python, pytest_args, env, timeout, memory_max, no_scope, output
):
    command, unit_name = scoped_command(python, memory_max, no_scope)
    command = [*command, "-m", "pytest", *pytest_args]
    result = run_command(command, checkout, env, timeout, unit_name)
    log = output / f"test-{len(list(output.glob('test-*.log')))}.log"
    try:
        with log.open("wb") as log_file:
            log_file.write(
                (
                    f"command: {shlex.join(command)}\n"
                    f"exit_code: {result['exit_code']}\n"
                    f"duration_s: {result['duration_s']:.3f}\n"
                    f"timed_out: {result['timed_out']}\n"
                    f"cleanup_incomplete: {result['cleanup_incomplete']}\n\n"
                ).encode()
            )
            shutil.copyfileobj(result["stdout"], log_file)
            log_file.write(b"\n")
            shutil.copyfileobj(result["stderr"], log_file)
    finally:
        result["stdout"].close()
        result["stderr"].close()
    return {
        "command": command,
        "exit_code": result["exit_code"],
        "duration_s": result["duration_s"],
        "timed_out": result["timed_out"],
        "cleanup_incomplete": result["cleanup_incomplete"],
        "log": str(log),
        "log_sha256": sha256_file(log),
    }


def runtime_artifact_files(source):
    source = source.resolve()
    source_vllm = source / "vllm"
    if not source_vllm.is_dir():
        return set()
    source_files = {path for path in source_vllm.rglob("*.so") if path.is_file()}
    flash_attn = source_vllm / "vllm_flash_attn"
    if flash_attn.is_dir():
        tracked = set(
            git(source, "ls-files", "--", "vllm/vllm_flash_attn").decode().splitlines()
        )
        roots = [flash_attn]
        cute = flash_attn / "cute"
        if cute.is_symlink() and cute.is_dir():
            roots.append(cute)
        source_files.update(
            path
            for root in roots
            for path in root.rglob("*.py")
            if path.is_file() and str(path.relative_to(source)) not in tracked
        )
    generated_files = [
        source_vllm / "_version.py",
        source_vllm / "vllm-rs",
        source_vllm / "third_party" / "flashmla" / "flash_mla_interface.py",
    ]
    source_files.update(path for path in generated_files if path.is_file())
    for name in ("deep_gemm", "fmha_sm100", "tml_fa4", "triton_kernels"):
        runtime_dir = source_vllm / "third_party" / name
        if runtime_dir.is_dir():
            source_files.update(
                path for path in runtime_dir.rglob("*") if path.is_file()
            )
    return source_files


def copy_runtime_artifacts(source, checkout):
    copied = []
    source = source.resolve()
    for source_file in sorted(runtime_artifact_files(source)):
        relative = source_file.relative_to(source)
        if generated_runtime_file(relative):
            continue
        assert_safe_paths([str(relative)])
        resolved_source = source_file.resolve()
        if source not in resolved_source.parents:
            raise ValueError(f"Runtime artifact escapes the source: {relative}")
        assert_safe_paths([str(resolved_source.relative_to(source))])
        destination = checkout / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_sha256 = sha256_file(source_file)
        shutil.copy2(source_file, destination)
        checkout_sha256 = sha256_file(destination)
        if (
            sha256_file(source_file) != source_sha256
            or checkout_sha256 != source_sha256
        ):
            raise RuntimeError(f"Runtime artifact changed while copying: {relative}")
        copied.append(
            {
                "path": str(relative),
                "source_sha256": source_sha256,
                "checkout_sha256": checkout_sha256,
                "mode": stat.S_IMODE(destination.stat().st_mode),
            }
        )
    return copied


def generated_runtime_file(path):
    path = Path(path)
    return path.suffix == ".pyc" or ".pytest_cache" in path.parts[:-1]


def source_drifted(source_info, output):
    checkout = Path(source_info["checkout"])
    try:
        if (
            git(checkout, "diff", "--binary", source_info["base_commit"])
            != (output / "changes.patch").read_bytes()
        ):
            return True
        for include, expected in source_info["include_hashes"].items():
            path = checkout / include
            if (
                path.is_symlink()
                or not path.is_file()
                or sha256_file(path) != expected
                or stat.S_IMODE(path.stat().st_mode)
                != source_info["include_modes"][include]
            ):
                return True
        for artifact in source_info["runtime_artifacts"]:
            path = checkout / artifact["path"]
            if (
                artifact["source_sha256"] != artifact["checkout_sha256"]
                or path.is_symlink()
                or not path.is_file()
                or sha256_file(path) != artifact["checkout_sha256"]
                or stat.S_IMODE(path.stat().st_mode) != artifact["mode"]
            ):
                return True
        untracked = {
            path
            for path in untracked_files(checkout)
            if not generated_runtime_file(path)
        }
        initial = {
            path
            for path in source_info["initial_untracked_files"]
            if not generated_runtime_file(path)
        }
        return untracked != initial
    except (OSError, subprocess.CalledProcessError):
        return True


def prepare_checkout(source, output, base, includes, cleanup):
    source = source.resolve()
    output = output.resolve()
    source_root = Path(git(source, "rev-parse", "--show-toplevel").decode().strip())
    if output == source_root or source_root in output.parents:
        raise ValueError("The output directory must be outside the source checkout")
    if output in source_root.parents:
        raise ValueError(
            "The output directory must not be an ancestor of the source checkout"
        )
    if output.exists() and any(output.iterdir()):
        marker = output / ".vllm-review-output"
        if (
            marker.is_symlink()
            or not marker.is_file()
            or marker.read_bytes() != OUTPUT_MARKER
        ):
            raise ValueError(
                f"Output directory is not empty: {output}. "
                "Choose an empty directory or create a new one."
            )
        previous_source = source_root
        previous_metadata = output / "source.json"
        if previous_metadata.is_file():
            previous_source = Path(
                json.loads(previous_metadata.read_text())["source_root"]
            )
        if (output / "checkout").exists():
            git(
                previous_source,
                "worktree",
                "remove",
                "--force",
                str(output / "checkout"),
            )
        else:
            git(previous_source, "worktree", "prune")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / ".vllm-review-output").write_bytes(OUTPUT_MARKER)

    base_commit = git(source_root, "merge-base", "HEAD", base).decode().strip()
    diff = git(source_root, "diff", "--binary", base_commit)
    assert_safe_paths(includes)
    diff_hash = sha256_bytes(diff)
    checkout = output / "checkout"
    created = False
    try:
        git(source_root, "worktree", "add", "--detach", str(checkout), base_commit)
        created = True
        if diff:
            git(checkout, "apply", "--whitespace=nowarn", "-", input_bytes=diff)
            git(checkout, "add", "-A")
        changed_files = parse_nul_paths(
            git(checkout, "diff", "--name-only", "--no-renames", "-z", base_commit)
        )
        assert_safe_paths(changed_files)
        resolved_changed_files = []
        for path in changed_files:
            base_target = base_native_symlink_target(checkout, base_commit, path)
            if base_target is not None:
                resolved_changed_files.append(base_target)
            source_file = checkout / path
            if not source_file.is_symlink():
                continue
            resolved_source = source_file.resolve()
            if checkout not in resolved_source.parents:
                raise ValueError(f"Changed path escapes the source: {path}")
            resolved_path = str(resolved_source.relative_to(checkout))
            assert_safe_paths([resolved_path])
            resolved_changed_files.append(resolved_path)
        (output / "changes.patch").write_bytes(diff)
        copied_includes = []
        native_include_files = []
        include_hashes = {}
        include_modes = {}
        for include in includes:
            source_file = (source_root / include).resolve()
            destination = (checkout / include).resolve()
            if source_root not in source_file.parents:
                raise ValueError(f"Included path escapes the source: {include}")
            resolved_include = source_file.relative_to(source_root)
            assert_safe_paths([str(resolved_include)])
            if checkout not in destination.parents:
                raise ValueError(f"Included path escapes the checkout: {include}")
            if not source_file.is_file():
                raise ValueError(f"Included path is not a file: {include}")
            if is_native_source(str(resolved_include)):
                native_include_files.append(str(resolved_include))
            destination.parent.mkdir(parents=True, exist_ok=True)
            source_sha256 = sha256_file(source_file)
            shutil.copy2(source_file, destination)
            checkout_sha256 = sha256_file(destination)
            if (
                sha256_file(source_file) != source_sha256
                or checkout_sha256 != source_sha256
            ):
                raise RuntimeError(f"Included file changed while copying: {include}")
            copied_includes.append(str(include))
            include_hashes[include] = source_sha256
            include_modes[include] = stat.S_IMODE(destination.stat().st_mode)
        artifacts = copy_runtime_artifacts(source_root, checkout)
        reproduced = git(checkout, "diff", "--binary", base_commit)
        if reproduced != diff:
            (output / "reproduced.patch").write_bytes(reproduced)
            raise RuntimeError(
                "The isolated checkout does not reproduce the source diff"
            )
        source_info = {
            "source_root": str(source_root),
            "checkout": str(checkout),
            "base_commit": base_commit,
            "diff_sha256": diff_hash,
            "changed_files": changed_files,
            "included_files": copied_includes,
            "native_source_files": sorted(
                {
                    path
                    for path in [
                        *changed_files,
                        *resolved_changed_files,
                        *copied_includes,
                        *native_include_files,
                    ]
                    if is_native_source(path)
                }
            ),
            "include_hashes": include_hashes,
            "include_modes": include_modes,
            "runtime_artifacts": artifacts,
            "initial_untracked_files": sorted(untracked_files(checkout)),
        }
        (output / "source.json").write_text(json.dumps(source_info, indent=2) + "\n")
        (output / "reviewer_agent.md").write_text(REVIEWER_AGENT)
        return source_info
    except Exception:
        if created and cleanup:
            git(source_root, "worktree", "remove", "--force", str(checkout))
        raise


def build_prompt(source_info, test_results, native_evidence=None, skipped_tests=None):
    output = Path(source_info["checkout"]).parent
    lines = [
        "Review the isolated vLLM diff in the current checkout.",
        "",
        "Read AGENTS.md and .agents/skills/pr-checklist/SKILL.md first. Then read",
        f"{output / 'changes.patch'} and the affected source files. Review metadata",
        f"is in {output / 'source.json'}; test logs are in {output}. Check the exact",
        "code and evidence; do not run tools outside Read, Grep, and Glob, and do",
        "not invent test results.",
        "",
        f"Base commit: {source_info['base_commit']}",
        f"Diff SHA-256: {source_info['diff_sha256']}",
        "",
        "Changed files:",
    ]
    lines.extend(f"- {path}" for path in source_info["changed_files"])
    lines.extend(
        f"- {path} (untracked include)" for path in source_info["included_files"]
    )
    native_files = source_info.get("native_source_files", [])
    if native_files:
        lines.extend(["", "Native-affecting files:"])
        lines.extend(f"- {path}" for path in native_files)
        if native_evidence and native_evidence["required"]:
            command = native_evidence["build_command"]
            if command:
                lines.append(f"Operator-attested exact-diff rebuild command: {command}")
            else:
                lines.append("No exact-diff native rebuild was attested.")
    lines.extend(["", "Supplied test logs:"])
    if test_results:
        for result in test_results:
            lines.append(
                f"- {result['log']}: exit {result['exit_code']}, "
                f"command {shlex.join(result['command'])}"
            )
            if result["cleanup_incomplete"]:
                lines.append(
                    "  Cleanup was incomplete; detached descendants may remain."
                )
    elif skipped_tests:
        lines.append("- No tests executed; native rebuild attestation is missing.")
        lines.extend(f"- Skipped pytest: {command}" for command in skipped_tests)
    else:
        lines.append("- No execution evidence was supplied. Review statically.")
    lines.extend(
        [
            "",
            "Focus on concrete correctness defects, untested behavior, and evidence",
            "gaps. Do not produce a style-only review or an approval. Return only",
            "the JSON schema specified in your agent instructions.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_json_object(text):
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.removeprefix("```json").removeprefix("```")
        if stripped.endswith("```"):
            stripped = stripped[:-3]
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Reviewer output has no JSON object")
    return json.loads(stripped[start : end + 1])


def validate_review(review):
    fields = {
        "summary",
        "findings",
        "positives",
        "remaining_questions",
        "tests_reviewed",
    }
    if not isinstance(review, dict):
        raise ValueError("Review must be an object")
    if set(review) != fields:
        raise ValueError(f"Review fields must be exactly {sorted(fields)}")
    if not isinstance(review["summary"], str) or not review["summary"].strip():
        raise ValueError("Review summary must be a nonempty string")
    if not isinstance(review["findings"], list):
        raise ValueError("Review findings must be a list")
    finding_fields = {
        "severity",
        "path",
        "line",
        "title",
        "evidence",
        "recommendation",
    }
    for finding in review["findings"]:
        if not isinstance(finding, dict):
            raise ValueError("Every finding must be an object")
        if set(finding) != finding_fields:
            raise ValueError(f"Finding fields must be exactly {sorted(finding_fields)}")
        if not isinstance(finding["severity"], str) or finding["severity"] not in {
            "blocker",
            "major",
            "minor",
            "info",
        }:
            raise ValueError(f"Invalid finding severity: {finding.get('severity')}")
        for key in ("title", "evidence", "recommendation"):
            if not isinstance(finding[key], str) or not finding[key].strip():
                raise ValueError(f"Finding has invalid {key}")
        finding_path = finding["path"]
        if not isinstance(finding_path, str):
            raise ValueError("Finding path must be a string")
        path = Path(finding_path)
        if finding_path and (
            not finding_path.strip() or path.is_absolute() or ".." in path.parts
        ):
            raise ValueError("Finding path must be relative or empty")
        if (
            isinstance(finding["line"], bool)
            or not isinstance(finding["line"], int)
            or finding["line"] < 0
        ):
            raise ValueError("Finding line must be a nonnegative integer")
    for key in ("positives", "remaining_questions", "tests_reviewed"):
        if not isinstance(review[key], list) or any(
            not isinstance(value, str) for value in review[key]
        ):
            raise ValueError(f"{key} must contain only strings")
    return review


def parse_reviewer_output(text):
    try:
        return validate_review(parse_json_object(text))
    except (ValueError, json.JSONDecodeError):
        pass
    assistant_text = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("role") == "assistant":
            content = event.get("content")
            if isinstance(content, str):
                assistant_text.append(content)
    if not assistant_text:
        raise ValueError("Reviewer output is not valid JSON or stream-json")
    return validate_review(parse_json_object(assistant_text[-1]))


def toml_value(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(
                f"{toml_value(key)} = {toml_value(item)}" for key, item in value.items()
            )
            + "}"
        )
    raise ValueError(f"Unsupported reviewer config value: {type(value).__name__}")


@contextlib.contextmanager
def reviewer_environment(command, env):
    if Path(command[0]).name != "kimi":
        yield env
        return
    source_home = Path(env.get("HOME") or Path.home()).expanduser().resolve()
    source_kimi_home = (
        Path(env.get("KIMI_CODE_HOME") or source_home / ".kimi-code")
        .expanduser()
        .resolve()
    )
    source_config = source_kimi_home / "config.toml"
    if source_config.is_file():
        with source_config.open("rb") as config_file:
            source_values = tomllib.load(config_file)
    else:
        source_values = {}
    with tempfile.TemporaryDirectory(prefix="vllm-independent-review-") as temp_home:
        isolated_home = Path(temp_home)
        denied_roots = (
            source_kimi_home,
            source_home / ".agents",
            isolated_home,
        )
        values = {
            key: source_values[key]
            for key in ("default_model", "providers", "models", "thinking")
            if key in source_values
        }
        values["permission"] = {
            "rules": [
                {
                    "decision": "deny",
                    "pattern": f"{tool}({root}{suffix})",
                }
                for root in denied_roots
                for suffix in ("", "/**")
                for tool in ("Read", "Grep", "Glob")
            ]
        }
        config_text = "".join(
            f"{toml_value(key)} = {toml_value(value)}\n"
            for key, value in values.items()
        )
        config_path = isolated_home / "config.toml"
        descriptor = os.open(config_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as config_file:
            config_file.write(config_text)
        credentials = source_kimi_home / "credentials"
        if credentials.is_dir():
            (isolated_home / "credentials").symlink_to(
                credentials, target_is_directory=True
            )
        isolated_env = env.copy()
        isolated_env.update(
            {
                "HOME": str(isolated_home),
                "KIMI_CODE_HOME": str(isolated_home),
                "KIMI_CODE_NO_AUTO_UPDATE": "1",
                "KIMI_CODE_WATCH": "0",
                "KIMI_DISABLE_TELEMETRY": "1",
            }
        )
        yield isolated_env


def run_reviewer(command, checkout, output, prompt, env, timeout):
    agent_file = output / "reviewer_agent.md"
    reviewer_command = [*command, "--agent-file", str(agent_file), "-p", prompt]
    with reviewer_environment(command, env) as reviewer_env:
        result = run_command(reviewer_command, checkout, reviewer_env, timeout)
    stdout_path = output / "reviewer.stdout.txt"
    stderr_path = output / "reviewer.stderr.txt"
    try:
        with stdout_path.open("wb") as destination:
            shutil.copyfileobj(result["stdout"], destination)
        with stderr_path.open("wb") as destination:
            shutil.copyfileobj(result["stderr"], destination)
        response = {
            "command": reviewer_command,
            "exit_code": result["exit_code"],
            "duration_s": result["duration_s"],
            "timed_out": result["timed_out"],
            "cleanup_incomplete": result["cleanup_incomplete"],
            "stdout": str(stdout_path),
            "stdout_sha256": sha256_file(stdout_path),
            "stderr": str(stderr_path),
        }
        try:
            with stdout_path.open("rb") as raw_file:
                raw = raw_file.read(MAX_REVIEWER_OUTPUT_BYTES + 1)
            if len(raw) > MAX_REVIEWER_OUTPUT_BYTES:
                raise ValueError("Reviewer output exceeds the 1 MiB parse limit")
            stdout = raw.decode(errors="replace")
            response["review"] = parse_reviewer_output(stdout)
            response["status"] = (
                "parsed" if result["exit_code"] == 0 else "agent_failed"
            )
        except (ValueError, json.JSONDecodeError) as error:
            response["status"] = (
                "agent_failed" if result["exit_code"] else "agent_output_invalid"
            )
            response["error"] = str(error)
        return response
    finally:
        result["stdout"].close()
        result["stderr"].close()


def output_artifact(output, value, description):
    candidate = Path(value)
    if candidate.is_symlink():
        raise ValueError(f"{description} must not be a symlink")
    path = candidate.resolve()
    if path.parent != output or not path.is_file():
        raise ValueError(f"{description} must be a regular file in the review output")
    return path


def log_has_pytest_failure(path):
    summary = False
    tail = b""
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            data = tail + chunk
            lines = data.split(b"\n")
            tail = lines.pop()
            for line in lines:
                marker = line.strip(b"= \t\r")
                if marker == b"short test summary info":
                    summary = True
                elif summary and marker.startswith(b"FAILED "):
                    return True
    return summary and tail.strip(b"= \t\r").startswith(b"FAILED ")


def build_upskilling_guide(report, output):
    output = Path(output).resolve()
    if report.get("status") not in {"completed", "tests_failed"}:
        raise ValueError("Guide requires a completed review or recorded test failure")
    reviewer = report.get("reviewer", {})
    if not isinstance(reviewer, dict):
        raise ValueError("Guide reviewer metadata is malformed")
    if reviewer.get("status") != "parsed" or reviewer.get("review") is None:
        raise ValueError("Guide requires a parsed reviewer report")
    tests = report.get("tests", [])
    if not isinstance(tests, list) or any(not isinstance(test, dict) for test in tests):
        raise ValueError("Guide test metadata is malformed")
    if reviewer.get("cleanup_incomplete") or any(
        test.get("cleanup_incomplete") for test in tests
    ):
        raise ValueError("Guide requires complete process cleanup")
    source = report.get("source", {})
    if any(
        not isinstance(source.get(key), str) or not source[key].strip()
        for key in ("base_commit", "diff_sha256", "checkout")
    ):
        raise ValueError("Guide source metadata is incomplete")
    diff_path = output_artifact(output, output / "changes.patch", "Guide diff")
    if sha256_file(diff_path) != source["diff_sha256"]:
        raise ValueError("Guide diff does not match the recorded SHA-256")
    native_evidence = report.get("native_evidence", {})
    if native_evidence.get("required") and not native_evidence.get("build_command"):
        raise ValueError("Guide requires exact-diff native rebuild evidence")

    checked_tests = []
    for test in tests:
        if (
            not isinstance(test, dict)
            or not isinstance(test.get("command"), list)
            or any(not isinstance(part, str) for part in test["command"])
            or isinstance(test.get("exit_code"), bool)
            or not isinstance(test.get("exit_code"), int)
            or not isinstance(test.get("log_sha256"), str)
        ):
            raise ValueError("Guide test command metadata is malformed")
        log = output_artifact(output, test.get("log", ""), "Guide test log")
        if sha256_file(log) != test["log_sha256"]:
            raise ValueError(f"Guide test log changed after execution: {log}")
        with log.open("rb") as log_file:
            command_header = log_file.readline().decode(errors="replace").rstrip("\n")
            exit_header = log_file.readline().decode(errors="replace").rstrip("\n")
        if command_header != f"command: {shlex.join(test['command'])}":
            raise ValueError(f"Guide test log does not match its command: {log}")
        if exit_header != f"exit_code: {test['exit_code']}":
            raise ValueError(f"Guide test log does not match its exit code: {log}")
        checked_tests.append((test, log))

    review = reviewer["review"]
    validate_review(review)
    reviewer_stdout = output_artifact(
        output, reviewer.get("stdout", ""), "Raw reviewer output"
    )
    if sha256_file(reviewer_stdout) != reviewer.get("stdout_sha256"):
        raise ValueError("Raw reviewer output changed after review")
    with reviewer_stdout.open("rb") as raw_file:
        raw = raw_file.read(MAX_REVIEWER_OUTPUT_BYTES + 1)
    if len(raw) > MAX_REVIEWER_OUTPUT_BYTES:
        raise ValueError("Reviewer output exceeds the 1 MiB parse limit")
    if parse_reviewer_output(raw.decode(errors="replace")) != review:
        raise ValueError("Raw reviewer output does not match the recorded findings")

    lines = [
        "# Guided upskilling from an independent vLLM review",
        "",
        "This local guide explains saved review reasoning and supports manual",
        (
            "failure reproduction and fix validation. It is learning material, "
            "not an approval."
        ),
        "",
        "## 1. Establish the exact review identity",
        "",
        f"- Base commit: `{source['base_commit']}`",
        f"- Exact binary diff: `{diff_path}`",
        f"- Diff SHA-256: `{source['diff_sha256']}`",
        f"- Recorded isolated checkout: `{source['checkout']}`",
        f"- Review status: `{report['status']}`",
        "",
        "Work in a separate local checkout of this base with this exact diff. If the",
        "recorded checkout was cleaned up, recreate it and verify the diff hash.",
    ]
    native_files = source.get("native_source_files", [])
    runtime_artifacts = source.get("runtime_artifacts", [])
    if native_files or runtime_artifacts or report.get("skipped_tests"):
        lines.extend(["", "## 2. Restore native and generated prerequisites", ""])
        lines.extend(f"- Native input: `{path}`" for path in native_files)
        build_command = native_evidence.get("build_command")
        if native_files and build_command:
            lines.extend(
                [
                    "The operator attests that native artifacts were rebuilt from this",
                    f"exact diff with: `{build_command}`.",
                ]
            )
        elif native_files:
            lines.append(
                "No exact-diff native rebuild was attested. Do not reproduce "
                "native tests."
            )
        if runtime_artifacts:
            lines.extend(
                [
                    "Copy each artifact from the same relative path under the recorded",
                    f"source checkout `{source['source_root']}`, or rebuild it",
                    (
                        "from the exact diff. Verify its SHA-256 and permission mode "
                        "before testing:"
                    ),
                ]
            )
            lines.extend(
                f"- `{artifact['path']}`: `{artifact['checkout_sha256']}`, "
                f"mode `{artifact['mode']:04o}`"
                for artifact in runtime_artifacts
            )
            lines.append(
                "If an artifact is unavailable or differs, stop and restore or "
                "rebuild it."
            )
        if report.get("skipped_tests"):
            lines.append("Skipped for missing native provenance:")
            lines.extend(f"- `{command}`" for command in report["skipped_tests"])
        lines.append("")

    lines.extend(
        [
            "## 3. Inspect evidence and reproduce a failure",
            "",
            (
                "Enter your exact-diff checkout and select it explicitly for Python "
                "imports:"
            ),
            "",
            "```bash",
            "cd /path/to/your-exact-diff-checkout",
            'export PYTHONPATH="$PWD"',
            "export PYTHONNOUSERSITE=1",
            "```",
            "",
            (
                "Additional operator-supplied environment may be required. Obtain "
                "its names"
            ),
            "and values from the review operator; they are not copied into this guide.",
            "",
        ]
    )
    if checked_tests:
        for index, (test, log) in enumerate(checked_tests, 1):
            if test.get("timed_out"):
                outcome = "timed out"
            elif test["exit_code"] == 0:
                outcome = "passed"
            elif log_has_pytest_failure(log):
                outcome = "failed"
            else:
                outcome = "nonzero exit"
            lines.extend(
                [
                    f"### Test {index}: {outcome}",
                    "",
                    f"Exit code: `{test['exit_code']}`",
                    f"Raw log: `{log}`",
                    f"Raw log SHA-256: `{test['log_sha256']}`",
                    "",
                    "Run this recorded argv after establishing the environment above:",
                    "",
                    "```bash",
                    shlex.join(test["command"]),
                    "```",
                    "",
                ]
            )
            if outcome == "failed":
                lines.extend(
                    [
                        (
                            "Compare the failure with the raw log before changing "
                            "code. The"
                        ),
                        "same command after a fix is the direct pass-after check.",
                        "",
                    ]
                )
            elif outcome in {"timed out", "nonzero exit"}:
                lines.extend(
                    [
                        (
                            "Diagnose execution, collection, or timeout evidence "
                            "first. This"
                        ),
                        (
                            "is not an established fail-before/pass-after "
                            "correctness case."
                        ),
                        "",
                    ]
                )
    else:
        lines.extend(
            [
                "No test execution evidence was recorded. Do not claim a reproduction.",
                "Ask the operator for a specific approved correctness test.",
                "",
            ]
        )
    if not any(
        test["exit_code"] and not test.get("timed_out") and log_has_pytest_failure(log)
        for test, log in checked_tests
    ):
        lines.extend(
            [
                (
                    "No reproducible failing test is recorded. The findings and raw "
                    "evidence"
                ),
                "do not establish a fail-before/pass-after reproduction by themselves.",
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Review reasoning",
            "",
            f"Raw reviewer output: `{reviewer_stdout}`",
            f"Raw reviewer SHA-256: `{reviewer['stdout_sha256']}`",
            "",
            review["summary"],
            "",
        ]
    )
    if not review["findings"]:
        lines.append("No defect was established by this review.")
    for finding in review["findings"]:
        location = finding["path"] or "general"
        if finding["line"]:
            location += f":{finding['line']}"
        lines.extend(
            [
                f"### {finding['severity']}: {finding['title']}",
                "",
                f"Location: `{location}`",
                f"Reasoning from the supplied evidence: {finding['evidence']}",
                f"Suggested fix direction: {finding['recommendation']}",
                "",
            ]
        )
    for key in ("remaining_questions", "tests_reviewed"):
        if review[key]:
            lines.append(key.replace("_", " ").title() + ":")
            lines.extend(f"- {value}" for value in review[key])
            lines.append("")
    lines.extend(
        [
            "## 5. Validate a fix manually",
            "",
            (
                "1. Make one focused change in your own exact-diff checkout and save "
                "its diff."
            ),
            (
                "2. Rebuild native artifacts from the updated diff and repeat the "
                "hash/mode"
            ),
            "   checks. Do not run pass-after tests against stale binaries.",
            "3. Rerun each established failure and compare the new raw logs with the",
            "   saved evidence. A pass is meaningful only for the same test scope.",
            "4. Rerun the previously passing commands as regression checks.",
            "5. Preserve new logs and exact source/native-build provenance, then ask",
            "   a fresh reviewer to inspect the updated diff and evidence.",
            "",
            (
                "Guide generation writes only `UPSKILLING_GUIDE.md` in the review "
                "output."
            ),
            (
                "It executes no tests, changes no source, contacts no network, and "
                "publishes"
            ),
            (
                "nothing. Reproduction, editing, validation, and publication remain "
                "human actions."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def markdown_report(report):
    lines = [
        "# Independent vLLM review",
        "",
        f"Status: **{report['status']}**",
        f"Base commit: `{report['source']['base_commit']}`",
        f"Diff SHA-256: `{report['source']['diff_sha256']}`",
        "This report supplies review evidence for a human. It is not an approval.",
        "",
        "## Test evidence",
        "",
    ]
    if report["tests"]:
        for test in report["tests"]:
            lines.append(
                f"- `{shlex.join(test['command'])}`: exit {test['exit_code']} "
                f"in {test['duration_s']:.2f}s ([log]({test['log']}))."
            )
            if test["cleanup_incomplete"]:
                lines.append(
                    "  Cleanup was incomplete; detached descendants may remain."
                )
    elif report.get("skipped_tests"):
        for command in report["skipped_tests"]:
            lines.append(
                f"- `{command}`: skipped; native rebuild attestation is missing."
            )
    else:
        lines.append("- No test commands were supplied.")
    native_files = report["source"].get("native_source_files", [])
    if native_files:
        lines.extend(["", "## Native artifact evidence", ""])
        lines.extend(f"- `{path}`" for path in native_files)
        evidence = report["native_evidence"]
        if not evidence["required"]:
            lines.append("No pytest commands were supplied for these files.")
        elif evidence["build_command"]:
            lines.extend(
                [
                    "The operator attests that these native artifacts were rebuilt",
                    f"from this exact diff with: `{evidence['build_command']}`.",
                ]
            )
        else:
            lines.append(
                "No exact-diff native rebuild was attested; tests are unverified."
            )
    review = report["reviewer"].get("review")
    lines.extend(["", "## Reviewer findings", ""])
    if report["reviewer"].get("cleanup_incomplete"):
        lines.extend(
            ["Reviewer cleanup was incomplete; detached descendants may remain.", ""]
        )
    if review is None:
        lines.extend(
            [
                "No parsed reviewer report is available.",
                f"Reviewer status: `{report['reviewer']['status']}`.",
                f"Raw output: `{report['reviewer']['stdout']}`.",
            ]
        )
    else:
        lines.append(review["summary"])
        for finding in review["findings"]:
            location = finding.get("path") or "general"
            if finding.get("line"):
                location += f":{finding['line']}"
            lines.extend(
                [
                    "",
                    f"### {finding['severity']}: {finding['title']}",
                    f"Location: `{location}`",
                    finding["evidence"],
                    f"Recommendation: {finding['recommendation']}",
                ]
            )
        if not review["findings"]:
            lines.append("- No defects were established by this review.")
        for key in ("positives", "remaining_questions", "tests_reviewed"):
            values = review.get(key, [])
            if values:
                lines.extend(["", f"## {key.replace('_', ' ').title()}", ""])
                lines.extend(f"- {value}" for value in values)
    if report.get("guide"):
        lines.extend(
            ["", "## Guided upskilling", "", f"Local guide: `{report['guide']}`"]
        )
    if report.get("guide_error"):
        lines.extend(["", "## Guide error", "", report["guide_error"]])
    return "\n".join(lines) + "\n"


def run(args):
    if any(not pytest_args.strip() for pytest_args in args.pytest):
        raise ValueError("--pytest arguments must not be empty")
    if not args.no_agent and not args.reviewer_cmd.strip():
        raise ValueError("--reviewer-cmd must not be empty")
    guide_requested = getattr(args, "guide", False)
    if guide_requested and args.no_agent:
        raise ValueError("--guide requires a reviewer report")
    extra_env = parse_env_assignments(args.env)
    output = Path(args.output).resolve()
    source_info = prepare_checkout(
        Path(args.source), output, args.base, args.include, args.cleanup
    )
    try:
        native_evidence = {
            "required": bool(source_info["native_source_files"] and args.pytest),
            "build_command": (args.native_build_command or "").strip() or None,
        }
        native_unverified = (
            native_evidence["required"] and native_evidence["build_command"] is None
        )
        python = args.python
        if python is None:
            candidate = Path(args.source).resolve() / ".venv" / "bin" / "python"
            python = str(candidate) if candidate.exists() else sys.executable
        env = test_environment(source_info["checkout"], extra_env)
        test_results = []
        pytest_commands = [] if native_unverified else args.pytest
        for pytest_args in pytest_commands:
            test_results.append(
                run_pytest(
                    source_info["checkout"],
                    python,
                    shlex.split(pytest_args),
                    env,
                    args.test_timeout,
                    args.memory_max,
                    args.no_scope,
                    output,
                )
            )
        prompt = build_prompt(
            source_info,
            test_results,
            native_evidence,
            args.pytest if native_unverified else [],
        )
        (output / "REVIEW_PROMPT.md").write_text(prompt)
        if args.no_agent:
            reviewer = {
                "status": "no_agent",
                "review": None,
                "stdout": "",
                "stderr": "",
                "cleanup_incomplete": False,
            }
        else:
            reviewer = run_reviewer(
                shlex.split(args.reviewer_cmd),
                source_info["checkout"],
                output,
                prompt,
                env,
                args.agent_timeout,
            )
        drifted = source_drifted(source_info, output)
        cleanup_incomplete = any(
            result["cleanup_incomplete"] for result in test_results
        ) or reviewer.get("cleanup_incomplete", False)
        status = (
            "source_drift"
            if drifted
            else "cleanup_incomplete"
            if cleanup_incomplete
            else "native_evidence_unverified"
            if native_unverified
            else (
                "packet_ready"
                if args.no_agent
                else "completed"
                if reviewer["status"] == "parsed"
                and all(result["exit_code"] == 0 for result in test_results)
                else "tests_failed"
                if reviewer["status"] == "parsed"
                else reviewer["status"]
            )
        )
        report = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "source": source_info,
            "native_evidence": native_evidence,
            "tests": test_results,
            "skipped_tests": args.pytest if native_unverified else [],
            "reviewer": reviewer,
        }
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (output / "review_report.md").write_text(markdown_report(report))
        if guide_requested:
            try:
                guide_path = output / "UPSKILLING_GUIDE.md"
                guide_path.write_text(build_upskilling_guide(report, output))
                report["guide"] = str(guide_path)
            except Exception as error:
                report["guide_error"] = str(error)
            (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            (output / "review_report.md").write_text(markdown_report(report))
        if any(result["exit_code"] != 0 for result in test_results):
            exit_code = 1
        else:
            exit_code = (
                0 if status in {"completed", "tests_failed", "packet_ready"} else 1
            )
        if report.get("guide_error"):
            exit_code = 1
    finally:
        if args.cleanup:
            try:
                git(
                    args.source,
                    "worktree",
                    "remove",
                    "--force",
                    source_info["checkout"],
                )
            except (OSError, subprocess.CalledProcessError):
                if sys.exc_info()[0] is None and status in {
                    "completed",
                    "packet_ready",
                }:
                    raise
    print(f"{status}: {output / 'review_report.md'}")
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=".", help="Local vLLM checkout")
    parser.add_argument("--base", default="HEAD", help="Base revision for the diff")
    parser.add_argument(
        "--output", required=True, help="Empty output directory outside the checkout"
    )
    parser.add_argument(
        "--include", action="append", default=[], help="Untracked file to copy"
    )
    parser.add_argument(
        "--pytest", action="append", default=[], help="Pytest arguments; repeat per run"
    )
    parser.add_argument("--python", help="Python executable for tests")
    parser.add_argument(
        "--native-build-command",
        help="Exact-diff native rebuild command already run by the operator",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="Additional test environment NAME=VALUE",
    )
    parser.add_argument(
        "--memory-max", default="20G", help="systemd scope memory limit"
    )
    parser.add_argument(
        "--no-scope", action="store_true", help="Do not use systemd-run for tests"
    )
    parser.add_argument("--test-timeout", type=int, default=1200)
    parser.add_argument("--agent-timeout", type=int, default=1200)
    parser.add_argument("--reviewer-cmd", default="kimi", help="Reviewer CLI prefix")
    parser.add_argument(
        "--no-agent", action="store_true", help="Prepare evidence without an agent"
    )
    parser.add_argument(
        "--guide",
        action="store_true",
        help="Write a deterministic local upskilling guide from the saved evidence",
    )
    parser.add_argument(
        "--cleanup", action="store_true", help="Remove the isolated checkout at the end"
    )
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as error:
        print(f"review_pr: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
