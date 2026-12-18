# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare an evidence-backed review packet for a local vLLM diff."""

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
import uuid
from pathlib import Path

import regex as re

SCHEMA_VERSION = 1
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
    return sha256_bytes(Path(path).read_bytes())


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
        source_files.update(
            path
            for path in flash_attn.rglob("*.py")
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
    if (
        git(checkout, "diff", "--binary", source_info["base_commit"])
        != (output / "changes.patch").read_bytes()
    ):
        return True
    for include, expected in source_info["include_hashes"].items():
        path = checkout / include
        if (
            not path.is_file()
            or sha256_file(path) != expected
            or stat.S_IMODE(path.stat().st_mode)
            != source_info["include_modes"][include]
        ):
            return True
    for artifact in source_info["runtime_artifacts"]:
        path = checkout / artifact["path"]
        if (
            artifact["source_sha256"] != artifact["checkout_sha256"]
            or not path.is_file()
            or sha256_file(path) != artifact["checkout_sha256"]
            or stat.S_IMODE(path.stat().st_mode) != artifact["mode"]
        ):
            return True
    untracked = {
        path for path in untracked_files(checkout) if not generated_runtime_file(path)
    }
    initial = {
        path
        for path in source_info["initial_untracked_files"]
        if not generated_runtime_file(path)
    }
    return untracked != initial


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
        if not marker.exists():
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
    (output / ".vllm-review-output").write_text("independent review output\n")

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
            "gaps. Record findings for a human reviewer; do not produce an approval.",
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
    lines.extend(
        [
            "",
            "## Independent review",
            "",
            "No agent was invoked. The evidence packet and `REVIEW_PROMPT.md` are",
            "ready for an independent reviewer. This packet is not an approval.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args):
    extra_env = parse_env_assignments(args.env)
    output = Path(args.output).resolve()
    source_info = prepare_checkout(
        Path(args.source), output, args.base, args.include, args.cleanup
    )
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
    reviewer = {
        "status": "no_agent",
        "review": None,
        "stdout": "",
        "stderr": "",
        "cleanup_incomplete": False,
    }
    drifted = source_drifted(source_info, output)
    cleanup_incomplete = any(result["cleanup_incomplete"] for result in test_results)
    status = (
        "source_drift"
        if drifted
        else "cleanup_incomplete"
        if cleanup_incomplete
        else "native_evidence_unverified"
        if native_unverified
        else "packet_ready"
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
    if args.cleanup:
        git(args.source, "worktree", "remove", "--force", source_info["checkout"])
    print(f"{status}: {output / 'review_report.md'}")
    if any(result["exit_code"] != 0 for result in test_results):
        return 1
    return 0 if status == "packet_ready" else 1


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
