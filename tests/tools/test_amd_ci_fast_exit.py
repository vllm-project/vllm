# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The AMD CI pytest plugin skips native teardown without changing pytest's result,
and reports native faults."""

import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[2] / ".buildkite/scripts/hardware_ci"
IMAGE_LIB = Path("/usr/local/lib/libamd_ci_fault_trap.so")

# An object that segfaults when the interpreter tears its module down, after the
# summary, as native library destructors did in vllm/ci #96786.
CRASH_AT_TEARDOWN = """
import faulthandler

class _CrashOnTeardown:
    def __del__(self, _crash=faulthandler._sigsegv):
        _crash()

_keep = _CrashOnTeardown()
"""

FAULT_SIGNALS = (signal.SIGSEGV, signal.SIGBUS, signal.SIGABRT)
# How py-spy reports that it may not trace a process (no ptrace permission).
NO_PTRACE = ("Permission denied", "Operation not permitted")


def _default_fault_signals():
    """Give the child default fault signals. An ignored or blocked SIGSEGV
    survives exec; inherited on some CI pods, it turned the expected crashes into
    exit 0."""
    for sig in FAULT_SIGNALS:
        signal.signal(sig, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, FAULT_SIGNALS)


def _run(tmp_path, body, *, plugin=True, env=None, args=()):
    (tmp_path / "test_case.py").write_text(CRASH_AT_TEARDOWN + body)
    run_env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    for name in (
        "ROCP_TOOL_LIBRARIES",
        "CUDA_INJECTION64_PATH",
        "LD_PRELOAD",
        "VLLM_CI_FAST_EXIT",
    ):
        run_env.pop(name, None)
    run_env["PYTHONPATH"] = str(PLUGIN_DIR)
    run_env.update(env or {})
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args]
    if plugin:
        cmd += ["-p", "amd_ci_fast_exit"]
    return subprocess.run(
        [*cmd, "test_case.py"],
        cwd=tmp_path,
        env=run_env,
        capture_output=True,
        text=True,
        preexec_fn=_default_fault_signals,
    )


PASSING = "\ndef test_ok():\n    assert True\n"


def test_reproduces_the_teardown_crash_without_the_plugin(tmp_path):
    assert _run(tmp_path, PASSING, plugin=False).returncode == -signal.SIGSEGV


def test_a_passing_run_exits_zero_despite_the_teardown_crash(tmp_path):
    result = _run(tmp_path, PASSING)
    assert result.returncode == 0, result.stderr
    assert "leaving without native teardown" in result.stderr


def test_a_failing_run_keeps_its_exit_status(tmp_path):
    result = _run(tmp_path, "\ndef test_bad():\n    assert False\n")
    assert result.returncode == pytest.ExitCode.TESTS_FAILED


def test_python_exit_handlers_still_run(tmp_path):
    marker = tmp_path / "atexit-ran"
    body = (
        "\nimport atexit, pathlib\n"
        f"atexit.register(pathlib.Path({str(marker)!r}).touch)\n" + PASSING
    )
    assert _run(tmp_path, body).returncode == 0
    assert marker.exists()


@pytest.mark.parametrize(
    "env",
    [
        {"VLLM_CI_FAST_EXIT": "0"},
        {"ROCP_TOOL_LIBRARIES": "/tmp/libkernrec_rocm.so"},
        {"CUDA_INJECTION64_PATH": "/tmp/libkernrec.so"},
        {"LD_PRELOAD": "/opt/rocm/lib/librocprofiler-sdk.so"},
    ],
)
def test_off_when_disabled_or_a_kernel_recorder_needs_native_teardown(tmp_path, env):
    assert _run(tmp_path, PASSING, env=env).returncode == -signal.SIGSEGV


def test_a_nested_in_process_session_does_not_end_the_outer_one(tmp_path):
    body = (
        "\npytest_plugins = ['pytester']\n"
        "def test_inner_session(pytester):\n"
        "    pytester.makepyfile('def test_x():\\n    assert True\\n')\n"
        "    assert pytester.runpytest_inprocess('-p', 'amd_ci_fast_exit').ret == 0\n"
        "\ndef test_after_the_inner_session():\n"
        "    assert True\n"
    )
    result = _run(tmp_path, body)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


@pytest.fixture(scope="module")
def reporter(tmp_path_factory):
    """The image's fault reporter library, else one built from source."""
    if IMAGE_LIB.exists():
        return {"VLLM_CI_FAULT_TRAP_LIB": str(IMAGE_LIB)}
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        pytest.skip("no fault reporter library and no compiler to build one")
    lib = tmp_path_factory.mktemp("reporter") / "libamd_ci_fault_trap.so"
    source = PLUGIN_DIR / "amd_ci_fault_trap.c"
    subprocess.run(
        [
            *shlex.split(cc or ""),
            "-O2",
            "-shared",
            "-fPIC",
            "-o",
            str(lib),
            str(source),
        ],
        check=True,
    )
    return {"VLLM_CI_FAULT_TRAP_LIB": str(lib)}


@pytest.mark.parametrize(
    "fault, sig",
    [
        ("__import__('ctypes').string_at(0)", signal.SIGSEGV),
        ("__import__('os').abort()", signal.SIGABRT),
    ],
)
def test_a_native_fault_is_reported_and_still_fails(tmp_path, reporter, fault, sig):
    result = _run(tmp_path, f"\ndef test_fault():\n    {fault}\n", env=reporter)
    assert result.returncode == -sig
    # Python's traceback first, then the native one, which names the library.
    python_tb = result.stderr.index("Fatal Python error")
    assert result.stderr.index(f"native fault: {sig.name}") > python_tb
    assert ".so" in result.stderr.split("native fault")[1]


def test_without_the_library_the_tests_run_as_before(tmp_path):
    result = _run(tmp_path, PASSING, env={"VLLM_CI_FAULT_TRAP_LIB": "/nonexistent.so"})
    assert result.returncode == 0, result.stderr
    assert "no native fault reporter" in result.stderr


# A test that hangs on a child engine which hangs on its own child, as an
# EngineCore under `vllm serve` does; it outlives faulthandler_timeout, then waits
# for the plugin's dump before killing them. The children run from files: the dump
# also prints each command line, which must not carry the function names.
HANGING_CHILDREN = """
import os, signal, subprocess, sys, threading, time
from pathlib import Path

Path("grandchild.py").write_text(
    "import time\\n"
    "def hang_in_grandchild():\\n    time.sleep(60)\\n"
    "hang_in_grandchild()\\n"
)
Path("child.py").write_text(
    "import subprocess, sys, time\\n"
    "def hang_in_child():\\n"
    "    subprocess.Popen([sys.executable, 'grandchild.py'])\\n"
    "    time.sleep(60)\\n"
    "hang_in_child()\\n"
)

def test_hangs_on_a_child():
    child = subprocess.Popen([sys.executable, "child.py"], start_new_session=True)
    try:
        time.sleep(3)
        for t in threading.enumerate():
            if isinstance(t, threading.Timer):
                t.join(120)
    finally:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
"""


def test_a_timed_out_test_dumps_the_stacks_of_its_child_processes(tmp_path):
    result = _run(tmp_path, HANGING_CHILDREN, args=("-o", "faulthandler_timeout=1"))
    assert result.returncode == 0, result.stdout + result.stderr
    err = result.stderr
    assert "Timeout (0:00:01)!" in err
    assert "stacks of 2 child processes" in err
    assert err.count("[amd-ci] ---- pid") == 2
    assert err.count("[amd-ci] kernel wait channels: ") == 2
    assert "end of child process stacks" in err
    # Only the AMD CI image pins a py-spy for its interpreter. py-spy also needs
    # ptrace permission for these processes; some CI pods lack it.
    may_trace = not any(reason in err for reason in NO_PTRACE)
    if IMAGE_LIB.exists() and shutil.which("py-spy") and may_trace:
        assert "hang_in_child" in err and "hang_in_grandchild" in err, err


@pytest.mark.skipif(
    not IMAGE_LIB.exists() or shutil.which("py-spy") is None,
    reason="needs the AMD CI image, which pins py-spy",
)
def test_py_spy_reads_this_interpreter(tmp_path):
    """The child stack dump needs a py-spy that knows this Python: an older one
    fails with "Failed to find python version" and the dump has no stacks.
    Recording a process py-spy starts itself needs no ptrace permission."""
    script = tmp_path / "child.py"
    script.write_text(
        "import time\ndef hang_in_child():\n    time.sleep(3)\nhang_in_child()\n"
    )
    samples = tmp_path / "samples.txt"
    result = subprocess.run(
        ["py-spy", "record", "--idle", "-d", "1", "-f", "raw", "-o", str(samples)]
        + ["--", sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if any(reason in result.stderr for reason in NO_PTRACE):
        pytest.skip("py-spy may not trace processes here")
    assert result.returncode == 0, result.stderr
    assert "hang_in_child" in samples.read_text()
