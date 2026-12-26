# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import signal

from vllm.v1.executor.multiproc_executor import _describe_exit_code


def test_describe_exit_code_normal_exit():
    assert _describe_exit_code(0) == "0"
    assert _describe_exit_code(1) == "1"


def test_describe_exit_code_unreaped():
    # ``multiprocessing.Process.exitcode`` is ``None`` until the child is reaped.
    assert _describe_exit_code(None) == "unknown"


def test_describe_exit_code_killed_by_signal():
    assert _describe_exit_code(-signal.SIGKILL) == f"{-signal.SIGKILL} (SIGKILL)"
    assert _describe_exit_code(-signal.SIGABRT) == f"{-signal.SIGABRT} (SIGABRT)"
    assert _describe_exit_code(-signal.SIGSEGV) == f"{-signal.SIGSEGV} (SIGSEGV)"


def test_describe_exit_code_unknown_signal_number():
    # A number that is not a member of ``signal.Signals`` must not raise.
    assert _describe_exit_code(-9999) == "-9999 (signal 9999)"
