# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import sys
import textwrap

import pytest

from vllm.config import ParallelConfig
from vllm.utils.thread_affinity import parse_cpu_list, split_engine_core_cpus

needs_two_cpus = pytest.mark.skipif(
    sys.platform != "linux" or len(os.sched_getaffinity(0)) < 2,
    reason="needs Linux and two usable CPUs",
)

# Runs in a fresh interpreter: pinning changes the affinity of the whole
# process. `main_cpu` and `other_cpu` are the two lowest usable CPUs, and
# `before` is a thread that exists when the engine pins its threads.
_PREAMBLE = """
import os, threading, time
from vllm.utils.thread_affinity import pin_engine_core_threads

usable = os.sched_getaffinity(0)
main_cpu, other_cpu = sorted(usable)[:2]
main_tid = threading.get_native_id()
stop = threading.Event()
before = threading.Thread(target=stop.wait)
before.start()
"""


def _run_in_fresh_process(body: str) -> None:
    script = _PREAMBLE + textwrap.dedent(body) + "\nstop.set()\n"
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


@pytest.mark.parametrize(
    ("cpu_list", "expected"),
    [
        ("8", [8]),
        ("8,10-12", [8, 10, 11, 12]),
        ("12,8-9", [12, 8, 9]),
        ("0-2,1-3", [0, 1, 2, 3]),
    ],
)
def test_parse_cpu_list(cpu_list, expected):
    assert parse_cpu_list(cpu_list) == expected


@pytest.mark.parametrize(
    ("cpus", "smt_siblings", "expected"),
    [
        ([8, 9, 10, 11], {8}, ({8}, {9, 10, 11})),
        ([11, 8, 9, 10], {11}, ({11}, {8, 9, 10})),
        # The busy loop's SMT sibling is left unused.
        ([8, 9, 10, 11], {8, 9}, ({8}, {10, 11})),
        ([8, 72], {8, 72}, ({8}, {72})),
        ([8], {8}, ({8}, {8})),
    ],
    ids=["no-smt", "first-listed", "smt", "one-core", "one-cpu"],
)
def test_split_engine_core_cpus(cpus, smt_siblings, expected):
    assert split_engine_core_cpus(cpus, smt_siblings) == expected


@needs_two_cpus
def test_pin_engine_core_threads_places_existing_and_later_threads():
    _run_in_fresh_process(
        """
        # Entry 1 is this rank's; entry 0 would put the busy loop on other_cpu.
        entries = [f"{other_cpu},{main_cpu}", f"{main_cpu},{other_cpu}"]
        pin_engine_core_threads(entries, local_dp_rank=1, reapply_interval_s=0.05)
        assert os.sched_getaffinity(main_tid) == {main_cpu}
        assert os.sched_getaffinity(before.native_id) == {other_cpu}

        # A thread created by the busy loop starts on the busy loop's CPU.
        after = threading.Thread(target=stop.wait)
        after.start()
        deadline = time.monotonic() + 30
        while os.sched_getaffinity(after.native_id) != {other_cpu}:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert os.sched_getaffinity(main_tid) == {main_cpu}
        """
    )


@needs_two_cpus
def test_pin_engine_core_threads_unusable_entry_leaves_threads_unpinned():
    _run_in_fresh_process(
        """
        missing_cpu = 4 * os.cpu_count() + 1024
        # The kernel rejects the other threads' CPU, then the rank has no entry.
        pin_engine_core_threads([f"{main_cpu},{missing_cpu}"])
        pin_engine_core_threads([f"{main_cpu},{other_cpu}"], local_dp_rank=1)
        assert os.sched_getaffinity(main_tid) == usable
        assert os.sched_getaffinity(before.native_id) == usable
        assert threading.active_count() == 2
        """
    )


def test_parallel_config_engine_core_cpus():
    assert ParallelConfig().engine_core_cpus is None
    config = ParallelConfig(
        data_parallel_size=2, data_parallel_size_local=2, engine_core_cpus=["0-3", "8"]
    )
    assert config.engine_core_cpus == ["0-3", "8"]
    # Thread placement does not change the computation.
    assert "engine_core_cpus" not in config.compile_factors()


@pytest.mark.parametrize("cpuset", ["", "abc", "1-", "4-1", "1,,2", "1:2"])
def test_parallel_config_rejects_invalid_engine_core_cpus(cpuset):
    with pytest.raises(ValueError, match="engine_core_cpus"):
        ParallelConfig(engine_core_cpus=[cpuset])


def test_parallel_config_engine_core_cpus_needs_one_entry_per_local_rank():
    with pytest.raises(ValueError, match="one CPU list per local rank"):
        ParallelConfig(
            data_parallel_size=2, data_parallel_size_local=2, engine_core_cpus=["0-3"]
        )


def test_parallel_config_engine_core_cpus_rejects_ray_dp():
    with pytest.raises(ValueError, match="Ray data parallel backend"):
        ParallelConfig(data_parallel_backend="ray", engine_core_cpus=["0-3"])
