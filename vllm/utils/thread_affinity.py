# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-thread CPU affinity for the EngineCore process (`engine_core_cpus`)."""

import contextlib
import os
import sys
import threading
import time

from vllm.logger import init_logger

logger = init_logger(__name__)

_TASK_DIR = "/proc/self/task"
_SIBLINGS_PATH = "/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list"


def parse_cpu_list(cpu_list: str) -> list[int]:
    """Expand a numactl-style CPU list such as `8,10-12`, keeping its order."""
    cpus: dict[int, None] = {}
    for part in cpu_list.split(","):
        start, _, end = part.partition("-")
        cpus.update(dict.fromkeys(range(int(start), int(end or start) + 1)))
    return list(cpus)


def _smt_siblings(cpu: int) -> set[int]:
    try:
        with open(_SIBLINGS_PATH.format(cpu)) as f:
            return set(parse_cpu_list(f.read().strip()))
    except (OSError, ValueError):
        return {cpu}


def split_engine_core_cpus(
    cpus: list[int], smt_siblings: set[int]
) -> tuple[set[int], set[int]]:
    """Split the CPUs of one `engine_core_cpus` entry.

    Args:
        cpus: The entry's CPUs in listed order.
        smt_siblings: The hardware threads of the first CPU's physical core.

    Returns:
        The CPU set of the busy-loop thread (the first CPU) and the CPU set of
        every other thread: the rest of the entry without `smt_siblings`, so
        that the busy loop has a physical core to itself. An entry that covers
        no other core shares what it has.

    """
    main_cpu = cpus[0]
    others = set(cpus) - smt_siblings or set(cpus) - {main_cpu}
    return {main_cpu}, others or {main_cpu}


def pin_engine_core_threads(
    engine_core_cpus: list[str] | None,
    local_dp_rank: int = 0,
    reapply_interval_s: float = 10.0,
) -> None:
    """Give the calling thread its own core and move all other threads off it.

    Call this from the thread that runs the engine's busy loop, once the
    engine has started its workers: a subprocess inherits the affinity of the
    thread that spawns it. A new thread starts with the affinity of its
    creator, so a daemon thread repeats the placement periodically.

    Args:
        engine_core_cpus: `ParallelConfig.engine_core_cpus`; `None` disables.
        local_dp_rank: Index of this engine's entry in `engine_core_cpus`.
        reapply_interval_s: Period of the repeated placement.

    """
    if engine_core_cpus is None:
        return
    if sys.platform != "linux":
        logger.warning("engine_core_cpus is only supported on Linux; ignoring it.")
        return

    if local_dp_rank >= len(engine_core_cpus):
        logger.warning(
            "engine_core_cpus has no entry for local data parallel rank %d; "
            "its EngineCore busy loop is not pinned.",
            local_dp_rank,
        )
        return

    cpu_list = engine_core_cpus[local_dp_rank]
    cpus = parse_cpu_list(cpu_list)
    main_cpus, other_cpus = split_engine_core_cpus(cpus, _smt_siblings(cpus[0]))
    main_tid = threading.get_native_id()

    def apply() -> int:
        tids = [int(name) for name in os.listdir(_TASK_DIR)]
        for tid in tids:
            if tid != main_tid:
                # A listed thread may have exited already.
                with contextlib.suppress(ProcessLookupError):
                    os.sched_setaffinity(tid, other_cpus)
        # Last, so that a rejected CPU list never leaves the busy loop confined
        # to a core that the other threads can still use.
        os.sched_setaffinity(main_tid, main_cpus)
        return len(tids)

    def reapply() -> None:
        while True:
            time.sleep(reapply_interval_s)
            try:
                apply()
            except OSError as e:
                logger.warning("Stopped managing EngineCore thread affinity: %s", e)
                return

    try:
        num_threads = apply()
    except OSError as e:
        logger.warning(
            "Cannot apply engine_core_cpus entry %r (%s); the EngineCore "
            "busy loop is not pinned.",
            cpu_list,
            e,
        )
        return
    logger.info(
        "EngineCore busy loop pinned to CPU %s; %d other threads use CPUs %s.",
        sorted(main_cpus),
        num_threads - 1,
        sorted(other_cpus),
    )
    threading.Thread(target=reapply, name="EngineCoreAffinity", daemon=True).start()
