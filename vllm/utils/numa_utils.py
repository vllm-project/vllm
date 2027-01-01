# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NUMA binding utilities for vLLM worker processes.

Adapted in part from SGLang's NUMA helper implementation:
https://github.com/sgl-project/sglang/blob/ba6d54d0f08f82f42b8224908ae2459a496b31b3/python/sglang/srt/utils/numa_utils.py
"""

import ctypes
import logging
import multiprocessing
import os
import subprocess
import threading
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import psutil

from vllm import envs

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, VllmConfig

logger = logging.getLogger(__name__)
_NUMACTL_ARGS_ENV = "_VLLM_INTERNAL_NUMACTL_ARGS"
_NUMACTL_PYTHON_EXECUTABLE_ENV = "_VLLM_INTERNAL_NUMACTL_PYTHON_EXECUTABLE"
_MPOL_DEFAULT = 0
_SYS_NODE_ROOT = Path("/sys/devices/system/node")
_SYS_CPU_ONLINE_PATH = Path("/sys/devices/system/cpu/online")
_PROC_THREAD_CGROUP_PATH = Path("/proc/thread-self/cgroup")
_PROC_SELF_MOUNTINFO_PATH = Path("/proc/self/mountinfo")


def _read_cpulist_set(path: Path) -> set[int] | None:
    """Read a Linux cpulist file into a set of CPU IDs, or None if unavailable."""
    from vllm.utils.cpu_resource_utils import parse_id_list

    try:
        cpus = parse_id_list(path.read_text().strip())
    except (OSError, ValueError):
        return None
    return set(cpus) if cpus else None


def _get_current_cpu_affinity() -> set[int] | None:
    """Return the calling thread's allowed CPU set, or None if unreadable."""
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        try:
            return set(sched_getaffinity(0))
        except OSError:
            return None
    try:
        return set(psutil.Process(os.getpid()).cpu_affinity())
    except (AttributeError, NotImplementedError, psutil.Error):
        return None


def _get_online_cpus() -> set[int] | None:
    """Return the host's online logical CPU IDs, falling back to cpu_count."""
    online_cpus = _read_cpulist_set(_SYS_CPU_ONLINE_PATH)
    if online_cpus is not None:
        return online_cpus
    cpu_count = psutil.cpu_count()
    if cpu_count is not None:
        return set(range(cpu_count))
    return None


def _get_constrained_cpu_affinity() -> set[int] | None:
    """Return the calling thread's affinity if narrower than online CPUs."""
    cpu_affinity = _get_current_cpu_affinity()
    online_cpus = _get_online_cpus()
    if (
        cpu_affinity is not None
        and online_cpus is not None
        and cpu_affinity != online_cpus
    ):
        return cpu_affinity
    return None


def _parse_cgroup_mounts() -> tuple[tuple[Path, str] | None, tuple[Path, str] | None]:
    """Return (v2_mount, v1_cpuset_mount) as (mount_point, mount_root) pairs."""
    v2_mount: tuple[Path, str] | None = None
    v1_mount: tuple[Path, str] | None = None
    try:
        lines = _PROC_SELF_MOUNTINFO_PATH.read_text().splitlines()
    except OSError:
        return None, None
    for line in lines:
        if " - " not in line:
            continue
        left, right = line.split(" - ", 1)
        left_fields = left.split()
        right_fields = right.split()
        if len(left_fields) < 5 or len(right_fields) < 3:
            continue
        mount_root = left_fields[3]
        mount_point = Path(left_fields[4].replace("\\040", " "))
        fs_type = right_fields[0]
        super_opts = right_fields[2].split(",")
        if fs_type == "cgroup2" and v2_mount is None:
            v2_mount = (mount_point, mount_root)
        elif fs_type == "cgroup" and "cpuset" in super_opts and v1_mount is None:
            v1_mount = (mount_point, mount_root)
    return v2_mount, v1_mount


def _resolve_cgroup_dir(
    mount_point: Path, mount_root: str, proc_rel_path: str
) -> Path | None:
    """Resolve a process's cgroup path relative to a mount point."""
    if ".." in Path(proc_rel_path).parts or ".." in Path(mount_root).parts:
        return None
    norm_root = "/" + mount_root.strip("/")
    norm_proc = "/" + proc_rel_path.strip("/")
    if norm_root != "/":
        if norm_proc == norm_root:
            rel = ""
        elif norm_proc.startswith(norm_root + "/"):
            rel = norm_proc[len(norm_root) + 1 :]
        else:
            return None
    else:
        rel = norm_proc.lstrip("/")
    return mount_point / rel if rel else mount_point


def _read_cgroup_cpuset_upward(
    start_dir: Path,
    stop_dir: Path,
    filenames: tuple[tuple[str, bool], ...],
) -> set[int] | None:
    """Walk from ``start_dir`` up to ``stop_dir`` reading the first non-empty cpuset."""
    cur = start_dir
    while True:
        for filename, is_effective in filenames:
            cpus = _read_cpulist_set(cur / filename)
            if cpus is not None:
                if not is_effective:
                    online_cpus = _read_cpulist_set(_SYS_CPU_ONLINE_PATH)
                    if online_cpus is not None:
                        cpus = cpus.intersection(online_cpus)
                return cpus or None
        if cur == stop_dir or cur.parent == cur:
            return None
        cur = cur.parent


def _get_cgroup_effective_cpus() -> set[int] | None:
    """Return the calling thread's effective cgroup cpuset (online CPUs), or None."""
    v2_rel: str | None = None
    v1_rel: str | None = None
    try:
        for line in _PROC_THREAD_CGROUP_PATH.read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            _, controllers, rel_path = parts
            if controllers == "":
                v2_rel = rel_path
            elif "cpuset" in controllers.split(","):
                v1_rel = rel_path
    except OSError:
        return None

    v2_mount, v1_mount = _parse_cgroup_mounts()
    # On hybrid cgroup v1+v2 hosts, v1 owns cpuset when listed for this thread.
    if v1_rel is not None:
        if v1_mount is None:
            return None
        mount_point, mount_root = v1_mount
        start_dir = _resolve_cgroup_dir(mount_point, mount_root, v1_rel)
        if start_dir is None:
            return None
        return _read_cgroup_cpuset_upward(
            start_dir,
            mount_point,
            (("cpuset.effective_cpus", True), ("cpuset.cpus", False)),
        )

    if v2_rel is not None:
        if v2_mount is None:
            return None
        mount_point, mount_root = v2_mount
        start_dir = _resolve_cgroup_dir(mount_point, mount_root, v2_rel)
        if start_dir is None:
            return None
        return _read_cgroup_cpuset_upward(
            start_dir, mount_point, (("cpuset.cpus.effective", True),)
        )

    return None


def _count_active_numa_nodes(cpu_affinity: set[int]) -> int:
    """Count NUMA nodes whose CPU lists intersect ``cpu_affinity``."""
    active_nodes = 0
    try:
        for entry in _SYS_NODE_ROOT.iterdir():
            if not entry.name.startswith("node") or not entry.name[4:].isdigit():
                continue
            node_cpus = _read_cpulist_set(entry / "cpulist")
            if node_cpus is not None and cpu_affinity.intersection(node_cpus):
                active_nodes += 1
    except OSError:
        return 0
    return active_nodes


@cache
def get_libnuma():
    libnuma = None
    for libnuma_so in ["libnuma.so", "libnuma.so.1"]:
        try:
            libnuma = ctypes.CDLL(libnuma_so)
        except OSError:
            libnuma = None
        if libnuma is not None:
            break
    return libnuma


def _get_mempolicy() -> int | None:
    """Return the current memory-policy mode, or None if it cannot be read."""
    try:
        libnuma = get_libnuma()
        if libnuma is None or libnuma.numa_available() < 0:
            return None
        mode = ctypes.c_int()
        ret = libnuma.get_mempolicy(
            ctypes.byref(mode), None, ctypes.c_ulong(0), None, ctypes.c_ulong(0)
        )
        return mode.value if ret == 0 else None
    except Exception:
        return None


def _is_auto_numa_available(
    verbose: bool = True, *, require_unbound_process: bool = False
) -> bool:
    """Check whether automatic GPU-to-NUMA detection should be attempted.

    Args:
        verbose: Log why detection is skipped at warning level; otherwise at
            debug level, for the default mode where skipping is expected.
        require_unbound_process: Require known unrestricted CPU affinity and
            the default memory policy for default automatic binding. Explicit
            topology discovery keeps its existing best-effort checks.

    """
    from vllm.platforms import current_platform

    log = logger.warning if verbose else logger.debug

    if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        log("Automatic NUMA binding requires a CUDA, ROCm, or XPU platform.")
        return False

    if not os.path.isdir("/sys/devices/system/node/node1"):
        log("Automatic NUMA binding requires multiple NUMA nodes.")
        return False

    cpu_affinity = _get_current_cpu_affinity()
    if cpu_affinity is None:
        if require_unbound_process:
            log("Could not check CPU affinity for automatic NUMA binding.")
            return False
    else:
        online_cpus = _get_online_cpus()
        if online_cpus is None:
            if require_unbound_process:
                log("Could not determine CPU availability for automatic NUMA binding.")
                return False
        elif cpu_affinity != online_cpus:
            cgroup_cpus = _get_cgroup_effective_cpus()
            if not (
                cgroup_cpus is not None
                and cpu_affinity == cgroup_cpus
                and _count_active_numa_nodes(cpu_affinity) > 1
            ):
                log(
                    "CPU affinity is already constrained for this process. "
                    "Skipping automatic NUMA binding; pass --numa-bind-nodes "
                    "explicitly to override."
                )
                return False

    mempolicy = _get_mempolicy()
    if mempolicy is None:
        log(
            "Could not read NUMA memory policy. "
            "Automatic NUMA detection may not work; if you are using Docker, "
            "try adding --cap-add SYS_NICE."
        )
        return False
    if require_unbound_process and mempolicy != _MPOL_DEFAULT:
        log(
            "NUMA memory policy is already set for this process (mode=%d). "
            "Skipping automatic NUMA binding; pass --numa-bind explicitly "
            "to override.",
            mempolicy,
        )
        return False

    if not hasattr(current_platform, "get_all_device_numa_nodes"):
        log(
            "Platform %s does not support automatic NUMA detection",
            type(current_platform).__name__,
        )
        return False

    return True


def get_auto_numa_nodes() -> list[int] | None:
    """Auto-detect NUMA nodes for all visible GPUs."""
    from vllm.platforms import current_platform

    if not _is_auto_numa_available():
        return None

    numa_nodes = current_platform.get_all_device_numa_nodes()
    if numa_nodes is not None:
        logger.info("Auto-detected NUMA nodes for GPUs: %s", numa_nodes)
    return numa_nodes


def _can_auto_bind(
    parallel_config, local_rank: int, dp_local_rank: int | None = None
) -> bool:
    """Validate and store this launcher's automatic GPU-to-NUMA topology.

    Unlike `--numa-bind`, this never fails startup or forces the `spawn`
    start method: any unmet requirement means starting unbound.
    """
    from shutil import which

    if envs.VLLM_WORKER_MULTIPROC_METHOD != "spawn":
        logger.debug("Automatic NUMA binding requires the spawn start method.")
        return False
    if (
        parallel_config.distributed_executor_backend not in ("mp", "uni")
        or parallel_config.data_parallel_backend != "mp"
    ):
        logger.debug("Automatic NUMA binding requires local mp/uni launchers.")
        return False
    # Topology is indexed in visible-device order, which --device-ids remaps.
    if parallel_config.assigned_physical_gpu_ids is not None:
        logger.debug("Automatic NUMA binding does not support --device-ids remapping.")
        return False
    if which("numactl") is None:
        logger.debug("Automatic NUMA binding requires numactl on PATH.")
        return False
    try:
        from vllm.platforms import current_platform
        from vllm.utils.cpu_resource_utils import get_memory_affinity, parse_id_list

        if not _is_auto_numa_available(verbose=False, require_unbound_process=True):
            return False
        numa_nodes = get_auto_numa_nodes()
        if not numa_nodes:
            logger.debug("No GPU-to-NUMA topology available for automatic binding.")
            return False
        if len(numa_nodes) != current_platform.device_count() or any(
            not isinstance(node, int) or node < 0 for node in numa_nodes
        ):
            logger.debug("Incomplete or invalid GPU-to-NUMA topology: %s", numa_nodes)
            return False

        last_local_rank = max(local_rank, parallel_config.local_world_size - 1)
        last_dp_local_rank = (parallel_config.data_parallel_rank_local or 0) + max(
            parallel_config.data_parallel_size_local - 1, 0
        )
        last_gpu_index = max(
            parallel_config.get_local_gpu_index(last_local_rank, dp_local_rank),
            parallel_config.get_local_gpu_index(last_local_rank, last_dp_local_rank),
        )
        if last_gpu_index >= len(numa_nodes):
            logger.debug(
                "GPU-to-NUMA topology does not cover all local workers: "
                "GPU index %d, mapping size %d.",
                last_gpu_index,
                len(numa_nodes),
            )
            return False
        allowed_cpus = _get_constrained_cpu_affinity()
        allowed_mems: set[int] | None = None
        try:
            mems = get_memory_affinity(threading.get_native_id())
            if mems:
                allowed_mems = set(mems)
        except (OSError, ValueError):
            allowed_mems = None

        for node in set(numa_nodes):
            if allowed_mems is not None and node not in allowed_mems:
                logger.debug(
                    "NUMA node %d is not in Mems_allowed_list for automatic binding.",
                    node,
                )
                return False
            cpulist_path = _SYS_NODE_ROOT / f"node{node}" / "cpulist"
            node_cpus = parse_id_list(cpulist_path.read_text().strip())
            if not node_cpus or (
                allowed_cpus is not None and not allowed_cpus.intersection(node_cpus)
            ):
                logger.debug("NUMA node %d has no CPUs for automatic binding.", node)
                return False
        parallel_config.numa_bind_nodes = list(numa_nodes)
        return True
    except Exception:
        logger.debug("Automatic GPU-to-NUMA topology validation failed", exc_info=True)
        return False


# PCT (Priority Core Turbo) auto-detection workaround for Granite Rapids
# Xeon SKUs.
#
# Background:
#   * The Linux kernel does not expose PCT priority-core membership via any
#     unprivileged sysfs path. The official interface
#     (/dev/isst_interface, used by `intel-speed-select`) is root-only,
#     which is a non-starter in most production deployments (shared
#     clusters, prebuilt containers, managed cloud).
#   * Even recent stable kernels (e.g. 6.14, March 2025) do not yet
#     preferentially schedule work on PCT priority cores, so vLLM cannot
#     just "let the scheduler handle it".
#
# Empirical heuristic (DGX B300 / Xeon 6776P, the SKU we measured):
#   * /proc/cpuinfo `model name` contains the SKU number.
#   * cpu0 is a PCT priority core on these SKUs, so it reports the
#     priority-cohort CPPC `highest_perf` (the value matches the SKU's
#     "Max PCT core frequency" in 100 MHz units, e.g. 4.6 GHz -> 46).
#   * Priority cores within each NUMA node satisfy `cpu_id % S in (0, 1)`
#     intersected with the node's cpulist, where `S` is the SKU's logical
#     CPUs per priority "group" (= total threads / 8 priority cores; 16 on
#     64-core SKUs, 18 on 72-core SKUs).
#
# SKU table:
#   ``_PCT_CAPABLE_SKUS`` maps each known PCT-capable Granite Rapids part
#   to a ``_PctSku(highest_perf, priority_stride)`` config:
#     * highest_perf is the expected ``acpi_cppc/highest_perf`` on cpu0,
#       derived from Intel ARK's "Max PCT core frequency" * 10 (CPPC max
#       ratio reports in 100 MHz units).
#     * priority_stride is the SKU's "Total Cores" / 4 (= total HT threads
#       / 8 priority cores), used in the ``cpu_id % stride`` filter above.
#   Values:
#     * 6776P - 4.6 GHz, 64C/128T -> (46, 16)  measured on DGX B300
#     * 6774P - 4.6 GHz, 64C/128T -> (46, 16)  per Intel ARK, not measured
#     * 6962P - 4.4 GHz, 72C/144T -> (44, 18)  per Intel ARK, not measured
#   The non-measured SKUs are listed best-effort: the gate fails closed
#   (no PCT engagement) if a host's actual highest_perf doesn't match the
#   table value, so adding entries is safe. If you have access to a 6962P
#   or 6774P box and find a different value or cpu-id pattern, update the
#   table below.
#
# This whole block is a stop-gap until the kernel exposes PCT membership
# in an unprivileged way; see the tracking issue linked from the PR.


class _PctSku(NamedTuple):
    """Per-SKU config used by the PCT auto-detection gate."""

    highest_perf: int
    priority_stride: int


_PCT_CAPABLE_SKUS: dict[str, _PctSku] = {
    "6776P": _PctSku(highest_perf=46, priority_stride=16),
    "6774P": _PctSku(highest_perf=46, priority_stride=16),
    "6962P": _PctSku(highest_perf=44, priority_stride=18),
}
_PCT_HIGHEST_PERF_PATH = "/sys/devices/system/cpu/cpu0/acpi_cppc/highest_perf"
_PROC_CPUINFO_PATH = "/proc/cpuinfo"


def _pct_sku_from_cpuinfo() -> _PctSku | None:
    """Return the `_PctSku` config for this host's SKU, or None.

    Reads `/proc/cpuinfo`'s `model name` and looks the SKU up in
    `_PCT_CAPABLE_SKUS`. Returns `None` when the host is not a known
    PCT-capable Granite Rapids Xeon (or when `/proc/cpuinfo` is
    unreadable).
    """
    try:
        with open(_PROC_CPUINFO_PATH) as f:
            for line in f:
                if not line.lstrip().lower().startswith("model name"):
                    continue
                for sku, config in _PCT_CAPABLE_SKUS.items():
                    if sku in line:
                        return config
    except OSError:
        return None
    return None


@cache
def _pct_sku_config() -> _PctSku | None:
    """Detect a PCT-capable Granite Rapids Xeon with PCT enabled.

    See the comment block above `_PCT_CAPABLE_SKUS` for the full context
    (why we hard-code SKUs, why we read CPPC `highest_perf`, etc.).

    Returns the matching `_PctSku` config when both gates hold:
      * `/proc/cpuinfo` `model name` contains an SKU listed in
        `_PCT_CAPABLE_SKUS`.
      * `/sys/devices/system/cpu/cpu0/acpi_cppc/highest_perf` matches
        that SKU's expected `highest_perf`.
    Otherwise returns `None` and the caller falls back to the default
    NUMA-node bind.
    """
    sku = _pct_sku_from_cpuinfo()
    if sku is None:
        return None

    try:
        with open(_PCT_HIGHEST_PERF_PATH) as f:
            actual = int(f.read().strip())
    except (OSError, ValueError):
        return None
    if actual != sku.highest_perf:
        return None
    return sku


def _get_numa_node(parallel_config, gpu_index: int) -> int:
    numa_nodes = parallel_config.numa_bind_nodes
    if numa_nodes is None:
        numa_nodes = get_auto_numa_nodes()
        if numa_nodes is None:
            raise RuntimeError(
                "NUMA binding was requested, but vLLM could not detect the "
                "GPU-to-NUMA topology automatically. Pass --numa-bind-nodes "
                "explicitly or disable --numa-bind."
            )
        parallel_config.numa_bind_nodes = numa_nodes

    if gpu_index >= len(numa_nodes):
        raise ValueError(
            f"GPU index {gpu_index} exceeds numa_bind_nodes size {len(numa_nodes)}. "
            "Ensure the binding lists cover every visible GPU."
        )

    return numa_nodes[gpu_index]


def _maybe_get_pct_cpu_binding(numa_nodes: list[int]) -> list[int] | None:
    """Return the union of PCT priority cores across `numa_nodes` (or None).

    PCT (Priority Core Turbo) lets a subset of cores boost above the rest;
    we want workers and the EngineCore on those cores. The Linux kernel does
    not expose PCT membership without root, so we use the empirical heuristic
    documented above `_PCT_CAPABLE_SKUS`: priority cores within each NUMA
    node satisfy `cpu_id % stride in (0, 1)` intersected with the node's
    `cpulist`, where `stride` is the SKU's logical CPUs per priority
    group (16 on 64-core SKUs, 18 on 72-core SKUs). Only triggers on the
    SKUs in `_PCT_CAPABLE_SKUS` with the expected CPPC `highest_perf`
    signal; on any other host it returns None and the caller falls back to
    the default NUMA-node bind.

    Returns the sorted CPU ids as a `list[int]`; the caller is expected
    to format them for the chosen tool (e.g. comma-joined for
    `numactl --physcpubind`).
    """
    sku = _pct_sku_config()
    if sku is None:
        return None

    from vllm.utils.cpu_resource_utils import parse_id_list

    stride = sku.priority_stride
    allowed_cpus = _get_constrained_cpu_affinity()
    union_cpus: set[int] = set()
    for numa_node in numa_nodes:
        cpulist_path = _SYS_NODE_ROOT / f"node{numa_node}" / "cpulist"
        try:
            cpulist_raw = cpulist_path.read_text().strip()
        except OSError:
            if allowed_cpus is not None:
                return None
            continue
        if not cpulist_raw:
            if allowed_cpus is not None:
                return None
            continue
        try:
            node_cpus = parse_id_list(cpulist_raw)
        except ValueError:
            if allowed_cpus is not None:
                return None
            continue

        priority = [cpu for cpu in node_cpus if cpu % stride in (0, 1)]
        if allowed_cpus is not None:
            priority = [cpu for cpu in priority if cpu in allowed_cpus]
        if not priority:
            if allowed_cpus is not None:
                return None
            continue
        union_cpus.update(priority)
        logger.info(
            "Detected PCT-capable Granite Rapids Xeon (stride=%d); "
            "NUMA node %d priority cores: %s",
            stride,
            numa_node,
            ",".join(str(c) for c in priority),
        )

    if not union_cpus:
        return None
    return sorted(union_cpus)


def _get_cpu_binding(
    parallel_config, gpu_index: int, numa_nodes: list[int]
) -> str | None:
    """Return the CPU list a process should be pinned to (or None)."""
    cpu_bindings = parallel_config.numa_bind_cpus
    if cpu_bindings is None:
        pct_cpus = _maybe_get_pct_cpu_binding(numa_nodes)
        if pct_cpus is None:
            return None
        return ",".join(str(c) for c in pct_cpus)

    if gpu_index >= len(cpu_bindings):
        raise ValueError(
            f"GPU index {gpu_index} exceeds numa_bind_cpus size "
            f"{len(cpu_bindings)}. Ensure the binding lists cover every visible GPU."
        )
    return cpu_bindings[gpu_index]


def _get_numactl_worker_args(
    parallel_config, local_rank: int, dp_local_rank: int | None = None
) -> str:
    """Compute the numactl args for a single TP/PP worker subprocess."""
    gpu_index = parallel_config.get_local_gpu_index(local_rank, dp_local_rank)
    numa_node = _get_numa_node(parallel_config, gpu_index)
    cpu_binding = _get_cpu_binding(parallel_config, gpu_index, [numa_node])
    memory_policy = "preferred" if parallel_config._numa_bind_auto else "membind"
    memory_arg = f"--{memory_policy}={numa_node}"

    if cpu_binding is not None:
        return f"--physcpubind={cpu_binding} {memory_arg}"

    return f"--cpunodebind={numa_node} {memory_arg}"


def _get_enginecore_numa_nodes(
    parallel_config, dp_local_rank: int | None = None
) -> list[int]:
    """Return the sorted, unique NUMA nodes of the EngineCore's DP shard."""
    numa_nodes = parallel_config.numa_bind_nodes
    if numa_nodes is None:
        # Trigger auto-detection (it caches into parallel_config).
        _get_numa_node(parallel_config, 0)
        numa_nodes = parallel_config.numa_bind_nodes

    if (
        parallel_config.distributed_executor_backend not in ("ray", "external_launcher")
        and parallel_config.data_parallel_backend != "ray"
        and parallel_config.nnodes_within_dp == 1
    ):
        shard_start = parallel_config.get_local_gpu_index(0, dp_local_rank)
        shard_end = min(shard_start + parallel_config.world_size, len(numa_nodes))
        shard_indices: range | tuple[int, ...] = range(shard_start, shard_end)
    else:
        shard_indices = range(len(numa_nodes))

    if not shard_indices:
        return [numa_nodes[0]]
    return sorted({numa_nodes[i] for i in shard_indices})


def _get_numactl_enginecore_args(
    parallel_config, local_rank: int, dp_local_rank: int | None = None
) -> str:
    """Compute the numactl args for an EngineCore subprocess.

    `--numa-bind-cpus` is deliberately ignored here: the user provides a
    per-worker CPU list, and binding EngineCore to any of those entries
    would shrink its `cpus_allowed` below the strict-superset that the
    workers' `--physcpubind` spawns require. We fall back to
    `--cpunodebind=<shard nodes>` instead, which is always a safe
    superset. PCT auto-detection still applies when the user did not pass
    `--numa-bind-cpus` (its priority-core union across the shard nodes
    is also a safe superset by construction).
    """
    shard_nodes = _get_enginecore_numa_nodes(parallel_config, dp_local_rank)
    node_binding = ",".join(str(n) for n in shard_nodes)
    memory_policy = "membind"
    if parallel_config._numa_bind_auto:
        memory_policy = "preferred" if len(shard_nodes) == 1 else "preferred-many"
    memory_arg = f"--{memory_policy}={node_binding}"

    pct_cpus = (
        None
        if parallel_config.numa_bind_cpus is not None
        else _maybe_get_pct_cpu_binding(shard_nodes)
    )

    if pct_cpus is not None:
        cpu_binding = ",".join(str(c) for c in pct_cpus)
        return f"--physcpubind={cpu_binding} {memory_arg}"

    return f"--cpunodebind={node_binding} {memory_arg}"


def _log_numactl_show(label: str) -> bool:
    try:
        result = subprocess.run(
            ["numactl", "--show"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        logger.warning("Failed to run `numactl --show` for %s: %s", label, e)
        return False

    output = result.stdout.strip()
    if not output:
        logger.warning("`numactl --show` returned no output for %s", label)
        return False

    summary = ", ".join(line.strip() for line in output.splitlines() if line.strip())
    logger.debug("%s affinity: %s", label, summary)
    return True


def log_current_affinity_state(label: str) -> None:
    """Log the process's effective NUMA affinity state."""
    _log_numactl_show(label)


def _probe_numactl_args(numactl_args: str) -> bool:
    """Whether `numactl <args> true` succeeds in this (parent) environment."""
    try:
        result = subprocess.run(
            ["numactl", *numactl_args.split(), "true"],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _resolve_numactl_args(numactl_args: str) -> str:
    """Drop a rejected memory policy, keeping CPU binding when possible."""
    cpu_only = " ".join(
        t
        for t in numactl_args.split()
        if not t.startswith(("--membind=", "--preferred=", "--preferred-many="))
    )
    for candidate in (numactl_args, cpu_only, ""):
        if _probe_numactl_args(candidate):
            if candidate != numactl_args:
                logger.warning(
                    "numactl args %r rejected; falling back to %r.",
                    numactl_args,
                    candidate or "no binding",
                )
            return candidate
    logger.warning("numactl probes failed; starting without NUMA binding.")
    return ""


def resolve_numa_bind(
    parallel_config: "ParallelConfig",
    local_rank: int = 0,
    dp_local_rank: int | None = None,
) -> bool:
    """Resolve automatic NUMA binding (`numa_bind=None`) and return the result.

    Resolve once in the launching process; spawned children inherit the
    result through the pickled config instead of re-checking (a bound
    EngineCore would fail the unconstrained-affinity check). Callers that
    decide how to start processes must call this first: `None` can still
    become `True`.
    """
    if parallel_config.numa_bind is None:
        parallel_config.numa_bind = _can_auto_bind(
            parallel_config, local_rank, dp_local_rank
        )
        parallel_config._numa_bind_auto = parallel_config.numa_bind
        if not parallel_config.numa_bind:
            logger.info(
                "Automatic NUMA binding unavailable on this host; starting "
                "unbound. Enable debug logging for the skip reason."
            )
    return bool(parallel_config.numa_bind)


@contextmanager
def configure_subprocess(
    vllm_config: "VllmConfig",
    local_rank: int,
    dp_local_rank: int | None = None,
    process_kind: str = "worker",
):
    """Temporarily replace the multiprocessing executable with a numactl wrapper."""
    parallel_config = vllm_config.parallel_config
    if not resolve_numa_bind(parallel_config, local_rank, dp_local_rank):
        yield
        return

    if process_kind == "EngineCore":
        numactl_args = _get_numactl_enginecore_args(
            parallel_config, local_rank, dp_local_rank
        )
    elif process_kind == "worker":
        numactl_args = _get_numactl_worker_args(
            parallel_config, local_rank, dp_local_rank
        )
    else:
        raise ValueError(
            f"Unknown process_kind {process_kind!r}; expected 'worker' or 'EngineCore'."
        )

    executable, debug_str = _get_numactl_executable()
    numactl_args = _resolve_numactl_args(numactl_args)
    if not numactl_args:
        # No NUMA binding possible here; launch without the wrapper.
        if parallel_config._numa_bind_auto:
            parallel_config.numa_bind = False
            parallel_config.numa_bind_nodes = None
            parallel_config._numa_bind_auto = False
        yield
        return
    if envs.VLLM_WORKER_MULTIPROC_METHOD == "spawn":
        logger.info(
            "Launching %s subprocess (local_rank=%s, dp_local_rank=%s) with numactl %s",
            process_kind,
            local_rank,
            dp_local_rank,
            numactl_args,
        )
    python_executable = os.fsdecode(multiprocessing.spawn.get_executable())
    with (
        _set_numa_wrapper_env(numactl_args, python_executable),
        _mp_set_executable(executable, debug_str),
    ):
        yield


def _get_numactl_executable() -> tuple[str, str]:
    """Return the fixed wrapper executable used to launch numactl."""
    from shutil import which

    if which("numactl") is None:
        raise RuntimeError(
            "numactl is required for NUMA binding but is not installed or "
            "not available on PATH."
        )

    script_path = Path(__file__).with_name("numa_wrapper.sh")
    return str(script_path), f"{script_path} via {_NUMACTL_ARGS_ENV}"


@contextmanager
def _set_numa_wrapper_env(numactl_args: str, python_executable: str):
    old_numactl_args = os.environ.get(_NUMACTL_ARGS_ENV)
    old_python_executable = os.environ.get(_NUMACTL_PYTHON_EXECUTABLE_ENV)
    os.environ[_NUMACTL_ARGS_ENV] = numactl_args
    os.environ[_NUMACTL_PYTHON_EXECUTABLE_ENV] = python_executable
    try:
        yield
    finally:
        if old_numactl_args is None:
            os.environ.pop(_NUMACTL_ARGS_ENV, None)
        else:
            os.environ[_NUMACTL_ARGS_ENV] = old_numactl_args

        if old_python_executable is None:
            os.environ.pop(_NUMACTL_PYTHON_EXECUTABLE_ENV, None)
        else:
            os.environ[_NUMACTL_PYTHON_EXECUTABLE_ENV] = old_python_executable


@contextmanager
def _mp_set_executable(executable: str, debug_str: str):
    start_method = envs.VLLM_WORKER_MULTIPROC_METHOD
    if start_method != "spawn":
        logger.warning(
            "NUMA binding requires spawn method but got '%s'. "
            "NUMA binding will be ineffective. "
            "Set VLLM_WORKER_MULTIPROC_METHOD=spawn to enable NUMA binding.",
            start_method,
        )
        yield
        return

    old_executable = os.fsdecode(multiprocessing.spawn.get_executable())
    multiprocessing.spawn.set_executable(executable)
    try:
        yield
    finally:
        assert os.fsdecode(multiprocessing.spawn.get_executable()) == executable, (
            "Executable was changed during NUMA binding context: "
            f"expected {executable}, got {multiprocessing.spawn.get_executable()}"
        )
        multiprocessing.spawn.set_executable(old_executable)
