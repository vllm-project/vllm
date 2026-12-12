# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
from enum import IntEnum
from pathlib import Path

import torch

_LOADED = False


class CpuMoEBackend(IntEnum):
    CPU_FUSED_BF16 = 0
    SGL_MXFP4 = 1
    SGL_FP8_W8A16 = 2
    SGL_INT8_W8A8 = 3
    SGL_INT4_W4A8 = 4


def _host_has_avx512_bf16_vnni() -> bool:
    if not bool(getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()):
        return False
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                required = {
                    "avx512f",
                    "avx512vl",
                    "avx512bw",
                    "avx512dq",
                    "avx512_bf16",
                    "avx512_vnni",
                }
                return required.issubset(flags)
        return False
    except OSError:
        return False


def ensure_cpu_moe_loaded() -> bool:
    global _LOADED
    if _LOADED:
        return True
    vllm_dir = Path(__file__).resolve().parents[3]
    candidates: list[str] = []
    if _host_has_avx512_bf16_vnni():
        candidates.append("lib_C_cpu_moe_avx512.so")
    candidates.extend(["lib_C_cpu_moe_avx2.so", "lib_C_cpu_moe_generic.so"])

    for name in candidates:
        so_path = vllm_dir / name
        if so_path.exists():
            torch.ops.load_library(str(so_path))
            _LOADED = True
            return True
    return False


def discover_physical_cores_for_rank(
    local_rank: int = 0,
    local_world_size: int = 1,
) -> list[int]:
    """Intersect cgroup/affinity mask with unique physical cores, sharded across
    local ranks and leaving 1 physical core for EngineCore/GPU dispatch."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except AttributeError:
        allowed = list(range(os.cpu_count() or 1))

    seen_phys: set[tuple[int, int]] = set()
    phys_cpus: list[int] = []
    sys_cpu = Path("/sys/devices/system/cpu")
    for cpu in allowed:
        topo = sys_cpu / f"cpu{cpu}" / "topology"
        try:
            pkg = int((topo / "physical_package_id").read_text().strip())
            core = int((topo / "core_id").read_text().strip())
            key = (pkg, core)
        except OSError:
            key = (0, cpu)
        if key not in seen_phys:
            seen_phys.add(key)
            phys_cpus.append(cpu)

    if not phys_cpus:
        phys_cpus = allowed
    per_rank = max(1, len(phys_cpus) // max(1, local_world_size))
    start = min(local_rank * per_rank, len(phys_cpus) - 1)
    rank_slice = phys_cpus[start : start + per_rank]
    # Reserve 1 core for GPU kernel launch thread when >= 4 physical cores exist
    return rank_slice[:-1] if len(rank_slice) >= 4 else rank_slice


def auto_configure_worker(local_rank: int = 0, local_world_size: int = 1) -> list[int]:
    ensure_cpu_moe_loaded()
    cores = discover_physical_cores_for_rank(local_rank, local_world_size)
    torch.ops._C_cpu_moe.configure_worker(len(cores), cores)
    return cores
