# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/plan/execution.py
# atom/mono/plan/layout.py
# atom/mono/plan/arith.py
# atom/mono/plan/shard.py
# atom/mono/plan/build_key.py
"""Plain-Python planning of the mono kernels: the execution model (one CTA a CU,
all resident), mailbox layouts, arithmetic that runs on ints and traced values
alike, TP shards, and build keys (every build parameter, and this package's
sources, in FlyDSL's JIT cache key)."""

import enum
import functools
import hashlib
import os
from dataclasses import dataclass, fields
from pathlib import Path

# ---------------------------------------------------------------- execution model


def _grid_ctas() -> int:
    """CTAs of a launch, one a CU: 256 (MI355X, MI300X), or 128 on a 128-CU
    gfx950 (MI350P), where K2's registers and LDS leave room for one CTA a CU.
    `DSV41_MONO_CTAS` sets it where no GPU is visible (an AOT build)."""
    env = os.environ.get("DSV41_MONO_CTAS")
    if env:
        return int(env)
    try:
        import torch

        if torch.cuda.is_available():
            cus = torch.cuda.get_device_properties(0).multi_processor_count
            if cus == 128:
                return 128
    except Exception:  # noqa: BLE001
        pass
    return 256


BLOCKS = _grid_ctas()
THREADS = 512
WAVES = THREADS // 64
# An MI300X's compute units: K2's CTAs of a gfx942 TP8 build on that GPU
# (`one_cta_a_cu`), BLOCKS elsewhere
FAST_CTAS = 304
# The GPU that build is for, the one it is measured on, as
# `current_platform.get_device_name` names it. An MI325X, gfx942 with the
# same compute units, keeps the BLOCKS kernels.
FAST_DEVICE = "AMD_Instinct_MI300X"


@functools.cache
def one_cta_a_cu(tp: int) -> bool:
    """TP8 with every GPU of this process an MI300X (gfx942, FAST_CTAS
    compute units): the parts whose TP8 paths launch one CTA a CU. False
    with another GPU among them (an MI325X: a TP group that mixes the two
    keeps the 256-CTA kernels on every rank) or one the platform cannot
    name, without a GPU (a compile-only build), and under
    VLLM_BATCH_INVARIANT, which keeps the 256-CTA kernels (as
    `largestep.gate` keeps the large-step MoE off)."""
    import torch

    import vllm.envs as envs
    from vllm.platforms import current_platform
    from vllm.platforms.interface import get_assigned_physical_gpu_ids
    from vllm.platforms.rocm import get_cdna_version

    if tp != 8 or envs.VLLM_BATCH_INVARIANT or get_cdna_version() != 3:
        return False
    if not torch.accelerator.is_available():
        return False
    index = torch.accelerator.current_device_index()
    if current_platform.num_compute_units(index) != FAST_CTAS:
        return False
    # The model of every GPU the process is given (the platform's logical
    # ids), not of its own alone: the ranks of a TP group are given the same
    # GPUs, so with another model among them every rank answers False.
    assigned = get_assigned_physical_gpu_ids()
    count = current_platform.device_count() if assigned is None else len(assigned)
    try:
        names = {current_platform.get_device_name(i) for i in range(count)}
    except Exception:
        return False
    return names == {FAST_DEVICE}


def first_task(bid, base):
    """CTA `bid`'s first task of a stage placed from CTA `base` (any count of
    CTAs past 0: placements that add task counts run past the grid), then every
    BLOCKS-th."""
    return (bid - base % BLOCKS + BLOCKS) % BLOCKS


# ---------------------------------------------------------------- mailbox layouts
PAIR_BYTES = 8  # a (value, tag) pair


def pair_layout(items, align: int = PAIR_BYTES, start: int = 0) -> dict:
    """`items` (name, pairs) laid out in order: name -> (byte offset, bytes),
    each region from an `align`-byte boundary at or past `start`."""
    out, off = {}, start
    for name, pairs in items:
        off = (off + align - 1) // align * align
        out[name] = (off, pairs * PAIR_BYTES)
        off += pairs * PAIR_BYTES
    return out


# ---------------------------------------------------------------- arithmetic
def sel(pred, a, b):
    """A if pred else b: a conditional on Python values, `select` on traced
    ones (rewrapped in the traced operand's type)."""
    if isinstance(pred, bool):
        return a if pred else b
    out = pred.select(a, b)
    traced = [x for x in (a, b) if not isinstance(x, int)]
    return type(traced[0])(out) if traced else out


def imin(a, b):
    return sel(a < b, a, b)


def i32(x):
    """`x`, asserted inside the device's Int32 range when it is a Python int."""
    if isinstance(x, int):
        assert -(2**31) <= x < 2**31, x
    return x


def cdiv(a, b):
    """ceil(a / b) for a >= 0, b > 0."""
    return i32((a + b - 1) // b)


# ---------------------------------------------------------------- TP shards
class ShardError(ValueError):
    """A width the TP size does not divide, or a TP size the model refuses."""


@dataclass(frozen=True, slots=True)
class Shard:
    tp: int

    def __post_init__(self):
        if self.tp < 1:
            raise ShardError(f"TP {self.tp}")

    def split(self, full: int, what: str) -> int:
        """`full` / tp, refusing a remainder: a rank's share of `what`."""
        if full % self.tp:
            raise ShardError(f"{what} {full} is not divisible by TP {self.tp}")
        return full // self.tp


def padded(n: int, align: int) -> int:
    return cdiv(n, align) * align


# ---------------------------------------------------------------- build keys
_SCALARS = (int, float, bool, str, enum.Enum)
_ROOT = Path(__file__).resolve().parents[1]  # the mono package


@functools.cache
def source_digest(*paths: str) -> str:
    """sha256 of every `.py` file under `paths` (files or directories,
    relative to the mono package), each file's path and contents: one model's
    kernel sources, so an edit to another model's rebuilds none of these."""
    h = hashlib.sha256()
    for rel in paths:
        root = _ROOT / rel
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        if not files:
            raise FileNotFoundError(f"no kernel sources at {root}")
        for f in files:
            h.update(str(f.relative_to(_ROOT)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _is_128cu_gfx950() -> bool:
    """Whether the assigned GPU is a 128-CU gfx950 (MI350P, PCIe-only peers).

    The in-pod KFD topology can be unreadable, so probe_xgmi_peer_links()
    returns None there. This GPU has no xGMI peer links, so None is a
    finegrained default rather than the xGMI/unknown fallback."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        props = torch.cuda.get_device_properties(0)
        return props.multi_processor_count == 128 and "gfx950" in props.gcnArchName
    except Exception:  # noqa: BLE001
        return False


def _peer_memory() -> str:
    """The peer buffers' memory (`peer_memory.PeerBuffer`): "uncached" where
    the GPUs share xGMI links, "finegrained" over PCIe, where uncached peer
    stores go out a few bytes at a time and whole L2 lines written back
    (`sync.peer_flush`) do not. `DSV41_MONO_PEER_MEMORY` sets it. MI350P, the
    128-CU gfx950 (`BLOCKS == 128`), defaults to "finegrained": the xGMI probe
    reports links in its pods and uncached peer memory was slower there
    (V-Team #1286, #1288). Other cards keep the xGMI probe."""
    env = os.environ.get("DSV41_MONO_PEER_MEMORY")
    if env:
        assert env in ("uncached", "finegrained"), env
        return env
    if BLOCKS == 128:
        return "finegrained"
    try:
        from aiter.ops.flydsl.comm_collectives_host_shared import (
            probe_xgmi_peer_links,
        )

        probe = probe_xgmi_peer_links()
        if probe is False or (probe is None and _is_128cu_gfx950()):
            return "finegrained"
    except Exception:  # noqa: BLE001
        pass
    return "uncached"


PEER_MEMORY = _peer_memory()
PEER_FINE = PEER_MEMORY == "finegrained"
# CTAs of an XCD that share one L2 writeback (`sync.peer_flush_shared`), a divisor
# of the XCD_CTAS an XCD runs.
XCD_CTAS = 32
FLUSH_GROUP = 8
assert XCD_CTAS % FLUSH_GROUP == 0
# Two copies of the hand-off regions, one an I/O die (`layer.DUAL`): MI355X only
DUAL_IOD = BLOCKS >= 256


def key_tuple(key, sources: str) -> tuple:
    """`key`'s (field name, value) pairs, every value a scalar, then
    ("sources", `sources`): the model's `source_digest`, and the grid and peer
    memory, which the kernels' code depends on."""
    out = []
    for f in fields(key):
        value = getattr(key, f.name)
        if not isinstance(value, _SCALARS):
            raise TypeError(
                f"{type(key).__name__}.{f.name} = {value!r}: a build parameter must be"
                " a scalar to reach the JIT cache key"
            )
        out.append((f.name, value))
    out.append(("sources", sources))
    out += [("blocks", BLOCKS), ("peer", PEER_MEMORY)]
    return tuple(out)
