# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Die-local routed-expert streams for the SM107 MegaMoE.

Rubin (VR200) is two dies, each with its own HBM. Default allocations interleave the
dies every 4 KiB, so a die-oblivious kernel pulls about half of every weight byte over
the die-to-die link: a full-chip read streams at ~13.9 TB/s against ~17.1 TB/s when
every SM reads its own die (measured on VR200). At C512 decode the MegaMoE is a pure
weight stream (every local expert is touched by ~15 routes), so this ceiling is its
runtime.

Policy (automatic, shape and device dispatch): on 2-die devices with a trusted SM ->
die map, decode servers whose MegaMoE runs the phase-interleaved inference schedule
(or the GenPhase decode scheduler) compile die-local expert streams and home each
layer's local experts ``[0, E/2)`` on die 0 and ``[E/2, E)`` on die 1
(:func:`place_experts`). Same bytes, shapes and strides, same tiles and accumulation
order: bitwise-identical outputs. P/D prefill workers keep the stock schedule (expert
DWDP homes its halves per die, so it streams die-locally on prefill too).

Capability fallback (with a warning, never silent): single-die devices, no die
topology registered, no trusted die map, or a die map that streaming contradicts ->
die-oblivious; a layer whose placement cannot be verified keeps its default
allocation (the die-local schedule is still exact on it).

The die topology (which die runs an SM, die-homed allocations, placement probes) is
registered by the model that selects this backend (:func:`register_die_topology`; the
Kimi K3 model registers its ``specialized_decode.cutedsl.common.dies``), so this
generic package does not import model code.
"""

from __future__ import annotations

import functools
import hashlib
from typing import Any

import torch

from vllm.logger import init_logger

from .weights import RubinMoeWeights

logger = init_logger(__name__)

# Chunks verified per placed tensor, measurement passes, chunks allowed unclear after
# them.
PLACE_SAMPLES, PLACE_PASSES, PLACE_UNCLEAR = 8, 5, 1

# The registered die topology: an object with the API of Kimi K3's
# ``specialized_decode.cutedsl.common.dies`` (``CHUNK``, ``domain_count``,
# ``sm_domains``, ``stream_check``, ``localized_empty``, ``chunk_homes`` and
# ``_prop(device, die)``, the die-homed allocation property).
_TOPOLOGY: Any = None


def register_die_topology(topology: Any) -> None:
    """Register the die topology provider (idempotent; the last one wins). Clears
    the cached per-device masks."""
    global _TOPOLOGY
    if topology is not _TOPOLOGY:
        _TOPOLOGY = topology
        die_sm_mask32.cache_clear()
        _AGREED.clear()


def die_topology() -> Any:
    """The registered die topology, or None."""
    return _TOPOLOGY


def _dies() -> Any:
    if _TOPOLOGY is None:
        raise RuntimeError("SM107 MegaMoE: no die topology registered.")
    return _TOPOLOGY


@functools.cache
def die_sm_mask32(device: int) -> tuple[int, ...] | None:
    """The die-1 SM bit mask (32-bit words, bit ``s``: SM ``s`` on die 1) of
    ``device``, or None when die-local streaming is not available there."""
    dies = _TOPOLOGY
    if dies is None:
        logger.warning_once(
            "SM107 MegaMoE: no die topology registered; die-oblivious routed experts."
        )
        return None
    if dies.domain_count(device) < 2:
        return None
    try:
        table = tuple(dies.sm_domains(device))
    except RuntimeError as exc:
        logger.warning(
            "SM107 MegaMoE: no trusted SM -> die map on GPU %d (%s); die-oblivious "
            "routed experts.",
            device,
            exc,
        )
        return None
    wrong = dies.stream_check(device)
    if wrong:
        logger.warning(
            "SM107 MegaMoE: die map and streaming disagree on SMs %s of GPU %d; "
            "die-oblivious routed experts.",
            wrong,
            device,
        )
        return None
    words = [0] * (-(-len(table) // 32))
    for sm, die in enumerate(table):
        if die == 1:
            words[sm // 32] |= 1 << (sm % 32)
    return tuple(words)


def current_die_sm_mask32() -> tuple[int, ...] | None:
    """``die_sm_mask32`` of the current CUDA device (None without CUDA)."""
    if not torch.cuda.is_available():
        return None
    return die_sm_mask32(torch.accelerator.current_device_index())


def _mask_digest(mask: tuple[int, ...] | None) -> str:
    if mask is None:
        return "none"
    return hashlib.sha1(",".join(map(str, mask)).encode()).hexdigest()[:10]


def _ep_group():
    """The EP group coordinator, or None (no distributed state: tests, tools)."""
    try:
        from vllm.distributed.parallel_state import get_ep_group

        return get_ep_group()
    except (AssertionError, ImportError, RuntimeError):
        return None


def _gather_flags(group, flag: int) -> list[int]:
    """Every EP rank's ``flag`` (index = rank in ``group``, the EP group coordinator).
    Collective over the group's CPU group (the device group when there is none)."""
    flags = torch.zeros(group.world_size, dtype=torch.int64)
    flags[group.rank_in_group] = int(flag)
    cpu_group = getattr(group, "cpu_group", None)
    if cpu_group is not None and cpu_group.size() > 1:
        torch.distributed.all_reduce(flags, group=cpu_group)
        return [int(f) for f in flags.tolist()]
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    device = getattr(group, "device", None) or torch.device(
        "cuda", torch.accelerator.current_device_index()
    )
    flags = flags.to(device)
    torch.distributed.all_reduce(flags, group=group.device_group)
    with gpu_sync_allowed():
        return [int(f) for f in flags.cpu().tolist()]


def agree_die_mask(
    local: tuple[int, ...] | None, flags: list[int] | None
) -> tuple[int, ...] | None:
    """The die mask this rank compiles: its own (``local``) only when every EP rank
    has a trusted die map (``flags``: 1 per rank that has one; None = no EP group,
    the local decision stands), else None. The mask's presence picks the kernel
    variant and the symmetric-arena layout, which must be identical on every rank;
    the mask value itself may differ per GPU (floorsweeping) and only keys the
    per-GPU compile cache."""
    if flags is None:
        return local
    return local if all(flags) else None


_AGREED: dict[int, tuple[int, ...] | None] = {}


def ep_agreed_die_sm_mask32() -> tuple[int, ...] | None:
    """``current_die_sm_mask32`` agreed over the EP group: die-local only when every
    EP rank's probe found a trusted SM -> die map (one rank's probe miss turns the
    die split off on every rank instead of building a different kernel layout on
    that rank, which fails ``SymmetricArena.verify_layout`` on all ranks).
    Collective on its first call per process (every rank reaches it at the same
    layer: the call's conditions are server config); cached after. Without an EP
    group of more than one rank the local decision stands (no collective, no
    cache). Each rank logs its probe result and the agreed decision."""
    group = _ep_group()
    if group is None or group.world_size <= 1:
        return current_die_sm_mask32()
    key = torch.accelerator.current_device_index() if torch.cuda.is_available() else -1
    if key in _AGREED:
        return _AGREED[key]
    local = current_die_sm_mask32()
    flags = _gather_flags(group, int(local is not None))
    agreed = agree_die_mask(local, flags)
    ones = sum(bin(w).count("1") for w in local) if local is not None else -1
    logger.info(
        "SM107 MegaMoE die map: EP rank %d GPU %d local %s (die-1 SMs %d, mask %s); "
        "EP ranks with a trusted map %s; die split %s.",
        group.rank_in_group,
        key,
        "trusted" if local is not None else "none",
        ones,
        _mask_digest(local),
        flags,
        "on" if agreed is not None else "off",
    )
    if local is not None and agreed is None:
        missing = [r for r, f in enumerate(flags) if not f]
        logger.warning(
            "SM107 MegaMoE: EP ranks %s have no trusted SM -> die map; die-oblivious "
            "routed experts on every rank (one kernel layout per EP group).",
            missing,
        )
    _AGREED[key] = agreed
    return agreed


def expert_split(num_local_experts: int) -> int:
    """Local experts ``[0, split)`` are homed on die 0, the rest on die 1 (the
    scheduler's ``die_expert_split``)."""
    return num_local_experts // 2


def chunk_domains(nbytes: int, split_byte: int, chunk: int | None = None) -> list[int]:
    """Home die of each ``chunk`` (default: the topology's 2 MiB) of an ``nbytes``
    tensor whose bytes below ``split_byte`` belong to die 0 (a straddling chunk
    goes to its majority)."""
    chunk = _dies().CHUNK if chunk is None else chunk
    chunks = -(-nbytes // chunk)
    return [0 if k * chunk + chunk // 2 <= split_byte else 1 for k in range(chunks)]


def _place(storage: torch.Tensor, split: int) -> torch.Tensor | None:
    """A copy of the contiguous expert-major ``storage`` (E, ...) homed per expert
    half, verified by measurement; None when the homes cannot be confirmed."""
    dies = _dies()
    experts = storage.shape[0]
    nbytes = storage.numel() * storage.element_size()
    split_byte = nbytes // experts * split
    domains = chunk_domains(nbytes, split_byte)
    raw = None
    for _ in range(2):
        try:
            raw = dies.localized_empty(nbytes, domains, storage.device)
            break
        except RuntimeError as e:
            if "OUT_OF_MEMORY" not in str(e):
                raise
            # Driver allocations cannot use memory torch's caching allocator
            # holds (e.g. the checkpoint layouts of layers placed before).
            torch.accelerator.empty_cache()
    if raw is None:
        logger.warning(
            "SM107 MegaMoE: no device memory for a die-localized copy of %d bytes; "
            "default allocation kept for this tensor.",
            nbytes,
        )
        return None
    copy = raw.view(storage.dtype).view(storage.shape)
    copy.copy_(storage)
    chunks = len(domains)
    sample = tuple(sorted({chunks * i // PLACE_SAMPLES for i in range(PLACE_SAMPLES)}))
    wrong, sms = sample, 4
    for attempt in range(PLACE_PASSES):
        homes = dies.chunk_homes(copy, wrong, sms)
        wrong = tuple(c for c, home in zip(wrong, homes) if home != domains[c])
        if not wrong:
            break
        sms = 8 if attempt < 2 else 16
    if len(wrong) > PLACE_UNCLEAR:
        logger.warning(
            "SM107 MegaMoE: die-localized expert chunks %s of %s not homed as "
            "requested; default allocation kept for this tensor.",
            wrong,
            sample,
        )
        return None
    return copy


def place_halves(t: torch.Tensor) -> torch.Tensor:
    """A copy of the contiguous ``t`` with its first half of bytes homed on die 0 and
    the second on die 1 (the fused shared expert's FC1 feature halves, claimed per
    die by the GenPhase decode scheduler); ``t`` itself when the homes cannot be
    confirmed."""
    if not t.is_contiguous() or t.numel() % 2:
        raise ValueError("place_halves needs a contiguous tensor of even size.")
    placed = _place(t.view(2, -1), 1)
    return t if placed is None else placed.view(t.shape)


def place_experts(weights: RubinMoeWeights) -> RubinMoeWeights:
    """``weights`` with every expert-major tensor (FC1/FC2 codes and scales) homed
    per die half (:func:`expert_split`); per-expert scalars stay where they are. The
    caller drops the originals and empties the allocator cache."""
    fc1_codes = weights.fc1[0].permute(0, 2, 1)  # K-major physical (E, N, K/2)
    fc2_codes = weights.fc2[0].permute(0, 2, 1)
    tensors = (fc1_codes, weights.fc1[1], fc2_codes, weights.fc2[1])
    for t in tensors:
        if not t.is_contiguous():
            raise AssertionError(
                f"SM107 MegaMoE: expert tensor not contiguous {tuple(t.shape)} "
                f"{tuple(t.stride())}"
            )
    split = expert_split(fc1_codes.shape[0])
    placed = [_place(t, split) for t in tensors]
    placed = [p if p is not None else t for p, t in zip(placed, tensors)]
    return weights._replace(
        fc1=(placed[0].permute(0, 2, 1), placed[1]),
        fc2=(placed[2].permute(0, 2, 1), placed[3]),
    )
