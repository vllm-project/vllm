# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert replicas of the Muse Spark ROCm MoE (`--expert-replica-config`).

With expert parallelism every rank waits at the MoE reduction for the rank
whose experts cost the most in the step. Each rank here also holds copies of
`R` other ranks' experts per MoE layer: the hot experts of an expert load
profile (`plan_layer`), or with the "ring1" placement every expert of the next
rank (`plan_ring1`, `R` = experts per rank). The copies and the rank's own
experts share one `[local + R]` storage per expert tensor: the parameters are
views of its first rows, the copies its last `R` rows in slot order.

* Decode: in a decode-size call an expert's cost is reading its weights, once
  per block of its routes, so a rank's cost follows the number of distinct
  experts its routes select, which varies from step to step. Splitting an
  expert's routes between two holders makes both read its weights; a copy
  helps only when the expert moves whole. In every compact-expert call
  (`ops/compact_moe.py`) the routing kernel computes from the step's routes,
  identically in every program of every rank, which replicated experts move to
  their copy. With "ring1", ranks hand their highest-indexed used experts to
  the rank below when that brings every rank within two experts' cost of the
  mean (`ops/compact_moe._ring1_assignment`); otherwise the step stays on the
  owners.
* Prefill (hot placement): on token-sharded steps of at least
  `PREFILL_SPLIT_MIN_TOKENS` tokens that take the pre-quantized native-routes
  experts, an expert's cost follows its route count, and each replicated
  expert's routes are split between owner and copy (`ops/prefill_replicas.py`).

Every route is computed exactly once, by one rank, with the expert's own
weights; only the rank whose partial sum carries it changes. Other calls run on
the owners. The owners' placement stays linear, so weight loading and every
other expert path are unchanged.
"""

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger

from .ops.compact_moe import (
    REPLICA_MAX_RANKS,
    ReplicaTable,
    replica_table,
    ring1_supports,
)
from .ops.prefill_replicas import SplitTable, split_table

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator

    from .model import MuseSparkForCausalLM

logger = init_logger(__name__)

# The expert tensors of one layer: w13, w2, w13 scales, w2 scales.
ExpertTensors = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

# Smallest token-sharded step whose routes are split over the copies.
PREFILL_SPLIT_MIN_TOKENS = 8192


@dataclass(frozen=True)
class ExpertReplicaPlan:
    replicas: int
    # [num_hidden_layers, num_experts] float64 expert loads (None for ring1).
    profile: np.ndarray | None
    # Every rank holds all of the next rank's experts (`replicas` = local).
    ring1: bool = False

    @classmethod
    def from_vllm_config(cls, vllm_config: "VllmConfig") -> "ExpertReplicaPlan | None":
        """`parallel_config.expert_replica_config`, validated against the model
        and the deployment; None when replicas are off."""
        config = vllm_config.parallel_config.expert_replica_config
        if not config.enabled:
            return None
        parallel = vllm_config.parallel_config
        if parallel.data_parallel_size != 1:
            # Every rank's assignment must see the same routes: tensor-parallel
            # ranks of one data-parallel group.
            raise ValueError(
                "Muse Spark expert replicas need data_parallel_size 1, got "
                f"{parallel.data_parallel_size}."
            )
        world = parallel.tensor_parallel_size
        if not 2 <= world <= REPLICA_MAX_RANKS:
            raise ValueError(
                f"Muse Spark expert replicas need 2 to {REPLICA_MAX_RANKS} "
                f"expert-parallel ranks, got {world}."
            )
        ring1 = config.placement == "ring1"
        # Monokernel steps keep the owners; the copies serve the layer-wise
        # calls of the steps it does not take. "ring1" is the placement a
        # monokernel EP ring can share; hot replicas beside the monokernel are
        # not supported.
        if vllm_config.kernel_config.monokernel and not ring1:
            raise ValueError(
                "Muse Spark hot-expert replicas cannot be combined with "
                '--monokernel; use the "ring1" placement.'
            )
        if parallel.use_ubatching:
            # Each layer's copies keep one per-step expert index.
            raise ValueError(
                "Muse Spark expert replicas cannot be combined with micro-batching "
                "(DBO)."
            )
        text_config = vllm_config.model_config.hf_text_config
        num_layers = text_config.num_hidden_layers
        num_experts = text_config.num_local_experts
        if num_experts % world:
            raise ValueError(
                f"Muse Spark expert replicas need the {num_experts} experts to "
                f"divide over the {world} expert-parallel ranks."
            )
        if ring1:
            if not ring1_supports(num_experts, world):
                raise ValueError(
                    f'Muse Spark expert replicas "ring1" need a power-of-two count '
                    f"of 8 to 128 experts per rank, got {num_experts} over {world}."
                )
            return cls(num_experts // world, None, ring1=True)
        if config.num_replicas > num_experts // world:
            raise ValueError(
                f"expert_replica_config.num_replicas={config.num_replicas} exceeds "
                f"the {num_experts // world} experts each rank owns."
            )
        path = config.load_profile
        try:
            profile = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as err:
            raise ValueError(f"cannot read the expert load profile {path!r}") from err
        if not isinstance(profile, np.ndarray):
            raise ValueError(f"The expert load profile {path!r} is not a .npy array.")
        if profile.shape != (num_layers, num_experts):
            raise ValueError(
                f"The expert load profile has shape {profile.shape}; expected "
                f"({num_layers}, {num_experts}) (layers, experts)."
            )
        profile = profile.astype(np.float64)
        if not np.isfinite(profile).all() or (profile < 0).any():
            raise ValueError("The expert load profile must be finite and non-negative.")
        if not profile.any():
            raise ValueError("The expert load profile selects no expert.")
        return cls(config.num_replicas, profile)


@dataclass
class LayerExpertReplicas:
    # The `[local + R]`-expert storages.
    storages: ExpertTensors
    # Decode: the compact experts' replica table, and the step's `[E]` local
    # index (the rank's own experts at rest; each call rewrites the replicated
    # experts' entries).
    table: ReplicaTable
    step_index: torch.Tensor
    # Prefill (hot placement; None for ring1): the split's entries, and the
    # `[E + world * R + 1]` 0/1 mask over physical ids (AITER's EP convention)
    # with the matching `[E + world * R]` local index (-1: another rank's).
    split: SplitTable | None
    mask: torch.Tensor | None
    local_index: torch.Tensor | None
    # The copies are all of rank r + 1's experts in its slot order.
    ring1: bool = False


def plan_layer(
    load: np.ndarray, world: int, replicas: int
) -> list[tuple[int, int, int]]:
    """`(expert, copy rank, copy slot)` for the `world * replicas` most loaded
    experts, hottest first: each is copied to the non-owner rank with a free slot
    and the least expected load (owned load plus half of each copy placed
    there). Linear placement (rank r owns experts `[r E/P, (r + 1) E/P)`)."""
    per = load.shape[0] // world
    rank_load = load.reshape(world, per).sum(1).astype(np.float64)
    free = [replicas] * world
    plan = []
    for e in np.argsort(-load, kind="stable")[: world * replicas]:
        if load[e] <= 0:
            break
        owner = int(e) // per
        cand = [r for r in range(world) if r != owner and free[r] > 0]
        if not cand:
            continue
        r = min(cand, key=lambda x: rank_load[x])
        plan.append((int(e), r, replicas - free[r]))
        free[r] -= 1
        rank_load[r] += load[e] / 2
        rank_load[owner] -= load[e] / 2
    return plan


def plan_ring1(num_experts: int, world: int) -> list[tuple[int, int, int]]:
    """The "ring1" placement as `plan_layer` entries, in expert order: every
    expert is copied to its owner's lower ring neighbour, at its own slot."""
    local = num_experts // world
    return [(e, (e // local - 1) % world, e % local) for e in range(num_experts)]


def layer_table(
    plan: list[tuple[int, int, int]],
    rank: int,
    world: int,
    num_experts: int,
    replicas: int,
    device: torch.device,
    ring1: bool = False,
) -> ReplicaTable:
    local = num_experts // world
    owner = [e // local for e in range(num_experts)]
    copies = sorted((s, e) for e, c, s in plan if c == rank)
    assert [s for s, _ in copies] == list(range(len(copies)))
    slot_expert = list(range(rank * local, (rank + 1) * local)) + [e for _, e in copies]
    slot_expert += [-1] * (replicas - len(copies))
    entries = [(e, c, local + s) for e, c, s in plan]
    return replica_table(owner, entries, rank, world, slot_expert, device, ring1)


def layer_replicas(
    plan: list[tuple[int, int, int]],
    rank: int,
    world: int,
    num_experts: int,
    replicas: int,
    storages: ExpertTensors,
    ring1: bool = False,
) -> LayerExpertReplicas:
    """One layer's replica state on `rank` for `plan` and the rank's `[local +
    R]` storages."""
    device = storages[0].device
    local = num_experts // world
    for t in storages:
        assert t.shape[0] == local + replicas and t.is_contiguous()
    step_index = torch.full((num_experts,), -1, dtype=torch.int32)
    step_index[rank * local : (rank + 1) * local] = torch.arange(local)
    table = layer_table(plan, rank, world, num_experts, replicas, device, ring1)
    if ring1:
        return LayerExpertReplicas(
            storages, table, step_index.to(device), None, None, None, ring1=True
        )
    mask = torch.zeros(num_experts + world * replicas + 1, dtype=torch.int32)
    mask[rank * local : (rank + 1) * local] = 1
    mask[num_experts + rank * replicas : num_experts + (rank + 1) * replicas] = 1
    local_index = torch.where(
        mask[:-1] > 0, mask[:-1].cumsum(0, dtype=torch.int32) - 1, -1
    ).to(torch.int32)
    return LayerExpertReplicas(
        storages=storages,
        table=table,
        step_index=step_index.to(device),
        split=split_table(plan, num_experts, world, replicas, device),
        mask=mask.to(device),
        local_index=local_index.to(device),
    )


def _exchange(
    t: torch.Tensor,
    local: int,
    plan: list[tuple[int, int, int]],
    rank: int,
    world: int,
    group: "GroupCoordinator",
) -> tuple[torch.Tensor, list[int]]:
    """This rank's copies of the `[local * rows, ...]` expert tensor `t` (one
    expert's rows contiguous) as `[copies, bytes]` rows, and their slots (every
    rank calls it: one all_to_all). Uses the group's existing device
    communicator when it has one, so that a one-time copy creates no further
    communicator."""
    import torch.distributed as dist

    sends = sorted((c, s, e) for e, c, s in plan if e // local == rank)
    send_counts = [sum(1 for c, _, _ in sends if c == dst) for dst in range(world)]
    recv_slots: list[int] = []
    recv_counts = []
    for src in range(world):
        slots = sorted(s for e, c, s in plan if c == rank and e // local == src)
        recv_slots += slots
        recv_counts.append(len(slots))
    # Byte views: FP4 / E8M0 storages have no gather or scatter kernels.
    flat = t.view(torch.uint8).reshape(local, -1)
    per = flat.shape[1]
    idx = torch.tensor([e - rank * local for _, _, e in sends], device=t.device)
    send = flat[idx].contiguous() if sends else flat[:0].contiguous()
    recv = torch.empty(sum(recv_counts), per, dtype=torch.uint8, device=t.device)
    out_sizes = [n * per for n in recv_counts]
    in_sizes = [n * per for n in send_counts]
    pynccl = getattr(group.device_communicator, "pynccl_comm", None)
    if pynccl is not None and not pynccl.disabled:
        pynccl.all_to_all_single(recv.view(-1), send.view(-1), out_sizes, in_sizes)
    else:
        dist.all_to_all_single(
            recv.view(-1),
            send.view(-1),
            output_split_sizes=out_sizes,
            input_split_sizes=in_sizes,
            group=group.device_group,
        )
    return recv, recv_slots


def _replicate(
    aliases: list[list[torch.Tensor]],
    local: int,
    plan: list[tuple[int, int, int]],
    rank: int,
    world: int,
    replicas: int,
    group: "GroupCoordinator",
) -> ExpertTensors:
    """For each expert tensor (`aliases[i]`: the tensor objects that hold it,
    e.g. a parameter and the quant config's reference), one `[local + R]`-expert
    storage: the own experts' rows, then this rank's copies in slot order. Every
    alias is rebound to a view of the first `local` experts, so the previous
    storage is freed."""
    out = []
    for objs in aliases:
        t = objs[0].data
        recv, recv_slots = _exchange(t, local, plan, rank, world, group)
        flat = t.view(torch.uint8).reshape(local, -1)
        big = torch.zeros(
            (local + replicas, flat.shape[1]), dtype=torch.uint8, device=t.device
        )
        big[:local].copy_(flat)
        if recv_slots:
            big[local + torch.tensor(recv_slots, device=t.device)] = recv
        shape = list(t.shape)
        rows = shape[0] // local
        shape[0] = rows * (local + replicas)
        full = big.view(t.dtype).view(shape)
        own = full[: rows * local]
        for obj in objs:
            obj.data = own if obj.dtype == own.dtype else own.view(obj.dtype)
        full.is_shuffled = getattr(objs[0], "is_shuffled", False)
        del t, flat, recv
        out.append(full)
    w13, w2, w13_scale, w2_scale = out
    return w13, w2, w13_scale, w2_scale


def _aliases(objs: list[torch.Tensor | None]) -> list[torch.Tensor]:
    """The distinct tensor objects among `objs` that share the first one's
    storage (same data pointer and shape)."""
    first = objs[0]
    assert first is not None
    found: list[torch.Tensor] = []
    for obj in objs:
        if (
            obj is not None
            and all(obj is not f for f in found)
            and obj.data_ptr() == first.data_ptr()
            and obj.shape == first.shape
        ):
            found.append(obj)
    return found


def attach_expert_replicas(model: "MuseSparkForCausalLM") -> None:
    """Give every MoE layer of `model` that runs the native-routes decode path
    its replica copies (`moe.expert_replicas`), when replicas are configured.
    Runs after the experts are in their kernel layout and before anything else
    takes views of them."""
    plan_config = model.expert_replica_plan
    if plan_config is None:
        return
    from vllm.distributed import get_ep_group

    from .model import MuseSparkMoE

    ep = get_ep_group()
    rank, world = ep.rank_in_group, ep.world_size
    replicas = plan_config.replicas
    nbytes = 0
    layers = 0
    start = time.perf_counter()
    allocated = torch.accelerator.memory_allocated()
    for layer in model.model.layers[model.model.start_layer : model.model.end_layer]:
        moe = getattr(layer, "feed_forward", None)
        if not isinstance(moe, MuseSparkMoE) or moe.decode_moe is None:
            continue
        routed = moe.experts.routed_experts
        num_experts = moe.n_logical_experts
        local = num_experts // world
        linear = torch.full((num_experts,), -1, dtype=torch.int32)
        linear[rank * local : (rank + 1) * local] = torch.arange(local)
        if routed.moe_config.moe_parallel_config.ep_size != world:
            raise ValueError(
                "Muse Spark expert replicas need the MoE's expert-parallel group "
                "to be the EP group."
            )
        index = routed._expert_map
        if index is None or not torch.equal(index.cpu().to(torch.int32), linear):
            raise ValueError("Muse Spark expert replicas need the linear placement.")
        if plan_config.ring1:
            plan = plan_ring1(num_experts, world)
        else:
            assert plan_config.profile is not None
            plan = plan_layer(plan_config.profile[moe.layer_idx], world, replicas)
        if not plan:
            continue
        moe_kernel = routed.quant_method.moe_kernel
        assert moe_kernel is not None
        quant_config = moe_kernel.fused_experts.quant_config
        storages = _replicate(
            [
                _aliases([routed.w13_weight]),
                _aliases([routed.w2_weight]),
                _aliases(
                    [quant_config.w1_scale, getattr(routed, "w13_weight_scale", None)]
                ),
                _aliases(
                    [quant_config.w2_scale, getattr(routed, "w2_weight_scale", None)]
                ),
            ],
            local,
            plan,
            rank,
            world,
            replicas,
            ep,
        )
        nbytes += sum(t.nbytes // (local + replicas) * replicas for t in storages)
        moe.expert_replicas = layer_replicas(
            plan, rank, world, num_experts, replicas, storages, plan_config.ring1
        )
        layers += 1
    if layers == 0:
        raise ValueError(
            "Expert replicas are configured, but no MoE layer runs the Muse Spark "
            "native-routes decode MoE (ROCm gfx950, expert-parallel MXFP4 "
            "experts)."
        )
    # The own experts' previous storages must be gone: the copies are the only
    # extra memory.
    grown = torch.accelerator.memory_allocated() - allocated
    if grown > nbytes + 2**30:
        raise RuntimeError(
            f"Muse Spark expert replicas: the expert storages grew by "
            f"{grown / 2**30:.2f} GiB for {nbytes / 2**30:.2f} GiB of copies; "
            "another tensor still holds the previous expert storages."
        )
    torch.accelerator.empty_cache()
    seconds = time.perf_counter() - start
    if plan_config.ring1:
        logger.info(
            "Muse Spark expert replicas (ring1): rank %d holds rank %d's experts "
            "on %d layers (%.2f GiB, copied in %.1f s).",
            rank,
            (rank + 1) % world,
            layers,
            nbytes / 2**30,
            seconds,
        )
        return
    logger.info(
        "Muse Spark expert replicas: %d per rank on %d layers (%.2f GiB, copied in "
        "%.1f s); prefill steps of >= %d tokens split their routes over them.",
        replicas,
        layers,
        nbytes / 2**30,
        seconds,
        PREFILL_SPLIT_MIN_TOKENS,
    )
