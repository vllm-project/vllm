# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""File plans and load-time permutations for `EPLBConfig.initial_placement`.

A file plan is an `.npz` (no pickled objects) with, per MoE layer, the logical
expert of every physical slot; slot `p` lives on EP rank `p // S` with `S`
slots per rank, the physical numbering EPLB uses. A logical expert may hold
several slots (replicas). Keys:

    phys2log [L, world_size * S] int, layer_ids [L]: the model's MoE layers
    world_size: the EP size the plan was made for

Other arrays (e.g. a draft model's `draft_phys2log`) are ignored.
"""

from __future__ import annotations

import functools
import hashlib
import os
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from vllm.logger import init_logger

if TYPE_CHECKING:
    import torch
    from torch import nn

    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Plans shipped with vLLM, found by bare file name.
PLANS_DIR = os.path.join(os.path.dirname(__file__), "plans")


def resolve(path: str, search_dirs: Sequence[str] = (PLANS_DIR,)) -> str:
    """`path` if it exists, else the plan of that bare file name in
    `search_dirs`."""
    if not os.path.exists(path) and os.path.basename(path) == path:
        for d in search_dirs:
            shipped = os.path.join(d, path)
            if os.path.exists(shipped):
                return shipped
    return path


def check_row(row: np.ndarray, num_logical: int, world: int, what: str) -> np.ndarray:
    """One layer's phys2log: integers, `world * S` slots with
    `S >= num_logical / world`, every logical expert present."""
    row = np.asarray(row)
    if row.ndim != 1 or not np.issubdtype(row.dtype, np.integer):
        raise ValueError(
            f"expert plan {what}: expected a 1-D integer phys2log, "
            f"got {row.dtype}{row.shape}"
        )
    if len(row) % world or len(row) < num_logical:
        raise ValueError(
            f"expert plan {what}: {len(row)} slots is not world {world} x S "
            f"with S >= {num_logical}/{world}"
        )
    if row.min() < 0 or row.max() >= num_logical:
        raise ValueError(f"expert plan {what}: ids outside 0..{num_logical - 1}")
    if np.bincount(row, minlength=num_logical).min() < 1:
        raise ValueError(f"expert plan {what}: a logical expert has no slot")
    return row.astype(np.int64)


@dataclass
class InitialPlacement:
    """Original checkpoint expert IDs in usable slot order for each MoE layer."""

    layers: dict[int, np.ndarray]
    world: int
    path: str = ""
    sha: str = ""

    @classmethod
    def from_file(cls, path: str) -> InitialPlacement:
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        with np.load(path, allow_pickle=False) as z:
            for key in ("phys2log", "layer_ids", "world_size"):
                if key not in z:
                    raise ValueError(f"expert plan {path}: no {key!r} array")
            world = int(z["world_size"])
            p2l, ids = z["phys2log"], z["layer_ids"]
            if (
                p2l.ndim != 2
                or ids.shape != (p2l.shape[0],)
                or len(set(ids.tolist())) != len(ids)
            ):
                raise ValueError(
                    f"expert plan {path}: bad phys2log {p2l.shape} / "
                    f"layer_ids {ids.shape}"
                )
            layers = {int(i): np.asarray(r) for i, r in zip(ids, p2l)}
        logger.info(
            "EPLB initial placement %s sha256=%s: world %d, %d layers",
            path,
            sha[:16],
            world,
            len(layers),
        )
        return cls(layers, world, path, sha)

    def _check_world(self, world: int) -> None:
        if self.world != world:
            raise ValueError(
                f"expert plan {self.path}: made for EP size {self.world}, "
                f"running EP size {world}"
            )

    def num_redundant_experts(self, num_logical: int, world: int) -> int:
        """The redundant expert count the plan's slots make
        (`world * S - num_logical`), after checking every layer."""
        self._check_world(world)
        slots = {
            len(check_row(r, num_logical, world, f"{self.path} layer {i}"))
            for i, r in self.layers.items()
        }
        if len(slots) != 1:
            raise ValueError(
                f"expert plan {self.path}: layers differ in slot count {sorted(slots)}"
            )
        return slots.pop() - num_logical

    def row(
        self, layer_id: int, num_logical: int, num_physical: int, world: int
    ) -> np.ndarray:
        """The phys2log of one layer. A plan that does not fit the running
        model (EP size, slot count, expert count, a missing layer) raises."""
        what = f"{self.path} layer {layer_id}"
        self._check_world(world)
        if layer_id not in self.layers:
            raise ValueError(f"expert plan {what}: missing")
        row = check_row(self.layers[layer_id], num_logical, world, what)
        if len(row) != num_physical:
            raise ValueError(
                f"expert plan {what}: {len(row)} slots, but the model has "
                f"{num_physical} physical experts; set num_redundant_experts to "
                f"{len(row) - num_logical}"
            )
        return row


@functools.cache
def load(path: str) -> InitialPlacement:
    return InitialPlacement.from_file(path)


def linear_rank_capacities(
    num_experts: int, ep_size: int, *, padded: bool = False
) -> tuple[int, ...]:
    """Count usable slots in each rank's contiguous expert shard."""
    base, extra = divmod(num_experts, ep_size)
    if padded and extra:
        width = base + 1
        return tuple(
            min(width, max(num_experts - r * width, 0)) for r in range(ep_size)
        )
    return tuple(base + (r < extra) for r in range(ep_size))


@dataclass
class ExpertLayout:
    """Routed slots and checkpoint names. The first prefix is the normalized name."""

    owner: nn.Module
    layer_ids: list[int]
    rank_capacities: tuple[int, ...]
    raw_prefixes: tuple[str, ...]
    num_expert_groups: int = 1

    @property
    def num_routed_experts(self) -> int:
        return sum(self.rank_capacities)


@dataclass
class EpWeightPlan:
    """Apply a bijective placement to gate rows and expert weights together."""

    rank_capacities: tuple[int, ...]
    raw_prefixes: tuple[str, ...]
    new_to_old: dict[int, torch.Tensor]
    old_to_new: dict[int, torch.Tensor]

    @classmethod
    def from_placement(
        cls, placement: InitialPlacement, layout: ExpertLayout
    ) -> EpWeightPlan:
        import torch

        placement._check_world(len(layout.rank_capacities))
        expected = np.arange(layout.num_routed_experts)
        new_to_old = {}
        for lid in layout.layer_ids:
            row = placement.layers.get(lid)
            if row is None:
                raise ValueError(f"Layer {lid} missing from initial placement")
            if not np.issubdtype(row.dtype, np.integer) or not np.array_equal(
                np.sort(row), expected
            ):
                raise ValueError(
                    f"Layer {lid} requires a permutation of routed experts"
                )
            new_to_old[lid] = torch.as_tensor(row, dtype=torch.long)
        old_to_new = {lid: row.argsort() for lid, row in new_to_old.items()}
        return cls(
            layout.rank_capacities,
            layout.raw_prefixes,
            new_to_old,
            old_to_new,
        )

    def local_expert_ids(self, ep_rank: int) -> dict[str, set[int]]:
        caps = self.rank_capacities
        start = sum(caps[:ep_rank])
        stop = start + caps[ep_rank]
        return {
            prefix.format(layer): set(order[start:stop].tolist())
            for layer, order in self.new_to_old.items()
            for prefix in self.raw_prefixes
        }

    def permute_moe_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Rename experts and gather the routed rows of each gate and bias."""
        layers = {self.raw_prefixes[0].format(i): i for i in self.new_to_old}
        for name, weight in weights:
            prefix, sep, tail = name.partition(".experts.")
            if sep and prefix in layers:
                expert, _, suffix = tail.partition(".")
                if not expert.isdecimal() or not suffix:
                    raise ValueError(
                        f"Expected an individual expert tensor, got {name}"
                    )
                new_id = int(self.old_to_new[layers[prefix]][int(expert)])
                name = f"{prefix}.experts.{new_id}.{suffix}"
            elif ".gate." in name:
                prefix, attr = name.rsplit(".gate.", 1)
                if prefix in layers and attr in (
                    "weight",
                    "bias",
                    "e_score_correction_bias",
                    "bias_vl",
                ):
                    order = self.new_to_old[layers[prefix]].to(weight.device)
                    routed = weight.index_select(0, order)
                    if len(weight) == len(order):
                        weight = routed
                    else:
                        weight = weight.clone()
                        weight[: len(order)] = routed
            yield name, weight


def get_expert_layout(model: nn.Module, vllm_config: VllmConfig) -> ExpertLayout | None:
    """Resolve the target model's layout before the first expert is filtered."""
    pc = vllm_config.parallel_config
    if not pc.eplb_config.use_covariance_placement:
        return None
    ep_size = (
        pc.tensor_parallel_size
        * pc.prefill_context_parallel_size
        * pc.data_parallel_size
    )
    if ep_size <= 1:
        return None
    get_layout = getattr(model, "get_expert_layout", None)
    if get_layout is None:
        raise ValueError(
            f"{type(model).__name__} does not support covariance initial placement"
        )
    layout = get_layout(ep_size)
    if layout is None or not layout.layer_ids:
        return None
    if vllm_config.lora_config is not None:
        raise ValueError(
            "Covariance placement renumbers experts but LoRA loads original IDs."
        )
    if layout.num_expert_groups != 1:
        raise ValueError("Covariance initial placement requires a single expert group")
    return layout
