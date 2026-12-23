# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert placement plans for `EPLBConfig.initial_placement`.

A plan is an `.npz` (no pickled objects) with, per MoE layer, the logical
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
    if path == "covariance":
        raise ValueError("Covariance placement requires a model with a router layout")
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


class InitialPlacement:
    """A plan file: `layers[layer_id] = phys2log`."""

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "rb") as f:
            self.sha = hashlib.sha256(f.read()).hexdigest()
        with np.load(path, allow_pickle=False) as z:
            for key in ("phys2log", "layer_ids", "world_size"):
                if key not in z:
                    raise ValueError(f"expert plan {path}: no {key!r} array")
            self.world = int(z["world_size"])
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
            self.layers = {int(i): np.asarray(r) for i, r in zip(ids, p2l)}
        logger.info(
            "EPLB initial placement %s sha256=%s: world %d, %d layers",
            path,
            self.sha[:16],
            self.world,
            len(self.layers),
        )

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
    return InitialPlacement(path)


def linear_rank_capacities(
    num_experts: int, ep_size: int, *, padded: bool = False
) -> tuple[int, ...]:
    """Count usable slots in each rank's contiguous expert shard."""
    base, extra = divmod(num_experts, ep_size)
    if not padded or not extra:
        return tuple(base + (r < extra) for r in range(ep_size))
    width = base + 1
    return tuple(min(width, max(num_experts - r * width, 0)) for r in range(ep_size))


@dataclass
class ExpertLayout:
    """Routed slots and checkpoint names. The first prefix is the normalized name."""

    owner: nn.Module
    layer_ids: list[int]
    rank_capacities: tuple[int, ...]
    raw_prefixes: tuple[str, ...]
    num_expert_groups: int = 1
    num_resident_slots: int = 0

    @property
    def num_routed_experts(self) -> int:
        return sum(self.rank_capacities)

    def routed_weights(
        self, weights: dict[int, torch.Tensor]
    ) -> dict[int, torch.Tensor]:
        """Validate router shapes and exclude any trailing sink rows."""
        width = self.num_routed_experts
        hidden_size = None
        routed = {}
        for lid in self.layer_ids:
            gate = weights.get(lid)
            if gate is None:
                raise ValueError(f"No router weight for layer {lid}")
            if (
                gate.ndim != 2
                or gate.shape[0] < width
                or gate.shape[1] == 0
                or (hidden_size is not None and gate.shape[1] != hidden_size)
            ):
                raise ValueError(
                    f"Router weight for layer {lid}: expected a 2-D tensor with "
                    f"at least {width} rows and hidden size {hidden_size or '> 0'}, "
                    f"got shape {tuple(gate.shape)}"
                )
            hidden_size = gate.shape[1]
            routed[lid] = gate if gate.shape[0] == width else gate[:width]
        return routed


class EpWeightPlan:
    """A CPU permutation per layer, in sorted layer order."""

    resident_map: torch.Tensor | None = None
    """Physical slots in checkpoint IDs, updated in place by resident EPLB."""

    def __init__(self, table: torch.Tensor, layout: ExpertLayout, world_size: int):
        import torch

        ids = sorted(layout.layer_ids)
        size = layout.num_routed_experts
        if world_size != len(layout.rank_capacities):
            raise ValueError("Expert layout does not match EP size")
        if len(set(ids)) != len(ids) or table.shape != (len(ids), size):
            raise ValueError("Expected one row per distinct MoE layer")
        if table.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer expert IDs")
        rows = table.to(device="cpu", dtype=torch.long)
        values, inverse = rows.sort()
        if not torch.equal(values, torch.arange(size, device="cpu").expand_as(rows)):
            raise ValueError("Each layer requires a permutation of routed experts")
        self.rank_capacities = layout.rank_capacities
        self.raw_prefixes = layout.raw_prefixes
        self.new_to_old = dict(zip(ids, rows))
        self.old_to_new = dict(zip(ids, inverse))
        if layout.num_resident_slots:
            caps = self.rank_capacities
            if not ids or world_size < 2 or len(set(caps)) != 1:
                raise ValueError("Resident slots require equal primary rank capacities")
            extra, rem = divmod(layout.num_resident_slots, world_size)
            if rem or not 0 < extra <= caps[0]:
                raise ValueError(
                    "Resident slots must divide evenly and fit the primaries"
                )
            self.rank_capacities = tuple(c + extra for c in caps)
            # A reload must filter and write the slots of the committed placement.
            previous = getattr(layout.owner, "ep_weight_plan", None)
            if previous is not None:
                if (
                    previous.resident_map is None
                    or previous.rank_capacities != self.rank_capacities
                    or previous.new_to_old.keys() != self.new_to_old.keys()
                    or previous.new_to_old[ids[0]].numel() != size
                ):
                    raise ValueError("Cannot reload a different resident layout")
                self.resident_map = previous.resident_map
            else:
                primary = rows.reshape(len(ids), world_size, caps[0])
                spare = primary[:, :, :extra].roll(-1, 1)
                self.resident_map = torch.cat((primary, spare), dim=2).flatten(1)

    def by_prefix(self, *, inverse: bool = False) -> dict[str, torch.Tensor]:
        orders = self.old_to_new if inverse else self.new_to_old
        return {self.raw_prefixes[0].format(i): row for i, row in orders.items()}

    def local_expert_ids(self, ep_rank: int) -> dict[str, set[int]]:
        caps = self.rank_capacities
        start = sum(caps[:ep_rank])
        stop = start + caps[ep_rank]
        orders = (
            self.new_to_old.items()
            if self.resident_map is None
            else zip(self.new_to_old, self.resident_map)
        )
        return {
            prefix.format(layer): set(order[start:stop].tolist())
            for layer, order in orders
            for prefix in self.raw_prefixes
        }

    def permute_moe_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Rename experts and gather the routed rows of each gate and bias."""
        gate_attrs = ("weight", "bias", "e_score_correction_bias", "bias_vl")
        gates = self.by_prefix()
        experts = self.by_prefix(inverse=True)
        for name, weight in weights:
            prefix, sep, tail = name.partition(".experts.")
            if sep and prefix in experts:
                expert, _, suffix = tail.partition(".")
                if not expert.isdecimal() or not suffix:
                    raise ValueError(f"Expected a numbered expert tensor, got {name}")
                new_id = int(experts[prefix][int(expert)])
                name = f"{prefix}.experts.{new_id}.{suffix}"
            elif ".gate." in name:
                prefix, attr = name.rsplit(".gate.", 1)
                if prefix in gates and attr in gate_attrs:
                    order = gates[prefix].to(weight.device)
                    routed = weight.index_select(0, order)
                    if len(weight) == len(order):
                        weight = routed
                    else:
                        weight = weight.clone()
                        weight[: len(order)] = routed
            yield name, weight


def verify_covariance_config(config: VllmConfig) -> None:
    """Validate the loader and target-only outputs for static and online EP."""
    from vllm.model_executor.model_loader import (
        DefaultModelLoader,
        get_model_loader_cls,
    )

    if config.aux_output_config.enable_return_routed_experts and (
        config.model_config is None or config.model_config.runner_type != "draft"
    ):
        raise ValueError(
            "--enable-return-routed-experts is incompatible with covariance "
            "initial placement because it renumbers experts."
        )
    load = config.load_config
    if load.load_format in ("pt", "npcache") or not issubclass(
        get_model_loader_cls(load), DefaultModelLoader
    ):
        raise ValueError(
            "Covariance initial placement requires a safetensors checkpoint "
            f"with the default loader, got {load.load_format!r}."
        )


def get_expert_layout(model: nn.Module, vllm_config: VllmConfig) -> ExpertLayout | None:
    """Resolve the target model's layout before the first expert is filtered."""
    pc = vllm_config.parallel_config
    if not pc.eplb_config.use_covariance_placement or vllm_config.is_mm_encoder_only:
        return None
    tp = pc.tensor_parallel_size
    ep_size = tp * pc.prefill_context_parallel_size * pc.data_parallel_size
    if ep_size <= 1:
        return None
    get_layout = getattr(model, "get_expert_layout", None)
    if get_layout is None:
        raise ValueError(f"No covariance layout for {type(model).__name__}")
    layout = get_layout(ep_size)
    if pc.eplb_config.use_resident_placement and (
        layout is None
        or not layout.layer_ids
        or layout.num_resident_slots != pc.eplb_config.num_redundant_experts
        or vllm_config.speculative_config is not None
    ):
        raise ValueError("Resident EPLB requires a supported target without a draft")
    if layout is None or not layout.layer_ids:
        return None
    if vllm_config.lora_config is not None:
        raise ValueError("LoRA requires the original expert IDs")
    if layout.num_expert_groups != 1:
        raise ValueError("Covariance initial placement requires a single expert group")
    return layout
