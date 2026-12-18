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

import functools
import hashlib
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ParallelConfig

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


def layer_row(
    parallel_config: "ParallelConfig",
    prefix: str,
    num_logical: int,
    num_physical: int,
    ep_size: int,
) -> np.ndarray | None:
    """The phys2log of the MoE layer at `prefix`, None without a plan."""
    plan = parallel_config.eplb_config.initial_placement
    if not parallel_config.enable_eplb or not plan:
        return None
    # Lazy: this module is imported by vllm.config.
    from vllm.model_executor.models.utils import extract_layer_index

    return load(resolve(plan)).row(
        extract_layer_index(prefix), num_logical, num_physical, ep_size
    )
