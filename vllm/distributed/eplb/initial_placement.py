# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert placement plans for `EPLBConfig.initial_placement`.

A plan is an `.npz` (no pickled objects) with, per MoE layer, the logical
expert of every physical slot; slot `p` lives on EP rank `p // S` with `S`
slots per rank, the physical numbering EPLB uses. A logical expert may hold
several slots (replicas). Keys:

    phys2log [L, world_size * S] int, layer_ids [L]: the model's MoE layers
    draft_phys2log, draft_layer_ids: the layers of a speculative draft
        model, optional
    world_size: the EP size the plan was made for (default 8)
"""

import functools
import hashlib
import os
from collections.abc import Sequence

import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)


def resolve(path: str, search_dirs: Sequence[str] = ()) -> str:
    """`path`, or the plan of that bare file name in `search_dirs`."""
    if os.path.basename(path) == path:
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
    """A plan file: `layers[prefix][layer_id] = phys2log`, `prefix` being ""
    for the model and "draft_" for its draft."""

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "rb") as f:
            self.sha = hashlib.sha256(f.read()).hexdigest()
        with np.load(path, allow_pickle=False) as z:
            self.world = int(z["world_size"]) if "world_size" in z else 8
            self.layers: dict[str, dict[int, np.ndarray]] = {}
            for pre in ("", "draft_"):
                if pre + "phys2log" not in z:
                    if not pre:
                        raise ValueError(f"expert plan {path}: no 'phys2log' array")
                    continue
                p2l, ids = z[pre + "phys2log"], z[pre + "layer_ids"]
                if (
                    p2l.ndim != 2
                    or ids.shape != (p2l.shape[0],)
                    or len(set(ids.tolist())) != len(ids)
                ):
                    raise ValueError(
                        f"expert plan {path}: bad {pre}phys2log {p2l.shape} / "
                        f"layer_ids {ids.shape}"
                    )
                self.layers[pre] = {int(i): np.asarray(r) for i, r in zip(ids, p2l)}
        logger.info(
            "EPLB initial placement %s sha256=%s: world %d, layers %s",
            path,
            self.sha[:16],
            self.world,
            {pre or "model": len(rows) for pre, rows in self.layers.items()},
        )

    def row(
        self,
        layer_id: int,
        num_logical: int,
        num_physical: int,
        world: int,
        draft: bool = False,
    ) -> np.ndarray:
        """The phys2log of one layer. A plan that does not fit the running
        model (EP size, slot count, expert count, a missing layer) raises."""
        what = f"{self.path} {'draft ' if draft else ''}layer {layer_id}"
        if self.world != world:
            raise ValueError(
                f"expert plan {self.path}: made for EP size {self.world}, "
                f"running EP size {world}"
            )
        rows = self.layers.get("draft_" if draft else "")
        if rows is None or layer_id not in rows:
            raise ValueError(f"expert plan {what}: missing")
        row = check_row(rows[layer_id], num_logical, world, what)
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
