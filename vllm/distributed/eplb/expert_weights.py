# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert weights as EPLB addresses them: one row per local expert slot.

A plain expert tensor is viewed as `[num_local_slots, -1]`, one storage. A
layer may instead keep its slots in tiers of different memory, for example
the first slots in device memory and the rest in pinned host memory that the
kernels read through UVA (`--cpu-offload-per-expert`). Such a tensor is a
`TieredExpertWeight`: EPLB indexes it by slot like a plain tensor, so its
transfer plan, buffers and maps stay the same, and the slot order doubles as
the tier order. Its policy step `order_slots_by_tier` keeps the most-loaded
experts of each rank in the first (fast) tier.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import TypeAlias

import numpy as np
import torch


class TieredExpertWeight:
    """One expert tensor of a layer whose local slots span several storages.

    Slots `[0, n0)` are the rows of `parts[0]`, `[n0, n0 + n1)` those of
    `parts[1]`, and so on. Tier 0 is the fast tier. Every part is a contiguous
    `[n_i, row]` tensor of the same dtype and row length, readable and writable
    from the device (a host part through a UVA view).

    `on_rows_written(slots)` is called after EPLB wrote rows into the slower
    tiers, so a cache of their contents (such as a staged device copy) can be
    dropped.
    """

    def __init__(
        self,
        parts: Sequence[torch.Tensor],
        on_rows_written: Callable[[list[int]], None] | None = None,
    ):
        assert parts, "a tiered expert weight needs at least one part"
        first = parts[0]
        for part in parts:
            assert part.dim() == 2 and part.is_contiguous(), tuple(part.shape)
            assert part.dtype == first.dtype and part.shape[1] == first.shape[1], (
                f"tier parts differ: {part.dtype} {tuple(part.shape)} vs "
                f"{first.dtype} {tuple(first.shape)}"
            )
        self.parts = tuple(parts)
        self.on_rows_written = on_rows_written
        self._starts = np.cumsum([0] + [p.shape[0] for p in self.parts])

    @property
    def tier_sizes(self) -> tuple[int, ...]:
        return tuple(p.shape[0] for p in self.parts)

    @property
    def shape(self) -> torch.Size:
        return torch.Size((int(self._starts[-1]), self.parts[0].shape[1]))

    @property
    def dtype(self) -> torch.dtype:
        return self.parts[0].dtype

    @property
    def device(self) -> torch.device:
        return self.parts[0].device

    def element_size(self) -> int:
        return self.parts[0].element_size()

    def __len__(self) -> int:
        return int(self._starts[-1])

    def tier_of(self, slot: int) -> int:
        if not 0 <= slot < len(self):
            raise IndexError(f"slot {slot} of {len(self)}")
        return int(np.searchsorted(self._starts, slot, side="right") - 1)

    def __getitem__(self, slot: int) -> torch.Tensor:
        tier = self.tier_of(slot)
        return self.parts[tier][slot - int(self._starts[tier])]

    def view(self, dtype: torch.dtype) -> "TieredExpertWeight":
        """The same slots reinterpreted as `dtype` (equal element size)."""
        return TieredExpertWeight(
            [p.view(dtype) for p in self.parts], self.on_rows_written
        )

    def rows_written(self, slots: Iterable[int]) -> None:
        slow = [s for s in slots if s >= self.parts[0].shape[0]]
        if slow and self.on_rows_written is not None:
            self.on_rows_written(slow)


ExpertWeight: TypeAlias = torch.Tensor | TieredExpertWeight


def new_expert_buffer(weight: ExpertWeight) -> torch.Tensor:
    """A device buffer with one row per slot of `weight`."""
    if isinstance(weight, torch.Tensor):
        return torch.empty_like(weight)
    return torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)


def notify_rows_written(weights: Sequence[ExpertWeight], slots: list[int]) -> None:
    """Tell tiered weights which slots EPLB wrote."""
    for weight in weights:
        if isinstance(weight, TieredExpertWeight):
            weight.rows_written(slots)


def fast_slot_count(weights: Sequence[ExpertWeight]) -> int | None:
    """Slots of the fast tier of a layer's experts, or None without tiers."""
    for weight in weights:
        if isinstance(weight, TieredExpertWeight):
            return weight.tier_sizes[0]
    return None


def order_slots_by_tier(
    phy2log: np.ndarray,
    load: np.ndarray,
    fast_slots: Sequence[int | None],
    num_ranks: int,
    hysteresis: float,
    previous: np.ndarray | None = None,
    max_changed_per_rank: int | None = None,
) -> np.ndarray:
    """Keep the most-loaded experts of each rank in its fast slots.

    A permutation of each rank's slots, after the policy decided which experts
    a rank holds: the first `fast_slots[layer]` local slots of a rank are its
    fast tier. The most-loaded expert in a slow slot trades places with the
    least-loaded one in a fast slot while it carries more than `hysteresis`
    times that load, so near-equal experts do not move back and forth.

    Args:
        phy2log: [layers, num_physical] logical expert of each physical slot.
        load: [layers, num_logical] load per logical expert.
        fast_slots: per layer, fast slots per rank, or None (no tiers).
        num_ranks: EP ranks; each owns `num_physical // num_ranks` slots.
        hysteresis: >= 1.
        previous: the placement the experts are in now. With
            `max_changed_per_rank`, a swap is made only while at most that many
            slots of the rank hold another expert than in `previous` (the policy's
            own changes count), so a bounded transfer buffer still fits.
        max_changed_per_rank: the bound, or None (no bound).

    Returns:
        The new [layers, num_physical] map.

    """
    out = phy2log.copy()
    num_layers, num_physical = phy2log.shape
    per_rank = num_physical // num_ranks
    for layer in range(num_layers):
        fast = fast_slots[layer]
        if fast is None or fast >= per_rank:
            continue
        row = out[layer]
        valid = row >= 0
        replicas = np.bincount(row[valid], minlength=load.shape[1])
        slot_load = np.full(num_physical, -1.0)
        slot_load[valid] = load[layer][row[valid]] / replicas[row[valid]]
        for rank in range(num_ranks):
            base = rank * per_rank
            fast_idx = np.arange(base, base + fast)
            slow_idx = np.arange(base + fast, base + per_rank)
            hot = slow_idx[np.argsort(-slot_load[slow_idx], kind="stable")]
            cold = fast_idx[np.argsort(slot_load[fast_idx], kind="stable")]
            was = None
            if previous is not None and max_changed_per_rank is not None:
                was = previous[layer]
                ours = slice(base, base + per_rank)
                changed = int((row[ours] != was[ours]).sum())
            for s, f in zip(hot, cold):
                if slot_load[s] <= hysteresis * max(slot_load[f], 0.0):
                    break
                if was is not None and max_changed_per_rank is not None:
                    delta = int(row[f] != was[s]) + int(row[s] != was[f])
                    delta -= int(row[s] != was[s]) + int(row[f] != was[f])
                    if changed + delta > max_changed_per_rank:
                        continue
                    changed += delta
                row[s], row[f] = row[f], row[s]
                slot_load[s], slot_load[f] = slot_load[f], slot_load[s]
    return out
