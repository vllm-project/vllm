# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunk accumulation, concept page access, and prefill/decode pooling state.

Purpose and Design
------------------
Bridges encoder outputs on the text clock with predictor inputs and decoder
conditioning on the concept clock:
- ``ChunkAccumulator`` maintains per-request-seat ``float32`` running sums over
  incomplete chunks (indexed by persistent scheduler request slot).
- ``CurrentConcept`` reads and writes the latest completed concept vector and
  predictor bank in engine-owned ``NCPConceptStore`` pages (indexed by Mamba
  aligned state page, supporting prefix-cache sharing).
- ``ConceptState`` coordinates decode-step accumulation and prefill/mixed-step
  float32 scatter-pooling, ensuring positions prior to the first closed chunk
  (and padded dummy rows) read exact zeros.

Public Classes
--------------
- ``ChunkAccumulator(num_sources, hidden_size, max_requests, stride, dtype, device)``:
  Per-seat float32 running sums with ``advance``, ``scale``, ``add``, ``mean``,
  and ``seed``.
- ``CurrentConcept(store)``:
  Page-indexed wrapper over ``NCPConceptStore.kv_cache`` with ``seed`` and
  ``read_pages``.
- ``StepRows``:
  Dataclass describing pooled concept rows, trailing partial sums, and index
  mappings produced by ``ConceptState.pool`` on prefill/mixed steps.
- ``ConceptState(*, store, stride, num_sources, hidden_size, max_requests, dtype, device)``:
  Top-level state manager providing ``accumulate``, ``write``, ``read`` (for
  decode) and ``pool``, ``empty_rows``, ``store``, ``row_concepts`` (for
  prefill/mixed batches).

Usage
-----
::

    pooled = state.accumulate(phase, sources, rows, slots)
    if pooled is not None:
        state.write(concept, bank, pages)
    concept, bank = state.read(rows, positions, pages, padding)
"""

from dataclasses import dataclass

import torch

from ..nvidia.clock_metadata import ConceptRowPlan
from ..nvidia.concept_mla import NCPConceptMLAMetadata
from ..nvidia.concept_store import NCPConceptStore
from ..nvidia.ops import chunk_kernels as chunk
from .clock import closes, concept_index, starts


class ChunkAccumulator:
    """Per-request-seat float32 running sum over the active concept chunk."""

    def __init__(
        self,
        num_sources: int,
        hidden_size: int,
        max_requests: int,
        stride: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.stride = stride
        self.sums = torch.zeros(
            (max_requests, num_sources, hidden_size),
            dtype=torch.float32,
            device=device,
        )
        self.pooled = torch.zeros(
            (max_requests, num_sources, hidden_size),
            dtype=dtype,
            device=device,
        )
        self.dtype = dtype

    def advance(
        self, sources: torch.Tensor, starting: bool, slots: torch.Tensor
    ) -> torch.Tensor:
        """Accumulate one decode row per request into ``sums[slots]`` and return means."""
        chunk.advance(
            self.sums, sources, starting, self.pooled, self.stride, slots
        )
        return self.pooled[: sources.shape[0]]

    def scale(self, slots: torch.Tensor, factor: torch.Tensor) -> None:
        """Scale ``sums[slots]`` by a device scalar (NaN-safe when ``factor == 0``)."""
        keep = factor.to(self.sums.dtype)
        self.sums[slots] = torch.where(keep != 0, self.sums[slots] * keep, 0.0)

    def add(self, sources: torch.Tensor, slots: torch.Tensor) -> None:
        """Add ``sources`` into ``sums[slots]`` in float32."""
        self.sums[slots] += sources.to(torch.float32)

    def mean(self) -> torch.Tensor:
        """Return ``(sums / stride).to(dtype)`` across all request slots."""
        return (self.sums * (1.0 / self.stride)).to(self.dtype)

    def seed(self, slots: torch.Tensor, partial: torch.Tensor) -> None:
        """Write trailing partial chunk sums for ``slots`` after prefill."""
        self.sums[slots] = partial.to(torch.float32)


class CurrentConcept:
    """Page-addressed access to engine-owned concept and predictor bank tensors."""

    def __init__(self, store: NCPConceptStore) -> None:
        self.store = store

    @property
    def concept(self) -> torch.Tensor:
        return self.store.kv_cache[0]

    @property
    def bank(self) -> torch.Tensor:
        return self.store.kv_cache[1]

    def seed(
        self, pages: torch.Tensor, concept: torch.Tensor, bank: torch.Tensor
    ) -> None:
        """Write ``concept`` and ``bank`` onto ``pages``."""
        self.concept[pages] = concept
        self.bank[pages] = bank

    def read_pages(
        self, pages: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read ``(concept, bank)`` from ``pages``."""
        return self.concept[pages], self.bank[pages]


@dataclass
class StepRows:
    """Pooled concept rows, partial sums, and index maps for a prefill/mixed step."""

    pooled: torch.Tensor
    pooled_positions: torch.Tensor
    text_base: torch.Tensor
    row_before: torch.Tensor
    row_slots: torch.Tensor
    partial: torch.Tensor
    prefill_last: torch.Tensor
    decode_rows: torch.Tensor
    decode_slots: torch.Tensor
    slot_carried: torch.Tensor
    slot_seeded: torch.Tensor
    per_concept_decode: torch.Tensor
    slot_closed: torch.Tensor
    request_slots: torch.Tensor
    has_prior: bool = False


class ConceptState:
    """Coordinates chunk accumulation and stored concept reads across steps."""

    def __init__(
        self,
        *,
        store: NCPConceptStore,
        stride: int,
        num_sources: int,
        hidden_size: int,
        max_requests: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.stride = stride
        self.accumulator = ChunkAccumulator(
            num_sources=num_sources,
            hidden_size=hidden_size,
            max_requests=max_requests,
            stride=stride,
            dtype=dtype,
            device=device,
        )
        self.current = CurrentConcept(store)

    def accumulate(
        self, phase: int, sources: torch.Tensor, rows: int, slots: torch.Tensor
    ) -> torch.Tensor | None:
        """Advance decode chunk sums and return closed chunk means or ``None``."""
        pooled = self.accumulator.advance(
            sources, starts(phase, self.stride), slots
        )
        if not closes(phase, self.stride):
            return None
        return pooled[:rows]

    def write(
        self, concept: torch.Tensor, bank: torch.Tensor, pages: torch.Tensor
    ) -> None:
        """Persist closed decode concepts and predictor banks to ``pages``."""
        self.current.seed(pages, concept, bank)

    def read(
        self,
        rows: int,
        positions: torch.Tensor,
        pages: torch.Tensor,
        padding: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read each decode row's active concept and bank with pre-first-chunk zeroing."""
        return self._unclosed_read(
            self.current.read_pages(pages), positions, padding
        )

    def _unclosed_read(
        self,
        held: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        padding: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero rows whose first chunk has not yet closed or that are padding."""
        concept, bank = held
        _, exists = concept_index(positions, self.stride)
        if padding is not None:
            exists = exists & ~padding[: exists.shape[0]]
        return (
            torch.where(exists.unsqueeze(-1), concept, 0.0),
            torch.where(exists.view(-1, 1, 1), bank, 0.0),
        )

    def empty_rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return empty ``(concept, bank)`` tensors for steps closing zero chunks."""
        return (
            self.current.concept.new_zeros((0,) + self.current.concept.shape[1:]),
            self.current.bank.new_zeros((0,) + self.current.bank.shape[1:]),
        )

    def pool(
        self,
        sources: torch.Tensor,
        positions: torch.Tensor,
        step: NCPConceptMLAMetadata | None,
    ) -> StepRows:
        """Pool completed chunks and trailing partial sums for a prefill/mixed step."""
        stride = self.stride
        rows = sources.shape[0]
        plan = getattr(step, "rows", None) if step is not None else None
        if plan is None:
            plan = ConceptRowPlan.for_probe(rows, stride, sources.device)
        if plan.per_text_concept.shape[0] < rows:
            raise AssertionError(
                f"row plan covers {plan.per_text_concept.shape[0]} text rows, "
                f"got {rows}"
            )

        if plan.slot_decode.numel() > 0:
            slots = plan.request_slots[plan.slot_decode]
            self.accumulator.scale(slots, 1.0 - plan.opening_factor)
            self.accumulator.add(sources[plan.per_text_decode], slots)

        # Accumulate in float32 so atomic index_add_ order does not perturb bf16 means.
        width = sources.shape[1:]
        src_fp32 = sources.float()
        held = sources.new_zeros(
            (plan.presented + 1,) + width, dtype=torch.float32
        )
        held.index_add_(0, plan.per_text_concept[:rows], src_fp32)
        scale = plan.per_concept_scale_values.view((-1,) + (1,) * len(width))
        gathered = (held[: plan.presented] * scale.to(held.dtype)).to(
            sources.dtype
        )
        if plan.per_concept_decode.numel() > 0:
            averaged = self.accumulator.mean()[
                plan.request_slots[plan.slot_closed]
            ]
            gathered = gathered.index_copy(0, plan.per_concept_decode, averaged)

        tail = sources.new_zeros(
            (plan.requests + 1,) + width, dtype=torch.float32
        )
        tail.index_add_(0, plan.per_text_partial[:rows], src_fp32)

        return StepRows(
            gathered,
            plan.per_concept_position,
            plan.per_text_base[:rows],
            plan.per_text_before[:rows],
            plan.per_text_slot[:rows],
            tail[: plan.requests].to(sources.dtype),
            plan.per_concept_seeded,
            plan.per_text_decode,
            plan.slot_decode,
            plan.slot_carried,
            plan.slot_seeded,
            plan.per_concept_decode,
            plan.slot_closed,
            plan.request_slots,
            plan.has_prior,
        )

    def store(
        self,
        rows: StepRows,
        concepts: torch.Tensor,
        banks: torch.Tensor,
        pages: torch.Tensor,
    ) -> None:
        """Persist trailing partial sums and last closed concepts after prefill."""
        if rows.slot_carried.numel() > 0:
            self.accumulator.seed(
                rows.request_slots[rows.slot_carried],
                rows.partial[rows.slot_carried],
            )
        if rows.slot_seeded.numel() > 0:
            self.current.seed(
                pages[rows.slot_seeded],
                concepts[rows.prefill_last],
                banks[rows.prefill_last],
            )
        if rows.slot_closed.numel() > 0:
            self.current.seed(
                pages[rows.slot_closed],
                concepts[rows.per_concept_decode],
                banks[rows.per_concept_decode],
            )

    def row_concepts(
        self,
        rows: StepRows,
        concepts: torch.Tensor,
        banks: torch.Tensor,
        positions: torch.Tensor,
        pages: torch.Tensor,
        padding: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the concept and bank read by every text row in a prefill/mixed step."""
        if concepts.shape[0] == 0:
            stored = self.current.read_pages(pages[rows.row_slots])
            return self._unclosed_read(stored, positions, padding)
        raw_index, _ = concept_index(positions, self.stride)
        index = (raw_index + rows.text_base).clamp(
            min=0, max=max(concepts.shape[0] - 1, 0)
        )
        concept, concept_bank = concepts[index], banks[index]
        if rows.has_prior:
            stored = self.current.read_pages(pages[rows.row_slots])
            carried_over = raw_index < rows.row_before
            concept = torch.where(
                carried_over.unsqueeze(-1), stored[0], concept
            )
            concept_bank = torch.where(
                carried_over.view(-1, 1, 1), stored[1], concept_bank
            )
        if rows.decode_rows.numel() > 0:
            theirs, theirs_bank = self.current.read_pages(
                pages[rows.decode_slots]
            )
            concept = concept.index_copy(0, rows.decode_rows, theirs)
            concept_bank = concept_bank.index_copy(
                0, rows.decode_rows, theirs_bank
            )
        return self._unclosed_read((concept, concept_bank), positions, padding)
