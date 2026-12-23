# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Clock conversion and persistent device staging for concept-clock metadata.

Purpose and Design
------------------
vLLM schedules and describes every step in text positions, whereas towers on
the concept clock advance once per chunk of ``rate`` (``concept_stride``)
positions. A prefilling piece of ``n`` aligned positions contributes
``n // rate`` concept rows, while a decoding request contributes one concept row
on the closing phase (``phase == rate - 1``) and zero otherwise.

This module computes that step interpretation once per step on the host
(``clock_layout``), restates ``CommonAttentionMetadata`` into concept rows
(``in_rows``), builds tensorized pooling indices for mixed/prefill steps
(``ConceptRowPlan``), and stages all host-to-device metadata uploads through a
4-slot pinned memory ring (``ClockBuffers``, ``GroupBuffers``) so CUDA graphs
bind stable device addresses and asynchronous batch preparation never mutates
pinned memory in flight.

Public Classes and Functions
----------------------------
- ``ClockLayout``: Host-side step summary on a ``rate``-token clock (per-request
  row offsets, closing text indices, concept context lengths, decoding request
  indices, decode phase, and previously closed counts).
- ``ConceptRowPlan``: Tensorized pooling and store plan for mixed/prefill steps;
  ``ConceptRowPlan.for_probe(rows, stride, device)`` builds a synthetic plan for
  vLLM's metadata-free memory profiling pass.
- ``ClockBuffers(max_reqs, max_rows, device, rate=1, text_rows=0)``: Shared
  per-clock persistent device buffers and 4-slot pinned staging ring.
- ``GroupBuffers(max_reqs, max_rows, device, rate=1, text_rows=0)``: Per-cache-
  group persistent slot-mapping and per-request gather buffers.
- ``shared_buffers(max_reqs, max_rows, device, rate=1, text_rows=0) -> ClockBuffers``:
  Returns the singleton ``ClockBuffers`` for a given clock configuration.
- ``step_shape(common, rate) -> tuple[int, ...]``: Cache key combining the
  step counter and batch shape for safe reuse under async batch queueing.
- ``clock_layout(common, rate) -> ClockLayout``: Computes or returns the cached
  ``ClockLayout`` for the current step and clock rate.
- ``presented_rows(common, layout, rate) -> int``: Number of concept rows closed
  by the current step.
- ``in_rows(common, layout, rate, buffers, group, block_size=None) -> CommonAttentionMetadata``:
  Restates ``common`` in concept rows while preserving padded FULL CUDA graph
  batch dimensions on decode steps.
- ``carried_requests() -> list[int]``: Request indices carried by the most
  recently restated step on the current clock.

Usage
-----
::

    layout = clock_layout(common_attn_metadata, rate)
    restated = in_rows(
        common_attn_metadata, layout, rate, buffers, group, block_size
    )
"""

import dataclasses

import numpy as np
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.worker.gpu.concept_clock_utils import current_step

_STAGING_DEPTH = 4

_STATED = frozenset(
    {
        "num_reqs",
        "query_start_loc",
        "query_start_loc_cpu",
        "seq_lens",
        "num_actual_tokens",
        "max_query_len",
        "max_seq_len",
        "slot_mapping",
        "positions",
        "seq_lens_cpu_upper_bound",
    }
)
_LATER = frozenset({"slot_mapping"})


@dataclasses.dataclass
class ClockLayout:
    offsets: list[int]
    closing: np.ndarray
    contexts: list[int]
    decoding: list[int]
    decode_phase: int
    before: list[int]

    @property
    def carrying(self) -> list[int]:
        return [
            request
            for request in range(len(self.contexts))
            if self.offsets[request + 1] > self.offsets[request]
        ]


@dataclasses.dataclass
class ConceptRowPlan:
    presented: int
    requests: int
    per_text_concept: torch.Tensor
    per_text_partial: torch.Tensor
    per_text_base: torch.Tensor
    per_text_before: torch.Tensor
    per_text_slot: torch.Tensor
    per_concept_position: torch.Tensor
    per_concept_scale_values: torch.Tensor
    per_concept_decode: torch.Tensor
    slot_decode: torch.Tensor
    slot_closed: torch.Tensor
    per_text_decode: torch.Tensor
    slot_carried: torch.Tensor
    per_concept_seeded: torch.Tensor
    slot_seeded: torch.Tensor
    opening_factor: torch.Tensor
    closing: bool
    request_slots: torch.Tensor
    has_prior: bool = False

    @classmethod
    def for_probe(
        cls, rows: int, stride: int, device: torch.device
    ) -> "ConceptRowPlan":
        whole = rows // stride
        within = torch.arange(rows, device=device)
        return cls(
            presented=whole,
            requests=1,
            per_text_concept=torch.where(
                within < whole * stride, within // stride, whole
            ),
            per_text_partial=torch.where(
                within < whole * stride,
                torch.ones_like(within),
                torch.zeros_like(within),
            ),
            per_text_base=torch.zeros(rows, dtype=torch.long, device=device),
            per_text_before=torch.zeros(rows, dtype=torch.long, device=device),
            per_text_slot=torch.zeros(rows, dtype=torch.long, device=device),
            per_text_decode=torch.zeros(0, dtype=torch.long, device=device),
            per_concept_position=torch.arange(whole, device=device),
            per_concept_scale_values=torch.full(
                (whole,), 1.0 / stride, dtype=torch.float32, device=device
            ),
            per_concept_decode=torch.zeros(0, dtype=torch.long, device=device),
            per_concept_seeded=torch.zeros(0, dtype=torch.long, device=device),
            slot_decode=torch.zeros(0, dtype=torch.long, device=device),
            slot_closed=torch.zeros(0, dtype=torch.long, device=device),
            slot_carried=torch.zeros(0, dtype=torch.long, device=device),
            slot_seeded=torch.zeros(0, dtype=torch.long, device=device),
            opening_factor=torch.zeros(1, dtype=torch.float32, device=device),
            closing=False,
            request_slots=torch.zeros(0, dtype=torch.long, device=device),
        )


class ClockBuffers:
    def __init__(
        self,
        max_reqs: int,
        max_rows: int,
        device: torch.device,
        rate: int = 1,
        text_rows: int = 0,
    ) -> None:
        self._ring_at: dict[str, int] = {}
        self._staging: dict[str, list[tuple[torch.Tensor, np.ndarray]]] = {}

        def make_ring(
            shape, dtype
        ) -> list[tuple[torch.Tensor, np.ndarray]]:
            ring = []
            for _ in range(_STAGING_DEPTH):
                held = torch.zeros(shape, dtype=dtype, pin_memory=True)
                ring.append((held, held.numpy()))
            return ring

        self.query_start_loc = torch.zeros(
            max_reqs + 1, dtype=torch.int32, device=device
        )
        self._staging["query_start_loc"] = make_ring(max_reqs + 1, torch.int32)
        self.query_start_loc_cpu = self._staging["query_start_loc"][0][0]
        self.seq_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self._staging["seq_lens"] = make_ring(max_reqs, torch.int32)
        self.seq_lens_cpu = self._staging["seq_lens"][0][0]
        chunks = max_rows + max_reqs
        for name in ("closing", "slots"):
            self._staging[name] = make_ring(chunks, torch.long)
        text_rows = max(text_rows, max_rows * rate)
        for name in (
            "per_text_concept",
            "per_text_partial",
            "per_text_base",
            "per_text_before",
            "per_text_slot",
        ):
            self._staging[name] = make_ring(text_rows + 1, torch.long)
            setattr(
                self,
                name,
                torch.zeros(text_rows + 1, dtype=torch.long, device=device),
            )
        self._staging["opening_factor"] = make_ring(1, torch.float32)
        self.opening_factor = torch.zeros(
            1, dtype=torch.float32, device=device
        )
        for name in (
            "per_concept_position",
            "per_concept_decode",
            "slot_decode",
            "slot_carried",
            "per_concept_seeded",
            "slot_seeded",
            "per_text_decode",
            "slot_closed",
        ):
            self._staging[name] = make_ring(chunks, torch.long)
            setattr(
                self,
                name,
                torch.zeros(chunks, dtype=torch.long, device=device),
            )
        self._staging["per_concept_scale"] = make_ring(chunks, torch.float32)
        self.per_concept_scale = torch.zeros(
            chunks, dtype=torch.float32, device=device
        )
        self.closing = torch.zeros(chunks, dtype=torch.long, device=device)
        self.slots = torch.zeros(max_reqs, dtype=torch.long, device=device)
        self.requests = torch.arange(max_reqs, device=device)
        self.written_lengths: list[int] = []
        self.max_reqs = max_reqs
        self.device = device

    def _next_staging(self, name: str) -> tuple[torch.Tensor, np.ndarray]:
        slot = (self._ring_at.get(name, -1) + 1) % _STAGING_DEPTH
        self._ring_at[name] = slot
        return self._staging[name][slot]

    def row_plan(
        self,
        bounds: list[int],
        layout_offsets: list[int],
        before: list[int],
        contexts: list[int],
        decoding: list[int],
        rows: int,
        presented: int,
        stride: int,
        opening: bool,
        closing: bool,
        request_slots: torch.Tensor,
    ) -> ConceptRowPlan:
        requests = len(bounds) - 1
        decoding_set = set(decoding)
        chosen_staging: dict[str, torch.Tensor] = {}

        def take(name: str) -> np.ndarray:
            held, view = self._next_staging(name)
            chosen_staging[name] = held
            return view

        per_text_concept = take("per_text_concept")
        per_text_partial = take("per_text_partial")
        per_text_base = take("per_text_base")
        per_text_before = take("per_text_before")
        per_text_slot = take("per_text_slot")
        per_concept_position = take("per_concept_position")
        per_concept_scale = take("per_concept_scale")

        limit = min(max(rows, 1), per_text_concept.shape[0])
        per_text_concept[:limit] = presented
        per_text_partial[:limit] = requests
        per_text_base[:limit] = 0
        per_text_before[:limit] = 0
        per_text_slot[:limit] = 0
        per_concept_position[: presented + 1] = 0
        per_concept_scale[: presented + 1] = 0.0

        per_concept_decode: list[int] = []
        slot_decode: list[int] = []
        slot_closed: list[int] = []
        per_text_decode: list[int] = []
        carried: list[int] = []
        per_concept_seeded: list[int] = []
        slot_seeded: list[int] = []

        for request in range(requests):
            begin, end = bounds[request], bounds[request + 1]
            chunks = layout_offsets[request + 1] - layout_offsets[request]
            if begin == end:
                continue
            if request not in decoding_set:
                carried.append(request)
            per_text_slot[begin:end] = request
            if request in decoding_set:
                slot_decode.append(request)
                per_text_decode.append(begin)
                if chunks:
                    per_concept_decode.append(layout_offsets[request])
                    slot_closed.append(request)
                    per_concept_position[layout_offsets[request]] = (
                        contexts[request] - 1
                    )
                continue
            per_text_base[begin:end] = layout_offsets[request] - before[request]
            per_text_before[begin:end] = before[request]
            if chunks:
                taken = chunks * stride
                first = layout_offsets[request]
                per_text_concept[begin : begin + taken] = np.repeat(
                    np.arange(chunks) + first, stride
                )
                per_concept_scale[first : first + chunks] = 1.0 / stride
                per_concept_position[first : first + chunks] = (
                    np.arange(chunks) + before[request]
                )
                per_concept_seeded.append(first + chunks - 1)
                slot_seeded.append(request)
            per_text_partial[begin + chunks * stride : end] = request

        def factor(name: str, value: bool) -> torch.Tensor:
            held, view = self._next_staging(name)
            view[0] = 1.0 if value else 0.0
            buffer = getattr(self, name)
            buffer[:1].copy_(held[:1], non_blocking=True)
            return buffer[:1]

        def upload(name: str, count: int) -> torch.Tensor:
            held = chosen_staging[name]
            buffer = getattr(self, name)
            buffer[:count].copy_(held[:count], non_blocking=True)
            return buffer[:count]

        def listed(name: str, values: list[int]) -> torch.Tensor:
            buffer = getattr(self, name)
            if not values:
                return buffer[:0]
            held, view = self._next_staging(name)
            view[: len(values)] = values
            buffer[: len(values)].copy_(
                held[: len(values)], non_blocking=True
            )
            return buffer[: len(values)]

        return ConceptRowPlan(
            presented=presented,
            per_text_concept=upload("per_text_concept", limit),
            per_text_partial=upload("per_text_partial", limit),
            per_text_base=upload("per_text_base", limit),
            per_text_before=upload("per_text_before", limit),
            per_text_slot=upload("per_text_slot", limit),
            per_concept_position=upload(
                "per_concept_position", max(presented, 1)
            )[:presented],
            per_concept_scale_values=upload(
                "per_concept_scale", max(presented, 1)
            )[:presented],
            per_concept_decode=listed("per_concept_decode", per_concept_decode),
            slot_decode=listed("slot_decode", slot_decode),
            slot_closed=listed("slot_closed", slot_closed),
            per_text_decode=listed("per_text_decode", per_text_decode),
            slot_carried=listed("slot_carried", carried),
            per_concept_seeded=listed("per_concept_seeded", per_concept_seeded),
            slot_seeded=listed("slot_seeded", slot_seeded),
            opening_factor=factor("opening_factor", opening),
            closing=closing,
            request_slots=request_slots,
            requests=requests,
            has_prior=any(b > 0 for b in before[:requests]),
        )

    def offsets(self, values: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        count = len(values)
        held, view = self._next_staging("query_start_loc")
        view[:count] = values
        self.query_start_loc_cpu = held
        host = held[:count]
        self.query_start_loc[:count].copy_(host, non_blocking=True)
        return self.query_start_loc[:count], host

    def lengths(self, values: list[int]) -> torch.Tensor:
        self.written_lengths = values
        count = len(values)
        held, view = self._next_staging("seq_lens")
        view[:count] = values
        self.seq_lens_cpu = held
        self.seq_lens[:count].copy_(held[:count], non_blocking=True)
        return self.seq_lens[:count]

    def request_slots(
        self, count: int, req_idx: np.ndarray | None = None
    ) -> torch.Tensor:
        if req_idx is None:
            return self.requests[:count]
        return self.indices(
            "slots", req_idx[:count], pad_to=count, fill=self.max_reqs
        )

    def indices(
        self,
        name: str,
        values: list[int] | np.ndarray,
        pad_to: int = 0,
        fill: int = 0,
    ) -> torch.Tensor:
        given = len(values)
        count = max(given, pad_to)
        buffer = getattr(self, name)
        if count == 0:
            return buffer[:0]
        held, view = self._next_staging(name)
        view[:given] = values
        if count > given:
            view[given:count] = fill
        buffer[:count].copy_(held[:count], non_blocking=True)
        return buffer[:count]


class GroupBuffers:
    def __init__(
        self,
        max_reqs: int,
        max_rows: int,
        device: torch.device,
        rate: int = 1,
        text_rows: int = 0,
    ) -> None:
        self.slots = torch.zeros(
            max_rows + max_reqs, dtype=torch.int64, device=device
        )
        self.per_request: dict[str, torch.Tensor] = {}
        self._crossing_ring: list[tuple[torch.Tensor, np.ndarray]] = []
        for _ in range(_STAGING_DEPTH):
            host = torch.zeros(
                max_rows + max_reqs, dtype=torch.int64, pin_memory=True
            )
            self._crossing_ring.append((host, host.numpy()))
        self._ring_at = -1
        self.crossing = torch.zeros(
            max_rows + max_reqs, dtype=torch.int64, device=device
        )
        self.max_reqs = max_reqs

    def upload_indices(self, values: list[int]) -> torch.Tensor:
        rows = len(values)
        if rows == 0:
            return self.crossing[:0]
        self._ring_at = (self._ring_at + 1) % _STAGING_DEPTH
        host, view = self._crossing_ring[self._ring_at]
        view[:rows] = values
        self.crossing[:rows].copy_(host[:rows], non_blocking=True)
        return self.crossing[:rows]

    def follow(
        self,
        name: str,
        source: torch.Tensor,
        carrying: list[int],
    ) -> torch.Tensor:
        held = self.per_request.get(name)
        if (
            held is None
            or held.shape[1:] != source.shape[1:]
            or held.device != source.device
            or held.dtype != source.dtype
        ):
            held = torch.zeros(
                (self.max_reqs,) + source.shape[1:],
                dtype=source.dtype,
                device=source.device,
            )
            self.per_request[name] = held
        rows = len(carrying)
        self._ring_at = (self._ring_at + 1) % _STAGING_DEPTH
        host, view = self._crossing_ring[self._ring_at]
        view[:rows] = carrying
        if source.device.type == "cuda":
            self.crossing[:rows].copy_(host[:rows], non_blocking=True)
            index = self.crossing[:rows]
        else:
            index = host[:rows]
        torch.index_select(source, 0, index, out=held[:rows])
        return held[:rows]


_BUFFERS: dict[tuple[int, int, torch.device, int, int], ClockBuffers] = {}


def shared_buffers(
    max_reqs: int,
    max_rows: int,
    device: torch.device,
    rate: int = 1,
    text_rows: int = 0,
) -> ClockBuffers:
    key = (max_reqs, max_rows, device, rate, text_rows)
    held = _BUFFERS.get(key)
    if held is None:
        held = ClockBuffers(
            max_reqs=max_reqs,
            max_rows=max_rows,
            device=device,
            rate=rate,
            text_rows=text_rows,
        )
        _BUFFERS[key] = held
    return held


def step_shape(common: CommonAttentionMetadata, rate: int) -> tuple[int, ...]:
    return (
        current_step(),
        rate,
        common.num_reqs,
        common.num_actual_tokens,
        int(common.query_start_loc_cpu[common.num_reqs]),
    )


_LAYOUT: tuple[tuple[int, ...], ClockLayout] | None = None


def clock_layout(common: CommonAttentionMetadata, rate: int) -> ClockLayout:
    global _LAYOUT
    shape = step_shape(common, rate)
    cached = _LAYOUT
    if cached is not None and cached[0] == shape:
        return cached[1]
    if common.seq_lens_cpu_upper_bound is None:
        raise RuntimeError(
            "concept clock requires host context lengths "
            "(seq_lens_cpu_upper_bound)"
        )
    starts = common.query_start_loc_cpu[: common.num_reqs + 1].tolist()
    lengths = common.seq_lens_cpu_upper_bound[: common.num_reqs].tolist()
    offsets = [0]
    closing_Indices: list[int] = []
    closing_parts: list[np.ndarray] = []
    contexts: list[int] = []
    decoding: list[int] = []
    decode_phase = -1
    before: list[int] = []

    for request, length in enumerate(lengths):
        begin, end = starts[request], starts[request + 1]
        carried = end - begin
        before.append((length - carried) // rate)
        if carried == 1 and length > 1:
            decoding.append(request)
            phase = (length - 1) % rate
            if decode_phase >= 0 and phase != decode_phase:
                raise ValueError(
                    f"mixed concept decode phases in one batch: "
                    f"{decode_phase} vs {phase} (stride={rate})"
                )
            decode_phase = phase
            chunks = 1 if decode_phase == rate - 1 else 0
            if chunks:
                closing_Indices.append(begin)
        else:
            if (length - carried) % rate != 0:
                raise ValueError(
                    f"unaligned prefill start {length - carried} for "
                    f"concept stride {rate}"
                )
            chunks = carried // rate
            if chunks:
                if closing_Indices:
                    closing_parts.append(
                        np.array(closing_Indices, dtype=np.int64)
                    )
                    closing_Indices.clear()
                closing_parts.append(
                    np.arange(chunks, dtype=np.int64) * rate + begin + rate - 1
                )
        offsets.append(offsets[-1] + chunks)
        contexts.append(length // rate)

    if closing_Indices:
        closing_parts.append(np.array(closing_Indices, dtype=np.int64))
    if not closing_parts:
        closing = np.empty(0, dtype=np.int64)
    elif len(closing_parts) == 1:
        closing = closing_parts[0]
    else:
        closing = np.concatenate(closing_parts)

    layout = ClockLayout(
        offsets, closing, contexts, decoding, decode_phase, before
    )
    _LAYOUT = (shape, layout)
    return layout


@dataclasses.dataclass
class _StepWide:
    step: tuple[int, ...]
    rate: int
    buffers: ClockBuffers
    carrying: list[int]
    whole: bool
    padded_decode: bool
    fields: dict


def _stated_in_full(fields: dict) -> None:
    missing = _STATED - _LATER - fields.keys()
    if missing:
        raise RuntimeError(
            f"clock description omitted required fields: {sorted(missing)}"
        )


_STEP_WIDE: _StepWide | None = None


def _step_wide(
    common: CommonAttentionMetadata,
    layout: ClockLayout,
    rate: int,
    buffers: ClockBuffers,
) -> _StepWide:
    global _STEP_WIDE
    shape = step_shape(common, rate)
    held = _STEP_WIDE
    if (
        held is not None
        and held.step == shape
        and held.rate == rate
        and held.buffers is buffers
    ):
        return held
    offsets = layout.offsets
    carrying = layout.carrying
    if not carrying:
        query_start_loc, query_start_loc_cpu = buffers.offsets([0, 1])
        fields = {
            "num_reqs": 1,
            "query_start_loc": query_start_loc,
            "query_start_loc_cpu": query_start_loc_cpu,
            "seq_lens": buffers.lengths([1]),
            "seq_lens_cpu_upper_bound": buffers.seq_lens_cpu[:1],
            "num_actual_tokens": 1,
            "max_query_len": 1,
            "max_seq_len": 1,
            "positions": None,
        }
        _stated_in_full(fields)
        _STEP_WIDE = held = _StepWide(
            step=shape,
            rate=rate,
            buffers=buffers,
            carrying=carrying,
            whole=False,
            padded_decode=False,
            fields=fields,
        )
        return held

    starts = common.query_start_loc_cpu[: common.num_reqs + 1].tolist()
    live = len(carrying)
    padded_decode = (
        common.max_query_len == 1
        and live > 0
        and carrying == list(range(live))
        and all(offsets[r + 1] - offsets[r] == 1 for r in range(live))
        and all(starts[r] == starts[r + 1] for r in range(live, common.num_reqs))
    )
    if padded_decode:
        total_reqs = common.num_reqs
        compacted = list(range(live + 1)) + [live] * (total_reqs - live)
        padded_contexts = [layout.contexts[r] for r in range(live)] + [0] * (
            total_reqs - live
        )
        query_start_loc, query_start_loc_cpu = buffers.offsets(compacted)
        lengths = buffers.lengths(padded_contexts)
        fields = {
            "num_reqs": total_reqs,
            "query_start_loc": query_start_loc,
            "query_start_loc_cpu": query_start_loc_cpu,
            "seq_lens": lengths,
            "seq_lens_cpu_upper_bound": buffers.seq_lens_cpu[:total_reqs],
            "num_actual_tokens": common.num_actual_tokens,
            "max_query_len": 1,
            "max_seq_len": max(padded_contexts, default=0),
            "positions": None,
        }
        _stated_in_full(fields)
        _STEP_WIDE = held = _StepWide(
            step=shape,
            rate=rate,
            buffers=buffers,
            carrying=carrying,
            whole=True,
            padded_decode=True,
            fields=fields,
        )
        return held

    counts = [offsets[request + 1] - offsets[request] for request in carrying]
    contexts = [layout.contexts[request] for request in carrying]
    compacted = [0]
    for count in counts:
        compacted.append(compacted[-1] + count)
    query_start_loc, query_start_loc_cpu = buffers.offsets(compacted)
    lengths = buffers.lengths(contexts)
    fields = {
        "num_reqs": len(carrying),
        "query_start_loc": query_start_loc,
        "query_start_loc_cpu": query_start_loc_cpu,
        "seq_lens": lengths,
        "seq_lens_cpu_upper_bound": buffers.seq_lens_cpu[: len(contexts)],
        "num_actual_tokens": layout.offsets[-1],
        "max_query_len": max(counts, default=1),
        "max_seq_len": max(contexts, default=0),
        "positions": None,
    }
    _stated_in_full(fields)
    _STEP_WIDE = held = _StepWide(
        step=shape,
        rate=rate,
        buffers=buffers,
        carrying=carrying,
        whole=len(carrying) == common.num_reqs,
        padded_decode=False,
        fields=fields,
    )
    return held


def presented_rows(
    common: CommonAttentionMetadata, layout: ClockLayout, rate: int
) -> int:
    return layout.offsets[-1]


def in_rows(
    common: CommonAttentionMetadata,
    layout: ClockLayout,
    rate: int,
    buffers: ClockBuffers,
    group: GroupBuffers,
    block_size: int | None = None,
) -> CommonAttentionMetadata:
    shared = _step_wide(common, layout, rate, buffers)
    stated = dict(shared.fields)
    carrying, closing = shared.carrying, layout.closing
    if not carrying:
        stated["slot_mapping"] = common.slot_mapping[:1]
        for name, value in _per_request(common):
            stated[name] = value[:1]
        return dataclasses.replace(common, **stated)

    slot_mapping = common.slot_mapping
    if block_size is not None:
        if block_size % rate:
            raise RuntimeError(
                f"block size {block_size} is not a multiple of rate {rate}"
            )
        if rate == 1 and closing.shape[0] == slot_mapping.shape[0] and np.array_equal(
            closing, np.arange(closing.shape[0])
        ):
            slot_mapping = common.slot_mapping
        else:
            if np.array_equal(closing, np.arange(closing.shape[0])):
                chosen = slot_mapping[: len(closing)]
            else:
                chosen = torch.index_select(
                    slot_mapping, 0, buffers.indices("closing", closing)
                )
            rows = chosen.shape[0]
            torch.div(
                chosen, rate, rounding_mode="floor", out=group.slots[:rows]
            )
            if common.num_reqs > rows:
                group.slots[rows : common.num_reqs] = -1
            slot_mapping = (
                group.slots[: common.num_reqs]
                if shared.padded_decode
                else group.slots[:rows]
            )
    stated["slot_mapping"] = slot_mapping

    if not shared.whole:
        for name, value in _per_request(common):
            stated[name] = (
                group.follow(name, value, carrying)
                if isinstance(value, torch.Tensor)
                else value[carrying]
            )
    return dataclasses.replace(common, **stated)


def carried_requests() -> list[int]:
    held = _STEP_WIDE
    if held is None or held.step[0] != current_step():
        raise RuntimeError(
            "carried_requests() called without an active step description"
        )
    return held.carrying or [0]


def _per_request(common: CommonAttentionMetadata):
    for field in dataclasses.fields(common):
        if field.name in _STATED:
            continue
        value = getattr(common, field.name)
        if isinstance(value, (torch.Tensor, np.ndarray)) and value.shape[
            :1
        ] == (common.num_reqs,):
            yield field.name, value
