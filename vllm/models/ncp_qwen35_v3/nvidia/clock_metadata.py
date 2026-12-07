# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The engine's description of a step, restated in one tower's own rows.

The engine counts text positions everywhere, because that is what the scheduler
hands out: a step's query offsets, its context lengths and its slot mapping are
all in positions. A tower on the concept clock does not have a row per position.
A chunk of `stride` positions produces one concept, so its tensors are shorter,
and every number the engine supplies is too large.

`tokens_per_state` on a cache spec tells the engine how many states fit in a
block, which is enough for it to size the cache and nothing more: the mapping
from a position to a state is left to the backend, and the slot mapping arrives
in positions. So the conversion belongs here, once, in front of every backend
that serves the slow clock -- rather than field by field inside each of them,
where the one field that was missed is a read past the end of a tensor and not
an error.

The conversion is not a division. How many concepts a request contributes to a
step depends on what it is doing: a prompt of `n` positions contributes `n //
stride`, since every position of those chunks is present; a request decoding one
position contributes one if that position closes its chunk and none if it does
not. Dividing the offsets instead would give a decode step one concept row per
four requests, and a step where each of thirty-two requests closes a chunk would
report eight rows for thirty-two.

A request that contributes nothing is left out of the step entirely rather than
carried with no rows. The tree's own recurrence builder counts requests to
decide what kind of step it has and then reads its rows: a step of requests that
all contribute nothing is a decode of no tokens, which it goes on to compute,
and reshaping no elements is the error that follows.

When no request contributes anything -- a decode step in a phase that closes no
chunk, which is three steps in four -- the step is described as one request of
one row instead of none. The model does not run the slow clock's towers on such
a step, so nothing reads that description; what it is for is that a builder
asked to describe a step of no requests indexes its first one.

Public functions and classes

`clock_layout(common, rate)` is that answer, worked out once. Interface: the
engine's metadata and the positions per row; returns a `ClockLayout`.
Principle: a step is interpreted in one place, so that the model and the
backends cannot come to differ about what it holds.

`in_rows(common, layout, rate, buffers, group, block_size=None)` is that step,
counted in rows. Interface: the engine's `CommonAttentionMetadata`, its layout,
the positions per row, the step's buffers and this group's, and the group's
block size in positions for a cache a position indexes into -- omitted for a
recurrence, whose state belongs to the request rather than to a position and
whose slot mapping is therefore left alone; returns a metadata of the same
type. Principle: a backend
that has been through this reads the engine's fields directly, so the tree's own
builders can be used unmodified -- and a step's groups differ only in their
block table and slot mapping, so everything else in the answer is worked out
for the first of them and read back for the rest.

`presented_rows(common, layout, rate)` is how many rows this clock presents.
Interface: the engine's metadata, the layout and the positions per row; returns
a count. Principle: one text width is one shape, so the count follows the
width rather than the division of it among requests, and a graph captured on a
step of a given width is replayed on every step of that width.

    presented = presented_rows(common_attn_metadata, layout, rate)

`ConceptRowPlan` is one step's pooling, as tensors. Interface: a frozen record
whose `per_text_*` fields hold one entry per text position, `per_concept_*` one
per presented row of this clock, and `slot_*` one per request, with
`opening_factor` as a one-element factor. Principle: every
per-step fact the model needs is a tensor a compiler guards, never a Python
value it would inline; and every array carries one scratch entry at its end, so
a row that must contribute nothing points there instead of being tested for.

`ConceptRowPlan.for_probe(rows, stride, device)` is that plan for the engine's
memory probe, the one step no builder describes. Interface: the row count, the
positions per chunk and a device; returns a plan whose single synthetic request
divides into whole chunks.

    plan = ConceptRowPlan.for_probe(rows, stride, sources.device)

`ClockBuffers.row_plan(bounds, layout_offsets, before, contexts, decoding,
rows, presented, stride, opening, closing, request_slots)` fills that plan from
the layout. Interface: the step's query offsets and the layout's own lists, the
row counts on both clocks, the positions per chunk, the two phase answers and
the step's accumulator slots; returns a `ConceptRowPlan` whose tensors are
slices of these buffers. Principle: it is called beside the metadata the
attention backends receive and from the same layout, so the rows the model
computes and the rows the backends expect are one computation.

    plan = buffers.row_plan(
        bounds=query_start_loc_cpu.tolist(), layout_offsets=layout.offsets,
        before=layout.before, contexts=layout.contexts,
        decoding=layout.decoding, rows=padded_tokens, presented=presented,
        stride=rate, opening=layout.decode_phase == 0, closing=closes_here,
        request_slots=buffers.request_slots(num_reqs, req_idx),
    )

`shared_buffers(max_reqs, max_rows, device)` is the room the builders on one
clock write into. Interface: the capacities and the device; returns the one
`ClockBuffers` for them, made on the first call, and the capacities are what
tells one clock's builders from the other's. Principle: the engine gives each of
this model's eight cache groups a builder of its own and hands the groups of a
clock the same numbers, so they share the buffers and the work of filling
them.

`ClockBuffers` is that room. Interface: constructed with the request capacity,
the row capacity and the device; `offsets`, `lengths` and `indices` write a list
or an array into the buffer that holds that field and hand back the slice
written, `request_slots` numbers the step's requests, and `written_lengths` is
the host copy of what `lengths` last wrote.
Principle: every tensor handed out is a slice of a buffer allocated once, so its
address is the same from one step to the next however many rows the step has --
which is what a captured graph requires, since it records the addresses it was
built against.

`GroupBuffers` is the room for what one cache group alone has: its slot mapping
and the per-request fields gathered out of its own tensors. Interface:
constructed like `ClockBuffers`; `slots` is where the mapping is written and
`follow` gathers one per-request field into a buffer of its own. Principle: two
groups writing one buffer would leave both reading the second one's answer,
which is a wrong cache block rather than an error, so one builder's room is not
another's.

`ClockLayout` is what `clock_layout` returns: the per-request offsets into the
step's rows, the text position that closes each row, each request's context in
rows, which requests are decoding, and the phase they are in. `carrying` is the
requests with at least one row.

`carried_requests()` answers, for the step this clock last described, which of
the engine's requests it carries. A builder given a field of its own -- one the
engine writes on the builder object rather than passing through the step --
gathers it by that list, so its field describes the same requests the step
does.

Usage

    layout = clock_layout(common_attn_metadata, self.rate)
    common = in_rows(
        common_attn_metadata, layout, self.rate, self.buffers, self.block_size
    )
"""

import dataclasses
import os

import numpy as np
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.worker.gpu.concept_clock_utils import current_step

# Whether the "no work on this clock" shortcut says so, and how many rows the
# step it shortened really had. Off by default.


@dataclasses.dataclass
class ClockLayout:
    """What a step holds, on a clock of one row per `rate` positions.

    `offsets` is where each request's rows start, one longer than the request
    count; `closing` is the text row that closes each of those rows, so it is
    as long as the last offset; `contexts` is how many rows each request's
    context holds; `decoding` names the requests that carry one decoded
    position rather than a prompt, which are the ones whose chunk is still
    being accumulated between steps; `decode_phase` is where in a chunk those
    positions fall, which is one number because the scheduler admits a request
    into the decode batch only when its phase matches, and -1 when the step has
    no decoding request; `before` is how many rows each request closed in
    earlier steps, which is what tells a prompt the engine hands over in
    pieces where this piece's rows sit on the clock.
    """

    offsets: list[int]
    closing: np.ndarray
    contexts: list[int]
    decoding: list[int]
    decode_phase: int
    before: list[int]

    @property
    def carrying(self) -> list[int]:
        """The requests with rows on this clock, which are the step's own."""
        return [
            request
            for request in range(len(self.contexts))
            if self.offsets[request + 1] > self.offsets[request]
        ]


@dataclasses.dataclass
class ConceptRowPlan:
    """One step's pooling, as tensors the model reads without a loop.

    Built by `ClockBuffers.row_plan` from the same layout the attention
    backends are described with, so the rows the model computes and the rows
    the backends expect come from one source rather than from two
    computations that can drift apart -- which is what section 37's fault was.

    The four `row_` fields and `per_text_partial` are one entry per *text* row.
    The `per_concept_` fields are one entry per presented row of this clock,
    and the `slot_` fields one per request. The rest
    are per request or per closing row. Lengths are not interchangeable and
    nothing checks them for you: `index_add_` is content with any index that
    lands inside its destination.
    """

    presented: int
    requests: int
    # Per text row: which concept row it is summed into (the scratch row for a
    # row that feeds none), which request's partial sum it joins, where its
    # request's chunks begin, what earlier steps already closed for it, and
    # which request owns it.
    per_text_concept: torch.Tensor
    per_text_partial: torch.Tensor
    per_text_base: torch.Tensor
    per_text_before: torch.Tensor
    per_text_slot: torch.Tensor
    # Per presented concept row: its index within its own request's sequence of
    # concepts, and the factor its sum is multiplied by -- the reciprocal of
    # the stride where a whole chunk is averaged here, zero where the row's
    # value comes from the accumulator instead.
    per_concept_position: torch.Tensor
    per_concept_scale_values: torch.Tensor
    # The rows the accumulator owns this step, and whose state they are.
    per_concept_decode: torch.Tensor
    slot_decode: torch.Tensor
    # Those decoding requests whose chunk closes in this step, paired with
    # `per_concept_decode`; both are empty when none does, which is how a step
    # that closes nothing says so in a shape rather than in a flag.
    slot_closed: torch.Tensor
    # The same requests' first *text* row. Not interchangeable with
    # `per_concept_decode`, which is where their concept sits: one indexes the
    # step's text rows and the other its concept rows, and handing the concept
    # row to a consumer that wants the text row is this design's own trap,
    # caught here only because an empty tensor's truthiness raised instead of
    # quietly reading the wrong row.
    per_text_decode: torch.Tensor
    # The requests whose trailing sum is installed, and the last closing row of
    # each prompt with the request it belongs to.
    slot_carried: torch.Tensor
    per_concept_seeded: torch.Tensor
    slot_seeded: torch.Tensor
    # Whether this step opens a new chunk for its decoding requests, as a
    # one-element tensor a compiler guards rather than a host value it would
    # inline. It is a factor, not a test: zero starts the carried sum again
    # and one keeps it. Whether the chunk closes needs no factor, because the
    # concept-row arrays are empty on a step that closes nothing and emptiness
    # is a shape.
    opening_factor: torch.Tensor
    # The same answer as a host boolean, for the builder's own use where no
    # tensor is wanted.
    closing: bool
    # The step's own accumulator slot per request, carried here so that the
    # forward reads the step's description in one place. Empty for the probe,
    # which has no requests of the engine's.
    request_slots: torch.Tensor

    @classmethod
    def for_probe(
        cls, rows: int, stride: int, device: torch.device
    ) -> "ConceptRowPlan":
        """The plan for a step with no metadata: the engine's memory probe.

        The probe runs one synthetic request whose positions divide into whole
        chunks, so every row pools into its own chunk, nothing is carried and
        nothing closes. Building it here rather than letting the model compute
        it keeps one implementation of the pooling: this is a second producer
        of a plan, not a second way of pooling.
        """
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
    """Room for one step's description on this clock, written in place.

    A captured CUDA graph records the addresses of the tensors it was captured
    against. A builder that returns fresh tensors every step therefore hands a
    graph memory that is freed when the capture ends, and the engine empties the
    allocator's cache between capture phases, so the replay reads memory that is
    no longer mapped. The engine's own metadata lives in buffers allocated once
    for the largest step it can send; so does this.

    Every tensor handed out is a slice of one of these, so its address is the
    same from one step to the next however many rows the step has.
    """

    def __init__(
        self,
        max_reqs: int,
        max_rows: int,
        device: torch.device,
        rate: int = 1,
        text_rows: int = 0,
    ) -> None:
        self.query_start_loc = torch.zeros(
            max_reqs + 1, dtype=torch.int32, device=device
        )
        # Pinned, with a numpy view to write through. A copy to the device
        # from pageable memory is not asynchronous however it is asked for:
        # the driver stages it and the host waits. These two copies happen
        # every step, and a sampled profile of the host found 4.4% of a decode
        # step's wall time inside the two methods that made them -- most of it
        # in building a tensor from a Python list, which writing into a numpy
        # view of a pinned buffer does not do.
        #
        # One buffer per field, reused every step. The engine waits for each
        # step's output before it prepares the next, so a copy issued from
        # these has completed long before the next step overwrites them.
        self.query_start_loc_cpu = torch.zeros(
            max_reqs + 1, dtype=torch.int32, pin_memory=True
        )
        self.query_start_loc_np = self.query_start_loc_cpu.numpy()
        self.seq_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self.seq_lens_cpu = torch.zeros(
            max_reqs, dtype=torch.int32, pin_memory=True
        )
        self.seq_lens_np = self.seq_lens_cpu.numpy()
        # A step's rows are not `tokens // rate`: that is the bound for a
        # prompt, whose chunks are whole inside the step, but a decoded
        # position closes a chunk whose other positions were in earlier steps,
        # so each request can add one row beyond its share of the tokens. A
        # step that mixes two prompts with thirty-two decoding requests has
        # `2048 // 4 + 10` rows, and a buffer sized for the first term alone is
        # the error such a step raises.
        chunks = max_rows + max_reqs
        # The host side of `indices`, pinned and written in place. A copy to
        # the device out of memory the driver cannot page-lock is not the
        # asynchronous copy it is asked for: the driver stages it through its
        # own buffer and the host waits, which is the same mistake the offsets
        # and the lengths above were already written to avoid.
        #
        # One staging array per destination, not one shared by all of them: an
        # asynchronous copy out of pinned memory returns before it has read the
        # memory, so a step that gathers twice through one array can have the
        # second write overtake the first copy. Three destinations, three
        # arrays, and the question does not arise.
        self._staging: dict[str, tuple[torch.Tensor, "np.ndarray"]] = {}
        for name in ("kept", "closing", "slots"):
            held = torch.zeros(chunks, dtype=torch.long, pin_memory=True)
            self._staging[name] = (held, held.numpy())
        # The row plan: every per-step fact the model needs, as tensors. A
        # compiler guards a tensor's shape and does not guard the contents of
        # a Python list it traced, so a fact that reaches the forward as a
        # list becomes a constant in the code generated for one step and is
        # then wrong for the next at that width.
        #
        # Two widths, and they must not be confused: the four `row_` arrays are
        # one entry per *text* row, while the concept arrays are one entry per
        # presented row of this clock. Mixing them runs without complaint,
        # because `index_add_` accepts any index inside its destination, and is
        # the fault of section 37 in a new place.
        # Text positions, not rows of this clock: a row of the slower clock
        # is `rate` positions of the faster, and these arrays carry one entry
        # per position the engine hands over.
        # The budget, because `max_rows` is the budget divided by the rate
        # and that division floors: a budget of 811 gives 202 rows, and 202
        # times four is 808 while the step still has 811 positions in it.
        # These arrays are counted in positions, so they are sized in
        # positions.
        text_rows = max(text_rows, max_rows * rate)
        for name in ("per_text_concept", "per_text_partial", "per_text_base",
                     "per_text_before", "per_text_slot"):
            held = torch.zeros(text_rows + 1, dtype=torch.long, pin_memory=True)
            self._staging[name] = (held, held.numpy())
            setattr(self, name, torch.zeros(
                text_rows + 1, dtype=torch.long, device=device
            ))
        for name in ("opening_factor",):
            held = torch.zeros(1, dtype=torch.float32, pin_memory=True)
            self._staging[name] = (held, held.numpy())
            setattr(self, name, torch.zeros(1, dtype=torch.float32, device=device))
        for name in ("per_concept_position", "per_concept_decode", "slot_decode",
                     "slot_carried", "per_concept_seeded", "slot_seeded",
                     "per_text_decode", "slot_closed"):
            held = torch.zeros(chunks, dtype=torch.long, pin_memory=True)
            self._staging[name] = (held, held.numpy())
            setattr(self, name, torch.zeros(
                chunks, dtype=torch.long, device=device
            ))
        # The scale each presented row's sum is multiplied by: the reciprocal
        # of the stride where this step averages a whole chunk, and zero where
        # the row's value arrives from the accumulator instead. This is what
        # replaces both the `.mean(1)` and the `if chunks:` branch.
        held = torch.zeros(chunks, dtype=torch.float32, pin_memory=True)
        self._staging["per_concept_scale"] = (held, held.numpy())
        self.per_concept_scale = torch.zeros(
            chunks, dtype=torch.float32, device=device
        )
        self.kept = torch.zeros(max_reqs, dtype=torch.long, device=device)
        self.closing = torch.zeros(chunks, dtype=torch.long, device=device)
        # Where each row of the step keeps its request's state, uploaded once a
        # step like the rest.
        self.slots = torch.zeros(max_reqs, dtype=torch.long, device=device)
        # The step's requests, numbered. A model whose slots are the engine's
        # requests asks for this every step and every group, and an `arange`
        # per ask is a kernel and an allocation per ask.
        self.requests = torch.arange(max_reqs, device=device)
        self.written_lengths: list[int] = []
        self.max_reqs = max_reqs
        self.device = device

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
    ) -> "ConceptRowPlan":
        """The step's pooling, as tensors instead of a loop over requests.

        Everything here was read inside the model's forward out of these same
        Python lists, which a compiler inlines as constants: step two at a
        given width then ran step one's numbers (section 40). The arithmetic is
        the loop's, transcribed once and checked against it over twenty
        thousand randomized layouts by `scripts/h200/rows_agree.py`, including
        an empty request, a prompt whose rows do not divide into whole chunks,
        a decoding request closing beside a prompt, and a padded step.

        The scratch entry is the trick that removes the branches: every text
        row points somewhere, and a row that contributes to no concept -- a
        prompt's tail, a decoding row, padding -- points at one extra row that
        nobody reads. `if begin == end: continue` and `if chunks:` both become
        an index.
        """
        requests = len(bounds) - 1
        decoding_set = set(decoding)
        _, per_text_concept = self._staging["per_text_concept"]
        _, per_text_partial = self._staging["per_text_partial"]
        _, per_text_base = self._staging["per_text_base"]
        _, per_text_before = self._staging["per_text_before"]
        _, per_text_slot = self._staging["per_text_slot"]
        _, per_concept_position = self._staging["per_concept_position"]
        _, per_concept_scale = self._staging["per_concept_scale"]
        # The scratch row for text rows, and the scratch request for
        # partials, across the whole buffer and not merely the rows the engine
        # said this step has. The model pads its rows up to a captured width,
        # so it hands `pool` more rows than `num_actual_tokens`: those extra
        # rows must point somewhere harmless, and leaving them at whatever the
        # previous step wrote is how padding ends up inside a live request's
        # concept. Filling the whole buffer costs one pinned copy of a few tens
        # of kilobytes a step.
        limit = per_text_concept.shape[0]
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
                # A request the step describes and gives no rows: it has
                # finished its prompt and has not been admitted to decoding
                # yet, so the step says nothing about it. Everything below
                # would say something -- seeding its sum from a row of
                # zeros -- and the concept it is waiting to decode from would
                # be gone before the first decode read it. Nothing this step
                # records may mention such a request.
                continue
            if request not in decoding_set:
                # A prompt's trailing positions are a partial chunk to install;
                # a decoding request's sum is the one `pool` just added to, and
                # seeding it would write a zero over it.
                carried.append(request)
            per_text_slot[begin:end] = request
            if request in decoding_set:
                # Every decoding request with a row of its own, not only
                # the ones whose chunk closes here: `row_concepts` copies each
                # one's *stored* concept into its row either way, so each
                # needs its row and its slot recorded.
                #
                # The scheduler admits decoding requests of one phase at a
                # time, so they close together or not at all: `decode_closing`
                # is the whole batch's answer, and when it is true every one of
                # these rows is a closing row.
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
            held, view = self._staging[name]
            view[0] = 1.0 if value else 0.0
            buffer = getattr(self, name)
            buffer[:1].copy_(held[:1], non_blocking=True)
            return buffer[:1]

        def upload(name: str, count: int) -> torch.Tensor:
            held, _ = self._staging[name]
            buffer = getattr(self, name)
            buffer[:count].copy_(held[:count], non_blocking=True)
            return buffer[:count]

        def listed(name: str, values: list[int]) -> torch.Tensor:
            held, view = self._staging[name]
            view[: len(values)] = values
            buffer = getattr(self, name)
            buffer[: len(values)].copy_(held[: len(values)], non_blocking=True)
            return buffer[: len(values)]

        return ConceptRowPlan(
            presented=presented,
            # The whole buffer. `pool` slices these to the rows it is actually
            # given, which is at least `rows` and at most this.
            per_text_concept=upload("per_text_concept", limit),
            per_text_partial=upload("per_text_partial", limit),
            per_text_base=upload("per_text_base", limit),
            per_text_before=upload("per_text_before", limit),
            per_text_slot=upload("per_text_slot", limit),
            # One entry per presented concept row.
            per_concept_position=upload("per_concept_position", max(presented, 1))[:presented],
            per_concept_scale_values=upload("per_concept_scale", max(presented, 1))[:presented],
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
        )

    def offsets(self, values: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """The query offsets, on both sides."""
        count = len(values)
        self.query_start_loc_np[:count] = values
        host = self.query_start_loc_cpu[:count]
        self.query_start_loc[:count].copy_(host, non_blocking=True)
        return self.query_start_loc[:count], host

    def lengths(self, values: list[int]) -> torch.Tensor:
        """The step's context lengths, and a host copy of what was written.

        `written_lengths` is what it says: a builder that needs these on the
        host reads them from here instead of copying `seq_lens` back from the
        device, which synchronizes.
        """
        self.written_lengths = values
        count = len(values)
        self.seq_lens_np[:count] = values
        self.seq_lens[:count].copy_(self.seq_lens_cpu[:count], non_blocking=True)
        return self.seq_lens[:count]

    def request_slots(
        self, count: int, req_idx: "np.ndarray | None" = None
    ) -> torch.Tensor:
        """Where each row of the step keeps its request's state.

        The engine's own answer, `req_idx`: "index of each row's request in the
        runner's request table". Numbering the rows from zero instead is right
        only while the live requests are a prefix of that table in order, which
        the first finished request ends -- and then one request accumulates
        into another's chunk, which shows up as a benchmark in which every
        answer is wrong.

        Staged through the pinned buffer the gathers use, because it is a host
        array and a copy from pageable memory is not the asynchronous copy it
        asks for. Without it -- a dummy step, where the engine numbers nothing
        -- the rows are their own slots.
        """
        if req_idx is None:
            return self.requests[:count]
        # A step the engine dispatched to a full graph has its request count
        # padded up to the graph's width, and `req_idx` is not padded with it:
        # it names the live requests and stops. The rows past them are the
        # engine's padding, and the graph computes them anyway, because a
        # replay runs the shapes the capture had. Their slot must therefore be
        # a row no request owns -- the one past the end, which is why the
        # state is allocated with a row to spare -- or the padding writes its
        # arithmetic into a live request's chunk. Left to the stale contents of
        # this buffer it did exactly that: with four prompts and one finishing
        # early, one of the other three degenerated to a single token repeated
        # from the step the first one left.
        return self.indices(
            "slots", req_idx[:count], pad_to=count, fill=self.max_reqs
        )

    def indices(
        self,
        name: str,
        values: "list[int] | np.ndarray",
        pad_to: int = 0,
        fill: int = 0,
    ) -> torch.Tensor:
        """A gather's indices, staged through pinned memory like the rest.

        `name` says which destination -- and so which staging array -- this
        gather is, because two gathers sharing one array can race.

        `pad_to` asks for a longer run than the values given, with `fill` in
        the rest: a step whose rows the engine padded needs an index for every
        row it will compute, and leaving those to whatever the buffer held
        last step is how padding ends up writing into a live request's state.
        """
        given = len(values)
        count = max(given, pad_to)
        buffer = getattr(self, name)
        held, view = self._staging[name]
        view[:given] = values
        if count > given:
            view[given:count] = fill
        buffer[:count].copy_(held[:count], non_blocking=True)
        return buffer[:count]


class GroupBuffers:
    """Room for the part of a step's description that is one cache group's own.

    A group's block table and its slot mapping are its own, and so is anything
    gathered out of them. Those cannot be shared the way the step's offsets and
    lengths are: two groups writing one buffer would leave both of them reading
    the second one's answer, which is the wrong cache block and not an error.
    """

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
        # Pinned room for an index that has to cross to the device, with a
        # numpy view to write it through. A plain `.to(device)` on a host
        # tensor the allocator handed out is a copy from pageable memory, and
        # that is not asynchronous however it is written: the driver stages it
        # and the host waits, which the engine's sync checker reports as a
        # synchronization inside the step.
        self.crossing_host = torch.zeros(
            max_rows + max_reqs, dtype=torch.int64, pin_memory=True
        )
        self.crossing_rows = self.crossing_host.numpy()
        self.crossing = torch.zeros(
            max_rows + max_reqs, dtype=torch.int64, device=device
        )
        self.max_reqs = max_reqs

    def follow(
        self,
        name: str,
        source: torch.Tensor,
        carrying: list[int],
    ):
        """One per-request field of the step, gathered into a buffer of its own.

        Kept by name because these are the fields the tree's builders read and
        their shapes differ; a field seen for the first time gets its buffer
        then, sized by the field's own width.

        `carrying` arrives as the host's own list because some of these fields
        live on the host and some on the device, and an index must be built on
        the same side as the field it gathers. Handing one side's index to the
        other is a copy either way: to the device it leaves from pageable
        memory, and to the host it reads device memory, which is a
        synchronization in the middle of a step.
        """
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
        # Written once into the pinned row, then read from whichever side the
        # field is on: the host slice directly, or a dense asynchronous copy
        # of it for the device.
        self.crossing_rows[:rows] = carrying
        if source.device.type == "cuda":
            self.crossing[:rows].copy_(
                self.crossing_host[:rows], non_blocking=True
            )
            index = self.crossing[:rows]
        else:
            index = self.crossing_host[:rows]
        torch.index_select(source, 0, index, out=held[:rows])
        return held[:rows]


_BUFFERS: dict[tuple[int, int, torch.device], ClockBuffers] = {}


def shared_buffers(
    max_reqs: int,
    max_rows: int,
    device: torch.device,
    rate: int = 1,
    text_rows: int = 0,
) -> ClockBuffers:
    """One set of buffers for the builders on one clock.

    The engine gives each cache group a builder of its own, and this model has
    eight groups: eight sets of buffers, each written with the same numbers as
    the others on its clock. Shared, they are written once a step, which is
    what lets `in_rows` answer the second group without issuing the first
    one's copies again -- and it is the same memory from one step to the next
    either way, which is what a captured graph requires. The capacities are
    what tells one clock's builders from the other's, since a row of the slower
    clock is `stride` positions of the faster.
    """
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


# The last layout worked out, with the step and the rate it was worked out for.
# One entry, because a step's groups ask one after another and no two steps are
# described at once.
def step_shape(common: CommonAttentionMetadata, rate: int) -> tuple[int, ...]:
    """What makes two descriptions the same step, for the caches that keep one.

    The engine's step counter is not enough on its own: it advances where a
    step is announced, while the engine's batch queue prepares one step's
    inputs while another is in flight, so two descriptions of different steps
    share a counter. Whatever a cache keyed that way holds is then handed to
    the wrong step, and nothing downstream looks wrong -- a recurrence slices
    its output by the other step's token count and returns fewer rows than it
    was given.

    So the counter is taken with the shape: how many requests the step has,
    how many positions, and where its last request ends.
    """
    return (
        current_step(),
        rate,
        common.num_reqs,
        common.num_actual_tokens,
        int(common.query_start_loc_cpu[common.num_reqs]),
    )


_LAYOUT: tuple[tuple[int, ...], ClockLayout] | None = None


def clock_layout(common: CommonAttentionMetadata, rate: int) -> ClockLayout:
    """Each request's rows: where they start, what closes them, how many.

    All of it on the host, from offsets and lengths the engine has already
    copied there, because the answer depends on what each request is doing and
    a step holds few requests.

    Kept by the step the engine says it is describing, so that one answer
    serves every cache group of that step. A step asks this seventy-four times
    -- the engine builds metadata once per cache group, each build asks both
    clocks, and a build reads a step another build derived.
    """
    global _LAYOUT
    # Keyed by the step's shape as well as its counter. The counter alone says
    # "the engine is describing one step", and two descriptions of different
    # steps can carry the same one: the engine runs a batch queue, so it
    # prepares one step's inputs while another is in flight, and the counter
    # advances where a step is announced rather than once per description.
    #
    # A stale layout returned there is not an error anywhere: the plan the
    # model pools with is built from it and the attention metadata from the
    # next one, so the two differ by whatever the steps differ by. It arrives
    # as "the step has 3520 rows and 3552 slots" from a prefill of sixty-four
    # requests, one row per request apart, and only once an engine has served
    # smaller batches first -- which is what makes two descriptions overlap.
    shape = step_shape(common, rate)
    cached = _LAYOUT
    if cached is not None and cached[0] == shape:
        return cached[1]
    if common.seq_lens_cpu_upper_bound is None:
        raise RuntimeError(
            "this model reads the context lengths on the host and the engine "
            "did not provide them"
        )
    # The engine's host copy, not `seq_lens.cpu()`: that reads the device and
    # synchronizes, which drains everything queued behind it once per clock per
    # step, and a profile of a decode step found the card idle for half a
    # millisecond at a time waiting for this build. It is called an upper bound
    # because a draft that is not accepted makes it one; the config hook
    # refuses speculative decoding for this model, so here it is the lengths.
    starts = common.query_start_loc_cpu[: common.num_reqs + 1].tolist()
    lengths = common.seq_lens_cpu_upper_bound[: common.num_reqs].tolist()
    offsets = [0]
    # Per request, where its closing positions are. A prompt of a thousand
    # positions has two hundred and fifty of them, and the card has nothing to
    # run while the host builds them, so they are built as the arange the
    # arithmetic is rather than one Python integer at a time.
    closing_parts: list[np.ndarray] = []
    contexts: list[int] = []
    decoding: list[int] = []
    decode_phase = -1
    before: list[int] = []
    for request, length in enumerate(lengths):
        begin, end = starts[request], starts[request + 1]
        carried = end - begin
        # A prompt handed over in pieces arrives with rows of it closed, and
        # the rows this piece closes continue from there. The scheduler splits
        # on a multiple of the rate, so this count is exact and no chunk is
        # left half summed between two steps.
        before.append((length - carried) // rate)
        if carried == 1 and length > 1:
            # One decoded position: it closes a chunk, or it does not.
            decoding.append(request)
            decode_phase = (length - 1) % rate
            chunks = 1 if decode_phase == rate - 1 else 0
            if chunks:
                closing_parts.append(np.array([begin], dtype=np.int64))
        else:
            # A prompt, or a piece of one: every chunk this step closes has all
            # of its positions here, because a split lands on a multiple of the
            # rate.
            chunks = carried // rate
            if chunks:
                closing_parts.append(
                    np.arange(chunks, dtype=np.int64) * rate + begin + rate - 1
                )
        offsets.append(offsets[-1] + chunks)
        contexts.append(length // rate)
    closing = (
        np.concatenate(closing_parts)
        if closing_parts
        else np.empty(0, dtype=np.int64)
    )
    layout = ClockLayout(
        offsets, closing, contexts, decoding, decode_phase, before
    )
    _LAYOUT = (shape, layout)
    return layout


@dataclasses.dataclass
class _StepWide:
    """The part of a derived step that every cache group of a step shares.

    The engine describes a step once per cache group -- eight times in this
    model -- and those descriptions differ in the block table and the slot
    mapping and in nothing else. So the lists, the offsets and the lengths are
    worked out for the first group and read back for the rest, which is also
    what stops the host issuing the same two copies to the device eight times.

    `step` is the step the engine says it is describing, which is what makes
    two groups' questions the same question; the capture of a graph asks about
    steps whose tensors are the same objects with different contents, so the
    identity of what the answer was made of is not enough to tell them apart.
    Which of the engine's fields hold one entry per request is not kept here: a
    group is given fields of its own, and one that is a tensor for one group is
    None for another.
    """

    # The step this describes, as its counter and its shape. The counter alone
    # says "the engine is describing one step", and two descriptions of
    # different steps carry the same one: the engine runs a batch queue, so it
    # prepares one step while another is in flight, and the counter advances
    # where a step is announced rather than once per description. Keyed by the
    # counter alone, the second description is handed the first's fields --
    # including `num_actual_tokens`, which the recurrence slices its output by,
    # so a tower returns fewer rows than it was given and the attention after
    # it refuses the step: "3520 rows and 3552 slots" from a prefill of
    # sixty-four requests.
    step: tuple[int, ...]
    rate: int
    buffers: ClockBuffers
    carrying: list[int]
    whole: bool
    fields: dict


# The fields a derived step states for itself, which are therefore not followed
# from the engine's: some of them are as long as the step's tokens, which on a
# decode step is also the request count.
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
        # A length, so it is converted and not merely gathered. The engine's
        # GDN builder decides whether a request has a recurrent state to read
        # by comparing it against the step's query lengths -- `no_prior_state =
        # seq_lens_cpu_upper_bound <= query_lens`. Carried in text positions
        # while the query lengths are in rows, that comparison answers a
        # question about neither clock, and the request whose first row it
        # misclassifies reads a state page nobody wrote for it.
        "seq_lens_cpu_upper_bound",
    }
)

# The one name `_STATED` lists that `in_rows` sets after the fields are built,
# because it is the only one that differs between the cache groups of a clock.
_LATER = frozenset({"slot_mapping"})


def _stated_in_full(fields: dict) -> None:
    """Every field this clock states for itself is stated on every path.

    A name in `_STATED` is one `_per_request` does not carry from the
    engine's description. Stated on one path and not another, it keeps the
    engine's own array on that path -- as long as the engine's requests, while
    the rest of the description is as long as this clock's -- and the
    disagreement arrives from inside the tree's builder as an in-place
    operation between two shapes, naming neither the field nor the step. Both
    paths through `_step_wide` are checked here, which is where adding a name
    to `_STATED` is remembered.
    """
    missing = _STATED - _LATER - fields.keys()
    if missing:
        raise RuntimeError(
            f"this clock states {sorted(_STATED)} for itself, and this path "
            f"leaves {sorted(missing)} unstated: the engine's own array would "
            "stay, at the engine's request count"
        )


_STEP_WIDE: _StepWide | None = None


def _step_wide(
    common: CommonAttentionMetadata,
    layout: ClockLayout,
    rate: int,
    buffers: ClockBuffers,
) -> _StepWide:
    """This step's description in rows, worked out once for all its groups."""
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
        # Nothing on this clock. The towers that read this step will not run,
        # so one row of one request is a description of the right shape and the
        # right emptiness, where none at all is one a builder cannot read.
        query_start_loc, query_start_loc_cpu = buffers.offsets([0, 1])
        fields = {
            "num_reqs": 1,
            "query_start_loc": query_start_loc,
            "query_start_loc_cpu": query_start_loc_cpu,
            "seq_lens": buffers.lengths([1]),
            # Stated on both paths, because a name in `_STATED` is one that
            # `_per_request` does not carry: stated on one path only, the
            # other keeps the engine's own array, and a field as long as the
            # engine's requests meets a field as long as this clock's in an
            # in-place `&=` inside the tree's builder.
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
            fields=fields,
        )
        return held
    counts = [
        offsets[request + 1] - offsets[request] for request in carrying
    ]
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
        # The host's copy of the same lengths. An upper bound is all the engine
        # asks for, and these are exact.
        "seq_lens_cpu_upper_bound": buffers.seq_lens_cpu[: len(contexts)],
        "num_actual_tokens": layout.offsets[-1],
        "max_query_len": max(counts, default=1),
        "max_seq_len": max(contexts, default=0),
        # The engine's positions are text positions, and this step is counted
        # in rows, so they are not carried: a backend that reads them would be
        # reading one clock's numbers through the other's description. None
        # says so. A backend on this clock that comes to need them converts
        # them here, where every other field of the step is converted.
        "positions": None,
    }
    _stated_in_full(fields)
    _STEP_WIDE = held = _StepWide(
        step=shape,
        rate=rate,
        buffers=buffers,
        carrying=carrying,
        # Whether the step's requests are all of them. Under phase alignment a
        # decode step either closes a chunk for every request or for none, so
        # this is the ordinary case, and in it the compaction is the identity:
        # nothing needs gathering and the engine's own per-request tensors can
        # be passed through as they are.
        whole=len(carrying) == common.num_reqs,
        fields=fields,
    )
    return held


def presented_rows(common: CommonAttentionMetadata, layout: ClockLayout, rate: int) -> int:
    """How many rows this clock presents: the chunks the step's pieces close.

    A step's rows are the sum of each request's whole chunks, and a graph is
    keyed by the step's width in text. The two agree only because of how a
    piece is cut: `Scheduler._concept_aligned_split` gives a prompt a whole
    number of chunks and hands its trailing positions over one at a time, so a
    piece of `L` positions closes exactly `L / rate` chunks and a step of such
    pieces closes `width / rate`.

    Where that does not hold the step runs without a graph rather than being
    made to fit one. Two cases do not hold, and the runner tests for both:
    a step carrying a prompt beside a decoding request, whose rows are the
    prompt's chunks plus one per decoder that closes, which the width does not
    say (`_carries_both_kinds`); and a step whose width is padded up to a
    captured one, where the graph pools chunks the step does not have
    (`_prompt_rows_follow_tokens`). Four requests each on a trailing position
    are the same case: four rows of width closing nothing.

    So this reports the truth and nothing here pads. A count that a graph was
    keyed by rather than one the step closes would put the two sides of a
    recurrent layer in contradiction: it wants one state page per request and
    the request lengths to sum to the step's rows, and a row belonging to no
    request cannot do both -- it arrives as "`ssm_state_indices` must have
    shape [B]" or as a broadcast of a request count onto a row count.
    """
    return layout.offsets[-1]

def in_rows(
    common: CommonAttentionMetadata,
    layout: ClockLayout,
    rate: int,
    buffers: ClockBuffers,
    group: GroupBuffers,
    block_size: int | None = None,
) -> CommonAttentionMetadata:
    """The step as this clock's rows, rather than as the text's positions.

    Asked for seventy-four times in a step, and the answer is the same answer
    for every cache group but the group's own slot mapping, so the rest of it
    is worked out once -- see `_StepWide`. What is left here is that mapping
    and the fields a step not carrying all of its requests has to gather.
    """
    shared = _step_wide(common, layout, rate, buffers)
    stated = dict(shared.fields)
    carrying, closing = shared.carrying, layout.closing
    if not carrying:
        # One request of one row, for a step this clock has no work in: three
        # steps in four, since a decode step closes a chunk for every request
        # or for none and only one phase in `rate` closes. What it hands over
        # is a view of the step's first request wherever it can be -- the same
        # numbers a gather would have copied, with no kernel between two graph
        # replays to launch them.
        stated["slot_mapping"] = common.slot_mapping[:1]
        for name, value in _per_request(common):
            stated[name] = value[:1]
        return dataclasses.replace(common, **stated)

    slot_mapping = common.slot_mapping
    if block_size is not None:
        if block_size % rate:
            raise RuntimeError(
                f"a block of {block_size} positions does not hold a whole "
                f"number of {rate}-position rows"
            )
        # A slot is a block's base position plus an offset into it, and the row
        # it belongs to is the same block's base counted in rows plus that
        # offset divided by the rate. Because a block holds a whole number of
        # rows, that is the slot itself divided by the rate: writing the slot as
        # `block * block_size + offset`, the base contributes
        # `block * block_size / rate` exactly and the offset contributes
        # `offset // rate`, and their sum is `slot // rate` since `slot % rate`
        # is `offset % rate`. One kernel, where the three terms were four.
        if np.array_equal(closing, np.arange(closing.shape[0])):
            # Every request closes a chunk with its first carried position,
            # which is the aligned decode step: the gather is the identity and
            # a view of the step's own slots is the answer.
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
            # The engine padded this step's requests up to the width of the
            # graph it dispatched to, and the layout above counted only the
            # live ones. The graph will write as many rows as its capture had,
            # so the rows past the live ones must say "no request owns this"
            # -- which the writing kernel skips -- and not keep the concept
            # slot some live request had here on an earlier step, which is
            # the padding's arithmetic landing in that request's pages.
            group.slots[rows : common.num_reqs] = -1
        slot_mapping = group.slots[:rows]
    # The rows the step presents but does not close, on either path. The engine
    # pads a step's positions up to the width of the graph it dispatches to
    # while the layout counts only the real ones, and on the text clock those
    # two differ by the padding itself: a step of 1046 positions whose two
    # requests hold 1044 of them has 1044 slots and 1046 rows, which is the
    # "1046 rows and 1044 slots" that `encoder.layers.3.attention` raised.
    #
    # Padding belongs to no request, so its slot is -1: the store passes over
    # it, and the rows past the real ones keep nothing another request left
    # there. This has to happen whether or not the caller converts slots by a
    # block size -- the group whose block size is None is the one the fault
    # appeared in.
    stated["slot_mapping"] = slot_mapping

    # Every field that holds one entry per request follows the same requests,
    # and the tree's builders read several of them -- a bound on the context
    # lengths, a flag per request for whether it is prefilling. They are found
    # by length rather than by name so that a field added upstream is carried
    # too.
    if not shared.whole:
        for name, value in _per_request(common):
            stated[name] = (
                group.follow(name, value, carrying)
                if isinstance(value, torch.Tensor)
                else value[carrying]
            )
    return dataclasses.replace(common, **stated)


def carried_requests() -> list[int]:
    """Which of the step's requests this clock carries, in the step's order.

    The engine hands a builder some things through the step's description, which
    `in_rows` restates, and others by writing them on the builder object, which
    it cannot see. Those have to be gathered by the same requests, and this is
    how a builder asks which they were. Read from the one description this
    clock built for this step, so the two cannot disagree.
    """
    held = _STEP_WIDE
    # The record's key carries the step's shape as well as its counter, because
    # two descriptions of different steps share a counter; the counter is its
    # first entry, and that is what this can check. What it cannot check is
    # that the shape is this builder's, which is why the record is read rather
    # than any of its callers keeping one.
    if held is None or held.step[0] != current_step():
        raise RuntimeError(
            "no description of this step on this clock: `carried_requests` "
            "answers for the step `in_rows` last described, and must be asked "
            "after it"
        )
    # A step with no work on this clock is described as one request of one row
    # -- a description of the right shape and the right emptiness, where none
    # at all is one a builder cannot read -- and every per-request field of it
    # is the first request's. So the answer here is the first request too, not
    # nothing: a field gathered by nothing has no rows, and the builder then
    # copies it into the one row it was told to expect.
    return held.carrying or [0]


def _per_request(common: CommonAttentionMetadata):
    """The engine's fields that hold one entry per request, with their values.

    Found by length rather than by name, so that a field added upstream is
    carried too, and found again for every group, because the engine gives a
    group fields of its own: one that is a tensor for one group is None for
    another, and a name remembered from the first group is then subscripted on
    nothing.
    """
    for field in dataclasses.fields(common):
        if field.name in _STATED:
            continue
        value = getattr(common, field.name)
        if isinstance(value, (torch.Tensor, np.ndarray)) and value.shape[
            :1
        ] == (common.num_reqs,):
            yield field.name, value
