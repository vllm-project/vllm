# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where each request stands in its chunk, and how a step divides by it.

A concept is the mean of a whole chunk of encoder outputs, so the step that
closes a chunk needs what the previous `stride - 1` steps produced. A full
prefix recomputes that by reshaping and averaging; a decode step cannot, so each
request carries a running sum over the chunk it is in, which is cleared when a
chunk starts and divided when it closes. There is one such sum per pooled
source: the predictor's input, and each cross-MUDD source the predictor reads,
since those are pooled the same way.

A concept also outlives the step that produced it, because the `stride - 1`
positions after a chunk closes read it again. With one phase per batch this is
simpler than it sounds: across a chunk every position reads the concept of that
chunk, which is always the most recent one the request produced. So nothing is
addressed by concept position and nothing is searched for. Each request keeps
one current concept and one current bank, overwritten on the step that closes.

Neither structure is addressed by where a request sits in the step, and both
are fixed in size, which is what keeps a step capturable: every read and write
is at a fixed address with a fixed shape, and whether a step clears,
accumulates or divides is decided from the step's phase on the host, not from a
predicate on the device. The running sum is kept by the seat the engine gave
the request, because it belongs to the request alone. The stored concept is
kept by the page the engine put that request's state on, because it belongs to
a prefix and is shared with every request having the same one.

Public classes

`ChunkAccumulator` holds the running sums. Interface: constructed with the
number of pooled sources, the hidden width, the request capacity, the stride,
the dtype and the device; `advance(sources, starting)` takes a step of one row
per request and returns the chunks' means, `add(sources, slots)` adds
particular requests' rows for a step that carries prompts, `mean()` divides
every slot's sum for a step that chooses its rows, `scale(slots, factor)`
multiplies them by a factor held
on the device -- zero to start a chunk again, one to keep it, so a caller need
not branch on whether this step opens one -- and `seed(slots, partial)`
installs what a prefill left unfinished. Principle: the decode path is one kernel that does
not branch on the phase -- the phase reaches it as a number -- so a step's
kernels are the same kernels whatever the phase, which is what would let one
captured graph serve all the phases that close no chunk.

`CurrentConcept` holds what the decoder reads. Interface: constructed with the
concept store layer; `seed(pages, concept, bank)` stores what a closing step
produced and `read_pages(pages)` returns what is held. Principle: the pages are
the engine's, so a request that resumes from a cached prefix reads the concept
that prefix left rather than whatever its seat held -- which is what makes
prefix caching correct for this model.

`ConceptState` is the whole of it, and what the model holds: the two
structures above plus the arithmetic that decides, for one step, which chunks
close in it and what is carried past it. Interface: `empty_rows()` returns one
row of zeros shaped like a concept and a bank, for a step that closes no chunk,
so its caller hands the same kinds of tensor on every step; `pool(sources,
positions, step)` divides a step that carries prompts and returns a `StepRows`;
`accumulate(phase, sources, rows, slots)` does the same for a step of one
position per request, returning the closed chunks or None; `store(rows,
concepts, banks, pages)` leaves each request what the next step continues from;
`write(concept, bank, pages)` is the decode path's equivalent;
`row_concepts(...)` and `read(rows, positions, pages, padding)` say which
concept each text row of the step reads. `StepRows` is what `pool` returns, and its fields
are described where it is defined.
Principle: a row whose first chunk has not closed reads nothing, and that rule
is applied in one place, so that a path cannot be written which forgets it.
Second principle: nothing here is indexed by where a request sits in the step.
The running sum is kept by the seat the engine gave the request, and the stored
concept by the page the engine put that request's state on; a request's row
index agrees with neither once any request has finished.

Usage, for a step of one position per request:

    slots = step.request_slots[:rows]
    pages = store.pages[:rows]
    pooled = state.accumulate(phase, sources, rows, slots)
    if pooled is not None:
        state.write(concept_of(pooled), bank_of(pooled), pages)
    concept, bank = state.read(rows, positions, pages)

and for a step that carries prompts:

    rows = state.pool(sources, positions, step)
    concepts, banks = predicted(rows) if rows.pooled.shape[0] else (None, None)
    state.store(rows, concepts, banks, store.pages)
    concept, bank = state.row_concepts(rows, concepts, banks, positions,
                                       store.pages)
"""

from dataclasses import dataclass

import torch

from ..nvidia.clock_metadata import ConceptRowPlan
from ..nvidia.concept_mla import NCPConceptMLAMetadata
from ..nvidia.concept_store import NCPConceptStore
from ..nvidia.ops import chunk_kernels as chunk
from .clock import closes, concept_index, starts


class ChunkAccumulator:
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
        # Where `advance` writes the chunks' means, allocated once because a
        # captured step writes to one address.
        self.pooled = torch.zeros(
            (max_requests, num_sources, hidden_size),
            dtype=dtype,
            device=device,
        )
        self.dtype = dtype

    def advance(
        self, sources: torch.Tensor, starting: bool, slots: torch.Tensor
    ) -> torch.Tensor:
        """Add a step of one row per request, and return the chunks' means.

        `starting` says this step begins a chunk, which reaches the kernel as
        a number rather than as a branch, so that a step's kernels are the same
        kernels in every phase -- the number is an argument, which a graph
        freezes along with everything else it captures, so the graphs are still
        one per phase.

        `slots` says which request each row belongs to. Reading the sums by row
        instead was a fault: the engine keeps a request in one slot for its
        lifetime and a step carries the live requests, so once any request has
        finished the live ones are a subset of the slots and not a prefix of
        them, and one request's positions then pool into another's chunk.
        That shows up as a benchmark in which every answer is wrong and two
        questions share one answer.
        """
        chunk.advance(
            self.sums, sources, starting, self.pooled, self.stride, slots
        )
        return self.pooled[: sources.shape[0]]

    def scale(self, slots: torch.Tensor, factor: torch.Tensor) -> None:
        """Multiply these requests' sums by a factor held on the device.

        A reset is `factor` zero and keeping the sum is `factor` one, which is
        what lets the caller stop branching on a host boolean: whether a step
        opens a new chunk is a per-step fact, and a per-step fact read inside
        the forward is folded into the compiled code (section 40). As a tensor
        it is a value the compiler guards rather than a constant it bakes.
        """
        self.sums[slots] *= factor.to(self.sums.dtype)

    def add(self, sources: torch.Tensor, slots: torch.Tensor) -> None:
        """Add particular requests' rows to the chunks they belong to.

        This is for a step that carries prompts, where the rows belong to
        requests the step chose rather than to the batch in order; the slots
        are distinct, so it is an indexed add and not a scatter. A step of one
        position per request uses `advance`, which is one kernel.
        """
        self.sums[slots] += sources.to(torch.float32)

    def mean(self) -> torch.Tensor:
        """Every slot's sum divided by the stride.

        For a step that carries prompts, where the rows that close a chunk are
        chosen rather than the batch in order. The decode path takes its means
        from `advance`, which writes them as it accumulates.
        """
        return (self.sums * (1.0 / self.stride)).to(self.dtype)

    def seed(self, slots: torch.Tensor, partial: torch.Tensor) -> None:
        """Install a prefill's trailing partial chunk for the requests it covered.

        A prompt rarely ends on a chunk boundary, so the positions after its
        last complete chunk have been encoded but not yet averaged. Their sum
        belongs to the chunk that the first decode steps will finish, so it is
        written here rather than accumulated again.
        """
        self.sums[slots] = partial.to(torch.float32)


class CurrentConcept:
    """What the decoder reads, in the pages the engine owns.

    The two tensors are the concept store layer's, which means the engine
    allocates them, migrates them between pages at a block boundary and shares
    them between requests that share a prefix. That is the whole of this
    model's part in prefix caching: a request resuming from a hit reads the
    concept the prefix left on the page it resumes from, instead of whatever
    its seat held.

    Indexed by page, never by seat. The page a request is on is the engine's
    aligned state index for the concept group, written into the layer's own
    buffer each step by its metadata builder.
    """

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
        """Install the last complete chunk's concept and bank."""
        self.concept[pages] = concept
        self.bank[pages] = bank

    def read_pages(
        self, pages: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The concept and bank held on particular pages."""
        return self.concept[pages], self.bank[pages]


@dataclass
class StepRows:
    """What one step's rows add up to, as its pooling worked out.

    `pooled` are the chunks whose concept this step computes, with
    `pooled_positions` giving each one's index within its own request.
    `text_base` says, for every text row, where its request's chunks begin in
    `pooled`, so that a row can find its own, and `row_slots` which request each
    row belongs to, for the rows whose concept is a stored one. `partial` is
    each request's trailing sum, and `prefill_last` which pooled row is a
    prompt's last.
    `decode_rows` and `decode_slots` are the step's decoding requests, and
    `slot_closed` are the decoding requests whose chunk closes in this step.
    """

    pooled: torch.Tensor
    pooled_positions: torch.Tensor
    text_base: torch.Tensor
    row_before: torch.Tensor
    row_slots: torch.Tensor
    partial: torch.Tensor
    # The concept rows each prompt closes last, the decoding requests' first
    # text rows, and the requests those belong to.
    prefill_last: torch.Tensor
    decode_rows: torch.Tensor
    decode_slots: torch.Tensor
    # The requests whose trailing sum is installed, and the request each
    # closing row belongs to. Present only on the planned path: `store` built
    # both of these with a list comprehension and a `torch.tensor(...)` per
    # step, which is a host read and an allocation inside the forward.
    slot_carried: torch.Tensor
    slot_seeded: torch.Tensor
    # Where each decoding request's concept sits among this step's concept
    # rows. Distinct from `decode_rows`, which is the same requests' first text
    # row: one indexes concept rows and the other text rows.
    per_concept_decode: torch.Tensor
    # One element: how much of this step's closing concept to install. The
    # boolean it replaces was the last per-step fact the forward read.
    # The decoding requests whose chunk closes here, paired with
    # `per_concept_decode`; empty when none does.
    slot_closed: torch.Tensor
    # The step's accumulator slot per request, from the plan.
    request_slots: torch.Tensor



class ConceptState:
    """The two structures above, and the division of a step between them."""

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
        """A step of one position per request, added to the chunks it is in.

        The phase decides all three of what this does: it clears the sums when
        a chunk starts, it always adds, and it divides only when a chunk
        closes. None means no chunk closed, which is `stride - 1` steps in
        every `stride`.
        """
        pooled = self.accumulator.advance(
            sources, starts(phase, self.stride), slots
        )
        if not closes(phase, self.stride):
            return None
        return pooled[:rows]

    def write(
        self, concept: torch.Tensor, bank: torch.Tensor, pages: torch.Tensor
    ) -> None:
        """What a closing decode step leaves for the steps after it.

        By page: the store is the engine's, and the page a request is on is
        where a request that resumes from a cached prefix will look.
        """
        self.current.seed(pages, concept, bank)

    def read(
        self,
        rows: int,
        positions: torch.Tensor,
        pages: torch.Tensor,
        padding: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The concept each row of a decode step reads, from its own page."""
        return self._unclosed_read(
            self.current.read_pages(pages), positions, padding
        )

    def _unclosed_read(
        self,
        held: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        padding: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """What is held, with the rows that have no concept zeroed.

        A text position reads the concept of chunk `(p + 1) // stride - 1`,
        which for the first `stride - 1` positions of a sequence is -1: no
        chunk has closed and the position has no concept. What the page holds
        then belongs to whichever request had it, so this is not a detail -- it
        is one sequence reading another's concept.

        A padded row has no concept for a different reason: it owns no request,
        so the page it was given is the block pool's null block, which holds
        whatever the last thing to write there wrote. Its own position says
        nothing -- the engine does not promise to clear it -- so the step's
        padding mask is what says so. `None` means the step has no padding.
        """
        concept, bank = held
        _, exists = concept_index(positions, self.stride)
        if padding is not None:
            exists = exists & ~padding[: exists.shape[0]]
        return (
            torch.where(exists.unsqueeze(-1), concept, 0.0),
            torch.where(exists.view(-1, 1, 1), bank, 0.0),
        )

    def empty_rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        """A step that closes no chunk, as no concept rows at all.

        Shaped from the store's own buffers, which is where they are headed,
        so a caller need not know how wide a concept or a bank is. The
        emptiness is the signal: the plan's concept-row indices are empty on
        exactly these steps, so every gather is a no-op, and `row_concepts`
        reads the store for every row because there is nothing else to read.
        A shape, which a compiler guards, rather than a flag it would inline.
        """
        return (
            self.current.concept.new_zeros((0,) + self.current.concept.shape[1:]),
            self.current.bank.new_zeros((0,) + self.current.bank.shape[1:]),
        )

    def pool(
        self,
        sources: torch.Tensor,
        positions: torch.Tensor,
        step: NCPConceptMLAMetadata | None,
    ) -> "StepRows":
        """What each request of this step contributes to its concepts.

        A step holds, per request, either a whole prompt or one decoded
        position, and the engine mixes the two freely. A prompt's chunks are
        averaged here, because every position of them is present. A decoded
        position is added to its request's running sum instead, and when that
        sum completes a chunk it becomes a concept row like any other.

        Which requests are which, and how many concepts each contributes, is
        read off the step rather than worked out again: the metadata builder
        decided it when it described this step to the attention backends, and
        two answers that disagreed would have the model compute rows the
        backends have no place for.
        """
        stride = self.stride
        rows = sources.shape[0]
        plan = getattr(step, "rows", None) if step is not None else None
        if plan is None:
            # The engine's memory probe is the one step the builder never
            # describes, so its plan is produced here from the same fields.
            # A second producer of a plan, not a second way of pooling.
            plan = ConceptRowPlan.for_probe(rows, stride, sources.device)
        if plan.per_text_concept.shape[0] < rows:
            # The plan and the attention backends come from one layout, and
            # this is what catches the two drifting apart: the model pads its
            # rows up to a captured width, so the count is a bound rather than
            # an equality.
            raise AssertionError(
                f"the plan describes {plan.per_text_concept.shape[0]} text "
                f"rows and this step has {rows}"
            )
        # The decoding requests' running sums, brought up to date before any
        # row made of them is read. Opening their chunk scales the carried sum
        # to nothing and closing it scales the mean that is kept, both from
        # one-element tensors, so nothing here is a question about this step
        # answered on the host.
        slots = plan.request_slots[plan.slot_decode]
        self.accumulator.scale(slots, 1.0 - plan.opening_factor)
        self.accumulator.add(sources[plan.per_text_decode], slots)
        # By slot, not by request. The accumulator is kept per slot for a
        # request's whole life, while `slot_closed` says which requests of
        # this step close a chunk; the two agree only while the live requests
        # are a prefix of the slots in order, which stops being true the first
        # time a request finishes.
        averaged = self.accumulator.mean()[plan.request_slots[plan.slot_closed]]

        # The concept rows: one scatter-add of the step's text rows into a
        # buffer with a scratch row at the end, then a scale that is the
        # reciprocal of the stride where a whole chunk is averaged here and
        # zero where the row's value belongs to the accumulator. A row that
        # feeds no concept -- a prompt's tail, a decoding row, padding --
        # points at the scratch row, which is then dropped; that is what
        # leaves this free of conditionals.
        # Summed in float32, like the accumulator that holds the same quantity
        # across steps, and for the same reason. `index_add_` on this device
        # accumulates with atomics, so the order the rows of one chunk are
        # added in is not fixed; bfloat16 keeps eight mantissa bits, so two
        # orders round the same four rows to adjacent representable values.
        # That is one part in 256 on the predictor's input, and the gate it
        # feeds exponentiates what it is given, over twenty-four recurrent
        # layers -- enough to change the token. A narrower sum is visible as
        # two requests with identical prompts answering differently while the
        # encoder's rows stay equal to the bit: the width of this sum is what
        # stands between an atomic order and an answer.
        width = sources.shape[1:]
        held = sources.new_zeros(
            (plan.presented + 1,) + width, dtype=torch.float32
        )
        held.index_add_(0, plan.per_text_concept[:rows], sources.float())
        scale = plan.per_concept_scale_values.view((-1,) + (1,) * len(width))
        gathered = (held[: plan.presented] * scale.to(held.dtype)).to(
            sources.dtype
        )
        gathered = gathered.index_copy(0, plan.per_concept_decode, averaged)

        # Each request's trailing sum, the same way, with its own scratch
        # request for the rows that belong to no tail, and in float32 for the
        # reason above: this sum becomes a later step's concept.
        tail = sources.new_zeros(
            (plan.requests + 1,) + width, dtype=torch.float32
        )
        tail.index_add_(0, plan.per_text_partial[:rows], sources.float())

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
        )

    def store(
        self,
        rows: "StepRows",
        concepts: torch.Tensor | None,
        banks: torch.Tensor | None,
        pages: torch.Tensor,
    ) -> None:
        """Leave each request what the next step continues from.

        A prompt leaves its trailing partial sum and its last complete
        concept; a decoding request whose chunk closed leaves the concept this
        step computed for it. Both are what the decode path reads next.

        `concepts` is None for a step that closed no chunk, which leaves the
        partial sums and the clearing below and nothing else -- the two lists
        that pick rows out of `concepts` are empty exactly then.
        """
        # Only the prompts: a prompt's trailing positions are a partial chunk
        # to install, while a decoding request's sum is the one `pool` has just
        # added this step's position to, and its row of `partial` is the zero
        # it was allocated as. Seeding every slot would write that zero over
        # the sum, which costs nothing in a step that carries only prompts --
        # there is no such request -- and in a step that also decodes loses
        # every position of the chunk so far.
        # Each prompt's trailing partial chunk, installed for the requests
        # that carry one. A decoding request's sum is the one `pool` has just
        # added this step's position to, and its row of `partial` is a zero,
        # so seeding it would lose the chunk so far: the builder leaves those
        # requests out of `slot_carried` rather than this code testing for
        # them.
        self.accumulator.seed(
            rows.request_slots[rows.slot_carried],
            rows.partial[rows.slot_carried],
        )
        # Each prompt's last closing concept, for the requests that closed one.
        # A prompt that closed none writes nothing and needs no clearing: a row
        # whose first chunk has not closed reads zeros whatever the page holds,
        # which `_unclosed_read` is the one place that decides.
        self.current.seed(
            pages[rows.slot_seeded],
            concepts[rows.prefill_last],
            banks[rows.prefill_last],
        )
        # Each decoding request's concept, which sits where its offset says
        # exactly as a prompt's does. Both arrays are empty on a step that
        # closes nothing, so this installs nothing there without asking.
        self.current.seed(
            pages[rows.slot_closed],
            concepts[rows.per_concept_decode],
            banks[rows.per_concept_decode],
        )

    def row_concepts(
        self,
        rows: "StepRows",
        concepts: torch.Tensor | None,
        banks: torch.Tensor | None,
        positions: torch.Tensor,
        pages: torch.Tensor,
        padding: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The concept each text row of this step reads.

        A prompt's row reads the chunk its own position falls after. That
        chunk is one this step closed, unless the prompt is a piece of one the
        engine handed over and the row is among the first positions of the
        piece: the chunk before a split is the request's last complete one, so
        what those rows read is the store, which is where a decoding row reads
        from too. A decoding row reads its request's stored concept, this
        step's if its chunk just closed and an earlier step's if not. And when
        `concepts` is None no chunk closed in this step at all, so every row
        reads what its own request has stored.
        """
        # Through the step's own mapping: `row_slots` says which request of
        # the step a row belongs to, and `pages` which page that request's
        # state is on. The probe's rows all name request zero, whose page is
        # the null one, so the gather is the same arithmetic there.
        stored = self.current.read_pages(pages[rows.row_slots])
        if concepts.shape[0] == 0:
            # This step closed no chunk, so every row's concept was completed
            # by an earlier step and is in the store.
            return self._unclosed_read(stored, positions, padding)
        index, _ = concept_index(positions, self.stride)
        index = (index + rows.text_base).clamp(
            min=0, max=max(concepts.shape[0] - 1, 0)
        )
        concept, concept_bank = concepts[index], banks[index]
        # Unconditionally, rather than when some row needs it: asking whether
        # any does reads a device tensor on the host, and a step pays for that
        # question whether or not the answer is yes.
        carried_over = concept_index(positions, self.stride)[0] < rows.row_before
        concept = torch.where(carried_over.unsqueeze(-1), stored[0], concept)
        concept_bank = torch.where(
            carried_over.view(-1, 1, 1), stored[1], concept_bank
        )
        # A decoding row reads its request's stored concept rather than one
        # of this step's: unconditionally, because an empty index makes the
        # copy a no-op, and the rows and slots arrive as tensors beside the
        # layout.
        theirs, theirs_bank = self.current.read_pages(pages[rows.decode_slots])
        concept = concept.index_copy(0, rows.decode_rows, theirs)
        concept_bank = concept_bank.index_copy(0, rows.decode_rows, theirs_bank)
        return self._unclosed_read((concept, concept_bank), positions, padding)

