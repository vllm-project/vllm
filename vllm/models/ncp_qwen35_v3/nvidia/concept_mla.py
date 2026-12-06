# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The attention backend for a cache that stores one state per several tokens.

A cache whose spec declares `tokens_per_state` above one is written from its own
block table rather than from a slot mapping the engine precomputes, so a backend
is what turns a step's text positions into the rows of that table. This backend
does that and nothing else: it divides by the stride, builds the metadata, and
hands the result to the same MLA kernels the text clock uses. It is registered
by name at import, so no enum in the engine has to list it.

The metadata also carries what the step as a whole is, which the model needs and
cannot work out without reading device memory: whether it is a pure decode, and
which cache slot each request owns. Both follow from the engine common metadata
the builder already receives, so deriving them here keeps the model free of
engine plumbing and free of synchronizations. The step phase is not here: it
decides which graph runs, so it travels on the batch descriptor instead.

Graphs are captured for single-token decode batches only, which is what
`UNIFORM_SINGLE_TOKEN_DECODE` declares. That is the right level twice over: a
prefill's shapes vary with the prompt so there is nothing to reuse, and a step
mixing prefill with decode would hold several phases at once, which this model
does not allow. Declaring it leaves the engine to keep those batches eager
instead of this model having to refuse them.

Public classes

`NCPConceptMLABackend` is the backend the engine resolves by name. Interface:
the `AttentionBackend` static interface, with `get_name()` returning
"NCP_CONCEPT_MLA", `get_builder_cls()` returning the builder below, and
`customize_spec(spec)` returning what one text position of this attention
costs in the cache -- one head of `page_row_slots`, which the platform needs
before any layer exists and cannot read off the model's head count.
Principle: the backend adds a block-table transform, prices a position, and
reuses the tree's MLA kernels; it carries no attention math of its own.

`NCPConceptMLAMetadata` is what a step hands the layers and the model.
Interface: the block table, slot mapping, sequence lengths and longest context
for this layer's rows, plus `pure_decode`, `request_slots`, the layout, and on a
prefill step the lengths and query offsets on the host and `prefill` on the
device -- which requests each attention call covers and the lengths it wants,
so the layers read one plan rather than each building its own.
The slots a step writes are the engine's own, from blocks the engine
allocated, so they lie inside the cache it allocated them from; what a layer
checks is their count, which is free, and not their highest value, which costs
a read back from the device. Principle: whatever a layer needs per step is
computed once for the step, because the layers share this object and a copy or
a read-back inside their loop is paid once per layer.

`NCPConceptMLAMetadataBuilder` builds it. Interface: the standard builder
constructor; `build(common_prefix_len, common_attn_metadata, fast_build)`
returns the metadata. Principle: the stride comes from the spec's
`tokens_per_state`, never from a configuration read at build time, so the cache
and the backend cannot disagree about the rate.

Usage

    AttentionBackendEnum.register(
        "NCP_CONCEPT_MLA", f"{__name__}.NCPConceptMLABackend"
    )
    metadata = get_forward_context().attn_metadata[layer_name]
    if metadata.pure_decode:
        ...
"""

from dataclasses import dataclass, replace
from typing import ClassVar

import os

import torch

from vllm.config import get_current_vllm_config
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

from .clock_metadata import (
    ClockLayout,
    ConceptRowPlan,
    GroupBuffers,
    clock_layout,
    presented_rows,
    in_rows,
    shared_buffers,
)
from . import latent_mla
from .latent_mla import PREFILL_GROUP_TOKENS, PrefillPlan, plan_prefill


@dataclass
class NCPConceptMLAMetadata:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    max_seq_len: int
    pure_decode: bool
    # How many positions the engine handed the model, which on a step it
    # dispatched piecewise is padded up to a captured width while the step's
    # requests are not padded.
    padded_tokens: int
    # How many rows this clock presents, which is the text width divided by the
    # rate on a step carrying prompts: see `presented_rows`. The model pads its
    # pooled rows up to this, so that one text width means one shape however
    # the width is divided among requests.
    concept_rows: int
    request_slots: torch.Tensor
    # Host-side, and only on a prefill step: a prefill reads one request at a
    # time, so it needs its lengths where the loop runs. A decode step never
    # reads these and never pays the copy.
    seq_lens_cpu: torch.Tensor | None
    query_start_loc_cpu: torch.Tensor | None
    # The same offsets in text positions, which is what the model needs to
    # pool a chunk: a step can carry several prefilling requests, and a chunk
    # of positions belongs to one of them. Pooling the step's rows as one
    # sequence would average across a request boundary.
    text_query_start_loc_cpu: torch.Tensor | None
    # How this step was read: which requests carry a prompt, which carry one
    # decoded position, and how many concepts each contributes. The model pools
    # by this rather than working it out again, so that the rows it computes
    # and the rows this metadata describes cannot come to differ.
    layout: ClockLayout | None
    # The step's pooling, as tensors (section 42). None on a step with no
    # layout -- a profiling step -- where the model's loop is correct by
    # construction: one synthetic request, and nothing that varies per step.
    rows: "ConceptRowPlan | None"
    # Which requests a prefill step attends together, and the cumulative
    # lengths those calls want, on the device and written in one transfer for
    # the whole step. The alternative is `torch.tensor([0, n], device=...)`
    # inside the loop over requests inside the loop over layers -- a pageable
    # copy that synchronizes, which a profile of a prefill step counted 339
    # times in one repetition and 60.7 milliseconds of idle card.
    prefill: PrefillPlan | None





class NCPConceptMLAMetadataBuilder(AttentionMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    def __init__(
        self,
        kv_cache_spec,
        layer_names: list[str],
        vllm_config,
        device: torch.device,
    ) -> None:
        """Keeps nothing of its own; every field is read off the batch.

        The base declares this abstract so that each builder states what it
        carries between steps. This one carries only the stride, because a
        builder that reserved buffers would have to know the largest batch it
        will ever see, and the fields here are a handful of views on tensors the
        engine already owns.
        """
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # How many text positions one row of this group's cache stands for: one
        # for the text clock, the concept stride for the concept clock. The
        # engine counts in text positions throughout, because that is what the
        # scheduler hands out, so every length this builder reports has to be
        # divided by it. Reporting the text lengths to a concept tower hands it
        # a context four times longer than it has rows for, and the shapes only
        # disagree once the attention call is reached.
        self.rate = getattr(kv_cache_spec, "tokens_per_state", 1) or 1
        self.block_size = kv_cache_spec.block_size
        # Allocated once, for the largest step the engine can send: a captured
        # graph records the addresses of what it was built against.
        scheduler = vllm_config.scheduler_config
        # Staging for the prefill plan's cumulative lengths: pinned, so the
        # transfer is actually asynchronous, and allocated once like everything
        # else here. Two rows, and a column per request plus one per group,
        # which is at most one per request again.
        width = 2 * scheduler.max_num_seqs
        self.cu_host = torch.zeros(
            (2, width), dtype=torch.int32, pin_memory=True
        )
        # A numpy view of the pinned rows, written in place. Building a fresh
        # `torch.tensor` from a list every step allocates, and assigning it in
        # is a copy the host makes before the one that matters.
        self.cu_rows = [self.cu_host[axis].numpy() for axis in range(2)]
        self.cu_device = torch.zeros(
            (2, width), dtype=torch.int32, device=device
        )
        # Shared with every other builder on this clock: they are handed the
        # same numbers, so the fields are written once a step rather than once
        # a cache group.
        rows = max(scheduler.max_num_batched_tokens // self.rate, 1)
        self.buffers = shared_buffers(
            max_reqs=scheduler.max_num_seqs, max_rows=rows, rate=self.rate,
            text_rows=scheduler.max_num_batched_tokens, device=device
        )
        # This group's own room: its slot mapping is addressed through its own
        # block table, and a group's answer is not another's.
        self.group = GroupBuffers(
            max_reqs=scheduler.max_num_seqs, max_rows=rows, device=device
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
    ) -> NCPConceptMLAMetadata:
        # What kind of step this is, is a fact about the text clock and is read
        # before the conversion: a prompt of fewer positions than the stride
        # becomes one concept row, and a step with one row per request is what
        # a decode step looks like. Deciding after dividing would send a short
        # prefill down the decode path, where its tokens have no cache to read
        # and its request has no accumulated chunk to continue.
        pure_decode = common_attn_metadata.max_query_len == 1
        # Read once, then restated in this group's rows, so that everything
        # below -- this backend, the recurrence's, and the model itself --
        # reads one answer about what the step holds.
        layout = clock_layout(common_attn_metadata, self.rate)
        # What the engine handed over, padded and real, kept for the check in
        # `attend`: a step dispatched piecewise has its tokens padded up to a
        # captured width while its requests are not padded, and the model pools
        # one row per position it is handed.
        padded_tokens = common_attn_metadata.num_actual_tokens
        common = in_rows(
            common_attn_metadata,
            layout,
            self.rate,
            self.buffers,
            self.group,
            self.block_size,
        )
        presented = presented_rows(common_attn_metadata, layout, self.rate)
        return NCPConceptMLAMetadata(
            block_table=common.block_table_tensor,
            slot_mapping=common.slot_mapping,
            seq_lens=common.seq_lens,
            max_seq_len=common.max_seq_len,
            pure_decode=pure_decode,
            padded_tokens=padded_tokens,
            concept_rows=presented,
            # The model's slots are the engine's requests, not this clock's
            # rows: a request with nothing to compute here still owns the chunk
            # it is accumulating, so the count is the step's, before the rows
            # with nothing in them were dropped.
            request_slots=self.buffers.request_slots(
                common_attn_metadata.num_reqs,
                common_attn_metadata.req_idx,
            ),
            # Sliced to this batch. The engine hands over persistent buffers
            # sized for the largest batch it will ever run, and the entries past
            # this step's requests hold whatever the last step left there; a
            # consumer that reads the whole buffer gets a request that does not
            # exist, with a length that points past the end of the step's own
            # tensors. Carrying the exact rows is what makes the metadata a
            # description of this step rather than of the buffers.
            # The lengths this clock just wrote, read from the buffers that
            # wrote them rather than copied back from the device: `seq_lens` is
            # on the device, and reading it back synchronizes once per prefill
            # step for numbers the host has already had.
            seq_lens_cpu=(
                None
                if pure_decode
                else torch.tensor(
                    self.buffers.written_lengths, dtype=torch.int32
                )
            ),
            query_start_loc_cpu=(
                None
                if pure_decode
                else common.query_start_loc_cpu[: common.num_reqs + 1]
            ),
            # Sliced by the step's own request count, not by the count after
            # the rows with nothing in them were dropped: the layout's entries
            # are numbered the way the engine numbers requests, and the model
            # walks both together.
            text_query_start_loc_cpu=(
                None
                if pure_decode
                else common_attn_metadata.query_start_loc_cpu[
                    : common_attn_metadata.num_reqs + 1
                ]
            ),
            layout=layout,
            # Built here, beside `presented` and from the same `layout`, so
            # that the rows the model computes and the rows these backends are
            # told about cannot become two different computations.
            rows=(
                None
                if layout is None
                else self.buffers.row_plan(
                    bounds=common_attn_metadata.query_start_loc_cpu[
                        : common_attn_metadata.num_reqs + 1
                    ].tolist(),
                    layout_offsets=layout.offsets,
                    before=layout.before,
                    contexts=layout.contexts,
                    decoding=layout.decoding,
                    rows=padded_tokens,
                    presented=presented,
                    stride=self.rate,
                    # Both questions are answered here, where the layout is:
                    # does this step open a chunk for its decoding requests,
                    # and does that chunk close in it. One answer serves the
                    # whole step because the scheduler admits a decoding
                    # request only when its phase matches the batch's.
                    request_slots=self.buffers.request_slots(
                        common_attn_metadata.num_reqs,
                        common_attn_metadata.req_idx,
                    ),
                    opening=layout.decode_phase == 0,
                    closing=any(
                        layout.offsets[request + 1] > layout.offsets[request]
                        for request in layout.decoding
                    ),
                )
            ),
            prefill=(
                None
                if pure_decode
                else self._plan(
                    common.query_start_loc_cpu[: common.num_reqs + 1].tolist()
                )
            ),
        )

    def _plan(self, starts: list[int]) -> PrefillPlan:
        """Which requests this step attends together, decided once.

        The grouping and the cumulative lengths are worked out on the host from
        numbers already there, and the arrays go to the device in one
        asynchronous copy through the pinned staging buffer. Every layer of the
        step then reads the same plan.
        """
        lengths = self.buffers.written_lengths
        groups, cu = plan_prefill(starts, lengths, PREFILL_GROUP_TOKENS)
        count = len(cu[0])
        # One copy per row, not one for the pair. `cu_host[:, :count]` is a
        # column slice of a two-row tensor, so it is pinned but not densely
        # laid out, and the driver stages a copy like that through its own
        # buffer and makes the host wait -- which the engine's sync checker
        # reports as a synchronization inside the step. A row's own slice is
        # contiguous, so these two copies are the asynchronous ones they claim
        # to be.
        for axis, values in enumerate(cu):
            self.cu_rows[axis][:count] = values
            self.cu_device[axis, :count].copy_(
                self.cu_host[axis, :count], non_blocking=True
            )
        device = self.cu_device[:, :count]
        return PrefillPlan(
            groups=groups,
            cu=device,
            empty_rows=any(
                length == 0 and starts[row] != starts[row + 1]
                for row, length in enumerate(lengths)
            ),
        )


class NCPConceptMLABackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "NCP_CONCEPT_MLA"

    @staticmethod
    def get_builder_cls() -> type[NCPConceptMLAMetadataBuilder]:
        return NCPConceptMLAMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """What one text position of this attention costs in the cache.

        The platform sizes the whole pool from this number before any layer
        exists, so it asks the model's configuration rather than a spec: it
        reads a head count and a head size and prices a key and a value for
        each head. For an absorbed MLA that is wrong by more than an order of
        magnitude -- this model reports twenty-four heads of 256, which prices
        a position at 24576 bytes, where a row of the absorbed cache is one
        head of `page_row_slots` and costs 1536.

        The error is not academic. The platform divides the recurrent state's
        page by this number to find a block size large enough to hold it, and
        an overpriced position makes the smallest block look sufficient. The
        block then stays at the alignment floor, which is also the hash unit --
        and `partial_hash_hits_enabled` requires a recurrent group's block to
        be *strictly greater* than the hash unit before the engine will serve a
        prefix hit that ends anywhere but a scheduler block boundary. So the
        whole fine-grained hit path switches off, the alignment becomes the
        least common multiple of every group's block, and no prompt shorter
        than that can hit anything at all.

        Priced truthfully, the same arithmetic puts the block at 768, which
        clears the recurrent page with 7.5% to pad instead of 43%, keeps a
        recurrent state every 768 positions instead of every 64, and leaves
        the recurrent block above the hash unit so hits land on it.

        Two callers, and only one of them needs anything. The engine also
        customizes the *real* spec once the layers exist, and that one already
        says what it costs, because `NCPMLAAttention` built it: it is returned
        untouched. The configuration is read only on the platform's path,
        which is the one that holds it -- the platform wraps this call in
        `set_current_vllm_config` precisely so a backend can ask.
        """
        if isinstance(spec, MLAAttentionSpec):
            return spec
        config = get_current_vllm_config().model_config.hf_text_config
        row = latent_mla.page_row_slots(
            config.kv_lora_rank,
            config.qk_pos_emb_head_dim,
            config.num_attention_heads,
        )
        return replace(
            spec,
            num_head_slots=1,
            state_content_bytes=row * get_dtype_size(spec.dtype),
        )
