# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The tree's GDN backend, serving a tower whose rows are concepts.

A recurrence keeps one state per request however often it is stepped, so a
concept-clock GDN layer stores exactly what a text-clock one stores and its
kernels are the tree's unchanged. What differs is the step's description: the
engine counts text positions, and a tower that holds one row per `stride` of
them is handed a batch several times larger than its tensors.

So this is the tree's backend with its metadata built from the step restated in
rows. Everything else -- the metadata class, the kernels, the graph support,
the state layout -- is inherited, because none of it depends on how often the
layer runs.

Public classes

`NCPConceptGDNBackend` is that backend. Interface: a vLLM attention backend,
named apart from the tree's so that the engine keeps the two clocks' layers in
their own cache groups; `get_builder_cls()` returns the builder below.
Principle: the tree's GDN is used as it is, and only the counting changes.

`NCPConceptGDNMetadataBuilder` is that builder. Interface: the tree's, with the
step restated in rows before the tree sees it, and the buffers that restating
writes into shared with the other builders on this clock. Principle: the step
is the same step for every cache group of a clock, so it is described once;
what differs between the groups is their own block table, which `in_rows`
reads and nothing here remembers.

Usage

    class ConceptClockGDN(NCPGatedDeltaNet):
        def get_attn_backend(self):
            return NCPConceptGDNBackend
"""

import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)

from .clock_metadata import (
    GroupBuffers,
    carried_requests,
    clock_layout,
    in_rows,
    shared_buffers,
)


class NCPConceptGDNMetadataBuilder(GDNAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Allocated once, for the largest step the engine can send, because a
        # captured graph records the addresses of what it was built against,
        # and shared with every other builder on this clock, because they are
        # all handed the same numbers.
        rate = self.vllm_config.model_config.concept_stride or 1
        scheduler = self.vllm_config.scheduler_config
        rows = max(scheduler.max_num_batched_tokens // rate, 1)
        self.buffers = shared_buffers(
            max_reqs=scheduler.max_num_seqs, max_rows=rows, rate=rate,
            text_rows=scheduler.max_num_batched_tokens, device=self.device
        )
        self.group = GroupBuffers(
            max_reqs=scheduler.max_num_seqs, max_rows=rows, device=self.device
        )
        # Ask the engine for each request's state page. It fills this on every
        # mamba group whose builder *has* the attribute, and that is the whole
        # of its test -- but the tree's builder creates it only when it also
        # opts into metadata reuse (`type(self) is GDNAttentionMetadataBuilder`,
        # which a subclass is not), and reuse is refused below. So it is
        # declared here, which separates the two.
        #
        # Without it the attribute is absent, the engine fills nothing, and the
        # tree's builder falls through to working the page out itself from the
        # block table and the step's sequence lengths -- using a block size in
        # text positions against lengths this clock states in rows. The page it
        # then reads and writes is not the page the engine migrates at a block
        # boundary, so the recurrence's state is scattered across pages: zeros
        # on a fresh engine, which reads as "no state" and answers correctly,
        # and another request's state on a used one.
        self.mamba_aligned_state_indices: torch.Tensor | None = None
        # The engine's offer to re-gather a later group's state indices from
        # the first group's metadata is not taken, and the tree's own reason is
        # not why. The offer hands the builder this group's block table, which
        # has a row per request the engine scheduled, and asks it to write that
        # into the metadata it built -- whose rows are this clock's, and which
        # on three steps in four is one row standing for a step with no work on
        # this clock. The engine then copies a hundred and twenty-eight indices
        # into a tensor of one: "output with shape [1] doesn't match the
        # broadcast shape [128]", during the capture of the graph for that size.
        # Reuse here would have to re-gather in rows, which is what `in_rows`
        # already does for the whole description.

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        # The rate comes from the model, not from the spec: a recurrence's
        # spec says `tokens_per_state = -1`, meaning its state belongs to the
        # request rather than to any position, and that is true of both clocks.
        # Which clock this is, is what choosing this backend states. No block
        # size is passed, so the slot mapping is left as it came, since a
        # recurrence addresses its state by request.
        rate = self.vllm_config.model_config.concept_stride or 1
        restated = in_rows(
            common_attn_metadata,
            clock_layout(common_attn_metadata, rate),
            rate,
            self.buffers,
            self.group,
        )
        # The one thing the engine hands a builder outside the step's
        # description: in "align" cache mode it writes each request's state
        # page onto the builder itself, one row per request the *engine*
        # scheduled, and reads it back as `aligned_state_indices[:num_reqs]`.
        # That slice is this clock's requests only while they are a prefix of
        # the engine's, and they are not: a request the step describes and
        # gives no rows -- one that has finished its prompt and is waiting for
        # a step in its phase -- is skipped here, and every request after it
        # then reads the page of the one before. So it is gathered by the same
        # requests as everything else, into the buffer `follow` keeps, because
        # a captured decode step reads it at the address the capture saw.
        # Through `getattr`, as the engine itself reads it: the attribute
        # exists only in the cache mode that uses it.
        indices = getattr(self, "mamba_aligned_state_indices", None)
        if indices is not None:
            self.mamba_aligned_state_indices = self.group.follow(
                "aligned_state_indices",
                indices,
                carried_requests(),
            )
        # Everything the tree's builder is about to read has to span the same
        # rows: it slices a per-request field by the step's token count, and a
        # field shorter than that leaves the kernel reading fewer rows than it
        # was given -- a disagreement that arrives as a broadcast error from
        # inside the tree's own copy, naming two shapes and no step. Said here,
        # with the step's own numbers, it names the step.
        if not torch.compiler.is_compiling():
            held = getattr(self, "mamba_aligned_state_indices", None)
            rows = (
                restated.block_table_tensor.shape[0]
                if held is None
                else held.shape[0]
            )
            if rows != restated.num_reqs:
                raise ValueError(
                    f"this clock states {restated.num_reqs} request(s) of "
                    f"{restated.num_actual_tokens} row(s) and hands the tree's "
                    f"builder {rows} state page(s); the engine's step has "
                    f"{common_attn_metadata.num_reqs} request(s) and "
                    f"{common_attn_metadata.num_actual_tokens} position(s), "
                    f"and this clock carries {carried_requests()}"
                )
        return super().build(
            common_prefix_len,
            restated,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            fast_build,
        )


class NCPConceptGDNBackend(GDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "NCP_CONCEPT_GDN"

    @staticmethod
    def get_builder_cls() -> type[NCPConceptGDNMetadataBuilder]:
        return NCPConceptGDNMetadataBuilder
