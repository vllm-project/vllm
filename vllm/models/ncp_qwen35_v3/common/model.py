# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NCP Qwen3.5 v3 model: three towers, two clocks, one capturable step.

A decode step and any other step are separate methods because they share only
the towers. A decode step holds one position of each request, all in one phase,
so it either closes a chunk for everyone or for nobody, and that uniformity is
what makes it capturable: the attention backends declare
`UNIFORM_SINGLE_TOKEN_DECODE`, which is how the engine comes to capture graphs
for decode steps and leave the rest eager. Every other step carries at least
one prompt, whose chunks are averaged where they stand because every position
of them is present, and possibly decoding requests alongside -- the engine's
scheduler mixes the two, and `_forward_mixed` reads such a step per request.
`forward` picks between the two by the step's widest query length, which is how
vLLM itself tells a decode step apart.

The dataflow of a decode step, in the order it runs. Only the braced part runs
on a step that closes a chunk, which is one step in `stride`:

    token_input      = embed(input_ids)
    encoded, ends    = encoder(token_input)                   # text clock
    encoder_bank     = (token_input, *ends)
    accumulate       encoded and encoder_bank into this chunk's running sum
  { predictor_input,
    predictor_cross  = the running sum divided by stride      # text -> concept
    concept_hidden,
    predictor_ends   = predictor(predictor_input, encoder_bank)   # concept clock
    concept          = codebook mixture of the packed heads' logits
    store            concept and (predictor_input, *predictor_ends)          }
    concept, bank    = this request's current concept and bank
    decoder_input    = norm(encoded) + alpha * norm(concept)   # concept -> text
    decoded          = decoder(decoder_input, (stack(encoder_bank), bank), concept)
    return decoded

Three things in that list are easy to get wrong and are therefore stated here.
A concept is the mean of a whole chunk, not of the row that closes it. The
packed prediction heads are in the inference path, not only in training: the
concept is a per-head mixture of codebook entries weighted by the heads' logits,
taken raw in v3 where v2 took a softmax. And the concept reaches the decoder
twice, once additively fused into its input and once as a source its cross-MUDD
reads.

One phase per batch, and what it is worth

This model requires that every request in a batch share one phase, which the
scheduler guarantees by delaying a joining request by at most `stride - 1`
steps. That wait is paid once per request; alignment is free from then on. What
it buys is the whole point: a step closes a chunk for every request or for none,
so the predictor's 16 layers run on one step in four instead of on all four. A
batch with scattered phases would close a chunk somewhere in almost every step
(at a batch of 32 the chance of a step closing nothing is about one in ten
thousand), and the predictor's cost barely depends on how many rows it carries,
so it would be paid in full every step for a quarter of the useful work. That is
measured, not assumed: on an idle H200 a 16-layer stack of these widths costs
2.90 ms at one row, 3.23 at eight and 3.26 at thirty-two. Against scattered
phases, alignment measured 0.25 of the cost at a batch of 32 and between 0.26
and 0.30 at 8, 64 and 128 -- close to the full factor of the stride, and more
than anything available inside the kernels.

Because the step's phase decides whether the predictor runs at all, it decides
which CUDA graph runs, and so it has to be known before the step is launched.
It arrives as `concept_phase` on the batch descriptor. Deriving it inside the
step from the positions tensor would cost a device-to-host synchronization on
every token and would make the step uncapturable. The eager path has no such
constraint and checks the scheduler's guarantee directly.

Public classes

`NCPQwen35V3ForCausalLM` is the model vLLM instantiates. Interface: constructed
with `vllm_config` and a prefix; `forward(input_ids, positions,
intermediate_tensors, inputs_embeds)` returns `[num_tokens, hidden]` hidden
states; `compute_logits(hidden)` returns token logits; `load_weights(weights)`
loads a checkpoint and returns the names of this model's parameters that it
filled, which is what the engine subtracts from `named_parameters()` to find
what the checkpoint left out. Principle: clock
arithmetic lives in `clock`, cross-chunk memory in `concept_state`, cache specs
on the layers, kernels under `nvidia`; this class only sequences the towers.

The class publishes no cache of its own. Each attention and GDN layer answers
`get_kv_cache_spec` for itself and the engine collects those answers by layer
name, so the text and concept layers land in different KV cache groups because
their specs differ rather than because this class named a group.

Usage

    model = NCPQwen35V3ForCausalLM(vllm_config=config, prefix="")
    hidden = model(input_ids, positions)
    logits = model.compute_logits(hidden)
"""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import IsHybrid
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix
from vllm.sequence import IntermediateTensors

from ..nvidia.concept_mla import NCPConceptMLAMetadata
from ..nvidia.concept_store import (
    CONCEPT_STATE,
    NCPConceptStore,
    concept_state_copy_funcs,
)
from .clock import closes
from .concept_state import ConceptState
from .heads import PackedConceptHeads
from .mudd import MuddRoutes, bank_width
from .tower import NCPDecoderTower, NCPEncoderTower, NCPPredictorTower



# Not compiled, though it should be. Every operator here is its own kernel: at
# a batch of one and a context of 128 a prefill step launches 2027 kernels
# against Qwen3.5-9B's 779 on the same engine, and the excess is 850
# elementwise against its 140 and 181 of PyTorch's own norm kernels against
# its none -- Qwen's are inside the `triton_red_fused_add_rms_norm` kernels
# that inductor wrote for it, because its model class carries
# `@support_torch_compile` and this one does not.
#
# The decorator alone was not enough, and what stopped it was measured rather
# than guessed. Dynamo traces this forward whole -- the Triton kernels of the
# routes appear in the graph with symbolic grids, so they were never the
# problem -- and inductor then died launching a pointwise kernel it had
# generated itself, with an illegal memory access, during compilation. A
# pointwise kernel reads out of bounds when the extent it was compiled for is
# larger than the tensor it is given, which is what a concept path sized by
# integers read off the step's metadata hands it: ordinary Python numbers at
# trace time, burned into the graph, while the tensors they describe change
# from step to step.
#
# This class cannot be the compiled one, and the reason is here in this
# forward: it branches on what kind of step this is -- no metadata while the
# engine measures memory, one position per request, or a step carrying prompts
# -- and three branches are three shapes. The engine compiles ahead of time,
# keeping one compiled function whose inputs it then asserts; it compiles
# during the memory probe, so the graph is the one with no metadata at all,
# and the first real step fails its assertion.
#
# The tower has no such branch and holds the elementwise chains worth fusing,
# so it was tried next -- one tower, the decoder, as the engine's own models
# do it (Qwen3.5 decorates `Qwen3_5Model`, which its `ForCausalLM` holds as
# `self.model`, and that body contains the linear attention's own splitting
# operation). Four things stood in the way, and three of them were ours:
#
#   a shape compared against another shape, `out.shape != x.shape` in
#     `norm_scale_add`, which asks a question about the rows that the compiler
#     answers by pinning them -- "you marked it dynamic but your code
#     specialized it to be a constant (140)", naming that line. Any decision
#     this model makes about a shape does this;
#   dimensions declared dynamic that are not independent: `positions` and
#     `concept` have the tower's row count because the body puts them
#     together with it, and declaring them too asserts that they vary on
#     their own;
#   the self-route buffer, built inside the body, where it is no argument but
#     a tensor the compiler allocates and passes on. It now comes from the
#     caller (`_bank`), which is the better place for it regardless.
#
# The fourth is not ours and is where this stops: the buffer arrives at the
# compiled graph flat -- `(1720320,)` against the `(3, 140, 4096)` it was
# compiled for, the same elements in one axis -- whether the graph is cut at
# the attention operations or not cut at all, and whether the buffer is the
# caller's argument or the compiler's own. So the shapes a compiled submodule
# is called with are not the shapes it was compiled for, somewhere between
# this model's call and that graph's entry. The three above are fixed and
# stay fixed; the decorator is not in the tree, because the engine cannot
# start with it.
#
# Five places carried those numbers, and all five are gone: this model's MLA
# attention, which both towers share, is behind `vllm::ncp_concept_mla`, an
# operation the graph is cut at, because its prefill slices scratch by the
# lengths the host read;
# the slot bound is settled by the metadata builder; the prefill's zero-fill
# became a zero allocation; and two checks that compare a host number with a
# size stand aside while tracing.


class NCPQwen35V3ForCausalLM(nn.Module, IsHybrid):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.stride = config.concept_stride
        self.concept_stride = config.concept_stride
        self.gdn_key_width = config.linear_num_key_heads * config.linear_key_head_dim
        self.gdn_value_width = (
            config.linear_num_value_heads * config.linear_value_head_dim
        )

        # Every tower's self routes live here, which is where the checkpoint
        # stores them; a tower is handed its own list.
        self.mudd = MuddRoutes(config)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        # The engine's config by keyword, because the compiler's decorator
        # takes this class over and reads the configuration out of the
        # arguments it was handed: it looks for the parameter by name.
        self.encoder = NCPEncoderTower(
            config,
            vllm_config=vllm_config,
            num_layers=config.encoder_layers,
            tokens_per_state=1,
            num_cross_banks=0,
            injects_concept=False,
            self_routes=self.mudd.routes["encoder"],
            prefix=maybe_prefix(prefix, "encoder"),
        )
        self.predictor = NCPPredictorTower(
            config,
            vllm_config=vllm_config,
            num_layers=config.predictor_layers,
            tokens_per_state=self.stride,
            num_cross_banks=1,
            injects_concept=False,
            self_routes=self.mudd.routes["predictor"],
            prefix=maybe_prefix(prefix, "predictor"),
        )
        self.decoder = NCPDecoderTower(
            config,
            vllm_config=vllm_config,
            num_layers=config.decoder_layers,
            tokens_per_state=1,
            num_cross_banks=2,
            injects_concept=True,
            self_routes=self.mudd.routes["decoder"],
            prefix=maybe_prefix(prefix, "decoder"),
        )
        self.concept_heads = PackedConceptHeads(config)
        # The step's kind, phase and slots are read from a concept-clock
        # layer's metadata; the tower that built the layers names it.
        self.concept_layer_name = self.predictor.first_mla_layer_name()

        # The concept and its bank, declared as a layer so that the engine
        # owns them: it allocates them, migrates them between pages at a block
        # boundary and shares them between requests that share a prefix, which
        # is what makes a prefix-cache hit decode from the right state.
        self.concept_store = NCPConceptStore(
            hidden=config.hidden_size,
            bank=bank_width(
                config.predictor_layers, config.cross_mudd_block_size
            ),
            dtype=vllm_config.model_config.dtype,
            # The trailing zero is not decoration: the engine orders the
            # layers it binds a cache to by the one integer it requires a
            # layer's name to contain, and a name without one fails that
            # assertion before any state is bound. There is one of these.
            prefix=maybe_prefix(prefix, "concept_store.0"),
        )

        # Where each request stands in its chunk, and the division of a step
        # between the chunks it closes and the sums it carries. Both live in
        # `concept_state`, because neither is about a layer.
        self.concepts = ConceptState(
            store=self.concept_store,
            stride=self.stride,
            num_sources=1
            + bank_width(config.encoder_layers, config.cross_mudd_block_size),
            hidden_size=config.hidden_size,
            # One row past the engine's request table. A step whose requests
            # the engine padded up to a graph's width computes those rows too,
            # and their slot is this spare one, so that what the padding
            # computes is written somewhere no request will ever read
            # (`ClockBuffers.request_slots`).
            max_requests=vllm_config.scheduler_config.max_num_seqs + 1,
            dtype=vllm_config.model_config.dtype,
            device=vllm_config.device_config.device,
        )

        # Where a tensor that crosses from this model's own code into a
        # compiled tower lives. A piecewise graph is replayed rather than
        # recorded again, and the engine replays a piece against the addresses
        # the capture saw -- it asserts them when it is logging and otherwise
        # reads whatever is at them now, which is how a step of a thousand
        # tokens died with an illegal memory access. The pooling and the
        # stacking between the towers here allocate afresh every step, so what
        # they produce is copied into buffers held for the model's lifetime,
        # and a piece replayed for a step of the same width reads the memory
        # it was captured on.
        #
        # How many rows each of them holds is a number this class owns; how
        # wide a row is comes from the first step, because the bank widths are
        # the towers' own business and a width derived twice is a width that
        # can disagree. The first step is the engine's memory probe, which
        # runs eager and at the widest shape, so the allocation belongs to the
        # caching allocator rather than to a graph's pool.
        widest = vllm_config.scheduler_config.max_num_batched_tokens
        # The most rows the slower clock can hold at once: one per chunk the
        # widest step closes, and one more per request, for the chunk a
        # decoding request closes on top of its prompt's.
        most_rows = (
            widest // self.stride + vllm_config.scheduler_config.max_num_seqs
        )
        self._crossing_rows = {
            "text": widest,
            "concept_rows": most_rows,
            "concept_positions": most_rows,
            "concept_streams": most_rows,
            "decoder_input": widest,
            "encoder_bank": widest,
            "concept_bank": widest,
            "concept": widest,
        }
        self._crossing: dict[str, torch.Tensor] = {}

        self.fusion_encoder_norm = nn.RMSNorm(
            config.hidden_size, eps=config.concept_route_epsilon
        )
        self.fusion_repeated_norm = nn.RMSNorm(
            config.hidden_size, eps=config.concept_route_epsilon
        )
        self.fusion_alpha = nn.Parameter(torch.ones(()))

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def _phase(self, context: ForwardContext) -> int:
        """The phase this step was dispatched with.

        It decides whether the predictor runs at all, so the engine works it
        out on the host and puts it on the forward context. Not on the
        descriptor: that is the key a graph is stored under, and a piecewise
        graph is keyed by shape alone. Deriving it here from the positions
        tensor would cost a device-to-host synchronization on every token.
        """
        return context.concept_phase

    def _padding(self) -> torch.Tensor | None:
        """Which rows of this step belong to no request.

        The engine pads a step's rows up to the width of the graph it
        dispatched to, and a padded row is given the block pool's null block as
        its page -- which holds whatever last wrote there, including what a
        capture wrote. Its own position says nothing, because the engine does
        not promise to clear it. None where the step has no padding.
        """
        return get_forward_context().is_padding

    def _pin(self, name: str, value: torch.Tensor | None) -> torch.Tensor | None:
        """`value` where a captured piece of a tower expects to find it.

        Loud rather than forgiving: letting a freshly allocated tensor through
        would pass every check the engine makes and then read the address the
        capture saw inside a replayed graph, which is a crash with no name on
        it.
        """
        if value is None:
            return None
        buffer = self._crossing.get(name)
        if buffer is None:
            buffer = value.new_zeros(
                (self._crossing_rows[name],) + value.shape[1:]
            )
            self._crossing[name] = buffer
        if value.shape[1:] != buffer.shape[1:]:
            raise RuntimeError(
                f"{name} is {tuple(value.shape)} where the buffer holding it "
                f"for the towers is {tuple(buffer.shape)}: a row's width is "
                "read from the first step and cannot change after it"
            )
        if value.shape[0] > buffer.shape[0]:
            raise RuntimeError(
                f"{name} has {value.shape[0]} rows where the buffer holding "
                f"it for the towers has {buffer.shape[0]}"
            )
        held = buffer[: value.shape[0]]
        held.copy_(value)
        return held

    def _step(self, context: ForwardContext) -> NCPConceptMLAMetadata | None:
        """What this step is, as the metadata builder worked it out on the host.

        The kind of step, its phase and each request's accumulator slot are all
        functions of numbers the scheduler owns, so the builder derives them
        before the step launches. Reading them here costs nothing, where
        deriving them from the positions tensor would cost a synchronization.
        """
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):
            # A profiling run, which carries no metadata at all: the engine is
            # measuring what a step costs, and the tree's own layers answer the
            # same condition the same way.
            return None
        return metadata[self.concept_layer_name]

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        """The dtypes of a recurrence's two states, as the tree computes them.

        Both clocks' GDN layers are the tree's own layer, so their states are
        the tree's: declaring them through the same calculator is what keeps a
        page of ours the size the kernels were written against.
        """
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types):
        """How a saved recurrent state is copied into a request's slot.

        This is what prefix caching needs from the model. With caching on the
        engine selects the "align" cache mode for this architecture by itself
        -- state kept only at block boundaries, which for this model are chunk
        boundaries, since the block size is a multiple of the stride -- and
        then asks each mamba type how to copy a state it has. Declaring only a
        state's shape and dtype leaves the answer `None` and the engine dies in
        `validate_mamba_state_copy_funcs` on `len(None)` before a single step
        runs.

        Two kinds of state answer here. Every recurrence in this tree is a
        gated delta net on both clocks: `get_mamba_state_shape_from_config`
        below declares one shape for all of them, and the concept clock's
        backend is a subclass of the text clock's, differing in how a step is
        counted and not in what a state is. The other kind is the concept
        store, which is this model's own state -- the last complete concept and
        its bank -- declared as a layer so that the engine pages it like any
        recurrence.
        """
        gdn = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
        concept = concept_state_copy_funcs()
        return {
            mamba_type: (
                concept if mamba_type.name == CONCEPT_STATE else gdn
            )
            for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...], ...]:
        """The shapes of those states.

        A recurrence keeps one state per request rather than one per position,
        so the clock a layer runs on does not enter here: a concept-clock layer
        is stepped once per chunk and a text-clock layer once per token, and
        both hold exactly one state either way.
        """
        config = vllm_config.model_config.hf_text_config
        speculative = vllm_config.speculative_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
            speculative.num_speculative_tokens if speculative else 0,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The token embedding, as the engine's own entry point to it.

        The engine embeds separately from the forward when it has to -- a
        prompt whose embeddings are supplied, a pipeline stage that is not the
        first -- so the interface asks for this rather than reading the module.
        """
        return self.embed_tokens(input_ids)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """The one checkpoint weight `load_weights` deliberately drops.

        Stating it here as well as there is what the interface asks for: the
        engine checks a checkpoint against the model before loading it, and a
        weight that is missing by design has to be distinguishable from one
        that is missing by mistake.
        """
        return name.removeprefix("model.") == "concept_vq_pred_norm.weight"

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        token_input = (
            inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        )
        context = get_forward_context()
        step = self._step(context)
        if step is None:
            # Profiling: every tower runs at this step's full width, which is
            # what is being measured, and there is no request whose handover to
            # decode could be seeded.
            return self._forward_mixed(token_input, positions, None)
        if step.pure_decode:
            # The descriptor carries the phase because the phase decides
            # which captured graph runs; where no graph is being selected --
            # the engine measuring memory, or capturing one -- it carries
            # none. The metadata describes such a step as closing no chunk,
            # and the first phase of a chunk is the phase that closes none, so
            # that is the phase it runs in. Its own `decode_phase` is no use
            # here: it is -1 where the step was never dispatched with one, and
            # -1 would close a chunk this step has no rows for.
            phase = self._phase(context)
            if phase is None:
                phase = 0
            return self._forward_decode(token_input, positions, step, phase)
        return self._forward_mixed(token_input, positions, step)

    def _forward_mixed(
        self,
        token_input: torch.Tensor,
        positions: torch.Tensor,
        step: NCPConceptMLAMetadata | None,
    ) -> torch.Tensor:
        """Any step that is not one position of every request in one phase.

        That is a step carrying prompts, possibly alongside requests that are
        already decoding. A prompt's concepts are computed here, from chunks
        whose every position is present; a decoding request's come from what
        earlier steps left in the accumulator and in the stored concept.

        The one ordering that matters: a decoding request whose chunk closes in
        this step needs the concept this step computes, so the store is written
        before any row reads it.
        """
        encoded, encoder_ends = self.encoder(
            self._pin("text", token_input), positions
        )
        encoder_bank = (token_input,) + encoder_ends
        sources = torch.stack((encoded,) + encoder_bank, dim=1)
        rows = self.concepts.pool(sources, positions, step)

        if rows.pooled.shape[0]:
            concept_hidden, predictor_ends = self.predictor(
                self._pin("concept_rows", rows.pooled[:, 0]),
                self._pin("concept_positions", rows.pooled_positions),
                self._pin("concept_streams", rows.pooled[:, 1:]),
            )
            concepts = self.concept_heads.concept(concept_hidden)
            banks = torch.stack((rows.pooled[:, 0],) + predictor_ends, dim=1)
        else:
            # No chunk closes in this step: every position here falls inside a
            # chunk that another step completes. The predictor is not called,
            # because a tower stepped on an empty input is not the identity.
            # What the two calls below receive is empty rather than absent, so
            # that they index it the same way they index a full step's -- the
            # indices the plan gives them are empty too, which makes every
            # gather below a no-op without anything testing for it.
            concepts, banks = self.concepts.empty_rows()

        pages = self.concept_store.pages
        if step is not None:
            self.concepts.store(rows, concepts, banks, pages)
        concept, concept_bank = self.concepts.row_concepts(
            rows, concepts, banks, positions, pages, self._padding()
        )

        decoder_input = self.fusion_encoder_norm(encoded) + self.fusion_alpha * (
            self.fusion_repeated_norm(concept)
        )
        decoded, _ = self.decoder(
            self._pin("decoder_input", decoder_input),
            positions,
            self._pin("encoder_bank", torch.stack(encoder_bank, dim=1)),
            self._pin("concept_bank", concept_bank),
            concept=self._pin("concept", concept),
        )
        return decoded

    def _forward_decode(
        self,
        token_input: torch.Tensor,
        positions: torch.Tensor,
        step: NCPConceptMLAMetadata,
        phase: int,
    ) -> torch.Tensor:
        """A step holding one position of each request, all in the same phase."""
        rows = positions.numel()
        if step.layout is not None:
            # The phase decides whether the concept tower runs and so how many
            # rows it produces; the metadata decides how many rows the engine
            # described it as having. A tower that produced rows the metadata
            # has no slots for writes past the end of the cache, so the two are
            # compared here rather than found out there.
            expected = rows if closes(phase, self.stride) else 0
            # Not while a compiler is tracing: `rows` is a symbolic size there,
            # and comparing it against a number the host read would guard the
            # graph on this step's row count and recompile for the next.
            if (
                not torch.compiler.is_compiling()
                and step.layout.offsets[-1] != expected
            ):
                raise ValueError(
                    f"this step was dispatched in phase {phase} of "
                    f"{self.stride}, which makes {expected} concept rows for "
                    f"{rows} positions, but its metadata describes "
                    f"{step.layout.offsets[-1]} rows (the metadata read the "
                    f"phase as {step.layout.decode_phase})"
                )

        # Through the same buffers as the other path, and not only for the
        # addresses: a tower is one compiled thing, and a compiled thing is
        # given one layout. Handing it a row of a stacked tensor here -- four
        # thousand and ninety-six wide with a stride of four times that -- and
        # a contiguous row from the other path makes the compiled code assert
        # on the stride it was not built for, which is how the gate's mixed
        # step failed: "expected size 2==2, stride 16384==4096 at dim=0".
        token_input = self._pin("text", token_input)
        encoded, encoder_ends = self.encoder(token_input, positions)
        encoder_bank = (token_input,) + encoder_ends

        # Which request each row belongs to. The engine keeps a request in one
        # slot for its lifetime and a step carries the requests that are live,
        # so the rows are a subset of the slots and not a prefix of them: a
        # request that finishes leaves a hole, and reading this model's own
        # state by row then reads another request's chunk.
        slots = step.request_slots[:rows]
        # And which page of the engine's concept cache each of them is on,
        # which is where the stored concept lives. The two are different
        # questions: a seat belongs to a request for its lifetime, while a page
        # belongs to a block of its context and is shared with whatever other
        # request has the same prefix.
        pages = self.concept_store.pages[:rows]
        pooled = self.concepts.accumulate(
            phase, torch.stack((encoded,) + encoder_bank, dim=1), rows, slots
        )
        if pooled is not None:
            concept_hidden, predictor_ends = self.predictor(
                self._pin("concept_rows", pooled[:, 0]),
                self._pin("concept_positions", positions // self.stride),
                self._pin("concept_streams", pooled[:, 1:]),
            )
            self.concepts.write(
                self.concept_heads.concept(concept_hidden),
                torch.stack((pooled[:, 0],) + predictor_ends, dim=1),
                pages,
            )

        concept, concept_bank = self.concepts.read(
            rows, positions, pages, self._padding()
        )
        decoder_input = self.fusion_encoder_norm(encoded) + self.fusion_alpha * (
            self.fusion_repeated_norm(concept)
        )
        decoded, _ = self.decoder(
            self._pin("decoder_input", decoder_input),
            positions,
            self._pin("encoder_bank", torch.stack(encoder_bank, dim=1)),
            self._pin("concept_bank", concept_bank),
            concept=self._pin("concept", concept),
        )
        return decoded

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        heads: dict[int, torch.Tensor] = {}
        head_biases: dict[int, torch.Tensor] = {}
        codebooks: dict[int, torch.Tensor] = {}
        # The names this returns are this model's parameters, not the
        # checkpoint's tensors: the loader subtracts them from
        # `named_parameters()` to find what the checkpoint left uninitialized.
        # Returning the checkpoint's names instead passes silently for a model
        # whose names match it, and reports almost every parameter as missing
        # for one that packs, splits or renames anything.
        filled: set[str] = set()

        for name, weight in weights:
            short = name.removeprefix("model.")
            if short == "concept_vq_pred_norm.weight":
                # An auxiliary training loss target; the generation graph has no
                # parameter for it, so it is checked and dropped.
                if weight.shape != (self.config.hidden_size,):
                    raise ValueError(f"unexpected shape for {name}: {weight.shape}")
                continue
            if short.startswith("prediction_heads."):
                index, kind = short.split(".")[1:3]
                (head_biases if kind == "bias" else heads)[int(index)] = weight
                continue
            if short.startswith("codebooks."):
                codebooks[int(short.split(".")[1])] = weight
                continue
            if short.endswith(".attention.out_norm.weight"):
                # The checkpoint calls the recurrence's output norm `out_norm`;
                # the GDN layer this model inherits calls it `norm`. Renaming it
                # here rather than renaming the inherited parameter is what
                # keeps every other name in that layer mapping onto the tree's
                # own, which is the reason for inheriting it at all.
                self._copy(
                    parameters,
                    filled,
                    short.replace(".out_norm.weight", ".norm.weight"),
                    weight,
                )
                continue
            if short.endswith(".attention.in_proj.weight"):
                base = short.removesuffix("in_proj.weight")
                gate_end = 2 * (self.gdn_key_width + self.gdn_value_width)
                self._copy(
                    parameters, filled, f"{base}in_proj_qkvz.weight", weight[:gate_end]
                )
                self._copy(
                    parameters, filled, f"{base}in_proj_ba.weight", weight[gate_end:]
                )
                continue
            self._copy(parameters, filled, short, weight)

        order = range(self.config.num_codebooks)
        self._copy(
            parameters,
            filled,
            "concept_heads.projection.weight",
            torch.cat([heads[i] for i in order]),
        )
        self._copy(
            parameters,
            filled,
            "concept_heads.projection.bias",
            torch.cat([head_biases[i] for i in order]),
        )
        self._copy(
            parameters,
            filled,
            "concept_heads.codebooks",
            torch.stack([codebooks[i] for i in order]),
        )
        # Fold the absorbed attention halves while nothing is capturing.
        # Folding them on the first forward instead allocates them in whatever
        # memory pool that forward is running in, and a CUDA graph's pool is
        # reused as soon as the capture ends.
        for module in self.modules():
            fold = getattr(module, "fold_absorbed", None)
            if fold is not None:
                fold()
        return filled

    @staticmethod
    def _copy(
        parameters: dict[str, torch.nn.Parameter],
        filled: set[str],
        name: str,
        weight: torch.Tensor,
    ) -> None:
        """Hand one tensor to the parameter that owns it, by that parameter's rule."""
        parameter = parameters.get(name)
        if parameter is None:
            raise ValueError(f"checkpoint names a parameter this model has not: {name}")
        loader = getattr(parameter, "weight_loader", default_weight_loader)
        loader(parameter, weight)
        filled.add(name)
