# The concept state, declared so that the engine owns it.
#
# This model keeps per request what no attention layer keeps: its last complete
# concept and the bank that goes with it. While those lived in tensors the
# model allocated, the engine's cache lifecycle could not see them, and a
# prefix hit decoded from whatever the slot happened to hold: a hit skips the
# positions that would have rebuilt them and nothing seeded them.
#
# The partial sum of the chunk being accumulated is deliberately not here. A
# block boundary is a multiple of the mamba block size and the concept stride
# divides that size, so a boundary is always a chunk boundary and the step
# after it has phase 0. A step of phase 0 opens a chunk, and opening scales the
# carried sum to nothing. So at a boundary that sum is dead -- the chunk that
# closed before it is already a stored concept, and the next step zeroes what
# remains. A request resuming from a hit resumes at a boundary and resets
# whatever it inherited, so the sum needs no sharing and keeps the per-seat
# buffer the rest of `concept_state.py` is written against.
#
# The engine has exactly one mechanism for per-request state that it owns and
# shares: a `MambaSpec`, declared by a layer, migrated between pages at block
# boundaries when the cache mode is "align". So the state is declared by a
# layer here. The layer runs nothing -- it has no attention and no forward --
# and exists so that two shapes become two pages the engine allocates,
# migrates and shares.
#
# Why a layer of its own rather than two more shapes on the concept clock's GDN
# layers: copy functions are keyed by mamba *type*, not by layer, and the
# engine requires their count to be a prefix of the spec's shapes. Four
# functions against the two-shape specs of the sibling GDN layers fails that
# check, and giving every concept-clock GDN layer the two concept shapes would
# allocate the state once per layer -- some hundreds of megabytes for a thing
# there is one of. A type of its own is what lets the state carry its own copy
# functions.
#
# What a step needs from the engine, besides the pages, is which page each of
# its requests is on. In "align" mode that is the group's own aligned state
# index, which the engine computes for every mamba group before it describes a
# step, and this builder is where the concept group's share of it is picked up.
# It is written into a buffer the layer holds, so the model reads one address
# whatever kind of step it is running and a captured step reads the address the
# capture saw.
#
# Public components
#
# `NCPConceptStateBackend` is the backend that type resolves to. Interface:
# `get_name()` and `get_builder_cls()`, as any backend. Principle: it describes
# no attention, because the layer it belongs to performs none.
#
# `NCPConceptStateMetadataBuilder` is that builder. Interface: `build(...)`
# fills the layer's `pages` and returns None. Principle: a group whose layer
# never runs needs no per-step description; the one thing a step needs from it
# is where each request's state lives.
#
# `NCPConceptStore(hidden, bank, dtype, prefix)` is the layer. Interface:
# `get_state_shape()` gives the two shapes, the stored concept and its bank;
# `get_state_dtype()` gives their dtypes; `mamba_type` is the registered type;
# `pages` holds this step's page per request; and `kv_cache` holds the two
# tensors themselves, each indexed by page -- one null page until the engine
# binds the cache, which is what the engine's memory probe reads and writes,
# and the whole pool afterwards.
# Principle: it declares and holds, and the arithmetic stays in `ConceptState`,
# which reads these two tensors instead of ones it allocated.
#
#     store = NCPConceptStore(hidden=4096, bank=5,
#                             dtype=torch.bfloat16, prefix="concept_store")
#     concept, bank = store.kv_cache
#     rows_pages = store.pages[step_request_indices]
#
# `concept_state_copy_funcs()` are the two copy functions for the type, in the
# same order as the shapes. Principle: each state is a plain per-request
# tensor, so copying one is a slice assignment, and the engine's own machinery
# does the paging.
from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.registry import (
    MambaAttentionBackendEnum,
    register_backend,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

logger = init_logger(__name__)

CONCEPT_STATE = "NCP_CONCEPT_STATE"


class NCPConceptStateMetadataBuilder(AttentionMetadataBuilder):
    """The concept group's page per request, and nothing else.

    It derives from the engine's own builder base rather than standing alone,
    so that the class attributes the engine reads off a builder -- whether it
    reorders a batch, whether it wants the block table's width -- are the
    base's answers and not a list this file has to keep in step with. Graph
    support is the one it has to answer for itself; see below.
    """

    # Any batch, because this group's layer launches nothing: there is no
    # kernel here whose shape a graph could bake. Said explicitly because the
    # base claims NEVER, and the engine takes the weakest claim any backend
    # makes: left at NEVER this one group downgraded the whole engine from
    # FULL_AND_PIECEWISE to PIECEWISE, which took away the per-phase decode
    # graphs, and the first decode step that closed a chunk then asked the
    # concept tower's own wrapper for a graph nobody had captured -- "CUDA
    # graphs must be captured on a non-default stream", a mid-step capture.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    # The engine writes this before it describes a step, for every mamba group
    # whose builder has the attribute. Declaring it is how this group asks.
    mamba_aligned_state_indices: torch.Tensor | None = None

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The layer this group is, found the way the engine finds a layer: by
        # the prefix it registered itself under. The pages belong there rather
        # than here because the model reads them and the model holds the layer.
        context = vllm_config.compilation_config.static_forward_context
        self.store: NCPConceptStore = context[layer_names[0]]

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> None:
        indices = self.mamba_aligned_state_indices
        if indices is None:
            raise RuntimeError(
                "the concept store has no aligned state indices: the engine "
                "writes them for every mamba group in \"align\" cache mode, "
                f"and this group's cache mode is "
                f"{self.kv_cache_spec.mamba_cache_mode}"
            )
        # `req_idx` names the live requests and stops, while `num_reqs` counts
        # the rows the engine padded the step up to. The pages past the live
        # requests stay zero -- the block pool's null block -- so that what the
        # padding computes is written where no request reads it.
        #
        # Column zero of the indices: the engine gives a request one state
        # slot per drafted position and the first is the request's own, which
        # is the only one there is here, since this model refuses speculative
        # decoding.
        live = len(common_attn_metadata.req_idx)
        if indices.shape[0] < live:
            # Taking the smaller of the two here would leave the requests past
            # it pointing at the null block, where the step's padding writes:
            # several live requests would then read one page of whatever
            # padding last computed, which is indistinguishable from the model
            # answering the same prompt differently in different rows.
            raise ValueError(
                f"the engine gave state indices for {indices.shape[0]} "
                f"request(s) and the step has {live} live request(s): the "
                "concept of every live request past the indices would be read "
                "from the null block"
            )
        # The count above is shape alone, which is the most this can check from
        # the host. Whether the pages a step hands out are distinct is a
        # question about their values, and reading a tensor's values is a GPU
        # to CPU synchronization in the middle of every step; a capture batch
        # shares the null page across its dummy requests legitimately, so such
        # a check has a false answer to give as well as a cost.
        self.store.pages.zero_()
        self.store.pages[:live].copy_(indices[:live, 0])

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> None:
        """Every row of a capture is on the null page, because none is a request.

        A capture is built from a dummy batch over a dummy block table, and
        while the engine is measuring what graphs cost it binds a cache of one
        page. A dummy block id is then a page this store does not have, and the
        write lands outside it -- an illegal access inside whichever kernel
        runs next, reported nowhere near here, or, when the memory happens to
        be mapped, a concept of `nan` that the step carries to its answer.
        Page zero is the block pool's null block, which is the honest answer
        for a row no request owns.
        """
        self.store.pages.zero_()


@register_backend(CONCEPT_STATE, is_mamba=True)
class NCPConceptStateBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return CONCEPT_STATE

    @staticmethod
    def get_builder_cls() -> type[NCPConceptStateMetadataBuilder]:
        return NCPConceptStateMetadataBuilder


class NCPConceptStore(nn.Module, MambaBase):
    """The concept state, as two pages the engine owns."""

    def __init__(
        self,
        hidden: int,
        bank: int,
        dtype: torch.dtype,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.bank = bank
        self.dtype = dtype
        self.prefix = prefix
        config = get_current_vllm_config()
        device = config.device_config.device
        # Captured here because this is where the config is set. The engine
        # asks a layer for its checkpoint alignment while collecting cache
        # specs, outside any config context, and reading it there raises.
        self.cache_mode = config.cache_config.mamba_cache_mode
        self.stride = config.model_config.concept_stride
        # One null page each, until the engine binds the pool over them. The
        # engine's memory probe runs a step before the pool exists, and a probe
        # has no requests of the engine's: every row of it is on page zero,
        # which is this one, and what it writes there nothing reads.
        self.kv_cache: tuple[torch.Tensor, ...] = (
            torch.zeros((1, hidden), dtype=dtype, device=device),
            torch.zeros((1, bank, hidden), dtype=dtype, device=device),
        )
        # Where each request of the step keeps its state, filled by this type's
        # builder. One entry per seat plus the one the engine's padding uses;
        # held for the model's lifetime, because a captured step reads it at
        # the address the capture saw.
        self.pages = torch.zeros(
            config.scheduler_config.max_num_seqs + 1,
            dtype=torch.long,
            device=device,
        )
        # How a layer becomes visible to the engine: the registry it walks for
        # cache specs is this context, keyed by the layer's prefix. A layer
        # that declares state and is not in it is a layer whose state is never
        # allocated.
        context = config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        # The geometry every page index here is checked against by the device
        # and by nothing else: an index past this many pages is an illegal
        # access inside whichever kernel runs next, nowhere near its cause.
        logger.info(
            "concept store bound to %d pages of %s and %s",
            self.kv_cache[0].shape[0],
            tuple(self.kv_cache[0].shape[1:]),
            tuple(self.kv_cache[1].shape[1:]),
        )

    def get_state_shape(self) -> Iterable[tuple[int, ...]]:
        return ((self.hidden,), (self.bank, self.hidden))

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        # Both are the model's dtype, because both are read as they were
        # written.
        return (self.dtype, self.dtype)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum[CONCEPT_STATE]

    def get_prefill_checkpoint_alignment(self) -> int | None:
        """The grid this state can be exported on, in text positions.

        A concept is complete only where a chunk closes, so the state this
        layer holds is exportable at every multiple of the stride and nowhere
        between. Declaring it matters twice over: the engine takes the least
        common multiple across the layers, and a layer that declares nothing
        turns the whole model's answer into `None` -- which is what sent every
        mamba group's cache lookup down the fine-grained path, looking for
        hashes at a granularity those groups never cached, and no prefix ever
        hit.
        """
        return self.stride if self.cache_mode == "align" else None

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        """The spec, once it is known that a page boundary is a chunk boundary.

        Everything this file argues rests on it. A page holds the state after
        its last position, and the state this page holds is a *complete*
        concept with no partial sum beside it -- true exactly when the block
        size is a multiple of the concept stride. The engine settles the block
        size from the attention page before this runs, so this is where the two
        meet.
        """
        stride = vllm_config.model_config.concept_stride
        block = vllm_config.cache_config.mamba_block_size
        if block % stride:
            raise ValueError(
                f"the mamba block size is {block}, which is not a multiple of "
                f"the concept stride {stride}: a block boundary would fall "
                "inside a chunk, and the concept this page holds would be "
                "missing the positions after it"
            )
        return super().get_kv_cache_spec(vllm_config)

    def forward(self, *args, **kwargs):
        raise AssertionError(
            "the concept store declares state and runs nothing; "
            "the arithmetic belongs to ConceptState"
        )


def concept_state_copy_funcs():
    """Where each of the two states is read from when a slot is resumed.

    A copy function does not copy: it answers where the source is and how much
    of it there is, and the engine's fused kernel moves it. Each of these
    states is one row per page, so the source is the row of the block the
    request is resuming from, and the count is that row's own elements -- the
    same answer `get_temporal_copy_spec` gives for an ssm state, which is the
    shape of state these are.

    One function per shape, in the order `get_state_shape` gives them.
    """
    return (get_temporal_copy_spec,) * 2
