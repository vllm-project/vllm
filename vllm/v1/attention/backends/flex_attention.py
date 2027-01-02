# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with FlexAttention."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any, ClassVar, NamedTuple

import torch
import torch._dynamo.decorators
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    AuxRequest,
    BlockMask,
    _mask_mod_signature,
    _score_mod_signature,
    and_masks,
    create_block_mask,
    flex_attention,
    or_masks,
)

import vllm.envs as envs
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention import Attention
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    async_tensor_h2d,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import get_attn_type_from_layers
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    is_quantized_kv_cache,
)

torch._dynamo.config.recompile_limit = 16
# Masks can outlive subsequent builds, so their tensors must not be backed by
# the reusable output buffers of Inductor CUDA graph trees.
create_block_mask_compiled = torch.compile(create_block_mask, fullgraph=True)
flex_attention_compiled = torch.compile(flex_attention, fullgraph=True)

_MAX_DIRECT_BUILD_BLOCK_N = 64


def _offsets_to_doc_ids_tensor(
    offsets_cpu: torch.Tensor, device: torch.device
) -> torch.Tensor:
    # Build on CPU (so `repeat_interleave` doesn't force a GPU->CPU sync to
    # learn the data-dependent output length) and upload non-blocking.
    counts = offsets_cpu[1:] - offsets_cpu[:-1]
    doc_ids = torch.repeat_interleave(
        torch.arange(len(counts), dtype=torch.int32), counts
    )
    return async_tensor_h2d(doc_ids, device=device)


def pad_to_multiple(x: torch.Tensor, multiple: int, dim: int):
    difference = (multiple - (x.shape[dim] % multiple)) % multiple
    if difference == 0:
        return x

    dim = dim if dim >= 0 else x.ndim + dim
    pad_list = []

    for i in range(x.ndim - 1, dim - 1, -1):
        if i == dim:
            pad_list.extend([0, difference])
        else:
            pad_list.extend([0, 0])

    return F.pad(x, pad_list, mode="constant", value=0)


class FlexAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
    ]

    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "FLEX_ATTENTION"

    @classmethod
    def supports_rswa(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """FlexAttention supports both decoder and encoder-only attention."""
        return attn_type in (AttentionType.DECODER, AttentionType.ENCODER_ONLY)

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Flex flattens the (B, N) block/token axes into a single token dim, which
        # only LBNHC's strides allow as a zero-copy view of the layer cache.
        return (KVCacheLayout.LBNHC,)

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        """FlexAttention supports full attention for image tokens."""
        return True

    @staticmethod
    def get_impl_cls() -> type["FlexAttentionImpl"]:
        return FlexAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["FlexAttentionMetadataBuilder"]:
        return FlexAttentionMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return []

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]


# @torch.compile(fullgraph=True, mode="reduce-overhead")
def physical_to_logical_mapping(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    total_blocks: int,
) -> torch.Tensor:
    """Creates an inverse mapping from physical block locations to logical indices.

    The original block_table maps from logical blocks to physical locations:

    Logical to Physical (Original block_table):
    ┌───────────────────────────────────────────┐
    │ Request 0:                                │
    │                                           │
    │ Logical Blocks:  0  1  2  3  4  5  6  7   │
    │                  │  │  │  │  │  │  │  │   │
    │                  v  v  v  v  v  v  v  v   │
    │ Physical Blocks: 3  5  1  7  4  2  0  6   │
    └───────────────────────────────────────────┘

    This function creates the inverse mapping:

    Physical to Logical (Inverse mapping):
    ┌───────────────────────────────────────────┐
    │ Request 0:                                │
    │                                           │
    │ Physical Blocks: 0  1  2  3  4  5  6  7   │
    │                  │  │  │  │  │  │  │  │   │
    │                  v  v  v  v  v  v  v  v   │
    │ Logical Blocks:  6  2  5  0  4  1  7  3   │
    └───────────────────────────────────────────┘

    If multiple logical blocks map to the same physical block,
    this function returns the latest (maximum) logical block index.

    If a physical block is not mapped to by any logical block,
    its value in the result will be -1.

    IMPORTANT: Garbage Value Protection
    ────────────────────────────────────
    The block_table tensor may contain garbage values in unused positions
    (beyond the actual sequence length). For example, if a sequence only
    needs 3 blocks but the table has space for 8:

        block_table[0] = [10, 25, 7, 999, 1234, 888, ...]
                                    ^^^^^^^^^^^^^^^^^^^^
                                    garbage values

    These garbage values can cause issues because:
    1. They may map to valid physical blocks by coincidence
    2. The scatter_ operation will assign them logical indices
    3. Later attention computations may incorrectly access these blocks

    To prevent this, we use seq_lens and block_size to mask out unused
    entries, ensuring only valid block references are processed.

    IMPORTANT: Reused physical blocks (sliding-window / hybrid attention)
    ────────────────────────────────────────────────────────────────────
    For some attention types, physical cache blocks can be reused over time.
    This can cause the same physical block id to appear multiple times in a row
    of `block_table` at different logical block indices. In that case, only the
    latest logical block index corresponds to the current contents of that
    physical block. Therefore, the inverse mapping must pick the maximum logical
    block index for each physical block id.

    Args:
        block_table: Tensor of shape [max_reqs, max_num_blocks]
            mapping logical blocks to physical locations. May contain
            garbage values in unused positions.
        seq_lens: Tensor of sequence lengths for each request. Used to
            determine how many blocks are actually needed per sequence.
        block_size: Size of each block in tokens. Used with seq_lens to
            compute the number of valid blocks per sequence.
        total_blocks: Total number of physical blocks available

    Returns:
        A tensor of shape [max_reqs, total_blocks] where each entry
        physical_to_logical[req_id, physical_block] contains the logical
        block index for that physical block, or -1 if unused.

    """
    pages, logical = _valid_block_entries(block_table, seq_lens, block_size)
    physical_to_logical = torch.full(
        (block_table.shape[0], total_blocks), -1, dtype=torch.long, device=pages.device
    )
    physical_to_logical.scatter_reduce_(-1, pages, logical, reduce="amax")
    # NB - Seems like block 0 is always empty so we reset it manually
    physical_to_logical[:, 0] = -1
    return physical_to_logical


def _valid_block_entries(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    kv_start: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Physical page and logical block index of each block_table entry, both
    int64. Entries past a request's seq_len (garbage) or wholly before its
    kv_start token map to page 0, logical 0.
    """
    logical = torch.arange(block_table.shape[1], device=block_table.device)[None, :]
    mask = logical * block_size < seq_lens[:, None]
    if kv_start is not None:
        mask &= (logical + 1) * block_size > kv_start[:, None]
    pages = torch.where(mask, block_table, 0).to(torch.int64)
    return pages, torch.where(mask, logical, 0)


PAGE_OWNER_BITS = 64


def page_ownership_tables(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    num_pages: int,
    num_words: int,
    kv_start: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Request-independent page tables for the batch-invariant mask.

    Indexing `physical_to_logical[q_req, page]` inside a mask_mod changes the
    generated FlexAttention kernel's reduction order on ROCm (seen on gfx950),
    which breaks batch invariance
    (https://github.com/vllm-project/vllm/issues/66460). These tables let the
    mask look up only by page.

    A live page maps to the same logical block in every request that uses it
    (it is either private or a shared prefix block), so the per-page logical
    block is the max over requests. Ownership is a bitmask split into 64-bit
    words: request `r` owns page `p` iff bit `r % 64` of
    `page_owner_bits[r // 64, p]` is set.

    Args:
        block_table: `[num_reqs, max_num_blocks]` logical-to-physical table.
        seq_lens: `[num_reqs]` sequence lengths.
        block_size: Tokens per block.
        num_pages: Number of physical pages.
        num_words: Number of 64-bit words; must cover `num_reqs`.
        kv_start: `[num_reqs]` first token any query of the step can attend
            (sliding window). Earlier blocks may have been freed and reused
            without being nulled in the block table, so they are skipped.

    Returns:
        `page_to_logical` of shape `[num_pages]` and `page_owner_bits` of
        shape `[num_words, num_pages]`, both int64.

    """
    num_reqs = block_table.shape[0]
    assert num_reqs <= num_words * PAGE_OWNER_BITS
    pages, logical = _valid_block_entries(block_table, seq_lens, block_size, kv_start)
    page_to_logical = torch.full(
        (num_pages,), -1, dtype=torch.int64, device=pages.device
    )
    page_to_logical.scatter_reduce_(0, pages.flatten(), logical.flatten(), "amax")
    page_to_logical[:1] = -1  # null block; a slice fill avoids an H2D copy
    # Keep only each page's live entry: a request lists it at most once there
    # (earlier entries of a reused page are stale), so summing the distinct
    # per-request bits is a bitwise OR (bit 63 wraps to the sign bit, which
    # is still exact in two's complement).
    reqs = torch.arange(num_reqs, device=pages.device)[:, None]
    bits = torch.where(
        logical == page_to_logical[pages], 1 << (reqs % PAGE_OWNER_BITS), 0
    )
    page_owner_bits = torch.zeros(
        num_words * num_pages, dtype=torch.int64, device=pages.device
    )
    page_owner_bits.scatter_add_(
        0, ((reqs // PAGE_OWNER_BITS) * num_pages + pages).flatten(), bits.flatten()
    )
    return page_to_logical, page_owner_bits.view(num_words, num_pages)


def unique_static_unsorted(
    x: torch.Tensor,
    *,
    M: int,  # maximum positive value (0 is “skip me”)
    dim: int = -1,  # axis along which to deduplicate
    ignored_val: int = 0,  # value to ignore
    pad_val: int = -1,  # sentinel for unused slots
) -> torch.Tensor:
    """- Keeps the first occurrence of each non-zero value while preserving order,
      then left-packs those uniques and fills the rest with `pad_val`.
    - Returns (packed, keep_mask) with the *same shape* as `x`.
    - Requires that all values be in the range [0, M]
    - Skips ignored_val

    Works on CPU or GPU, no Python loops, O(B·N) time / O(B·M) memory.

    Example:
    x =[3, 1, 0, 1, 2], M=3, ignored_val=0 => [3, 1, 2, -1, -1]

    """
    if not (-1 <= pad_val <= M):
        raise ValueError("`pad_val` must lie in [-1, M]")

    # ── move `dim` to the end so we can treat tensor as [B, N] ──────────
    dim = dim % x.ndim
    x_perm = x.movedim(dim, -1)  # shape [..., N]
    B, N = x_perm.numel() // x_perm.shape[-1], x_perm.shape[-1]
    x_flat = x_perm.reshape(B, N)  # [B, N]

    device = x.device
    idx = torch.arange(N, device=device).expand(B, N)  # per-row indices

    # ── build first-occurrence table for every v ∈ [0, M] ───────────────
    first_idx = torch.full((B, M + 1), N, device=device)  # “∞”
    # scatter_reduce_: first_idx[b, v] = min(first_idx[b, v], i) for each i
    first_idx.scatter_reduce_(1, x_flat, idx, reduce="amin")

    # ── keep mask: first occurrence *and* value ≠ 0 ─────────────────────
    keep = (x_flat != ignored_val) & (idx == first_idx.gather(1, x_flat))  # [B, N]

    # ── left-pack uniques into a fresh tensor ───────────────────────────
    # Route non-kept entries to a garbage slot at column N so we can do a
    # single scatter rather than using torch.nonzero (which would force a
    # GPU->CPU sync to enumerate kept positions).
    dest_pos = torch.cumsum(keep.to(torch.long), dim=1) - 1  # where to go
    dest_pos = torch.where(keep, dest_pos, N)
    packed_extended = torch.full((B, N + 1), pad_val, device=device, dtype=x_flat.dtype)
    packed_flat = packed_extended.scatter_(1, dest_pos, x_flat)[:, :N]

    # ── restore original layout ─────────────────────────────────────────
    packed = packed_flat.reshape(x_perm.shape).movedim(-1, dim)
    return packed


def causal_mask_mod(
    b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
):
    return q_idx >= kv_idx


def bidirectional_mask_mod(
    b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
):
    return q_idx >= 0


# Type alias for the block sparsity hint callable signature.
_block_sparsity_hint_signature = Callable[
    [torch.Tensor, torch.Tensor, int], torch.Tensor
]


class BlockSparsityHint(NamedTuple):
    """This prunes KV blocks from the BlockMask before the flex_attention kernel
    is invoked, so that blocks that are fully masked never get loaded.
    Use this with custom mask_mods that are sparse to avoid
    the kernel iterating over all KV blocks unnecessarily.

    Attributes:
        hint_fn: (q_block_idx [num_tokens, 1], kv_block_idx [1, num_kv_blocks],
            block_size int) -> bool Tensor [num_tokens, num_kv_blocks].
            Returns True for block pairs that may contain non-masked elements.

    """

    hint_fn: _block_sparsity_hint_signature


def copy_to_persistent(dst, src):
    sliced = dst[tuple(slice(0, s) for s in src.shape)]
    sliced.copy_(src)
    return sliced


@dataclass
class FlexAttentionMetadata:
    causal: bool
    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    # CPU-resident copy of query_start_loc used to derive doc_ids without a
    # GPU->CPU sync from repeat_interleave's data-dependent output size.
    query_start_loc_cpu: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor

    # Block info
    total_cache_tokens: int
    block_size: int
    max_possible_sequence_length: int
    num_reqs: int
    # None when page_to_logical/page_owner_bits are used instead.
    physical_to_logical: torch.Tensor | None
    decode_offset: torch.Tensor
    num_blocks_per_seq: torch.Tensor
    persistent_kv_indices: torch.Tensor
    persistent_kv_num_blocks: torch.Tensor
    persistent_doc_ids: torch.Tensor

    # For logging.
    num_input_tokens: int = 0  # Number of tokens including padding.

    # Flex Metadata
    num_blocks = 0
    block_mask: BlockMask | None = None
    score_mod: _score_mod_signature | None = None
    logical_mask_mod: _mask_mod_signature = causal_mask_mod
    uses_paged_kv: bool = True
    doc_ids: torch.Tensor | None = None
    direct_build: bool = True
    q_block_size: int = 16
    kv_block_size: int = 16
    transformed_score_mod: _score_mod_signature | None = None
    sliding_window: int | None = None
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None = None
    use_mm_prefix: bool = True
    block_sparsity_hint: BlockSparsityHint | None = None
    # Shared only by encoder layers in this batch that alternate window sizes.
    encoder_masks_by_window: dict[int | None, BlockMask] | None = None
    # Reference Sliding Window Attention (R-SWA): per-request prefix length
    # (prompt/image tokens stay globally visible) plus a sliding window over
    # generated tokens. Both must be set to enable.
    rswa_prefix_lens: torch.Tensor | None = None
    rswa_window: int | None = None
    # Request-independent page tables (see page_ownership_tables). When set,
    # the paged mask avoids request-indexed 2D lookups.
    page_to_logical: torch.Tensor | None = None
    page_owner_bits: torch.Tensor | None = None

    @cached_property
    def logical_block_ids(self):
        return torch.arange(
            cdiv(self.max_seq_len, self.block_size),
            device=self.block_table.device,
            dtype=torch.long,
        )

    def _convert_physical_to_logical(
        self,
        request_lookup: torch.Tensor,
        q_idx: torch.Tensor,
        physical_kv_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert physical indices to logical indices for both query and kv.

        NB is_within_lower_bound: do sequences start on block_boundaries?

        Returns:
            tuple of (is_valid, logical_q_idx, logical_kv_idx)

        """
        # Map query indices to corresponding request indices
        q_req = request_lookup[q_idx]

        # Convert physical KV indices to logical indices
        physical_kv_block = physical_kv_idx // self.block_size
        physical_kv_offset = physical_kv_idx % self.block_size
        if self.page_to_logical is not None:
            assert self.page_owner_bits is not None
            logical_block_idx = self.page_to_logical[physical_kv_block]
            # Pick the owner word for q_req with a fixed select chain, so every
            # lookup is indexed by page only. Split with unbind: int indices in
            # a traced mask_mod become device tensors (a GPU<->CPU sync).
            word_idx = q_req // PAGE_OWNER_BITS
            owner_words = self.page_owner_bits.unbind(0)
            owner_word = owner_words[0][physical_kv_block]
            for w in range(1, len(owner_words)):
                owner_word = torch.where(
                    word_idx == w, owner_words[w][physical_kv_block], owner_word
                )
            owner_bit = torch.ones_like(q_req, dtype=torch.int64) << (
                q_req % PAGE_OWNER_BITS
            ).to(torch.int64)
            owns_block = (owner_word & owner_bit) != 0
            live_block = (logical_block_idx >= 0) & owns_block
        else:
            assert self.physical_to_logical is not None
            logical_block_idx = self.physical_to_logical[q_req, physical_kv_block]
            live_block = logical_block_idx >= 0
        logical_kv_idx = logical_block_idx * self.block_size + physical_kv_offset

        # Determine valid kv indices
        within_upper_bound = logical_kv_idx < self.seq_lens[q_req]
        within_lower_bound = logical_kv_idx >= 0
        is_valid = live_block & within_upper_bound & within_lower_bound

        # Convert physical query indices to logical indices
        local_q_idx = q_idx - self.query_start_loc[q_req]
        logical_q_idx = local_q_idx + self.decode_offset[q_req]

        return is_valid, logical_q_idx, logical_kv_idx

    def get_paged_mask_mod(self) -> _mask_mod_signature:
        """Creates the mask_mod function for FlexAttention.

        This function creates the combined mask mod function that handles:
            1. The paged attention block mapping
            2. The mapping from packed query sequences to logical query entries

        It also by defaults adds the decoding offset to the query indices.
        With this info we create the "logical" indices that are passed to
        mask_mod functions. This allows mask mod functions to be agnostic to
        layout of the query and key/value tensors.
        """
        assert self.doc_ids is not None

        def final_mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            physical_kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            (is_valid, logical_q_idx, logical_kv_idx) = (
                self._convert_physical_to_logical(self.doc_ids, q_idx, physical_kv_idx)
            )
            return is_valid & self.logical_mask_mod(b, h, logical_q_idx, logical_kv_idx)

        return final_mask_mod

    def get_bidirectional_mask_mod(self) -> _mask_mod_signature:
        """Creates the encoder mask_mod function for FlexAttention.

        Since the encoder bidirectional attention doesn't run with
        KV cache, this function creates a mask based on the
        packed query sequences.
        """
        # Create a lookup mapping from query indices -> request number
        request_lookup = _offsets_to_doc_ids_tensor(
            self.query_start_loc_cpu, self.query_start_loc.device
        )

        def final_mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            return request_lookup[q_idx] == request_lookup[kv_idx]

        return final_mask_mod

    def get_sliding_window_mask_mod(self) -> _mask_mod_signature:
        """Creates the sliding window mask_mod function for FlexAttention.

        Note that the sliding window mask here is bidirectional, we need
        to mask it with the bidirectional/causal mask for encoder/decoder.
        """
        if self.sliding_window is None:
            raise ValueError("sliding_window must be set for sliding window attention")

        window = self.sliding_window

        def sliding_window_mask_mod(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return torch.abs(q_idx - kv_idx) < window

        def final_mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            physical_kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            (is_valid, logical_q_idx, logical_kv_idx) = (
                self._convert_physical_to_logical(self.doc_ids, q_idx, physical_kv_idx)
            )
            return torch.where(
                is_valid,
                sliding_window_mask_mod(b, h, logical_q_idx, logical_kv_idx),
                False,
            )

        return final_mask_mod if self.uses_paged_kv else sliding_window_mask_mod

    def get_prefix_lm_mask_mod(self) -> _mask_mod_signature:
        """Creates the prefix LM mask_mod function for FlexAttention."""
        assert self.doc_ids is not None
        request_lookup = self.doc_ids

        def prefix_lm_mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            cu_q_idx: torch.Tensor,
            q_idx: torch.Tensor,
            kv_idx: torch.Tensor,
        ):
            mask = torch.zeros_like(q_idx, dtype=torch.bool)
            for req, doc_range_lst in (self.mm_prefix_range or {}).items():
                req_mask = request_lookup[cu_q_idx] == req
                for start, end in doc_range_lst:
                    doc_mask_q = (q_idx >= start) & (q_idx <= end)
                    doc_mask_kv = (kv_idx >= start) & (kv_idx <= end)
                    mask = mask | (req_mask & doc_mask_q & doc_mask_kv)
            return mask

        def final_mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            physical_kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            (is_valid, logical_q_idx, logical_kv_idx) = (
                self._convert_physical_to_logical(self.doc_ids, q_idx, physical_kv_idx)
            )
            return torch.where(
                is_valid,
                prefix_lm_mask_mod(b, h, q_idx, logical_q_idx, logical_kv_idx),
                False,
            )

        return final_mask_mod

    def get_rswa_mask_mod(self) -> _mask_mod_signature:
        """Creates the Reference Sliding Window Attention (R-SWA) mask_mod.

        R-SWA keeps the whole prefix (image + prompt tokens, i.e. logical index
        `< prefix_len`) globally visible while generated tokens additionally
        attend a fixed sliding window of recent tokens. This term is combined
        with the base causal mask via logical AND, so it only ever *removes*
        far-away generated tokens that fall outside the window and outside the
        prefix.
        """
        assert self.doc_ids is not None
        assert self.rswa_prefix_lens is not None
        assert self.rswa_window is not None
        doc_ids = self.doc_ids
        prefix_lens = self.rswa_prefix_lens
        window = self.rswa_window

        def rswa_mask_mod(
            q_req: torch.Tensor,
            logical_q_idx: torch.Tensor,
            logical_kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            prefix_len = prefix_lens[q_req]
            in_prefix = logical_kv_idx < prefix_len
            in_window = (logical_q_idx - logical_kv_idx) < window
            return in_prefix | in_window

        def final_mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            physical_kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            (is_valid, logical_q_idx, logical_kv_idx) = (
                self._convert_physical_to_logical(doc_ids, q_idx, physical_kv_idx)
            )
            q_req = doc_ids[q_idx]
            return torch.where(
                is_valid,
                rswa_mask_mod(q_req, logical_q_idx, logical_kv_idx),
                False,
            )

        return final_mask_mod

    def get_mask_mod(self):
        # Stage-1: initialize the base mask_mod
        # (causal mask for decoder or bidirectional mask for encoder)
        if self.uses_paged_kv:
            mask_mod = self.get_paged_mask_mod()
        else:
            mask_mod = self.get_bidirectional_mask_mod()
        # stage-2: add external mask_mod for special attention during
        # forwarding runtime to create the combined mask_mod.
        if self.sliding_window is not None:
            # Add sliding window mask for sliding window attention
            sliding_window_mask_mod = self.get_sliding_window_mask_mod()
            mask_mod = and_masks(mask_mod, sliding_window_mask_mod)
        if self.use_mm_prefix and self.mm_prefix_range:
            # Add prefix LM mask for vision-language prefix LM attention
            prefix_lm_mask_mod = self.get_prefix_lm_mask_mod()
            mask_mod = or_masks(mask_mod, prefix_lm_mask_mod)
        if self.rswa_window is not None and self.rswa_prefix_lens is not None:
            # Reference Sliding Window Attention: AND with the base causal mask
            # (prefix stays global, generated tokens use a sliding window).
            mask_mod = and_masks(mask_mod, self.get_rswa_mask_mod())
        return mask_mod

    def get_transformed_score_mod(self) -> _score_mod_signature | None:
        """Creates the transformed score_mod function for FlexAttention.

        This function wraps the user's score_mod to handle physical-to-logical
        index conversion, similar to how get_mask_mod works for mask functions.
        """
        if self.score_mod is None:
            return None

        # Create a lookup mapping from query indices -> request number
        request_lookup = _offsets_to_doc_ids_tensor(
            self.query_start_loc_cpu, self.query_start_loc.device
        )
        user_score_mod = self.score_mod

        def transformed_score_mod(
            score: torch.Tensor,
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            physical_kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            (is_valid, logical_q_idx, logical_kv_idx) = (
                self._convert_physical_to_logical(
                    request_lookup, q_idx, physical_kv_idx
                )
            )

            return torch.where(
                is_valid,
                user_score_mod(
                    score, b, h, logical_q_idx, logical_kv_idx, physical_q=q_idx
                ),
                -float("inf"),
            )

        return transformed_score_mod

    def _build_block_mask_direct(self) -> BlockMask:
        """Direct block mask construction for paged KV cache attention.

        This method constructs the block mask directly using
        BlockMask.from_kv_blocks which is much more efficient than the
        generic create_block_mask approach.

        The direct path works as follows:
        1. For each query token, fetch blocks from block_table using max_seq_len
           and exclude out of sliding window blocks if needed.
           (this fetches more blocks than needed for shorter sequences)
        2. Group query tokens into chunks of q_block_size
        3. For each group, deduplicate the blocks using unique_static_unsorted
        4. Create BlockMask using the deduplicated block indices

        Over-estimation occurs when a group of q_block_size tokens contains
        multiple sequence IDs (doc_ids). In this case, we fetch ALL blocks for
        each sequence represented in the group, even though individual query
        tokens may only need a subset of those blocks based on causal masking
        and their position.

        """
        page_to_block_ratio = self.kv_block_size // self.block_size
        if page_to_block_ratio != 1:
            raise ValueError(
                f"FlexAttention currently requires the cache block size "
                f"({self.block_size}) to be equal to the kv_block_size "
                f"({self.kv_block_size}). Please check your model's "
                f"configuration."
            )

        used_pages = self.block_table[
            self.doc_ids, : cdiv(self.max_seq_len, self.block_size)
        ]

        # block_table slots beyond each request's seq_len may contain garbage
        # physical page ids (see physical_to_logical_mapping). With batched
        # decode, max_seq_len is the batch max while shorter requests still
        # index all columns up to that max unless masked here.
        num_blocks = self.num_blocks_per_seq[self.doc_ids]
        past_seq = self.logical_block_ids[None, :] >= num_blocks[:, None]
        used_pages.masked_fill_(past_seq, 0)

        custom_hint = self.block_sparsity_hint is not None
        use_rswa = self.rswa_window is not None and self.rswa_prefix_lens is not None
        needs_per_q_pruning = (
            self.causal or self.sliding_window or custom_hint or use_rswa
        )

        if needs_per_q_pruning:
            device = used_pages.device
            assert self.doc_ids is not None
            token_indices = torch.arange(
                self.doc_ids.shape[0], device=device, dtype=torch.long
            )
            logical_q_idx = (
                token_indices
                - self.query_start_loc[self.doc_ids]
                + self.decode_offset[self.doc_ids]
            )
            block_starts = self.logical_block_ids * self.block_size
            block_ends = block_starts + self.block_size

            if self.causal:
                future_blocks = block_starts[None, :] > logical_q_idx[:, None]
                used_pages.masked_fill_(future_blocks, 0)

            if self.sliding_window:
                assert self.sliding_window is not None
                min_kv_idx = torch.clamp(
                    logical_q_idx - (self.sliding_window - 1), min=0
                )
                min_block_idx = min_kv_idx // self.block_size
                sliding_mask = self.logical_block_ids >= min_block_idx[:, None]
                used_pages.masked_fill_(~sliding_mask, 0)
            if use_rswa:
                # R-SWA keeps prefix KV globally visible and applies a sliding
                # window over generated tokens. Prune blocks that fall entirely
                # in the "hole" between prefix_len and the current window so
                # FlexAttention does not gather invalid paged-KV slots (this
                # mirrors uniform sliding-window block pruning above).
                assert self.rswa_prefix_lens is not None
                assert self.rswa_window is not None
                prefix_len = self.rswa_prefix_lens[self.doc_ids]
                min_kv_window = torch.maximum(
                    prefix_len,
                    logical_q_idx - (self.rswa_window - 1),
                )
                in_gap = (block_starts[None, :] >= prefix_len[:, None]) & (
                    block_ends[None, :] <= min_kv_window[:, None]
                )
                used_pages.masked_fill_(in_gap, 0)
            if custom_hint:
                assert self.block_sparsity_hint is not None
                q_block_idx = logical_q_idx // self.block_size
                hint_mask = self.block_sparsity_hint.hint_fn(
                    q_block_idx[:, None],
                    self.logical_block_ids[None, :],
                    self.block_size,
                )
                used_pages.masked_fill_(~hint_mask, 0)

        used_pages_padded = pad_to_multiple(
            used_pages, multiple=self.q_block_size, dim=0
        )
        used_pages_padded = used_pages_padded.reshape(
            used_pages_padded.shape[0] // self.q_block_size, -1
        )
        used_pages_padded = used_pages_padded // page_to_block_ratio
        kv_indices = unique_static_unsorted(
            (used_pages_padded.long()), M=self.num_blocks
        ).to(torch.int32)
        kv_indices = copy_to_persistent(self.persistent_kv_indices, kv_indices)

        kv_num_blocks = (kv_indices >= 0).sum(dim=-1).to(torch.int32)
        kv_num_blocks = copy_to_persistent(self.persistent_kv_num_blocks, kv_num_blocks)

        block_mask_kwargs = {
            "seq_lengths": (self.num_actual_tokens, self.total_cache_tokens),
            "kv_num_blocks": kv_num_blocks[None, None],
            "kv_indices": kv_indices[None, None],
            "full_kv_num_blocks": None,
            "full_kv_indices": None,
            "BLOCK_SIZE": (self.q_block_size, self.kv_block_size),
            "mask_mod": self.mask_mod,
            "compute_q_blocks": False,
        }
        return BlockMask.from_kv_blocks(**block_mask_kwargs)

    def build_block_mask(self) -> BlockMask:
        cache = self.encoder_masks_by_window
        if cache is not None and self.sliding_window in cache:
            return cache[self.sliding_window]
        mask_mod = self.get_mask_mod()
        kv_len = (
            self.total_cache_tokens if self.uses_paged_kv else self.num_actual_tokens
        )
        mask = create_block_mask_compiled(
            mask_mod,
            None,
            None,
            self.num_actual_tokens,
            kv_len,
            device=self.block_table.device,
            BLOCK_SIZE=(self.q_block_size, self.kv_block_size),
        )

        if cache is not None:
            cache[self.sliding_window] = mask
        return mask

    def __post_init__(self):
        # Create a lookup mapping from query indices -> request number
        self.doc_ids = _offsets_to_doc_ids_tensor(
            self.query_start_loc_cpu, self.query_start_loc.device
        )
        self.doc_ids = copy_to_persistent(self.persistent_doc_ids, self.doc_ids)
        self.num_blocks = self.total_cache_tokens // self.block_size

        self.mask_mod = self.get_mask_mod()
        self.transformed_score_mod = self.get_transformed_score_mod()


class FlexAttentionMetadataBuilder(AttentionMetadataBuilder[FlexAttentionMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.cache_config = vllm_config.cache_config

        self.num_heads_q = self.model_config.get_num_attention_heads(
            self.parallel_config
        )
        self.num_heads_kv = self.model_config.get_num_kv_heads(self.parallel_config)
        self.headdim = self.model_config.get_head_size()
        self.block_size = kv_cache_spec.block_size
        self.kv_cache_spec = kv_cache_spec
        layers = get_layers_from_vllm_config(vllm_config, Attention, layer_names)
        self.uses_paged_kv = (
            get_attn_type_from_layers(vllm_config, layer_names)
            != AttentionType.ENCODER_ONLY
        )
        uses_paged_kv = self.uses_paged_kv
        sliding_windows = {
            getattr(layer.impl, "sliding_window", None) for layer in layers.values()
        }
        self.mixed_encoder_windows = not uses_paged_kv and len(sliding_windows) > 1
        self.sliding_window = (
            sliding_windows.pop() if len(sliding_windows) == 1 else None
        )
        self.direct_build: bool = True

        self.q_block_size, self.kv_block_size = self._get_block_sizes(
            vllm_config.attention_config,
            self.block_size,
            uses_paged_kv,
        )

        if self.direct_build and self.kv_block_size != self.block_size:
            self.direct_build = False

        self.max_model_len = self.model_config.max_model_len
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_num_query_groups = cdiv(max_num_batched_tokens, self.q_block_size)
        max_num_pages_per_seq = cdiv(self.max_model_len, self.block_size)
        self.max_num_kv_indices = self.q_block_size * max_num_pages_per_seq
        # R-SWA uses q_block_size=1 so block lists are not merged across requests
        # in a q-group (mixed-length batches otherwise gather foreign paged-KV).
        self.max_num_rswa_query_groups = max_num_batched_tokens
        # +1 sentinel column: the flex-attention kernel's get_offset_for_next_block
        # always prefetches kv_indices[q, kv_num_blocks] (one past the last valid
        # entry) to compute the jump offset for the next loop iteration.  When
        # kv_num_blocks[q] == W (every page of the sequence is live), that prefetch
        # reads column W of the persistent buffer.  Without the extra column this
        # would land on stale data from a previous step (the buffer is wider than W
        # but is never fully zeroed), producing an out-of-bounds K/V pointer and a
        # CUDA illegal memory access.  Allocating W_max+1 columns and initialising
        # the whole buffer to -1 ensures the sentinel slot is always safe to read.
        self.max_num_rswa_kv_indices = max_num_pages_per_seq + 1
        self.persistent_kv_num_blocks = torch.empty(
            self.max_num_query_groups, dtype=torch.int32, device=device
        )
        self.persistent_rswa_kv_num_blocks = torch.empty(
            self.max_num_rswa_query_groups, dtype=torch.int32, device=device
        )
        self.persistent_offset_tensor = torch.empty(
            max_num_seqs, dtype=torch.int32, device=device
        )
        self.persistent_query_start_loc = torch.empty(
            max_num_seqs + 1, dtype=torch.int32, device=device
        )
        self.persistent_seq_lens = torch.empty(
            max_num_seqs, dtype=torch.int32, device=device
        )
        # Persistent buffer for R-SWA per-request prefix lengths so the device
        # address stays stable across steps (required for CUDA graph replay).
        self.rswa_window: int | None = self.model_config.rswa_window
        self.persistent_rswa_prefix_lens: torch.Tensor | None = None
        if self.rswa_window is not None:
            self.persistent_rswa_prefix_lens = torch.empty(
                max_num_seqs, dtype=torch.int32, device=device
            )
        self.persistent_doc_ids = torch.empty(
            max_num_batched_tokens, dtype=torch.int32, device=device
        )

        # initialize later when we can access block_table
        self.persistent_physical_to_logical = None
        self.persistent_page_to_logical: torch.Tensor | None = None
        self.persistent_page_owner_bits: torch.Tensor | None = None
        self.persistent_kv_indices = None
        self.persistent_rswa_kv_indices = None

        self.custom_logical_mask_mod: _mask_mod_signature | None = None
        if self._uses_full_cudagraphs():
            layers = get_layers_from_vllm_config(
                vllm_config, Attention, self.layer_names
            )
            self.custom_logical_mask_mod = self._maybe_get_custom_mask_mod(layers)

    @staticmethod
    def _get_block_sizes(
        attn_cfg,
        cache_block_size: int,
        uses_paged_kv: bool,
    ) -> tuple[int, int]:
        # Small blocks are efficient with the direct mask builder, which maps
        # logical blocks to paged KV cache blocks without materializing and
        # sorting a generic block mask. Encoder-only attention has no paged KV
        # cache and therefore cannot use that path. Keeping its generic path at
        # 16-token blocks creates very large mask-conversion graphs and makes
        # Inductor compilation dominate the first request.
        q_block_size = 16 if uses_paged_kv else 128
        kv_block_size = cache_block_size if uses_paged_kv else 128

        q_block_size = attn_cfg.flex_attn_q_block_size or q_block_size
        if (q_block_size & (q_block_size - 1)) != 0 or (
            attn_cfg.flex_attn_block_m is not None
            and q_block_size % attn_cfg.flex_attn_block_m != 0
        ):
            raise ValueError(
                f"flex_attn_q_block_size must be a power of 2 "
                f"and divisible by flex_attn_block_m, got "
                f"{q_block_size}, {attn_cfg.flex_attn_block_m}"
            )

        kv_block_size = attn_cfg.flex_attn_kv_block_size or kv_block_size
        if kv_block_size % 16 != 0 or (
            attn_cfg.flex_attn_block_n is not None
            and kv_block_size % attn_cfg.flex_attn_block_n != 0
        ):
            raise ValueError(
                f"flex_attn_kv_block_size must be a multiple of 16 "
                f"and divisible by flex_attn_block_n, got "
                f"{kv_block_size}, {attn_cfg.flex_attn_block_n}"
            )

        return q_block_size, kv_block_size

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> FlexAttentionMetadata:
        # Use actual max_seq_len (not max_model_len) to avoid torch.compile
        # recompilation during CUDA graph capture.
        assert common_attn_metadata.seq_lens_cpu_upper_bound is not None
        common_attn_metadata.max_seq_len = int(
            common_attn_metadata.seq_lens_cpu_upper_bound.max().item()
        )
        return self.build(
            common_prefix_len=0, common_attn_metadata=common_attn_metadata
        )

    def _maybe_get_custom_mask_mod(self, layers) -> _mask_mod_signature | None:
        mask_mods = {
            getattr(layer, "logical_mask_mod", None) for layer in layers.values()
        }
        if len(mask_mods) > 1:
            raise ValueError(
                f"Found differing mask mods {mask_mods}, "
                "cannot use alternating mask mods w/ full CUDA graphs"
            )
        return next(iter(mask_mods), None)

    def _uses_full_cudagraphs(self) -> bool:
        return self.vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()

    def _make_metadata(self, **kwargs: Any) -> FlexAttentionMetadata:
        """Create the metadata `build` returns and builds the block mask of. A
        subclass may return its own subclass, e.g. with another `get_mask_mod`
        and extra fields filled from this builder."""
        metadata = FlexAttentionMetadata(**kwargs)
        if (
            self.mixed_encoder_windows
            and not metadata.mm_prefix_range
            and metadata.rswa_window is None
        ):
            metadata.encoder_masks_by_window = {}
        return metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlexAttentionMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len

        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        num_blocks_per_seq = cdiv(seq_lens, self.block_size)

        block_size = self.kv_cache_spec.block_size
        max_possible_seq_len = self.model_config.max_model_len
        num_gpu_blocks = self.cache_config.num_gpu_blocks

        assert num_gpu_blocks is not None, (
            "FlexAttention requires num_gpu_blocks to be set"
        )
        total_cache_tokens = num_gpu_blocks * block_size

        if self.persistent_kv_indices is None:
            self.persistent_kv_indices = torch.empty(
                self.max_num_query_groups,
                self.max_num_kv_indices,
                dtype=torch.int32,
                device=self.device,
            )
        if self.persistent_rswa_kv_indices is None:
            # Initialise to -1 so the +1 sentinel column (see max_num_rswa_kv_indices)
            # is always a safe pad value for the flex kernel's prefetch.
            self.persistent_rswa_kv_indices = torch.full(
                (self.max_num_rswa_query_groups, self.max_num_rswa_kv_indices),
                fill_value=-1,
                dtype=torch.int32,
                device=self.device,
            )

        use_rswa = self.rswa_window is not None
        q_block_size = 1 if use_rswa else self.q_block_size
        persistent_kv_indices = (
            self.persistent_rswa_kv_indices if use_rswa else self.persistent_kv_indices
        )
        persistent_kv_num_blocks = (
            self.persistent_rswa_kv_num_blocks
            if use_rswa
            else self.persistent_kv_num_blocks
        )

        uses_paged_kv = self.uses_paged_kv
        direct_build = self.direct_build and uses_paged_kv
        max_num_seqs = self.vllm_config.scheduler_config.max_num_seqs
        page_to_logical = page_owner_bits = None
        offset_tensor = common_attn_metadata.compute_num_computed_tokens()
        # R-SWA leaves freed gap blocks in the block table; a reused page would
        # then be listed by its old owner too and corrupt page_to_logical.
        if (
            envs.VLLM_BATCH_INVARIANT
            and current_platform.is_rocm()
            and direct_build
            and not use_rswa
        ):
            page_to_logical, page_owner_bits = page_ownership_tables(
                block_table_tensor,
                seq_lens,
                block_size,
                num_gpu_blocks,
                cdiv(max_num_seqs, PAGE_OWNER_BITS),
                None
                if self.sliding_window is None
                else offset_tensor - (self.sliding_window - 1),
            )
            if self.persistent_page_to_logical is None:
                self.persistent_page_to_logical = torch.empty_like(page_to_logical)
                self.persistent_page_owner_bits = torch.empty_like(page_owner_bits)
            assert self.persistent_page_owner_bits is not None
            page_to_logical = copy_to_persistent(
                self.persistent_page_to_logical, page_to_logical
            )
            page_owner_bits = copy_to_persistent(
                self.persistent_page_owner_bits, page_owner_bits
            )
        else:
            inverse_block_table = physical_to_logical_mapping(
                block_table_tensor, seq_lens, block_size, num_gpu_blocks
            )
            if self.persistent_physical_to_logical is None:
                self.persistent_physical_to_logical = torch.empty(
                    max_num_seqs, num_gpu_blocks, dtype=torch.long, device=self.device
                )
            copy_to_persistent(self.persistent_physical_to_logical, inverse_block_table)

        copy_to_persistent(self.persistent_offset_tensor, offset_tensor)
        copy_to_persistent(self.persistent_query_start_loc, query_start_loc)
        copy_to_persistent(self.persistent_seq_lens, seq_lens)

        rswa_prefix_lens = common_attn_metadata.rswa_prefix_lens
        if use_rswa and rswa_prefix_lens is not None:
            assert self.persistent_rswa_prefix_lens is not None
            copy_to_persistent(self.persistent_rswa_prefix_lens, rswa_prefix_lens)
            rswa_prefix_lens = self.persistent_rswa_prefix_lens

        logical_mask_mod = (
            bidirectional_mask_mod
            if uses_paged_kv and not common_attn_metadata.causal
            else causal_mask_mod
        )

        sliding_window = None
        if self._uses_full_cudagraphs():
            if self.custom_logical_mask_mod is not None:
                logical_mask_mod = self.custom_logical_mask_mod
            sliding_window = self.sliding_window

        out = self._make_metadata(
            causal=common_attn_metadata.causal,
            logical_mask_mod=logical_mask_mod,
            sliding_window=sliding_window,
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            # Mask closures only index active requests, so retain full-capacity
            # tensor shapes to avoid recompiling when the batch shrinks to one.
            query_start_loc=self.persistent_query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_seq_len=max_seq_len,
            seq_lens=self.persistent_seq_lens,
            block_table=block_table_tensor,
            block_size=block_size,
            max_possible_sequence_length=max_possible_seq_len,
            num_reqs=num_reqs,
            physical_to_logical=self.persistent_physical_to_logical,
            total_cache_tokens=total_cache_tokens,
            decode_offset=self.persistent_offset_tensor,
            num_blocks_per_seq=num_blocks_per_seq,
            uses_paged_kv=uses_paged_kv,
            # FIXME(Isotr0py): direct build has issue to build bidirectional
            # attention block mask for encoder-only models, disable it temporarily.
            # see: https://github.com/vllm-project/vllm/pull/27329#issuecomment-3431484053
            direct_build=direct_build,
            q_block_size=q_block_size,
            kv_block_size=self.kv_block_size,
            persistent_kv_indices=persistent_kv_indices,
            persistent_kv_num_blocks=persistent_kv_num_blocks,
            persistent_doc_ids=self.persistent_doc_ids,
            mm_prefix_range=common_attn_metadata.mm_req_doc_ranges,
            rswa_prefix_lens=rswa_prefix_lens,
            rswa_window=self.rswa_window,
            page_to_logical=page_to_logical,
            page_owner_bits=page_owner_bits,
        )

        # Pre-build block_mask so it is ready before CUDA graph capture.
        # Without this, the lazy build in forward() would run non-graph-safe
        # ops (e.g. torch.nonzero) inside capture.
        if out.block_mask is None:
            if out.direct_build:
                out.block_mask = out._build_block_mask_direct()
            else:
                out.block_mask = out.build_block_mask()

        return out


class FlexAttentionImpl(AttentionImpl):
    sliding_window: int | None
    alibi_slopes: torch.Tensor | None
    logits_soft_cap: float | None
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None = None
    logical_mask_mod: _mask_mod_signature | None = None
    block_sparsity_hint: BlockSparsityHint | None = None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        block_m: int | None = None,
        block_n: int | None = None,
        **kwargs,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.attn_type = attn_type

        if attn_type not in (AttentionType.ENCODER_ONLY, AttentionType.DECODER):
            raise NotImplementedError(
                f"FlexAttention does not support {attn_type} attention"
            )

        if alibi_slopes is not None:
            raise NotImplementedError(
                "FlexAttention does not support alibi slopes yet."
            )
        else:
            self.alibi_slopes = None

        self.sliding_window = sliding_window

        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = logits_soft_cap
        if self.logits_soft_cap is not None:
            raise NotImplementedError(
                "FlexAttention does not support logits soft cap yet."
            )

        assert self.num_heads % self.num_kv_heads == 0

        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("FlexAttention does not support kv sharing yet.")

        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "FlexAttention does not support quantized kv-cache. Yet"
            )

        self.block_m = 16 if envs.VLLM_BATCH_INVARIANT else None
        self.block_n = 16 if envs.VLLM_BATCH_INVARIANT else None

        if block_m is not None:
            self.block_m = block_m
        if block_n is not None:
            self.block_n = block_n

        # Use the smaller Triton configuration reported for 512-wide heads
        # on B200 (pytorch/pytorch#160018).
        self.use_small_encoder_tiles = (
            attn_type == AttentionType.ENCODER_ONLY
            and head_size == 512
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        )

        # Optional post-attention epilogue transform
        self.out_transform = kwargs.get("out_transform")

    @staticmethod
    def view_as_4d(tensor: torch.Tensor) -> torch.Tensor:
        """View a 3d tensor as 4D."""
        if tensor.ndim == 4:
            return tensor
        assert tensor.ndim == 3
        return tensor[None, :, :, :]

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type == AttentionType.ENCODER_ONLY:
            return

        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlexAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with FLexAttention.

        Args:
            layer: The attention layer, providing the q/k/v quantization scales.
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, num_kv_heads, block_size, 2 * head_size]
            attn_metadata: Metadata for attention.
            output: Tensor that the attention result is written into.
            output_scale: Scale for fused output quantization; not supported
                by this backend.
            output_block_scale: Block scale for fused output quantization;
                not supported by this backend.

        Returns:
            shape = [num_tokens, num_heads * head_size]

        """
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for FlexAttentionImpl"
            )

        enable_gqa = self.num_kv_heads != self.num_heads

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)
            # query = self.view_as_4d(query).permute(0, 2, 1, 3)
            # return torch.empty_like(query)

        num_actual_tokens = attn_metadata.num_actual_tokens

        needs_rebuild_block_mask = False
        if attn_metadata.sliding_window != self.sliding_window:
            attn_metadata.sliding_window = self.sliding_window
            if attn_metadata.direct_build:
                # update mask mod in attention metadata
                attn_metadata.mask_mod = attn_metadata.get_mask_mod()
            needs_rebuild_block_mask = True

        if (
            attn_metadata.mm_prefix_range
            and attn_metadata.use_mm_prefix != layer.use_mm_prefix
        ):
            attn_metadata.use_mm_prefix = layer.use_mm_prefix
            attn_metadata.mask_mod = attn_metadata.get_mask_mod()
            needs_rebuild_block_mask = True

        if self.mm_prefix_range != getattr(attn_metadata, "mm_prefix_range", None):
            self.mm_prefix_range = attn_metadata.mm_prefix_range
            attn_metadata.mask_mod = attn_metadata.get_mask_mod()
            needs_rebuild_block_mask = True

        layer_mask_mod = getattr(layer, "logical_mask_mod", None)
        if (
            layer_mask_mod is not None
            and attn_metadata.logical_mask_mod is not layer_mask_mod
        ):
            attn_metadata.logical_mask_mod = layer_mask_mod
            attn_metadata.mask_mod = attn_metadata.get_mask_mod()
            needs_rebuild_block_mask = True

        layer_hint = getattr(layer, "block_sparsity_hint", None)
        if (
            layer_hint is not None
            and attn_metadata.block_sparsity_hint is not layer_hint
        ):
            attn_metadata.block_sparsity_hint = layer_hint
            needs_rebuild_block_mask = True

        if needs_rebuild_block_mask or attn_metadata.block_mask is None:
            if attn_metadata.direct_build:
                attn_metadata.block_mask = attn_metadata._build_block_mask_direct()
            else:
                attn_metadata.block_mask = attn_metadata.build_block_mask()

        if self.attn_type == AttentionType.ENCODER_ONLY:
            query, key_tensor, value_tensor = map(
                lambda x: self.view_as_4d(x).permute(0, 2, 1, 3),
                (query, key, value),
            )

            query = query[:, :, :num_actual_tokens, :]
            if (key_tensor.size(-2) > num_actual_tokens) or (
                value_tensor.size(-2) > num_actual_tokens
            ):
                # In the encoder-only model with torch.compile,
                # qkv might be padded, which might cause exception.
                # see: https://github.com/vllm-project/vllm/pull/24872#discussion_r2353252290
                key_tensor = key_tensor[:, :, :num_actual_tokens, :]
                value_tensor = value_tensor[:, :, :num_actual_tokens, :]

        else:
            assert self.attn_type == AttentionType.DECODER
            kv_cache = kv_cache.transpose(1, 2)
            hs = self.head_size
            key_cache, value_cache = kv_cache.split(hs, dim=-1)

            # Flatten (num_blocks, block_size) into a single token dim.
            key_cache = key_cache.view(-1, self.num_kv_heads, self.head_size)
            value_cache = value_cache.view(-1, self.num_kv_heads, self.head_size)
            query, key_tensor, value_tensor = map(
                lambda x: self.view_as_4d(x).permute(0, 2, 1, 3),
                (query, key_cache, value_cache),
            )

            query = query[:, :, :num_actual_tokens, :]

        # Doesn't work for now -> constraint violation
        # torch._dynamo.try_mark_dynamic(query, 2)

        assert attn_metadata.block_mask is not None
        block_m, block_n = attn_metadata.block_mask.BLOCK_SIZE

        kernel_options = get_kernel_options(
            query, block_m, block_n, attn_metadata.direct_build
        )
        if self.use_small_encoder_tiles:
            kernel_options["BLOCK_M"] = min(block_m, 16)
            kernel_options["BLOCK_N"] = 16
            kernel_options["num_stages"] = 1

        if self.block_m is not None:
            kernel_options["BLOCK_M"] = self.block_m
        if self.block_n is not None:
            kernel_options["BLOCK_N"] = self.block_n
        if envs.VLLM_BATCH_INVARIANT:
            kernel_options["IS_DIVISIBLE"] = False
        out = flex_attention_compiled(
            query,
            key_tensor,
            value_tensor,
            attn_metadata.transformed_score_mod,
            attn_metadata.block_mask,
            self.scale,
            enable_gqa=enable_gqa,
            kernel_options=kernel_options,
            return_aux=AuxRequest(lse=True) if self.out_transform is not None else None,
        )

        if self.out_transform is not None:
            out, aux = out
            out = self.out_transform(out, aux.lse)

        # Flex doesn't have an out variant today, rely on epilogue fusion
        out = out.permute(0, 2, 1, 3).squeeze(0)
        output[:num_actual_tokens, :, :].copy_(out)
        return output


def get_kernel_options(
    query, block_m, block_n, use_direct_build: bool
) -> dict[str, int | bool]:
    kernel_options: dict[str, int | bool] = {
        "FORCE_USE_FLEX_ATTENTION": True,
    }

    def ensure_divisible(candidate: int, block_size: int) -> int:
        """Pick a kernel block size that divides the logical block."""
        if block_size <= 0:
            return candidate
        candidate = min(candidate, block_size)
        if candidate <= 0:
            return block_size
        if block_size % candidate == 0:
            return candidate

        candidate = math.gcd(candidate, block_size)
        if candidate <= 1:
            return block_size
        return candidate

    if use_direct_build:
        kernel_options["BLOCK_M"] = block_m
        kernel_options["BLOCK_N"] = math.gcd(block_n, _MAX_DIRECT_BUILD_BLOCK_N)
        return kernel_options
    else:
        preferred_block = 32 if query.dtype == torch.float32 else 64
        block_lower_bound = 16

        block_m_candidate = ensure_divisible(preferred_block, block_m)
        block_n_candidate = ensure_divisible(preferred_block, block_n)

        if torch.cuda.is_available():
            device_props = torch.cuda.get_device_properties()
            # ROCm doesn't expose shared_memory_per_block_optin attribute
            # AMD GPUs typically have 64KB LDS (Local Data Share) per workgroup
            if hasattr(device_props, "shared_memory_per_block_optin"):
                max_shared_memory = device_props.shared_memory_per_block_optin
            elif current_platform.is_rocm():
                # ROCm fallback: use 64KB
                max_shared_memory = 65536
            else:
                raise RuntimeError(
                    "Unable to determine shared memory size on this hardware."
                )

            if max_shared_memory < 144 * 1024:
                block_m_candidate = ensure_divisible(
                    max(1, block_m_candidate // 2), block_m
                )
                block_n_candidate = ensure_divisible(
                    max(1, block_n_candidate // 2), block_n
                )

        block_m_candidate = max(block_m_candidate, block_lower_bound)
        block_n_candidate = max(block_n_candidate, block_lower_bound)

        kernel_options["BLOCK_M"] = block_m_candidate
        kernel_options["BLOCK_N"] = block_n_candidate

    return kernel_options
