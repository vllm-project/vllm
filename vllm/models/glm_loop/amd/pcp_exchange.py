# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV exchange of prefill context parallelism.

Every PCP rank keeps a full KV cache replica but computes only its own rows of a step.
It writes them in place with the same kernel as without PCP. Then the rows are packed
as stored, quantized and with their scales, gathered, and unpacked into the other
replicas. So every replica holds the bytes that a run without PCP would write.

A layer exchanges its rows before it reads the caches, since any rank can read any
prefill row. FULL graphs hold decode batches on every rank, and a decode request runs
on one rank only, which alone reads its new rows during the step. So they exchange the
rows of all layers at once, at the end of the forward."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# The shuffled indexer cache: tiles of 16 tokens x 16 bytes.
_TILE = 16


# One compiled kernel for every batch size: none may compile in a capture.
@triton.jit(
    do_not_specialize=["row_words", "first_word"],
    do_not_specialize_on_alignment=["caches_ptr", "slots_ptr", "packed_ptr"],
)
def _copy_rows_kernel(
    caches_ptr,  # int64 [num_caches, FIELDS], a _Cache each
    slots_ptr,  # int64 [num_rows]
    packed_ptr,  # int32 [num_rows, row_words]
    row_words,
    first_word,  # `packed_at` of the first cache
    FIELDS: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    PACK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row)
    if slot < 0:
        return
    cache_ptr = caches_ptr + tl.program_id(1) * FIELDS
    base = tl.load(cache_ptr).to(tl.pointer_type(tl.int32))
    packed_at = tl.load(cache_ptr + 1) - first_word
    block_size = tl.load(cache_ptr + 2)
    block_words = tl.load(cache_ptr + 3)
    entry_words = tl.load(cache_ptr + 4)
    words = tl.load(cache_ptr + 5)
    tiled = tl.load(cache_ptr + 6)
    has_scale = tl.load(cache_ptr + 7)

    base += (slot // block_size) * block_words
    offset = slot % block_size
    word = tl.arange(0, BLOCK)
    mask = word < words
    at = offset * entry_words + word
    if tiled != 0:
        tile_words = TILE // 4
        at = (
            offset // TILE * TILE * words
            + offset % TILE * tile_words
            + word // tile_words * TILE * tile_words
            + word % tile_words
        )
    packed = packed_ptr + row.to(tl.int64) * row_words + packed_at
    if PACK:
        tl.store(packed + word, tl.load(base + at, mask=mask, other=0), mask=mask)
    else:
        tl.store(base + at, tl.load(packed + word, mask=mask, other=0), mask=mask)
    if has_scale != 0:
        # The scales follow the values of the block.
        scale = base + block_size * words + offset
        if PACK:
            tl.store(packed + words, tl.load(scale))
        else:
            tl.store(scale, tl.load(packed + words))


class _Cache(NamedTuple):
    """One KV cache, in 4-byte words. A row of the kernel's table."""

    address: int
    packed_at: int  # where its words start in a packed row
    block_size: int
    block_words: int
    entry_words: int
    words: int  # of one row, without the scale
    tiled: bool
    has_scale: bool

    @property
    def end(self) -> int:
        return self.packed_at + self.words + self.has_scale


def _mla_cache(cache: torch.Tensor, packed_at: int) -> _Cache:
    size = cache.element_size()
    row_bytes = cache.shape[-1] * size
    if cache.ndim != 3 or any(
        x % 4 for x in (row_bytes, cache.stride(0) * size, cache.stride(1) * size)
    ):
        raise NotImplementedError(f"PCP: KV cache of shape {tuple(cache.shape)}")
    return _Cache(
        cache.data_ptr(),
        packed_at,
        cache.shape[1],
        cache.stride(0) * size // 4,
        cache.stride(1) * size // 4,
        row_bytes // 4,
        tiled=False,
        has_scale=False,
    )


def _index_cache(
    cache: torch.Tensor, head_dim: int, tiled: bool, packed_at: int
) -> _Cache:
    """[blocks, block_size, head_dim + 4] bytes: a block's values, then its scales."""
    if cache.ndim != 3 or cache.element_size() != 1 or cache.stride(0) % 4:
        raise NotImplementedError(f"PCP: indexer cache of shape {tuple(cache.shape)}")
    return _Cache(
        cache.data_ptr(),
        packed_at,
        cache.shape[1],
        cache.stride(0) // 4,
        head_dim // 4,
        head_dim // 4,
        tiled=tiled,
        has_scale=True,
    )


class _Rows(NamedTuple):
    """Caches that share a slot mapping, packed side by side."""

    layer_name: str
    table: torch.Tensor
    first_word: int
    end: int
    block: int  # of the kernel

    def copy(
        self, slots: torch.Tensor, packed: torch.Tensor, first_word: int, pack: bool
    ) -> None:
        _copy_rows_kernel[(slots.shape[0], self.table.shape[0])](
            self.table,
            slots,
            packed,
            packed.shape[1],
            first_word,
            FIELDS=self.table.shape[1],
            BLOCK=self.block,
            TILE=_TILE,
            PACK=pack,
        )


def _exchange(
    parts: Sequence[_Rows], slots: Sequence[torch.Tensor], num_rows: int
) -> None:
    group = get_pcp_group()
    start = group.rank_in_group * num_rows
    first_word = parts[0].first_word
    packed = torch.empty(
        (num_rows, parts[-1].end - first_word),
        dtype=torch.int32,
        device=slots[0].device,
    )
    for part, slot in zip(parts, slots):
        part.copy(slot[start : start + num_rows], packed, first_word, pack=True)
    gathered = group.all_gather(packed, dim=0)
    for part, slot in zip(parts, slots):
        part.copy(slot, gathered, first_word, pack=False)


class PCPExchange:
    """The exchange of the caches of `attns`, the attention layers of one forward."""

    def __init__(self, attns: Sequence[Any]) -> None:
        self.attns = attns
        # Not later: draft steps toggle `skip_topk`.
        self.has_index = [
            attn.indexer is not None and not attn.skip_topk for attn in attns
        ]
        self.layers: dict[str, _Rows] = {}
        self.groups: list[_Rows] = []
        self._addresses: tuple[int, ...] = ()
        for attn in attns:
            attn.pcp_exchange = self

    def local_slots(self, slots: torch.Tensor, num_rows: int) -> torch.Tensor:
        """The slots of this rank's rows, from those of all ranks."""
        if get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL:
            self._find_caches()
        if slots.shape[0] == num_rows:
            # A replicated draft step: every rank computes all rows.
            return slots
        group = get_pcp_group()
        assert slots.shape[0] == group.world_size * num_rows
        # A graph captured before an eager forward would exchange nothing.
        assert self.layers, "PCP needs an eager forward before the graph capture"
        start = group.rank_in_group * num_rows
        return slots[start : start + num_rows]

    def _find_caches(self) -> None:
        """Build the kernel's tables and compile it, which a capture cannot do."""
        ends = self.attns[0].kv_cache, self.attns[-1].kv_cache
        addresses = tuple(cache.data_ptr() for cache in ends)
        if addresses == self._addresses:
            return
        slot_mapping = get_forward_context().slot_mapping
        assert isinstance(slot_mapping, dict)
        # The layers of a KV cache group have the same slot mapping.
        by_group: dict[int, list[tuple[Any, bool]]] = {}
        for attn, has_index in zip(self.attns, self.has_index):
            address = slot_mapping[attn.layer_name].data_ptr()
            by_group.setdefault(address, []).append((attn, has_index))

        device = ends[0].device
        layers, groups = {}, []
        end = 0
        for members in by_group.values():
            caches: list[_Cache] = []
            spans = []
            for attn, has_index in members:
                first = len(caches)
                caches.append(_mla_cache(attn.kv_cache, end))
                end = caches[-1].end
                if has_index:
                    k_cache = attn.indexer.k_cache
                    caches.append(
                        _index_cache(
                            k_cache.kv_cache,
                            attn.indexer.head_dim,
                            k_cache.uses_shuffled_layout,
                            end,
                        )
                    )
                    end = caches[-1].end
                spans.append((attn.layer_name, first, len(caches)))
            table = torch.tensor(caches, dtype=torch.int64, device=device)
            block = triton.next_power_of_2(max(cache.words for cache in caches))
            for name, first, last in spans:
                layers[name] = _Rows(
                    name,
                    table[first:last],
                    caches[first].packed_at,
                    caches[last - 1].end,
                    block,
                )
            groups.append(
                _Rows(members[0][0].layer_name, table, caches[0].packed_at, end, block)
            )
        no_slot = torch.full((1,), -1, dtype=torch.int64, device=device)
        for rows in groups:
            packed = torch.empty((1, 1), dtype=torch.int32, device=device)
            for pack in (True, False):
                rows.copy(no_slot, packed, 0, pack)
        self.layers, self.groups, self._addresses = layers, groups, addresses
        logger.info(
            "PCP exchanges the stored rows of %d KV caches, %d bytes a token.",
            sum(rows.table.shape[0] for rows in groups),
            4 * end,
        )

    def exchange_layer(self, name: str, slots: torch.Tensor, num_rows: int) -> None:
        """After a layer wrote its rows and before it reads the caches."""
        if (
            slots.shape[0] != num_rows
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
        ):
            _exchange([self.layers[name]], [slots], num_rows)

    def exchange_step(self, num_rows: int) -> None:
        """After the layers of a FULL graph."""
        context = get_forward_context()
        if context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            return
        slot_mapping = context.slot_mapping
        assert isinstance(slot_mapping, dict)
        slots = [slot_mapping[rows.layer_name] for rows in self.groups]
        if slots and slots[0].shape[0] != num_rows:
            _exchange(self.groups, slots, num_rows)


def pcp_exchange(vllm_config: VllmConfig, attns: Sequence[Any]) -> PCPExchange | None:
    parallel_config = vllm_config.parallel_config
    if parallel_config.prefill_context_parallel_size == 1 or not attns:
        return None
    if parallel_config.decode_context_parallel_size > 1:
        raise NotImplementedError("GLM Loop on ROCm does not support PCP with DCP")
    return PCPExchange(attns)
