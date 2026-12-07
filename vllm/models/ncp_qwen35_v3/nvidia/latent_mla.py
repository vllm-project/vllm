# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The latent MLA page: what a row holds, and the two ways a step uses it.

A row holds a token's whole contribution to attention: a `latent`-wide vector,
a `pos`-wide positional key every head shares, and one RMS scale per head for
the content a key would have. Those scales are the only part of a key the
up-projection cannot absorb into a query, because the scale belongs to the key:
with `k = (W_k c) * gamma * r` and `r` a scalar per head and position,
`q . k = r * ((W_k^T (gamma * q)) . c)`. So gamma folds into the up-projection
once, after the load, and `r` multiplies a score. `r` does not depend on the
query, so it is computed when the row is written and read back when it is
scored, and no cached key is ever expanded.

A write happens for every scheduled row, whatever kind of step it is in, and it
expands only that row -- which a prefill does anyway and a decode does for one
position per request.

A decode reads the page absorbed, in three launches: the query enters the latent
basis, a program per row and split accumulates there, and the combine projects
out of it and writes the layer output itself.

A prefill reads its request's rows back, runs the same up-projection and the
same content norm the write path ran, and hands the expanded key and value to
flash attention, so every number flash attention sees is the number the
absorbed path would have scored against.

Why a row is padded

Live content is `latent + pos` slots plus the scales in the slots that follow.
The row is padded beyond that because an attention page and a GDN state page
must share one size in a hybrid model: a row width that divides the state page
keeps the engine from padding the whole page up again, which wastes far more
than the padding inside a row costs.

Public functions

`absorb(up_weight, content_norm_weight, heads, content, value, latent)` folds
the key norm into the up-projection. Interface: the layer's up-projection
weight, its key content norm weight and the four dimensions; returns the query
side `[heads, content, latent]` and the output side `[heads, latent, value]`.
Principle: done once after the load, never per step.

`plan_prefill(starts, lengths, budget)` decides which requests a prefill step
attends together. Interface: the step's query offsets and context lengths on
the host and a budget in context positions; returns the groups and their two
cumulative-length arrays, rebased to start at zero. `PrefillPlan` is those
groups with the arrays on the device, which is what a step carries and the
layers read. Principle: the grouping is decided once for the step, because
every layer attends the same requests over the same contexts, and the arrays go
over in one copy rather than one per group per layer.

`page_row_slots(latent, pos, heads)` is how wide a row is declared. Interface:
the three dimensions; returns the padded slot count. Principle: one definition,
read by the spec and by the page view, so they cannot disagree.

`split_count(rows)` is how many splits a decode step of that many rows is
launched with. Interface: the row count; returns the split count. Principle:
the work of one row is divided until the card's multiprocessors are occupied,
so a narrow step is split widely and a wide step is not split at all -- the
figure belongs to the card, not to the model.

`attend(step, cache, query_content, query_pos, latent, key_pos, up_weight,
k_absorb, v_absorb, scale, eps, dims, out=None)` is the whole of a step's
attention. Interface: the step metadata, this layer's cache, the query split
into content and position, the normalized latent, the positional key, the three
forms of the projection, the softmax scale, an epsilon, the dimensions and
optionally the tensor to write; returns `[rows, heads * value]`. Principle: one
entry point for both paths, because which one runs is the step's property and
not the caller's concern.

Usage

    k_absorb, v_absorb = absorb(w, gamma, heads, content, value, latent)
    out = attend(step, cache, q_c, q_p, latent, k_p, w, ka, va, scale, eps, dims)
"""

from dataclasses import dataclass

import torch

from vllm.triton_utils import triton
from vllm.utils.math_utils import cdiv

from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.vllm_flash_attn import flash_attn_varlen_func

from .ops import latent_mla_kernels as kernel
from .ops import mla_expand_kernels as expand

# Which FlashAttention the prefill path calls, asked of the engine's own
# chooser and cached per shape. The widths matter to the answer -- this
# model's query and key are `content + pos` wide and its value `value` wide,
# which is not every version's supported pair -- so they are passed in rather
# than a version being written here, and the chooser may answer 2 or None,
# which is then what the call gets.
_FA_VERSIONS: "dict[tuple[int, int], int | None]" = {}


def _fa_version(head_size: int, head_size_v: int) -> int | None:
    key = (head_size, head_size_v)
    if key not in _FA_VERSIONS:
        _FA_VERSIONS[key] = get_flash_attn_version(
            head_size=head_size, head_size_v=head_size_v
        )
    return _FA_VERSIONS[key]


MIN_SPLIT_TOKENS = 512
MAX_SPLITS = 32
# How the split count follows the row count, since the grid is rows by splits
# and a card has a fixed number of multiprocessors to fill. One row of a long
# context fills 32 of this card's 132, a quarter of it reading the whole
# latent: the kernel measured 554 GiB/s at one row against 1912 at four, for
# the same bytes a row. So a step too narrow to fill the card is given more
# splits, and no other step is.
#
# Only the narrow steps, because the combine pays for every split: it loops
# `max(mine)` times over a rescale in registers, so splits it does not need
# are work it does anyway. Giving four rows 64 splits instead of 32 -- where
# 4 by 32 already fills the card -- cost a step at 131072 positions 7.50 ms
# against 8.07, while giving one row 128 took it from 6.84 to 5.84.
#
# A ladder rather than an exact quotient: the count is a `constexpr`, so every
# distinct one compiles its own kernel, and a captured graph bakes the grid it
# saw -- correct for every replay at that width, because the width is what the
# graph is keyed by.
#
# The partials buffer is rows by splits, so the widest case here is a single
# row with 128 splits: 128 rows of `[heads, latent + 1]` floats, six megabytes,
# where 128 rows of a batch of 128 would have been eight hundred.
SPLIT_LADDER = ((1, 128), (2, 64))


def split_count(rows: int) -> int:
    """How many splits a step of this many rows is launched with."""
    for upto, splits in SPLIT_LADDER:
        if rows <= upto:
            return splits
    return MAX_SPLITS
BLOCK_H = 32
# How many cache rows one program scores at a time. A tile, not a page: the
# kernel walks a context in these steps and handles a tile that spans two
# pages, so this only has to be a power of two -- which `tl.arange` requires --
# and no larger than a page. A page holds `block_size // stride` rows and the
# engine picks that block size as a least common multiple, so it is not a power
# of two and cannot be used here.
BLOCK_N = 64
BLOCK_M = 16
BLOCK_V = 64
STAGE1_WARPS = 8
STAGE1_STAGES = 2
COMBINE_WARPS = 8
# A GDN state page is a multiple of 1536 bytes, so a row of 768 slots divides it
# exactly and the engine never pads the page up around our rows.
ROW_ALIGNMENT_SLOTS = 768


@dataclass(frozen=True)
class Dims:
    """The four widths a page and its kernels are shaped by."""

    heads: int
    content: int
    value: int
    latent: int
    pos: int

    @property
    def scale_offset(self) -> int:
        """Where the FP32 scales start, counted in FP32 slots."""
        return (self.latent + self.pos) // 2


def page_row_slots(latent: int, pos: int, heads: int) -> int:
    live = latent + pos + 2 * heads
    blocks = cdiv(live, ROW_ALIGNMENT_SLOTS)
    return max(1, blocks) * ROW_ALIGNMENT_SLOTS


def absorb(
    up_weight: torch.Tensor,
    content_norm_weight: torch.Tensor,
    dims: Dims,
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = up_weight.view(dims.heads, dims.content + dims.value, dims.latent)
    gamma = content_norm_weight.reshape(1, dims.content, 1)
    k_absorb = (weight[:, : dims.content, :].float() * gamma.float()).to(
        weight.dtype
    )
    v_absorb = weight[:, dims.content :, :].transpose(1, 2)
    return k_absorb.contiguous(), v_absorb.contiguous()


class _Pages:
    """One layer's cache, as the two dtypes a row is written in."""

    def __init__(self, cache: torch.Tensor, dims: Dims) -> None:
        self.rows = cache.squeeze(1)
        self.scales = cache.view(torch.float32).squeeze(1)
        if self.rows.stride(2) != 1 or self.scales.stride(2) != 1:
            raise ValueError("a latent MLA row is not contiguous")
        self.page_rows = cache.shape[2]
        self.strides = (
            self.rows.stride(0),
            self.rows.stride(1),
            self.scales.stride(0),
            self.scales.stride(1),
        )


def _content_scales(expanded: torch.Tensor, rows: int, dims: Dims, eps: float):
    scales = expanded.new_empty((rows, dims.heads), dtype=torch.float32)
    kernel.content_scales[(triton.cdiv(rows * dims.heads, 32),)](
        expanded,
        scales,
        rows * dims.heads,
        eps,
        STRIDE=dims.content + dims.value,
        XBLOCK=32,
        R0_BLOCK=64,
        num_warps=8,
        enable_fp_fusion=True,
    )
    return scales


def _store(pages: _Pages, latent, key_pos, scales, slots, dims: Dims) -> None:
    rows = latent.shape[0]
    if not rows:
        return
    kernel.store_rows[(rows,)](
        latent,
        key_pos,
        scales,
        pages.rows,
        pages.scales,
        slots,
        *pages.strides,
        pages.page_rows,
        dims.scale_offset,
        LATENT=dims.latent,
        POS=dims.pos,
        HEADS=dims.heads,
        BLOCK_H=BLOCK_H,
        num_warps=4,
    )


def _decode(
    pages: _Pages, step, query_content, query_pos, k_absorb, v_absorb,
    scale, dims: Dims, output,
) -> None:
    rows = query_content.shape[0]
    splits = split_count(rows)
    # No split count is passed at all. A host value such as
    # `step.max_seq_len` would reach the kernels as both a launch dimension
    # and an argument, and a captured graph freezes both: a decode step
    # captured on the engine's short dummy context would replay one split for
    # a real context wanting four and read a quarter of it, which is a model
    # answering from the start of its prompt. Handing them the
    # maximum instead is correct but costs the combine fifteen iterations for
    # every one a short context needs, and that loop's body is a rescale over
    # `[BLOCK_M, LATENT]` registers: it took a decode step at a context of 1024
    # and a batch of 128 from 8.3 ms to 17.4. So each kernel works out from the
    # row's own length on the device how many splits that row has -- which it
    # already did -- and the partials' row stride is the maximum, a constant,
    # so their layout does not depend on a step either. The grid is the maximum
    # because a grid must be static; the programs past a row's own count return
    # at once.
    partials = torch.zeros(
        (rows * splits, dims.heads, dims.latent + 1),
        dtype=torch.float32,
        device=query_content.device,
    )
    absorbed = torch.bmm(query_content.permute(1, 0, 2), k_absorb)
    kernel.decode_stage1[(rows, splits)](
        absorbed,
        query_pos,
        pages.rows,
        pages.scales,
        step.block_table,
        step.seq_lens,
        step.seq_lens,
        step.seq_lens,
        partials,
        absorbed.stride(0),
        absorbed.stride(1),
        query_pos.stride(0),
        query_pos.stride(1),
        *pages.strides,
        step.block_table.stride(0),
        partials.stride(0),
        partials.stride(1),
        scale,
        dims.scale_offset,
        pages.page_rows,
        LATENT=dims.latent,
        POS=dims.pos,
        HEADS=dims.heads,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        MIN_SPLIT_TOKENS=MIN_SPLIT_TOKENS,
        MAX_SPLITS=splits,
        IDENTITY=True,
        num_warps=STAGE1_WARPS,
        num_stages=STAGE1_STAGES,
    )
    kernel.decode_combine[(cdiv(rows, BLOCK_M), dims.heads)](
        partials,
        v_absorb,
        step.seq_lens,
        step.seq_lens,
        step.seq_lens,
        output,
        rows,
        partials.stride(0),
        partials.stride(1),
        v_absorb.stride(0),
        v_absorb.stride(1),
        output.stride(0),
        LATENT=dims.latent,
        VALUE=dims.value,
        BLOCK_M=BLOCK_M,
        BLOCK_V=BLOCK_V,
        MIN_SPLIT_TOKENS=MIN_SPLIT_TOKENS,
        MAX_SPLITS=splits,
        IDENTITY=True,
        num_warps=COMBINE_WARPS,
    )


def _group_sources(
    block_table, first_request: int, cu, total: int, page_rows: int
):
    """Which page and offset each of a group's destination rows comes from.

    Derived rather than looped to: the group's cumulative context lengths say
    which request owns row `i`, subtracting that request's start gives the
    position within its context, and the request's block table turns the
    position into a page and an offset inside it. All of it on the device,
    because `total` is the context the group attends to -- a hundred thousand
    rows at a long context, which is not a list to build on the host every
    step.
    """
    rows = torch.arange(total, device=cu.device)
    # `right=True` is what makes a request with no context own no row: its
    # entry repeats the previous one, so nothing lands on it.
    local = torch.searchsorted(cu, rows, right=True) - 1
    within = rows - cu[local]
    return (
        block_table[first_request + local, within // page_rows],
        within % page_rows,
    )


def _gather(
    pages: _Pages, block_of_row, offset_of_row, latent, key_pos, tokens,
    dims: Dims,
) -> None:
    kernel.gather_rows[(tokens,)](
        pages.rows,
        block_of_row,
        offset_of_row,
        latent,
        key_pos,
        tokens,
        pages.strides[0],
        pages.strides[1],
        LATENT=dims.latent,
        POS=dims.pos,
        num_warps=4,
    )



# How many context positions one attention call materializes. A position costs
# about 28 KB: the latent it is gathered into and its positional key, the
# `heads * (content + pos)` key it expands to, and the
# `heads * (content + value)` that key is projected from. So this budget is a
# scratch of some 470 MB, which is what bounds it -- the larger the group the
# better the call fills the card, and a call per request leaves it at a fifth
# of a block per multiprocessor. Four times this budget was measured and buys
# nothing: at a batch of 64 and a context of 4096 the batch's prefill is
# 5583.6 ms against 5595.8, so the smaller scratch is the one to keep.
PREFILL_GROUP_TOKENS = 16384


@dataclass
class _Group:
    """The requests one attention call covers, and where their numbers are."""

    requests: range
    query: slice
    longest_query: int
    context: int
    longest: int
    cu_at: int


@dataclass
class PrefillPlan:
    """How a prefill step divides into attention calls.

    Interface: `groups` are the calls in order, and `cu` holds every group's
    two cumulative-length arrays, rebased to start at zero, in one device
    tensor of `[2, requests + groups]`. Principle: flash attention takes many
    sequences in one call, so the host decides the grouping once for the step
    and the layers read it; the arrays are sent in one copy because a pageable
    copy synchronizes and there are eight layers to pay it.
    """

    groups: list[_Group]
    cu: torch.Tensor
    # Whether any request of this step has rows but no context -- the engine's
    # kernel warmup sends such a request, and attention over an empty key set
    # is zero rather than an error. The attention writes nothing for those
    # rows, so the output starts at zero instead; the alternative was a fill
    # per such request, sliced by a host integer, which a compiler takes for a
    # constant extent and bakes into a kernel.
    empty_rows: bool


def plan_prefill(
    starts: list[int], lengths: list[int], budget: int
) -> tuple[list[_Group], list[list[int]]]:
    """Consecutive attendable requests, gathered until the budget is full.

    A request with no query rows owns no rows here and is skipped; a request
    with no context to attend to ends the group it would have joined, so that
    every group's query rows are one contiguous span.
    """
    groups: list[_Group] = []
    cu_q: list[int] = []
    cu_k: list[int] = []
    first = 0
    while first < len(lengths):
        if starts[first] == starts[first + 1] or lengths[first] == 0:
            first += 1
            continue
        last, context, longest, longest_query = first, 0, 0, 0
        while last < len(lengths):
            rows = starts[last + 1] - starts[last]
            if rows == 0 or lengths[last] == 0:
                break
            if last > first and context + lengths[last] > budget:
                break
            context += lengths[last]
            longest = max(longest, lengths[last])
            longest_query = max(longest_query, rows)
            last += 1
        groups.append(
            _Group(
                requests=range(first, last),
                query=slice(starts[first], starts[last]),
                longest_query=longest_query,
                context=context,
                longest=longest,
                cu_at=len(cu_q),
            )
        )
        base = starts[first]
        cu_q.extend(starts[row] - base for row in range(first, last + 1))
        running = 0
        cu_k.append(0)
        for row in range(first, last):
            running += lengths[row]
            cu_k.append(running)
        first = last
    return groups, [cu_q, cu_k]


def _prefill(
    pages: _Pages, step, query_content, query_pos, up_weight,
    content_norm_weight, scale, dims: Dims, output,
) -> None:
    """A group of requests at a time, over the keys their rows project to.

    A context is materialized whole, so that the up-projection, the content
    norm and the attention call are the ones the absorbed path scores against.
    How many requests share a call is what `PREFILL_GROUP_TOKENS` bounds: one
    call per request leaves the card at a fifth of a block per multiprocessor
    and pays a launch for every request of every layer, while one call over a
    group fills it and does the up-projection as one matmul.
    """
    starts = step.query_start_loc_cpu
    # As in the model's own row check: a comparison between a host number and a
    # size inside the graph guards the graph on that size, so it is left to the
    # runs that are not being traced.
    # Fewer rows than the offsets describe is a fault: a request's rows would
    # be read from past the end of the tensor. More rows than they describe is
    # the engine's padding to a graph width, which belongs to no request --
    # the loop below writes only the rows a group claims, so the padding is
    # left as the caller allocated it, which is zero.
    if (
        not torch.compiler.is_compiling()
        and int(starts[-1]) > query_content.shape[0]
    ):
        raise ValueError(
            "the step's query rows and its start offsets disagree: "
            f"{query_content.shape[0]} rows, offsets {starts.tolist()}, "
            f"context lengths {step.seq_lens_cpu.tolist()}"
        )
    query = torch.cat([query_content, query_pos], dim=-1)
    # A request with rows but no context joins no group and so is written by
    # nothing here; its rows are zero because the caller allocated them zero,
    # which `PrefillPlan.empty_rows` asked it to do.
    for group in step.prefill.groups:
        total = group.context
        # The widest column this group will ask the block table for, against
        # the table's own width. Every term is already on the host -- the
        # longest context of the group, and the number of states a page holds
        # -- so this costs nothing and replaces a device-side "index out of
        # bounds" reported from whichever kernel ran next, thousands of
        # launches from here, by a sentence naming the numbers.
        if not torch.compiler.is_compiling():
            widest = (group.longest - 1) // pages.page_rows
            if widest >= step.block_table.shape[1]:
                raise ValueError(
                    f"a context of {group.longest} rows needs column "
                    f"{widest} of the block table, which has "
                    f"{step.block_table.shape[1]}: this clock's pages hold "
                    f"{pages.page_rows} rows each, and the step describes "
                    f"{len(step.prefill.groups)} group(s) over requests "
                    f"{group.requests}"
                )
        # Zeros, not `new_empty`: a destination row that no request writes
        # would otherwise hold whatever the allocator had, and a row of
        # uninitialized memory reaching an attention call is a NaN in the
        # answer rather than an error.
        latent = query.new_zeros((total, dims.latent))
        key_pos = query.new_zeros((total, dims.pos))
        block_of_row, offset_of_row = _group_sources(
            step.block_table,
            group.requests.start,
            step.prefill.cu[1, group.cu_at : group.cu_at + len(group.requests) + 1],
            total,
            pages.page_rows,
        )
        _gather(pages, block_of_row, offset_of_row, latent, key_pos, total, dims)
        expanded = torch.nn.functional.linear(latent, up_weight)
        key = expanded.new_empty((total, dims.heads, dims.content + dims.pos))
        expand.kcontent[(triton.cdiv(total * dims.heads, 64),)](
            expanded,
            content_norm_weight,
            key,
            total * dims.heads,
            dims.content,
            XBLOCK=64,
            R0_BLOCK=64,
            num_warps=16,
            enable_fp_fusion=True,
        )
        key[:, :, dims.content :] = key_pos.unsqueeze(1)
        value = expanded.view(
            total, dims.heads, dims.content + dims.value
        )[:, :, dims.content :]
        count = len(group.requests) + 1
        output[group.query] = flash_attn_varlen_func(
            q=query[group.query],
            k=key,
            v=value,
            max_seqlen_q=group.longest_query,
            cu_seqlens_q=step.prefill.cu[0, group.cu_at : group.cu_at + count],
            max_seqlen_k=group.longest,
            cu_seqlens_k=step.prefill.cu[1, group.cu_at : group.cu_at + count],
            softmax_scale=scale,
            causal=True,
            num_splits=1,
            # Without this the call takes `DEFAULT_FA_VERSION`, which is 2,
            # and a prefill step's attention then runs FlashAttention 2 where
            # the engine's own backends run 3: measured on a 32k step, the
            # eight launches took 193.8 ms for 66 TFLOP of work, about 340
            # TFLOP/s, where this card does over 700 through FA3. It was 26
            # percent of that step and it is the larger half at 128k, which is
            # where this model stopped beating Qwen3.5-9B -- whose own
            # full-attention layers go through the engine's backend and so
            # through 3. The engine's chooser is asked rather than a 3 written
            # here, because what it answers depends on the card and on which
            # extensions the wheel was built with.
            fa_version=_fa_version(dims.content + dims.pos, dims.value),
        ).reshape(-1, dims.heads * dims.value)


def attend(
    step,
    cache: torch.Tensor,
    query_content: torch.Tensor,
    query_pos: torch.Tensor,
    latent: torch.Tensor,
    key_pos: torch.Tensor,
    up_weight: torch.Tensor,
    content_norm_weight: torch.Tensor,
    k_absorb: torch.Tensor,
    v_absorb: torch.Tensor,
    scale: float,
    eps: float,
    dims: Dims,
    out: torch.Tensor | None = None,
    name: str | None = None,
) -> torch.Tensor:
    rows = latent.shape[0]
    expanded = torch.nn.functional.linear(latent, up_weight)
    pages = _Pages(cache, dims)
    # One slot per row, which is free to check, and every slot inside the cache,
    # which is not: the highest slot lives on the device, so reading it costs a
    # synchronization. It is read on a prefill step, which is eager anyway, and
    # taken on trust on a decode step, where the slots come from the same
    # arithmetic that the prefill checked.
    # How many slots the step has is checked, and not what their highest value
    # is. The slots are the engine's own, from blocks it allocated out of this
    # cache, so a slot outside the cache would be the engine's own bookkeeping
    # gone wrong rather than anything this clock can cause; and reading their
    # highest value means reading the device, which blocks the host -- a
    # profile of a prefill step caught that at 14 milliseconds in one go when
    # every layer did it, and 1.3 milliseconds of a step when the builder did
    # it once. It is the only synchronization left in a step, and this is it
    # gone.
    slots = step.slot_mapping
    if slots.numel() < rows:
        # The step was dispatched to a graph wider than its positions, and the
        # engine pads the tensors without padding its own token count: a step
        # of 1044 positions replayed at a width of 1046 arrives with 1046 rows
        # and 1044 slots. The two extra rows belong to no request, so they are
        # given slot -1, which the store passes over; attention still runs on
        # them and nothing reads what it writes.
        #
        # Here rather than in the builder, because the builder is told the
        # token count and not the width the runner padded the buffers to: this
        # is the first place both numbers are known. It is outside the graph --
        # the attention is a splitting op -- so the allocation is a host-side
        # one taken every step, not something a capture freezes.
        held = slots.new_full((rows,), -1)
        held[: slots.numel()] = slots
        slots = held
    elif slots.numel() > rows:
        # With what the step is, because the two numbers alone do not say
        # which side is wrong: the builder describing a step of one kind and
        # the model pooling it as another is the fault this catches, and it
        # takes the layout to see that. More slots than rows is that fault;
        # fewer is the padding above.
        layout = getattr(step, "layout", None)
        described = "no layout" if layout is None else (
            f"offsets end {layout.offsets[-1]}, {len(layout.offsets) - 1} "
            f"requests, {len(layout.decoding)} of them decoding, "
            f"decode phase {layout.decode_phase}, before {layout.before}"
        )
        raise ValueError(
            f"the step has {rows} rows and {step.slot_mapping.numel()} slots"
            f" (pure decode: {step.pure_decode}; the engine's own token count "
            f"{getattr(step, 'padded_tokens', None)}; layer {name}; "
            f"rows this clock presents "
            f"{getattr(step, 'concept_rows', None)}; "
            f"the plan the model pooled with presents "
            f"{getattr(getattr(step, 'rows', None), 'presented', None)} over "
            f"{getattr(getattr(step, 'rows', None), 'requests', None)} "
            f"request(s); {described}; "
            f"query offsets {None if getattr(step, 'query_start_loc_cpu', None) is None else step.query_start_loc_cpu[:6].tolist()})"
        )
    _store(
        pages,
        latent,
        key_pos,
        _content_scales(expanded, rows, dims, eps),
        slots,
        dims,
    )
    # Written in place where the caller owns the tensor: the call goes through
    # an operation of the engine's kind, which hands its output in rather than
    # taking one back. Zero where a request of this step has rows that no
    # attention call will write; see `PrefillPlan.empty_rows`.
    # Zero the output where nothing will write it: a request with rows but no
    # context (`PrefillPlan.empty_rows`), and the rows past what the step's
    # offsets describe, which are the engine's padding to a graph width.
    padded = (
        step.prefill is not None
        and step.query_start_loc_cpu is not None
        and int(step.query_start_loc_cpu[-1]) < rows
    )
    empty = (step.prefill is not None and step.prefill.empty_rows) or padded
    if out is not None:
        output = out
        if empty:
            output.zero_()
    elif empty:
        output = latent.new_zeros((rows, dims.heads * dims.value))
    else:
        output = latent.new_empty((rows, dims.heads * dims.value))
    if step.pure_decode:
        _decode(
            pages, step, query_content, query_pos, k_absorb, v_absorb,
            scale, dims, output,
        )
        return output
    _prefill(
        pages, step, query_content, query_pos, up_weight,
        content_norm_weight, scale, dims, output,
    )
    return output
