# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode/prefill row split of a step, for layers that run decode rows and
prefill rows with different activation formats on the same weights (PRQ and
the NVFP4 hybrid linear: decode rows with BF16 activations, prefill rows with
NVFP4 activations).

With Model Runner V2 the split is decided on the GPU (`device_split`): in a
step with prefill rows (and in the memory-profile step) the runner counts the
step's decode rows on the device (`count_decode_tokens`,
`ForwardContext.num_decode_tokens`); decode-only steps get no count. A
layer call with at most `decode_bound` rows runs all rows A16. A larger call
runs A4 on all rows and A16 on the first `decode_bound` rows, and
`select_decode_rows` keeps the A16 result for the rows below the count.
Shapes do not depend on the count and nothing syncs with the host.

Without a GPU count (Model Runner V1, decode-only and dummy runs) the split comes
from host step data (`decode_rows`): FULL CUDA graph steps are uniform decode
batches, and other steps read the decode/prefill split of the step's attention
metadata (vLLM orders decode requests first). When the split is unknown,
decode rows must not run with NVFP4 activations, so the step runs all its rows
as decode rows. Layers that use the split are piecewise splitting ops or eager
breaks, so a piecewise graph never freezes one choice.
"""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def enable_device_split(layer: torch.nn.Module, every_step: bool = False) -> None:
    """Mark a layer that uses the split: Model Runner V2 then counts the decode
    rows of each step on the GPU for its model (`model_uses_device_split`).

    `every_step` is for layers that run the split inside piecewise CUDA graphs
    (the SM100 CuTe DSL MoE): a graph captured for N rows replays for
    pure-prefill, mixed and decode steps, so it reads the count on every step,
    and the capture itself needs one. The runner then writes the count on
    every step, in capture and in warm-up (`model_counts_every_step`). Without
    such a layer, only non-FULL steps with prefill rows write it."""
    layer.uses_device_split = True
    if every_step:
        layer.decode_count_every_step = True


def model_uses_device_split(model: torch.nn.Module) -> bool:
    return any(getattr(m, "uses_device_split", False) for m in model.modules())


def model_counts_every_step(model: torch.nn.Module) -> bool:
    """Whether a layer of `model` reads the GPU decode count inside piecewise
    CUDA graphs (`enable_device_split(layer, every_step=True)`)."""
    return any(getattr(m, "decode_count_every_step", False) for m in model.modules())


def count_decode_tokens(
    query_start_loc: torch.Tensor, decode_query: int, out: torch.Tensor
) -> torch.Tensor:
    """Tokens of the leading requests whose query has at most `decode_query`
    tokens, computed on the GPU into `out` (int32 [1]) without a host sync.
    `query_start_loc` ([num_reqs + 1], real requests only) is in batch order:
    Model Runner V2 puts decode and verification requests first
    (`sort_batch_req_ids`), so these rows hold every decode row. A short
    prompt chunk among them is counted too; it then runs A16, which is safe."""
    lengths = query_start_loc[1:] - query_start_loc[:-1]
    leading = (lengths <= decode_query).to(torch.int32).cumprod(0).sum()
    return torch.index_select(query_start_loc, 0, leading.view(1), out=out)


def step_decode_count(
    out: torch.Tensor,
    has_prefill: bool,
    full_graph: bool,
    query_start_loc: torch.Tensor,
    decode_query: int = 1,
) -> torch.Tensor | None:
    """The decode-row count of a real step, written into the persistent buffer
    `out` (int32 [1]) on the GPU without a host sync, or None (nothing written)
    when PRQ and NVFP4 hybrid layers do not read it: a decode-only step (the
    host rule runs all its rows A16) and a FULL CUDA graph step."""
    if not has_prefill or full_graph:
        return None
    return count_decode_tokens(query_start_loc, decode_query, out=out)


def write_decode_count(
    out: torch.Tensor,
    num_tokens: int,
    has_prefill: bool,
    query_start_loc: torch.Tensor | None = None,
    decode_query: int = 1,
) -> torch.Tensor:
    """Every-step mode (`model_counts_every_step`): write a step's decode-row
    count into the persistent buffer `out` (int32 [1]) without a host sync. A
    step with prefill rows counts its leading decode requests on the GPU
    (`count_decode_tokens`); a decode-only step (1 + drafts rows per request)
    counts its `num_tokens` real rows, a host int. Capture and dummy runs pass
    `has_prefill` False and the decode rows they model (0 for a non-uniform
    batch). Padded rows never count."""
    if has_prefill:
        assert query_start_loc is not None
        return count_decode_tokens(query_start_loc, decode_query, out=out)
    return out.fill_(num_tokens)


def decode_bound(config) -> int:
    """The most decode rows a step can hold: every request at its widest
    decode query."""
    return config.scheduler_config.max_num_seqs * decode_query(config)


def profile_full_target_budget(config) -> bool:
    """Whether memory profiling of a model with a split layer needs one extra
    target forward of the whole token budget: the speculator drafts in extra slots
    (the profile batch then leaves room for them; DFlash and DSpark have none,
    so their profile batch already holds the whole budget). One prompt can then
    schedule more target rows than the first profile pass covered, also below
    the decode bound (the A16 path allocates by row count)."""
    spec = config.speculative_config
    return spec is not None and spec.max_num_new_slots_for_drafting > 0


def device_decode_count() -> torch.Tensor | None:
    """The step's GPU decode-row count (int32 [1]) when the model runner gives
    one (Model Runner V2 real steps), else None."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    return getattr(get_forward_context(), "num_decode_tokens", None)


def select_decode_rows(
    out: torch.Tensor, a16: torch.Tensor, count: torch.Tensor
) -> None:
    """Rows below `count` (a GPU int32 [1]) of `out` take the A16 result;
    `a16` holds the first `a16.shape[0]` rows. The other rows keep their
    A4 result. Static shapes, no host sync."""
    rows = a16.shape[0]
    keep = torch.arange(rows, device=a16.device, dtype=count.dtype) < count
    head = out[:rows]
    # In place: no temporary of the whole prefix (elementwise, same-index
    # aliasing of `head` as input and output is allowed).
    torch.where(keep.view(rows, *([1] * (a16.dim() - 1))), a16, head, out=head)


# Attention metadata fields of backends that split decode and prefill rows.
_SPLIT_FIELDS = ("num_decodes", "num_decode_tokens", "num_prefills")


def decode_query(config) -> int:
    """New tokens of the widest decode request: 1 + K speculative tokens plus
    any extra drafting slots (vLLM's own decode/prefill builders use the same
    limit)."""
    from vllm.v1.attention.backend import max_decode_query_len

    return max_decode_query_len(config)


def decode_capacity(config) -> int:
    """Rows of the A16 decode plans: the largest decode step, padded up to a
    CUDA graph size, and at most the largest graph size (FULL decode graphs are
    no larger). Larger eager decode steps run A16 in pieces of this size."""
    rows = config.scheduler_config.max_num_seqs * decode_query(config)
    sizes = config.compilation_config.cudagraph_capture_sizes or ()
    return min(
        (size for size in sizes if size >= rows), default=max(sizes, default=rows)
    )


def step_split(context, speculative: bool) -> tuple[int | None, int | None, int | None]:
    """(decode rows reported by a backend split or None, longest query or None,
    the most decode rows any split reports when one split counts every
    speculative verification query as decode, or None). Every hybrid layer of a
    step reads the same split, so it is computed once and kept on the step's
    forward context (same lifetime as the step)."""
    metadata = context.attn_metadata
    cached = getattr(context, "_phase_split", None)
    if cached is not None and cached[0] is metadata and cached[1] == speculative:
        return cached[2]
    from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata

    decode = longest = most = None
    proven = False  # a split counts every verification query as decode
    seen: set[int] = set()  # layers of one group share one metadata object
    for group in metadata if isinstance(metadata, list) else [metadata]:
        for item in group.values() if isinstance(group, dict) else [group]:
            if id(item) in seen:
                continue
            seen.add(id(item))
            if isinstance(getattr(item, "max_query_len", None), int):
                longest = max(longest or 0, item.max_query_len)
            prefill_tokens = getattr(item, "num_prefill_tokens", None)
            if getattr(item, "num_prefills", None) == 1 and isinstance(
                prefill_tokens, int
            ):
                # One prefill request: its unpadded query length (FlashInfer and
                # Mamba metadata have no max_query_len).
                longest = max(longest or 0, prefill_tokens)
            decodes, decode_tokens, prefills = (
                getattr(item, f, None) for f in _SPLIT_FIELDS
            )
            if speculative and isinstance(decode_tokens, int):
                # Any reported decode rows count (e.g. TurboQuant: no
                # num_prefills), but only a full split proves zero.
                most = max(most or 0, decode_tokens)
            if not (
                isinstance(decodes, int)
                and isinstance(decode_tokens, int)
                and isinstance(prefills, int)
            ):
                continue
            spec = getattr(item, "num_spec_decode_tokens", None)
            if isinstance(spec, int):
                # GDN counts the speculative rows apart, but only when its
                # builder got the draft counts (spec_sequence_masks); a builder
                # without them (e.g. a standalone drafter) counts a verification
                # query as prefill, so it proves nothing.
                decode_tokens += spec
                proven |= getattr(item, "spec_sequence_masks", None) is not None
            # Mamba2's decode threshold is the widest verification query only
            # when its builder got the acceptance counts (num_accepted_tokens);
            # without them (e.g. a standalone drafter) the threshold is 1.
            proven |= (
                isinstance(item, Mamba2AttentionMetadata)
                and getattr(item, "num_accepted_tokens", None) is not None
            )
            # The decode rows that any split reports (a split reporting 0 must
            # not hide another split's decode rows; decode rows come first).
            decode = max(decode or 0, decode_tokens)
            most = max(most or 0, decode_tokens)
    # Decode rows that any split reports, when one split proves the others.
    spec_split = most if proven else None
    split = (decode, longest, spec_split)
    context._phase_split = (metadata, speculative, split)
    return split


def decode_rows(
    rows: int, capacity: int, decode_query: int, single_request: bool = False
) -> int:
    """How many of the step's `rows` (the first ones) are decode tokens.

    A FULL CUDA graph step is a uniform decode batch. Other steps take the
    decode/prefill split of an attention backend that reports one (FlashInfer,
    Mamba: `num_decodes`, `num_decode_tokens`, `num_prefills`). Without
    such metadata, a step whose longest query has at most `decode_query`
    tokens is all decode. Any other step has prefill rows but may also have
    decode rows, which must not run A4: it runs all rows as decode (A16),
    unless the engine schedules a single request (`single_request`), where
    such a step is pure prefill (A4). GDN metadata
    counts speculative decode rows apart (`num_spec_decode_tokens`); it is used
    only when no other backend reports a split.

    With speculative decoding (`decode_query` > 1) a step runs A4 only when it
    is a pure prefill chunk; every other step runs all rows A16. A backend's
    decode count proves a pure prefill chunk only if its decode threshold covers
    every verification query: Mamba2 (threshold `max_decode_query_len`) and GDN
    (speculative rows counted apart). The threshold of other backends (e.g.
    FlashInfer without a speculative decode kernel) can be 1, so a
    verification query counts as prefill there. Without Mamba2 or GDN
    metadata, only a single
    request step with a query longer than `decode_query` is pure prefill.
    Known limitation: Model Runner V2 can order a prompt chunk of 1 or exactly
    1 + K tokens before a decode request with no scheduled drafts. Mamba2 then
    reports no decode rows; unless another backend counts that row as decode,
    it runs A4."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        # Load-time warmup: plan decode-size calls as decode.
        return rows if rows <= capacity else 0
    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
        return rows
    decode, longest, spec_split = step_split(context, decode_query > 1)
    if decode_query > 1 and (decode is not None or longest is not None):
        if spec_split is not None:
            pure_prefill = spec_split == 0
        else:
            pure_prefill = (
                single_request and longest is not None and longest > decode_query
            )
        return 0 if pure_prefill else rows
    if decode is None:
        if longest is None:
            # No attention metadata (dummy and profile runs): no real tokens.
            decode = 0
        elif longest <= decode_query or not single_request:
            decode = rows
        else:
            decode = 0  # one request with prefill tokens: pure prefill
        if longest is not None and longest > decode_query and not single_request:
            logger.warning_once(
                "The attention backend reports no decode/prefill split, so PRQ "
                "and NVFP4 hybrid layers run steps with prefill tokens with BF16 "
                "activations on all rows"
            )
    return min(decode, rows)


def device_split(
    rows: int, bound: int | None
) -> tuple[int, torch.Tensor | None] | None:
    """The GPU split of a call of `rows` rows as (decode, count), or None
    when the step has no GPU decode count or the layer no `bound` (built
    outside an engine): the caller then takes the host rule (`decode_rows`).

    A call of at most `bound` rows runs all rows A16: (rows, None). A larger
    call runs A4 on all rows and A16 on the first `bound` rows, then
    `select_decode_rows(out, a16, count)`: (bound, count)."""
    from vllm.forward_context import get_forward_context

    if bound is None:
        return None
    count = device_decode_count()
    if count is None or getattr(get_forward_context(), "decode_count_only", False):
        return None
    if rows <= bound:
        return rows, None
    return bound, count
