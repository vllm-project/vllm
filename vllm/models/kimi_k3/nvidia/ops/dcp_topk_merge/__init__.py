# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-round DCP decode top-k merge for the DSA indexer.

The kernels live in `kernels.py` (imports CuTe DSL); this module only holds
the configuration helpers so model construction stays import-light.

Packed candidate rows (the "B'" layout), int32 `[T, N + N/32]` per rank,
N a multiple of 32, local index `l` = the token's position in this rank's
shard (at any DCP interleave I: global id `((l // I) * W + rank) * I + l % I`,
`dcp_interleave`), `l < 2**17`:

- word `j < N`: `(ord16(s) << 16) | (0xFFFF - (l & 0xFFFF))` as uint32,
  where `s` is the bf16 score bits and `ord16(s) = s | 0x8000` for
  `s >= 0` (sign bit clear), `~s & 0xFFFF` otherwise (order-preserving:
  a larger score gives a larger `ord16`). `0` marks an empty slot; slots
  may be in any order and empty ones anywhere.
- word `N + j // 32`, bit `j % 32`: bit 16 of `l` for candidate `j`.
"""

from typing import Any

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl

logger = init_logger(__name__)

# The packed candidate word keeps local[15:0]; a bit plane carries local[16].
LOCAL_INDEX_BITS = 17
# The saturation word holds a 16-bit rank mask.
MAX_WORLD_SIZE = 16
_WARP = 32
# Contiguous spans of selected keys per row that the round-1 cap absorbs at an
# interleave > 1 (the sink chunk, the recent window, two clustered spans): see
# `dcp_merge_local_topk`.
HOT_SPANS = 4
# DeepSelect's largest k (`indexer_topk.is_deep_select_supported`), which takes
# each rank's local top-N.
DEEP_SELECT_MAX_TOPK = 4096
# The fused DCP indexer's packed local top-N (`indexer.IndexerLocalTopk`) counts
# up to N - 1 keys in `LOCAL_ABOVE_BITS` = 10 bits with N threads per CTA:
# N < 1 << 10.
FUSED_LOCAL_TOPK_LIMIT = 1 << 10
# Threads of the merge's select / rescue CTAs (`kernels._TB_SIZE`).
SELECT_THREADS = 512


def _box_words(local_topk: int) -> int:
    """u32 words of one round-1 mailbox slot: N candidate words, then the bit
    plane as 2 * N/32 marked half-words, padded to 16-byte chunks."""
    words = local_topk + 2 * (local_topk // _WARP)
    return -(-words // 4) * 4


def merge_register_words(topk: int, world_size: int, local_topk: int) -> int:
    """32-bit registers per thread of the merge's largest per-thread array: the
    select's `W N` and the rescue's `W N + rescue_slots(K, N) K` 64-bit keys
    over `SELECT_THREADS` threads (`DCPTopkSelectKernel`, `DCPTopkRescueKernel`,
    the folded `rescue_row`), and the mailbox poll's `[polls, 4]` int32 chunks
    (`poll_row`). The phases do not overlap, so the largest one counts."""
    select_keys = world_size * local_topk
    rescue_keys = select_keys + rescue_slots(topk, local_topk) * topk
    polls = -(-(world_size * _box_words(local_topk) // 4) // SELECT_THREADS)
    return max(
        2 * -(-select_keys // SELECT_THREADS),
        2 * -(-rescue_keys // SELECT_THREADS),
        4 * polls,
    )


def dcp_merge_local_topk(topk: int, world_size: int, interleave: int = 1) -> int:
    """Per-rank candidate count N of round 1 at DCP interleave `interleave` (I),
    warp-aligned; 0 (no one-round merge) when the interleave-1 count would not
    be smaller than `topk`. A pure function of (K, W, I).

    A rank that owns more than N of a row's K selected keys saturates: the
    merge runs its second round (push + rescue re-select) and every rank waits
    for it (and the SSC core restarts on the stock path). N bounds what one
    rank owns:

    - N(1) = 1.5x the fair share `K / W` (the 0.5x margin absorbs the random
      excess of per-token ownership). Unchanged, so interleave-1 deployments
      are bit-identical (K 2048: W16 192, W8 384, W4 768).
    - I > 1: ownership `(t // I) % W` hands a rank whole runs of I tokens, and
      the selected keys are not spread uniformly: they cluster in contiguous
      spans (the sink chunk, the recent window, clustered spans). Of a
      contiguous span of L tokens a rank owns at most
      `floor(L / (W I)) * I + min(I, L mod W I) <= L / W + (I - 1)`: up to
      I - 1 keys above its fair share of the span. A row whose selected keys
      lie in S contiguous spans gives one rank at most `K / W + S (I - 1)`
      keys, so N(I) = max(N(1), fair share + HOT_SPANS (I - 1)), warp-aligned
      up, covers S <= HOT_SPANS = 4 (sink, recent window, two clusters). While
      `HOT_SPANS (I - 1)` is within the interleave-1 margin N(1) stays (and
      with it SSC, which needs N <= 192): at K 2048 / W16 up to I = 17.
      K 2048 / W16: I 32 -> 256, 64 -> 384, 128 -> 640, >= 210 -> 992;
      W8: I 64 -> 512, 128 -> 768, >= 178 -> 992; W4: 768 at every I.
      Measured (GB300/VR TP16 = DCP16 batch 1, 1.3k-203k token contexts): il64
      at N = 192 saturated from ~3.7k tokens on (1.25-1.29 ms/token vs 1.06 at
      il1); at N = 384 1.09-1.10, unchanged below the threshold.
    - Capped at the largest legal N <= that: warp-aligned, below K (N >= K is
      no exchange cut at all), below `FUSED_LOCAL_TOPK_LIMIT` (the fused
      indexer's packed local top-N), within DeepSelect's k, and with no merge
      kernel holding more registers per thread than it does at N(1)
      (`merge_register_words`; K 2048: 92 at W16, 52 at W8, 28 at W4), so a
      larger I never takes the select / rescue past a footprint already
      compiled and served. A large I keeps that N rather than disabling the
      merge: under DCP16 the merge is the only exact DCP top-k the specialized
      decode has (no DcpExchange there, `dcp_exchange.decode.MERGE_DCP`), and
      strict coverage would refuse to start without it. Correct at any N;
      only the saturation rate changes.
    """
    fair_share = -(-topk // world_size)
    local_topk = -(-(3 * fair_share) // (2 * _WARP)) * _WARP
    if local_topk >= topk:
        return 0
    if interleave <= 1:
        return local_topk
    wanted = fair_share + HOT_SPANS * (interleave - 1)
    wanted = -(-wanted // _WARP) * _WARP
    hard = min(topk - 1, FUSED_LOCAL_TOPK_LIMIT - 1, DEEP_SELECT_MAX_TOPK)
    n = min(wanted, hard // _WARP * _WARP)
    budget = merge_register_words(topk, world_size, local_topk)
    while n > local_topk and merge_register_words(topk, world_size, n) > budget:
        n -= _WARP
    return max(local_topk, n)


def packed_row_words(local_topk: int) -> int:
    """int32 words per packed row: N candidate words + N/32 bit-plane words."""
    return local_topk + local_topk // _WARP


def dcp_topk_merge_local_topk(vllm_config: Any, topk: int) -> int:
    """N for the one-round DCP decode top-k merge, or 0 when it is unavailable
    (no DCP, more than `MAX_WORLD_SIZE` DCP ranks, PCP, a top-k backend
    other than auto / deep_select, not SM100, no CuTe DSL / DeepSelect, or
    local token indices that do not fit `LOCAL_INDEX_BITS`).

    N depends on the DCP interleave (`dcp_merge_local_topk`), which a NIXL P/D
    instance only finalizes after the model (and every buffer and kernel sized
    from N) is built: N is taken at `dcp_interleave.bound`, the configured value
    when it is final, else the largest the engine can still resolve to (the
    cache block, or the pinned packed block when larger). Every consumer reads
    this one N (`init_dcp_topk_merge`'s result: the indexer's `dcp_local_topk`
    and the stock op's exchange), so the sizes agree; a final interleave below
    the bound only lowers the saturation rate further. `check_final_interleave`
    compares it with the final interleave. With neither block known the bound
    is `max_model_len`, whose local length fails the `LOCAL_INDEX_BITS` gate
    below first (merge off)."""
    from vllm.models.kimi_k3.nvidia.dcp_interleave import bound, local_max_len_bound

    parallel_config = vllm_config.parallel_config
    world_size = parallel_config.decode_context_parallel_size
    # The longest local shard at the largest interleave the engine can still
    # resolve to (a NIXL P/D instance's is raised to the KV block later).
    max_local_len = local_max_len_bound(vllm_config) if world_size > 1 else 0
    if (
        world_size <= 1
        or world_size > MAX_WORLD_SIZE
        or parallel_config.prefill_context_parallel_size > 1
        or vllm_config.kernel_config.sparse_indexer_topk_backend
        not in ("auto", "deep_select")
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(100)
        or not has_cutedsl()
        or max_local_len > 1 << LOCAL_INDEX_BITS
    ):
        return 0
    try:
        import vllm._deepselect_C  # noqa: F401
    except ImportError:
        return 0
    return dcp_merge_local_topk(topk, world_size, bound(vllm_config))


def rescue_slots(topk: int, local_topk: int) -> int:
    """Upper bound on the saturated ranks of one row in the exact merge.

    A saturated rank sent N words, all strictly above the K-th selected key,
    so they are among the K - 1 keys above it: at most `(K - 1) // N`."""
    return (topk - 1) // local_topk


def check_final_interleave(
    topk: int, world_size: int, local_topk: int, built: int, final: int, max_len: int
) -> str | None:
    """Compare the merge built at interleave bound `built` (N = `local_topk`)
    with the `final` interleave, once it is final (KV cache setup). Raises when
    the final interleave's longest local shard of a `max_len` context exceeds
    the bound's (the buffers sized from the bound would be too small, e.g. the
    fused indexer's logits pitch); returns a warning when N
    at the final interleave differs from the N built (a different saturation
    rate or SSC gate than the rule intends; the sizes still agree), else None."""
    from vllm.models.kimi_k3.nvidia.dcp_interleave import local_max_len

    if not local_topk or world_size <= 1:
        return None
    if local_max_len(max_len, world_size, final) > local_max_len(
        max_len, world_size, built
    ):
        raise ValueError(
            f"DCP interleave {final} is final above the build-time bound {built} "
            "the DSA DCP top-k merge and its indexer buffers were sized at; pin "
            "the block (--packed-kv-block-size) or set the interleave explicitly"
        )
    want = dcp_merge_local_topk(topk, world_size, final)
    if want != local_topk:
        return (
            f"DSA DCP top-k merge: built with N = {local_topk} at the interleave "
            f"bound {built}; the final interleave {final} would take N = {want}"
        )
    return None


# (topk, local_topk) -> rows of the rescue workspace built by
# init_dcp_topk_merge; a decode step with more rows takes the generic merge.
_MERGE_MAX_ROWS: dict[tuple[int, int], int] = {}
# topk -> init_dcp_topk_merge's result: the layers of a model share one
# workspace, and the collectives run once (in the same order on every rank).
_MERGE_INIT: dict[int, int] = {}


def dcp_topk_merge_max_rows(topk: int, local_topk: int) -> int:
    """Rows one merge call may hold (0 when the merge was not initialized)."""
    return _MERGE_MAX_ROWS.get((topk, local_topk), 0)


def dcp_topk_merge_fits(num_rows: int, topk: int, local_topk: int) -> bool:
    """Whether a decode step of `num_rows` rows can take the one-round merge
    (identical on every DCP rank): it was initialized and its rescue
    workspace holds the rows. Otherwise the generic merge runs."""
    return local_topk > 0 and num_rows <= dcp_topk_merge_max_rows(topk, local_topk)


def init_dcp_topk_merge(vllm_config: Any, topk: int) -> int:
    """Set up the exact one-round DCP decode top-k merge at model construction
    and return its N, or 0 to keep the generic (fp32 all-gather) merge.

    Collective: every DCP rank must call it, in the same order, outside CUDA
    graph capture (only the first call per `topk` runs collectives). The
    merge is exact only with its rescue workspace (symmetric memory over the
    DCP group, sized by the decode rows of a step); without one the merge is
    disabled here (fail closed) rather than run lossy. The ranks agree on
    that before allocating; a failure of the (collective) allocation itself
    is fatal. Also registers the merge kernels for JIT warmup.
    """
    if topk in _MERGE_INIT:
        return _MERGE_INIT[topk]
    local_topk = dcp_topk_merge_local_topk(vllm_config, topk)
    if local_topk:
        local_topk = _init_rescue(vllm_config, topk, local_topk)
    _MERGE_INIT[topk] = local_topk
    return local_topk


def _init_rescue(vllm_config: Any, topk: int, local_topk: int) -> int:
    parallel_config = vllm_config.parallel_config
    if parallel_config.use_ubatching:
        # The rescue workspace holds one ubatch.
        logger.info_once(
            "DSA DCP top-k merge: generic merge (ubatching is not supported)."
        )
        return 0
    import torch

    from vllm.distributed import get_dcp_group
    from vllm.v1.attention.ops.cp_common import direct_cp_enabled
    from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

    group = get_dcp_group()
    max_rows = get_dcp_workspace_max_num_tokens(vllm_config)
    # All ranks must agree before the collective allocation, or one would
    # wait on the others (in the allocation, or later on rescue flags).
    agree = torch.tensor(
        [int(direct_cp_enabled(group, torch.int32, None))], dtype=torch.int32
    )
    torch.distributed.all_reduce(
        agree, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    if not agree.item():
        logger.warning_once(
            "DSA DCP top-k merge: no symmetric memory over the DCP group; "
            "using the generic merge."
        )
        return 0
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge.kernels import (
        init_dcp_topk_mailbox,
        init_dcp_topk_rescue_workspace,
        register_dcp_topk_merge_warmup,
    )

    init_dcp_topk_rescue_workspace(max_rows, topk, local_topk, group)
    _MERGE_MAX_ROWS[(topk, local_topk)] = max_rows
    # The round-1 multicast mailbox (and its memory) only when the one-round
    # exchange was selected, and only on an instance that decodes.
    # (any interleave: the packed rows carry local positions)
    want_mailbox = one_round_exchange_selected(vllm_config) and not _prefill_only(
        vllm_config
    )
    mailbox = want_mailbox and init_dcp_topk_mailbox(topk, local_topk, group)
    if vllm_config.kernel_config.enable_jit_warmup:
        register_dcp_topk_merge_warmup(
            topk,
            local_topk,
            parallel_config.decode_context_parallel_size,
            mailbox=mailbox,
            # the stock op's global ids, at the interleave final at warmup
            interleave=parallel_config,
        )
    from vllm.models.kimi_k3.nvidia.dcp_interleave import bound

    logger.info_once(
        "DSA DCP top-k merge: exact one-round merge of each rank's local "
        "top-%d (DCP interleave bound %d; rescue workspace for %d rows).",
        local_topk,
        bound(vllm_config),
        max_rows,
    )
    if mailbox:
        logger.info_once("DSA DCP top-k merge: round 1 by multicast mailbox.")
    elif want_mailbox:
        logger.warning_once(
            "DSA DCP top-k merge: no multicast memory over the DCP group; "
            "round 1 stays on the all-gather."
        )
    return local_topk


def one_round_exchange_selected(vllm_config: Any) -> bool:
    """Whether `kernel_config.sparse_indexer_dcp_topk_exchange` selects the
    one-round merge for the stock indexer op's DCP decode steps."""
    return (
        getattr(vllm_config.kernel_config, "sparse_indexer_dcp_topk_exchange", "auto")
        == "one_round"
    )


def _prefill_only(vllm_config: Any) -> bool:
    """A disaggregated prefill-only instance (kv_producer, not kv_consumer)
    never decodes."""
    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    return (
        kv_transfer is not None
        and kv_transfer.is_kv_producer
        and not kv_transfer.is_kv_consumer
    )


def _interleave_stays_one(vllm_config: Any) -> bool:
    """Whether the final DCP interleave is 1, decided at model construction
    (`dcp_interleave.interleave_stays_one`). The merge no longer depends on
    it; kept for callers that report the interleave."""
    from vllm.models.kimi_k3.nvidia.dcp_interleave import interleave_stays_one

    return interleave_stays_one(vllm_config)


def dcp_topk_merge_has_mailbox(topk: int, local_topk: int) -> bool:
    """Whether the merge of (K, N) takes round 1 through the multicast
    mailbox (built by `init_dcp_topk_merge` when `one_round` is selected)."""
    if not local_topk:
        return False
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge.kernels import (
        get_dcp_topk_rescue_workspace,
    )

    ws = get_dcp_topk_rescue_workspace(topk, local_topk)
    return ws is not None and ws.mailbox is not None


def one_round_dcp_topk_exchange(
    *,
    logits: Any,
    topk_indices: Any,
    seq_lens: Any,
    next_n: int,
    topk_tokens: int,
    max_model_len: int,
    dcp_world_size: int,
    cp_interleave: int,
    **_: Any,
) -> bool | None:
    """`SparseAttnIndexer.register_dcp_topk_exchange` implementation: the
    local top-k and the DCP merge of one decode step in one call, writing
    the global top-K ids (at the KV's DCP interleave `cp_interleave`) into
    `topk_indices` `[T, K]`. Returns None (the stock top-k + merge run) when the
    step is not covered: no merge for this K, local positions past
    `LOCAL_INDEX_BITS`, more rows than the rescue workspace holds, or logits
    DeepSelect cannot read as bf16. Every input of that decision is the same on
    every DCP rank, so all ranks take the same path."""
    import torch

    from vllm.models.kimi_k3.nvidia.dcp_interleave import local_max_len

    local_topk = _MERGE_INIT.get(topk_tokens, 0)
    num_rows = logits.shape[0]
    max_local_len = local_max_len(max_model_len, dcp_world_size, cp_interleave)
    if (
        local_topk <= 0
        or max_local_len > 1 << LOCAL_INDEX_BITS
        or topk_indices.shape[0] != num_rows
        or not dcp_topk_merge_fits(num_rows, topk_tokens, local_topk)
        or logits.dtype != torch.bfloat16
    ):
        return None
    from vllm.model_executor.layers.indexer_topk import (
        SparseIndexerTopk,
        is_deep_select_supported,
    )

    if not is_deep_select_supported(logits, local_topk):
        return None
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge.kernels import dcp_topk_merge

    row_ends = SparseIndexerTopk._row_ends(seq_lens, next_n, num_rows).contiguous()
    # Local lengths are at most cdiv(max_model_len, W * I) * I.
    dcp_topk_merge(
        logits,
        row_ends,
        topk_indices,
        local_topk,
        max_local_len=max_local_len,
        interleave=cp_interleave,
    )
    return True


def register_one_round_exchange(vllm_config: Any, topk: int, local_topk: int) -> bool:
    """Install `one_round_dcp_topk_exchange` into the stock indexer op when
    `sparse_indexer_dcp_topk_exchange=one_round` is selected. Returns whether
    it was installed; when the merge is unavailable here (`local_topk == 0`)
    or the indexer logits are not bf16 the stock exchange keeps running."""
    if not one_round_exchange_selected(vllm_config):
        return False
    if vllm_config.parallel_config.decode_context_parallel_size <= 1:
        # No DCP merge to replace (e.g. a P/D instance without DCP sharing
        # the render's kernel config): nothing to install, nothing to warn.
        return False
    if local_topk <= 0:
        logger.warning_once(
            "sparse_indexer_dcp_topk_exchange=one_round: the one-round DCP "
            "top-k merge is unavailable here (needs DCP 2-16 without PCP, "
            "SM100, CuTe DSL, DeepSelect, symmetric memory, no ubatching and "
            "a deep_select/auto top-k backend); using the stock exchange."
        )
        return False
    logits_dtype = vllm_config.attention_config.resolve_indexer_logits_dtype(
        "float32"
    )
    if logits_dtype != "bfloat16":
        logger.warning_once(
            "sparse_indexer_dcp_topk_exchange=one_round merges bf16 indexer "
            "logits; set attention_config.indexer_logits_dtype=bfloat16 "
            "(got %s). The stock indexer op keeps the auto exchange.",
            logits_dtype,
        )
        return False
    # The slot behind SparseAttnIndexer.register_dcp_topk_exchange (imported
    # directly to keep this module import-light).
    from vllm.v1.specialized_backend.slots import SPARSE_INDEXER_DCP_TOPK_EXCHANGE

    SPARSE_INDEXER_DCP_TOPK_EXCHANGE.register(
        one_round_dcp_topk_exchange, owner="kimi_k3.dcp_topk_merge"
    )
    return True
