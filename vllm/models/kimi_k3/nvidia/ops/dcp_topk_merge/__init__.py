# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-round DCP decode top-k merge for the DSA indexer.

The kernels live in `kernels.py` (imports CuTe DSL); this module only holds
the configuration helpers so model construction stays import-light.

Packed candidate rows (the "B'" layout), int32 `[T, N + N/32]` per rank,
N a multiple of 32, local index `l` = the token's position in this rank's
shard (global id `l * W + rank`, interleave 1), `l < 2**17`:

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


def dcp_merge_local_topk(topk: int, world_size: int) -> int:
    """Per-rank candidate count N: 1.5x the fair share `topk / world_size`,
    warp-aligned. 0 when it would not be smaller than `topk`."""
    fair_share = -(-topk // world_size)
    local_topk = -(-(3 * fair_share) // (2 * _WARP)) * _WARP
    return local_topk if local_topk < topk else 0


def packed_row_words(local_topk: int) -> int:
    """int32 words per packed row: N candidate words + N/32 bit-plane words."""
    return local_topk + local_topk // _WARP


def dcp_topk_merge_local_topk(vllm_config: Any, topk: int) -> int:
    """N for the one-round DCP decode top-k merge, or 0 when it is unavailable
    (no DCP, more than `MAX_WORLD_SIZE` DCP ranks, PCP, a top-k backend
    other than auto / deep_select, not SM100, no CuTe DSL / DeepSelect, or
    local token indices that do not fit `LOCAL_INDEX_BITS`)."""
    parallel_config = vllm_config.parallel_config
    world_size = parallel_config.decode_context_parallel_size
    max_local_len = -(-vllm_config.model_config.max_model_len // world_size)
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
    return dcp_merge_local_topk(topk, world_size)


def rescue_slots(topk: int, local_topk: int) -> int:
    """Upper bound on the saturated ranks of one row in the exact merge.

    A saturated rank sent N words, all strictly above the K-th selected key,
    so they are among the K - 1 keys above it: at most `(K - 1) // N`."""
    return (topk - 1) // local_topk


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
    want_mailbox = (
        one_round_exchange_selected(vllm_config)
        and not _prefill_only(vllm_config)
        and _interleave_stays_one(vllm_config)
    )
    mailbox = want_mailbox and init_dcp_topk_mailbox(topk, local_topk, group)
    if vllm_config.kernel_config.enable_jit_warmup:
        register_dcp_topk_merge_warmup(
            topk,
            local_topk,
            parallel_config.decode_context_parallel_size,
            mailbox=mailbox,
        )
    logger.info_once(
        "DSA DCP top-k merge: exact one-round merge of each rank's local "
        "top-%d (rescue workspace for %d rows).",
        local_topk,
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
    """Whether DCP keeps sharding the KV cache token by token (interleave 1):
    the packed ids decode as `local * W + rank`, so at another interleave no
    stock decode step takes the merge. Model construction runs before
    `VllmConfig.adjust_dcp_kv_cache_interleave_size` finalizes a P/D
    instance's interleave (the deprecated `dcp_kv_cache_interleave_size`
    overrides it, and NIXL raises an interleave that was not set explicitly to
    the block size), so this reads the inputs of that decision."""
    parallel_config = vllm_config.parallel_config
    if getattr(parallel_config, "cp_kv_cache_interleave_size", 1) != 1:
        return False
    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer is None or not kv_transfer.is_kv_transfer_instance:
        return True
    if getattr(parallel_config, "dcp_kv_cache_interleave_size", 1) > 1:
        return False
    if not getattr(parallel_config, "_allow_auto_resolve_cp_interleave_size", False):
        return True
    # The connectors whose interleave the engine raises to the block size.
    if kv_transfer.has_connector("NixlPullConnector"):
        return False
    return not (
        kv_transfer.has_connector("MoRIIOConnector")
        and getattr(vllm_config, "speculative_config", None) is None
    )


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
    the global top-K ids into `topk_indices` `[T, K]`. Returns None (the
    stock top-k + merge run) when the step is not covered: no merge for this
    K, interleave other than 1, more rows than the rescue workspace holds, or
    logits DeepSelect cannot read as bf16. Every input of that decision is
    the same on every DCP rank, so all ranks take the same path."""
    import torch

    local_topk = _MERGE_INIT.get(topk_tokens, 0)
    num_rows = logits.shape[0]
    if (
        local_topk <= 0
        or cp_interleave != 1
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
    # Interleave 1: local lengths are at most cdiv(max_model_len, W).
    dcp_topk_merge(
        logits,
        row_ends,
        topk_indices,
        local_topk,
        max_local_len=-(-max_model_len // dcp_world_size),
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
