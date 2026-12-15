# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's `amd_kernels` routes for the layer boundaries and the step glue
(`kernel_config.amd_kernels`).

- `ergo_boundary_attn`: the TP all-reduce of the attention's `wo` partial and
  the post-attention boundary (`residual_norm`) in one launch
  (`norm.ergo_boundary_comm` / `comm.allreduce_residual_norm`).
- `ergo_boundary_ffn`: the same after the FFN: the all-reduces of the routed
  and the shared expert's partials (or the dense FFN's) plus the post-FFN
  boundary and the next layer's input norm.
- `ergo_vocab_embed`: the fp32 vocabulary lookup, the layer-0 input RMSNorm and
  no all-reduce, from a replicated fp32 table (+7.5 GiB per GPU). Only with
  `kernel_config.amd_kernels.ergo_replicated_vocab_table`.
- `ergo_aux_staging`: the DSpark/EAGLE aux hidden states are stored as column
  slices of one `[tokens, n_aux * hidden]` buffer at the micro-batch's token
  offset, and the last layer's output into one `[tokens, hidden]` buffer under
  DBO, so merging the micro-batches (and concatenating the aux states) needs
  no copy.

Every route serves steps of more than `MIN_ROWS` rows (smaller decode steps
belong to the mono decode kernel) and the rows its entry's blocker accepts;
anything else runs the stock path. With a boundary route on, the layer's
row-parallel projections return their partials and the stock fallback
all-reduces them itself.
"""

import os
from typing import Any

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes

logger = init_logger(__name__)

ROUTES = AmdKernelsRoutes(
    "ergo_glue",
    (
        "ergo_boundary_attn",
        "ergo_boundary_ffn",
        "ergo_vocab_embed",
        "ergo_aux_staging",
    ),
)

# Decode steps of at most this many rows are left to the mono decode kernel
# (VLLM_ERGO_AKR_MONO_ROWS, default 0: mono is not on main yet, so these
# routes serve every decode size).
MIN_ROWS = int(os.environ.get("VLLM_ERGO_AKR_MONO_ROWS", "0"))
# The largest step the boundary routes serve: the fused kernel takes up to
# 32768 rows; its measured row tables (the entry's blockers) end at 16384.
MAX_ROWS = 16384


# Rows where the fused call without a shared expert term (post-attention,
# dense FFN) beats AITER's custom all-reduce + the Triton boundary, measured in
# vLLM on 8 x MI355X (graph replay, max over ranks): 1.03-1.18x up to 112
# rows, 0.91-0.97x from 144 to 2048 rows, 1.02-1.15x from 4096 rows. Narrower
# than `allreduce_residual_norm_blocker`'s table (4-144, 2048-16384 rows).
BRANCH_ONLY_ROWS = ((max(MIN_ROWS + 1, 4), 112), (4096, MAX_ROWS))


def step_rows(m: int, shared: bool = True) -> bool:
    if not shared:
        return any(lo <= m <= hi for lo, hi in BRANCH_ONLY_ROWS)
    return MIN_ROWS < m <= MAX_ROWS


def prepared(route: str, handle: Any) -> Any:
    """A `prepare_<op>` result: the handle, or None after logging the reason
    the entry gave."""
    if isinstance(handle, str):
        logger.info_once("amd_kernels %s: stock path (%s)", route, handle)
        return None
    return handle


def replicated_vocab_table_enabled() -> bool:
    """`kernel_config.amd_kernels.ergo_replicated_vocab_table` of the current
    vLLM config (off without one)."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    akr = None if cfg is None else cfg.kernel_config.amd_kernels
    return bool(getattr(akr, "ergo_replicated_vocab_table", False))
