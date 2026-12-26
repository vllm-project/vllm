# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lm_head [V, 7168] BF16 projection on PK7 (opt-in K31_PK7_LMHEAD=1).

PK7 (`pk7.PK7Projection`) is the persistent K7 core: one cta_group::2 pair cluster per
SM across all of its 256-row weight tiles, a continuous weight ring and a
double-buffered TMEM accumulator. The lm_head weight is re-laid out IN PLACE to the
tile-contiguous W' [N/128, K/64, 128, 64] (one contiguous 16 KB run per TMA box; no
extra HBM) and loaded without an L2 hint. Because W' replaces the row-major weight,
EVERY call runs PK7 (rows > 256 in chunks of 256); there is no stock fallback. The
DSpark drafter shares the target's lm_head module, so one install covers both.

Arithmetic: each 128-row x token tile is one CTA pair's full K in order in FP32 with
the same tcgen05 MMA as a split-1 GEMM, one BF16 rounding (BF16 logits as the stock
head): measured torch.equal to the stock head (F.linear) on the real lm_head at
33-256 rows, CUDA graph == eager.

Knobs: K31_PK7_NCTA (default 144 persistent CTAs), K31_PK7_L2PROMO (0 / 128 / 256 B,
default 128). K31_LMHEAD_TP4=1 (DEP decode): runtime/lmhead_tp4.py runs node-agreed
calls vocab-parallel over the node's DP ranks (bitwise up to the sign of exact zeros).

PK7 supersedes the non-persistent K7 pair head at 129-159 rows.
"""

import os

import torch

from vllm import envs
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

PK7_MAX_ROWS = 256
# K31_LMHEAD_TP4=1 (runtime/lmhead_tp4.py): node-agreed head calls run vocab-parallel
# over the node's DP ranks on a view of this head's W'.
_LMT_ON = envs.K31_LMHEAD_TP4


def install_pk7_lm_head(lm_head) -> bool:
    """Replace `lm_head.quant_method` (a stock unquantized head only) with
    PK7HeadMethod; True if installed. The NVFP4 (ModelOpt) config excludes the
    lm_head and hands ParallelLMHead an UnquantizedLinearMethod; both stock methods
    compute the same head on the same [V, 7168] BF16 weight."""
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    log = init_logger(__name__)
    qm = getattr(lm_head, "quant_method", None)
    w = getattr(lm_head, "weight", None)
    if (
        type(qm) not in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        or w is None
        or w.dim() != 2
        or w.shape[1] != 7168
    ):
        log.warning(
            "K31_PK7_LMHEAD: not installed (quant_method %s, weight %s)",
            type(qm).__name__,
            None if w is None else tuple(w.shape),
        )
        return False
    if w.shape[0] % 256:
        log.warning(
            "K31_PK7_LMHEAD: not installed (vocab rows %d not a multiple of 256)",
            w.shape[0],
        )
        return False
    lm_head.quant_method = PK7HeadMethod()
    log.info(
        "K31_PK7_LMHEAD: installed: lm_head %s (was %s) on PK7 (persistent K7 pair, "
        "tile-contiguous weight in place, no L2 hint) at every row count (chunks of %d "
        "rows; prepared after weight loading)",
        tuple(w.shape),
        type(qm).__name__,
        PK7_MAX_ROWS,
    )
    return True


class PK7HeadMethod(UnquantizedEmbeddingMethod):
    """UnquantizedEmbeddingMethod whose head projection runs PK7 on the in-place
    tile-contiguous weight (see the module docstring)."""

    def __init__(self):
        super().__init__()
        self._eng = None

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        from . import pk7

        w = layer.weight
        if not (
            w.is_cuda
            and w.dtype == torch.bfloat16
            and w.dim() == 2
            and w.is_contiguous()
        ):
            raise RuntimeError(
                f"K31_PK7_LMHEAD: unsupported lm_head weight {tuple(w.shape)} {w.dtype}"
            )
        n, k = w.shape
        wt = pk7.tile_contiguous(w.data)
        w.data.copy_(wt.view(n, k))  # in place: the parameter now holds W'
        del wt
        tactics = {m: pk7.pk7_tactic(m) for m in range(1, PK7_MAX_ROWS + 1)}
        ncta = int(os.environ.get("K31_PK7_NCTA", "144") or 0) or None
        promo = int(os.environ.get("K31_PK7_L2PROMO", "128"))
        self._eng = pk7.PK7Projection(
            w.data,
            tactics,
            ncta=ncta,
            hint=1,
            l2promo=promo,
            tc_weight=w.data.view(-1, 64),
        ).prepare()

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise RuntimeError("K31_PK7_LMHEAD: the lm_head has no bias")
        lead = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        if x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16:
            x = x.contiguous()
        m, n = x.shape[0], layer.weight.shape[0]
        if _LMT_ON:
            # K31_LMHEAD_TP4: the node-TP vocab-parallel head on a node-agreed step
            # (runtime/lmhead_tp4.py); None: this call keeps the replicated head.
            from ...runtime import lmhead_tp4

            out = lmhead_tp4.maybe_run(x, lambda: self._replicated(x, m, n))
            if out is not None:
                return out.view(*lead, n)
        return self._replicated(x, m, n).view(*lead, n)

    def _replicated(self, x, m, n):
        out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
        for s in range(0, m, PK7_MAX_ROWS):
            self._eng.run(x[s : s + PK7_MAX_ROWS], out[s : s + PK7_MAX_ROWS])
        return out
