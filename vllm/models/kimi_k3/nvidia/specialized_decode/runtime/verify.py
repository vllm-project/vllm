# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy spec-decode verification for the K3 target, with the specialized decode on
Rubin-class devices: ``get_top_tokens`` (the target argmax of each logits row, which is
all that greedy verification reads; ``RejectionSampler.verify_greedy``) as the stock
LM-head shard GEMM plus one vocabulary-sharded argmax kernel (cutedsl.verify.argmax),
instead of a full-vocabulary logits all-gather and the full-vocabulary rejection
sampler kernels. Up to 8 rows (B1) take the fused LM-head argmax instead, and 10-64
rows the shard GEMM with evict-first weight loads (cutedsl.verify.lmhead; FP32
accumulation orders stated there). Above 64 rows the stock shard GEMM feeds the argmax
kernel in launches of ``argmax.MAX_ROWS`` rows: one per verify step.

Under sequence parallelism (C512's TP4 = DCP4 decode role, ``runtime.sp_topology``)
the build either covers TP4 at every row count or raises ``shapes.Unsupported`` naming
the cause: never the silent stock path. Synthetic rejection under SP takes the same
build (``runtime.sp_synthetic_sharded_verify``, default on); with
``VLLM_K31_SP_SYNTH_VERIFY=0`` it keeps the stock sampler, a declared stock module
(``verify`` in ``shapes.DECLARED_STOCK``).
"""

import os

import torch

from vllm.logger import init_logger

from ..cutedsl.verify.argmax import MAX_ROWS, THREADS, VECTOR
from ..shapes import config_target, log_coverage, refuse

logger = init_logger(__name__)

# Tensor-parallel sizes served by the vocabulary-sharded argmax on Rubin (compute
# capability 10.7). GB300 keeps the gathered logits.
FAST_ARGMAX_TP = (4, 8, 16)
# The target LM-head shard GEMM ([rows, 7168] x [40960, 7168]^T, BF16, FP32 accumulation)
# on a pinned cuBLASLt algorithm at the HT Bmax rows (k7: 8 rows per request, B49-52), by
# cuBLASLt version: the heuristic switches to a 320x128 tile at 385+ rows and pads them to
# 512 (MMA-bound on padded rows). Split-K 1, bitwise equal to the stock GEMM at every row
# (torch.equal per finalist). 1 VR200 GPU (LM-head tactic sweep, cold
# 587 MB weight), us stock -> pin: 392 106.3 -> 91.9, 400 106.3 -> 92.1, 408 106.1 -> 91.7,
# 416 106.3 -> 91.9 (384: the heuristic's own 224x192 is the best bitwise, 81.8).
# K31_TARGET_LM_PINS=0: the stock GEMM at every row. Searched and checked on the TP4 shard
# [40960, 7168] only: other shard shapes (TP8 / TP16) keep the stock GEMM.
TARGET_LM_PINS_SHAPE = (40960, 7168)
TARGET_LM_PINS = {
    130801: dict.fromkeys(
        (392, 400, 408, 416),
        "0000001e000000420000000100000023000000000000000000060000000000000001fef1b69000010000000e0000000e00000044000e000e0000000000000000",
    ),
}


def _uncovered(sp: bool, cause: str):
    """The uncovered build: None (the stock sampler) without sequence parallelism;
    under it a raise (``verify`` is declared stock only under synthetic rejection)."""
    if not sp:
        return None
    from ..shapes import Unsupported

    raise Unsupported("verify", None, cause)


class VerifyArgmax:
    """Per-rank prepared argmax of the target's logits rows; built with the
    specialized decode (after the weights load, before CUDA graph capture)."""

    def __init__(self, prepared, fused=None, wide=None, logits=None, pins=None):
        self.prepared = prepared
        self.fused = fused
        self.wide = wide
        # lt_pin.PinnedLinear of the shard GEMM at TARGET_LM_PINS' rows (bitwise stock).
        self.pins = pins
        # Up to 8 rows: the fused LM head's GEMV with BF16 logits (LmHeadLogits: the
        # same projection as ``fused``), for sampled verification.
        self.logits = logits

    @classmethod
    def build(cls, vllm_config, model):
        """None unless this deployment speculates and this device and TP size are
        covered. ``model``: the KimiLinearForCausalLM (weights loaded). Under
        sequence parallelism: the argmax or ``shapes.Unsupported`` (None, declared
        stock, with synthetic rejection when ``VLLM_K31_SP_SYNTH_VERIFY=0``)."""
        if vllm_config.speculative_config is None:
            return None
        from . import sp_synthetic_sharded_verify, sp_topology

        sp = sp_topology(vllm_config)
        method = vllm_config.speculative_config.rejection_sample_method
        if sp and method == "synthetic" and not sp_synthetic_sharded_verify():
            logger.info_once(
                "Kimi K3 SP decode: verify: declared stock (synthetic rejection)"
            )
            return None
        device = torch.device(torch.cuda.current_device())
        if torch.cuda.get_device_capability(device) != (10, 7):
            return _uncovered(sp, "this GPU (Rubin SM107 only)")
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        tp, rank = group.world_size, group.rank_in_group
        lm_head, processor = model.lm_head, model.logits_processor
        shard = getattr(lm_head, "shard_indices", None)
        # NO-FALLBACK: on Rubin with speculation, a deployment these kernels do not
        # cover would verify every step on the stock full-vocabulary sampler: on the
        # target topology refuse it at load, naming the cause.
        checks = (
            (tp not in FAST_ARGMAX_TP, f"TP{tp}"),
            (shard is None, "an LM head without vocabulary shards"),
            (shard is not None and shard.num_org_vocab_padding != 0, "vocab padding"),
            (processor.scale != 1.0, "a logit scale"),
            (processor.soft_cap is not None, "a logit soft cap"),
            (processor.logits_as_input, "logits as input"),
            (processor.head_dtype not in (None, torch.bfloat16), "a non-BF16 head"),
            (vllm_config.model_config.dtype != torch.bfloat16, "a non-BF16 model"),
            (shard is not None and shard.num_added_elements != 0, "added vocabulary"),
        )
        # NO-FALLBACK: refused on the target topology only; elsewhere the stock
        # sampler keeps verifying, as before, logged. Under sequence parallelism
        # (not synthetic rejection) an uncovered build raises ``Unsupported``.
        strict = config_target(vllm_config, tp)

        def decline(cause):
            _uncovered(sp, cause)
            if strict:
                refuse("target verification (VerifyArgmax)", cause)
            logger.info_once(
                "Kimi K3 verification: stock full-vocabulary sampler (%s)", cause
            )

        reason = next((why for failed, why in checks if failed), None)
        if reason is not None:
            decline(reason)
            return None
        vocab_rank = shard.org_vocab_end_index - shard.org_vocab_start_index
        if (
            vocab_rank % (THREADS * VECTOR)
            or shard.org_vocab_start_index != rank * vocab_rank
            or processor.org_vocab_size != tp * vocab_rank
        ):
            decline(
                f"vocabulary shard of {vocab_rank} columns at rank {rank} is not "
                f"{THREADS * VECTOR}-aligned and rank-contiguous"
            )
            return None
        from ..cutedsl.verify import lmhead
        from ..cutedsl.verify.argmax import PreparedArgmax

        prepared = PreparedArgmax(tp, rank, group.device_group, vocab_rank, device)
        prepared.prepare()
        fused = wide = logits = None
        weight = lm_head.weight[:vocab_rank]
        if (
            plain_lm_head(lm_head.quant_method)
            and getattr(lm_head, "bias", None) is None
            and lmhead.supports(weight)
        ):
            fused = lmhead.PreparedLmHeadArgmax(tp, rank, prepared.box, weight, device)
            wide = lmhead.PreparedWideLmHead(weight, device)
            logits = lmhead.PreparedLmHeadLogits(weight, device)
        pins = None
        if (
            os.environ.get("K31_TARGET_LM_PINS", "1") != "0"
            and plain_lm_head(lm_head.quant_method)
            and getattr(lm_head, "bias", None) is None
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and tuple(weight.shape) == TARGET_LM_PINS_SHAPE
        ):
            from ..lt_pin import PinnedLinear, version

            table = TARGET_LM_PINS.get(version(), {})
            if table:
                pins = PinnedLinear(weight, table)
                pins = pins if pins.kernels else None
            logger.info_once(
                "Kimi K3 verification: target LM-head shard GEMM on pinned cuBLASLt at "
                "rows %s (rejected %s; K31_TARGET_LM_PINS)",
                # info_once caches its args: pass strings, never lists (unhashable).
                str(sorted(pins.kernels) if pins is not None else []),
                str(sorted(set(table) - set(pins.kernels)) if pins is not None
                    else sorted(table)),
            )  # fmt: skip
        logger.info_once(
            "Kimi K3: vocabulary-sharded greedy verification (launches of up to %d "
            "rows, fused LM head up to %d, evict-first LM head GEMM above)",
            MAX_ROWS,
            lmhead.TOKENS if fused is not None else 0,
        )
        # NO-FALLBACK: the logits shard GEMM's stock rows, with their reason.
        log_coverage(
            rank,
            "verify",
            f"LM-head shard: 1-{lmhead.TOKENS} rows fused GEMV, "
            f"{lmhead.WIDE_ROWS[0]}-{lmhead.WIDE_ROWS[-1]} rows evict-first GEMM, "
            f"other rows stock cuBLAS shard GEMM (bitwise compute_logits; policy "
            "lmhead.WIDE_ROWS: cuBLAS measured faster at 9-16 and 33-64 rows, "
            "where it does not split K; above 64 rows cuBLAS); "
            "argmax / sampled verification vocabulary-sharded at every row"
            if fused is not None
            else "LM-head shard: stock cuBLAS shard GEMM at every row (the LM-head "
            "weight is not the plain BF16 shard the fused kernels read)",
        )
        return cls(prepared, fused, wide, logits, pins)

    def _shard_gemm(self, processor, lm_head, hidden_states):
        """This rank's logits shard by the stock LM-head GEMM without its all-gather,
        or (TARGET_LM_PINS' rows) the same GEMM on its pinned algorithm (bitwise)."""
        if self.pins is not None and self.pins.takes(hidden_states):
            out = torch.empty(
                (hidden_states.shape[0], self.pins.weight.shape[0]),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            return self.pins.run(hidden_states, out)
        return processor._get_logits(hidden_states, lm_head, None, skip_gather=True)

    def shard_logits(self, processor, lm_head, hidden_states):
        """This rank's vocabulary shard of the logits rows [rows, vocab_rank] BF16, as
        the argmax path computes them: up to 8 rows the fused LM head's GEMV (its FP32
        accumulation order, as greedy verification's argmax), lmhead.WIDE_ROWS (17-32)
        the evict-first shard GEMM, else the stock LM-head GEMM without its all-gather
        (bitwise compute_logits')."""
        if self.logits is not None and self.logits.takes(hidden_states):
            return self.logits.run(hidden_states)
        if self.wide is not None and self.wide.takes(hidden_states):
            return self.wide.run(hidden_states)
        return self._shard_gemm(processor, lm_head, hidden_states)

    def top_tokens(self, processor, lm_head, hidden_states):
        """The global argmax [rows] int64 of each row's logits, or None (nothing
        launched) when this call is not covered."""
        rows = hidden_states.shape[0]
        if rows > MAX_ROWS:
            return self.top_tokens_wide(processor, lm_head, hidden_states)
        if rows <= 0:
            return None
        if self.fused is not None and self.fused.takes(hidden_states):
            return self.fused.run(hidden_states)
        if self.wide is not None and self.wide.takes(hidden_states):
            # lmhead.WIDE_ROWS (17-32): the shard GEMM with evict-first weight loads.
            local = self.wide.run(hidden_states)
        else:
            # The stock LM-head GEMM without its all-gather: this rank's vocabulary
            # shard of the logits, bitwise as compute_logits computes it.
            local = self._shard_gemm(processor, lm_head, hidden_states)
        return self.prepared.run(local.contiguous())

    def top_tokens_wide(self, processor, lm_head, hidden_states):
        """More rows than one argmax launch takes: this rank's logits shard as
        ``compute_logits`` computes it, then the argmax in launches of ``MAX_ROWS`` rows
        (each launch advances its rows' mailbox parities, as consecutive steps do)."""
        logits = self._shard_gemm(processor, lm_head, hidden_states)
        logits = logits.contiguous()
        rows = logits.shape[0]
        out = torch.empty(rows, dtype=torch.int64, device=logits.device)
        for start in range(0, rows, MAX_ROWS):
            end = min(start + MAX_ROWS, rows)
            self.prepared.run(logits[start:end], out[start:end])
        return out


def plain_lm_head(method) -> bool:
    """Whether the LM head's quant method is the plain BF16 GEMM the fused kernels
    reproduce: ``UnquantizedEmbeddingMethod``, or ``UnquantizedLinearMethod`` (a
    quantized checkpoint that lists the LM head in its ignore list, e.g. the NVFP4
    ``modelopt_mixed`` one) on the default unquantized GEMM; both apply the weight
    through ``dispatch_unquantized_gemm`` with no bias."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    if isinstance(method, UnquantizedEmbeddingMethod):
        return True
    return isinstance(method, UnquantizedLinearMethod) and (
        getattr(method, "_gemm_impl", None) is dispatch_unquantized_gemm()
    )
