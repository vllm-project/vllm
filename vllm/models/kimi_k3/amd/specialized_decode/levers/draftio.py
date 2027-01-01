# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The c1 levers on the step's collectives outside the mono layers (ROCm, TP).

``VLLM_K31_BEAT_EMBEDREP``: the target's vocab-parallel input embedding (and
the DSpark drafter's, which shares it) looks its rows up in a replicated
table (all-gathered once at load, 2.2 GiB a rank for Kimi-K3.1) instead of a
masked shard lookup, a mask and an all-reduce (~34 us for the target, ~19 us
for the drafter at c1 on MI355X). Every token has one owner shard, so the
stock all-reduce adds zeros to the owner's row: the same bits (a -0.0 element
would come out +0.0 there).

``VLLM_K31_BEAT_DRAFTAR``: AITER's fused all-reduce + RMSNorm (the drafter's
ten a step) and its custom all-reduce (layer 0's o_proj / down) of at most 16
rows of 7168 run as one low-latency launch over peer memory
(``ops/ll_allreduce``), AITER's numerics bitwise.

``VLLM_K31_BEAT_LLAG``: the draft levers' AITER IPC last-dim all-gathers
(``tpgather``: DRAFTFC's fc columns, LOGITSAG's logits, MARKOVTP's step maxima
and logits) as one low-latency launch over peer memory when the payload is
at most 128 Ki words a rank; data movement only.

All set up once the drafter has loaded (every TP rank, the same point, before
the KV cache is sized and before any capture)."""

import functools

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    DRAFTAR,
    EMBEDREP,
    LLAG,
    SIDECTX,
    lever_on,
)

logger = init_logger(__name__)


def install() -> None:
    # The gate turns on while GPUModelRunner.load_model builds the target, so
    # the setup hooks the drafter's load (after the target's, still ahead).
    # tpgather already wrapped it (``wrap`` would skip): chain on top.
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    for cls in (DSparkSpeculator, DFlashSpeculator):
        stock = cls.__dict__.get("load_draft_model")
        if stock is not None and not getattr(stock, _MARK, False):
            cls.load_draft_model = _wrap_load_draft_model(stock)  # type: ignore[method-assign]
    from vllm.models.kimi_k3.amd.specialized_decode.levers import tpgather

    if not getattr(tpgather.aiter_all_gather_last, _MARK, False):
        tpgather.aiter_all_gather_last = _wrap_aiter_ag(tpgather.aiter_all_gather_last)


_MARK = "__sd_draftio__"
_DONE = "_sd_draftio_setup"


def _wrap_aiter_ag(stock):
    """LLAG: the draft levers' last-dim all-gathers (``tpgather``) over the
    low-latency all-gather when it takes the payload, AITER's otherwise."""

    @functools.wraps(stock)
    def aiter_all_gather_last(x: torch.Tensor) -> torch.Tensor | None:
        if lever_on(LLAG):
            from vllm.models.kimi_k3.amd.ops import ll_allreduce

            ag = ll_allreduce.get_ag()
            if ag is not None:
                out = ag.gather_last(x)
                if out is not None:
                    return out
        return stock(x)

    setattr(aiter_all_gather_last, _MARK, True)
    return aiter_all_gather_last


def _wrap_load_draft_model(stock):
    @functools.wraps(stock)
    def load_draft_model(self, target_model, target_attn_layer_names):
        model = stock(self, target_model, target_attn_layer_names)
        if getattr(self, _DONE, False):  # DSpark's loader runs DFlash's too
            return model
        setattr(self, _DONE, True)
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm.platforms import current_platform

        tp = get_tensor_model_parallel_world_size()
        if not current_platform.is_rocm() or tp == 1:
            return model
        # Collective: every rank loads the drafter at the same point.
        if lever_on(EMBEDREP):
            replicate_embeddings(target_model, model)
        if tp == 8 and (lever_on(DRAFTAR) or lever_on(LLAG) or lever_on(SIDECTX)):
            from vllm.models.kimi_k3.amd.ops import ll_allreduce

            if lever_on(DRAFTAR):
                ll_allreduce.setup(self.device)
            if lever_on(LLAG):
                ll_allreduce.setup_ag(self.device)
            if lever_on(SIDECTX):
                ll_allreduce.setup_side_ag(self.device)
        return model

    setattr(load_draft_model, _MARK, True)
    return load_draft_model


def _vocab_embeddings(*models) -> list:
    """The distinct TP-sharded VocabParallelEmbedding input tables of the
    models (not lm_heads)."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    found: list[VocabParallelEmbedding] = []
    for m in models:
        for mod in m.modules():
            if (
                type(mod) is VocabParallelEmbedding
                and mod.tp_size > 1
                and all(mod is not f for f in found)
            ):
                found.append(mod)
    return found


def _lookup_rows(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    # V2 stages token IDs in int32. Embedding accepts them directly and
    # retains its index checks. Avoid capturing a one-use int64 conversion.
    if ids.dtype == torch.int32 and ids.shape in ((7,), (8,)):
        return torch.nn.functional.embedding(ids, table)
    return torch.nn.functional.embedding(ids.long(), table)


def replicate_embeddings(*models) -> None:
    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    for emb in _vocab_embeddings(*models):
        why = None
        if not isinstance(
            emb.quant_method, UnquantizedEmbeddingMethod | UnquantizedLinearMethod
        ):
            why = "quantized"
        elif (
            emb.num_embeddings_padded != emb.org_vocab_size
            or emb.shard_indices.num_added_elements
        ):
            why = "padded or added vocabulary"
        elif not emb.reduce_results:
            why = "no all-reduce"
        elif emb.parallel_group is not None:
            why = "not the TP group"
        elif emb.weight.dtype not in (torch.bfloat16, torch.float16):
            why = f"{emb.weight.dtype}"
        if why is not None:
            logger.info("Input embedding stays vocab-parallel: %s", why)
            continue
        full = tensor_model_parallel_all_gather(emb.weight.data.contiguous(), dim=0)
        assert full.shape[0] == emb.org_vocab_size
        emb._sd_full_weight = full

        def forward(input_, _full=full):
            return _lookup_rows(input_, _full)

        emb.forward = forward
        emb._sd_lookup = forward
        logger.info(
            "Input embedding replicated: %d x %d (%.2f GiB a rank)",
            full.shape[0],
            full.shape[1],
            full.numel() * full.element_size() / 2**30,
        )
