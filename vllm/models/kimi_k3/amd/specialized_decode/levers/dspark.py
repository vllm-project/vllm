# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The levers on vLLM's DFlash-family speculators.

``VLLM_K31_BEAT_MARKOV``: ``DSparkSpeculator._sample_sequential`` runs the
Markov steps of a Kimi-K3.1 DSpark draft (the preview's MLA draft or the
release's GQA sliding-window draft, ``markov_sample.markov_drafts``) as one fused
launch each (``ops/markov_sample``), greedy or probabilistic drafts, with the
confidence head when the speculator uses it. Not through the draft model's
``sample_sequential`` hook: that would turn off the batch-sharded draft logits
cache, which these launches honour.

``VLLM_K31_BEAT_DRAFTMETA``: ``DFlashSpeculator.set_attn`` hands the model state
the drafter's layers, so the target step skips the attention groups that hold
only them (``KimiK3ModelState.target_attn_groups``), and logs the drafter's
attention: an MLA draft's AITER MLA groups take the bs1 planner
(``levers.mla``), a GQA draft's groups (KIMI_K3_FLYDSL_SWA_GQA or
TRITON_ATTN on ROCm) plan no persistent schedule, so there is nothing for it
to replace.

``VLLM_K31_DRAFT_MONO`` (default 0): ``DSparkSpeculator.load_model`` then sets
up the draft monokernels (``draft.runtime``)."""

import functools
import os

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers import (
    DRAFTMETA,
    MARKOV,
    lever_on,
    wrap,
)

logger = init_logger(__name__)


def install() -> None:
    from vllm.models.kimi_k3.amd.specialized_decode.levers.dflash_pad import (
        wrap_prepare,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    wrap(dflash, "prepare_dflash_inputs", wrap_prepare)
    wrap(DSparkSpeculator, "_sample_sequential", _wrap_sample_sequential)
    wrap(DFlashSpeculator, "set_attn", _wrap_set_attn)
    wrap(DSparkSpeculator, "load_model", _wrap_load_model)


def fused_markov_ok(spec, num_reqs: int) -> bool:
    """Whether the fused Markov launches take this draft step's loop."""
    from vllm.platforms import current_platform

    if not (lever_on(MARKOV) and current_platform.is_rocm()):
        return False
    if spec._draft_topk is not None or hasattr(spec.model, "sample_sequential"):
        return False
    from vllm.models.kimi_k3.amd.ops import markov_sample

    why = markov_sample.why_not(spec, num_reqs)
    if why is not None:
        logger.info_once("DSpark fused Markov sampling off: %s", why)
        return False
    return True


def _local_markov(spec, num_reqs: int, sample_hidden: torch.Tensor) -> bool:
    """Skip the draft lm_head gather only for the matching unpadded TP8 shard."""
    if os.getenv("K31_LOCAL_MARKOV", "0") != "1":
        return False
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.models.kimi_k3.amd.ops import markov_sample
    from vllm.models.kimi_k3.amd.specialized_decode.levers import tpgather

    model = spec.model
    if (
        type(model) is not Qwen3DSparkForCausalLM
        or num_reqs != 1
        or spec.num_speculative_steps != 7
        or spec.use_confidence_head
        or "compute_draft_logits" in vars(model)
    ):
        return False
    lm, lp = model.lm_head, model.logits_processor
    vocab = lp.org_vocab_size
    if (
        vocab != 163840
        or lm.num_embeddings_padded != vocab
        or lm.tp_size != 8
        or lp.logits_as_input
        or not lp.use_all_gather
    ):
        return False
    tp = tpgather.markov_tp(num_reqs, vocab)
    if tp is None or tp[1] != lm.tp_size:
        return False
    nv = vocab // tp[1]
    assert lm.tp_rank == tp[0]
    assert lm.shard_indices.org_vocab_start_index == tp[0] * nv
    assert lm.shard_indices.org_vocab_end_index == (tp[0] + 1) * nv
    # Qwen3DSparkForCausalLM.compute_draft_logits is exactly this call
    # with skip_gather=False. Only admitted captured graphs change the projection.
    mono = getattr(spec, "_draft_mono", None)
    packed = getattr(mono, "nf12_head", None)
    if packed is not None and torch.cuda.is_current_stream_capturing():
        base = packed.project_draft(lm, sample_hidden)
        logger.info_once("K31_DRAFT_NF12 captured the local BF16 vocabulary")
    else:
        base = lp(lm, sample_hidden, skip_gather=True)
    assert base.shape == (spec.num_speculative_steps, nv)
    # Eager execution can include per-rank JIT compilation delays.
    # Keep the ordinary gather there. Captured steps replay in stream order.
    exchange = getattr(getattr(spec, "_draft_mono", None), "key_exchange", None)
    if exchange is not None and not torch.cuda.is_current_stream_capturing():
        exchange = None
    if not markov_sample.run(
        spec,
        num_reqs,
        base.unsqueeze(0),
        tp,
        local_base=True,
        pack_last=os.getenv("K31_PACK_LAST", "0") == "1",
        exchange=exchange,
    ):
        return False
    logger.info_once("DSpark TP8 Markov reads local base logits, %d columns", nv)
    return True


def _identity_predictions(spec, num_reqs: int, hidden: torch.Tensor) -> bool:
    """DSpark anchor layout predicts at each of seven consecutive rows.

    prepare_dflash_inputs writes both query_idx and sample_idx as
    req_idx * 7 + query_off. A full one-request replay has no padded rows.
    Eager profiling and capture warmup keep the supplied sample indices.
    """
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    return (
        type(spec) is DSparkSpeculator
        and num_reqs == spec.max_num_reqs == 1
        and spec.num_speculative_steps == spec.num_query_per_req == 7
        and spec.sample_from_anchor
        and spec.dp_size == 1
        and spec.pcp_manager is None
        and hidden.shape == (7, 7168)
        and hidden.is_contiguous()
        and hidden.dtype == torch.bfloat16
        and hidden.is_cuda
        and torch.cuda.is_current_stream_capturing()
    )


def sample_sequential(spec, num_reqs: int, head_hidden: torch.Tensor) -> None:
    """``DSparkSpeculator._sample_sequential`` when ``fused_markov_ok``: the
    base logits, then the fused launches (or, if they decline the base logits,
    vLLM's loop without the logit transform ``why_not`` excludes), then the
    confidence head as vLLM's loop computes it."""
    from vllm.models.kimi_k3.amd.ops import markov_sample

    mono = getattr(spec, "_draft_mono", None)
    if mono is not None and mono.sample(spec, num_reqs, head_hidden):
        return
    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    if (
        os.getenv("K31_DRAFT_VIEW", "0") == "1"
        and mono is not None
        and _identity_predictions(spec, num_reqs, head_hidden)
    ):
        sample_hidden = head_hidden
        logger.info_once("DSpark C1 uses an ordered view for the vocabulary head")
    else:
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
    if _local_markov(spec, num_reqs, sample_hidden):
        return
    base_logits = spec.model.compute_draft_logits(sample_hidden)
    base_logits = base_logits.view(num_reqs, n_spec, base_logits.shape[-1])
    from vllm.models.kimi_k3.amd.specialized_decode.levers import tpgather

    tp = tpgather.markov_tp(num_reqs, base_logits.shape[-1])
    if markov_sample.run(spec, num_reqs, base_logits, tp):
        embeds = None
    else:
        idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
        prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
        embeds = []
        for i in range(n_spec):
            embed = spec.model.markov_embed(prev)
            embeds.append(embed)
            draft_sampled_i = spec._sample_logits(
                base_logits[:, i] + spec.model.markov_bias(embed),
                idx_map[:, i],
                sample_pos[:, i],
                i,
            )
            spec.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i
    if spec.use_confidence_head:
        if embeds is None:
            # Step i's Markov embedding is of its previous token: the anchor,
            # then the drafted tokens (an exact lookup, as in vLLM's loop).
            anchor = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
            drafted = spec.draft_tokens[:num_reqs, : n_spec - 1]
            prev = torch.cat((anchor[:, None].to(drafted.dtype), drafted), dim=1)
            embed = spec.model.markov_embed(prev)
        else:
            embed = torch.stack(embeds, dim=1)
        confidence = spec.model.compute_confidence(sample_hidden, embed.flatten(0, 1))
        spec.draft_token_confidence_probs[:num_reqs] = confidence.view(num_reqs, n_spec)


def _wrap_sample_sequential(stock):
    @functools.wraps(stock)
    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if fused_markov_ok(self, num_reqs):
            sample_sequential(self, num_reqs, head_hidden)
        else:
            stock(self, num_reqs, head_hidden)

    return _sample_sequential


def _wrap_load_model(stock):
    """``VLLM_K31_DRAFT_MONO=1``: the release draft's layers on the draft
    monokernels (``draft.runtime``), set up once the drafter has loaded."""

    @functools.wraps(stock)
    def load_model(self, target_model) -> None:
        from vllm.models.kimi_k3.amd.specialized_decode.draft import runtime

        on = runtime.enabled()
        if on:
            why = runtime.platform_reason(getattr(self, "device", None))
            if why is None:
                runtime.keep_backbone_uncompiled()
            else:
                # setup refuses too (its warning): keep the compiled backbone
                logger.info_once(
                    "DSpark draft monokernels: the draft backbone compiles as "
                    "stock (%s)",
                    why,
                )
        stock(self, target_model)
        if on:
            runtime.setup(self)
            mono = getattr(self, "_draft_mono", None)
            if getattr(mono, "key_exchange", None) is not None:
                # The compact exchange was admitted collectively on this TP.
                from vllm.models.kimi_k3.amd.specialized_decode.levers import vocab_head

                vocab_head.setup(self, target_model)

    return load_model


def _wrap_set_attn(stock):
    @functools.wraps(stock)
    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
    ) -> None:
        stock(
            self,
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        note = getattr(model_state, "note_draft_attn_layers", None)
        if note is not None:
            note(self.draft_attn_layer_names)
            log_draft_attn(self)

    return set_attn


def draft_attn_backends(spec) -> dict[str, bool]:
    """The drafter's attention backends, each with whether it is MLA."""
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    out: dict[str, bool] = {}
    for groups in getattr(spec, "attn_groups", ()):
        for group in groups:
            if not set(group.layer_names) & set(spec.draft_attn_layer_names):
                continue
            name = group.backend.get_name()
            out[name] = out.get(name, False) or isinstance(
                group.kv_cache_spec, MLAAttentionSpec
            )
    return out


def log_draft_attn(spec) -> None:
    """``VLLM_K31_BEAT_DRAFTMETA``'s view of the drafter, once a process."""
    if not lever_on(DRAFTMETA):
        return
    backends = draft_attn_backends(spec)
    names = ", ".join(sorted(backends)) or "none"
    if any(backends.values()):
        planner = "its AITER MLA decode metadata takes the bs1 MLA planner"
    else:
        planner = (
            "a non-MLA draft: no AITER MLA schedule to plan, the bs1 MLA "
            "planner is not used"
        )
    logger.info_once(
        "DSpark draft attention (%s, %d layers): the target step skips its "
        "draft-only groups; %s",
        names, len(spec.draft_attn_layer_names), planner,
    )  # fmt: skip
