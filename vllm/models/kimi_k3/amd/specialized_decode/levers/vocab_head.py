# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8 vocabulary shard layout of the C1 target and draft heads, and the
collective admission of the BF16 target head and the shared NF12 draft head."""

import os

import torch

N = 20480
K = 7168
P = 256
GROUPS = 5


def _partition(rank, start, end):
    return 0 <= rank < 8 and start == rank * N and end == (rank + 1) * N


def _layout(lm, rank, device):
    si = lm.shard_indices
    w = lm.weight
    return (
        lm.tp_rank == rank
        and lm.tp_size == 8
        and lm.num_embeddings_padded == lm.org_vocab_size == 8 * N
        and _partition(rank, si.org_vocab_start_index, si.org_vocab_end_index)
        and w.device == device
        and w.dtype == torch.bfloat16
        and w.shape == (N, K)
        and w.is_contiguous()
        and not w.requires_grad
        and w.data_ptr() % 16 == 0
        and getattr(lm, "bias", None) is None
    )


def _stamp(t):
    return (t.data_ptr(), None if t.is_inference() else t._version)


def _eligible(spec, linear, rank):
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if linear is None:
        return False
    lm = linear.lm_head
    draft = spec.model
    cfg = spec.vllm_config
    mono = spec._draft_mono
    return (
        type(spec) is DSparkSpeculator
        and type(draft) is Qwen3DSparkForCausalLM
        and spec.num_speculative_steps == spec.num_query_per_req == 7
        and spec.max_num_reqs == spec.dp_size == 1
        and spec.sample_from_anchor
        and not spec.use_confidence_head
        and spec.pcp_manager is None
        and cfg.parallel_config.decode_context_parallel_size == 1
        and not cfg.model_config.enable_sleep_mode
        and cfg.lora_config is None
        and not envs.VLLM_BATCH_INVARIANT
        and os.getenv("K31_TARGET_HEAD_INLINE") == "1"
        and mono.stack is not None
        and mono.key_exchange is not None
        and not getattr(linear, "_akr_lmhead", False)
        and not getattr(draft, "_akr_lmhead", False)
        and "compute_logits" not in vars(linear)
        and "compute_draft_logits" not in vars(draft)
        and draft.draft_id_to_target_id is None
        and draft.lm_head is lm
        and type(lm) is ParallelLMHead
        and type(lm.quant_method)
        in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        and _layout(lm, rank, mono.runner.epoch.device)
        and lm.weight.is_cuda
        and all(
            type(lp) is LogitsProcessor
            and lp.org_vocab_size == lp.vocab_size == 8 * N
            and lp.scale == 1.0
            and lp.soft_cap is None
            and lp.use_all_gather
            and not lp.logits_as_input
            and lp.head_dtype in (None, torch.bfloat16)
            and "forward" not in vars(lp)
            and "_apply_head" not in vars(lp)
            and "_get_logits" not in vars(lp)
            and not lp._forward_hooks
            and not lp._forward_pre_hooks
            for lp in (linear.logits_processor, draft.logits_processor)
        )
    )


def setup(spec, target):
    """Called at collective direct Markov setup after DSpark weight sharing."""
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.levers.target_head import _linear
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

    tp = get_tp_group()
    group = tp.cpu_group
    mono = getattr(spec, "_draft_mono", None)
    if mono is not None:
        mono.nf12_head = None
    if os.getenv("K31_HEAD_FAN") != "2":
        return
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.head_fan import (
        admit_bf16,
        prepare_shared,
    )

    # The target hook votes before any IPC use.
    admit_bf16(spec, _linear(target), tp.rank_in_group)
    if tp_agree(
        mono is not None
        and os.getenv("K31_HEAD_NF12") == "1"
        and os.getenv("K31_DRAFT_NF12") == "1",
        group,
    ):
        prepare_shared(spec, _linear(target), group)
