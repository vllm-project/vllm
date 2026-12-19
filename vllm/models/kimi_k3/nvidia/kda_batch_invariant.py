# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 state management for FlashInfer's fixed 16-token KDA recurrence."""

import math

import torch

from vllm.distributed.utils import get_pp_indices
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.platforms import current_platform
from vllm.utils import flashinfer as fi
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

logger = init_logger(__name__)


def limit_kda_slots(text, parallel, slots: int, is_default: bool) -> int:
    cfg = getattr(text, "linear_attn_config", None)
    if not cfg or not cfg.get("use_full_rank_gate") or not cfg.get("kda_layers"):
        return slots
    if not fi.has_flashinfer_batch_invariant_kda():
        return slots
    from flashinfer.batch_invariant.kda.spec import CHUNK, HEAD_DIM, STAMP

    # ExactPool: int32 count, FP32 stamp/prefix/key rows, BF16 state and chunk rows.
    rows = CHUNK * HEAD_DIM
    side = 4 * (1 + STAMP + HEAD_DIM + rows) + 2 * (HEAD_DIM**2 + 3 * rows + CHUNK**2)
    pp = parallel.pipeline_parallel_size
    spans = (get_pp_indices(text.num_hidden_layers, r, pp) for r in range(pp))
    layers = max(sum(a < i <= b for i in cfg["kda_layers"]) for a, b in spans)
    heads = cfg["num_heads"] // parallel.tensor_parallel_size
    per_slot = layers * heads * (4 * HEAD_DIM**2 + side)
    try:
        memory = current_platform.get_device_total_memory()
        if memory <= 0:
            raise ValueError(memory)
    except Exception as e:
        raise RuntimeError("Cannot determine GPU memory for KDA BI") from e
    cap = memory // (20 * per_slot)
    if slots <= cap:
        return slots
    if not is_default or not cap:
        raise ValueError(
            f"KDA BI max_num_seqs={slots} requires {slots * per_slot} bytes, "
            f"maximum {cap} slots within 5% of GPU memory"
        )
    logger.warning("Reducing default max_num_seqs from %d to %d for KDA BI", slots, cap)
    return cap


def reset_pool(pool, slots=None):
    from flashinfer.batch_invariant.kda.api import recurrent_kda_batch_invariant_reset

    with gpu_sync_allowed():
        recurrent_kda_batch_invariant_reset(pool, slots)


def init_pool(layer, config, prefill, decode):
    if config.cache_config.enable_prefix_caching or config.kv_transfer_config:
        raise ValueError("KDA BI requires disabling prefix caching and KV transfer")
    if config.speculative_config or layer.use_recoverssm:
        raise ValueError("KDA BI does not support speculative decoding")
    if {prefill, decode} - {"flashinfer", "auto"}:
        raise ValueError("KDA BI requires auto or flashinfer backends")
    if (
        config.model_config.dtype != torch.bfloat16
        or is_conv_state_dim_first()
        or layer._state_dtypes() != (torch.bfloat16, torch.float32)
    ):
        raise ValueError("KDA BI requires BF16 inputs, SD BF16 conv and FP32 state")
    if layer.gate_lower_bound is None or not -math.inf < layer.gate_lower_bound < 0:
        raise ValueError("KDA BI requires a finite negative gate_lower_bound")
    if not fi.has_flashinfer_batch_invariant_kda():
        raise RuntimeError("KDA BI requires FlashInfer >= 0.7.6 on SM100/103/107")
    from flashinfer.batch_invariant.kda.spec import HEAD_DIM, heads_supported

    heads, dim = layer.local_num_heads, layer.head_dim
    if dim != HEAD_DIM or not heads_supported(heads):
        raise ValueError(f"Unsupported KDA BI shape {heads=}, {dim=}")
    slots = config.scheduler_config.max_num_seqs
    pool = layer.conv1d.weight.new_zeros((slots, heads, dim, dim), dtype=torch.float32)
    layer.register_buffer("bi_recurrent_state", pool, persistent=False)
    if pool.is_cuda:  # Reserve ExactPool before KV cache sizing.
        reset_pool(pool)


def forward(layer, m, qkv, gate, beta, out):
    from flashinfer.batch_invariant.kda.spec import CHUNK

    slots, pool = m.bi_ssm_state_indices, layer.bi_recurrent_state
    h, d = layer.local_num_heads, layer.head_dim
    q, k, v = (x.reshape(1, -1, h, d).contiguous() for x in qkv)

    def run(start, end, index, *, decode=False, offsets=None):
        inputs = [x[:, start:end] for x in (q, k, v, gate, beta)]
        if start:
            inputs[-1] = inputs[-1].clone()  # Align beta at odd token offsets.
        target = out[:, start:end]
        if decode:
            inputs = [x.transpose(0, 1) for x in inputs]
            target = target.transpose(0, 1)
        fi.flashinfer_recurrent_kda(
            *inputs,
            layer.A_log,
            layer.dt_bias,
            initial_state=pool,
            lower_bound=layer.gate_lower_bound,
            ssm_state_indices=index,
            cu_seqlens=offsets,
            use_gate_in_kernel=True,
            beta_is_logit=True,
            batch_invariant=True,
            output=target,
        )

    n = m.num_decode_tokens if m.num_prefills else q.size(1)
    if n:
        run(0, n, slots[:n], decode=True)
        out[:, :n].masked_fill_((slots[:n] < 0)[None, :, None, None], 0)
    if not m.num_prefills:
        return
    out[:, n + m.num_prefill_tokens :].zero_()
    with gpu_sync_allowed():
        if not n and all(p == 0 and s >= 0 for _, _, p, s in m.bi_prefills):
            index = slots[: m.num_prefills]
            pool.index_fill_(0, index.long(), 0)
            reset_pool(pool, index)
            cu = m.non_spec_query_start_loc[: m.num_prefills + 1]
            run(0, m.num_prefill_tokens, index, offsets=cu)
            return
        for row, (start, end, prior, slot) in enumerate(m.bi_prefills, m.num_decodes):
            if slot < 0:
                out[:, start:end].zero_()
                continue
            index = slots[row : row + 1]
            if not prior:
                pool[slot].zero_()
                reset_pool(pool, index)
            # A prefill discards the open chunk. Complete it one token at a time.
            boundary = min(end, start + (-prior) % CHUNK)
            for pos in range(start, boundary):
                run(pos, pos + 1, index, decode=True)
            if boundary < end:
                run(boundary, end, index)
