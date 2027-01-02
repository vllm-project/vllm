# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 state management for FlashInfer's fixed 16-token KDA recurrence."""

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
    pp, tp = parallel.pipeline_parallel_size, parallel.tensor_parallel_size
    spans = (get_pp_indices(text.num_hidden_layers, r, pp) for r in range(pp))
    layers = max(sum(a < i <= b for i in cfg["kda_layers"]) for a, b in spans)
    if not layers:
        return slots
    h = cfg["num_heads"]
    if type(h) is not int or h <= 0 or h % tp:
        raise ValueError(f"KDA num_heads={h} must be a positive multiple of {tp=}")
    # BF16 convolution lives in Mamba KV pages, outside this recurrent pool.
    per_slot = layers * (h // tp) * (4 * HEAD_DIM**2 + side)
    try:
        memory = current_platform.get_device_total_memory()
    except Exception as e:
        raise RuntimeError("Cannot determine GPU memory for KDA BI") from e
    if not memory or memory < 0:
        raise RuntimeError("Cannot determine GPU memory for KDA BI")
    cap = memory // (20 * per_slot)
    if slots <= cap:
        return slots
    if not is_default or not cap:
        raise ValueError(
            f"KDA BI max_num_seqs={slots} requires {slots * per_slot} bytes "
            "for the recurrent pool, "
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
        is_conv_state_dim_first()
        or config.model_config.dtype != torch.bfloat16
        or layer._state_dtypes() != (torch.bfloat16, torch.float32)
    ):
        raise ValueError("KDA BI requires BF16 inputs, SD BF16 conv and FP32 state")
    if not -float("inf") < (layer.gate_lower_bound or 0) < 0:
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


def forward(layer, m, qkv, g1, g2, beta, out):
    from flashinfer.batch_invariant.kda.api import recurrent_kda_batch_invariant_extend
    from flashinfer.batch_invariant.kda.spec import CHUNK

    slots, pool = m.bi_ssm_state_indices, layer.bi_recurrent_state
    h, d = layer.local_num_heads, layer.head_dim
    xs = (*(x.reshape(1, -1, h, d).contiguous() for x in qkv), g1, beta)
    kw = dict(
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        initial_state=pool,
        lower_bound=layer.gate_lower_bound,
    )

    def run(s, e, index, *, decode=False, offsets=None):
        ins = [x[:, s:e] for x in xs]
        dst = out[:, s:e]
        if decode:
            ins, dst = [x.transpose(0, 1) for x in ins], dst.transpose(0, 1)
        fi.flashinfer_recurrent_kda(
            *ins,
            ssm_state_indices=index,
            cu_seqlens=offsets,
            use_gate_in_kernel=True,
            beta_is_logit=True,
            batch_invariant=True,
            output=dst,
            **kw,
        )

    n = m.num_decode_tokens if m.num_prefills else xs[0].size(1)
    if n:
        run(0, n, slots[:n], decode=True)
        out[:, :n].masked_fill_((slots[:n] < 0)[None, :, None, None], 0)
    if m.num_prefills:
        out[:, n + m.num_prefill_tokens :].zero_()
        with gpu_sync_allowed():
            fresh = [s for _, _, p, s in m.bi_prefills if not p and s >= 0]
            if fresh:
                idx = torch.tensor(fresh, dtype=torch.int32, device=pool.device)
                pool.index_fill_(0, idx.long(), 0)
                reset_pool(pool, idx)
            if all(p % CHUNK == 0 and s >= 0 for _, _, p, s in m.bi_prefills):
                p0, p1 = m.num_decodes, m.num_decodes + m.num_prefills
                cu = m.non_spec_query_start_loc[p0 : p1 + 1] - n
                run(n, n + m.num_prefill_tokens, slots[p0:p1], offsets=cu)
            else:
                for row, (s, e, _, slot) in enumerate(m.bi_prefills, m.num_decodes):
                    if slot < 0:
                        out[:, s:e].zero_()
                        continue
                    idx = slots[row : row + 1]
                    ext = recurrent_kda_batch_invariant_extend(
                        *(x[:, s:e] for x in xs), ssm_state_indices=idx, **kw
                    )
                    out[:, s:e].copy_(ext)
    out.copy_(layer.o_norm(out, g2))
