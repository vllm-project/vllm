# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local dense indexer windows for DeepSeek V4.1 FlashMLA on Hopper."""

import json
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING

import torch

from vllm.config import CUDAGraphMode
from vllm.config.parallel import ParallelGroup
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillMetadata,
    dense_logits_rows,
)

from .specialized_decode.ampere.row_shard import (
    PrefillRowShard,
    prefill_row_sharding_supported,
    reserve_exchange_memory,
)

if TYPE_CHECKING:
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.models.deepseek_v41.attention import DeepseekV4Indexer


def _supports_kv_transfer(transfer: "KVTransferConfig | None") -> bool:
    """Accept only the validated LMCache MP batch-restore configuration."""
    if transfer is None:
        return True
    return (
        transfer.kv_connector == "LMCacheMPConnector"
        and transfer.kv_connector_module_path
        == "lmcache.integration.vllm.lmcache_mp_connector"
        and transfer.kv_role == "kv_both"
        and transfer.kv_load_failure_policy == "fail"
        and not transfer.enable_permute_local_kv
        and not transfer.enable_kv_checksum
        and not transfer.uses_custom_mem_pool()
        and transfer.kv_connector_extra_config.get("lmcache.mp.mp_transfer_mode")
        == "lmcache_driven"
        and not transfer.kv_connector_extra_config.get("lmcache.mp.isolated_ipc", False)
    )


def eligible(meta: DeepseekV32IndexerMetadata, min_rows: int, min_len: int) -> bool:
    """Host-only decision, identical on all ranks."""
    p = meta.prefill
    if (
        p is None
        or meta.num_decodes
        or meta.num_decode_tokens
        or meta.num_prefills != 1
        or meta.num_prefill_tokens < min_rows
        or p.max_prefill_seq_len < min_len
        or getattr(p, "row_shard_sizes", None) is not None
        or p.shardq_split is not None
        or p.shardq_gather_indices is not None
        or len(p.chunks) < 2
    ):
        return False
    first = p.chunks[0]
    # Global planning may use a smaller stride than the physical row limit.
    stride = first.token_end
    cap = dense_logits_rows(first.max_seqlen_k)
    if cap >= 1024 or cdiv(meta.num_prefill_tokens, 8) > cap:
        return False
    if (
        first.skip_kv_gather
        or first.max_seqlen_k < 32768
        or first.token_start != 0
        or not 0 < stride <= cap
    ):
        return False
    cursor = 0
    for c in p.chunks:
        if (
            c.token_start != cursor
            or c.token_end != min(cursor + stride, meta.num_prefill_tokens)
            or c.token_end <= cursor
            or c.pcp_deinterleave_idx is not None
            or c.num_reqs != 1
            or c.req_start != first.req_start
            or c.max_seqlen_k != first.max_seqlen_k
            or c.skip_kv_gather != (cursor > 0)
        ):
            return False
        cursor = c.token_end
    return cursor == meta.num_prefill_tokens


def local_windows(
    p: DeepseekV32IndexerPrefillMetadata, shard: PrefillRowShard
) -> DeepseekV32IndexerPrefillMetadata:
    """Keep the KV gather, resetting the logits budget at this rank's first row."""
    first = p.chunks[0]
    stride = first.token_end
    i, j = shard.start // stride, cdiv(shard.stop, stride)
    active = []
    for c in p.chunks[i:j]:
        rows = shard.narrow(c)
        assert rows is not None
        lo, hi, ks, ke = rows
        active.append(
            replace(
                c,
                token_start=lo,
                token_end=hi,
                cu_seqlen_ks=ks,
                cu_seqlen_ke=ke,
                skip_kv_gather=lo != shard.start,
            )
        )
    # Eligibility guarantees that all rows on the rank fit in one call.
    if len(active) > 1:
        active = [
            replace(
                active[0],
                token_end=shard.stop,
                cu_seqlen_ks=torch.cat([c.cu_seqlen_ks for c in active]),
                cu_seqlen_ke=torch.cat([c.cu_seqlen_ke for c in active]),
            )
        ]
    return replace(p, chunks=active)


def _stable_projection(layer):
    forward = getattr(layer, "humming_forward", None)
    if forward is None or forward.quant_key is not None or layer.bias is not None:
        return None
    from vllm.utils.humming import dtypes

    if forward.layer_config.a_dtype != dtypes.bfloat16:
        return None
    cfg = json.loads(forward.compute_config)
    cfg["use_batch_invariant"] = True
    return replace(forward, compute_config=json.dumps(cfg))


class WindowedPrefill:
    """Single-request, multi-window FP8 prefill. The attention layout stays intact."""

    @classmethod
    def create(cls, indexer: "DeepseekV4Indexer", fused):
        cfg = indexer.vllm_config
        tp = cfg.parallel_config
        attn = cfg.attention_config
        op = indexer.indexer_op
        if not (
            attn.sparse_mla_shard_q is not False
            and attn.sparse_mla_shard_q_mode in (None, "default")
            and tp.for_group(ParallelGroup.ATTENTION).prefill_context_parallel_size
            == tp.tensor_parallel_size
            and tp.for_group(ParallelGroup.Q_PROJ).prefill_context_parallel_size == 1
            and current_platform.is_cuda()
            and current_platform.is_device_capability(90)
            and indexer.compress_ratio == 2
            and not indexer.use_fp4_kv
            and cfg.model_config.dtype == torch.bfloat16
            and cfg.lora_config is None
            and _supports_kv_transfer(cfg.kv_transfer_config)
            and not tp.use_ubatching
            and tp.tensor_parallel_size == 8
            and tp.pipeline_parallel_size == 1
            and tp.data_parallel_size == 1
            and isinstance(op, SparseAttnIndexer)
            and op.candidate_blocks is None
            and op.skip_k_cache_insert
            and op.topk_tokens == 512
            and op.topk_backend == "auto"
            and op.topk_indices_buffer is not None
            and op.topk_indices_buffer.shape[1] == 512
            and prefill_row_sharding_supported(
                cfg, op.dcp_world_size, op.use_pcp, tp.tensor_parallel_size
            )
        ):
            return None
        return cls(indexer, fused)

    def __init__(self, indexer: "DeepseekV4Indexer", fused):
        opts = indexer.vllm_config.attention_config
        self.key = indexer.k_cache.prefix
        self.min_rows = max(1024, opts.sparse_mla_shard_q_min_tokens)
        self.min_len = opts.sparse_mla_shard_q_min_avg_context or 0
        self.q_layer = indexer.wq_b
        self.fused_layer = fused

    @cached_property
    def q(self):
        return _stable_projection(self.q_layer)

    @cached_property
    def fused(self):
        return _stable_projection(self.fused_layer)

    def active(self):
        if not is_forward_context_available():
            return None
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE:
            return None
        table = ctx.attn_metadata
        if not isinstance(table, dict):
            return None
        meta = table.get(self.key)
        if (
            isinstance(meta, DeepseekV32IndexerMetadata)
            and eligible(meta, self.min_rows, self.min_len)
            and self.q is not None
            and self.fused is not None
        ):
            return table, meta
        return None

    def run(self, op, hidden, q, weights) -> bool:
        info = self.active() if hidden.shape[0] >= self.min_rows else None
        if info is None:
            if get_forward_context().attn_metadata is None:
                reserve_exchange_memory(op.topk_indices_buffer, hidden.device)
            return False
        table, meta = info
        tp = get_tp_group()
        n, extra = divmod(meta.num_prefill_tokens, tp.world_size)
        sizes = [n + (rank < extra) for rank in range(tp.world_size)]
        shard = PrefillRowShard(0, sizes, tp.rank_in_group)
        table[self.key] = replace(meta, prefill=local_windows(meta.prefill, shard))
        try:
            op(hidden, q, None, weights)
        finally:
            table[self.key] = meta
        shard.exchange_topk(op.topk_indices_buffer, op.topk_tokens)
        return True


@torch.inference_mode()
def warmup_windowed_projections(model: torch.nn.Module, max_tokens: int) -> None:
    """Exercise the batch-invariant Humming projections skipped by dummy runs."""
    from vllm.models.deepseek_v41.attention import DeepseekV4Indexer

    for module in model.modules():
        if not isinstance(module, DeepseekV4Indexer):
            continue
        windows = module.prefill_windows
        if windows is None or max_tokens < windows.min_rows:
            continue
        if windows.q is None or windows.fused is None:
            continue
        cfg = module.vllm_config
        replay = (
            cfg.model_config.hf_text_config.sliding_window
            if cfg.cache_config.swa_bounded_replay
            else 0
        )
        rows = min(max_tokens, windows.min_rows + replay)
        for layer, op in (
            (windows.fused_layer, windows.fused),
            (windows.q_layer, windows.q),
        ):
            x = torch.zeros(
                rows,
                layer.input_size,
                dtype=torch.bfloat16,
                device=next(layer.parameters()).device,
            )
            op(x, skip_bias_add=True)
