# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 paged sparse attention on SM80 using BF16 tensor cores."""

import torch

from ..common.ops.sparse_indexer_scores import decode_summary_scores
from .flashinfer_sparse import Step5FlashInferSparse


class SM80Sparse(Step5FlashInferSparse):
    def __init__(self, device: torch.device):
        # Do not instantiate FlashInfer, allocate a plan, or import SM90 ops.
        self._topk_backend = "per_row"
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count

    def warmup_prefill_scoring(self, max_regions, topk, paired_heads, device):
        # Prefill uses the same scorer as decode; no FlashInfer schedule.
        return

    def decode_logits(
        self,
        query,
        weights,
        mean,
        table,
        regions,
        slots,
        seq_lens,
        row_groups=1,
        query_len=1,
    ):
        if query.dtype != torch.float8_e4m3fn or query.shape[2:] != (8, 256):
            raise NotImplementedError("SM80 requires 8 padded index heads of width 256")
        return decode_summary_scores(
            query,
            weights,
            mean,
            table,
            slots,
            seq_lens,
            regions,
            num_sms=self._num_sms,
            row_groups=row_groups,
            query_len=query_len,
        )

    def prefill(self, impl, query, cache, meta, output, proxy_q, proxy_k, weights, z):
        n = query.shape[0]
        owners, positions, regions, plan = meta.step5_runtime
        impl.summary_cache.update_prefill(
            proxy_k[:n], z[:n], plan, positions, impl.csa_ring
        )
        # Expand the page table only for the current tile. Each token sees its
        # own causal position, even in mixed chunks from different requests.
        for start in range(0, n, 128):
            s = slice(start, min(n, start + 128))
            table = meta.block_table.index_select(0, owners[s])
            lens = (positions[s] + 1).int()
            slots = meta.slot_mapping[s]
            scores, info = self.decode_logits(
                proxy_q[s],
                weights[s],
                impl.summary_cache.mean,
                table,
                regions,
                slots,
                lens,
            )
            self.select_and_run_decode_attention(
                query[s],
                cache,
                scores,
                info.current,
                impl.sparse_topk,
                table,
                info.positions,
                info.active,
                output[s],
                impl.scale,
                seq_lens=lens,
                topk_lengths=info.topk_lengths,
            )
