# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator for the Inkling2 draft: stores the raw target features
(each draft layer mixes them itself) and runs its recurrent Markov head."""

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.sample.batch_shard import all_to_all_vocab_shards
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

logger = init_logger(__name__)


class Inkling2DSparkSpeculator(DSparkSpeculator):  # unref: ignore[unused-class]
    _speculator_name = "Inkling2 DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        config = self.draft_model_config.hf_config
        assert not self.sample_from_anchor
        assert self._draft_topk is None and not self.enable_adaptive_verification
        self.hidden_states = torch.zeros(
            self.max_num_tokens,
            len(config.target_layer_ids) * config.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        # combine_hidden_states is the identity: store features eagerly.
        self._aux_staging = None
        # Read by prepare_context_anchor inside the FULL draft graph.
        self._num_rejected = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.f_rnn = torch.zeros(
            self.max_num_reqs, config.hidden_size, dtype=self.dtype, device=device
        )

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # Draft base logits come from a bf16 GEMM, unlike the target's fp32 head.
        return self.dtype, 0.0

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        model.attach_target(target_model.get_language_model())
        return model

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        assert num_rejected is not None
        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        rows = self.hidden_states[(ends - 1).clamp_min(0).long()]
        self.f_rnn[:num_reqs] = self.model.compute_f_rnn(rows)

    def _try_enable_sharded_sequential_sampling(self) -> None:
        if self.draft_logits is None:
            logger.info(
                "Inkling 2 DSpark greedy drafts keep the replicated sequential "
                "sampling (only probabilistic drafting is batch-sharded)."
            )
            return
        super()._try_enable_sharded_sequential_sampling()
        if self._sharded_sequential_comm is not None:
            # Each rank computes the full-vocab bias of its own requests.
            self.model.model.markov_head.gather_fold()

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_base_logits(hidden).view(num_reqs, n_spec, -1)
        self._run_markov_head(
            base_logits,
            hidden,
            self.f_rnn[:num_reqs],
            self.input_buffers.input_ids[self._anchor_idx[:num_reqs]],
            self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
            self.sample_pos[:num_sample].view(num_reqs, n_spec),
            self.draft_tokens[:num_reqs],
            full_vocab=False,
        )

    def _sample_sequential_sharded(
        self, num_reqs: int, head_hidden: torch.Tensor
    ) -> None:
        """`_sample_sequential` with each TP rank drafting only the requests it
        owns, with the owners and exchanges of
        `DSparkSpeculator._sample_sequential_sharded`: one all-to-all turns
        every request's vocab-shard base logits into full-vocab rows of this
        rank's requests, the Markov head runs on those with the full-vocab
        fold, and one all-gather returns the drafts in batch order. Only
        probabilistic drafting gets here. Batches of fewer than two requests
        per rank keep the replicated loop: each owner reads the whole
        full-vocab fold per step, which costs more than the gathers it saves
        for one or two rows (the draft logits cache is written through its
        row mapping either way)."""
        assert self._sharded_sequential_comm is not None
        assert self.draft_logits is not None
        tp_group = get_tp_group()
        tp_size, tp_rank = tp_group.world_size, tp_group.rank_in_group
        if num_reqs < 2 * tp_size:
            self._sample_sequential(num_reqs, head_hidden)
            return
        n_spec = self.num_speculative_steps
        capacity = cdiv(num_reqs, tp_size)
        # Rank r owns requests r, r + tp_size, ...; padding slots are -1.
        send_reqs = torch.arange(capacity, device=self.device) * tp_size + torch.arange(
            tp_size, device=self.device
        ).unsqueeze(-1)
        send_reqs = torch.where(send_reqs < num_reqs, send_reqs, -1)
        # Padding slots read request 0's rows; their drafts are discarded.
        send_rows = send_reqs.clamp(min=0).unsqueeze(-1) * n_spec + self._step_cols
        send_hidden = head_hidden[self.sample_indices[send_rows.flatten()]]
        num_local_rows = capacity * n_spec
        base_logits = all_to_all_vocab_shards(
            self.model.compute_draft_logits_local(send_hidden),
            [num_local_rows] * tp_size,
            num_local_rows,
        ).view(capacity, n_spec, -1)

        local_reqs, local_rows = send_reqs[tp_rank], send_rows[tp_rank]
        owned = local_reqs.clamp(min=0)
        local_tokens = self.draft_tokens.new_empty(capacity, n_spec)
        self._run_markov_head(
            base_logits,
            send_hidden.view(tp_size, num_local_rows, -1)[tp_rank],
            self.f_rnn[owned],
            self.input_buffers.input_ids[self._anchor_idx[owned]],
            # Padding slots write nothing to the draft logits cache.
            torch.where(
                local_reqs.view(-1, 1) >= 0, self.sample_idx_mapping[local_rows], -1
            ),
            self.sample_pos[local_rows],
            local_tokens,
            full_vocab=True,
        )
        gathered = self._sharded_sequential_comm.all_gather(local_tokens, dim=0)
        req_idxs = torch.arange(num_reqs, device=self.device)
        self.draft_tokens[:num_reqs] = gathered[
            (req_idxs % tp_size) * capacity + req_idxs // tp_size
        ]

    def _run_markov_head(
        self,
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        f_rnn: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        full_vocab: bool,
    ) -> None:
        """The recurrent Markov steps for a block of requests, writing the
        drafts to `out_tokens`. `base_logits` are TP-local vocab shards, or
        full-vocab rows with `full_vocab`."""
        # The ROCm draft model has no full-vocab fold (its loop is never sharded).
        kwargs = {"full_vocab": True} if full_vocab else {}
        context = self.model.model.markov_head.context(hidden, f_rnn)
        state = hidden.new_zeros(f_rnn.shape[0], self.model.config.markov_rank)
        for i in range(self.num_speculative_steps):
            state, bias = self.model.markov_step(state, prev, context[i], **kwargs)
            if self.draft_logits is None:
                prev = self.model.markov_argmax(base_logits[:, i], bias)
            else:
                logits = self.model.markov_logits(base_logits[:, i], bias, **kwargs)
                prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            out_tokens[:, i] = prev
