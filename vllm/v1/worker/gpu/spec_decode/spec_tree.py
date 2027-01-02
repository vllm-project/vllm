# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.penalties import use_penalty


def verifies_as_chain(params: SamplingParams | None) -> bool:
    """Whether a request's drafts are verified as a chain: structured outputs
    advance their grammar along a chain of drafts."""
    return params is not None and params.structured_outputs is not None


def reads_draft_history(params: SamplingParams | None) -> bool:
    """Whether sampling a request's verify rows reads the drafts each follows
    (`LogitsContext.draft_history`)."""
    return params is not None and (
        use_penalty(params)
        or bool(params.bad_words_token_ids)
        or params.thinking_token_budget is not None
    )


@triton.jit
def _gather_parents_kernel(
    parents_ptr,
    parents_stride,
    out_ptr,
    out_stride,
    pos_ptr,
    idx_mapping_ptr,
    chain_only_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    num_reqs,
    TREE_SIZE: tl.constexpr,
    PADDED_TREE_SIZE: tl.constexpr,
):
    """One program per request of the padded batch: gathers the request's
    parents from its request-state slot (`idx_mapping`) into batch order (row
    `batch_idx` of `out`). Only a verify row whose parent precedes it keeps
    that parent, unless the request is `chain_only`; other rows, and padded
    requests, get the chain parent `row - 1`. For a request with drafts, then
    moves each verify row's position in place from `context + row` to
    `context + depth`.
    """
    batch_idx = tl.program_id(0)
    row_block = tl.arange(0, PADDED_TREE_SIZE)
    real = batch_idx < num_reqs
    num_rows = tl.load(cu_num_logits_ptr + batch_idx + 1, mask=real, other=0) - tl.load(
        cu_num_logits_ptr + batch_idx, mask=real, other=0
    )
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=real, other=0)
    chain_only = tl.load(chain_only_ptr + req_state_idx, mask=real, other=1)
    parents = tl.load(
        parents_ptr + req_state_idx * parents_stride + row_block,
        mask=real & (row_block < TREE_SIZE),
        other=0,
    )
    # Rows past the verify, and any row whose parent does not precede it,
    # are a chain.
    parents = tl.where(
        (chain_only == 0)
        & (row_block > 0)
        & (row_block < num_rows)
        & (parents >= 0)
        & (parents < row_block),
        parents,
        row_block - 1,
    )
    tl.store(
        out_ptr + batch_idx * out_stride + row_block,
        parents,
        mask=row_block < TREE_SIZE,
    )
    if num_rows > 1:
        depth = tl.zeros([PADDED_TREE_SIZE], dtype=tl.int32)
        for i in range(1, TREE_SIZE):
            parent = tl.sum(tl.where(row_block == i, parents, 0))
            parent_depth = tl.sum(tl.where(row_block == parent, depth, 0))
            depth = tl.where(row_block == i, parent_depth + 1, depth)
        token_idx = tl.load(query_start_loc_ptr + batch_idx + 1) - num_rows + row_block
        mask = (row_block > 0) & (row_block < num_rows)
        pos = tl.load(pos_ptr + token_idx, mask=mask)
        tl.store(pos_ptr + token_idx, pos + depth - row_block, mask=mask)


@triton.jit
def _draft_history_kernel(
    out_ptr,
    out_stride,
    parents_ptr,
    parents_stride,
    cu_num_logits_ptr,
    TREE_SIZE: tl.constexpr,
    PADDED_TREE_SIZE: tl.constexpr,
):
    """One program per request: each of its logits rows' draft history (see
    `LogitsContext.draft_history`), from its parents in batch order. Parents
    precede their children, so a row's history is its parent's and itself."""
    batch_idx = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + batch_idx)
    num_rows = tl.load(cu_num_logits_ptr + batch_idx + 1) - start
    rows = tl.arange(0, PADDED_TREE_SIZE)
    parents = tl.load(
        parents_ptr + batch_idx * parents_stride + rows,
        mask=rows < TREE_SIZE,
        other=-1,
    )
    # history[r, 0] is row r's depth, history[r, d] its ancestor at depth d.
    history = tl.zeros([PADDED_TREE_SIZE, PADDED_TREE_SIZE], dtype=tl.int32)
    for i in range(1, TREE_SIZE):
        parent = tl.sum(tl.where(rows == i, parents, 0))
        parent_history = tl.sum(tl.where(rows[:, None] == parent, history, 0), axis=0)
        depth = tl.sum(tl.where(rows == 0, parent_history, 0)) + 1
        row_history = tl.where(
            rows == 0, depth, tl.where(rows == depth, i, parent_history)
        )
        history = tl.where(rows[:, None] == i, row_history[None, :], history)
    tl.store(
        out_ptr + (start + rows[:, None]) * out_stride + rows[None, :],
        history,
        mask=(rows[:, None] < num_rows) & (rows[None, :] < TREE_SIZE),
    )


class SpecTreeInputs:
    """Tree verify inputs of a speculator that drafts trees: each step, its
    per-request parent table (`BaseSpeculator.spec_tree_parents`) gathered
    into batch order, and each verify row's position moved from
    `context + row` to `context + depth`. Slot mappings stay those of a chain,
    so a tree takes the KV slots of a chain with as many rows."""

    def __init__(self, max_num_reqs: int, tree_size: int, device: torch.device):
        chain = torch.arange(-1, tree_size - 1, dtype=torch.int32, device=device)
        self.chain = chain.expand(max_num_reqs, -1).contiguous()
        self.parents = self.chain.clone()
        # Per request-state slot: the request verifies as a chain (see
        # `verifies_as_chain`), so `propose` should draft a chain for it.
        self.chain_only = UvaBackedTensor(max_num_reqs, dtype=torch.bool)
        # Per request-state slot: see `reads_draft_history`.
        self.reads_draft_history = np.zeros(max_num_reqs, dtype=bool)
        self.draft_history = torch.empty(
            max_num_reqs * tree_size, tree_size, dtype=torch.int32, device=device
        )

    def add_request(self, req_index: int, params: SamplingParams | None) -> None:
        self.chain_only.np[req_index] = verifies_as_chain(params)
        self.reads_draft_history[req_index] = reads_draft_history(params)

    def gather_parents(
        self, parents_by_req: torch.Tensor, input_batch: InputBatch, dummy: bool
    ) -> None:
        """Set `input_batch.spec_tree_parents` to `parents_by_req` in batch
        order (chains for dummy batches and steps without drafts), and
        move verify rows to their depth (see `_gather_parents_kernel`). Must
        run after slot mappings are computed from the chain positions."""
        num_reqs_padded = input_batch.num_reqs_after_padding
        # Every step, as speculators may read it to draft chains.
        chain_only = self.chain_only.copy_to_uva()
        if dummy or input_batch.num_draft_tokens == 0:
            input_batch.spec_tree_parents = self.chain[:num_reqs_padded]
            return
        # num_speculative_tokens + 1: the root and its drafts.
        tree_size = self.parents.shape[1]
        _gather_parents_kernel[(num_reqs_padded,)](
            parents_by_req,
            parents_by_req.stride(0),
            self.parents,
            self.parents.stride(0),
            input_batch.positions,
            input_batch.idx_mapping,
            chain_only,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.num_reqs,
            TREE_SIZE=tree_size,
            PADDED_TREE_SIZE=triton.next_power_of_2(tree_size),
            num_warps=1,
        )
        input_batch.spec_tree_parents = self.parents[:num_reqs_padded]

    def get_draft_history(self, input_batch: InputBatch) -> torch.Tensor | None:
        """Each logits row's draft history (`LogitsContext.draft_history`),
        or None when no request reads it."""
        if not np.any(self.reads_draft_history[input_batch.idx_mapping_np]):
            return None
        parents = input_batch.spec_tree_parents
        assert parents is not None
        num_logits = int(input_batch.cu_num_logits_np[input_batch.num_reqs])
        tree_size = self.parents.shape[1]
        _draft_history_kernel[(input_batch.num_reqs,)](
            self.draft_history,
            self.draft_history.stride(0),
            parents,
            parents.stride(0),
            input_batch.cu_num_logits,
            TREE_SIZE=tree_size,
            PADDED_TREE_SIZE=triton.next_power_of_2(tree_size),
            num_warps=1,
        )
        return self.draft_history[:num_logits]
