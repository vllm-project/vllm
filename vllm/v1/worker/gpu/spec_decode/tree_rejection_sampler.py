# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    _iter_request_chunks,
    get_max_chunk_logits,
)
from vllm.v1.worker.gpu.spec_decode.spec_tree import SpecTreeInputs


@triton.jit
def _tree_accept_kernel(
    # [max_num_reqs, TREE_SIZE]
    path_ptr,
    path_stride,
    # [num_logits]
    path_rows_ptr,
    # [num_reqs]
    num_sampled_ptr,
    # [num_reqs, TREE_SIZE]
    sampled_ptr,
    sampled_stride,
    # [num_logits]
    target_ptr,
    # [num_tokens]
    input_ids_ptr,
    # [num_tokens]
    positions_ptr,
    # [num_logits]
    logits_indices_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs, TREE_SIZE]
    parents_ptr,
    parents_stride,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    prefill_len_ptr,
    TREE_SIZE: tl.constexpr,
    PADDED_TREE_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + batch_idx)
    num_rows = tl.load(cu_num_logits_ptr + batch_idx + 1) - start
    row_block = tl.arange(0, PADDED_TREE_SIZE)
    valid = row_block < num_rows
    parents = tl.load(
        parents_ptr + batch_idx * parents_stride + row_block, mask=valid, other=-1
    )
    token_idx = tl.load(logits_indices_ptr + start + row_block, mask=valid, other=0)
    drafts = tl.load(input_ids_ptr + token_idx, mask=valid, other=-1).to(tl.int64)
    targets = tl.load(target_ptr + start + row_block, mask=valid, other=-1).to(tl.int64)
    target = tl.sum(tl.where(row_block == 0, targets, 0))
    sampled = tl.where(row_block == 0, target, 0)
    path = row_block
    cur = 0
    depth = 0
    # Draft rows of a step that starts within the prefill are placeholders.
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    root_pos = tl.load(positions_ptr + tl.load(logits_indices_ptr + start))
    found = root_pos >= tl.load(prefill_len_ptr + req_state_idx)
    while found:
        # The first child of the accepted row that drafted the target's sample.
        match = (row_block > 0) & (parents == cur) & (drafts == target)
        child = tl.min(tl.where(match, row_block, PADDED_TREE_SIZE))
        found = child < PADDED_TREE_SIZE
        if found:
            cur = child
            depth += 1
            target = tl.sum(tl.where(row_block == child, targets, 0))
            sampled = tl.where(row_block == depth, target, sampled)
            path = tl.where(row_block == depth, child, path)
    tl.store(num_sampled_ptr + batch_idx, depth + 1)
    tl.store(
        path_ptr + batch_idx * path_stride + row_block, path, mask=row_block < TREE_SIZE
    )
    tl.store(path_rows_ptr + start + row_block, start + path, mask=valid)
    tl.store(
        sampled_ptr + batch_idx * sampled_stride + row_block,
        sampled,
        mask=row_block < TREE_SIZE,
    )


class TreeRejectionSampler(RejectionSampler):
    """Verifies tree drafts (`InputBatch.spec_tree_parents`) by sample and
    match. The target samples every verify row as the sampler would, seeded by
    the row's (depth) position. From the root, the child whose draft is its
    parent's sample is accepted, down to a row with no such child. Every output
    token is then the target's own sample, so this is lossless for any drafts,
    and seeded requests reproduce non-speculative output. Sampling features
    that read the drafts a row follows, like penalties, see its ancestors
    (`SpecTreeInputs.get_draft_history`). Requests that verify as chains
    (`verifies_as_chain`) arrive with chain parents, which `SpecTreeInputs`
    sets whatever the speculator drafted.

    Outputs the accepted path as a chain, and leaves its rows in
    `InputBatch.spec_tree_path` for the speculator. Logprobs are computed at
    every verify row and returned along the path. Draft logits are not used."""

    def __init__(self, sampler: Sampler, spec_tree: SpecTreeInputs):
        self.sampler = sampler
        self.spec_tree = spec_tree
        self.path = torch.zeros_like(spec_tree.parents)

    def _sample_target(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        logprobs_dims: tuple[int, int] | None,
    ) -> tuple[torch.Tensor, LogprobsTensors | None]:
        """Each verify row's sample and, if requested, its logprobs."""
        pos = input_batch.positions[input_batch.logits_indices]
        input_ids = input_batch.input_ids[input_batch.logits_indices]
        cu_num_logits_np = input_batch.cu_num_logits_np
        seq_lens_np = input_batch.seq_lens_cpu_upper_bound.numpy()
        draft_history = self.spec_tree.get_draft_history(input_batch)
        logprobs_mode = self.sampler.logprobs_mode
        chunks = []
        logprobs_chunks = []
        for start, end in _iter_request_chunks(
            cu_num_logits_np, get_max_chunk_logits(logits.shape[-1])
        ):
            lo = int(cu_num_logits_np[start])
            hi = int(cu_num_logits_np[end])
            sampled, processed_logits = self.sampler.sample(
                logits[lo:hi],
                input_batch.expanded_idx_mapping[lo:hi],
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                pos[lo:hi],
                input_ids[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                seq_lens_np[start:end],
                return_logprobs=logprobs_dims is not None,
                draft_history=None if draft_history is None else draft_history[lo:hi],
            )
            chunks.append(sampled)
            if logprobs_dims is not None:
                num_logprobs, max_token_ids = logprobs_dims
                logprobs_chunks.append(
                    compute_topk_scores(
                        processed_logits
                        if logprobs_mode in PROCESSED_LOGPROBS_MODES
                        else logits[lo:hi],
                        num_logprobs,
                        sampled,
                        (cu_num_logits_np[start : end + 1] - lo).tolist(),
                        logprob_token_ids_state=self.sampler.logprob_token_ids_state,
                        expanded_idx_mapping=input_batch.expanded_idx_mapping[lo:hi],
                        max_per_req_token_ids=max_token_ids,
                        logits_mode=logprobs_mode in ("raw_logits", "processed_logits"),
                    )
                )
        target = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        logprobs = None
        if logprobs_chunks:
            logprobs = LogprobsTensors.cat(
                logprobs_chunks, cu_num_generated_tokens=cu_num_logits_np.tolist()
            )
        return target, logprobs

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
        num_drafts: torch.Tensor | None = None,
    ) -> SamplerOutput:
        # Draft early exit needs adaptive verification, which trees refuse.
        assert num_drafts is None
        parents = input_batch.spec_tree_parents
        assert parents is not None
        num_nans = (
            get_num_nans(logits, input_batch.cu_num_logits)
            if self.sampler.compute_nans
            else None
        )
        logprobs_dims = self.sampler.get_logprobs_dims(input_batch.idx_mapping_np)
        target, logprobs = self._sample_target(logits, input_batch, logprobs_dims)

        num_reqs = input_batch.num_reqs
        tree_size = self.path.shape[1]
        sampled = target.new_empty(num_reqs, tree_size)
        num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=target.device)
        path_rows = torch.empty_like(input_batch.logits_indices)
        _tree_accept_kernel[(num_reqs,)](
            self.path,
            self.path.stride(0),
            path_rows,
            num_sampled,
            sampled,
            sampled.stride(0),
            target,
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.cu_num_logits,
            parents,
            parents.stride(0),
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            TREE_SIZE=tree_size,
            PADDED_TREE_SIZE=triton.next_power_of_2(tree_size),
            num_warps=1,
        )
        input_batch.spec_tree_path = self.path[:num_reqs]
        if logprobs is not None:
            # Row i of each request becomes its accepted row at depth i.
            logprobs = logprobs._replace(
                logprob_token_ids=logprobs.logprob_token_ids[path_rows],
                logprobs=logprobs.logprobs[path_rows],
                selected_token_ranks=logprobs.selected_token_ranks[path_rows],
            )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
