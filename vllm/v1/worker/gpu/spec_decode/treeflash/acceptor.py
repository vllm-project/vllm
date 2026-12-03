# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Acceptance of a TreeFlash draft tree by sample-and-match."""

import torch

from vllm.config import SpeculativeConfig
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    gather_draft_sampled,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import (
    TreeState,
    TreeStructure,
    gather_lanes,
)


@triton.jit
def _walk_kernel(
    draws_ptr,  # [num_rows] int64, the target's draw after each row
    tokens_ptr,  # [num_rows], the input token of each row
    cu_num_logits_ptr,  # [num_reqs + 1]
    parent_ptr,  # [num_reqs, N] int32
    depth_ptr,  # [num_reqs, N] int32
    ancestors_ptr,  # [num_reqs, N] int32
    ancestor_at_depth_ptr,  # [num_reqs, N, N] int64
    sampled_ptr,  # [num_reqs, N] int64
    num_sampled_ptr,  # [num_reqs] int32
    path_ptr,  # [num_reqs, N] int32
    count_ptr,  # [num_reqs] int32
    node_tokens_ptr,  # [num_reqs, N] int64
    N: tl.constexpr,
    NODE_LANES: tl.constexpr,  # N rounded up to a power of two
):
    req = tl.program_id(0)
    node = tl.arange(0, NODE_LANES)
    is_node = node < N
    # Row i of the request is node i; a short step has fewer rows than nodes.
    first_row = tl.load(cu_num_logits_ptr + req)
    in_step = is_node & (node < tl.load(cu_num_logits_ptr + req + 1) - first_row)
    draw = tl.load(draws_ptr + first_row + node, mask=in_step, other=-1)
    token = tl.load(tokens_ptr + first_row + node, mask=in_step, other=-1)
    token = token.to(tl.int64)
    bit = tl.full([NODE_LANES], 1, dtype=tl.int64) << node.to(tl.int64)
    # A lane past the last node is never accepted: its root path is itself.
    parent = tl.load(parent_ptr + req * N + node, mask=is_node, other=0).to(tl.int64)
    depth = tl.load(depth_ptr + req * N + node, mask=is_node, other=0).to(tl.int64)
    ancestors = tl.load(ancestors_ptr + req * N + node, mask=is_node, other=0)
    ancestors = tl.where(is_node, ancestors.to(tl.int64), bit)

    # A node is accepted iff every node on its root path, itself included,
    # carries the token that its parent's row drew.
    parent_draw = gather_lanes(draw, tl.maximum(parent, 0), node)
    matched = ((token == parent_draw) | (node == 0)) & in_step
    matched_bits = tl.sum(tl.where(matched, bit, 0), axis=0)
    accepted = (ancestors & ~matched_bits) == 0

    # Stop at the deepest accepted node, the lowest index among equals.
    score = tl.where(accepted, depth, -1)
    best = tl.max(score, axis=0)
    stop = tl.min(tl.where(score == best, node, N), axis=0).to(tl.int64)
    count = tl.sum(tl.where(node == stop, depth, 0), axis=0)
    root_path = tl.load(
        ancestor_at_depth_ptr + req * N * N + stop * N + node, mask=is_node, other=0
    )
    path = tl.where(node <= count, tl.maximum(root_path, 0), node.to(tl.int64))

    # Emit the tokens of the accepted draft nodes, then the draw after the
    # last accepted node.
    path_token = gather_lanes(token, path, node)
    next_token = gather_lanes(path_token, tl.minimum(node + 1, N - 1), node)
    bonus = tl.sum(tl.where(node == stop, draw, 0), axis=0)
    sampled = tl.where(node < count, next_token, -1)
    sampled = tl.where(node == count, bonus, sampled)

    tl.store(sampled_ptr + req * N + node, sampled, mask=is_node)
    tl.store(num_sampled_ptr + req, (count + 1).to(tl.int32))
    tl.store(path_ptr + req * N + node, path.to(tl.int32), mask=is_node)
    tl.store(count_ptr + req, count.to(tl.int32))
    tl.store(node_tokens_ptr + req * N + node, token, mask=is_node)


def walk_tree(
    draws: torch.Tensor,
    tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    structure: TreeStructure,
    path: torch.Tensor,
    count: torch.Tensor,
    node_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Follow the target's draws through each request's tree.

    Writes `path`, `count` and `node_tokens` and returns `(sampled,
    num_sampled)` in the form of `rejection_sample`: the accepted tokens, then
    the draw after the last accepted node. One launch, no host sync.
    """
    num_reqs, num_nodes = cu_num_logits.shape[0] - 1, path.shape[1]
    sampled = draws.new_empty(num_reqs, num_nodes)
    num_sampled = draws.new_empty(num_reqs, dtype=torch.int32)
    _walk_kernel[(num_reqs,)](
        draws,
        tokens,
        cu_num_logits,
        *structure,
        sampled,
        num_sampled,
        path,
        count,
        node_tokens,
        N=num_nodes,
        NODE_LANES=triton.next_power_of_2(num_nodes),
        num_warps=1,
    )
    return sampled, num_sampled


class TreeAcceptor(RejectionSampler):
    """Accepts a draft tree by sample-and-match.

    Every verify row draws the target's next token with the noise of
    `Sampler`, keyed on the position its token has on its own root path. The
    walk moves from the root to the child whose token equals the draw of the
    current node and emits that draw when no child matches: each emitted
    token is the one plain sampling with the same seed produces after the
    same prefix, whatever the drafts were.

    The tree head places its drafts with that noise, so they never go to the
    ratio test of `RejectionSampler`: on a step without a tree they are
    matched as a chain. Returns no logprobs and no sampling masks.
    """

    def __init__(
        self,
        sampler: Sampler,
        spec_config: SpeculativeConfig,
        device: torch.device,
        tree: TreeState,
    ) -> None:
        super().__init__(sampler, spec_config, device)
        self.tree = tree
        # Token of each node of the last walked step, for `tree.on_accept`.
        self.node_tokens = torch.zeros_like(tree.path, dtype=torch.int64)

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
    ) -> SamplerOutput:
        tree = self.tree
        if input_batch.has_prefill:
            # Placeholder drafts. Such a step is staged as the chain, so its
            # caches are in chain order and there is nothing to commit.
            return super().__call__(logits, input_batch, draft_logits)

        sampler = self.sampler
        num_nans = get_num_nans(logits) if sampler.compute_nans else None
        tokens, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            sampler.req_states.prefill_len.gpu,
        )
        structure = tree.structure
        _, depth, _, _ = structure
        # A node's token sits depth(node) positions after the root on its own
        # root path. One request per step: row 0 of the tree buffers.
        key_pos = pos[:1] + depth[0, : logits.shape[0]]
        processed_logits = sampler.apply_sampling_params(
            logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            key_pos,
            tokens,
            input_batch.expanded_local_pos,
            input_batch.seq_lens_cpu_upper_bound.numpy(),
        )
        draws = gumbel_sample(
            processed_logits,
            input_batch.expanded_idx_mapping,
            sampler.sampling_states.temperature.gpu,
            sampler.sampling_states.seeds.gpu,
            key_pos,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=sampler.use_fp64_gumbel,
        )
        sampled, num_sampled = walk_tree(
            draws,
            tokens,
            input_batch.cu_num_logits,
            structure,
            tree.path,
            tree.count,
            self.node_tokens,
        )
        if tree.active:
            tree.commit_pending = True
            if tree.on_accept is not None:
                tree.on_accept(logits, self.node_tokens, sampled)

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
