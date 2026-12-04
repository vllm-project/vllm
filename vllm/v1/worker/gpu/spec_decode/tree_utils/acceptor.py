# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Acceptance of a draft tree by sample-and-match, whatever proposed the tree."""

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
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import (
    TreeState,
    TreeStructure,
    gather_by_index,
)


@triton.jit
def _accept_path_kernel(
    target_tokens_ptr,  # [num_rows] int64, in: token sampled after each row
    tokens_ptr,  # [num_rows] int32, in: the input token of each row
    # [num_reqs + 1] int32, in: first row of each request, then the row count
    cu_num_logits_ptr,
    parent_ptr,  # [num_reqs, N] int32, in: parent of each node, root -1
    depth_ptr,  # [num_reqs, N] int32, in: depth of each node, root 0
    ancestors_ptr,  # [num_reqs, N] int32, in: bit mask of the root path
    ancestor_at_depth_ptr,  # [num_reqs, N, N] int64, in: root path by depth
    sampled_ptr,  # [num_reqs, N] int64, out: the emitted tokens, then -1
    num_sampled_ptr,  # [num_reqs] int32, out: how many tokens are emitted
    accepted_path_ptr,  # [num_reqs, N] int32, out: accepted node by depth
    num_accepted_drafts_ptr,  # [num_reqs] int32, out: accepted draft nodes
    node_tokens_ptr,  # [num_reqs, N] int64, out: the token of each node
    N: tl.constexpr,
):
    """Picks the tokens that a verify step emits for each request and the
    tree nodes they come from: the accepted path.

    The target sampled one token after every row of the step
    (`target_tokens`), and row `i` of a request holds the token of node `i`
    of its tree (`tokens`). A node is accepted iff every node on its root
    path, itself included, holds the token that the target sampled after
    that node's parent; the root always is. The accepted path is the root
    path of the deepest accepted node, the lowest index among equals.

    Per request the kernel writes:

    * `accepted_path`: the accepted node at each depth
      `k <= num_accepted_drafts`, the root first; entry `k` beyond that is
      `k`;
    * `num_accepted_drafts`: the depth of the last accepted node;
    * `sampled`, `num_sampled`: the `num_accepted_drafts + 1` tokens that
      the step emits, i.e. the tokens of the accepted draft nodes and then
      the token that the target sampled after the last accepted node (the
      bonus token);
    * `node_tokens`: a copy of the request's `tokens`, -1 for a node
      without a row.

    The four tables from `parent` to `ancestor_at_depth` are the structure
    of the trees, as `TreeState` holds it.

    Grid `(num_reqs,)`: one program (one instance of the kernel) per
    request. Its vectors have one element per node. A request with fewer
    rows than nodes (a short step) accepts no node without a row.

    Constexpr: `N`, the nodes of a tree.
    """
    # A Triton vector has a power-of-two length: the vector elements (lanes)
    # from N on are padding, which no load, store or reduction below takes.
    LANES: tl.constexpr = triton.next_power_of_2(N)
    req = tl.program_id(0)
    node = tl.arange(0, LANES)
    live = node < N
    # Row i of the request is node i; a short step has fewer rows than nodes.
    first_row = tl.load(cu_num_logits_ptr + req)
    in_step = live & (node < tl.load(cu_num_logits_ptr + req + 1) - first_row)
    target_token = tl.load(target_tokens_ptr + first_row + node, mask=in_step, other=-1)
    token = tl.load(tokens_ptr + first_row + node, mask=in_step, other=-1)
    token = token.to(tl.int64)
    parent = tl.load(parent_ptr + req * N + node, mask=live, other=-1).to(tl.int64)
    depth = tl.load(depth_ptr + req * N + node, mask=live, other=0).to(tl.int64)
    ancestors = tl.load(ancestors_ptr + req * N + node, mask=live, other=0)
    ancestors = ancestors.to(tl.int64)

    # Which nodes are accepted: the rule of the docstring.
    parent_target_token = gather_by_index(target_token, tl.maximum(parent, 0), node)
    matched = ((token == parent_target_token) | (node == 0)) & in_step
    # Bit n of `matched_bits`: node n matched. A node is accepted iff no node
    # of its root-path mask (`ancestors`) is unmatched.
    bit = tl.full([LANES], 1, dtype=tl.int64) << node.to(tl.int64)
    matched_bits = tl.sum(tl.where(matched, bit, 0), axis=0)
    accepted = live & ((ancestors & ~matched_bits) == 0)

    # Stop at the deepest accepted node, the lowest index among equals.
    score = tl.where(accepted, depth, -1)
    best = tl.max(score, axis=0)
    stop = tl.min(tl.where(live & (score == best), node, N), axis=0).to(tl.int64)
    num_accepted_drafts = tl.sum(tl.where(node == stop, depth, 0), axis=0)
    root_path = tl.load(
        ancestor_at_depth_ptr + req * N * N + stop * N + node, mask=live, other=-1
    )
    accepted_path = tl.where(
        node <= num_accepted_drafts, tl.maximum(root_path, 0), node.to(tl.int64)
    )

    # The tokens of the accepted draft nodes, then the bonus token.
    path_token = gather_by_index(token, accepted_path, node)
    next_token = gather_by_index(path_token, tl.minimum(node + 1, N - 1), node)
    bonus = tl.sum(tl.where(node == stop, target_token, 0), axis=0)
    sampled = tl.where(node < num_accepted_drafts, next_token, -1)
    sampled = tl.where(node == num_accepted_drafts, bonus, sampled)

    tl.store(sampled_ptr + req * N + node, sampled, mask=live)
    tl.store(num_sampled_ptr + req, (num_accepted_drafts + 1).to(tl.int32))
    tl.store(accepted_path_ptr + req * N + node, accepted_path.to(tl.int32), mask=live)
    tl.store(num_accepted_drafts_ptr + req, num_accepted_drafts.to(tl.int32))
    tl.store(node_tokens_ptr + req * N + node, token, mask=live)


def accept_path(
    target_tokens: torch.Tensor,
    tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    structure: TreeStructure,
    accepted_path: torch.Tensor,
    num_accepted_drafts: torch.Tensor,
    node_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept, in each request's tree, the path whose tokens are the ones the
    target sampled (`target_tokens`, one after every verify row).

    Writes `accepted_path`, `num_accepted_drafts` and `node_tokens` and returns
    `(sampled, num_sampled)` in the form of `rejection_sample`: the tokens of
    the accepted draft nodes, then the token that the target sampled after
    the last accepted node (the bonus token). One launch, no host sync;
    `_accept_path_kernel` has the rule and the shapes.
    """
    num_reqs = cu_num_logits.shape[0] - 1
    # Nodes per tree, from the structure tables [num_reqs, N].
    num_nodes = structure[0].shape[1]
    sampled = target_tokens.new_empty(num_reqs, num_nodes)
    num_sampled = target_tokens.new_empty(num_reqs, dtype=torch.int32)
    _accept_path_kernel[(num_reqs,)](
        target_tokens,
        tokens,
        cu_num_logits,
        *structure,
        sampled,
        num_sampled,
        accepted_path,
        num_accepted_drafts,
        node_tokens,
        N=num_nodes,
        num_warps=1,
    )
    return sampled, num_sampled


class TreeAcceptor(RejectionSampler):
    """Accepts a draft tree from any proposer by sample-and-match.

    After every verify row the target's next token is sampled with the noise
    of `Sampler`, keyed on the position the row's token has on its own root
    path: the row's target token. The acceptor follows the target's tokens
    from the root: it moves to the child whose token equals the target token
    of the current node and stops when no child matches. The nodes it passed,
    the root first, are the accepted path (if several children hold that
    token, the path that goes deepest; `_accept_path_kernel` has the exact
    rule). The step emits the tokens of the accepted draft nodes and then the
    target token of the last accepted node, the bonus token: the one new
    token after the accepted drafts. Each emitted token is the one plain
    sampling with the same seed produces after the same prefix, whatever the
    drafts were.

    Drafts are matched, never put to the ratio test of `RejectionSampler`,
    also on a step without a tree, whose drafts are matched as a chain.
    Returns no logprobs and no sampling masks.
    """

    def __init__(
        self,
        sampler: Sampler,
        spec_config: SpeculativeConfig,
        device: torch.device,
        tree: TreeState,
    ) -> None:
        """Take the tree state that holds the trees and gets the accepted path."""
        super().__init__(sampler, spec_config, device)
        self.tree = tree
        # Token of each node of the last step, for `tree.on_accept`.
        self.node_tokens = torch.zeros_like(tree.accepted_path, dtype=torch.int64)

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
    ) -> SamplerOutput:
        """Sample the target's token after every verify row and emit the
        tokens of the accepted path; `RejectionSampler` takes a step with
        prefill rows."""
        tree = self.tree
        if input_batch.has_prefill:
            # Placeholder drafts. Such a step is verified as the chain, so its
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
        sample_positions = pos[:1] + depth[0, : logits.shape[0]]
        processed_logits = sampler.apply_sampling_params(
            logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            sample_positions,
            tokens,
            input_batch.expanded_local_pos,
            input_batch.seq_lens_cpu_upper_bound.numpy(),
        )
        target_tokens = gumbel_sample(
            processed_logits,
            input_batch.expanded_idx_mapping,
            sampler.sampling_states.temperature.gpu,
            sampler.sampling_states.seeds.gpu,
            sample_positions,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=sampler.use_fp64_gumbel,
        )
        sampled, num_sampled = accept_path(
            target_tokens,
            tokens,
            input_batch.cu_num_logits,
            structure,
            tree.accepted_path,
            tree.num_accepted_drafts,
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
