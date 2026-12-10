# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accept greedy draft trees and transform the verifier's batch rows.

Node 0 is the last sampled token. Each tree has V query rows in depth-first
order, as described in spec_decode/tree.py.

- tree_rope_positions converts flattened KV positions to ctx + depth before
  the target forward and restores them after it, including CUDA graph replays.
- tree_rejection_sample computes the target argmax at each node. Starting at
  the root, it follows the child whose draft token matches its parent's argmax.
  It returns the accepted path and the chain sampler's SamplerOutput. With a
  accepted draft tokens, num_sampled = a + 1 includes the bonus token and
  num_rejected = V - num_sampled.
- gather_accepted_rows puts path[j] in row j for j <= a before the next draft
  step. The drafter can then process the accepted path as a chain.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.tree import (
    DynamicTreeSpec,
    SpecTree,
    TreeTopology,
    verify_scope,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch


class TreeVerifier:
    """Runner-owned target buffers shared by tree verification, sampling and replay."""

    def __init__(self, tree: SpecTree | DynamicTreeSpec, capacity: int, device):
        self.tree = tree
        self.request_topology: TreeTopology | None = None
        self.batch_topology: TreeTopology | None = None
        if isinstance(tree, DynamicTreeSpec):
            v, d = tree.num_nodes, tree.max_depth
            initial = SpecTree.parse(
                [(0,) * k for k in range(1, d + 1)] + [(r,) for r in range(1, v - d)]
            )
            self.request_topology = TreeTopology.empty(
                capacity, v, d, tree.max_children, device
            )
            self.batch_topology = TreeTopology.empty(
                capacity, v, d, tree.max_children, device
            )
            self.request_topology.fill_static(initial)
            self.batch_topology.fill_static(initial)
            self.tensors = {
                "depth": self.batch_topology.depth,
                "children": self.batch_topology.children,
            }
        else:
            self.tensors = tree.tensors(device)
        self.path = torch.zeros(
            (capacity, tree.max_depth + 1), dtype=torch.int32, device=device
        )
        self.last_plus1 = torch.ones(capacity, dtype=torch.int32, device=device)
        self._all_tree_rows = torch.ones_like(self.last_plus1)
        self.rows: torch.Tensor | None = None

    @contextmanager
    def forward(
        self, batch: "InputBatch", model_positions: torch.Tensor | None = None
    ) -> Iterator[None]:
        self.rows = None
        if batch.num_draft_tokens == 0:
            with verify_scope(None):
                yield
            return

        counts = batch.num_draft_tokens_per_req
        assert counts is not None
        if not np.all(counts == self.tree.num_nodes - 1):
            raise RuntimeError(
                "Qwen4Exp tree verification requires a complete tree for each "
                "request in the target batch."
            )

        if self.batch_topology is not None:
            assert self.request_topology is not None
            idx = batch.idx_mapping[: batch.num_reqs]
            for name in ("parent", "depth", "anc", "children"):
                src = getattr(self.request_topology, name)
                dst = getattr(self.batch_topology, name)
                dst[: batch.num_reqs].copy_(src.index_select(0, idx))

        rows = self._all_tree_rows[: batch.num_reqs]
        rope_args = (
            batch.positions,
            batch.query_start_loc,
            rows,
            self.tensors["depth"],
            batch.num_reqs,
            self.tree.num_nodes,
        )
        tree_rope_positions(*rope_args, to_rope=True, model_positions=model_positions)
        try:
            with verify_scope(self.tree, self.batch_topology):
                yield
        finally:
            tree_rope_positions(
                *rope_args, to_rope=False, model_positions=model_positions
            )
        # Only a successful forward can feed the tree sampler and cache commit.
        self.rows = rows


@triton.jit
def _tree_positions_kernel(
    pos_ptr,
    mrope_ptr,
    axis_stride,
    qsl_ptr,
    is_tree_ptr,
    depth_ptr,
    depth_row_stride,
    sign,
    V: tl.constexpr,
    VP: tl.constexpr,
    NUM_AXES: tl.constexpr,
):
    r = tl.program_id(0)
    if tl.load(is_tree_ptr + r) == 0:
        return
    start = tl.load(qsl_ptr + r)
    i = tl.arange(0, VP)
    m = i < V
    d = tl.load(depth_ptr + r * depth_row_stride + i, mask=m, other=0).to(tl.int64)
    p = tl.load(pos_ptr + start + i, mask=m, other=0)
    delta = sign * (d - i.to(tl.int64))
    tl.store(pos_ptr + start + i, p + delta, mask=m)
    for axis in tl.static_range(NUM_AXES):
        offsets = mrope_ptr + axis * axis_stride + start + i
        tl.store(offsets, tl.load(offsets, mask=m, other=0) + delta, mask=m)


def tree_rope_positions(
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    is_tree_req: torch.Tensor,
    depth: torch.Tensor,
    num_reqs: int,
    num_nodes: int,
    to_rope: bool,
    model_positions: torch.Tensor | None = None,
) -> None:
    """Convert flattened KV positions to RoPE positions or back in place.

    In place: flattened -> RoPE positions (to_rope) or back, on the rows of the
    tree-verify requests. `depth` is [V] (one static tree) or [rows, V] (per batch row,
    dynamic trees). With M-RoPE, the model reads separate axis-major storage
    prepared from the flat positions. Each axis preserves its own position offset.
    """
    if num_reqs == 0:
        return
    # The ordinary 1D model input is batch.positions itself.
    axes = (
        model_positions
        if model_positions is not None and model_positions.ndim == 2
        else None
    )
    _tree_positions_kernel[(num_reqs,)](
        positions,
        axes if axes is not None else positions,
        axes.stride(0) if axes is not None else 0,
        query_start_loc,
        is_tree_req,
        depth,
        depth.stride(0) if depth.dim() == 2 else 0,
        1 if to_rope else -1,
        V=num_nodes,
        VP=triton.next_power_of_2(num_nodes),
        NUM_AXES=axes.shape[0] if axes is not None else 0,
    )


@triton.jit
def _tree_accept_kernel(
    draft_ptr,
    target_ptr,
    cu_logits_ptr,
    children_ptr,
    child_row_stride,
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    path_ptr,
    path_stride,
    last_ptr,
    V: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
):
    r = tl.program_id(0)
    start = tl.load(cu_logits_ptr + r)
    n = tl.load(cu_logits_ptr + r + 1) - start
    tl.store(path_ptr + r * path_stride, 0)
    if n != V:
        # A truncated proposal can contain siblings. Only its root predicts
        # a token conditioned entirely on the committed prefix.
        root_token = tl.load(target_ptr + start, mask=n > 0, other=-1)
        tl.store(sampled_ptr + r * sampled_stride, root_token)
        tl.store(num_sampled_ptr + r, tl.minimum(n, 1))
        tl.store(last_ptr + r, 1)
        return
    cur = 0
    alive = 1
    a = 0
    for d in tl.static_range(D):
        tgt = tl.load(target_ptr + start + cur)
        nxt = -1
        for c in tl.static_range(C):
            ch = tl.load(children_ptr + r * child_row_stride + cur * C + c)
            ok = (ch >= 0) & (nxt < 0)
            tok = tl.load(draft_ptr + start + tl.maximum(ch, 0))
            nxt = tl.where(ok & (tok == tgt), ch, nxt)
        take = (alive == 1) & (nxt >= 0)
        tl.store(sampled_ptr + r * sampled_stride + d, tgt, mask=take)
        tl.store(path_ptr + r * path_stride + d + 1, nxt, mask=take)
        cur = tl.where(take, nxt, cur)
        a = tl.where(take, a + 1, a)
        alive = tl.where(take, alive, 0)
    tl.store(sampled_ptr + r * sampled_stride + a, tl.load(target_ptr + start + cur))
    tl.store(num_sampled_ptr + r, a + 1)
    tl.store(last_ptr + r, cur + 1)


def tree_rejection_sample(
    logits: torch.Tensor,
    input_batch,
    tree,
    tree_tensors: dict,
    prefill_len: torch.Tensor,
    path: torch.Tensor,
    last_plus1: torch.Tensor,
) -> SamplerOutput:
    """Return greedy samples and record the accepted tree path.

    Greedy tree acceptance. `path` [>= num_reqs, D + 1] and `last_plus1` [>= num_reqs]
    (int32) receive the accepted node per depth and the last accepted node + 1 (the
    hybrid-state commit index).
    """
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        gather_draft_sampled,
        get_num_sampled_and_rejected,
    )

    num_reqs = input_batch.num_reqs
    draft_sampled, _ = gather_draft_sampled(
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        prefill_len,
    )
    target = logits.argmax(dim=-1)
    sampled = torch.full(
        (num_reqs, tree.num_nodes), -1, dtype=torch.int64, device=logits.device
    )
    num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=logits.device)
    children = tree_tensors[
        "children"
    ]  # [V, C] (static tree) or [rows, V, C] (per batch row, dynamic trees)
    _tree_accept_kernel[(num_reqs,)](
        draft_sampled,
        target,
        input_batch.cu_num_logits,
        children,
        children.stride(0) if children.dim() == 3 else 0,
        sampled,
        sampled.stride(0),
        num_sampled,
        path,
        path.stride(0),
        last_plus1,
        V=tree.num_nodes,
        D=tree.max_depth,
        C=children.shape[-1],
    )
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        prefill_len,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )


@triton.jit
def _gather_rows_kernel(
    x_ptr,
    stride_x,
    tmp_ptr,
    qsl_ptr,
    path_ptr,
    path_stride,
    num_sampled_ptr,
    is_tree_ptr,
    width,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    blk = tl.program_id(1)
    if tl.load(is_tree_ptr + r) == 0:
        return
    start = tl.load(qsl_ptr + r).to(tl.int64)
    a = tl.load(num_sampled_ptr + r) - 1
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    cm = cols < width
    for j in tl.static_range(D + 1):
        if j <= a:
            src = tl.load(path_ptr + r * path_stride + j).to(tl.int64)
            v = tl.load(x_ptr + (start + src) * stride_x + cols, mask=cm)
            tl.store(tmp_ptr + (r * (D + 1) + j) * width + cols, v, mask=cm)
    tl.debug_barrier()
    for j in tl.static_range(D + 1):
        if j <= a:
            v = tl.load(tmp_ptr + (r * (D + 1) + j) * width + cols, mask=cm)
            tl.store(x_ptr + (start + j) * stride_x + cols, v, mask=cm)


def gather_accepted_rows(
    x: torch.Tensor,
    query_start_loc: torch.Tensor,
    path: torch.Tensor,
    num_sampled: torch.Tensor,
    is_tree_req: torch.Tensor,
    num_reqs: int,
    max_depth: int,
) -> None:
    """Move each accepted node to its canonical row in place.

    In place on a 2-D row tensor (or 1-D, e.g. input_ids): row q_start + j <- row
    q_start + path[j], j <= a, for the tree-verify requests (each program reads all of
    its rows into a scratch area before writing).
    """
    if num_reqs == 0:
        return
    x2 = x.view(x.shape[0], -1)
    width = x2.shape[1]
    tmp = torch.empty(
        num_reqs * (max_depth + 1) * width, dtype=x.dtype, device=x.device
    )
    block = min(1024, triton.next_power_of_2(width))
    _gather_rows_kernel[(num_reqs, triton.cdiv(width, block))](
        x2,
        x2.stride(0),
        tmp,
        query_start_loc,
        path,
        path.stride(0),
        num_sampled,
        is_tree_req,
        width,
        D=max_depth,
        BLOCK=block,
    )
