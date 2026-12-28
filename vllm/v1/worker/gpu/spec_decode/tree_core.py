# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model- and accelerator-agnostic tree speculative decoding core.

Owns pure tree topology contracts, ancestor bitmask generation, placeholder
slot-mapping suppression, and lossless Sample-and-Match tree verification:
  - `TreeSpecConfig`: validated fixed-width tree configuration dataclass.
  - `TreeSpecProposal` / `TreeSpeculator`: protocol seam between tree
    speculators (EAGLE, MTP, DFlash, etc.) and model runners.
  - `SpecTreeInputs`: rewrites verify-row positions to tree depths and stages
    batch-ordered `spec_tree_parents` + packed int64 `spec_tree_ancestor_masks`.
  - `mask_tree_slot_mappings`: preserves real prompt KV slots while masking
    speculative placeholder drafts and tree decode rows to `PAD_SLOT_ID`.
  - `TreeRejectionSampler`: lossless Sample-and-Match tree verifier with
    path-aligned GPU logprobs and per-request NaN diagnostics.
"""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.attention.ops.triton_tree_attention import commit_accepted_tree_kv_batched
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler, compute_sampler_logprobs
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    _iter_request_chunks,
    get_max_chunk_logits,
)

if TYPE_CHECKING:
    from collections.abc import Set

    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.model_states.interface import ModelState, TreeKV


def _get_tree_kv(model_state: ModelState | None) -> TreeKV | None:
    return model_state.tree_kv if model_state is not None else None


# Bounded by the 64-bit ancestor bitmask (root node 0 + up to 62 draft nodes).
MAX_TREE_DRAFTS = 62

__all__ = ["MAX_TREE_DRAFTS"]


def _chain_ancestor_masks(num_rows: int, device: torch.device) -> torch.Tensor:
    """Return int64 causal chain bitmasks `(1 << u) | ((1 << u) - 1)` safely."""
    shifts = torch.arange(num_rows, dtype=torch.int64, device=device)
    bits = torch.ones(num_rows, dtype=torch.int64, device=device) << shifts
    return bits | (bits - 1)


@dataclass(frozen=True)
class TreeSpecConfig:
    """Validated configuration for fixed-width tree speculation."""

    tree_num_drafts: int = 11
    beam_widths: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not (1 <= self.tree_num_drafts <= MAX_TREE_DRAFTS):
            raise ValueError(
                f"Invalid tree_num_drafts={self.tree_num_drafts} "
                f"(expected 1..{MAX_TREE_DRAFTS})"
            )
        if any(int(w) < 1 for w in self.beam_widths):
            raise ValueError(
                f"beam_widths must contain positive ints, got {self.beam_widths}"
            )


@dataclass
class TreeSpecProposal:
    """Model-agnostic output of a tree speculator."""

    draft_tokens: torch.Tensor  # [B, N_tree] int32/int64
    parent_indices: torch.Tensor  # [B, M_tree] int32 (-1 at root, 0 <= par[u] < u)
    node_scores: torch.Tensor | None = None  # [B, N_tree] fp32 monotone survival S(u)
    node_features: torch.Tensor | None = None  # [B, N_tree] fp32 log-odds features
    node_edge_preds: torch.Tensor | None = None  # [B, N_tree] fp32 raw sigmoid preds
    node_cell_ids: torch.Tensor | None = None  # [B, N_tree] int32 (depth, rank) cells


@runtime_checkable
class TreeSpeculator(Protocol):
    """Opt-in protocol implemented by speculators supporting tree proposals."""

    tree_spec_config: TreeSpecConfig | None
    tree_parents_out: torch.Tensor | None


@triton.jit(do_not_specialize=["num_reqs", "is_dummy", "has_prefill_len"])
def _apply_spec_tree_positions_and_masks_kernel(
    positions_ptr,  # [num_tokens] int64 (in-place: overwritten with root_pos + depth)
    out_parents_ptr,  # [num_reqs_padded, M] int32
    out_parents_stride,
    out_masks_ptr,  # [num_reqs_padded, M] int64 (bit v == 1 iff v ancestor of u)
    out_masks_stride,
    parents_by_req_ptr,  # [max_num_reqs, M] int32
    parents_by_req_stride,
    idx_mapping_ptr,  # [num_reqs] int64
    qsl_ptr,  # [num_reqs_padded + 1] int32
    prefill_len_ptr,  # [max_num_reqs] int32
    num_reqs,
    is_dummy,
    has_prefill_len,
    M: tl.constexpr,
    M_P: tl.constexpr,
):
    """Rewrite verify-row positions to tree depths and build int64 ancestor bitmasks."""
    b = tl.program_id(0)
    p_out_base = out_parents_ptr + b * out_parents_stride
    m_out_base = out_masks_ptr + b * out_masks_stride

    emit_chain = (is_dummy != 0) | (b >= num_reqs)
    bos = tl.full((), 0, tl.int32)
    qlen = tl.full((), 0, tl.int32)
    req_slot = tl.full((), 0, tl.int64)
    if not emit_chain:
        bos = tl.load(qsl_ptr + b).to(tl.int32)
        qlen = tl.load(qsl_ptr + b + 1).to(tl.int32) - bos
        emit_chain = (qlen <= 0) | (qlen > M)
    if not emit_chain:
        req_slot = tl.load(idx_mapping_ptr + b).to(tl.int64)
        if has_prefill_len != 0:
            root_pos = tl.load(positions_ptr + bos).to(tl.int64)
            emit_chain = root_pos < tl.load(prefill_len_ptr + req_slot).to(tl.int64)

    if emit_chain:
        u = tl.arange(0, M_P)
        m = u < M
        bit_u = tl.full((M_P,), 1, tl.int64) << u.to(tl.int64)
        tl.store(p_out_base + u, u - 1, mask=m)
        tl.store(m_out_base + u, bit_u | (bit_u - 1), mask=m)
        return

    p_in_base = parents_by_req_ptr + req_slot * parents_by_req_stride
    tl.store(p_out_base, -1)
    tl.store(m_out_base, tl.full((), 1, tl.int64))

    for u in tl.static_range(1, M):
        raw_p = tl.load(p_in_base + u).to(tl.int32)
        p = tl.where((raw_p >= 0) & (raw_p < u), raw_p, u - 1)
        tl.store(p_out_base + u, p)
        u_mask = tl.load(m_out_base + p) | (tl.full((), 1, tl.int64) << u)
        tl.store(m_out_base + u, u_mask)
        if u < qlen:
            p_pos = tl.load(positions_ptr + bos + p).to(tl.int64)
            tl.store(
                positions_ptr + bos + u,
                (p_pos + 1).to(positions_ptr.dtype.element_ty),
            )


@triton.jit
def _mask_tree_slot_mappings_kernel(
    slot_mappings_ptr,  # [num_groups, num_tokens_padded] int64
    sm_stride_g,
    qsl_ptr,  # [num_reqs_padded + 1] int32
    positions_ptr,  # [num_tokens_padded] int64 (pre-rewrite absolute positions)
    idx_mapping_ptr,  # [num_reqs] int64
    prefill_len_ptr,  # [max_num_reqs] int32
    pad_slot_id: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Mask speculative placeholder and tree-decode KV slots to PAD_SLOT_ID.

    For prefilling rows (`root_pos < prefill_len`), keeps only the real prompt
    prefix `[bos, bos + min(qlen, prefill_len - root_pos))` and masks any
    trailing placeholder draft slots. For decode rows (`root_pos >= prefill_len`),
    suppresses all direct KV writes so `commit_accepted_tree_kv` commits the
    accepted path once after verification.
    """
    b = tl.program_id(0)
    g = tl.program_id(1)
    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    if qlen <= 0:
        return

    req_slot = tl.load(idx_mapping_ptr + b).to(tl.int64)
    root_pos = tl.load(positions_ptr + bos).to(tl.int64)
    p_len = tl.load(prefill_len_ptr + req_slot).to(tl.int64)
    keep = tl.where(
        root_pos < p_len,
        tl.minimum(qlen.to(tl.int64), p_len - root_pos),
        tl.full((), 0, tl.int64),
    ).to(tl.int32)
    if keep >= qlen:
        return

    row_base = slot_mappings_ptr + g.to(tl.int64) * sm_stride_g
    for off in range(keep, qlen, BLOCK_T):
        t = off + tl.arange(0, BLOCK_T)
        tl.store(
            row_base + (bos + t).to(tl.int64),
            pad_slot_id,
            mask=t < qlen,
        )


def mask_tree_slot_mappings(
    slot_mappings: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
    num_reqs: int,
) -> None:
    """Suppress direct KV writes for tree decode rows and prefill placeholders."""
    if num_reqs <= 0 or slot_mappings.shape[0] == 0:
        return
    num_groups = slot_mappings.shape[0]
    _mask_tree_slot_mappings_kernel[(num_reqs, num_groups)](
        slot_mappings,
        slot_mappings.stride(0),
        query_start_loc,
        positions,
        idx_mapping,
        prefill_len,
        pad_slot_id=PAD_SLOT_ID,
        BLOCK_T=64,
    )


class SpecTreeInputs:
    """Stages batch-ordered tree parents, ancestor bitmasks, and tree positions."""

    def __init__(
        self,
        max_num_reqs: int,
        num_rows: int,
        device: torch.device,
        target_impls: list[Any] | None = None,
    ):
        assert 1 <= num_rows <= MAX_TREE_DRAFTS + 1
        self.max_num_reqs = max_num_reqs
        self.num_rows = num_rows
        self.device = device
        self._target_impls = list(target_impls) if target_impls is not None else []
        chain = torch.arange(-1, num_rows - 1, dtype=torch.int32, device=device)
        self._chain_row = chain
        self.parents_by_req = chain.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        self.batch_parents = chain.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        chain_masks = _chain_ancestor_masks(num_rows, device)
        self.batch_ancestor_masks = (
            chain_masks.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        )

    def reset_parents(self, parents: torch.Tensor | None = None) -> None:
        """Broadcast `parents` (or linear chain) into `parents_by_req`."""
        row = self._chain_row if parents is None else parents
        self.parents_by_req.copy_(row.unsqueeze(0).expand_as(self.parents_by_req))

    def reset_request(self, req_index: int) -> None:
        """Reset a reused request slot back to linear chain parents."""
        self.parents_by_req[req_index].copy_(self._chain_row)

    def scratch_bytes(
        self,
        max_num_tokens: int,
        dtype: torch.dtype,
        *,
        model_state: ModelState | None = None,
    ) -> int:
        """Exact persistent GPU bytes required for tree KV scratch buffers."""
        if (tree_kv := _get_tree_kv(model_state)) is not None:
            return int(tree_kv.tree_kv_scratch_bytes(max_num_tokens, dtype))
        return sum(
            impl.tree_scratch_bytes(max_num_tokens, dtype)
            for impl in self._target_impls
        )

    def apply(
        self,
        input_batch: InputBatch,
        *,
        prefill_len: torch.Tensor | None = None,
        dummy: bool = False,
    ) -> None:
        num_reqs_padded = input_batch.num_reqs_after_padding
        plen_arg = prefill_len if prefill_len is not None else self._chain_row
        _apply_spec_tree_positions_and_masks_kernel[(num_reqs_padded,)](
            input_batch.positions,
            self.batch_parents,
            self.batch_parents.stride(0),
            self.batch_ancestor_masks,
            self.batch_ancestor_masks.stride(0),
            self.parents_by_req,
            self.parents_by_req.stride(0),
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            plen_arg,
            int(input_batch.num_reqs),
            1 if dummy else 0,
            1 if prefill_len is not None else 0,
            M=self.num_rows,
            M_P=triton.next_power_of_2(self.num_rows),
        )
        input_batch.spec_tree_parents = self.batch_parents[:num_reqs_padded]
        input_batch.spec_tree_ancestor_masks = self.batch_ancestor_masks[
            :num_reqs_padded
        ]

    def prepare_batch(
        self,
        input_batch: InputBatch,
        slot_mappings: torch.Tensor,
        prefill_len: torch.Tensor | None,
        *,
        dummy: bool = False,
    ) -> None:
        """Mask KV writes and stage tree parents/masks/positions for a verify step."""
        if dummy or not input_batch.has_prefill or prefill_len is None:
            slot_mappings.fill_(PAD_SLOT_ID)
        else:
            mask_tree_slot_mappings(
                slot_mappings,
                input_batch.query_start_loc,
                input_batch.positions,
                input_batch.idx_mapping,
                prefill_len,
                input_batch.num_reqs,
            )
        self.apply(input_batch, prefill_len=prefill_len, dummy=dummy)


@triton.jit
def _tree_accept_kernel(
    path_ptr,  # [max_num_reqs, ROWS] int32
    path_stride,
    path_len_ptr,  # [max_num_reqs] int32
    sampled_ptr,  # [num_reqs, ROWS] int64
    sampled_stride,
    row_perm_ptr,  # [num_logits] int64 (valid when EMIT_PERM == 1)
    target_ptr,  # [num_logits] int64
    input_ids_ptr,  # [num_tokens] int32
    positions_ptr,  # [num_tokens] int64
    logits_indices_ptr,  # [num_logits] int64
    cu_num_logits_ptr,  # [num_reqs + 1] int32
    parents_ptr,  # [num_reqs, ROWS] int32
    parents_stride,
    idx_mapping_ptr,  # [num_reqs] int64
    prefill_len_ptr,  # [max_num_reqs] int32
    ROWS: tl.constexpr,
    ROWS_P: tl.constexpr,
    EMIT_PERM: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    start = tl.load(cu_num_logits_ptr + b).to(tl.int64)
    end = tl.load(cu_num_logits_ptr + b + 1).to(tl.int64)
    n = end - start
    r = tl.arange(0, ROWS_P)
    target = tl.load(target_ptr + start).to(tl.int64)
    sampled = tl.where(r == 0, target, tl.full((ROWS_P,), -1, dtype=tl.int64))
    path = r.to(tl.int32)
    cur = 0
    depth = 0
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    root_tok_idx = tl.load(logits_indices_ptr + start).to(tl.int64)
    root_pos = tl.load(positions_ptr + root_tok_idx).to(tl.int64)
    prefill_len = tl.load(prefill_len_ptr + req).to(tl.int64)
    if root_pos >= prefill_len:
        for j in range(1, ROWS):
            if j < n:
                par = tl.load(parents_ptr + b * parents_stride + j).to(tl.int32)
                tok_idx = tl.load(logits_indices_ptr + start + j).to(tl.int64)
                draft = tl.load(input_ids_ptr + tok_idx).to(tl.int64)
                if (par == cur) & (draft == target):
                    cur = j
                    depth += 1
                    target = tl.load(target_ptr + start + j).to(tl.int64)
                    sampled = tl.where(r == depth, target, sampled)
                    path = tl.where(r == depth, j, path)
    path_len = depth + 1
    tl.store(path_len_ptr + b, path_len)
    tl.store(path_ptr + b * path_stride + r, path, mask=r < ROWS)
    tl.store(sampled_ptr + b * sampled_stride + r, sampled, mask=r < ROWS)
    if EMIT_PERM:
        # Map logical emitted slot d -> physical predictor logit row start + path[d].
        # Unused trailing slots in [path_len, n) safely point at the in-bounds root.
        perm_vals = tl.where(r < path_len, start + path.to(tl.int64), start)
        tl.store(row_perm_ptr + start + r, perm_vals, mask=r < n)


class TreeRejectionSampler:
    """Lossless Sample-and-Match tree verifier."""

    def __init__(
        self,
        sampler: Sampler,
        max_num_reqs: int,
        num_rows: int,
        device: torch.device,
        *,
        enable_adaptive_verification: bool = False,
    ):
        self.sampler = sampler
        self.enable_adaptive_verification = bool(enable_adaptive_verification)
        self.path = torch.zeros(
            max_num_reqs, num_rows, dtype=torch.int32, device=device
        )
        self.path_len = torch.ones(max_num_reqs, dtype=torch.int32, device=device)

    def _sample_target(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        logprobs_dims: tuple[int, int] | None,
    ) -> tuple[torch.Tensor, LogprobsTensors | None]:
        pos = input_batch.positions[input_batch.logits_indices]
        input_ids = input_batch.input_ids[input_batch.logits_indices]
        seq_lens_np = input_batch.seq_lens_cpu_upper_bound.numpy()
        max_chunk = get_max_chunk_logits(logits.shape[-1])
        cu_np = input_batch.cu_num_logits_np
        spans = (
            [(0, input_batch.num_reqs, 0, logits.shape[0])]
            if logits.shape[0] <= max_chunk
            else [
                (s, e, int(cu_np[s]), int(cu_np[e]))
                for s, e in _iter_request_chunks(cu_np, max_chunk)
            ]
        )
        sampled_chunks: list[torch.Tensor] = []
        lp_chunks: list[LogprobsTensors] = []
        for start, end, lo, hi in spans:
            chunk_logits = logits[lo:hi]
            chunk_exp_idx = input_batch.expanded_idx_mapping[lo:hi]
            chunk_sampled, chunk_processed = self.sampler.sample(
                chunk_logits,
                chunk_exp_idx,
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                pos[lo:hi],
                input_ids[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                seq_lens_np[start:end],
                return_logprobs=logprobs_dims is not None,
                allow_fused_sampler=False,
            )
            sampled_chunks.append(chunk_sampled)
            if logprobs_dims is not None:
                lp_chunks.append(
                    compute_sampler_logprobs(
                        self.sampler,
                        chunk_logits,
                        chunk_processed,
                        chunk_sampled,
                        chunk_exp_idx,
                        logprobs_dims,
                    )
                )
            del chunk_processed

        target = (
            sampled_chunks[0] if len(sampled_chunks) == 1 else torch.cat(sampled_chunks)
        )
        node_logprobs = LogprobsTensors.cat(lp_chunks) if lp_chunks else None
        return target, node_logprobs

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        parents = input_batch.spec_tree_parents
        assert parents is not None
        num_reqs = input_batch.num_reqs
        num_logits = logits.shape[0]
        num_nans: torch.Tensor | None = None
        if self.sampler.compute_nans:
            cs = F.pad(get_num_nans(logits).cumsum(0, dtype=torch.int64), (1, 0))
            num_nans = torch.diff(cs[input_batch.cu_num_logits]).to(torch.int32)

        logprobs_dims = self.sampler.get_logprobs_dims(input_batch.idx_mapping_np)
        target, node_logprobs = self._sample_target(logits, input_batch, logprobs_dims)

        rows = self.path.shape[1]
        prefill_len_gpu = self.sampler.req_states.prefill_len.gpu
        want_perm = node_logprobs is not None
        row_perm = (
            torch.empty(num_logits, dtype=torch.int64, device=target.device)
            if want_perm
            else target
        )

        sampled = target.new_empty(num_reqs, rows)
        _tree_accept_kernel[(num_reqs,)](
            self.path,
            self.path.stride(0),
            self.path_len,
            sampled,
            sampled.stride(0),
            row_perm,
            target,
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.cu_num_logits,
            parents,
            parents.stride(0),
            input_batch.idx_mapping,
            prefill_len_gpu,
            ROWS=rows,
            ROWS_P=triton.next_power_of_2(rows),
            EMIT_PERM=1 if want_perm else 0,
        )
        input_batch.spec_tree_path = self.path[:num_reqs]
        input_batch.spec_tree_path_len = self.path_len[:num_reqs]
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            self.path_len[:num_reqs].clone(),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len_gpu,
        )

        logprobs_tensors: LogprobsTensors | None = None
        if node_logprobs is not None:
            expanded_logits = num_logits != num_reqs
            cu_list: list[int] | None = None
            cu_tensor: torch.Tensor | None = None
            if expanded_logits:
                if not self.enable_adaptive_verification:
                    cu_list = input_batch.cu_num_logits_np.tolist()
                else:
                    cu_tensor = input_batch.cu_num_logits.clone()
            logprobs_tensors = LogprobsTensors(
                logprob_token_ids=node_logprobs.logprob_token_ids[row_perm],
                logprobs=node_logprobs.logprobs[row_perm],
                selected_token_ranks=node_logprobs.selected_token_ranks[row_perm],
                cu_num_generated_tokens=cu_list,
                cu_num_generated_tokens_tensor=cu_tensor,
            )

        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )


@triton.jit
def _compact_tree_hidden_and_pos_kernel(
    hidden_ptr,  # [num_tokens, H]
    hidden_stride_t,
    positions_ptr,  # [num_tokens] int64
    qsl_ptr,  # [num_reqs + 1] int32
    path_ptr,  # [num_reqs, max_path] int32
    path_stride_r,
    path_len_ptr,  # [num_reqs] int32
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UPDATE_POS: tl.constexpr,
):
    """Gather accepted tree path hidden rows into contiguous [bos..bos+path_len)
    and align positions[bos + d] = root_pos + d for downstream drafters."""
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    acc_len = tl.load(path_len_ptr + b).to(tl.int32)
    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    if acc_len <= 1 or qlen <= 1:
        return

    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    root_pos = tl.load(positions_ptr + bos).to(tl.int64)

    # Path nodes are strictly increasing (0 == path[0] < path[1] < ... < path[L-1]),
    # so writing d = 1..acc_len-1 from src = bos + path[d] >= bos + d is safe in-place.
    for d in range(1, acc_len):
        node_u = tl.load(path_ptr + b * path_stride_r + d).to(tl.int32)
        if node_u != d:
            src_row = (bos + node_u).to(tl.int64)
            dst_row = (bos + d).to(tl.int64)
            val = tl.load(
                hidden_ptr + src_row * hidden_stride_t + h_offs,
                mask=h_mask,
                other=0.0,
            )
            tl.store(
                hidden_ptr + dst_row * hidden_stride_t + h_offs,
                val,
                mask=h_mask,
            )
        if UPDATE_POS and h_blk == 0:
            tl.store(
                positions_ptr + bos + d,
                (root_pos + d).to(positions_ptr.dtype.element_ty),
            )


def compact_accepted_tree_path_states(
    hidden_states: torch.Tensor | None,
    aux_hidden_states: list[torch.Tensor] | None,
    input_batch: InputBatch,
) -> None:
    """Compact accepted tree path hidden states and logical positions in-place.

    Because tree path indices strictly satisfy `path[d] >= d` (depth `d` node
    cannot have topological index `< d`), iterating `d = 1..path_len - 1`
    compacts every accepted row into `[bos, bos + path_len)` without aliasing
    and aligns `positions[bos + d] = root_pos + d` for drafter context KV.
    """
    path = input_batch.spec_tree_path
    path_len = input_batch.spec_tree_path_len
    if path is None or path_len is None:
        return
    num_reqs = input_batch.num_reqs
    if num_reqs <= 0:
        return

    tensors: list[torch.Tensor] = []
    if hidden_states is not None:
        tensors.append(hidden_states)
    if aux_hidden_states:
        tensors.extend(aux_hidden_states)
    if not tensors:
        return

    block_h = 256
    for idx, t in enumerate(tensors):
        h_dim = t.shape[-1]
        grid = (num_reqs, triton.cdiv(h_dim, block_h))
        _compact_tree_hidden_and_pos_kernel[grid](
            t,
            t.stride(0),
            input_batch.positions,
            input_batch.query_start_loc,
            path,
            path.stride(0),
            path_len,
            H=h_dim,
            BLOCK_H=block_h,
            UPDATE_POS=1 if idx == 0 else 0,
        )


def validate_tree_runner_config(vllm_config: VllmConfig) -> None:
    """Fail-closed runner-level checks before model/drafter setup."""
    pc = vllm_config.parallel_config
    pcp_groups = getattr(pc, "prefill_context_parallel_group_sizes", {})
    from vllm.config.parallel import ParallelGroup

    kv_tc = vllm_config.kv_transfer_config
    kv_connector = kv_tc.kv_connector if kv_tc is not None else None
    checks = (
        (not current_platform.is_cuda(), "non-CUDA platforms (CUDA only)"),
        (pc.pipeline_parallel_size > 1, "pipeline parallelism (PP > 1)"),
        (pc.num_ubatches > 1, "dual-batch overlap / microbatching (num_ubatches > 1)"),
        (
            pc.prefill_context_parallel_size > 1
            or pcp_groups.get(ParallelGroup.Q_PROJ, 1) > 1,
            "prefill context parallelism (PCP > 1 or -pcp.q_proj > 1)",
        ),
        (pc.max_dcp_size > 1, "decode context parallelism (DCP > 1)"),
        (
            kv_tc is not None and kv_tc.is_kv_transfer_instance,
            f"KV transfer connectors ({kv_connector!r})",
        ),
        (
            vllm_config.attention_config.use_non_causal,
            "non-causal target attention (attention_config.use_non_causal=True)",
        ),
        (
            vllm_config.model_config.rswa_window is not None,
            f"R-SWA (rswa_window={vllm_config.model_config.rswa_window})",
        ),
        (vllm_config.cache_config.kv_sharing_fast_prefill, "kv_sharing_fast_prefill"),
    )
    for bad, reason in checks:
        if bad:
            raise ValueError(
                f"Speculative tree verification does not support {reason}."
            )


def validate_tree_target_attention_layers(
    vllm_config: VllmConfig,
    dtype: torch.dtype,
    draft_layer_names: AbstractSet[str] = frozenset(),
) -> list[Any]:
    """Validate target attention layers for tree verify and return distinct impls."""
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.attention.backend import AttentionImplBase

    all_layers = get_layers_from_vllm_config(
        vllm_config,
        AttentionLayerBase,  # type: ignore[type-abstract]
    )
    target_layers = {
        name: layer
        for name, layer in all_layers.items()
        if name not in draft_layer_names and not layer.is_draft_layer
    }
    if not target_layers:
        raise ValueError(
            "Speculative tree verification requires at least one target "
            "attention layer."
        )
    distinct_impls: list[Any] = []
    seen_impl_ids: set[int] = set()
    for layer_name, layer in target_layers.items():
        backend = layer.get_attn_backend()
        if not (
            "supports_spec_tree_verify" in backend.__dict__
            and backend.supports_spec_tree_verify
        ):
            raise ValueError(
                f"Target attention layer {layer_name!r} uses backend "
                f"{backend.__name__}, which does not explicitly opt in to "
                "speculative tree verification (on CUDA, use "
                "`FLASH_ATTN` or `TRITON_ATTN`)."
            )
        impl = layer.impl
        variants = impl.get_impl_variants()
        if len(variants) != 1 or variants[0] is not impl:
            raise ValueError(
                f"Target attention layer {layer_name!r} uses composite impl "
                f"{type(impl).__name__}, which is not supported for "
                "speculative tree verification."
            )
        missing = [
            m
            for m in (
                "validate_spec_tree_verify",
                "tree_scratch_bytes",
                "allocate_tree_scratch",
                "commit_accepted_tree_kv",
            )
            if getattr(type(impl), m) is getattr(AttentionImplBase, m)
        ]
        if missing:
            raise ValueError(
                f"Target attention layer {layer_name!r} impl {type(impl).__name__} "
                f"is missing required tree-verify methods: {', '.join(missing)}."
            )
        impl.validate_spec_tree_verify(
            layer,
            dtype,
            is_mm_prefix_lm=bool(vllm_config.model_config.is_mm_prefix_lm),
        )
        if id(impl) in seen_impl_ids:
            raise ValueError(
                f"Target attention layer {layer_name!r} shares mutable "
                f"attention impl {type(impl).__name__} with another layer, "
                "which is not supported for per-layer tree KV scratch."
            )
        seen_impl_ids.add(id(impl))
        distinct_impls.append(impl)
    return distinct_impls


def create_tree_verifier(
    vllm_config: VllmConfig,
    speculator: Any,
    sampler: Sampler,
    model_state: ModelState,
    max_num_reqs: int,
    num_rows: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    batch_sharded: bool,
    has_custom_logits_processors: bool,
    has_custom_sampler: bool,
    draft_layer_names: Set[str] = frozenset(),
) -> tuple[SpecTreeInputs, TreeRejectionSampler] | tuple[None, None]:
    """Validate runtime compatibility and create tree verifier helpers."""
    if not (
        isinstance(speculator, TreeSpeculator)
        and speculator.tree_spec_config is not None
    ):
        return None, None
    model_state_cls = type(model_state)
    checks = (
        (vllm_config.watermark_config is not None, "watermarking"),
        (batch_sharded, "batch-sharded sampling"),
        (has_custom_logits_processors, "custom logits processors"),
        (has_custom_sampler, "custom sampler or rejection sampler"),
        (
            model_state.num_new_sampled_tokens_per_step != 1,
            (
                f"num_new_sampled_tokens_per_step="
                f"{model_state.num_new_sampled_tokens_per_step} (expected 1)"
            ),
        ),
        (
            not (
                "supports_spec_tree_verify" in model_state_cls.__dict__
                and model_state_cls.supports_spec_tree_verify
            ),
            f"ModelState {model_state_cls.__name__}",
        ),
    )
    for bad, reason in checks:
        if bad:
            raise ValueError(
                f"Speculative tree verification does not support {reason}."
            )
    if (tree_kv := model_state.tree_kv) is not None:
        tree_kv.validate_tree_kv(vllm_config, dtype, draft_layer_names)
        target_impls: list[Any] = []
    else:
        target_impls = validate_tree_target_attention_layers(
            vllm_config, dtype, draft_layer_names
        )
    assert vllm_config.speculative_config is not None
    return (
        SpecTreeInputs(max_num_reqs, num_rows, device, target_impls=target_impls),
        TreeRejectionSampler(
            sampler,
            max_num_reqs,
            num_rows,
            device,
            enable_adaptive_verification=(
                vllm_config.speculative_config.enable_adaptive_verification
            ),
        ),
    )


def bind_tree_attention_layers(
    vllm_config: VllmConfig,
    attn_groups: list[list[Any]],
    target_attn_layer_names: set[str] | None,
    max_num_tokens: int,
    dtype: torch.dtype,
    device: torch.device,
    target_impls: list[Any] | None = None,
    draft_layer_names: Set[str] = frozenset(),
    model_state: ModelState | None = None,
) -> list[tuple[int, str, Any, Any]]:
    """Allocate per-layer or model-level tree KV scratch and bind impls."""
    if (tree_kv := _get_tree_kv(model_state)) is not None:
        tree_kv.allocate_tree_kv_scratch(max_num_tokens, dtype, device)
        return []
    distinct_impls = (
        target_impls
        if target_impls is not None
        else validate_tree_target_attention_layers(
            vllm_config, dtype, draft_layer_names
        )
    )
    expected_impl_ids = {id(impl) for impl in distinct_impls}
    static_ctx = vllm_config.compilation_config.static_forward_context
    bound: list[tuple[int, str, Any, Any]] = []
    allocated_impl_ids: set[int] = set()
    for group_idx, groups in enumerate(attn_groups):
        for group in groups:
            names = (
                [n for n in group.layer_names if n in target_attn_layer_names]
                if target_attn_layer_names is not None
                else list(group.layer_names)
            )
            for layer_name in names:
                layer = static_ctx.get(layer_name)
                impl = layer.impl if layer is not None else None
                if impl is None or id(impl) not in expected_impl_ids:
                    raise ValueError(
                        f"Target attention layer {layer_name!r} is missing a "
                        "validated tree-verify attention implementation."
                    )
                if id(impl) not in allocated_impl_ids:
                    impl.allocate_tree_scratch(max_num_tokens, dtype, device)
                    allocated_impl_ids.add(id(impl))
                bound.append((group_idx, layer_name, group, impl))
    if not expected_impl_ids.issubset(allocated_impl_ids):
        raise ValueError(
            "Some registered target attention layers were not bound to "
            "KV-cache attention groups for speculative tree verification."
        )
    return bound


_TREE_KV_COMMIT_PTR_CACHE: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}
_TREE_KV_COMMIT_PTR_CACHE_MAX = 64


def clear_tree_kv_commit_ptr_cache() -> None:
    """Release cached device pointer tables on KV-cache reset or shutdown."""
    _TREE_KV_COMMIT_PTR_CACHE.clear()


def _get_tree_kv_commit_ptr_table(
    tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    """Return cached `[4, L]` int64 device pointer table keyed by data_ptr()."""
    ptrs = (
        tuple(t[0].data_ptr() for t in tensors)
        + tuple(t[1].data_ptr() for t in tensors)
        + tuple(t[2].data_ptr() for t in tensors)
        + tuple(t[3].data_ptr() for t in tensors)
    )
    key = (device, ptrs)
    cached = _TREE_KV_COMMIT_PTR_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_TREE_KV_COMMIT_PTR_CACHE) >= _TREE_KV_COMMIT_PTR_CACHE_MAX:
        _TREE_KV_COMMIT_PTR_CACHE.clear()
    n_layers = len(tensors)
    arr = np.asarray(ptrs, dtype=np.uint64).reshape(4, n_layers).view(np.int64)
    table = async_tensor_h2d(arr, device=device)
    _TREE_KV_COMMIT_PTR_CACHE[key] = table
    return table


def commit_accepted_tree_states(
    tree_attn_layers: list[tuple[int, str, Any, Any]],
    input_batch: InputBatch,
    attn_metadata: dict[str, Any] | None,
    block_tables: tuple[torch.Tensor, ...],
    prefill_len_gpu: torch.Tensor,
    *,
    draft_hidden_states: torch.Tensor | None,
    spec_hidden_states: torch.Tensor | None,
    aux_hidden_states: list[torch.Tensor] | None,
    drafter_consumes_only_aux: bool,
    mask_prefill: bool = True,
    model_state: ModelState | None = None,
) -> torch.Tensor:
    """Commit accepted-path KV to paged cache and compact drafter hidden states."""
    assert input_batch.spec_tree_path is not None
    assert input_batch.spec_tree_path_len is not None
    commit_path_len = input_batch.spec_tree_path_len
    if mask_prefill and input_batch.has_prefill:
        root_pos = input_batch.positions[
            input_batch.query_start_loc[: input_batch.num_reqs]
        ]
        prefill_mask = root_pos < prefill_len_gpu[input_batch.idx_mapping]
        commit_path_len = torch.where(
            prefill_mask, torch.zeros_like(commit_path_len), commit_path_len
        )
    if (tree_kv := _get_tree_kv(model_state)) is not None:
        tree_kv.commit_accepted_tree_kv(
            input_batch, attn_metadata, block_tables, commit_path_len
        )
    else:
        mapped_bts: dict[int, torch.Tensor] = {}
        batched_groups: dict[
            tuple[Any, ...],
            tuple[
                torch.Tensor,
                list[Any],
                list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            ],
        ] = {}
        fallback_layers: list[tuple[Any, torch.Tensor]] = []
        for group_idx, layer_name, group, attn_impl in tree_attn_layers:
            layer_meta = (
                attn_metadata.get(layer_name) if attn_metadata is not None else None
            )
            commit_bt = layer_meta.block_table if layer_meta is not None else None
            if commit_bt is None:
                commit_bt = mapped_bts.get(id(group))
                if commit_bt is None:
                    commit_bt = group.map_to_kernel_block_table(block_tables[group_idx])
                    mapped_bts[id(group)] = commit_bt
            tensors = attn_impl.tree_kv_commit_tensors()
            if tensors is None:
                fallback_layers.append((attn_impl, commit_bt))
                continue
            k_tree, v_tree, key_cache, value_cache = tensors
            if (
                k_tree.dtype != v_tree.dtype
                or key_cache.dtype != value_cache.dtype
                or k_tree.stride(2) != 1
                or v_tree.stride(2) != 1
                or key_cache.stride(3) != 1
                or value_cache.stride(3) != 1
                or k_tree.device.type == "cpu"
            ):
                fallback_layers.append((attn_impl, commit_bt))
                continue
            gkey = (
                id(commit_bt),
                k_tree.device,
                k_tree.dtype,
                key_cache.dtype,
                k_tree.shape[1],
                k_tree.shape[2],
                key_cache.shape[1],
                k_tree.stride(0),
                k_tree.stride(1),
                v_tree.stride(0),
                v_tree.stride(1),
                key_cache.stride(0),
                key_cache.stride(1),
                key_cache.stride(2),
                value_cache.stride(0),
                value_cache.stride(1),
                value_cache.stride(2),
            )
            entry = batched_groups.get(gkey)
            if entry is None:
                batched_groups[gkey] = (commit_bt, [attn_impl], [tensors])
            else:
                entry[1].append(attn_impl)
                entry[2].append(tensors)

        for commit_bt, impls, tensor_list in batched_groups.values():
            if len(impls) == 1:
                fallback_layers.append((impls[0], commit_bt))
                continue
            ref_k, ref_v, ref_kc, ref_vc = tensor_list[0]
            ptr_table = _get_tree_kv_commit_ptr_table(tensor_list, ref_k.device)
            commit_accepted_tree_kv_batched(
                ref_k,
                ref_v,
                ref_kc,
                ref_vc,
                ptr_table,
                commit_bt,
                input_batch.query_start_loc,
                input_batch.seq_lens,
                input_batch.spec_tree_path,
                commit_path_len,
            )

        for attn_impl, commit_bt in fallback_layers:
            attn_impl.commit_accepted_tree_kv(
                commit_bt,
                input_batch.query_start_loc,
                input_batch.seq_lens,
                input_batch.spec_tree_path,
                commit_path_len,
            )
    compact_hidden = (
        None
        if (
            drafter_consumes_only_aux
            and bool(aux_hidden_states)
            and spec_hidden_states is draft_hidden_states
        )
        else (
            spec_hidden_states
            if spec_hidden_states is not None
            else draft_hidden_states
        )
    )
    compact_accepted_tree_path_states(compact_hidden, aux_hidden_states, input_batch)
    return commit_path_len


def build_dummy_branching_parents(num_rows: int, max_depth: int) -> list[int]:
    """Build deterministic branching parents (`0 <= par[u] < u`, `depth <= max`)."""
    parents, depths = [-1], [0]
    for u in range(1, num_rows):
        p = (u - 1) // 2 if max_depth > 1 else 0
        if depths[p] >= max_depth:
            p = 0
        parents.append(p)
        depths.append(depths[p] + 1)
    return parents


def build_dummy_tree_probe_paths(
    q_lens: Sequence[int] | np.ndarray,
    parents_list: Sequence[int],
    num_rows: int,
    max_depth: int,
    variant_offset: int,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Compute valid reachable CPU probe paths (root/mid/deep) for commit timing."""
    num_reqs = len(q_lens)
    max_d = min(max_depth, num_rows - 1)
    chains: list[list[int]] = [[0]]
    for u in range(1, len(parents_list)):
        p = parents_list[u]
        chains.append(chains[p] + [u] if 0 <= p < u else [0, u])
    paths = torch.zeros((num_reqs, num_rows), dtype=torch.int32, device="cpu")
    path_lens = torch.ones(num_reqs, dtype=torch.int32, device="cpu")
    total_committed = 0
    for b, qlen in enumerate(q_lens):
        limit = min(int(qlen), len(chains))
        if limit <= 0:
            path_lens[b] = 0
            continue
        mode = (b + variant_offset) % 3
        if mode == 0 or limit == 1:
            chain = [0]
        else:
            cap = min(max_d, 2) if mode == 1 else max_d
            target_d = min(cap, max(len(chains[u]) - 1 for u in range(limit)))
            chain = next(
                chains[u]
                for u in range(limit - 1, -1, -1)
                if len(chains[u]) - 1 == target_d
            )
        p_len = len(chain)
        path_lens[b] = p_len
        paths[b, :p_len] = torch.tensor(chain, dtype=torch.int32)
        total_committed += p_len
    return total_committed, paths, path_lens
