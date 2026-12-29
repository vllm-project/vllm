# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for zero-sync compact Markov tree speculation and Dual-Plane Split-KV."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.attention.ops.triton_tree_attention import (
    commit_accepted_tree_kv,
    triton_dual_plane_tree_attention,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    _is_compatible,
)
from vllm.v1.worker.gpu.dp_utils import sync_cudagraph_and_dp_padding
from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
    build_compact_markov_tree,
)
from vllm.v1.worker.gpu.spec_decode.tree_core import (
    MAX_TREE_DRAFTS,
    SpecTreeInputs,
    TreeRejectionSampler,
    compact_accepted_tree_path_states,
    mask_tree_slot_mappings,
)
from vllm.v1.worker.utils import clear_layer_kv_caches

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GPU")


def _ancestor_masks_from_parents(parents: list[int]) -> list[int]:
    masks: list[int] = []
    for u, p in enumerate(parents):
        if u == 0:
            masks.append(1)
        else:
            masks.append(masks[p] | (1 << u))
    return masks


def _depths_from_parents(parents: list[int]) -> list[int]:
    depths: list[int] = []
    for u, p in enumerate(parents):
        depths.append(0 if u == 0 else depths[p] + 1)
    return depths


def _dense_tree_attention_ref(
    q: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    ancestor_masks: torch.Tensor,
    softmax_scale: float,
    softcap: float = 0.0,
    sliding_window: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    """Exact FP32 dense reference for Dual-Plane Split-KV tree attention."""
    num_q_heads = q.shape[1]
    num_kv_heads = k_tree.shape[1]
    gqa = num_q_heads // num_kv_heads
    block_size = key_cache.shape[1]
    max_tree_nodes = ancestor_masks.shape[1]
    win_left = sliding_window[0] if sliding_window is not None else -1

    out = torch.zeros_like(q, dtype=torch.float32)
    num_reqs = seq_lens.shape[0]
    for b in range(num_reqs):
        bos = int(query_start_loc[b].item())
        eos = int(query_start_loc[b + 1].item())
        qlen = eos - bos
        if qlen <= 0:
            continue
        seq_len = int(seq_lens[b].item())
        prefix_len = max(seq_len - qlen, 0)

        # Gather committed paged prefix [prefix_len, num_kv_heads, head_dim].
        if prefix_len > 0:
            pos = torch.arange(prefix_len, device=q.device)
            blk_idx = pos // block_size
            blk_off = pos % block_size
            phys_blk = block_table[b, blk_idx].long()
            k_pre = key_cache[phys_blk, blk_off].float()
            v_pre = value_cache[phys_blk, blk_off].float()
        else:
            k_pre = torch.empty((0, num_kv_heads, q.shape[2]), device=q.device)
            v_pre = torch.empty((0, num_kv_heads, q.shape[2]), device=q.device)

        k_loc = k_tree[bos:eos].float()
        v_loc = v_tree[bos:eos].float()
        k_all = torch.cat([k_pre, k_loc], dim=0)  # [seq_len, H_kv, D]
        v_all = torch.cat([v_pre, v_loc], dim=0)
        k_all = k_all.repeat_interleave(gqa, dim=1)  # [seq_len, H_q, D]
        v_all = v_all.repeat_interleave(gqa, dim=1)

        q_b = q[bos:eos].float()  # [qlen, H_q, D]
        scores = torch.einsum("qhd,khd->hqk", q_b, k_all) * softmax_scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)

        is_tree = qlen <= max_tree_nodes
        local_depths = [
            max(bin(int(ancestor_masks[b, v].item())).count("1") - 1, 0)
            if is_tree
            else v
            for v in range(qlen)
        ]
        mask = torch.zeros((qlen, seq_len), dtype=torch.bool, device=q.device)
        for u in range(qlen):
            q_abs = prefix_len + local_depths[u]
            win_min = max(q_abs - win_left, 0) if win_left >= 0 else 0
            if prefix_len > 0 and win_min < prefix_len:
                mask[u, win_min:prefix_len] = True
            am = int(ancestor_masks[b, u].item()) if is_tree else 0
            for v in range(qlen):
                k_abs = prefix_len + local_depths[v]
                in_window = win_left < 0 or k_abs >= win_min
                if is_tree:
                    if ((am >> v) & 1) and in_window:
                        mask[u, prefix_len + v] = True
                elif v <= u and in_window:
                    mask[u, prefix_len + v] = True

        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[bos:eos] = torch.einsum("hqk,khd->qhd", probs, v_all)
    return out.to(q.dtype)


@requires_cuda
@pytest.mark.parametrize("sliding_window", [(-1, -1), (0, -1), (1, -1), (12, -1)])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_dual_plane_tree_attention_matches_dense_reference(
    sliding_window: tuple[int, int],
    softcap: float,
):
    """Dual-Plane Split-KV kernel matches dense reference across window sizes."""
    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads = 8
    num_kv_heads = 2
    head_dim = 128
    block_size = 16
    max_tree_nodes = 16
    num_blocks = 32

    # 3 requests:
    #   req 0: 12-node branching tree (sibling indices != depth; prefix 27 -> 2 pages)
    #   req 1: 16-node wide-beam tree (prefix 5 -> single partial page)
    #   req 2: 24-token mixed prefill (> max_tree_nodes, > window size, causal fallback)
    parents_0 = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 9]
    parents_1 = [-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    q_lens = [len(parents_0), len(parents_1), 24]
    prefix_lens = [27, 5, 19]
    seq_lens = torch.tensor(
        [p + q for p, q in zip(prefix_lens, q_lens, strict=True)],
        dtype=torch.int32,
        device=device,
    )
    qsl = torch.tensor(
        [0, q_lens[0], q_lens[0] + q_lens[1], sum(q_lens)],
        dtype=torch.int32,
        device=device,
    )
    total_tokens = sum(q_lens)

    ancestor_masks = torch.zeros((3, max_tree_nodes), dtype=torch.int64, device=device)
    ancestor_masks[0, : len(parents_0)] = torch.tensor(
        _ancestor_masks_from_parents(parents_0), dtype=torch.int64, device=device
    )
    ancestor_masks[1, : len(parents_1)] = torch.tensor(
        _ancestor_masks_from_parents(parents_1), dtype=torch.int64, device=device
    )

    q = torch.randn((total_tokens, num_q_heads, head_dim), dtype=dtype, device=device)
    k_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    v_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    key_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    value_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    key_cache_orig = key_cache.clone()
    value_cache_orig = value_cache.clone()

    # Non-contiguous scrambled block table.
    block_table = torch.tensor(
        [
            [7, 2, 15, 11],
            [3, 9, 1, 0],
            [18, 4, 12, 6],
        ],
        dtype=torch.int32,
        device=device,
    )
    scale = head_dim**-0.5
    out = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=max(q_lens),
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=sliding_window,
    )
    ref = _dense_tree_attention_ref(
        q=q,
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(out, ref, atol=2.5e-2, rtol=2.5e-2)
    # Plane 1 paged KV cache must remain 100% untouched during verification.
    assert torch.equal(key_cache, key_cache_orig)
    assert torch.equal(value_cache, value_cache_orig)


@requires_cuda
def test_commit_accepted_tree_kv_cross_page_boundary_and_split_page_group():
    """Deferred path-only commit honors kernel-mapped split-page block tables."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_kv_heads = 2
    head_dim = 64
    manager_block_size = 32
    kernel_block_size = 16
    blocks_per_mgr = manager_block_size // kernel_block_size
    num_mgr_blocks = 10
    num_kernel_blocks = num_mgr_blocks * blocks_per_mgr

    # Manager block table (page size 32) mapped into kernel block table (page size 16):
    #   req 0: mgr blocks [2, 5] -> kernel blocks [4, 5, 10, 11]
    #          prefix_len = 14, qlen = 12, winning path [0, 2, 5, 9, 11] (len 5)
    #          -> logical pos 14, 15 (kernel blk 4) and 16, 17, 18 (kernel blk 5).
    #   req 1: mgr blocks [3, 7] -> kernel blocks [6, 7, 14, 15]
    #          prefix_len = 31, qlen = 6, winning path [0, 1, 3] (len 3)
    #          -> logical pos 31 (kernel blk 7) and 32, 33 (kernel blk 14).
    #   req 2: prefill row with commit_path_len = 0 -> must write NOTHING.
    mgr_block_table = torch.tensor(
        [[2, 5], [3, 7], [1, 4]], dtype=torch.int32, device=device
    )
    offsets = torch.arange(blocks_per_mgr, dtype=torch.int32, device=device)
    kernel_block_table = (
        mgr_block_table.unsqueeze(-1) * blocks_per_mgr + offsets
    ).reshape(3, -1)

    qsl = torch.tensor([0, 12, 18, 24], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([14 + 12, 31 + 6, 6], dtype=torch.int32, device=device)
    k_tree = torch.randn((24, num_kv_heads, head_dim), dtype=dtype, device=device)
    v_tree = torch.randn((24, num_kv_heads, head_dim), dtype=dtype, device=device)
    key_cache = torch.zeros(
        (num_kernel_blocks, kernel_block_size, num_kv_heads, head_dim),
        dtype=dtype,
        device=device,
    )
    value_cache = torch.zeros_like(key_cache)

    accepted_path = torch.tensor(
        [
            [0, 2, 5, 9, 11, 0],
            [0, 1, 3, 0, 0, 0],
            [0, 1, 2, 3, 4, 5],
        ],
        dtype=torch.int32,
        device=device,
    )
    accepted_path_len = torch.tensor([5, 3, 0], dtype=torch.int32, device=device)

    commit_accepted_tree_kv(
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=kernel_block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        accepted_path=accepted_path,
        accepted_path_len=accepted_path_len,
    )

    expected_slots = [
        # req 0 (bos=0): crosses split-page boundary 15 -> 16 inside manager page 2
        (4, 14, 0),
        (4, 15, 2),
        (5, 0, 5),
        (5, 1, 9),
        (5, 2, 11),
        # req 1 (bos=12): crosses manager-page boundary 31 -> 32 (kernel blk 7 -> 14)
        (7, 15, 12 + 0),
        (14, 0, 12 + 1),
        (14, 1, 12 + 3),
    ]
    written = {(blk, off) for blk, off, _ in expected_slots}
    for blk, off, src_tok in expected_slots:
        assert torch.equal(key_cache[blk, off], k_tree[src_tok])
        assert torch.equal(value_cache[blk, off], v_tree[src_tok])

    for blk in range(num_kernel_blocks):
        for off in range(kernel_block_size):
            if (blk, off) not in written:
                assert torch.count_nonzero(key_cache[blk, off]).item() == 0
                assert torch.count_nonzero(value_cache[blk, off]).item() == 0


@pytest.mark.parametrize(
    ("k_blk", "beam_widths", "num_drafts"),
    [
        (2, (3,), 3),
        (5, (3, 3, 2, 2), 11),
        (7, (3, 3, 2, 2, 2, 2), 15),
    ],
)
@pytest.mark.parametrize("mode", ["normal", "ties", "extreme_underflow"])
def test_build_compact_markov_tree_prefix_closure_invariants(
    k_blk: int,
    beam_widths: tuple[int, ...],
    num_drafts: int,
    mode: str,
):
    """Exact prefix closure 0 <= parent[u] < u holds across K_blk and extreme logits."""
    torch.manual_seed(123)
    device = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
    batch = 4
    vocab = 32
    d_model = 8
    embed_w = torch.randn((vocab, d_model), device=device) * 0.1
    bias_w = torch.randn((d_model, vocab), device=device) * 0.1

    def markov_bias(emb: torch.Tensor) -> torch.Tensor:
        return emb @ bias_w

    anchor_ids = torch.randint(0, vocab, (batch,), device=device)
    if mode == "ties":
        base_logits = torch.zeros((batch, k_blk, vocab), device=device)
        bias_w.zero_()
    elif mode == "extreme_underflow":
        base_logits = torch.full((batch, k_blk, vocab), -1.0e30, device=device)
        base_logits[:, :, 0] = 0.0
        base_logits[:, :, 1] = -1.0e30
    else:
        base_logits = torch.randn((batch, k_blk, vocab), device=device)

    d2t = torch.arange(vocab, device=device) + 100
    proposal = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: embed_w[(ids - 100).clamp(0, vocab - 1)],
        markov_bias,
        num_drafts=num_drafts,
        beam_widths=beam_widths,
        d2t_scatter_index=d2t,
    )

    assert proposal.draft_tokens.shape == (batch, num_drafts)
    assert proposal.parent_indices.shape == (batch, num_drafts + 1)
    assert torch.all((proposal.draft_tokens >= 100) & (proposal.draft_tokens < 132))

    parents_cpu = proposal.parent_indices.cpu().tolist()
    for row in parents_cpu:
        assert row[0] == -1
        for u in range(1, num_drafts + 1):
            assert 0 <= row[u] < u, f"Broken topological closure at u={u}: {row}"


def test_build_compact_markov_tree_bf16_extreme_mask_preserves_parents():
    """Finite BF16 extreme negative masks overflowing to -inf in FP32 addition
    must rank strictly below finite parents so grandchildren never reparent to root."""
    device = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
    m_min = torch.finfo(torch.bfloat16).min
    base_logits = torch.tensor(
        [[[0.0, m_min], [m_min, 0.0]]], dtype=torch.bfloat16, device=device
    )
    anchor_ids = torch.zeros((1,), dtype=torch.int64, device=device)
    proposal = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: torch.zeros((ids.shape[0], 4), dtype=torch.bfloat16, device=device),
        lambda emb: torch.zeros((emb.shape[0], 2), dtype=torch.bfloat16, device=device),
        num_drafts=3,
        beam_widths=(2,),
    )
    toks = proposal.draft_tokens[0].cpu().tolist()
    pars = proposal.parent_indices[0].cpu().tolist()
    # FP64-exact selection order is pool IDs [0 (tok 0, par root),
    # 2 (tok 1, par 0), 1 (tok 1, par root)] -> both distinct root children
    # {0, 1} present and zero grandchild reparented to the root.
    assert pars == [-1, 0, 1, 0], f"Unexpected parent remap under BF16 mask: {pars}"
    assert toks == [0, 1, 1], f"Unexpected tokens under BF16 mask: {toks}"
    root_children = [toks[u - 1] for u in range(1, 4) if pars[u] == 0]
    assert sorted(root_children) == [0, 1]


@requires_cuda
def test_spec_tree_inputs_masks_positions_u62_and_empty_row():
    """SpecTreeInputs handles prefill protection, u=62 bitmasks, and qlen=0."""
    device = torch.device("cuda")
    m_rows = MAX_TREE_DRAFTS + 1  # 63 rows -> includes u = 62
    sti = SpecTreeInputs(max_num_reqs=4, num_rows=m_rows, device=device)

    # Slot 0: small branching prefix followed by chain up to u=62.
    tree_par_list = [-1, 0, 0, 1, 2, 2, 3, 5] + list(range(7, m_rows - 1))
    tree_par = torch.tensor(tree_par_list, dtype=torch.int32, device=device)
    sti.parents_by_req[0] = tree_par
    sti.parents_by_req[1] = tree_par

    # Batch:
    #   b=0 -> slot 0, decode (root_pos=20 >= prefill_len=10, qlen=8)
    #   b=1 -> slot 1, short prefill (root_pos=0 < prefill_len=5, qlen=5 <= M)
    #   b=2 -> padded empty row (qlen=0, b >= num_reqs)
    positions = torch.tensor(
        [20, 21, 22, 23, 24, 25, 26, 27, 0, 1, 2, 3, 4],
        dtype=torch.int64,
        device=device,
    )
    qsl = torch.tensor([0, 8, 13, 13], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=device)
    prefill_len = torch.tensor([10, 5, 0, 0], dtype=torch.int32, device=device)
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=3,
        positions=positions,
        query_start_loc=qsl,
        idx_mapping=idx_mapping,
        spec_tree_parents=None,
        spec_tree_ancestor_masks=None,
    )

    sti.apply(batch, prefill_len=prefill_len, dummy=False)
    exp_depths = _depths_from_parents(tree_par_list[:8])
    assert positions[:8].cpu().tolist() == [20 + d for d in exp_depths]
    assert batch.spec_tree_ancestor_masks[0, :8].cpu().tolist() == (
        _ancestor_masks_from_parents(tree_par_list[:8])
    )
    # Short prefill and padded rows must use non-overflowing chain mask at u=62.
    expected_u62_mask = (1 << 62) | ((1 << 62) - 1)
    assert positions[8:13].cpu().tolist() == [0, 1, 2, 3, 4]
    assert int(batch.spec_tree_ancestor_masks[1, 62].item()) == expected_u62_mask
    assert int(batch.spec_tree_ancestor_masks[2, 62].item()) == expected_u62_mask


@requires_cuda
def test_mask_tree_slot_mappings_prompt_extension_placeholders():
    """Prefill extension keeps real prompt slots and masks drafts + decode rows."""
    device = torch.device("cuda")
    # 3 requests in mixed batch:
    #   b=0 (slot 0): 1-token prompt extension (root=9, prefill_len=10) + 3 drafts
    #                 -> keep ONLY bos+0, mask bos+1..bos+3.
    #   b=1 (slot 1): decode row (root=20, prefill_len=10, qlen=4) -> mask ALL 4.
    #   b=2 (slot 2): 3-token prefill (root=2, prefill_len=5, qlen=3) -> keep ALL 3.
    slot_mappings = torch.arange(1, 23, dtype=torch.int64, device=device).view(2, 11)
    qsl = torch.tensor([0, 4, 8, 11], dtype=torch.int32, device=device)
    positions = torch.tensor(
        [9, 10, 11, 12, 20, 21, 22, 23, 2, 3, 4], dtype=torch.int64, device=device
    )
    idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    prefill_len = torch.tensor([10, 10, 5], dtype=torch.int32, device=device)

    mask_tree_slot_mappings(
        slot_mappings, qsl, positions, idx_mapping, prefill_len, num_reqs=3
    )

    sm = slot_mappings.cpu().tolist()
    for g, base in enumerate((1, 12)):
        # b=0: slot 0 kept, slots 1..3 masked
        assert sm[g][0] == base + 0
        assert sm[g][1:4] == [PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID]
        # b=1: all decode slots masked
        assert sm[g][4:8] == [PAD_SLOT_ID] * 4
        # b=2: all real prefill slots kept
        assert sm[g][8:11] == [base + 8, base + 9, base + 10]


@requires_cuda
@pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "raw_logits"])
def test_tree_rejection_sampler_logprobs_nans_and_path_compaction(logprobs_mode: str):
    """TreeRejectionSampler returns path-ordered logprobs, ranks, NaNs, and compacts."""
    device = torch.device("cuda")
    m_rows = 6
    # Tree: 0 -> {1, 2}; 2 -> {3, 4}; 4 -> {5}
    parents = torch.tensor([[-1, 0, 0, 2, 2, 4]], dtype=torch.int32, device=device)
    # Winning path: 0 -> 2 -> 4 -> 5 (predictor rows [0, 2, 4, 5]).
    input_ids = torch.tensor([99, 10, 20, 30, 40, 50], dtype=torch.int32, device=device)
    target_choices = [20, 99, 40, 99, 50, 77]
    vocab = 100
    logits = torch.linspace(-2.0, -1.0, vocab, device=device).repeat(m_rows, 1)
    for row, tok in enumerate(target_choices):
        logits[row, tok] = 10.0 + row
        logits[row, (tok + 1) % vocab] = 5.0 + row
    # Inject a NaN on an unvisited sibling row (row 1) to verify NaN aggregation.
    logits_with_nan = logits.clone()
    logits_with_nan[1, 3] = float("nan")

    class DummySampler:
        compute_nans = True
        logprob_token_ids_state = None
        req_states = SimpleNamespace(
            prefill_len=SimpleNamespace(
                gpu=torch.tensor([5], dtype=torch.int32, device=device)
            )
        )

        def __init__(self, mode: str):
            self.logprobs_mode = mode

        def get_logprobs_dims(self, idx_mapping_np):
            del idx_mapping_np
            return (2, 0)

        def sample(
            self,
            lg,
            *args,
            return_logprobs: bool = False,
            allow_fused_sampler: bool = True,
        ):
            del args, return_logprobs
            assert allow_fused_sampler is False
            safe = torch.nan_to_num(lg, nan=-1e9)
            return safe.argmax(dim=-1).to(torch.int64), lg

    verifier = TreeRejectionSampler(
        sampler=DummySampler(logprobs_mode),
        max_num_reqs=2,
        num_rows=m_rows,
        device=device,
    )
    positions = torch.tensor([5, 6, 6, 7, 7, 8], dtype=torch.int64, device=device)
    cu_np = np.array([0, m_rows], dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=1,
        input_ids=input_ids,
        positions=positions,
        logits_indices=torch.arange(m_rows, dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, m_rows], dtype=torch.int32, device=device),
        cu_num_logits_np=cu_np,
        query_start_loc=torch.tensor([0, m_rows], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([5 + m_rows], dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.tensor([5 + m_rows], dtype=torch.int32),
        idx_mapping=torch.tensor([0], dtype=torch.int64, device=device),
        idx_mapping_np=np.array([0], dtype=np.intp),
        expanded_idx_mapping=torch.zeros(m_rows, dtype=torch.int64, device=device),
        expanded_local_pos=torch.arange(m_rows, dtype=torch.int32, device=device),
        spec_tree_parents=parents,
        spec_tree_path=None,
        spec_tree_path_len=None,
    )

    out = verifier(logits_with_nan, batch)
    assert out.num_sampled.cpu().tolist() == [4]
    assert out.num_rejected.cpu().tolist() == [2]
    assert out.sampled_token_ids[0, :4].cpu().tolist() == [20, 40, 50, 77]
    assert batch.spec_tree_path[0, :4].cpu().tolist() == [0, 2, 4, 5]
    assert batch.spec_tree_path_len.cpu().tolist() == [4]
    # Per-request aggregated NaN count (1 NaN across the request's 6 logit rows).
    assert out.num_nans is not None
    assert out.num_nans.shape == (1,)
    assert out.num_nans.cpu().tolist() == [1]

    # Logprobs must correspond to predictor rows [0, 2, 4, 5] in emitted order.
    assert out.logprobs_tensors is not None
    lp = out.logprobs_tensors
    assert lp.cu_num_generated_tokens == [0, m_rows]
    assert lp.logprob_token_ids[:4, 0].cpu().tolist() == [20, 40, 50, 77]
    assert lp.selected_token_ranks[:4].cpu().tolist() == [1, 1, 1, 1]
    expected_rows = [0, 2, 4, 5]
    expected_ref = (
        logits[expected_rows]
        if logprobs_mode == "raw_logits"
        else torch.log_softmax(logits[expected_rows], dim=-1)
    )
    for d, (_row, tok) in enumerate(zip(expected_rows, [20, 40, 50, 77], strict=True)):
        torch.testing.assert_close(
            lp.logprobs[d, 0].cpu(),
            expected_ref[d, tok].cpu(),
            atol=1e-4,
            rtol=1e-4,
        )
        assert int(lp.logprob_token_ids[d, 1].item()) == tok
        assert int(lp.logprob_token_ids[d, 2].item()) == (tok + 1) % vocab

    # Verify in-place hidden/aux/position compaction along path [0, 2, 4, 5].
    hidden = torch.arange(m_rows * 16, dtype=torch.float32, device=device).view(
        m_rows, 16
    )
    aux = [hidden.clone() * 2.0]
    expected_hidden = hidden[[0, 2, 4, 5]].clone()
    expected_aux = aux[0][[0, 2, 4, 5]].clone()
    compact_accepted_tree_path_states(hidden, aux, batch)
    assert torch.equal(hidden[:4], expected_hidden)
    assert torch.equal(aux[0][:4], expected_aux)
    assert batch.positions[:4].cpu().tolist() == [5, 6, 7, 8]


def test_full_cudagraph_tree_verify_descriptor_and_dp_sync():
    """FULL graphs separate tree_verify modes; DP idle is neutral, conflict eager."""
    ordinary_full = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=12,
        num_reqs=1,
        uniform_token_count=12,
        tree_verify=False,
    )
    tree_full = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=12,
        num_reqs=1,
        uniform_token_count=12,
        tree_verify=True,
    )
    piecewise = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE,
        num_tokens=16,
        num_reqs=None,
        tree_verify=False,
    )

    assert not _is_compatible(ordinary_full, 1, 12, 12, 0, None, 1, tree_verify=True)
    assert not _is_compatible(tree_full, 1, 12, 12, 0, None, 1, tree_verify=False)
    assert _is_compatible(tree_full, 1, 12, 12, 0, None, 1, tree_verify=True)
    assert _is_compatible(ordinary_full, 1, 12, 12, 0, None, 1, tree_verify=False)
    # PIECEWISE executes attention outside the graph so it serves both modes.
    assert _is_compatible(piecewise, 1, 12, 12, 0, None, 1, tree_verify=True)
    assert _is_compatible(piecewise, 1, 12, 12, 0, None, 1, tree_verify=False)

    class StubCGManager:
        cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        enable_tree_verify = True

        def __init__(self):
            self.last_tree_verify = None

        def dispatch(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=0,
            max_query_len=None,
            num_ubatches=1,
            tree_verify=False,
        ):
            self.last_tree_verify = tree_verify
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                uniform_token_count=uniform_token_count,
                max_query_len=max_query_len,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
                tree_verify=tree_verify,
            )

    # Case 1: rank 0 active (tree_verify=True), rank 1 idle (num_tokens=0, neutral)
    # -> both agree on tree_verify=True FULL graph.
    class FakeDPGroup:
        dead_dp_ranks: set[int] = set()

        def __init__(self, cols):
            self.cols = cols

        def cpu_all_reduce_(self, t: torch.Tensor):
            for col_idx, col in enumerate(self.cols):
                t[:, col_idx] = torch.tensor(col, dtype=torch.int32)

    # Case 1: rank 0 active (tree_verify=True), rank 1 idle carrying physical
    # dummy tokens (num_tokens=12, is_dp_idle=True -> neutral vote 0)
    # -> both agree on tree_verify=True FULL graph.
    cg_mgr = StubCGManager()
    dp_group_idle = FakeDPGroup(
        [
            [12, CUDAGraphMode.FULL.value, 12, 12, 0, 1, 0, 2],  # rank 0: tree
            [12, CUDAGraphMode.FULL.value, 12, 12, 0, 1, 0, 0],  # rank 1: idle dummy
        ]
    )
    with (
        patch(
            "vllm.v1.worker.gpu.dp_utils.should_skip_dp_coordination",
            return_value=False,
        ),
        patch("vllm.v1.worker.gpu.dp_utils.get_dp_group", return_value=dp_group_idle),
    ):
        desc, sync = sync_cudagraph_and_dp_padding(
            cg_mgr,
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL, num_tokens=12, num_reqs=1
            ),
            num_tokens=12,
            num_reqs=1,
            uniform_token_count=12,
            dp_size=2,
            dp_rank=1,
            max_query_len=12,
            tree_verify=False,
            is_dp_idle=True,
        )
    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.tree_verify is True
    assert sync is not None and sync.tree_verify is True
    assert cg_mgr.last_tree_verify is True

    # Case 2: rank 0 active (tree=2), rank 1 active (ordinary=1) -> eager.
    dp_group_disagree = FakeDPGroup(
        [
            [12, CUDAGraphMode.FULL.value, 12, 12, 0, 1, 0, 2],
            [1, CUDAGraphMode.FULL.value, 1, 1, 0, 1, 0, 1],
        ]
    )
    with (
        patch(
            "vllm.v1.worker.gpu.dp_utils.should_skip_dp_coordination",
            return_value=False,
        ),
        patch(
            "vllm.v1.worker.gpu.dp_utils.get_dp_group", return_value=dp_group_disagree
        ),
    ):
        desc, sync = sync_cudagraph_and_dp_padding(
            cg_mgr,
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1
            ),
            num_tokens=1,
            num_reqs=1,
            uniform_token_count=1,
            dp_size=2,
            dp_rank=1,
            max_query_len=1,
            tree_verify=False,
        )
    assert desc.cg_mode == CUDAGraphMode.NONE
    assert desc.tree_verify is False
    assert sync is not None and sync.eager is True and sync.tree_verify is None


def test_tree_sampling_params_admission_guards():
    """Path-dependent request options are rejected at admission; row-local ones pass."""
    tree_spec = SimpleNamespace(tree_num_drafts=11, dspark_tree_num_drafts=11)

    # Row-local options + logprobs must pass.
    valid = SamplingParams(
        temperature=0.8,
        top_k=20,
        top_p=0.95,
        min_p=0.05,
        logit_bias={5: 0.5},
        allowed_token_ids=[1, 2, 3],
        min_tokens=4,
        logprobs=3,
    )
    valid.validate_tree_spec_decode(tree_spec)

    # Disabled tree spec allows all options.
    SamplingParams(presence_penalty=0.5, bad_words=["foo"]).validate_tree_spec_decode(
        SimpleNamespace(tree_num_drafts=None, dspark_tree_num_drafts=None)
    )

    for kwargs, expected_param in [
        ({"presence_penalty": 0.2}, "presence_penalty"),
        ({"frequency_penalty": 0.2}, "frequency_penalty"),
        ({"repetition_penalty": 1.1}, "repetition_penalty"),
        ({"bad_words": ["ban"]}, "bad_words"),
        ({"thinking_token_budget": 0}, "thinking_token_budget"),
        (
            {"structured_outputs": StructuredOutputsParams(json={"type": "object"})},
            "structured_outputs",
        ),
        ({"trace_decode_token_ids": [1, 2]}, "trace_decode_token_ids"),
    ]:
        sp = SamplingParams(**kwargs)
        with pytest.raises(VLLMValidationError) as exc_info:
            sp.validate_tree_spec_decode(tree_spec)
        assert exc_info.value.parameter == expected_param

    # Pretokenized _bad_words_token_ids must also be rejected.
    sp_pretok = SamplingParams()
    sp_pretok._bad_words_token_ids = [[42, 43]]
    with pytest.raises(VLLMValidationError) as exc_info:
        sp_pretok.validate_tree_spec_decode(tree_spec)
    assert exc_info.value.parameter == "bad_words"


def test_dspark_tree_fail_closed_validation(monkeypatch):
    """DSparkSpeculatorConfig validates tree config ownership, layout, and caps."""
    from vllm.config.parallel import ParallelGroup
    from vllm.v1.worker.gpu.spec_decode.dspark import config as dspark_cfg_mod
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    monkeypatch.setattr(dspark_cfg_mod.current_platform, "is_cuda", lambda: True)

    def _make_spec(**overrides):
        hf_cfg = overrides.pop(
            "hf_config", SimpleNamespace(block_size=7, vocab_size=151936)
        )
        base = dict(
            num_speculative_tokens=11,
            dspark_draft_topk=None,
            quantization=None,
            draft_lm_head_quantization=None,
            target_lm_head_quantization=None,
            dspark_tree_num_drafts=11,
            dspark_tree_beam_widths=(3, 3, 2, 2, 2, 2),
            enable_adaptive_verification=False,
            use_confidence_head=None,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
            target_parallel_config=SimpleNamespace(
                max_dcp_size=1,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
                prefill_context_parallel_group_sizes={},
                tensor_parallel_size=1,
                enable_elastic_ep=False,
            ),
            target_model_config=SimpleNamespace(
                architectures=["Qwen3ForCausalLM"],
                hf_config=SimpleNamespace(model_type="qwen3"),
            ),
            draft_model_config=SimpleNamespace(
                architectures=["Qwen3DSparkModel"],
                hf_config=hf_cfg,
            ),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # Valid anchor-first config passes.
    DSparkSpeculatorConfig.apply_options(_make_spec())

    # Fill-in (Speculators format): block_size=7 predicts K=6 -> 5 beam widths.
    fill_in_spec = _make_spec(
        dspark_tree_beam_widths=(3, 3, 2, 2, 2),
        hf_config=SimpleNamespace(
            block_size=7, sample_from_anchor=False, vocab_size=151936
        ),
    )
    q_toks, k_pred, widths = DSparkSpeculatorConfig.resolve_tree_layout(fill_in_spec)
    assert (q_toks, k_pred, widths) == (7, 6, (3, 3, 2, 2, 2))
    DSparkSpeculatorConfig.apply_options(fill_in_spec)

    # Beam widths without tree mode rejected.
    with pytest.raises(ValueError, match="dspark_tree_beam_widths"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(dspark_tree_num_drafts=None, dspark_tree_beam_widths=(3, 2))
        )

    # Adaptive verification rejected in PR-2.
    with pytest.raises(ValueError, match="enable_adaptive_verification"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(enable_adaptive_verification=True)
        )

    # HF default dspark_draft_topk rejected even when CLI option is None.
    with pytest.raises(ValueError, match="dspark_draft_topk"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(
                hf_config=SimpleNamespace(
                    block_size=7, vocab_size=151936, dspark_draft_topk=16
                )
            )
        )

    # Probabilistic drafting & non-standard rejection method rejected.
    with pytest.raises(ValueError, match="probabilistic"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(draft_sample_method="probabilistic")
        )
    with pytest.raises(ValueError, match="rejection_sample_method"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(rejection_sample_method="block")
        )

    # Exceeding pool size or invalid beam width rejected.
    with pytest.raises(ValueError, match="dspark_tree_num_drafts"):
        DSparkSpeculatorConfig.apply_options(_make_spec(dspark_tree_num_drafts=60))
    with pytest.raises(ValueError, match="dspark_tree_beam_widths\\[0\\]"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(dspark_tree_beam_widths=(6, 3, 2, 2, 2, 2))
        )

    # Effective DCP, per-group Q_PROJ PCP, and non-CUDA platforms fail closed.
    with pytest.raises(ValueError, match="DCP"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(
                target_parallel_config=SimpleNamespace(
                    max_dcp_size=2,
                    decode_context_parallel_size=1,
                    prefill_context_parallel_size=1,
                    prefill_context_parallel_group_sizes={},
                    tensor_parallel_size=1,
                    enable_elastic_ep=False,
                )
            )
        )
    with pytest.raises(ValueError, match="PCP"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(
                target_parallel_config=SimpleNamespace(
                    max_dcp_size=1,
                    decode_context_parallel_size=1,
                    prefill_context_parallel_size=1,
                    prefill_context_parallel_group_sizes={ParallelGroup.Q_PROJ: 2},
                    tensor_parallel_size=2,
                    enable_elastic_ep=False,
                )
            )
        )
    monkeypatch.setattr(dspark_cfg_mod.current_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="non-CUDA"):
        DSparkSpeculatorConfig.apply_options(_make_spec())


def test_triton_tree_scratch_accounting_validation_and_teardown():
    """TritonAttentionImpl validates capabilities, scratch bytes, and teardown."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    impl = TritonAttentionImpl(
        num_heads=8,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=AttentionType.DECODER,
    )
    layer = SimpleNamespace(
        kv_cache=[],
        impl=impl,
        kv_sharing_target_layer_name=None,
        use_mm_prefix=True,  # Default on plain Attention layers (e.g. Qwen3-8B).
    )
    # Plain Qwen3-8B: use_mm_prefix=True with is_mm_prefix_lm=False must PASS.
    impl.validate_spec_tree_verify(layer, torch.bfloat16, is_mm_prefix_lm=False)
    # Opted-out layer on an MM-prefix LM must also PASS.
    impl.validate_spec_tree_verify(
        SimpleNamespace(kv_sharing_target_layer_name=None, use_mm_prefix=False),
        torch.bfloat16,
        is_mm_prefix_lm=True,
    )
    assert impl.tree_scratch_bytes(512, torch.bfloat16) == 2 * 512 * 2 * 128 * 2

    # Unbound commit must raise rather than silently return.
    with pytest.raises(RuntimeError, match="uninitialized"):
        impl.commit_accepted_tree_kv(
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros((1, 2), dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
        )

    # Teardown via clear_layer_kv_caches detaches scratch and cache views.
    impl.allocate_tree_scratch(64, torch.bfloat16, torch.device("cpu"))
    impl._tree_key_cache_ref = torch.empty(1)
    impl._tree_value_cache_ref = torch.empty(1)
    assert impl._tree_k_scratch is not None and impl._tree_v_scratch is not None
    clear_layer_kv_caches([layer])
    assert impl._tree_k_scratch is None
    assert impl._tree_v_scratch is None
    assert impl._tree_key_cache_ref is None
    assert impl._tree_value_cache_ref is None

    # Capability rejections: KV sharing and active MM prefix (is_mm_prefix_lm=True).
    with pytest.raises(ValueError, match="KV-sharing"):
        impl.validate_spec_tree_verify(
            SimpleNamespace(
                kv_sharing_target_layer_name="layer.0", use_mm_prefix=False
            ),
            torch.bfloat16,
        )
    with pytest.raises(ValueError, match="use_mm_prefix"):
        impl.validate_spec_tree_verify(
            SimpleNamespace(kv_sharing_target_layer_name=None, use_mm_prefix=True),
            torch.bfloat16,
            is_mm_prefix_lm=True,
        )


def test_topk_log_probs_cancellation_free_bf16_and_literal_full_cg_dispatch():
    """_topk_log_probs preserves BF16 [32, 18] mass; literal FULL dispatches tree."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import _topk_log_probs

    # 1. Exact excluded-max FP32 centering avoids cancellation on BF16 [32, 18].
    logits = torch.tensor([[32.0, 18.0], [32.0, 32.0]], dtype=torch.bfloat16)
    topv, topi = _topk_log_probs(logits, k=2)
    assert topi[0].tolist() == [0, 1]
    assert topv[0, 0].item() == pytest.approx(-8.3152837e-7, rel=1e-4)
    assert topv[0, 1].item() == pytest.approx(-14.000001, rel=1e-5)
    assert topv[1, 0].item() == pytest.approx(-0.6931472, rel=1e-5)
    assert topv[1, 1].item() == pytest.approx(-0.6931472, rel=1e-5)

    # 2. Real ModelCudaGraphManager in literal CUDAGraphMode.FULL plans and
    #    dispatches separate ordinary and tree_verify descriptors (descriptor
    #    dispatch check; real CUDA graph capture/replay runs in E2E).
    from vllm.v1.worker.gpu import cudagraph_utils as cg_mod

    vllm_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            prefill_cudagraph_capture_token_sizes=[16, 32, 256],
            decode_cudagraph_capture_request_sizes=[1, 2],
            cudagraph_capture_sizes=[16, 32, 256],
            use_cudagraph=True,
        ),
        model_config=SimpleNamespace(max_model_len=2048),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=256),
        lora_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            enable_dbo=False,
            num_ubatches=1,
            data_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(dspark_tree_num_drafts=11),
    )
    orig_get_pp = cg_mod.get_pp_group
    orig_is_brk = cg_mod.is_breakable_cudagraph_enabled
    orig_pool = cg_mod.current_platform.get_global_graph_pool
    try:
        cg_mod.get_pp_group = lambda: SimpleNamespace(
            is_first_rank=True, is_last_rank=True
        )
        cg_mod.is_breakable_cudagraph_enabled = lambda _cfg: False
        cg_mod.current_platform.get_global_graph_pool = lambda: None
        mgr = ModelCudaGraphManager(
            vllm_cfg,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL,
            decode_query_lens={12: 8},
            enable_tree_verify=True,
        )
    finally:
        cg_mod.get_pp_group = orig_get_pp
        cg_mod.is_breakable_cudagraph_enabled = orig_is_brk
        cg_mod.current_platform.get_global_graph_pool = orig_pool

    mgr._graphs_captured = True
    full_descs = mgr._capture_descs[CUDAGraphMode.FULL]
    tree_descs = [d for d in full_descs if d.tree_verify]
    assert tree_descs
    assert any(not d.tree_verify for d in full_descs)
    # Literal FULL skips unreachable tree sizes (> max_num_reqs * decode_query_len)
    # and bounds captured max_query_len to decode_query_len.
    assert all(d.num_tokens <= 8 * 12 for d in tree_descs)
    assert all(d.max_query_len == min(d.num_tokens, 12) for d in tree_descs)
    tree_hit = mgr.dispatch(
        1,
        12,
        uniform_token_count=12,
        num_active_loras=0,
        max_query_len=12,
        tree_verify=True,
    )
    mixed_prefill_miss = mgr.dispatch(
        1,
        12,
        uniform_token_count=None,
        num_active_loras=0,
        max_query_len=None,
        tree_verify=True,
    )
    ord_hit = mgr.dispatch(
        1,
        12,
        uniform_token_count=12,
        num_active_loras=0,
        max_query_len=12,
        tree_verify=False,
    )
    assert tree_hit.cg_mode == CUDAGraphMode.FULL and tree_hit.tree_verify is True
    assert mixed_prefill_miss.cg_mode == CUDAGraphMode.NONE
    assert ord_hit.cg_mode == CUDAGraphMode.FULL and ord_hit.tree_verify is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("use_swa_and_softcap", [False, True])
def test_dual_plane_tree_attention_split_kv_and_large_head_dim(
    head_dim: int,
    use_swa_and_softcap: bool,
):
    """3D Split-KV and large head_dim=256 match exact dense reference."""
    from vllm.v1.attention.ops.triton_tree_attention import (
        triton_dual_plane_tree_attention,
    )

    torch.manual_seed(17 + head_dim + int(use_swa_and_softcap))
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads, num_kv_heads = 8, 2
    block_size = 16
    num_reqs_active = 2
    num_reqs_padded = 8
    q_lens = [12, 8]
    prefixes = [300, 520]
    total_tokens = sum(q_lens)
    num_segments = 8

    parents_rows = [
        [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7],
        [-1, 0, 0, 1, 2, 2, 3, 4],
    ]
    max_qlen = max(q_lens)
    anc_masks = torch.zeros(
        (num_reqs_padded, max_qlen), dtype=torch.int64, device=device
    )
    for b, pars in enumerate(parents_rows):
        for u, p in enumerate(pars):
            mask = 1 << u
            if p >= 0:
                mask |= int(anc_masks[b, p].item())
            anc_masks[b, u] = mask

    max_blocks = max((p + block_size - 1) // block_size for p in prefixes) + 2
    total_blocks = num_reqs_active * max_blocks + 4
    key_cache = torch.randn(
        (total_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    value_cache = torch.randn(
        (total_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    block_table = torch.zeros(
        (num_reqs_padded, max_blocks), dtype=torch.int32, device=device
    )
    qsl = torch.full((num_reqs_padded + 1,), total_tokens, dtype=torch.int32)
    seq_lens = torch.zeros((num_reqs_padded,), dtype=torch.int32)
    cur = 0
    for b in range(num_reqs_active):
        qsl[b] = cur
        cur += q_lens[b]
        seq_lens[b] = prefixes[b] + q_lens[b]
        block_table[b] = torch.arange(
            b * max_blocks + 1,
            (b + 1) * max_blocks + 1,
            dtype=torch.int32,
            device=device,
        )
    qsl = qsl.to(device)
    seq_lens = seq_lens.to(device)

    q = torch.randn((total_tokens, num_q_heads, head_dim), dtype=dtype, device=device)
    k_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    v_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    scale = head_dim**-0.5
    softcap = 30.0 if use_swa_and_softcap else 0.0
    win = (150, -1) if use_swa_and_softcap else (-1, -1)

    out_2d = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        key_cache,
        value_cache,
        out_2d,
        block_table,
        qsl,
        seq_lens,
        anc_masks,
        max_query_len=max_qlen,
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=win,
    )

    segm_out = torch.full(
        (total_tokens, num_q_heads, num_segments, head_dim),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    segm_max = torch.full(
        (total_tokens, num_q_heads, num_segments),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    segm_expsum = torch.full(
        (total_tokens, num_q_heads, num_segments),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    out_3d = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        key_cache,
        value_cache,
        out_3d,
        block_table,
        qsl,
        seq_lens,
        anc_masks,
        max_query_len=max_qlen,
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=win,
        seq_threshold_3D=num_reqs_padded * 2,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=segm_out,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_expsum,
    )

    # Dense FP32 reference for both active requests.
    gqa = num_q_heads // num_kv_heads
    ref = torch.empty_like(q, dtype=torch.float32)
    off = 0
    for b in range(num_reqs_active):
        ql = q_lens[b]
        pl = prefixes[b]
        blks = block_table[b, : (pl + block_size - 1) // block_size].long()
        kp = key_cache[blks].reshape(-1, num_kv_heads, head_dim)[:pl].float()
        vp = value_cache[blks].reshape(-1, num_kv_heads, head_dim)[:pl].float()
        kt = k_tree[off : off + ql].float()
        vt = v_tree[off : off + ql].float()
        k_all = torch.cat([kp, kt], dim=0).repeat_interleave(gqa, dim=1)
        v_all = torch.cat([vp, vt], dim=0).repeat_interleave(gqa, dim=1)
        qb = q[off : off + ql].float()
        scores = torch.einsum("qhd,khd->hqk", qb, k_all) * scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)
        depths = [bin(int(anc_masks[b, u].item())).count("1") - 1 for u in range(ql)]
        mask = torch.zeros((ql, pl + ql), dtype=torch.bool, device=device)
        for u in range(ql):
            win_min = max(0, pl + depths[u] - win[0]) if win[0] >= 0 else 0
            mask[u, win_min:pl] = True
            for v in range(ql):
                if ((int(anc_masks[b, u].item()) >> v) & 1) and (
                    win[0] < 0 or depths[v] >= depths[u] - win[0]
                ):
                    mask[u, pl + v] = True
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ref[off : off + ql] = torch.einsum("hqk,khd->qhd", probs, v_all)
        off += ql

    torch.testing.assert_close(out_2d.float(), ref, atol=2.5e-2, rtol=2e-2)
    torch.testing.assert_close(out_3d.float(), ref, atol=2.5e-2, rtol=2e-2)
    torch.testing.assert_close(out_3d.float(), out_2d.float(), atol=1.5e-2, rtol=1e-2)
    # Confirm 3D actually wrote segment 0 scratch when q.shape[0] <= threshold.
    assert torch.isfinite(segm_max[:, :, 0]).all()


def test_tree_attn_smem_budget_clamps_stages_and_tiles(monkeypatch):
    """SMEM guard keeps Hopper defaults, shrinks tiles, and fails closed on no-fit."""
    from vllm.v1.attention.backends import triton_attn as triton_attn_mod
    from vllm.v1.attention.ops import triton_tree_attention as tree_attn_mod
    from vllm.v1.attention.ops.triton_tree_attention import (
        _estimate_tree_attn_smem_bytes,
        _select_tree_attn_tile_and_stages,
        select_tree_attn_smem_config,
    )

    # Hopper per-block opt-in (227 KiB = 232448 B and 228 KiB = 233472 B):
    # ordinary FP16/BF16 shapes retain unmodified 3-stage defaults.
    for hopper_limit in (232448, 233472):
        assert _select_tree_attn_tile_and_stages(64, 128, 2, hopper_limit) == (
            64,
            None,
        )
        assert _select_tree_attn_tile_and_stages(64, 256, 2, hopper_limit) == (
            32,
            None,
        )
        assert _select_tree_attn_tile_and_stages(32, 512, 2, hopper_limit) == (
            16,
            None,
        )

    # 99 KiB (101376 B, e.g. SM120/SM89/SM86): 3-stage cp.async K+V ring needs
    # 6 * 16 KiB = 96 KiB (> 95 KiB budget), so GQA-128 and D=256 drop cleanly
    # to 2 stages; wide M=256 shrinks block_kv tile to 32.
    assert _select_tree_attn_tile_and_stages(64, 128, 2, 101376) == (64, 2)
    assert _select_tree_attn_tile_and_stages(32, 256, 2, 101376) == (32, 2)
    cfg_mqa = _select_tree_attn_tile_and_stages(64, 256, 2, 101376)
    assert cfg_mqa == (32, 2)
    assert (
        _estimate_tree_attn_smem_bytes(64, cfg_mqa[0], 256, 2, cfg_mqa[1])
        <= 101376 - 4096
    )

    cfg_shrink = _select_tree_attn_tile_and_stages(256, 128, 2, 101376)
    assert cfg_shrink == (32, 1)
    assert (
        _estimate_tree_attn_smem_bytes(256, cfg_shrink[0], 128, 2, cfg_shrink[1])
        <= 101376 - 4096
    )

    # 64 KiB budget: MQA-256 fits at 1 stage; unsupported M=64, D=512 returns None.
    cfg_64 = _select_tree_attn_tile_and_stages(64, 256, 2, 65536)
    assert cfg_64 == (32, 1)
    assert (
        _estimate_tree_attn_smem_bytes(64, cfg_64[0], 256, 2, cfg_64[1]) <= 65536 - 4096
    )
    assert _select_tree_attn_tile_and_stages(64, 512, 2, 65536) is None
    assert _select_tree_attn_tile_and_stages(128, 512, 2, 101376) is None
    assert _select_tree_attn_tile_and_stages(16, 128, 2, 8192) is None
    assert select_tree_attn_smem_config(64, 1, 512, 2, 65536) is None

    # validate_spec_tree_verify fails closed at startup when geometry exceeds SMEM.
    impl = triton_attn_mod.TritonAttentionImpl.__new__(
        triton_attn_mod.TritonAttentionImpl
    )
    impl.attn_type = triton_attn_mod.AttentionType.DECODER
    impl._is_per_token_head_quant = False
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.chunk_lookback = -1
    impl.num_heads = 64
    impl.num_kv_heads = 1
    impl.head_size = 512
    monkeypatch.setattr(tree_attn_mod, "_device_max_shared_mem_bytes", lambda _: 65536)
    smem_layer = torch.nn.Module()
    smem_layer.kv_sharing_target_layer_name = None
    smem_layer.use_mm_prefix = False
    smem_layer.kv_cache_update_bypass = False
    with pytest.raises(ValueError, match="shared-memory budget"):
        impl.validate_spec_tree_verify(smem_layer, torch.bfloat16)

    # Launch path also fails closed before invoking Triton if called directly.
    monkeypatch.setattr(
        tree_attn_mod, "_resolve_tensor_max_smem_bytes", lambda _t: 65536
    )
    q_big = torch.empty((1, 64, 512), dtype=torch.bfloat16)
    kv_big = torch.empty((1, 1, 512), dtype=torch.bfloat16)
    cache_big = torch.empty((1, 16, 1, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shared-memory budget"):
        tree_attn_mod.triton_dual_plane_tree_attention(
            q_big,
            kv_big,
            kv_big,
            cache_big,
            cache_big,
            torch.empty_like(q_big),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.ones((1, 1), dtype=torch.int64),
            max_query_len=1,
            softmax_scale=512**-0.5,
        )


def test_dp_sync_mixed_tree_verify_falls_back_to_piecewise():
    """Mixed DP tree/ordinary votes share PIECEWISE instead of dropping to Eager."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import dp_utils as dp_mod
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    class _FakeCGManager:
        cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        enable_tree_verify = True

        def dispatch(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=0,
            max_query_len=None,
            tree_verify=False,
        ):
            assert uniform_token_count is None and max_query_len is None
            assert tree_verify is False
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.PIECEWISE,
                num_tokens=max(16, num_tokens),
                num_reqs=None,
                num_active_loras=num_active_loras,
            )

    class _FakeDPGroup:
        dead_dp_ranks: set[int] = set()

        def cpu_all_reduce_(self, tensor: torch.Tensor) -> None:
            # Rank 0 runs tree verify (vote=2), rank 1 runs ordinary decode (vote=1).
            tensor[0, 1] = 8
            tensor[1, 1] = CUDAGraphMode.FULL.value
            tensor[2, 1] = 1
            tensor[3, 1] = 1
            tensor[4, 1] = 0
            tensor[5, 1] = 8
            tensor[6, 1] = 0
            tensor[7, 1] = 1

    orig_dp = dp_mod.get_dp_group
    orig_skip = dp_mod.should_skip_dp_coordination
    try:
        dp_mod.get_dp_group = lambda: _FakeDPGroup()
        dp_mod.should_skip_dp_coordination = lambda: False
        desc, state = dp_mod.sync_cudagraph_and_dp_padding(
            cudagraph_manager=_FakeCGManager(),
            desired_batch_desc=BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=16,
                num_reqs=1,
                tree_verify=True,
            ),
            num_tokens=16,
            num_reqs=1,
            uniform_token_count=16,
            dp_size=2,
            dp_rank=0,
            max_query_len=16,
            tree_verify=True,
        )
    finally:
        dp_mod.get_dp_group = orig_dp
        dp_mod.should_skip_dp_coordination = orig_skip

    assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc.tree_verify is True
    assert desc.num_tokens == 16
    assert state.eager is False
    assert state.tree_verify is None


def test_dspark_resolve_tree_layout_nested_draft_vocab_size():
    """resolve_tree_layout reads draft_vocab_size from nested dflash_config."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    spec = SimpleNamespace(
        dspark_tree_num_drafts=5,
        dspark_tree_beam_widths=(3, 2),
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                vocab_size=32000,
                dflash_config={"block_size": 3, "draft_vocab_size": 2},
            )
        ),
    )
    with pytest.raises(ValueError, match="draft_vocab_size=2"):
        DSparkSpeculatorConfig.resolve_tree_layout(spec)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA for Triton tree kernel")
def test_dual_plane_3d_split_kv_varlen_padded_and_universal_scratch_cap(monkeypatch):
    """Varlen FULL graphs with num_reqs_padded == T_cap still use 3D at low B,
    while oversized MQA/64-seg scratch volume cleanly stays in 2D."""
    from vllm.v1.attention.ops import triton_tree_attention as tree_attn_mod

    reduce_calls: list[int] = []
    orig_reduce = tree_attn_mod.reduce_segments

    def _spy_reduce(grid):
        reduce_calls.append(grid[0])
        return orig_reduce[grid]

    class _ReduceProxy:
        def __getitem__(self, grid):
            return _spy_reduce(grid)

    monkeypatch.setattr(tree_attn_mod, "reduce_segments", _ReduceProxy())

    device = torch.device("cuda")
    # Case 1: Varlen FULL graph T_cap=64 (B=4 active * 16 tok, padded to R_pad=64)
    # on Qwen3-8B shape (H_q=32, H_kv=8, D=128, seq_threshold_3D=16, S=16).
    t_cap, r_pad = 64, 64
    h_q, h_kv, head_dim, segs = 32, 8, 128, 16
    q = torch.randn((t_cap, h_q, head_dim), dtype=torch.bfloat16, device=device)
    k_tree = torch.randn((t_cap, h_kv, head_dim), dtype=torch.bfloat16, device=device)
    v_tree = torch.randn((t_cap, h_kv, head_dim), dtype=torch.bfloat16, device=device)
    key_cache = torch.randn(
        (64, 16, h_kv, head_dim), dtype=torch.bfloat16, device=device
    )
    value_cache = torch.randn_like(key_cache)
    out = torch.empty_like(q)
    block_table = torch.zeros((r_pad, 16), dtype=torch.int32, device=device)
    qsl = torch.full((r_pad + 1,), t_cap, dtype=torch.int32, device=device)
    qsl[:5] = torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=device)
    seq_lens = torch.zeros((r_pad,), dtype=torch.int32, device=device)
    seq_lens[:4] = 256
    anc_masks = torch.ones((r_pad, 16), dtype=torch.int64, device=device)
    segm_out = torch.empty(
        (t_cap, h_q, segs, head_dim), dtype=torch.float32, device=device
    )
    segm_max = torch.empty((t_cap, h_q, segs), dtype=torch.float32, device=device)
    segm_exp = torch.empty((t_cap, h_q, segs), dtype=torch.float32, device=device)

    tree_attn_mod.triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        key_cache,
        value_cache,
        out,
        block_table,
        qsl,
        seq_lens,
        anc_masks,
        max_query_len=16,
        softmax_scale=head_dim**-0.5,
        seq_threshold_3D=16,
        num_par_softmax_segments=segs,
        softmax_segm_output=segm_out,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_exp,
    )
    assert reduce_calls == [64], "Varlen FULL graph T=64 (R_pad=64) must activate 3D"

    # Case 2: MQA-256 (H_q=64, H_kv=1, D=256, seq_threshold_3D=128) at T=32
    # exceeds the universal FP32 scratch-element cap (T_cap=16) and stays 2D.
    reduce_calls.clear()
    t_mqa, h_q2, h_kv2, d2 = 32, 64, 1, 256
    q2 = torch.randn((t_mqa, h_q2, d2), dtype=torch.bfloat16, device=device)
    k2 = torch.randn((t_mqa, h_kv2, d2), dtype=torch.bfloat16, device=device)
    v2 = torch.randn((t_mqa, h_kv2, d2), dtype=torch.bfloat16, device=device)
    kc2 = torch.randn((16, 16, h_kv2, d2), dtype=torch.bfloat16, device=device)
    vc2 = torch.randn_like(kc2)
    out2 = torch.empty_like(q2)
    bt2 = torch.zeros((2, 8), dtype=torch.int32, device=device)
    qsl2 = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
    sl2 = torch.tensor([128, 128], dtype=torch.int32, device=device)
    am2 = torch.ones((2, 16), dtype=torch.int64, device=device)
    so2 = torch.empty((t_mqa, h_q2, segs, d2), dtype=torch.float32, device=device)
    sm2 = torch.empty((t_mqa, h_q2, segs), dtype=torch.float32, device=device)
    se2 = torch.empty((t_mqa, h_q2, segs), dtype=torch.float32, device=device)

    tree_attn_mod.triton_dual_plane_tree_attention(
        q2,
        k2,
        v2,
        kc2,
        vc2,
        out2,
        bt2,
        qsl2,
        sl2,
        am2,
        max_query_len=16,
        softmax_scale=d2**-0.5,
        seq_threshold_3D=128,
        num_par_softmax_segments=segs,
        softmax_segm_output=so2,
        softmax_segm_max=sm2,
        softmax_segm_expsum=se2,
    )
    assert reduce_calls == [], "Oversized MQA-256 scratch must stay 2D"


def test_markov_tree_parent_cap_prevents_wide_beam_oom():
    """Wide beam_widths cap carried parents at num_drafts and reject > max."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import (
        MAX_TREE_DRAFTS,
        DSparkSpeculatorConfig,
        markov_tree_step_specs,
    )

    capped = markov_tree_step_specs((5, 20, 60, 60), max_parents=11)
    assert all(n_par <= 11 and next_beam <= 11 for _, n_par, _, _, next_beam in capped)

    # Wide-beam build produces exact top-11 tree with bounded parent allocations.
    torch.manual_seed(0)
    B, K_blk, V = 2, 5, 64
    base_logits = torch.randn((B, K_blk, V))
    anchor_ids = torch.randint(0, V, (B,))
    emb_w = torch.randn((V, 8)) * 0.1
    bias_w = torch.randn((8, V)) * 0.1
    prop = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: emb_w[ids],
        lambda e: e @ bias_w,
        num_drafts=11,
        beam_widths=(5, 20, 60, 60),
    )
    assert prop.draft_tokens.shape == (B, 11)
    for row in prop.parent_indices.tolist():
        assert row[0] == -1
        for u in range(1, 12):
            assert 0 <= row[u] < u

    # resolve_tree_layout rejects any beam width > MAX_TREE_DRAFTS.
    spec = SimpleNamespace(
        dspark_tree_num_drafts=11,
        dspark_tree_beam_widths=(5, 20, 60, MAX_TREE_DRAFTS + 1),
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                vocab_size=32000,
                dflash_config={"block_size": 5, "draft_vocab_size": 32000},
            )
        ),
    )
    with pytest.raises(ValueError, match="MAX_TREE_DRAFTS"):
        DSparkSpeculatorConfig.resolve_tree_layout(spec)


def test_validate_tree_runner_config_rejects_rswa_and_dcp(monkeypatch):
    """validate_tree_runner_config fails closed on R-SWA, effective DCP, Q_PROJ PCP,
    and non-CUDA platforms."""
    from vllm.config.parallel import ParallelGroup
    from vllm.v1.worker.gpu.spec_decode import tree_core as tc_mod
    from vllm.v1.worker.gpu.spec_decode.tree_core import validate_tree_runner_config

    monkeypatch.setattr(tc_mod.current_platform, "is_cuda", lambda: True)

    def _cfg(
        *,
        rswa_window: int | None = None,
        dcp_size: int = 1,
        max_dcp_size: int | None = None,
        pcp_groups: dict | None = None,
    ):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                num_ubatches=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=dcp_size,
                max_dcp_size=dcp_size if max_dcp_size is None else max_dcp_size,
                prefill_context_parallel_group_sizes=pcp_groups or {},
            ),
            kv_transfer_config=None,
            attention_config=SimpleNamespace(use_non_causal=False),
            model_config=SimpleNamespace(rswa_window=rswa_window),
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        )

    validate_tree_runner_config(_cfg())
    with pytest.raises(ValueError, match="R-SWA"):
        validate_tree_runner_config(_cfg(rswa_window=1024))
    with pytest.raises(ValueError, match="DCP"):
        validate_tree_runner_config(_cfg(dcp_size=2))
    # Per-indexer / effective DCP with global DCP=1 must still be rejected.
    with pytest.raises(ValueError, match="DCP"):
        validate_tree_runner_config(_cfg(dcp_size=1, max_dcp_size=2))
    # Per-group Q_PROJ PCP with global PCP=1 must still be rejected.
    with pytest.raises(ValueError, match="PCP"):
        validate_tree_runner_config(_cfg(pcp_groups={ParallelGroup.Q_PROJ: 2}))
    # Direct TRITON_ATTN on non-CUDA platforms is blocked at runner validation.
    monkeypatch.setattr(tc_mod.current_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="non-CUDA"):
        validate_tree_runner_config(_cfg())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flat_q_grid_mixed_prefill_decode_tree_attention_parity():
    """Mixed long-prefill + short-decode triggers FLAT_Q_GRID and matches reference."""
    from vllm.v1.attention.ops.triton_tree_attention import (
        triton_dual_plane_tree_attention,
    )

    torch.manual_seed(42)
    device = torch.device("cuda")
    # Row 0: 192-token prefill (num_q_blks=12 > 4 -> FLAT_Q_GRID=True).
    # Rows 1..4: 8-node branching tree decodes with committed prefix KV.
    qlens = [192, 8, 8, 8, 8]
    prefixes = [32, 48, 64, 16, 80]
    num_reqs = len(qlens)
    total_tokens = sum(qlens)
    num_q_heads, num_kv_heads, head_dim = 8, 2, 64
    block_size = 16
    scale = head_dim**-0.5

    q = torch.randn(
        total_tokens, num_q_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_tree = torch.randn(
        total_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    v_tree = torch.randn(
        total_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )

    max_blocks = 16
    num_blocks = num_reqs * max_blocks + 2
    k_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    block_table = torch.arange(
        1, 1 + num_reqs * max_blocks, dtype=torch.int32, device=device
    ).view(num_reqs, max_blocks)

    qsl_cpu = [0] + [int(x) for x in np.cumsum(qlens)]
    qsl = torch.tensor(qsl_cpu, dtype=torch.int32, device=device)
    seq_lens = torch.tensor(
        [p + q_l for p, q_l in zip(prefixes, qlens)], dtype=torch.int32, device=device
    )

    # Branching 8-node tree parents: root 0 -> (1, 2); 1 -> (3, 4); 2 -> (5, 6); 3 -> 7.
    parents = [-1, 0, 0, 1, 1, 2, 2, 3]
    anc_tree = []
    for u in range(8):
        m = 0
        cur = u
        while cur >= 0:
            m |= 1 << cur
            cur = parents[cur]
        anc_tree.append(m)
    anc_masks = torch.zeros((num_reqs, 8), dtype=torch.int64, device=device)
    for b in range(1, num_reqs):
        anc_masks[b] = torch.tensor(anc_tree, dtype=torch.int64, device=device)
    for u in range(8):
        anc_masks[0, u] = (1 << (u + 1)) - 1

    out = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        k_cache,
        v_cache,
        out,
        block_table,
        qsl,
        seq_lens,
        anc_masks,
        max_query_len=max(qlens),
        softmax_scale=scale,
    )

    # Exact FP32 PyTorch reference for every request (both long prefill and trees).
    gqa = num_q_heads // num_kv_heads
    for b in range(num_reqs):
        bos, eos = qsl_cpu[b], qsl_cpu[b + 1]
        plen, qlen = prefixes[b], qlens[b]
        # Gather committed prefix KV from paged cache.
        blk_ids = block_table[b, : (plen + block_size - 1) // block_size].long()
        kp = k_cache[blk_ids].reshape(-1, num_kv_heads, head_dim)[:plen]
        vp = v_cache[blk_ids].reshape(-1, num_kv_heads, head_dim)[:plen]
        k_all = torch.cat([kp, k_tree[bos:eos]], dim=0).float()
        v_all = torch.cat([vp, v_tree[bos:eos]], dim=0).float()
        k_all = k_all.repeat_interleave(gqa, dim=1)
        v_all = v_all.repeat_interleave(gqa, dim=1)
        qb = q[bos:eos].float()
        scores = torch.einsum("qhd,khd->hqk", qb, k_all) * scale
        mask = torch.zeros((qlen, plen + qlen), dtype=torch.bool, device=device)
        mask[:, :plen] = True
        if b == 0:
            tril = torch.tril(torch.ones((qlen, qlen), dtype=torch.bool, device=device))
            mask[:, plen:] = tril
        else:
            for u in range(qlen):
                for v in range(qlen):
                    if (anc_tree[u] >> v) & 1:
                        mask[u, plen + v] = True
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ref = torch.einsum("hqk,khd->qhd", probs, v_all)
        assert torch.allclose(out[bos:eos].float(), ref, atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_topk_log_probs_noncontiguous_vocab_stride():
    """_topk_log_probs respects non-unit vocab stride without silent corruption."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import _topk_log_probs

    torch.manual_seed(7)
    base = torch.randn(5120, 4, dtype=torch.bfloat16, device="cuda")
    strided = base.t()  # [4, 5120] with stride(1) == 4 != 1
    assert strided.stride(1) != 1
    lp_strided, idx_strided = _topk_log_probs(strided, 5)
    lp_contig, idx_contig = _topk_log_probs(strided.contiguous(), 5)
    assert torch.equal(idx_strided, idx_contig)
    assert torch.allclose(lp_strided, lp_contig, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("vocab", [17, 4096, 4097, 8195])
@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_fused_add_topk_log_probs_parity_and_edges(vocab: int, k: int):
    """Fused base+bias+top-k+LSE matches CPU FP32 reference across edge cases."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import _topk_log_probs

    torch.manual_seed(13 + vocab + k)
    base_3d = torch.randn((4, 3, vocab), dtype=torch.bfloat16, device="cuda") * 4.0
    base_step = base_3d[:, 1, :]  # non-contiguous along dim 0
    bias = torch.randn((4, 3, vocab), dtype=torch.bfloat16, device="cuda") * 2.0
    # Row 1: exact tie at top; Row 2: all -inf; Row 3: NaN entry.
    base_step[1, : min(8, vocab)] = 100.0
    bias[1, :, : min(8, vocab)] = 0.0
    bias[2, 0, :] = float("-inf")
    bias[3, 0, 0] = float("nan")

    got_lp, got_idx = _topk_log_probs(bias, k, base_step=base_step)
    ref_lp, ref_idx = _topk_log_probs(bias.cpu(), k, base_step=base_step.cpu())

    assert torch.allclose(got_lp[0].cpu(), ref_lp[0], atol=1e-5, rtol=1e-5)
    for p in range(3):
        assert len(set(got_idx[0, p].tolist())) == k
        # Deterministic lowest-index tie-breaking on row 1.
        assert got_idx[1, p].tolist() == list(range(k))
        assert torch.allclose(got_lp[1, p].cpu(), ref_lp[1, p], atol=1e-5, rtol=1e-5)
    # Non-finite rows emit -inf log-probs with distinct valid indices in [0, vocab).
    for row_i in (2, 3):
        assert torch.isneginf(got_lp[row_i, 0]).all()
        ids = got_idx[row_i, 0].tolist()
        assert len(set(ids)) == k and all(0 <= idx < vocab for idx in ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_add_topk_log_probs_extreme_finite_negatives():
    """Finite logits down to -FLT_MAX strictly beat -inf within and across blocks."""
    import math

    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import _topk_log_probs

    flt_min = torch.finfo(torch.float32).min
    # 1. Single-block [-inf, -FLT_MAX] and [-3.4e38, -3.4e38].
    x = torch.tensor(
        [[float("-inf"), flt_min], [-3.4e38, -3.4e38]],
        dtype=torch.float32,
        device="cuda",
    )
    lp, idx = _topk_log_probs(x, k=1)
    assert idx[:, 0].tolist() == [1, 0]
    assert lp[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert lp[1, 0].item() == pytest.approx(-math.log(2.0), abs=1e-5)

    # 2. Cross-block: 4096 entries of -inf followed by -FLT_MAX at index 4096.
    x_cross = torch.full((1, 4097), float("-inf"), dtype=torch.float32, device="cuda")
    x_cross[0, 4096] = flt_min
    lp_c, idx_c = _topk_log_probs(x_cross, k=1)
    assert idx_c[0, 0].item() == 4096
    assert lp_c[0, 0].item() == pytest.approx(0.0, abs=1e-6)

    # 3. Fused BF16 base + bias summing below -3.4e38.
    bf16_min = torch.finfo(torch.bfloat16).min
    base = torch.tensor([[bf16_min, bf16_min]], dtype=torch.bfloat16, device="cuda")
    bias = torch.tensor(
        [[[-14.0 * (2.0**116), -13.0 * (2.0**116)]]],
        dtype=torch.bfloat16,
        device="cuda",
    )
    lp_b, idx_b = _topk_log_probs(bias, k=1, base_step=base)
    assert idx_b[0, 0, 0].item() == 1
    assert lp_b[0, 0, 0].item() == pytest.approx(0.0, abs=1e-6)


@requires_cuda
def test_spec_tree_inputs_runtime_flags_single_specialization():
    """Runtime (is_dummy, has_prefill_len) flags handle all 4 combos,
    padding/empty/short-prefill/over-width/branching/u=62, with 1 Triton key."""
    from triton import knobs

    from vllm.v1.worker.gpu.spec_decode.tree_core import (
        SpecTreeInputs,
        _apply_spec_tree_positions_and_masks_kernel,
    )

    device = torch.device("cuda")
    m_rows = 63  # includes u = 62 (MAX_TREE_DRAFTS)
    sti = SpecTreeInputs(max_num_reqs=8, num_rows=m_rows, device=device)

    # Branching parent tree on slot 1 (used to verify has_prefill_len gating):
    # root=0, nodes 1 & 2 -> parent 0, node 3 -> parent 1.
    par_slot1 = [-1, 0, 0, 1] + [u - 1 for u in range(4, m_rows)]
    sti.parents_by_req[1] = torch.tensor(par_slot1, dtype=torch.int32, device=device)

    # Branching parent tree on slot 2:
    # root=0, nodes 1..4 -> parent 0, node 5 -> 2, ..., u=62 -> 61.
    par_slot2 = [-1, 0, 0, 0, 0, 2] + [u - 1 for u in range(6, m_rows)]
    sti.parents_by_req[2] = torch.tensor(par_slot2, dtype=torch.int32, device=device)

    # Multi-req batch:
    # row 0: qlen=0 (empty -> chain)
    # row 1: prefilling row (slot 1, qlen=4, root_pos=5 < prefill_len=20)
    # row 2: active branching decode row (slot 2, qlen=63, root_pos=100 >= 10)
    # row 3: padded row (b >= num_reqs=3 -> chain)
    qsl = torch.tensor(
        [0, 0, 4, 4 + m_rows, 4 + m_rows], dtype=torch.int32, device=device
    )
    idx_map = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    prefill_len = torch.tensor(
        [0, 20, 10, 0, 0, 0, 0, 0], dtype=torch.int32, device=device
    )
    base_pos = torch.arange(4 + m_rows, dtype=torch.int64, device=device)
    base_pos[0:4] = torch.tensor([5, 6, 7, 8], dtype=torch.int64, device=device)
    base_pos[4 : 4 + m_rows] = 100 + torch.arange(
        m_rows, dtype=torch.int64, device=device
    )

    def _run(dummy: bool, pass_plen: bool):
        pos = base_pos.clone()
        batch = SimpleNamespace(
            num_reqs=3,
            num_reqs_after_padding=4,
            positions=pos,
            idx_mapping=idx_map,
            query_start_loc=qsl,
            spec_tree_parents=None,
            spec_tree_ancestor_masks=None,
        )
        sti.apply(
            batch,
            prefill_len=(prefill_len if pass_plen else None),
            dummy=dummy,
        )
        torch.accelerator.synchronize()
        return (
            pos.cpu().tolist(),
            batch.spec_tree_parents.cpu().tolist(),
            batch.spec_tree_ancestor_masks.cpu().tolist(),
        )

    def _cache_keys() -> dict[int, set[object]]:
        out: dict[int, set[object]] = {}
        for (
            dev_id,
            entry,
        ) in _apply_spec_tree_positions_and_masks_kernel.device_caches.items():
            cache_dict = entry[0] if isinstance(entry, tuple) else entry
            if isinstance(cache_dict, dict):
                out[dev_id] = set(cache_dict.keys())
        return out

    # Warm up once on (dummy=True, pass_plen=False) like capture_model(), then
    # assert zero subsequent JIT compilations and identical Triton cache keys.
    pos_10, par_10, mask_10 = _run(dummy=True, pass_plen=False)
    keys_before = _cache_keys()
    assert sum(len(k) for k in keys_before.values()) >= 1
    compiled_after_warmup: list[str] = []
    prev_hook = knobs.runtime.jit_post_compile_hook

    def _rec_hook(**kwargs):
        fn = kwargs.get("fn")
        compiled_after_warmup.append(getattr(fn, "name", "<unknown>"))
        if prev_hook is not None:
            return prev_hook(**kwargs)
        return None

    knobs.runtime.jit_post_compile_hook = _rec_hook
    try:
        pos_11, par_11, _ = _run(dummy=True, pass_plen=True)
        pos_00, par_00, mask_00 = _run(dummy=False, pass_plen=False)
        pos_01, par_01, mask_01 = _run(dummy=False, pass_plen=True)

        # B=1 & over-width (qlen = m_rows + 1 > M -> chain fallback)
        b1_pos = torch.arange(m_rows + 1, dtype=torch.int64, device=device) + 50
        b1_batch = SimpleNamespace(
            num_reqs=1,
            num_reqs_after_padding=1,
            positions=b1_pos.clone(),
            idx_mapping=torch.tensor([2], dtype=torch.int64, device=device),
            query_start_loc=torch.tensor(
                [0, m_rows + 1], dtype=torch.int32, device=device
            ),
            spec_tree_parents=None,
            spec_tree_ancestor_masks=None,
        )
        sti.apply(b1_batch, prefill_len=prefill_len, dummy=False)
        torch.accelerator.synchronize()
    finally:
        knobs.runtime.jit_post_compile_hook = prev_hook

    assert compiled_after_warmup == []
    assert _cache_keys() == keys_before

    # (1, 0) & (1, 1): all rows emit linear chain and leave positions untouched.
    assert par_10[1][:4] == [-1, 0, 1, 2]
    assert par_10[2][:6] == [-1, 0, 1, 2, 3, 4]
    assert par_11[1][:4] == [-1, 0, 1, 2]
    assert par_11[2][:6] == [-1, 0, 1, 2, 3, 4]
    assert pos_10 == base_pos.cpu().tolist()
    assert pos_11 == base_pos.cpu().tolist()
    assert mask_10[2][62] == (1 << 63) - 1

    # (0, 1): row 1 is prefilling (5 < 20 -> chain), row 2 uses branching tree.
    assert par_01[0][:4] == [-1, 0, 1, 2]
    assert par_01[1][:4] == [-1, 0, 1, 2]
    assert pos_01[0:4] == [5, 6, 7, 8]
    assert par_01[3][:4] == [-1, 0, 1, 2]
    assert par_01[2][:6] == [-1, 0, 0, 0, 0, 2]
    # Branching depths on row 2: root=100, 1..4=101, 5 (child of 2)=102, 62=159.
    assert pos_01[4 : 4 + 6] == [100, 101, 101, 101, 101, 102]
    assert pos_01[4 + 62] == 102 + (62 - 5)
    # Node 5's ancestor mask is {0, 2, 5}; sibling 1 excluded from u=62 branch.
    assert mask_01[2][5] == (1 << 0) | (1 << 2) | (1 << 5)
    assert (mask_01[2][62] >> 62) & 1 == 1
    assert (mask_01[2][62] >> 1) & 1 == 0

    # (0, 0): has_prefill_len=0 ignores prefill_len -> BOTH row 1 and row 2 branch!
    assert par_00[1][:4] == [-1, 0, 0, 1]
    assert pos_00[0:4] == [5, 6, 6, 7]
    assert mask_00[1][3] == (1 << 0) | (1 << 1) | (1 << 3)
    assert par_00[2][:6] == [-1, 0, 0, 0, 0, 2]
    assert pos_00[4 : 4 + 6] == [100, 101, 101, 101, 101, 102]
    assert mask_00[2][5] == (1 << 0) | (1 << 2) | (1 << 5)

    # B=1 & over-width falls back to chain and preserves positions.
    assert b1_batch.spec_tree_parents[0, :6].cpu().tolist() == [-1, 0, 1, 2, 3, 4]
    assert b1_batch.positions.cpu().tolist() == b1_pos.cpu().tolist()


def test_validate_tree_target_attention_layers_requires_explicit_backend_opt_in(
    monkeypatch,
):
    """Subclasses of TritonAttentionBackend must explicitly opt in to tree verify."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.rocm_rdna_attn import RocmRdnaAttentionBackend
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionImpl,
    )
    from vllm.v1.attention.backends.triton_attn_diffkv import (
        TritonAttentionDiffKVBackend,
    )
    from vllm.v1.worker.gpu.spec_decode.tree_core import (
        validate_tree_target_attention_layers,
    )

    class _InheritedBackend(TritonAttentionBackend):
        pass

    class _ExplicitOptInBackend(TritonAttentionBackend):
        supports_spec_tree_verify = True

    impl = TritonAttentionImpl.__new__(TritonAttentionImpl)
    impl.attn_type = AttentionType.DECODER
    impl._is_per_token_head_quant = False
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.chunk_lookback = -1
    impl.num_heads = 8
    impl.num_kv_heads = 2
    impl.head_size = 128

    vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(is_mm_prefix_lm=False))

    def _run_with(backend_cls):
        layer = SimpleNamespace(
            is_draft_layer=False,
            kv_sharing_target_layer_name=None,
            use_mm_prefix=False,
            impl=impl,
            get_attn_backend=lambda: backend_cls,
        )
        monkeypatch.setattr(
            "vllm.config.get_layers_from_vllm_config",
            lambda _cfg, _cls: {"model.layers.0.self_attn.attn": layer},
        )
        return validate_tree_target_attention_layers(vllm_cfg, torch.bfloat16)

    # Concrete opted-in backends pass.
    assert _run_with(TritonAttentionBackend) == [impl]
    assert _run_with(_ExplicitOptInBackend) == [impl]

    # Inherited Triton subclasses that do not explicitly opt in must fail closed.
    for rejected in (
        TritonAttentionDiffKVBackend,
        RocmRdnaAttentionBackend,
        _InheritedBackend,
    ):
        with pytest.raises(
            ValueError,
            match="does not explicitly opt in to speculative tree verification",
        ):
            _run_with(rejected)

    # Composite multi-variant and delegating singleton impls must fail closed
    # even on an opted-in backend, while ordinary TritonAttentionImpl (whose
    # inherited get_impl_variants returns (self,)) passes above.
    class _CompositeLikeImpl(TritonAttentionImpl):
        def get_impl_variants(self):
            return (self, self)

    class _DelegatingSingletonImpl(TritonAttentionImpl):
        def get_impl_variants(self):
            return (impl,)

    for bad_cls in (_CompositeLikeImpl, _DelegatingSingletonImpl):
        bad_impl = bad_cls.__new__(bad_cls)
        bad_layer = SimpleNamespace(
            is_draft_layer=False,
            kv_sharing_target_layer_name=None,
            use_mm_prefix=False,
            impl=bad_impl,
            get_attn_backend=lambda: TritonAttentionBackend,
        )
        monkeypatch.setattr(
            "vllm.config.get_layers_from_vllm_config",
            lambda _cfg, _cls, _layer=bad_layer: {
                "model.layers.0.self_attn.attn": _layer
            },
        )
        with pytest.raises(ValueError, match="composite impl"):
            validate_tree_target_attention_layers(vllm_cfg, torch.bfloat16)


@requires_cuda
def test_tree_attention_backend_conformance_sibling_isolation_and_cross_page_commit():
    """Cross-backend conformance: pre-placed sibling perturbation isolation and
    non-identity accepted-path commit across a KV page boundary."""
    torch.manual_seed(123)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads = 8
    num_kv_heads = 2
    head_dim = 64
    block_size = 16
    num_blocks = 8

    # Topology: root 0 -> sibling 1 (placed BEFORE chosen child!), root 0 -> child 2 ->
    # grandchild 3, sibling 1 -> child 4. Accepted path is non-identity [0, 2, 3].
    parents = [-1, 0, 0, 2, 1]
    qlen = len(parents)
    prefix_len = 15  # accepted path [0, 2, 3] lands on pos 15 (blk 2) & 16, 17 (blk 5)
    qsl = torch.tensor([0, qlen], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([prefix_len + qlen], dtype=torch.int32, device=device)
    ancestor_masks = torch.tensor(
        [_ancestor_masks_from_parents(parents)], dtype=torch.int64, device=device
    )
    block_table = torch.tensor([[2, 5, 7]], dtype=torch.int32, device=device)

    q = torch.randn((qlen, num_q_heads, head_dim), dtype=dtype, device=device)
    k_tree = torch.randn((qlen, num_kv_heads, head_dim), dtype=dtype, device=device)
    v_tree = torch.randn((qlen, num_kv_heads, head_dim), dtype=dtype, device=device)
    key_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    value_cache = torch.randn_like(key_cache)
    key_cache_orig = key_cache.clone()
    value_cache_orig = value_cache.clone()

    scale = head_dim**-0.5
    out_base = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out_base,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
    )

    # Verification must leave main PagedKV untouched.
    assert torch.equal(key_cache, key_cache_orig)
    assert torch.equal(value_cache, value_cache_orig)

    # Perturb pre-placed non-ancestor siblings (nodes 1 and 4): accepted path [0, 2, 3]
    # must remain bit-exact invariant.
    k_sib = k_tree.clone()
    v_sib = v_tree.clone()
    k_sib[[1, 4]] += 50.0
    v_sib[[1, 4]] -= 50.0
    out_sib = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_sib,
        v_tree=v_sib,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out_sib,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
    )
    assert torch.equal(out_base[[0, 2, 3]], out_sib[[0, 2, 3]])

    # Positive control: perturbing visible ancestor root 0's V must move nodes 2 and 3.
    v_root = v_tree.clone()
    v_root[0] += 50.0
    out_root = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_tree,
        v_tree=v_root,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out_root,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
    )
    assert (out_root[2] - out_base[2]).abs().max().item() > 0.1
    assert (out_root[3] - out_base[3]).abs().max().item() > 0.1

    # Deferred commit of non-identity path [0, 2, 3] across page boundary 15 -> 16.
    accepted_path = torch.tensor([[0, 2, 3, 0, 0]], dtype=torch.int32, device=device)
    accepted_path_len = torch.tensor([3], dtype=torch.int32, device=device)
    commit_accepted_tree_kv(
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        accepted_path=accepted_path,
        accepted_path_len=accepted_path_len,
    )

    committed = [(2, 15, 0), (5, 0, 2), (5, 1, 3)]
    written = {(blk, off) for blk, off, _ in committed}
    for blk, off, src_tok in committed:
        assert torch.equal(key_cache[blk, off], k_tree[src_tok])
        assert torch.equal(value_cache[blk, off], v_tree[src_tok])

    # Every committed prefix slot and untouched tail/other-block slot stays bit-exact.
    for blk in range(num_blocks):
        for off in range(block_size):
            if (blk, off) not in written:
                assert torch.equal(key_cache[blk, off], key_cache_orig[blk, off])
                assert torch.equal(value_cache[blk, off], value_cache_orig[blk, off])


def test_warmup_kernels_runs_mixed_prefill_tree_decode_step(monkeypatch):
    """Generic _warmup_kernels must run a real mixed prefill + tree decode step
    whenever spec_tree_inputs is active so slot-masking and mixed dual-plane
    tree kernels compile before jit_monitor_mode='error' activates."""
    from tests.v1.core.utils import new_kv_cache_group
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
    from vllm.v1.worker.gpu import warmup

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    def _run(spec_tree_inputs):
        group = new_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=64,
                dtype=torch.bfloat16,
            ),
        )
        runner = SimpleNamespace(
            num_speculative_steps=3,
            speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=0),
            decode_query_len=4,
            is_pooling_model=False,
            is_encoder_decoder=False,
            is_last_pp_rank=False,
            max_num_reqs=4,
            max_num_tokens=2048,
            max_model_len=128,
            model_config=SimpleNamespace(get_vocab_size=lambda: 128),
            model_state=SimpleNamespace(max_encoder_len=0),
            scheduler_config=SimpleNamespace(
                max_num_seqs=4, max_num_batched_tokens=2048
            ),
            kv_cache_config=KVCacheConfig(
                num_blocks=64, kv_cache_tensors=[], kv_cache_groups=[group]
            ),
            vllm_config=SimpleNamespace(
                num_lookahead_tokens=3,
                num_scheduled_spec_tokens=3,
                is_mm_encoder_only=False,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
                parallel_config=SimpleNamespace(
                    decode_context_parallel_size=1, max_dcp_size=1
                ),
            ),
            spec_tree_inputs=spec_tree_inputs,
            speculator=SimpleNamespace(reset_state=lambda: None),
            kv_block_zeroer=None,
            kv_connector=SimpleNamespace(set_disabled=lambda _v: None),
            extensible_kv_cache=None,
            block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
        )
        executed = []
        warmup._warmup_kernels(
            runner,
            worker_execute_model=executed.append,
            worker_sample_tokens=lambda _g: None,
            greedy=True,
        )
        return [
            o
            for o in executed
            if o.scheduled_new_reqs
            and o.scheduled_cached_reqs.req_ids
            and o.scheduled_spec_decode_tokens
        ]

    # Non-tree warmup emits no mixed prefill + decode step.
    assert _run(spec_tree_inputs=None) == []

    # Tree-enabled warmup emits one mixed prefill + tree decode step.
    mixed_steps = _run(spec_tree_inputs=object())
    assert len(mixed_steps) == 1
    mixed = mixed_steps[0]
    assert len(mixed.scheduled_new_reqs) == 1
    assert len(mixed.scheduled_cached_reqs.req_ids) == 1
    cached_id = mixed.scheduled_cached_reqs.req_ids[0]
    assert len(mixed.scheduled_spec_decode_tokens[cached_id]) == 3


def test_dspark_hash_factors_unchanged_without_tree_and_class_defaults():
    """Non-tree DSpark hash_factors must match upstream (enable_av, draft_tp),
    and DSparkSpeculator.__new__ must expose safe None class defaults."""
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    cfg_linear = DSparkSpeculatorConfig(
        SimpleNamespace(
            enable_adaptive_verification=True,
            draft_tensor_parallel_size=4,
            dspark_tree_num_drafts=None,
            dspark_tree_beam_widths=None,
        )
    )
    assert cfg_linear.hash_factors() == [True, 4]

    cfg_tree = DSparkSpeculatorConfig(
        SimpleNamespace(
            enable_adaptive_verification=False,
            draft_tensor_parallel_size=1,
            dspark_tree_num_drafts=15,
            dspark_tree_beam_widths=[5, 4, 3],
        )
    )
    assert cfg_tree.hash_factors() == [False, 1, 15, [5, 4, 3]]

    bare = DSparkSpeculator.__new__(DSparkSpeculator)
    assert bare.tree_spec_config is None
    assert bare.tree_parents_out is None


def test_flash_attention_backend_explicit_tree_opt_in_and_fail_closed(monkeypatch):
    """FlashAttentionBackend opts in via cls.__dict__, subclasses do not inherit,
    and FlashAttentionImpl.validate_spec_tree_verify fails closed on bypass/FP8."""
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionBackend,
        FlashAttentionImpl,
    )
    from vllm.v1.attention.backends.flash_attn_diffkv import (
        FlashAttentionDiffKVBackend,
    )

    assert "supports_spec_tree_verify" in FlashAttentionBackend.__dict__
    assert FlashAttentionBackend.supports_spec_tree_verify is True
    assert "supports_spec_tree_verify" not in FlashAttentionDiffKVBackend.__dict__

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    impl = FlashAttentionImpl.__new__(FlashAttentionImpl)
    impl.num_heads = 32
    impl.num_kv_heads = 8
    impl.head_size = 128
    impl.attn_type = AttentionType.DECODER
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.dcp_world_size = 1

    layer = torch.nn.Module()
    layer.kv_sharing_target_layer_name = None
    layer.use_mm_prefix = False
    layer.kv_cache_update_bypass = False
    impl.validate_spec_tree_verify(layer, torch.bfloat16)

    layer.kv_cache_update_bypass = True
    with pytest.raises(ValueError, match="kv_cache_update_bypass"):
        impl.validate_spec_tree_verify(layer, torch.bfloat16)

    layer.kv_cache_update_bypass = False
    impl.kv_cache_dtype = "fp8"
    with pytest.raises(ValueError, match="quantized"):
        impl.validate_spec_tree_verify(layer, torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flash_attention_impl_hybrid_tree_forward_and_commit_parity():
    """FlashAttentionImpl dispatches tree-verify steps to Dual-Plane Triton on
    its native [num_blocks, num_kv_heads, block_size, 2*head_size] KV cache
    and commits only the winning path without polluting rejected siblings."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionImpl,
        FlashAttentionMetadata,
    )

    device = torch.device("cuda")
    torch.manual_seed(17)
    num_blocks, block_size = 6, 16
    num_heads, num_kv_heads, head_size = 8, 2, 64
    prefix_len, qlen = 15, 5
    scale = head_size**-0.5

    kv_cache = torch.randn(
        (num_blocks, num_kv_heads, block_size, 2 * head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache_orig = kv_cache.clone()
    q = torch.randn((qlen, num_heads, head_size), dtype=torch.bfloat16, device=device)
    k = torch.randn(
        (qlen, num_kv_heads, head_size), dtype=torch.bfloat16, device=device
    )
    v = torch.randn(
        (qlen, num_kv_heads, head_size), dtype=torch.bfloat16, device=device
    )
    block_table = torch.tensor([[2, 5, 0, 0]], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, qlen], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([prefix_len + qlen], dtype=torch.int32, device=device)
    slot_mapping = torch.full((qlen,), -1, dtype=torch.int64, device=device)
    ancestor_masks = torch.tensor(
        [[0b00001, 0b00011, 0b00101, 0b01101, 0b10011]],
        dtype=torch.int64,
        device=device,
    )

    impl = FlashAttentionImpl.__new__(FlashAttentionImpl)
    impl.num_heads = num_heads
    impl.num_kv_heads = num_kv_heads
    impl.head_size = head_size
    impl.scale = scale
    impl.logits_soft_cap = 0
    impl.sliding_window = (-1, -1)
    impl.attn_type = AttentionType.DECODER
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.dcp_world_size = 1
    impl.vllm_flash_attn_version = 3
    impl.allocate_tree_scratch(qlen, torch.bfloat16, device)

    meta = FlashAttentionMetadata(
        num_actual_tokens=qlen,
        max_query_len=qlen,
        query_start_loc=qsl,
        max_seq_len=prefix_len + qlen,
        seq_lens=seq_lens,
        block_table=block_table,
        slot_mapping=slot_mapping,
        causal=True,
        spec_tree_ancestor_masks=ancestor_masks,
    )
    out_fa_hybrid = torch.empty_like(q)
    impl.forward(
        layer=torch.nn.Module(),
        query=q,
        key=k,
        value=v,
        kv_cache=kv_cache,
        attn_metadata=meta,
        output=out_fa_hybrid,
    )
    assert torch.equal(kv_cache, kv_cache_orig)

    # Compare bit-exact against direct Dual-Plane Triton call on the same view.
    k_view, v_view = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    out_ref = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k,
        v_tree=v,
        key_cache=k_view,
        value_cache=v_view,
        out=out_ref,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
    )
    assert torch.equal(out_fa_hybrid, out_ref)

    # Deferred path-only commit crosses page boundary 15 -> 16 cleanly.
    accepted_path = torch.tensor([[0, 2, 3, 0, 0]], dtype=torch.int32, device=device)
    accepted_path_len = torch.tensor([3], dtype=torch.int32, device=device)
    impl.commit_accepted_tree_kv(
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        accepted_path=accepted_path,
        accepted_path_len=accepted_path_len,
    )
    k_after, v_after = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    for blk, off, src in ((2, 15, 0), (5, 0, 2), (5, 1, 3)):
        assert torch.equal(k_after[blk, off], k[src])
        assert torch.equal(v_after[blk, off], v[src])


def test_flash_attention_builder_tree_verify_first_does_not_poison_aot_swa(
    monkeypatch,
):
    """A tree-verify build() with aot_schedule=False must not lock
    aot_sliding_window=(-1, -1) before the first real AOT build() resolves SWA."""
    from vllm.v1.attention.backends import flash_attn as fa_mod
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder

    builder = FlashAttentionMetadataBuilder.__new__(FlashAttentionMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
        cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
    )
    builder.model_config = builder.vllm_config.model_config
    builder.cache_config = SimpleNamespace(cache_dtype="auto")
    builder.use_doc_segments = False
    builder.split_mixed_batch = False
    builder.aot_schedule = True
    builder.aot_sliding_window = None
    builder.use_full_cuda_graph = False
    builder.max_cudagraph_size = None
    builder.max_num_splits = 0
    builder.num_heads_q = 8
    builder.num_gathered_q_heads = 8
    builder.num_heads_kv = 2
    builder.headdim = 64
    builder.kv_cache_dtype = torch.bfloat16
    builder.block_size = 16
    builder.dcp_world_size = 1
    builder.mm_prefix_query_ranges_np = None
    builder.rswa_window = None
    builder._tree_softmax_segm_output = None
    builder._tree_softmax_segm_max = None
    builder._tree_softmax_segm_expsum = None

    swa_calls: list[int] = []
    monkeypatch.setattr(
        fa_mod,
        "_get_sliding_window_configs",
        lambda _cfg: swa_calls.append(1) or {(4096, 0)},
    )
    monkeypatch.setattr(
        fa_mod,
        "get_scheduler_metadata",
        lambda **_kw: torch.zeros(1, dtype=torch.int32),
    )

    def _common(with_tree: bool):
        return SimpleNamespace(
            num_reqs=1,
            num_actual_tokens=4,
            max_query_len=4,
            max_seq_len=16,
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
            seq_lens=torch.tensor([16], dtype=torch.int32),
            _seq_lens_cpu=torch.tensor([16], dtype=torch.int32),
            _num_computed_tokens_cpu=torch.tensor([12], dtype=torch.int32),
            block_table_tensor=torch.zeros((1, 4), dtype=torch.int32),
            slot_mapping=torch.zeros(4, dtype=torch.int64),
            causal=True,
            spec_tree_ancestor_masks=(
                torch.ones((1, 4), dtype=torch.int64) if with_tree else None
            ),
            mm_req_doc_ranges=None,
            rswa_prefix_lens=None,
            encoder_seq_lens=None,
            encoder_seq_lens_cpu=None,
            dcp_local_seq_lens=None,
        )

    # First build() is a tree-verify step -> aot_sliding_window stays None.
    meta_tree = builder.build(0, _common(with_tree=True))
    assert meta_tree.spec_tree_ancestor_masks is not None
    assert builder.aot_sliding_window is None
    assert swa_calls == []

    # Next non-tree build() resolves SWA config cleanly.
    meta_normal = builder.build(0, _common(with_tree=False))
    assert meta_normal.spec_tree_ancestor_masks is None
    assert builder.aot_sliding_window == (4096, 0)
    assert swa_calls == [1]


def test_dspark_resolve_num_spec_tokens_preserves_inkling2_and_speculators():
    """Inkling2 dspark_block_size=7 (already block_size-1) must stay 7 while
    speculators fill-in block_size=7 with sample_from_anchor=False yields 6."""
    from vllm.models.inkling2.configs import Inkling2DSparkConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    inkling_cfg = Inkling2DSparkConfig(block_size=8)
    spec_inkling = SimpleNamespace(
        dspark_tree_num_drafts=None,
        num_speculative_tokens=None,
        draft_model_config=SimpleNamespace(hf_config=inkling_cfg),
    )
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec_inkling)
    assert spec_inkling.num_speculative_tokens == 7

    # Explicit num_speculative_tokens=7 also preserved.
    spec_inkling_exp = SimpleNamespace(
        dspark_tree_num_drafts=None,
        num_speculative_tokens=7,
        draft_model_config=SimpleNamespace(hf_config=inkling_cfg),
    )
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec_inkling_exp)
    assert spec_inkling_exp.num_speculative_tokens == 7

    # Speculators fill-in format: block_size=7, sample_from_anchor=False -> K=6.
    fillin_cfg = SimpleNamespace(block_size=7, sample_from_anchor=False)
    spec_fillin = SimpleNamespace(
        dspark_tree_num_drafts=None,
        num_speculative_tokens=None,
        draft_model_config=SimpleNamespace(hf_config=fillin_cfg),
    )
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec_fillin)
    assert spec_fillin.num_speculative_tokens == 6

    # Standard anchor-first DSpark: block_size=7, sample_from_anchor=True -> K=7.
    std_cfg = SimpleNamespace(block_size=7, sample_from_anchor=True)
    spec_std = SimpleNamespace(
        dspark_tree_num_drafts=None,
        num_speculative_tokens=None,
        draft_model_config=SimpleNamespace(hf_config=std_cfg),
    )
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec_std)
    assert spec_std.num_speculative_tokens == 7


def test_ling_dspark_rejects_tree_options_and_warmup_caps_query_width():
    """Ling MLA rejects tree options, and warmup bounds reqs by num_query_per_req."""
    from vllm.v1.worker.gpu import warmup
    from vllm.v1.worker.gpu.spec_decode.dspark.ling_config import (
        LingDSparkSpeculatorConfig,
    )

    ling_spec = SimpleNamespace(
        dspark_tree_num_drafts=7,
        dspark_tree_beam_widths=(2, 2, 2, 1),
    )
    with pytest.raises(ValueError, match="Ling MLA DSpark"):
        LingDSparkSpeculatorConfig.apply_options(ling_spec)

    # Narrow DSpark tree: num_query_per_req=8 > n_tree+2=5 with max_num_tokens=512
    # must cap warmup requests to 512 // 8 = 64, not 512 // 5 = 102.
    runner = SimpleNamespace(
        max_num_reqs=256,
        max_num_tokens=512,
        scheduler_config=SimpleNamespace(max_num_active_seqs=None),
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=0),
        speculator=SimpleNamespace(num_query_per_req=8),
    )
    assert warmup._cap_num_warmup_reqs(runner, 256, 5) == 64


def test_tree_3d_softmax_scratch_pads_small_headdim_to_16():
    """allocate_tree_3d_softmax_scratch pads head_dim <= 8 to HEAD_DIM_P=16."""
    from vllm.v1.attention.ops.triton_tree_attention import (
        allocate_tree_3d_softmax_scratch,
    )

    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4]),
        speculative_config=SimpleNamespace(tree_num_drafts=7),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    _, _, _, segm_out, _, _ = allocate_tree_3d_softmax_scratch(
        vllm_config=cfg,
        num_heads_q=4,
        num_heads_kv=1,
        headdim=8,
        device=torch.device("cpu"),
        decode_cudagraph_enabled=False,
    )
    assert segm_out.shape[-1] == 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_padded_one_token_prompt_logprobs_emits_zero_rows_and_masks_stale_tail():
    """Padded 1-token prefill emits zero prompt logprob rows and masks stale IDs."""
    import numpy as np

    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.prompt_logprob import (
        PromptLogprobsWorker,
        get_prompt_logprobs_token_ids,
    )

    device = torch.device("cuda")
    worker = PromptLogprobsWorker(max_num_reqs=4, device=device)
    worker.add_request("req_1tok_padded", 0, SamplingParams(prompt_logprobs=2))

    all_token_ids = torch.zeros((4, 16), dtype=torch.int32, device=device)
    all_token_ids[0, 0] = 42
    all_token_ids[0, 1:5] = torch.tensor([9001, 9002, 9003, 9004], device=device)
    num_computed = torch.zeros(4, dtype=torch.int32, device=device)
    prompt_lens_np = np.array([1, 0, 0, 0], dtype=np.int32)
    prompt_lens_gpu = torch.tensor(prompt_lens_np, dtype=torch.int32, device=device)
    qsl_np = np.array([0, 5], dtype=np.int32)
    idx_np = np.array([0], dtype=np.int32)
    input_batch = SimpleNamespace(
        req_ids=["req_1tok_padded"],
        num_tokens=5,
        idx_mapping_np=idx_np,
        idx_mapping=torch.tensor(idx_np, dtype=torch.int32, device=device),
        query_start_loc_np=qsl_np,
        query_start_loc=torch.tensor(qsl_np, dtype=torch.int32, device=device),
        num_scheduled_tokens=np.array([5], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([1], dtype=np.int32),
    )
    masked_ids = get_prompt_logprobs_token_ids(
        5,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        num_computed,
        all_token_ids,
        prompt_lens=prompt_lens_gpu,
    )
    assert masked_ids.tolist() == [0, 0, 0, 0, 0]
    result = worker.compute_prompt_logprobs(
        logits_fn=lambda h: torch.zeros((h.shape[0], 64), device=device),
        hidden_states=torch.zeros((5, 8), dtype=torch.float32, device=device),
        input_batch=input_batch,
        all_token_ids=all_token_ids,
        num_computed_tokens=num_computed,
        prompt_lens=prompt_lens_np,
        prompt_lens_gpu=prompt_lens_gpu,
    )
    assert result == {}
